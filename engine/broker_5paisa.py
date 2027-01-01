"""Read-only 5paisa OpenAPI adapter for historical candles and live NSE option chains.

Reads credentials strictly from environment variables (never hardcoded or logged).
Never invokes order placement, modification, or cancellation endpoints.

Ported connection & resilience features from nifty-advisor:
- Supports both FIVEPAISA_* and 5PAISA_* environment variable aliases.
- Validates JWT expiry locally and skips expired tokens when another valid token exists.
- Auto-detects 60-minute OAuth RequestTokens (no RedirectServer claim), exchanges them
  via GetAccessToken without mutating py5paisa globals, and caches the daily AccessToken
  in data/.5paisa_session.json (git-ignored, 0600 permissions).
- Supports TOTP secret auto-generation via optional pyotp (FIVEPAISA_TOTP_SECRET) as well
  as static FIVEPAISA_TOTP + FIVEPAISA_PIN / FIVEPAISA_MPIN.
- Queries 5paisa V2 historical candles directly via requests so HTTP status codes, empty
  bodies, and dict-based Invalid Session responses are never swallowed by py5paisa.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from engine.data_loader import MarketMeta, infer_round_step, infer_strike_step

try:
    IST: Any = ZoneInfo("Asia/Kolkata")
except Exception:
    IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_HISTORICAL_URL = "https://openapi.5paisa.com/V2/historical/"
DEFAULT_ACCESS_TOKEN_URL = "https://Openapi.5paisa.com/VendorsAPI/Service1.svc/GetAccessToken"
VALID_INTERVALS = {"1m", "3m", "5m", "10m", "15m", "30m", "60m", "1d"}
_SESSION_ERROR_MARKERS = (
    "invalid session",
    "session expired",
    "unauthorized",
    "token expired",
    "invalid token",
    "invalid jwt",
)

CRED_ENV_ALIASES: dict[str, tuple[str, ...]] = {
    "APP_NAME": ("FIVEPAISA_APP_NAME", "5PAISA_APP_NAME", "APP_NAME"),
    "APP_SOURCE": ("FIVEPAISA_APP_SOURCE", "5PAISA_APP_SOURCE", "APP_SOURCE"),
    "USER_ID": ("FIVEPAISA_USER_ID", "5PAISA_USER_ID", "USER_ID"),
    "PASSWORD": ("FIVEPAISA_PASSWORD", "5PAISA_PASSWORD", "PASSWORD"),
    "USER_KEY": ("FIVEPAISA_USER_KEY", "5PAISA_USER_KEY", "USER_KEY"),
    "ENCRYPTION_KEY": ("FIVEPAISA_ENCRYPTION_KEY", "5PAISA_ENCRYPTION_KEY", "ENCRYPTION_KEY"),
}
REQUIRED_CRED_ENVS = [f"FIVEPAISA_{k}" for k in CRED_ENV_ALIASES]

# Known NSE index scrip codes on 5paisa
KNOWN_INDICES = {
    "^NSEI": {"scrip_code": 999920000, "opt_symbol": "NIFTY", "name": "NIFTY 50", "exch": "N", "seg": "C"},
    "NIFTY": {"scrip_code": 999920000, "opt_symbol": "NIFTY", "name": "NIFTY 50", "exch": "N", "seg": "C"},
    "NIFTY50": {"scrip_code": 999920000, "opt_symbol": "NIFTY", "name": "NIFTY 50", "exch": "N", "seg": "C"},
    "^NSEBANK": {"scrip_code": 999920005, "opt_symbol": "BANKNIFTY", "name": "BANK NIFTY", "exch": "N", "seg": "C"},
    "BANKNIFTY": {"scrip_code": 999920005, "opt_symbol": "BANKNIFTY", "name": "BANK NIFTY", "exch": "N", "seg": "C"},
    "FINNIFTY": {"scrip_code": 999920041, "opt_symbol": "FINNIFTY", "name": "FINNIFTY", "exch": "N", "seg": "C"},
}

CACHE_DIR = Path(__file__).resolve().parent.parent / "data"
SCRIP_CACHE_FILE = CACHE_DIR / "5paisa_scrips_cache.csv"
SESSION_CACHE_FILE = CACHE_DIR / ".5paisa_session.json"

_CLIENT: Any = None
_RECONNECT_ATTEMPTED: bool = False


def load_dotenv_if_present() -> None:
    """Load simple KEY=VALUE pairs from project-root .env if not already set in env."""
    if os.environ.get("MARKETSCOPE_MANAGED_5PAISA_ENV", "").strip() == "1":
        return
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _env_any(*keys: str) -> str:
    for k in keys:
        val = os.environ.get(k, "").strip()
        if val:
            return val
    return ""


def _is_session_error_text(text: str) -> bool:
    msg = (text or "").lower()
    return any(marker in msg for marker in _SESSION_ERROR_MARKERS)


def _is_session_error(exc: Exception) -> bool:
    return _is_session_error_text(str(exc))


def _response_is_session_error(raw: Any) -> bool:
    """Detect Invalid Session in dict payloads returned by py5paisa without raising."""
    if isinstance(raw, str):
        return _is_session_error_text(raw)
    if not isinstance(raw, dict):
        return False
    texts = [
        raw.get("Message"),
        raw.get("message"),
        raw.get("statusDescription"),
        raw.get("Status_description"),
    ]
    for nested_key in ("body", "head"):
        nested = raw.get(nested_key)
        if isinstance(nested, dict):
            texts.extend(
                [
                    nested.get("Message"),
                    nested.get("message"),
                    nested.get("statusDescription"),
                    nested.get("Status_description"),
                ]
            )
    return any(_is_session_error_text(str(t)) for t in texts if t is not None)


def _response_is_error_status(raw: Any) -> bool:
    if not isinstance(raw, dict):
        return False
    if _response_is_session_error(raw):
        return True
    status = raw.get("Status")
    if status is not None and str(status) not in ("0", ""):
        return True
    head = raw.get("head")
    if isinstance(head, dict):
        h_status = head.get("status", head.get("Status"))
        if h_status is not None and str(h_status) not in ("0", ""):
            return True
    return False


def _decode_jwt_payload(token: str) -> dict[str, Any]:
    """Decode JWT claims locally without signature verification for expiry/client checks."""
    parts = token.split(".")
    if len(parts) < 2:
        return {}
    payload_b64 = parts[1]
    payload_b64 += "=" * (-len(payload_b64) % 4)
    try:
        decoded = base64.urlsafe_b64decode(payload_b64.encode("ascii"))
        data = json.loads(decoded.decode("utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _is_jwt_expired(token: str, skew_seconds: int = 30) -> bool:
    claims = _decode_jwt_payload(token)
    exp = claims.get("exp")
    if exp is None:
        return False
    try:
        exp_ts = float(exp)
    except (TypeError, ValueError):
        return False
    return datetime.now(timezone.utc).timestamp() >= (exp_ts - skew_seconds)


def _is_request_token_jwt(token: str) -> bool:
    """Detect a 5paisa 60-minute OAuth RequestToken (not yet exchanged for an AccessToken)."""
    claims = _decode_jwt_payload(token)
    if not claims or "RedirectServer" in claims:
        return False
    if "State" in claims:
        return True
    try:
        iat = float(claims["iat"])
        exp = float(claims["exp"])
        return 0 < (exp - iat) <= 7200
    except (KeyError, TypeError, ValueError):
        return False


def _load_cached_access_token(request_token: str) -> tuple[str, str]:
    if not SESSION_CACHE_FILE.exists():
        return "", ""
    req_hash = hashlib.sha256(request_token.encode("utf-8")).hexdigest()
    try:
        data = json.loads(SESSION_CACHE_FILE.read_text(encoding="utf-8"))
        if data.get("request_token_sha256") != req_hash:
            return "", ""
        access_token = str(data.get("access_token") or "").strip()
        client_code = str(data.get("client_code") or "").strip()
        if access_token and not _is_jwt_expired(access_token):
            return access_token, client_code
    except Exception:
        return "", ""
    return "", ""


def _save_cached_access_token(request_token: str, access_token: str, client_code: str) -> None:
    req_hash = hashlib.sha256(request_token.encode("utf-8")).hexdigest()
    tmp = SESSION_CACHE_FILE.with_name(f"{SESSION_CACHE_FILE.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp.write_text(
            json.dumps(
                {
                    "request_token_sha256": req_hash,
                    "access_token": access_token,
                    "client_code": client_code,
                    "saved_at": datetime.now(timezone.utc).isoformat(),
                }
            ),
            encoding="utf-8",
        )
        os.replace(tmp, SESSION_CACHE_FILE)
        try:
            os.chmod(SESSION_CACHE_FILE, 0o600)
        except OSError:
            pass
    except Exception:
        pass
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _get_totp_code() -> str:
    totp = _env_any("FIVEPAISA_TOTP")
    if totp:
        return totp
    secret = _env_any("FIVEPAISA_TOTP_SECRET")
    if secret:
        try:
            import pyotp

            return pyotp.TOTP(secret).now()
        except ImportError:
            raise RuntimeError(
                "FIVEPAISA_TOTP_SECRET is set, but pyotp is not installed. Run: pip install pyotp"
            )
    return ""


def _read_app_creds() -> tuple[dict[str, str], list[str]]:
    creds = {field: _env_any(*aliases) for field, aliases in CRED_ENV_ALIASES.items()}
    missing = [f"FIVEPAISA_{field}" for field, val in creds.items() if not val]
    return creds, missing


def _client_access_token(client: Any) -> str:
    return (
        str(getattr(client, "access_token", "") or "").strip()
        or str(getattr(client, "Jwt_token", "") or "").strip()
    )


def _apply_access_token(client: Any, token: str, client_code: str) -> None:
    if hasattr(client, "set_access_token") and client_code:
        client.set_access_token(token, client_code)
    if hasattr(client, "Jwt_token"):
        setattr(client, "Jwt_token", token)
    if hasattr(client, "access_token"):
        setattr(client, "access_token", token)
    if client_code and hasattr(client, "client_code"):
        setattr(client, "client_code", client_code)


_ORIG_GETADDRINFO: Any = None


def _configure_ipv4_if_enabled() -> None:
    """Force IPv4 egress across socket/urllib3/requests/py5paisa so 5paisa matches Static IPv4.

    Enabled by default; set FIVEPAISA_FORCE_IPV4=0 if your 5paisa app whitelists an IPv6 address.
    """
    global _ORIG_GETADDRINFO
    flag = os.environ.get("FIVEPAISA_FORCE_IPV4", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return
    try:
        import socket

        if _ORIG_GETADDRINFO is None:
            _ORIG_GETADDRINFO = socket.getaddrinfo

            def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
                target_family = family
                host_str = host.decode("utf-8", errors="ignore") if isinstance(host, (bytes, bytearray)) else str(host or "")
                if ":" not in host_str:
                    target_family = socket.AF_INET
                return _ORIG_GETADDRINFO(host, port, target_family, type, proto, flags)

            socket.getaddrinfo = _ipv4_getaddrinfo  # type: ignore[assignment]
    except Exception:
        pass
    try:
        import socket
        import urllib3.util.connection as _urllib3_conn

        _urllib3_conn.allowed_gai_family = lambda: socket.AF_INET
    except Exception:
        pass


_configure_ipv4_if_enabled()


def _configure_user_agent() -> None:
    """5paisa's Akamai firewall answers 403 to the default python-requests User-Agent.

    Patched globally because py5paisa calls requests.post() without exposing headers.
    """
    requests.utils.default_user_agent = lambda name="python-requests": "MarketScope/1.0"


_configure_user_agent()


def _build_base_client(creds: dict[str, str]):
    _configure_ipv4_if_enabled()
    from py5paisa import FivePaisaClient

    # py5paisa.logging binds loguru directly to sys.stdout at import time, which
    # corrupts JSON output parsed by server/index.js. Redirect it to sys.stderr.
    try:
        from loguru import logger as _py5_logger

        _py5_logger.remove()
        _py5_logger.add(sys.stderr, level="INFO", format="py5paisa | {time:HH:mm:ss} | {message}")
    except Exception:
        pass

    return FivePaisaClient(cred=creds)


def _exchange_request_token(client: Any, creds: dict[str, str], request_token: str) -> tuple[str, str]:
    """Exchange a 5paisa OAuth RequestToken for a daily AccessToken without mutating SDK globals."""
    cached_token, cached_code = _load_cached_access_token(request_token)
    if cached_token:
        return cached_token, cached_code

    url = str(getattr(client, "ACCESS_TOKEN_ROUTE", "") or DEFAULT_ACCESS_TOKEN_URL)
    payload = {
        "head": {"Key": creds["USER_KEY"]},
        "body": {
            "RequestToken": request_token,
            "EncryKey": creds["ENCRYPTION_KEY"],
            "UserId": creds["USER_ID"],
        },
    }
    resp = requests.post(url, json=payload, timeout=20)
    if resp.status_code >= 400:
        raise RuntimeError(
            f"5paisa GetAccessToken HTTP {resp.status_code}: {(resp.text or '').strip()[:180]}"
        )
    data = resp.json()
    body = data.get("body") if isinstance(data, dict) else {}
    if not isinstance(body, dict):
        raise RuntimeError(f"5paisa GetAccessToken returned unexpected payload: {str(data)[:180]}")

    access_token = str(body.get("AccessToken") or "").strip()
    client_code = str(body.get("ClientCode") or "").strip()
    message = str(body.get("Message") or "").strip()
    status = body.get("Status")
    if (status is not None and str(status) != "0") or not access_token:
        raise RuntimeError(
            f"5paisa GetAccessToken failed (Status={status}, Message={message or 'empty AccessToken'}). "
            "If this RequestToken expired or was already consumed, generate a fresh one via OAuth login."
        )

    _save_cached_access_token(request_token, access_token, client_code)
    return access_token, client_code


def _validate_session_once(client: Any) -> bool:
    """Best-effort JWT check used only when historical_data returns an empty body."""
    if not hasattr(client, "jwt_validate"):
        return True
    try:
        res = client.jwt_validate()
        if isinstance(res, str) and "success" in res.lower():
            return True
        if _is_session_error_text(str(res)):
            return False
        return bool(res)
    except Exception as exc:
        if _is_session_error(exc):
            return False
        return True


def _reconnect_totp(client: Any = None):
    """Attempt a single TOTP + PIN session refresh when 5paisa reports Invalid Session."""
    global _CLIENT, _RECONNECT_ATTEMPTED
    if _RECONNECT_ATTEMPTED:
        raise RuntimeError("5paisa TOTP reconnect already attempted this run; skipping.")
    _RECONNECT_ATTEMPTED = True

    creds, missing = _read_app_creds()
    if missing:
        raise RuntimeError("Missing 5paisa app credentials: " + ", ".join(missing))

    client_code = _env_any("FIVEPAISA_CLIENT_CODE", "5PAISA_CLIENT_ID")
    pin = _env_any("FIVEPAISA_PIN", "FIVEPAISA_MPIN")
    totp = _get_totp_code()
    if not (client_code and pin and totp):
        raise RuntimeError(
            "5paisa session invalid. Refresh FIVEPAISA_ACCESS_TOKEN / 5PAISA_RESPONSE_TOKEN "
            "or set FIVEPAISA_CLIENT_CODE, FIVEPAISA_PIN (or FIVEPAISA_MPIN), and "
            "FIVEPAISA_TOTP_SECRET (or FIVEPAISA_TOTP) in .env."
        )

    target = client or _build_base_client(creds)
    target.get_totp_session(client_code, totp, pin)
    if not _client_access_token(target):
        raise RuntimeError(
            "5paisa TOTP reconnect did not return an access token "
            "(verify TOTP is enabled in 5paisa Security Settings)."
        )
    _CLIENT = target
    return target


def get_credential_status() -> dict[str, Any]:
    """Return boolean presence and non-secret metadata of 5paisa env vars (never reveals values)."""
    load_dotenv_if_present()
    _, missing = _read_app_creds()

    raw_access = os.environ.get("FIVEPAISA_ACCESS_TOKEN", "").strip()
    raw_response = os.environ.get("5PAISA_RESPONSE_TOKEN", "").strip()
    has_access_token = bool(raw_access)
    has_response_token = bool(raw_response)

    env_client_code = _env_any("FIVEPAISA_CLIENT_CODE", "5PAISA_CLIENT_ID")
    jwt_client_code = ""
    has_valid_token = False
    has_request_token = False
    has_cached_session = False
    saw_any_token = False
    token_source = ""

    for var_name, candidate in (
        ("FIVEPAISA_ACCESS_TOKEN", raw_access),
        ("5PAISA_RESPONSE_TOKEN", raw_response),
    ):
        if not candidate:
            continue
        saw_any_token = True
        claims = _decode_jwt_payload(candidate)
        if not jwt_client_code and claims.get("unique_name"):
            jwt_client_code = str(claims["unique_name"]).strip()
        if _is_request_token_jwt(candidate):
            has_request_token = True
            cached_tok, _ = _load_cached_access_token(candidate)
            if cached_tok:
                has_cached_session = True
                if not has_valid_token:
                    has_valid_token = True
                    token_source = f"{var_name} (cached AccessToken)"
            elif not _is_jwt_expired(candidate) and not has_valid_token:
                has_valid_token = True
                token_source = f"{var_name} (RequestToken)"
        elif not _is_jwt_expired(candidate) and not has_valid_token:
            has_valid_token = True
            token_source = f"{var_name} (AccessToken)"

    has_client_code = bool(env_client_code or jwt_client_code)
    has_pin = bool(_env_any("FIVEPAISA_PIN", "FIVEPAISA_MPIN"))
    has_totp_code = bool(_env_any("FIVEPAISA_TOTP"))
    has_totp_secret = bool(_env_any("FIVEPAISA_TOTP_SECRET"))
    has_totp_pin = has_pin and (has_totp_code or has_totp_secret)

    can_auth = (
        len(missing) == 0
        and has_client_code
        and (has_valid_token or has_totp_pin)
    )
    return {
        "configured": can_auth,
        "missing_app_creds": missing,
        "has_client_code": has_client_code,
        "has_access_token": has_access_token,
        "has_response_token": has_response_token,
        "has_request_token": has_request_token,
        "has_cached_session": has_cached_session,
        "token_expired": saw_any_token and not has_valid_token,
        "token_source": token_source,
        "has_totp_pin": has_totp_pin,
        "has_totp_secret": has_totp_secret,
    }


def _create_client(force_new: bool = False):
    """Authenticate and cache a read-only FivePaisaClient using environment variables."""
    global _CLIENT, _RECONNECT_ATTEMPTED
    load_dotenv_if_present()

    if _CLIENT is not None and not force_new:
        return _CLIENT

    if force_new:
        _RECONNECT_ATTEMPTED = False

    creds, missing = _read_app_creds()
    if missing:
        raise ValueError("5paisa credentials are not fully configured. Missing: " + ", ".join(missing))

    client = _build_base_client(creds)
    env_client_code = _env_any("FIVEPAISA_CLIENT_CODE", "5PAISA_CLIENT_ID")
    saw_any_token = False

    for var_name in ("FIVEPAISA_ACCESS_TOKEN", "5PAISA_RESPONSE_TOKEN"):
        candidate = os.environ.get(var_name, "").strip()
        if not candidate:
            continue
        saw_any_token = True
        claims = _decode_jwt_payload(candidate)
        jwt_code = str(claims.get("unique_name") or "").strip()
        client_code = env_client_code or jwt_code

        if _is_request_token_jwt(candidate):
            cached_tok, cached_code = _load_cached_access_token(candidate)
            if cached_tok:
                _apply_access_token(client, cached_tok, cached_code or client_code)
                _CLIENT = client
                return client
            if not _is_jwt_expired(candidate):
                access_tok, exchanged_code = _exchange_request_token(client, creds, candidate)
                _apply_access_token(client, access_tok, exchanged_code or client_code)
                _CLIENT = client
                return client
        elif not _is_jwt_expired(candidate):
            _apply_access_token(client, candidate, client_code)
            _CLIENT = client
            return client

    pin = _env_any("FIVEPAISA_PIN", "FIVEPAISA_MPIN")
    totp = _get_totp_code()
    if totp and pin and env_client_code:
        client.get_totp_session(env_client_code, totp, pin)
        if not _client_access_token(client):
            raise RuntimeError(
                "5paisa TOTP session login did not return an access token. "
                "Check FIVEPAISA_CLIENT_CODE, FIVEPAISA_PIN/FIVEPAISA_MPIN, and "
                "FIVEPAISA_TOTP/FIVEPAISA_TOTP_SECRET (confirm TOTP is enabled in 5paisa)."
            )
        _CLIENT = client
        return client

    if saw_any_token:
        raise RuntimeError(
            "All configured 5paisa tokens are expired. Refresh FIVEPAISA_ACCESS_TOKEN "
            "(or paste a fresh OAuth RequestToken into 5PAISA_RESPONSE_TOKEN), or enable TOTP "
            "and set FIVEPAISA_CLIENT_CODE + FIVEPAISA_PIN + FIVEPAISA_TOTP_SECRET."
        )

    raise ValueError(
        "5paisa credentials are not fully configured. Missing: "
        "FIVEPAISA_ACCESS_TOKEN / 5PAISA_RESPONSE_TOKEN "
        "(or FIVEPAISA_CLIENT_CODE + FIVEPAISA_PIN/FIVEPAISA_MPIN + FIVEPAISA_TOTP/FIVEPAISA_TOTP_SECRET)."
    )


def _clean_symbol_name(symbol: str) -> str:
    s = symbol.upper().strip()
    if s in KNOWN_INDICES:
        return s
    return re.sub(r"\.(NS|BO)$", "", s)


def _resolve_scrip(client, symbol: str) -> dict[str, Any]:
    sym_upper = symbol.upper().strip()
    if sym_upper in KNOWN_INDICES:
        return KNOWN_INDICES[sym_upper]

    clean = _clean_symbol_name(sym_upper)
    if clean in KNOWN_INDICES:
        return KNOWN_INDICES[clean]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    scrips_df: Optional[pd.DataFrame] = None

    if SCRIP_CACHE_FILE.exists():
        mtime = datetime.fromtimestamp(SCRIP_CACHE_FILE.stat().st_mtime)
        if datetime.now() - mtime < timedelta(days=1):
            scrips_df = pd.read_csv(SCRIP_CACHE_FILE)

    if scrips_df is None or scrips_df.empty:
        raw = client.get_scrips()
        if isinstance(raw, pd.DataFrame) and not raw.empty:
            scrips_df = raw
            tmp_csv = SCRIP_CACHE_FILE.with_name(f"{SCRIP_CACHE_FILE.name}.{os.getpid()}.tmp")
            try:
                scrips_df.to_csv(tmp_csv, index=False)
                os.replace(tmp_csv, SCRIP_CACHE_FILE)
            except OSError:
                try:
                    tmp_csv.unlink()
                except OSError:
                    pass

    if scrips_df is None or scrips_df.empty:
        raise ValueError("Could not download 5paisa scrip master to resolve symbol.")

    # Prefer NSE Cash EQ segment
    cols = {c.lower(): c for c in scrips_df.columns}
    exch_col = cols.get("exch", "Exch")
    seg_col = cols.get("exchtype", "ExchType")
    name_col = cols.get("name", "Name")
    series_col = cols.get("series", "Series")
    code_col = cols.get("scripcode", "ScripCode")

    mask = (
        (scrips_df[exch_col].astype(str).str.upper() == "N")
        & (scrips_df[seg_col].astype(str).str.upper() == "C")
        & (scrips_df[name_col].astype(str).str.upper() == clean)
    )
    matches = scrips_df[mask]
    if series_col in matches.columns and not matches.empty:
        eq = matches[matches[series_col].astype(str).str.upper() == "EQ"]
        if not eq.empty:
            matches = eq

    if matches.empty:
        raise ValueError(f"Symbol '{symbol}' (NSE: {clean}) not found in 5paisa scrip master.")

    row = matches.iloc[0]
    return {
        "scrip_code": int(row[code_col]),
        "opt_symbol": clean,
        "name": clean,
        "exch": "N",
        "seg": "C",
    }


def _extract_expiry_ms(raw_expiry: Any) -> Optional[int]:
    """Parse 5paisa /Date(1735207200000+0530)/ timestamp into epoch ms int."""
    if isinstance(raw_expiry, (int, float)):
        return int(raw_expiry)
    match = re.search(r"(\d{10,13})", str(raw_expiry))
    if match:
        val = int(match.group(1))
        return val * 1000 if val < 10_000_000_000 else val
    return None


def _fetch_historical_http(
    client: Any,
    exch: str,
    seg: str,
    scrip_code: int,
    interval: str,
    from_date: str,
    to_date: str,
) -> tuple[Any, pd.DataFrame]:
    """Query 5paisa V2 historical endpoint directly so HTTP status/body are never swallowed."""
    if interval not in VALID_INTERVALS:
        raise ValueError(f"Unsupported 5paisa candle interval: {interval}")

    base_url = str(getattr(client, "HISTORICAL_DATA_ROUTE", "") or DEFAULT_HISTORICAL_URL)
    if not base_url.endswith("/"):
        base_url += "/"
    url = f"{base_url}{exch}/{seg}/{int(scrip_code)}/{interval}?from={from_date}&end={to_date}"

    for attempt in range(2):
        access_token = _client_access_token(client)
        if not access_token:
            raise RuntimeError("5paisa access token is missing; cannot fetch historical candles.")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {access_token}",
        }
        resp = requests.get(url, headers=headers, timeout=20)
        body_text = (resp.text or "").strip()

        is_auth_failure = resp.status_code in (401, 403) or _is_session_error_text(body_text)
        if is_auth_failure:
            if attempt == 0:
                try:
                    client = _reconnect_totp(client)
                    continue
                except Exception as re_exc:
                    raise RuntimeError(
                        f"5paisa session invalid (HTTP {resp.status_code}) fetching "
                        f"{exch}/{seg} ScripCode {scrip_code}: {re_exc}"
                    ) from re_exc
            raise RuntimeError(
                f"5paisa session invalid (HTTP {resp.status_code}) fetching "
                f"{exch}/{seg} ScripCode {scrip_code}."
            )

        if resp.status_code >= 400:
            raise RuntimeError(
                f"5paisa historical HTTP {resp.status_code} "
                f"({exch}/{seg} ScripCode {scrip_code} {interval}): {body_text[:180]}"
            )

        if not body_text:
            if attempt == 0 and not _validate_session_once(client):
                client = _reconnect_totp(client)
                continue
            raise RuntimeError(
                f"5paisa historical_data returned empty body (HTTP {resp.status_code}) "
                f"for {exch}/{seg} ScripCode {scrip_code} {interval} {from_date}..{to_date}."
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            if attempt == 0 and not _validate_session_once(client):
                client = _reconnect_totp(client)
                continue
            raise RuntimeError(
                f"5paisa historical_data returned non-JSON body (HTTP {resp.status_code}) "
                f"for {exch}/{seg} ScripCode {scrip_code}: {body_text[:180]}"
            ) from exc

        if _response_is_session_error(payload):
            if attempt == 0:
                client = _reconnect_totp(client)
                continue
            raise RuntimeError(
                f"5paisa session invalid fetching {exch}/{seg} ScripCode {scrip_code}."
            )

        if isinstance(payload, dict):
            data = payload.get("data")
            if isinstance(data, dict) and "candles" in data:
                candles_list = data["candles"]
                if not candles_list:
                    return client, pd.DataFrame()
                return client, pd.DataFrame(
                    candles_list,
                    columns=["Datetime", "Open", "High", "Low", "Close", "Volume"],
                )
            if _response_is_error_status(payload) or payload.get("body") is None:
                desc = (
                    (payload.get("head") or {}).get("Status_description")
                    or (payload.get("head") or {}).get("statusDescription")
                    or payload.get("message")
                    or payload.get("Message")
                    or str(payload)[:180]
                )
                raise RuntimeError(
                    f"5paisa historical_data error ({exch}/{seg} ScripCode {scrip_code}): {desc}"
                )

        if isinstance(payload, list) and payload and isinstance(payload[0], (list, tuple)) and len(payload[0]) == 6:
            return client, pd.DataFrame(
                payload,
                columns=["Datetime", "Open", "High", "Low", "Close", "Volume"],
            )
        return client, pd.DataFrame(payload)

    raise RuntimeError(f"5paisa session invalid fetching {exch}/{seg} ScripCode {scrip_code}.")


def fetch_5paisa_data(
    symbol: str,
    period: str = "2y",
    interval: str = "1d",
) -> tuple[pd.DataFrame, Optional[pd.DataFrame], MarketMeta]:
    """Fetch OHLCV candles and (if available) nearest-expiry option chain from 5paisa."""
    client = _create_client()
    info = _resolve_scrip(client, symbol)

    days_map = {"6mo": 185, "1y": 370, "2y": 735, "5y": 1825}
    lookback_days = days_map.get(period, 735)
    end_dt = datetime.now(IST)
    start_dt = end_dt - timedelta(days=lookback_days)

    use_direct_http = bool(getattr(client, "HISTORICAL_DATA_ROUTE", None)) and bool(
        _client_access_token(client)
    )
    if use_direct_http:
        client, raw_df = _fetch_historical_http(
            client,
            info["exch"],
            info["seg"],
            int(info["scrip_code"]),
            interval,
            start_dt.strftime("%Y-%m-%d"),
            end_dt.strftime("%Y-%m-%d"),
        )
    else:
        raw_df = client.historical_data(
            info["exch"],
            info["seg"],
            int(info["scrip_code"]),
            interval,
            start_dt.strftime("%Y-%m-%d"),
            end_dt.strftime("%Y-%m-%d"),
        )

    if not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        raise RuntimeError(
            f"5paisa returned no historical candles for {info['name']} (ScripCode {info['scrip_code']}). "
            "Verify your access token is active for today."
        )

    raw_dt_str = raw_df["Datetime"].astype(str)
    has_tz = raw_dt_str.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False).any()
    if has_tz:
        dt = (
            pd.to_datetime(raw_df["Datetime"], errors="coerce", utc=True)
            .dt.tz_convert(IST)
            .dt.tz_localize(None)
        )
    else:
        # 5paisa V2 historical API returns naive IST timestamps
        parsed = pd.to_datetime(raw_df["Datetime"], errors="coerce")
        dt = (
            parsed.dt.tz_convert(IST).dt.tz_localize(None)
            if getattr(parsed.dt, "tz", None) is not None
            else parsed
        )

    dt_fmt = "%Y-%m-%d" if str(interval or "1d").lower() == "1d" else "%Y-%m-%d %H:%M:%S"
    df = pd.DataFrame(
        {
            "date": dt.dt.strftime(dt_fmt),
            "open": pd.to_numeric(raw_df["Open"], errors="coerce"),
            "high": pd.to_numeric(raw_df["High"], errors="coerce"),
            "low": pd.to_numeric(raw_df["Low"], errors="coerce"),
            "close": pd.to_numeric(raw_df["Close"], errors="coerce"),
            "volume": pd.to_numeric(raw_df["Volume"], errors="coerce").fillna(0).astype(int),
        }
    ).dropna(subset=["date", "open", "high", "low", "close"]).sort_values("date").reset_index(drop=True)

    if len(df) < 35:
        raise RuntimeError(f"5paisa returned too few candles ({len(df)}) for analysis.")

    # Attempt to fetch nearest-expiry live option chain (best-effort for F&O symbols)
    opt_df: Optional[pd.DataFrame] = None
    opt_note = "Option chain unavailable for this scrip."
    try:
        expiry_resp = client.get_expiry(info["exch"], info["opt_symbol"])
        if _response_is_session_error(expiry_resp):
            raise RuntimeError("5paisa session invalid while fetching option expiries.")
        expiry_list = []
        if isinstance(expiry_resp, dict):
            expiry_list = expiry_resp.get("Expiry") or expiry_resp.get("body", {}).get("Expiry") or []

        if expiry_list:
            today_ist = datetime.now(IST).date()
            upcoming: list[tuple[str, int]] = []
            for entry in expiry_list:
                ms = _extract_expiry_ms(entry.get("ExpiryDate", "")) if isinstance(entry, dict) else None
                if not ms:
                    continue
                dt_ist = datetime.fromtimestamp(ms / 1000.0, tz=IST)
                if dt_ist.date() >= today_ist:
                    upcoming.append((dt_ist.strftime("%Y-%m-%d"), int(ms)))
            upcoming.sort(key=lambda item: item[0])
            nearest_ms = upcoming[0][1] if upcoming else None
            if nearest_ms:
                oc_resp = client.get_option_chain(info["exch"], info["opt_symbol"], nearest_ms)
                if _response_is_session_error(oc_resp):
                    raise RuntimeError("5paisa session invalid while fetching option chain.")
                options_raw = []
                if isinstance(oc_resp, dict):
                    options_raw = oc_resp.get("Options") or oc_resp.get("body", {}).get("Options") or []
                if options_raw:
                    grouped: dict[float, dict[str, Any]] = {}
                    for item in options_raw:
                        strike = float(item.get("StrikeRate", 0) or 0)
                        if strike <= 0:
                            continue
                        cp = str(item.get("CPType", "")).upper()
                        row = grouped.setdefault(
                            strike,
                            {
                                "strike": strike,
                                "call_oi": 0,
                                "call_chg_oi": 0,
                                "call_iv": 0.0,
                                "call_ltp": 0.0,
                                "put_oi": 0,
                                "put_chg_oi": 0,
                                "put_iv": 0.0,
                                "put_ltp": 0.0,
                            },
                        )
                        prefix = "call" if cp == "CE" else ("put" if cp == "PE" else None)
                        if prefix:
                            row[f"{prefix}_oi"] = int(item.get("OpenInterest", 0) or 0)
                            row[f"{prefix}_chg_oi"] = int(item.get("ChangeInOI", 0) or 0)
                            row[f"{prefix}_ltp"] = float(item.get("LastRate", 0) or 0)
                            row[f"{prefix}_iv"] = float(item.get("IV", 0) or 0)

                    if len(grouped) >= 5:
                        opt_df = pd.DataFrame(sorted(grouped.values(), key=lambda x: x["strike"]))
                        # Focus on 25 strikes around spot for clean OI chart
                        spot_val = float(df["close"].iloc[-1])
                        atm_idx = int((opt_df["strike"] - spot_val).abs().idxmin())
                        lo = max(0, atm_idx - 12)
                        hi = min(len(opt_df), atm_idx + 13)
                        opt_df = opt_df.iloc[lo:hi].reset_index(drop=True)
                        opt_note = f"Live 5paisa option chain loaded ({len(opt_df)} strikes near ATM)."
    except Exception as exc:
        opt_note = f"Live option chain fetch skipped ({exc})."

    spot = float(df["close"].iloc[-1])
    sym = symbol.upper().strip()
    meta = MarketMeta(
        symbol=sym,
        name=info["name"],
        source="5paisa",
        asset_type="index" if info["opt_symbol"] in ("NIFTY", "BANKNIFTY", "FINNIFTY") else "stock",
        currency="INR",
        round_step=infer_round_step(spot, sym),
        strike_step=infer_strike_step(spot, sym),
        is_demo=False,
        note=f"Live 5paisa OpenAPI ({len(df)} bars through {df['date'].iloc[-1]}). {opt_note}",
    )
    return df, opt_df, meta

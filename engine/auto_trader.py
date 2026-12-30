#!/usr/bin/env python3
"""Automated Options Trading Engine for MarketScope.

Reads a JSON payload from stdin (so decrypted per-user broker credentials are
NEVER exposed via CLI arguments, env vars, or logs) and prints a single JSON
response to stdout.

Supported actions (passed via JSON `{"action": ...}` on stdin):
  - evaluate:     Analyze spot direction, resistance/support confluence zones,
                  and option-type preference (AUTO / CE / PE) to produce a
                  BUY_CE / BUY_PE / HOLD signal + recommended contract.
  - quote:        Return live 5paisa option LTP (when broker creds are linked
                  for live mode) or Black-Scholes-Merton theoretical premium
                  for paper testing.
  - open_order:   Execute BUY option entry in Paper mode (simulated slippage &
                  brokerage) or Live mode via the user's own 5paisa account.
  - close_order:  Execute SELL option exit in Paper or Live mode.
  - test_broker:  Verify a user's 5paisa credentials (returns boolean metadata
                  only, never echoes secrets).

Graceful fallback:
  When numpy/pandas/py5paisa are not yet installed (e.g., before running setup),
  `evaluate`, `quote`, and Paper `open_order`/`close_order` run cleanly using
  Python stdlib math + Black-Scholes pricing. Live broker calls require py5paisa.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import math
import os
import random
import re
import socket
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

warnings.filterwarnings("ignore", category=FutureWarning)

# Force IPv4 egress by default so 5paisa matches whitelisted Static IPv4 instead of IPv6.
# Set FIVEPAISA_FORCE_IPV4=0 if your 5paisa app whitelists an IPv6 address.
if os.environ.get("FIVEPAISA_FORCE_IPV4", "1").strip().lower() not in ("0", "false", "no", "off"):
    _ORIG_AUTO_TRADER_GETADDRINFO = socket.getaddrinfo

    def _auto_trader_ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        target_family = family
        host_str = host.decode("utf-8", errors="ignore") if isinstance(host, (bytes, bytearray)) else str(host or "")
        if ":" not in host_str:
            target_family = socket.AF_INET
        return _ORIG_AUTO_TRADER_GETADDRINFO(host, port, target_family, type, proto, flags)

    socket.getaddrinfo = _auto_trader_ipv4_getaddrinfo  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_LOT_SIZES = {
    "^NSEI": 65,
    "NIFTY": 65,
    "NIFTY50": 65,
    "^NSEBANK": 30,
    "BANKNIFTY": 30,
    "FINNIFTY": 60,
    "MIDCPNIFTY": 120,
    "NIFTYNXT50": 25,
    "RELIANCE.NS": 250,
    "HDFCBANK.NS": 550,
    "TCS.NS": 175,
    "INFY.NS": 400,
    "SBIN.NS": 750,
    "ICICIBANK.NS": 700,
}

# Only NIFTY 50 carries NSE weekly option expiries; BANKNIFTY, FINNIFTY, MIDCPNIFTY & stocks are monthly-only
WEEKLY_EXPIRY_SYMBOLS = {"^NSEI", "NIFTY", "NIFTY50"}

DEFAULT_SPOT_SEEDS = {
    "^NSEI": 24450.0,
    "NIFTY": 24450.0,
    "^NSEBANK": 52100.0,
    "BANKNIFTY": 52100.0,
    "FINNIFTY": 23800.0,
    "RELIANCE.NS": 1280.0,
    "HDFCBANK.NS": 1740.0,
    "TCS.NS": 4120.0,
    "INFY.NS": 1910.0,
    "AAPL": 235.0,
}


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_price(
    spot: float,
    strike: float,
    option_type: str,
    days_to_expiry: float = 5.0,
    iv: float = 0.16,
    rate: float = 0.065,
) -> float:
    """Black-Scholes-Merton European option price (floored at intrinsic + min tick)."""
    s = max(1.0, float(spot))
    k = max(1.0, float(strike))
    t = max(1.0 / 365.0, float(days_to_expiry) / 365.0)
    sigma = max(0.05, min(1.5, float(iv)))
    opt = option_type.upper()

    d1 = (math.log(s / k) + (rate + 0.5 * sigma * sigma) * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)

    if opt == "CE":
        price = s * _norm_cdf(d1) - k * math.exp(-rate * t) * _norm_cdf(d2)
        intrinsic = max(0.0, s - k)
    else:
        price = k * math.exp(-rate * t) * _norm_cdf(-d2) - s * _norm_cdf(-d1)
        intrinsic = max(0.0, k - s)

    return round(max(0.5, intrinsic, price), 2)


def black_scholes_greeks(
    spot: float,
    strike: float,
    option_type: str,
    days_to_expiry: float,
    iv: float,
    rate: float = 0.065,
) -> dict[str, float]:
    """Compute approximate Delta and daily Theta using stdlib math (no external deps)."""
    s = max(1.0, float(spot))
    k = max(1.0, float(strike))
    t = max(1.0 / 365.0, float(days_to_expiry) / 365.0)
    sigma = max(0.05, min(1.5, float(iv)))
    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (rate + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    opt = option_type.upper()
    if opt == "CE":
        delta = _norm_cdf(d1)
        theta_annual = -(s * pdf_d1 * sigma) / (2.0 * sqrt_t) - rate * k * math.exp(-rate * t) * _norm_cdf(d2)
    else:
        delta = _norm_cdf(d1) - 1.0
        theta_annual = -(s * pdf_d1 * sigma) / (2.0 * sqrt_t) + rate * k * math.exp(-rate * t) * _norm_cdf(-d2)
    return {
        "delta": round(delta, 3),
        "theta_per_day": round(theta_annual / 365.0, 2),
    }


def infer_strike_step(spot: float, symbol: str = "") -> float:
    sym = symbol.upper()
    if "BANK" in sym:
        return 100.0
    if "NSEI" in sym or sym == "NIFTY" or "FINNIFTY" in sym:
        return 50.0
    if spot >= 20000:
        return 100.0
    if spot >= 5000:
        return 50.0
    if spot >= 1000:
        return 20.0
    if spot >= 300:
        return 10.0
    return 5.0


def infer_lot_size(symbol: str) -> int:
    sym = symbol.upper().strip()
    if sym in DEFAULT_LOT_SIZES:
        return DEFAULT_LOT_SIZES[sym]
    return 50 if sym.startswith("^") else 100


def _is_weekly_expiry_symbol(symbol: str) -> bool:
    return str(symbol or "^NSEI").upper().strip() in WEEKLY_EXPIRY_SYMBOLS


def _last_tuesday_of_month(year: int, month: int) -> datetime:
    """Return the last Tuesday (weekday=1) of the given year/month."""
    if month == 12:
        next_m = datetime(year + 1, 1, 1)
    else:
        next_m = datetime(year, month + 1, 1)
    last_day = next_m - timedelta(days=1)
    offset = (last_day.weekday() - 1) % 7
    return last_day - timedelta(days=offset)


def next_weekly_expiry(symbol: str = "^NSEI") -> tuple[str, float]:
    """Return nearest upcoming NSE expiry YYYY-MM-DD and DTE (weekly Tuesday for NIFTY, monthly last Tuesday otherwise).

    On expiry day before 15:00 IST, returns today's expiry date (DTE clamped >= 1 for BS pricing consistency).
    """
    now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    if _is_weekly_expiry_symbol(symbol):
        target_weekday = 1  # Tue=1 (NSE shifted index/stock expiries to Tuesday)
        days_ahead = (target_weekday - now.weekday()) % 7
        if days_ahead == 0 and now.hour >= 15:
            days_ahead = 7
        exp_dt = now + timedelta(days=days_ahead)
        return exp_dt.strftime("%Y-%m-%d"), float(max(1, days_ahead))

    # Monthly-only contract (BANKNIFTY, FINNIFTY, MIDCPNIFTY, F&O stocks): last Tuesday of current or next month
    today_naive = datetime(now.year, now.month, now.day)
    cand = _last_tuesday_of_month(now.year, now.month)
    if cand < today_naive or (cand == today_naive and now.hour >= 15):
        next_year, next_month = (now.year + 1, 1) if now.month == 12 else (now.year, now.month + 1)
        cand = _last_tuesday_of_month(next_year, next_month)
    dte = max(1, (cand - today_naive).days)
    return cand.strftime("%Y-%m-%d"), float(dte)


def select_strike(spot: float, strike_step: float, option_type: str, strike_mode: str = "ATM") -> float:
    atm = round(spot / strike_step) * strike_step
    mode = strike_mode.upper().strip()
    opt = option_type.upper().strip()
    offset = 0
    if mode == "ITM1":
        offset = -1 if opt == "CE" else 1
    elif mode == "OTM1":
        offset = 1 if opt == "CE" else -1
    elif mode == "OTM2":
        offset = 2 if opt == "CE" else -2
    return round(atm + offset * strike_step, 2)


def make_contract_symbol(symbol: str, expiry: str, strike: float, option_type: str) -> str:
    clean = re.sub(r"^\^", "", symbol.upper().strip())
    clean = re.sub(r"\.(NS|BO)$", "", clean)
    if clean == "NSEI":
        clean = "NIFTY"
    elif clean == "NSEBANK":
        clean = "BANKNIFTY"
    exp_compact = expiry.replace("-", "")[2:] if expiry else "NEXT"
    strike_str = str(int(round(strike))) if float(strike).is_integer() else str(round(strike, 1))
    return f"{clean} {exp_compact} {strike_str} {option_type.upper()}"


def estimate_fees(price: float, quantity: int) -> float:
    """Realistic flat brokerage + exchange/STT/GST estimate for NSE options."""
    turnover = max(0.0, float(price) * int(quantity))
    brokerage = 20.0
    taxes = turnover * 0.0008
    return round(brokerage + taxes, 2)


def _stdlib_market_snapshot(symbol: str, seed_spot: Optional[float] = None) -> dict[str, Any]:
    """Pure-stdlib technical snapshot fallback when pandas/numpy/network are unavailable."""
    sym = symbol.upper().strip()
    base = float(seed_spot) if seed_spot and seed_spot > 0 else DEFAULT_SPOT_SEEDS.get(sym, 24450.0)
    # Deterministic gentle intraday wave plus small drift
    minute_bucket = int(datetime.now(timezone.utc).timestamp() // 30)
    rng = random.Random(f"{sym}:{minute_bucket}")
    drift_pct = math.sin(minute_bucket / 6.0) * 0.0045 + rng.uniform(-0.0022, 0.0022)
    spot = round(base * (1.0 + drift_pct), 2)
    prev_close = round(base, 2)
    chg_pct = round(((spot - prev_close) / max(prev_close, 1e-6)) * 100.0, 2)

    atr = round(base * (0.0095 if sym.startswith("^") else 0.0175), 2)
    r1 = round(prev_close + atr * 0.65, 2)
    r2 = round(prev_close + atr * 1.25, 2)
    s1 = round(prev_close - atr * 0.65, 2)
    s2 = round(prev_close - atr * 1.25, 2)
    ema20 = round(prev_close * (1.0 - 0.0012 if drift_pct > 0 else 1.0 + 0.0012), 2)
    ema50 = round(prev_close * 0.9985, 2)

    trend_score = 0
    if spot > ema20:
        trend_score += 1
    else:
        trend_score -= 1
    if ema20 >= ema50:
        trend_score += 1
    else:
        trend_score -= 1
    if chg_pct > 0.15:
        trend_score += 1
    elif chg_pct < -0.15:
        trend_score -= 1

    rsi = round(max(22.0, min(78.0, 50.0 + drift_pct * 3200.0)), 2)
    return {
        "spot": spot,
        "prev_close": prev_close,
        "change_pct": chg_pct,
        "atr_14": atr,
        "rsi_14": rsi,
        "ema_20": ema20,
        "ema_50": ema50,
        "trend_score": trend_score,
        "iv": 0.16 if sym.startswith("^") else 0.24,
        "next_resistance": {"price": r1, "distance_pct": round(((r1 - spot) / spot) * 100.0, 2), "strength": "Moderate"},
        "resistance_zones": [
            {"price": r1, "distance_pct": round(((r1 - spot) / spot) * 100.0, 2), "strength": "Moderate"},
            {"price": r2, "distance_pct": round(((r2 - spot) / spot) * 100.0, 2), "strength": "Strong"},
        ],
        "next_support": {"price": s1, "distance_pct": round(((s1 - spot) / spot) * 100.0, 2), "strength": "Moderate"},
        "support_zones": [
            {"price": s1, "distance_pct": round(((s1 - spot) / spot) * 100.0, 2), "strength": "Moderate"},
            {"price": s2, "distance_pct": round(((s2 - spot) / spot) * 100.0, 2), "strength": "Strong"},
        ],
        "pcr_overall": 1.08 if chg_pct >= 0 else 0.86,
        "engine_mode": "stdlib_sim",
        "is_simulated": True,
        "options_is_demo": True,
        "note": "Running stdlib simulation model (install engine/requirements.txt in .venv for live Yahoo/5paisa/ML analysis).",
    }


def _full_market_snapshot(
    symbol: str,
    source: str = "sample",
    broker_creds: Optional[dict[str, Any]] = None,
    include_ml: bool = False,
    selected_expiry: str = "",
) -> dict[str, Any]:
    """Use MarketScope's real Python analysis modules when installed; fallback cleanly to stdlib."""
    try:
        import engine.analyze as analyze_mod
    except Exception as exc:
        fb = _stdlib_market_snapshot(symbol)
        fb["fallback_notice"] = f"Analysis engine unavailable ({exc}); using simulated stdlib snapshot."
        return fb

    if source == "5paisa" and broker_creds:
        try:
            client = _build_user_5paisa_client(broker_creds)
            snap = _snapshot_from_user_5paisa(client, symbol, selected_expiry=selected_expiry)
            if snap:
                return snap
        except Exception as exc:
            fallback = _stdlib_market_snapshot(symbol)
            fallback["option_chain_error"] = str(exc)
            fallback["fallback_notice"] = f"5paisa snapshot failed ({exc}); fell back to simulated stdlib snapshot."
            fallback["note"] = f"5paisa snapshot fallback: {exc}"
            return fallback

    try:
        effective_source = source if source in ("sample", "eod_free", "live", "5paisa", "mofsl", "nifty50_cache") else "sample"
        res = analyze_mod.run_analysis(
            symbol=symbol,
            source=effective_source,
            horizon=1,
            allow_live_news=False,
            fast=not include_ml,
        )
        levels = res["levels"]
        opts = res["options"]
        atm_iv = float(opts.get("atm_call_iv") or opts.get("atm_put_iv") or 16.0) / 100.0
        meta_obj = res.get("meta", {}) or {}
        meta_src = str(meta_obj.get("source") or "")
        is_demo = bool(meta_obj.get("is_demo", False))
        options_is_demo = bool(meta_obj.get("options_is_demo", False))
        fallback_notice = meta_obj.get("fallback_notice") or None
        is_5paisa_live = meta_src == "5paisa" and not is_demo
        is_mofsl_live = meta_src == "mofsl" and not is_demo
        if is_5paisa_live:
            engine_mode = "5paisa_live"
        elif is_mofsl_live:
            engine_mode = "mofsl_live"
        elif is_demo and effective_source != "sample":
            engine_mode = "sample_fallback"
        else:
            engine_mode = "full_engine"
        snap_out = {
            "spot": float(levels["spot"]),
            "prev_close": float(levels["prev_close"]),
            "change_pct": float(levels["change_pct"]),
            "atr_14": float(levels["atr_14"]),
            "daily_atr_14": float(levels["atr_14"]),
            "rsi_14": float(levels["indicators"]["rsi_14"]),
            "ema_20": float(levels["indicators"]["ema_20"]),
            "ema_50": float(levels["indicators"]["ema_50"]),
            "trend_score": int(res["summary"]["signal_score"]),
            "iv": max(0.08, min(1.2, atm_iv)),
            "next_resistance": levels.get("next_resistance"),
            "resistance_zones": levels.get("resistance_zones", []),
            "next_support": levels.get("next_support"),
            "support_zones": levels.get("support_zones", []),
            "pcr_overall": float(opts.get("pcr_overall", 1.0)),
            "option_chain": opts.get("chain", []),
            "history_bars": res.get("chart_bars", []),
            "ml_summary": res.get("ml"),
            "signal_timeframe": "1d",
            "engine_mode": engine_mode,
            "is_simulated": is_demo,
            "options_is_demo": options_is_demo,
            "fallback_notice": fallback_notice,
            "note": meta_obj.get("note", ""),
        }
        if effective_source == "live":
            snap_out = _enrich_snapshot_yfinance_5m(symbol, snap_out)
        return snap_out
    except Exception as exc:
        fb = _stdlib_market_snapshot(symbol)
        fb["fallback_notice"] = f"Analysis engine failed ({exc}); fell back to simulated stdlib snapshot."
        fb["note"] = f"Used stdlib fallback ({exc})."
        return fb


def _build_user_5paisa_client(creds: dict[str, Any]):
    """Build an authenticated FivePaisaClient using per-user decrypted credentials (never global .env)."""
    try:
        from engine.broker_5paisa import _configure_ipv4_if_enabled
        _configure_ipv4_if_enabled()
    except Exception:
        pass
    from py5paisa import FivePaisaClient

    try:
        from loguru import logger as _py5_logger

        _py5_logger.remove()
        _py5_logger.add(sys.stderr, level="WARNING", format="py5paisa | {message}")
    except Exception:
        pass

    cred_map = {
        "APP_NAME": creds.get("app_name", ""),
        "APP_SOURCE": creds.get("app_source", ""),
        "USER_ID": creds.get("user_id", ""),
        "PASSWORD": creds.get("password", ""),
        "USER_KEY": creds.get("user_key", ""),
        "ENCRYPTION_KEY": creds.get("encryption_key", ""),
    }
    client = FivePaisaClient(cred=cred_map)
    from engine.broker_5paisa import (
        IST,
        _apply_access_token,
        _decode_jwt_payload,
        _exchange_request_token,
        _is_jwt_expired,
        _is_request_token_jwt,
        _load_cached_access_token,
    )

    def _expiry_detail(tok: str, label: str) -> str:
        exp_val = _decode_jwt_payload(tok).get("exp")
        try:
            exp_dt = datetime.fromtimestamp(float(exp_val), tz=IST).strftime("%Y-%m-%d %H:%M IST")
            now_dt = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
            return f"Configured 5paisa {label} expired at {exp_dt} (now {now_dt})."
        except Exception:
            return f"Configured 5paisa {label} is expired."

    client_code = str(creds.get("client_code") or "").strip()
    access_token = str(creds.get("access_token") or "").strip()
    response_token = str(creds.get("response_token") or "").strip()
    pin = str(creds.get("pin") or "").strip()
    totp = str(creds.get("totp") or "").strip()
    totp_secret = str(creds.get("totp_secret") or "").strip()
    saw_token = False
    last_token_err = None

    for var_label, candidate in (("AccessToken", access_token), ("RequestToken", response_token)):
        if not candidate:
            continue
        saw_token = True
        claims = _decode_jwt_payload(candidate)
        jwt_code = str(claims.get("unique_name") or "").strip()
        eff_code = client_code or jwt_code
        if _is_request_token_jwt(candidate):
            # A 60-min RequestToken can still be active all day via its cached exchanged AccessToken
            cached_tok, cached_code = _load_cached_access_token(candidate)
            if cached_tok:
                _apply_access_token(client, cached_tok, cached_code or eff_code)
                return client
            if _is_jwt_expired(candidate):
                last_token_err = _expiry_detail(candidate, "RequestToken")
                continue
            try:
                access_tok, exchanged_code = _exchange_request_token(client, cred_map, candidate)
                _apply_access_token(client, access_tok, exchanged_code or eff_code)
                return client
            except Exception as exc:
                last_token_err = f"5paisa RequestToken exchange failed: {exc}"
                continue
        if not _is_jwt_expired(candidate):
            _apply_access_token(client, candidate, eff_code)
            return client
        last_token_err = _expiry_detail(candidate, var_label)

    if pin and (totp or totp_secret) and client_code:
        if not totp:
            import pyotp
            totp = pyotp.TOTP(totp_secret).now()
        client.get_totp_session(client_code, totp, pin)
        tok = str(getattr(client, "access_token", "") or getattr(client, "Jwt_token", "") or "").strip()
        if not tok:
            raise RuntimeError("5paisa TOTP login did not return an access token.")
        return client

    if saw_token:
        raise RuntimeError(
            (last_token_err or "All configured 5paisa tokens are expired.")
            + " Refresh it in Admin Console or .env (or enable TOTP auto-login)."
        )

    raise RuntimeError("No valid 5paisa token or TOTP credentials found for this user.")


def _compute_intraday_5m_context(
    raw_df_5m: Any,
    fallback_prev_close: Optional[float] = None,
    macro_res: Optional[dict[str, Any]] = None,
    macro_sup: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Build responsive 5m intraday indicators, session VWAP/TWAP, 15m ORB, and swing S/R."""
    if raw_df_5m is None:
        return None
    try:
        import pandas as pd
        from engine.broker_5paisa import IST
    except Exception:
        return None

    if getattr(raw_df_5m, "empty", True) or len(raw_df_5m) < 20:
        return None

    col_map = {str(c).strip().lower(): c for c in raw_df_5m.columns}
    dt_col = col_map.get("datetime") or col_map.get("date") or col_map.get("index")
    o_col = col_map.get("open")
    h_col = col_map.get("high")
    l_col = col_map.get("low")
    c_col = col_map.get("close")
    v_col = col_map.get("volume")
    if not (o_col and h_col and l_col and c_col):
        return None

    dt_series = pd.to_datetime(raw_df_5m[dt_col] if dt_col else raw_df_5m.index, errors="coerce")
    try:
        if getattr(dt_series.dt, "tz", None) is not None:
            dt_series = dt_series.dt.tz_convert(IST)
    except Exception:
        pass

    df = pd.DataFrame(
        {
            "dt": dt_series,
            "open": pd.to_numeric(raw_df_5m[o_col], errors="coerce"),
            "high": pd.to_numeric(raw_df_5m[h_col], errors="coerce"),
            "low": pd.to_numeric(raw_df_5m[l_col], errors="coerce"),
            "close": pd.to_numeric(raw_df_5m[c_col], errors="coerce"),
            "volume": pd.to_numeric(raw_df_5m[v_col], errors="coerce").fillna(0) if v_col else 0.0,
        }
    ).dropna(subset=["dt", "open", "high", "low", "close"])
    if len(df) < 20:
        return None

    df = df.sort_values("dt").reset_index(drop=True)
    df["session_date"] = df["dt"].dt.strftime("%Y-%m-%d")

    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_c = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_c).abs(),
            (low - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = float(tr.ewm(alpha=1 / 14, adjust=False, min_periods=1).mean().iloc[-1])

    ema_9_s = close.ewm(span=9, adjust=False).mean()
    ema_20_s = close.ewm(span=20, adjust=False).mean()
    ema_50_s = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False, min_periods=1).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False, min_periods=1).mean()
    rs = gain / loss.replace(0.0, float("nan"))
    rsi_s = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    latest_date = str(df["session_date"].iloc[-1])
    today_df = df[df["session_date"] == latest_date].copy()
    if len(today_df) == 0:
        return None

    # Session VWAP (gracefully falls back to typical-price TWAP when index volume is 0)
    tp = (today_df["high"] + today_df["low"] + today_df["close"]) / 3.0
    vol = today_df["volume"].clip(lower=0.0)
    cum_vol = vol.cumsum()
    if float(vol.sum()) > 0:
        vwap_s = (tp * vol).cumsum() / cum_vol.replace(0.0, float("nan"))
        vwap_s = vwap_s.fillna(tp.expanding().mean())
    else:
        vwap_s = tp.expanding().mean()

    spot = float(close.iloc[-1])
    last_open = float(df["open"].iloc[-1])
    prev_bar_close = float(close.iloc[-2]) if len(df) >= 2 else spot
    prev_vwap = float(vwap_s.iloc[-2]) if len(vwap_s) >= 2 else float(vwap_s.iloc[-1])
    vwap_val = float(vwap_s.iloc[-1])
    ema_9 = float(ema_9_s.iloc[-1])
    ema_20 = float(ema_20_s.iloc[-1])
    ema_50 = float(ema_50_s.iloc[-1])
    rsi_14 = float(rsi_s.iloc[-1])

    # Previous trading session close (prefer 1d prev_close when supplied)
    prev_sessions = df[df["session_date"] < latest_date]
    prev_close_5m = float(prev_sessions["close"].iloc[-1]) if len(prev_sessions) > 0 else float(today_df["open"].iloc[0])
    prev_close = float(fallback_prev_close) if (fallback_prev_close and float(fallback_prev_close) > 0) else prev_close_5m
    chg_pct = ((spot - prev_close) / max(prev_close, 1e-6)) * 100.0

    # 15-min Opening Range Breakout (first 3 completed 5m bars)
    bars_today = int(len(today_df))
    orb_df = today_df.head(3)
    orb_high = round(float(orb_df["high"].max()), 2)
    orb_low = round(float(orb_df["low"].min()), 2)
    orb_ready = bars_today >= 4
    post_orb_df = today_df.iloc[3:] if bars_today >= 4 else today_df.iloc[0:0]
    post_orb_high = round(float(post_orb_df["high"].max()), 2) if len(post_orb_df) > 0 else 0.0
    post_orb_low = round(float(post_orb_df["low"].min()), 2) if len(post_orb_df) > 0 else 0.0

    # Intraday swing S/R (use today's session once >= 6 bars, otherwise recent 24x5m = ~2h window)
    swing_df = today_df if bars_today >= 6 else df.tail(24)
    intraday_high = round(float(swing_df["high"].max()), 2)
    intraday_low = round(float(swing_df["low"].min()), 2)
    # Exclude the latest bar when computing breakout reference so a live breakout bar can clear it
    prior_swing = swing_df.iloc[:-1] if len(swing_df) >= 4 else swing_df
    swing_res_price = round(float(prior_swing["high"].max()), 2)
    swing_sup_price = round(float(prior_swing["low"].min()), 2)
    if swing_res_price <= swing_sup_price:
        swing_res_price = round(float((macro_res or {}).get("price") or spot * 1.004), 2)
        swing_sup_price = round(float((macro_sup or {}).get("price") or spot * 0.996), 2)

    # Recent 6-bar (30m) extremes so resistance tests never suffer amnesia after restarts/pullbacks
    recent_window = today_df.tail(6) if len(today_df) >= 2 else df.tail(6)
    recent_high_6 = round(float(recent_window["high"].max()), 2)
    recent_low_6 = round(float(recent_window["low"].min()), 2)
    # Recent 3-bar (15m) extremes for trend-day EMA9/EMA20 pullback continuation re-entries
    recent_window_3 = today_df.tail(3) if len(today_df) >= 2 else df.tail(3)
    recent_high_3 = round(float(recent_window_3["high"].max()), 2)
    recent_low_3 = round(float(recent_window_3["low"].min()), 2)

    # 2-bar VWAP/TWAP cross memory so 2-confirmation checks don't miss a cross at bar boundary
    prev_bars_count = min(2, max(0, len(today_df) - 1))
    recent_above_vwap_2 = False
    recent_below_vwap_2 = False
    if prev_bars_count > 0:
        for idx_back in range(1, prev_bars_count + 1):
            c_i = float(today_df["close"].iloc[-1 - idx_back])
            v_i = float(vwap_s.iloc[-1 - idx_back])
            if c_i >= v_i:
                recent_above_vwap_2 = True
            if c_i <= v_i:
                recent_below_vwap_2 = True
    else:
        recent_above_vwap_2 = prev_bar_close >= prev_vwap
        recent_below_vwap_2 = prev_bar_close <= prev_vwap

    # Responsive intraday trend score (-3 to +3)
    score = 0
    if spot > ema_9 and ema_9 >= ema_20:
        score += 1
    elif spot < ema_9 and ema_9 <= ema_20:
        score -= 1
    if spot > vwap_val:
        score += 1
    elif spot < vwap_val:
        score -= 1
    if rsi_14 >= 56.0:
        score += 1
    elif rsi_14 <= 44.0:
        score -= 1
    score = max(-3, min(3, int(score)))

    # Keep 5m intraday bar history with indicators for timeframe-matched Meta-Labeling ML
    df["ema_20"] = ema_20_s
    df["ema_50"] = ema_50_s
    df["rsi_14"] = rsi_s
    meta_5m = df.tail(180)
    meta_bars = [
        {
            "date": r["dt"].strftime("%Y-%m-%d %H:%M"),
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": int(max(0.0, float(r["volume"]))),
            "ema_20": float(r["ema_20"]),
            "ema_50": float(r["ema_50"]),
            "rsi_14": float(r["rsi_14"]),
        }
        for _, r in meta_5m.iterrows()
    ]
    return {
        "signal_timeframe": "5m",
        "spot": round(spot, 2),
        "prev_close": round(prev_close, 2),
        "change_pct": round(chg_pct, 3),
        "atr_14": round(max(atr_14, 0.5), 2),
        "rsi_14": round(rsi_14, 2),
        "ema_9": round(ema_9, 2),
        "ema_20": round(ema_20, 2),
        "ema_50": round(ema_50, 2),
        "trend_score": score,
        "next_resistance": {
            "price": swing_res_price,
            "distance_pct": round(((swing_res_price - spot) / max(spot, 1e-6)) * 100.0, 2),
            "source": "5m_swing",
        },
        "next_support": {
            "price": swing_sup_price,
            "distance_pct": round(((spot - swing_sup_price) / max(spot, 1e-6)) * 100.0, 2),
            "source": "5m_swing",
        },
        "intraday": {
            "timeframe": "5m",
            "session_date": latest_date,
            "bars_today": bars_today,
            "vwap": round(vwap_val, 2),
            "prev_vwap": round(prev_vwap, 2),
            "prev_bar_close": round(prev_bar_close, 2),
            "recent_above_vwap_2": recent_above_vwap_2,
            "recent_below_vwap_2": recent_below_vwap_2,
            "last_open": round(last_open, 2),
            "last_close": round(spot, 2),
            "ema_9": round(ema_9, 2),
            "orb_high": orb_high,
            "orb_low": orb_low,
            "orb_ready": orb_ready,
            "post_orb_high": post_orb_high,
            "post_orb_low": post_orb_low,
            "intraday_high": intraday_high,
            "intraday_low": intraday_low,
            "recent_high_6": recent_high_6,
            "recent_low_6": recent_low_6,
            "recent_high_3": recent_high_3,
            "recent_low_3": recent_low_3,
            "macro_resistance": round(float((macro_res or {}).get("price") or 0), 2) if macro_res else None,
            "macro_support": round(float((macro_sup or {}).get("price") or 0), 2) if macro_sup else None,
            "vwap_mode": "VWAP" if float(vol.sum()) > 0 else "TWAP",
        },
        "meta_bars": meta_bars,
        "recent_5m_count": int(len(meta_bars)),
    }


def _enrich_snapshot_yfinance_5m(symbol: str, snap: dict[str, Any]) -> dict[str, Any]:
    """Automatically enrich Yahoo Live snapshots with 5m intraday triggers (falls back cleanly to 1d)."""
    try:
        import yfinance as yf

        hist_5m = yf.Ticker(symbol).history(period="5d", interval="5m", auto_adjust=False)
        if hist_5m is None or hist_5m.empty:
            return snap
        hist_5m = hist_5m.reset_index()
        ctx_5m = _compute_intraday_5m_context(
            hist_5m,
            fallback_prev_close=snap.get("prev_close"),
            macro_res=snap.get("next_resistance"),
            macro_sup=snap.get("next_support"),
        )
        if not ctx_5m:
            return snap
        out = dict(snap)
        out["daily_atr_14"] = float(snap.get("atr_14") or 0.0)
        out["macro_resistance"] = snap.get("next_resistance")
        out["macro_support"] = snap.get("next_support")
        for key in ("spot", "prev_close", "change_pct", "atr_14", "rsi_14", "ema_20", "ema_50", "trend_score", "next_resistance", "next_support", "signal_timeframe", "intraday", "meta_bars"):
            out[key] = ctx_5m[key]
        out["note"] = f"{snap.get('note', '')} | 5m intraday active (VWAP {ctx_5m['intraday']['vwap']:.2f})".strip(" |")
        return out
    except Exception:
        return snap


def _snapshot_from_user_5paisa(client: Any, symbol: str, selected_expiry: str = "") -> Optional[dict[str, Any]]:
    from engine.broker_5paisa import _resolve_scrip, _fetch_historical_http, _response_is_session_error, IST
    from engine.levels import compute_indicators, analyze_levels
    from engine.data_loader import infer_round_step
    import pandas as pd

    info = _resolve_scrip(client, symbol)
    end_dt = datetime.now(IST)
    start_dt = end_dt - timedelta(days=180)
    client, raw_df = _fetch_historical_http(
        client,
        info["exch"],
        info["seg"],
        int(info["scrip_code"]),
        "1d",
        start_dt.strftime("%Y-%m-%d"),
        end_dt.strftime("%Y-%m-%d"),
    )
    if raw_df is None or raw_df.empty or len(raw_df) < 25:
        return None
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw_df["Datetime"], errors="coerce").dt.strftime("%Y-%m-%d"),
            "open": pd.to_numeric(raw_df["Open"], errors="coerce"),
            "high": pd.to_numeric(raw_df["High"], errors="coerce"),
            "low": pd.to_numeric(raw_df["Low"], errors="coerce"),
            "close": pd.to_numeric(raw_df["Close"], errors="coerce"),
            "volume": pd.to_numeric(raw_df["Volume"], errors="coerce").fillna(0).astype(int),
        }
    ).dropna()
    df_ind = compute_indicators(df)
    spot = float(df_ind["close"].iloc[-1])
    levels = analyze_levels(df_ind, round_step=infer_round_step(spot, symbol))

    # Fetch live 5paisa option chain so Auto-Switch analyzes real LTP, OI, IV, PCR & walls
    option_chain: list[dict[str, Any]] = []
    live_expiries: list[dict[str, Any]] = []
    pcr_overall = 1.0
    atm_iv = 0.16
    option_chain_error = None
    try:
        live_expiries = get_live_expiries_5paisa(client, symbol)
        if not live_expiries:
            option_chain_error = "No active 5paisa option expiries returned."
        else:
            target_exp = str(selected_expiry or "").strip()
            chosen_entry = next((e for e in live_expiries if e["date"] == target_exp), None) if target_exp else live_expiries[0]
            if chosen_entry is None:
                chosen_entry = live_expiries[0]
            oc_resp = client.get_option_chain(info["exch"], info["opt_symbol"], chosen_entry["ms"])
            if _response_is_session_error(oc_resp):
                raise RuntimeError("5paisa session invalid while fetching option chain.")
            options_raw = (oc_resp or {}).get("Options") or (oc_resp or {}).get("body", {}).get("Options") or []
            grouped: dict[float, dict[str, Any]] = {}
            total_call_oi = 0
            total_put_oi = 0
            for item in options_raw:
                strike_v = float(item.get("StrikeRate", 0) or 0)
                if strike_v <= 0:
                    continue
                cp = str(item.get("CPType", "")).upper()
                row = grouped.setdefault(
                    strike_v,
                    {
                        "strike": strike_v,
                        "call_oi": 0,
                        "call_chg_oi": 0,
                        "call_iv": 0.0,
                        "call_ltp": 0.0,
                        "call_volume": 0,
                        "call_scrip_code": None,
                        "put_oi": 0,
                        "put_chg_oi": 0,
                        "put_iv": 0.0,
                        "put_ltp": 0.0,
                        "put_volume": 0,
                        "put_scrip_code": None,
                    },
                )
                prefix = "call" if cp == "CE" else ("put" if cp == "PE" else None)
                if prefix:
                    oi_val = int(item.get("OpenInterest", 0) or 0)
                    row[f"{prefix}_oi"] = oi_val
                    row[f"{prefix}_chg_oi"] = int(item.get("ChangeInOI", 0) or 0)
                    row[f"{prefix}_ltp"] = float(item.get("LastRate", 0) or 0)
                    row[f"{prefix}_iv"] = float(item.get("IV", 0) or 0)
                    row[f"{prefix}_volume"] = int(item.get("Volume", 0) or 0)
                    sc_val = item.get("ScripCode")
                    if sc_val:
                        try:
                            row[f"{prefix}_scrip_code"] = int(sc_val)
                        except (TypeError, ValueError):
                            pass
                    if prefix == "call":
                        total_call_oi += oi_val
                    else:
                        total_put_oi += oi_val
            if grouped:
                option_chain = sorted(grouped.values(), key=lambda x: x["strike"])
                if total_call_oi > 0:
                    pcr_overall = round(total_put_oi / float(total_call_oi), 3)
                atm_row = min(option_chain, key=lambda r: abs(float(r["strike"]) - spot))
                raw_ivs = [v for v in (float(atm_row.get("call_iv") or 0), float(atm_row.get("put_iv") or 0)) if v > 0]
                if raw_ivs:
                    mean_iv = sum(raw_ivs) / len(raw_ivs)
                    atm_iv = max(0.08, min(1.20, mean_iv / 100.0 if mean_iv > 1.5 else mean_iv))
            else:
                option_chain_error = "5paisa returned an empty option chain."
    except Exception as exc:
        option_chain_error = str(exc)

    # Automatically overlay 5m intraday signals (VWAP/TWAP, 15m ORB, EMA9/20, RSI, intraday swing S/R)
    # while keeping 1d candles for macro S/R pivots and daily ATR scaling. Fails open cleanly to 1d.
    ctx_5m = None
    try:
        start_5m = (end_dt - timedelta(days=10)).strftime("%Y-%m-%d")
        end_5m = end_dt.strftime("%Y-%m-%d")
        client, raw_5m = _fetch_historical_http(
            client,
            info["exch"],
            info["seg"],
            int(info["scrip_code"]),
            "5m",
            start_5m,
            end_5m,
        )
        ctx_5m = _compute_intraday_5m_context(
            raw_5m,
            fallback_prev_close=float(levels["prev_close"]),
            macro_res=levels.get("next_resistance"),
            macro_sup=levels.get("next_support"),
        )
    except Exception:
        ctx_5m = None

    chain_note = f"{len(option_chain)} strikes, PCR {pcr_overall:.2f}, IV {atm_iv * 100:.1f}%" if option_chain else f"option chain unavailable ({option_chain_error})"
    tf_label = "5m intraday" if ctx_5m else "1d daily"
    vwap_note = f", {ctx_5m['intraday']['vwap_mode']} {ctx_5m['intraday']['vwap']:.2f}" if ctx_5m else ""
    return {
        "spot": float(ctx_5m["spot"]) if ctx_5m else float(levels["spot"]),
        "prev_close": float(ctx_5m["prev_close"]) if ctx_5m else float(levels["prev_close"]),
        "change_pct": float(ctx_5m["change_pct"]) if ctx_5m else float(levels["change_pct"]),
        "atr_14": float(ctx_5m["atr_14"]) if ctx_5m else float(levels["atr_14"]),
        "daily_atr_14": float(levels["atr_14"]),
        "rsi_14": float(ctx_5m["rsi_14"]) if ctx_5m else float(levels["indicators"]["rsi_14"]),
        "ema_20": float(ctx_5m["ema_20"]) if ctx_5m else float(levels["indicators"]["ema_20"]),
        "ema_50": float(ctx_5m["ema_50"]) if ctx_5m else float(levels["indicators"]["ema_50"]),
        "trend_score": int(ctx_5m["trend_score"]) if ctx_5m else int(levels["trend_score"]),
        "iv": round(atm_iv, 4),
        "next_resistance": ctx_5m["next_resistance"] if ctx_5m else levels.get("next_resistance"),
        "macro_resistance": levels.get("next_resistance"),
        "resistance_zones": levels.get("resistance_zones", []),
        "next_support": ctx_5m["next_support"] if ctx_5m else levels.get("next_support"),
        "macro_support": levels.get("next_support"),
        "support_zones": levels.get("support_zones", []),
        "signal_timeframe": "5m" if ctx_5m else "1d",
        "intraday": ctx_5m["intraday"] if ctx_5m else None,
        "meta_bars": ctx_5m["meta_bars"] if ctx_5m else None,
        "pcr_overall": pcr_overall,
        "option_chain": option_chain,
        "option_chain_error": option_chain_error,
        "live_expiries": live_expiries,
        "history_bars": [
            {
                "date": str(r["date"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": int(r["volume"]),
                "ema_20": float(r["ema_20"]),
                "ema_50": float(r["ema_50"]),
                "rsi_14": float(r["rsi_14"]),
            }
            for _, r in df_ind.tail(120).iterrows()
        ],
        "engine_mode": "5paisa_live",
        "is_simulated": False,
        "options_is_demo": len(option_chain) == 0,
        "fallback_notice": None,
        "note": f"Live 5paisa snapshot ({tf_label}{vwap_note} · {len(df)}d macro · {chain_note}).",
    }


def get_live_expiries_5paisa(client: Any, symbol: str) -> list[dict[str, Any]]:
    """Return sorted active exchange expiries from 5paisa in IST (skipping past dates)."""
    from engine.broker_5paisa import _resolve_scrip, _extract_expiry_ms, _response_is_session_error, IST

    info = _resolve_scrip(client, symbol)
    expiry_resp = client.get_expiry(info["exch"], info["opt_symbol"])
    if _response_is_session_error(expiry_resp):
        raise RuntimeError("5paisa session invalid while fetching option expiries.")
    expiry_list = (expiry_resp or {}).get("Expiry") or (expiry_resp or {}).get("body", {}).get("Expiry") or []
    today_ist = datetime.now(IST).date()
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for entry in expiry_list:
        ms = _extract_expiry_ms(entry.get("ExpiryDate", ""))
        if not ms:
            continue
        dt_ist = datetime.fromtimestamp(ms / 1000.0, tz=IST)
        if dt_ist.date() < today_ist:
            continue
        date_str = dt_ist.strftime("%Y-%m-%d")
        if date_str in seen:
            continue
        seen.add(date_str)
        dte = float(max(1, (dt_ist.date() - today_ist).days))
        out.append({
            "date": date_str,
            "label": dt_ist.strftime("%d %b %Y"),
            "dte": dte,
            "ms": int(ms),
        })
    out.sort(key=lambda e: e["date"])
    return out


def _resolve_option_item_5paisa(
    client: Any,
    symbol: str,
    strike: float,
    option_type: str,
    expiry_date: str = "",
) -> Optional[dict[str, Any]]:
    """Lookup NSE Derivative option row (ScripCode + LastRate) on 5paisa matching expiry & strike."""
    from engine.broker_5paisa import _resolve_scrip, _response_is_session_error

    info = _resolve_scrip(client, symbol)
    expiries = get_live_expiries_5paisa(client, symbol)
    if not expiries:
        return None

    target_exp = str(expiry_date or "").strip()
    chosen_ms = None
    if target_exp:
        for entry in expiries:
            if entry["date"] == target_exp:
                chosen_ms = entry["ms"]
                break
        if chosen_ms is None:
            avail = ", ".join(e["date"] for e in expiries[:5])
            raise RuntimeError(
                f"Requested expiry {target_exp} not found in active 5paisa expiries for {info['opt_symbol']}."
                + (f" Available: {avail}" if avail else "")
            )
    else:
        chosen_ms = expiries[0]["ms"]

    oc_resp = client.get_option_chain(info["exch"], info["opt_symbol"], chosen_ms)
    if _response_is_session_error(oc_resp):
        raise RuntimeError("5paisa session invalid while fetching option chain.")
    options_raw = (oc_resp or {}).get("Options") or (oc_resp or {}).get("body", {}).get("Options") or []
    target_cp = option_type.upper()
    best_item = None
    best_diff = float("inf")
    for item in options_raw:
        if str(item.get("CPType", "")).upper() != target_cp:
            continue
        item_strike = float(item.get("StrikeRate", 0) or 0)
        diff = abs(item_strike - float(strike))
        if diff < best_diff and item.get("ScripCode"):
            best_diff = diff
            best_item = item
    return best_item


def _resolve_option_scrip_5paisa(client: Any, symbol: str, strike: float, option_type: str, expiry_date: str) -> Optional[int]:
    """Lookup NSE Derivative scrip code on 5paisa option chain matching expiry & strike."""
    item = _resolve_option_item_5paisa(client, symbol, strike, option_type, expiry_date)
    return int(item["ScripCode"]) if item and item.get("ScripCode") else None


def estimate_dynamic_thresholds_from_atr(
    spot: float,
    atr: float,
    fallback_bo: float = 15.0,
    fallback_rej: float = 25.0,
    fallback_band: float = 20.0,
) -> tuple[float, float, float]:
    """Scale breakout buffer, rejection drop, and resistance test band dynamically from underlying ATR."""
    if spot <= 0 or atr <= 0:
        return round(fallback_bo, 2), round(fallback_rej, 2), round(fallback_band, 2)
    bo_buf = min(max(atr * 0.10, spot * 0.0005, 0.50), max(spot * 0.005, 15.0))
    rej_drop = min(max(atr * 0.22, spot * 0.0012, 2.00), max(spot * 0.012, 35.0))
    test_band = min(max(atr * 0.18, spot * 0.0010, 0.75), max(spot * 0.008, 25.0))
    return round(bo_buf, 2), round(rej_drop, 2), round(test_band, 2)


def estimate_intraday_thresholds_from_atr(
    spot: float,
    atr_5m: float,
    fallback_bo: float = 8.0,
    fallback_rej: float = 12.0,
    fallback_band: float = 12.0,
) -> tuple[float, float, float]:
    """Scale realistic intraday breakout/rejection/test buffers from 5m ATR."""
    if spot <= 0 or atr_5m <= 0:
        return round(fallback_bo, 2), round(fallback_rej, 2), round(fallback_band, 2)
    bo_buf = min(max(atr_5m * 0.25, spot * 0.0002, 4.0), max(spot * 0.0008, 16.0))
    rej_drop = min(max(atr_5m * 0.40, spot * 0.00035, 6.0), max(spot * 0.0012, 24.0))
    test_band = min(max(atr_5m * 0.45, spot * 0.0004, 8.0), max(spot * 0.0014, 24.0))
    return round(bo_buf, 2), round(rej_drop, 2), round(test_band, 2)


def _check_news_gate(symbol: str, target_side: str, enabled: bool) -> tuple[bool, dict[str, Any]]:
    """Optional news sentiment filter inspired by option_trader_v1.py (blocks counter-news or spikes)."""
    if not enabled:
        return True, {"signal": "DISABLED", "score": 0.0, "count": 0, "is_spike": False}
    try:
        from engine.news_sentiment import analyze_news_sentiment

        res = analyze_news_sentiment(symbol=symbol, max_items=10, use_finbert=False, allow_live=True)
        lbl = str(res.get("label") or "Neutral").upper()
        raw_score = res.get("overall_score") if res.get("overall_score") is not None else res.get("compound_score", 0.0)
        raw_count = res.get("article_count") if res.get("article_count") is not None else res.get("total_articles", 0)
        score = float(raw_score or 0.0)
        count = int(raw_count or 0)
        is_spike = count >= 8 and abs(score) >= 0.45
        state = {"signal": lbl, "score": round(score, 3), "count": count, "is_spike": is_spike}
        if is_spike:
            return False, state
        if target_side == "CE" and "BEAR" in lbl:
            return False, state
        if target_side == "PE" and "BULL" in lbl:
            return False, state
        return True, state
    except Exception:
        return True, {"signal": "UNAVAILABLE", "score": 0.0, "count": 0, "is_spike": False}


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(40.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-40.0, x))
    return z / (1.0 + z)


def classify_market_regime(
    spot: float,
    prev_close: float,
    chg_pct: float,
    atr: float,
    rsi: float,
    ema20: float,
    ema50: float,
    trend_score: int,
    iv: float,
    symbol: str,
    enabled: bool = False,
) -> dict[str, Any]:
    """Statistical regime classifier: TRENDING_BULL, TRENDING_BEAR, RANGE_BOUND, or HIGH_VOL_SHOCK."""
    is_index = symbol.upper().startswith("^") or symbol.upper() in ("NIFTY", "NIFTY50", "BANKNIFTY", "FINNIFTY")
    atr_pct = (atr / max(spot, 1e-6)) * 100.0
    shock_atr = 1.8 if is_index else 3.2
    shock_iv = 0.30 if is_index else 0.45
    ema_spread_pct = ((ema20 - ema50) / max(spot, 1e-6)) * 100.0
    trend_strength = abs(trend_score) + (1 if abs(chg_pct) >= 0.35 else 0) + (1 if abs(ema_spread_pct) >= 0.25 else 0)

    if atr_pct >= shock_atr or iv >= shock_iv or abs(chg_pct) >= 2.2:
        state = "HIGH_VOL_SHOCK"
        allow_breakout = False
        allow_reversion = False
        summary = f"Volatility shock (ATR {atr_pct:.2f}%, IV {iv * 100:.1f}%, move {chg_pct:+.2f}%) — pause new directional entries."
    elif (trend_score >= 2 or (trend_score >= 1 and spot >= ema20 >= ema50 and chg_pct >= 0.20)) and rsi >= 48.0:
        state = "TRENDING_BULL"
        allow_breakout = True
        allow_reversion = False
        summary = f"Bullish trend regime (score {trend_score}, EMA20>=EMA50, RSI {rsi:.1f}) — favor CE breakouts & pullbacks."
    elif (trend_score <= -2 or (trend_score <= -1 and spot <= ema20 <= ema50 and chg_pct <= -0.20)) and rsi <= 52.0:
        state = "TRENDING_BEAR"
        allow_breakout = True
        allow_reversion = False
        summary = f"Bearish trend regime (score {trend_score}, EMA20<=EMA50, RSI {rsi:.1f}) — favor PE breakdowns & trend."
    else:
        state = "RANGE_BOUND"
        allow_breakout = False
        allow_reversion = True
        summary = f"Range-bound regime (score {trend_score}, ATR {atr_pct:.2f}%, RSI {rsi:.1f}) — skip breakouts, allow rejections/bounces."

    return {
        "enabled": bool(enabled),
        "state": state,
        "atr_pct": round(atr_pct, 3),
        "iv": round(iv, 4),
        "ema_spread_pct": round(ema_spread_pct, 3),
        "trend_strength": int(trend_strength),
        "allow_breakout": allow_breakout,
        "allow_reversion": allow_reversion,
        "allowed": True,
        "summary": summary,
    }


def _check_regime_gate(
    regime: dict[str, Any],
    target_side: str,
    signal_kind: str,
    allow_counter_fade: bool = False,
) -> tuple[bool, str]:
    """Enforce regime-based strategy routing when Regime Filter is enabled."""
    if not regime.get("enabled"):
        return True, ""
    state = regime.get("state", "RANGE_BOUND")
    if state == "HIGH_VOL_SHOCK":
        return False, f"Blocked {target_side} by Regime Filter (HIGH_VOL_SHOCK: ATR {regime['atr_pct']:.2f}%, IV {regime['iv'] * 100:.1f}%)."
    if state == "RANGE_BOUND" and signal_kind in ("BREAKOUT", "TREND_CE", "TREND_PE", "BREAKDOWN", "ORB_BREAKOUT_CE", "ORB_BREAKDOWN_PE"):
        return False, f"Blocked {signal_kind} by Regime Filter (RANGE_BOUND skips breakout/trend entries to avoid whipsaws)."
    if state == "TRENDING_BULL" and target_side == "PE" and not allow_counter_fade and signal_kind not in ("BREAKDOWN", "ORB_BREAKDOWN_PE", "FAILED_BREAKOUT_PE", "SHARP_REJECTION_PE"):
        return False, f"Blocked counter-trend PE ({signal_kind}) by Regime Filter (TRENDING_BULL)."
    if state == "TRENDING_BEAR" and target_side == "CE" and not allow_counter_fade and signal_kind not in ("BREAKOUT", "ORB_BREAKOUT_CE", "FAILED_BREAKDOWN_CE"):
        return False, f"Blocked counter-trend CE ({signal_kind}) by Regime Filter (TRENDING_BEAR)."
    return True, ""


def compute_triple_barrier_plan(
    spot: float,
    atr: float,
    stop_loss_pct: float,
    target_pct: float,
    horizon_bars: int,
    target_side: Optional[str],
    enabled: bool = False,
    resistance_price: Optional[float] = None,
    support_price: Optional[float] = None,
) -> dict[str, Any]:
    """Construct Triple-Barrier Take-Profit, Stop-Loss, and vertical Time-Expiry barriers."""
    h_bars = max(2, min(60, int(horizon_bars or 10)))
    max_hold_minutes = h_bars * 15
    sl_p = max(2.0, float(stop_loss_pct or 15.0))
    tgt_p = max(5.0, float(target_pct or 28.0))
    rr = round(tgt_p / max(sl_p, 1e-6), 2)

    # Underlying spot barrier projections: daily ATR scaled to intraday horizon (~25 fifteen-minute bars per NSE session)
    atr_move = max(spot * 0.0025, atr * math.sqrt(max(0.08, h_bars / 25.0)))
    upper_mult = max(0.55, min(1.80, (tgt_p / 28.0) * 1.00))
    lower_mult = max(0.35, min(1.30, (sl_p / 15.0) * 0.68))
    raw_up_dist = atr_move * upper_mult
    dn_dist = atr_move * lower_mult
    min_reward = dn_dist * 1.10
    target_capped_at = None

    if target_side == "PE":
        spot_tp = round(max(1.0, spot - raw_up_dist), 2)
        if support_price and support_price > 0 and (spot - min_reward) >= support_price > spot_tp:
            spot_tp = round(float(support_price), 2)
            target_capped_at = "S1"
        spot_sl = round(spot + dn_dist, 2)
    else:
        spot_tp = round(spot + raw_up_dist, 2)
        if resistance_price and resistance_price > 0 and (spot + min_reward) <= resistance_price < spot_tp:
            spot_tp = round(float(resistance_price), 2)
            target_capped_at = "R1"
        spot_sl = round(max(1.0, spot - dn_dist), 2)

    cap_note = f" (spot TP capped at {target_capped_at})" if target_capped_at else ""
    return {
        "enabled": bool(enabled),
        "horizon_bars": h_bars,
        "max_hold_minutes": max_hold_minutes,
        "sl_pct": round(sl_p, 2),
        "target_pct": round(tgt_p, 2),
        "reward_risk": rr,
        "spot_tp_barrier": spot_tp,
        "spot_sl_barrier": spot_sl,
        "target_capped_at": target_capped_at,
        "barrier_note": f"TP +{tgt_p:.1f}% / SL -{sl_p:.1f}% / Time-Stop {h_bars} bars ({max_hold_minutes}m), R:R {rr:.2f}{cap_note}",
    }


def _train_sklearn_triple_barrier_prob(
    history_bars: list[dict[str, Any]],
    target_side: str,
    sl_pct: float,
    tgt_pct: float,
    horizon_bars: int,
    use_triple_barrier: bool,
    is_intraday: bool = False,
) -> Optional[dict[str, Any]]:
    """Train a strictly chronological sklearn meta-classifier on historical OHLCV bars when available."""
    if not history_bars or len(history_bars) < 48:
        return None
    try:
        import numpy as np
        import pandas as pd
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception:
        return None

    try:
        df = pd.DataFrame(history_bars).copy()
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
        if len(df) < 48:
            return None

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        ema20 = pd.to_numeric(df.get("ema_20"), errors="coerce") if "ema_20" in df.columns else close.ewm(span=20, adjust=False).mean()
        ema50 = pd.to_numeric(df.get("ema_50"), errors="coerce") if "ema_50" in df.columns else close.ewm(span=50, adjust=False).mean()
        rsi = pd.to_numeric(df.get("rsi_14"), errors="coerce") if "rsi_14" in df.columns else pd.Series(50.0, index=df.index)

        tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14, min_periods=1).mean()

        feats = pd.DataFrame(index=df.index)
        feats["ret_1"] = close.pct_change(1).fillna(0.0)
        feats["ret_3"] = close.pct_change(3).fillna(0.0)
        feats["ret_5"] = close.pct_change(5).fillna(0.0)
        feats["dist_ema20"] = ((close - ema20) / close).fillna(0.0)
        feats["dist_ema50"] = ((close - ema50) / close).fillna(0.0)
        feats["ema_spread"] = ((ema20 - ema50) / close).fillna(0.0)
        feats["rsi_norm"] = ((rsi - 50.0) / 50.0).fillna(0.0)
        feats["atr_pct"] = (atr / close).fillna(0.01)
        bar_rng = (high - low).replace(0.0, np.nan)
        feats["body_ratio"] = ((close - df["open"]) / bar_rng).fillna(0.0).clip(-1.0, 1.0)
        feats = feats.replace([np.inf, -np.inf], 0.0)

        h = (
            max(3, min(12, int(horizon_bars if use_triple_barrier else 6)))
            if is_intraday
            else max(3, min(15, int(horizon_bars if use_triple_barrier else 5)))
        )
        # Convert option-level SL/TGT into realistic underlying spot barrier ratios
        up_mult = max(0.8, min(2.5, (tgt_pct / 45.0) * 1.2))
        dn_mult = max(0.6, min(2.0, (sl_pct / 25.0) * 0.9))

        labels = np.full(len(df), -1, dtype=int)
        sign = 1.0 if target_side == "CE" else -1.0
        closes_arr = close.to_numpy()
        highs_arr = high.to_numpy()
        lows_arr = low.to_numpy()
        atr_arr = atr.to_numpy()
        atr_floor_pct = 0.0004 if is_intraday else 0.005

        for i in range(len(df) - h):
            entry = closes_arr[i]
            cur_atr = max(entry * atr_floor_pct, atr_arr[i])
            if sign > 0:
                tp_lvl = entry + cur_atr * up_mult
                sl_lvl = entry - cur_atr * dn_mult
            else:
                tp_lvl = entry - cur_atr * up_mult
                sl_lvl = entry + cur_atr * dn_mult

            outcome = None
            for j in range(i + 1, min(len(df), i + 1 + h)):
                hit_tp = (highs_arr[j] >= tp_lvl) if sign > 0 else (lows_arr[j] <= tp_lvl)
                hit_sl = (lows_arr[j] <= sl_lvl) if sign > 0 else (highs_arr[j] >= sl_lvl)
                if hit_tp and not hit_sl:
                    outcome = 1
                    break
                if hit_sl and not hit_tp:
                    outcome = 0
                    break
                if hit_tp and hit_sl:
                    outcome = 0
                    break
            if outcome is None:
                ret_h = sign * (closes_arr[i + h] - entry) / max(entry, 1e-6)
                outcome = 1 if ret_h > 0 else 0
            labels[i] = outcome

        valid_mask = labels >= 0
        X_train = feats.to_numpy()[valid_mask]
        y_train = labels[valid_mask]
        if len(y_train) < 35 or len(np.unique(y_train)) < 2:
            return None

        tf_suffix = "_5m" if is_intraday else ""
        if len(y_train) >= 65:
            model_name = ("sklearn_gb_triple_barrier" if use_triple_barrier else "sklearn_gb_meta") + tf_suffix
            clf = GradientBoostingClassifier(n_estimators=70, max_depth=2, learning_rate=0.06, subsample=0.85, random_state=42)
        else:
            model_name = ("sklearn_logreg_triple_barrier" if use_triple_barrier else "sklearn_logreg_meta") + tf_suffix
            lr_params = inspect.signature(LogisticRegression.__init__).parameters
            lr_clf = (
                LogisticRegression(alpha=1.0 / 0.8, max_iter=500, random_state=42)
                if "alpha" in lr_params
                else LogisticRegression(C=0.8, max_iter=500, random_state=42)
            )
            clf = Pipeline([("scaler", StandardScaler()), ("clf", lr_clf)])

        # Strictly chronological walk-forward OOF AUC
        oof_preds = []
        oof_true = []
        tscv = TimeSeriesSplit(n_splits=3)
        for tr_idx, va_idx in tscv.split(X_train):
            if len(np.unique(y_train[tr_idx])) < 2:
                continue
            clf.fit(X_train[tr_idx], y_train[tr_idx])
            oof_preds.extend(clf.predict_proba(X_train[va_idx])[:, 1].tolist())
            oof_true.extend(y_train[va_idx].tolist())

        cv_auc = 0.5
        if len(set(oof_true)) >= 2:
            try:
                cv_auc = round(float(roc_auc_score(oof_true, oof_preds)), 3)
            except Exception:
                cv_auc = 0.5

        clf.fit(X_train, y_train)
        prob_now = float(clf.predict_proba(feats.to_numpy()[-1:])[0, 1])
        return {
            "win_prob": round(max(0.05, min(0.95, prob_now)), 4),
            "model": model_name,
            "sample_count": int(len(y_train)),
            "cv_auc": cv_auc,
        }
    except Exception:
        return None


def score_meta_label(
    snap: dict[str, Any],
    target_side: Optional[str],
    signal_kind: str,
    regime: dict[str, Any],
    tb_plan: dict[str, Any],
    min_prob: float,
    enabled: bool,
    use_triple_barrier: bool,
) -> dict[str, Any]:
    """Meta-labeling probability gate layered on top of primary breakout/rejection rules."""
    threshold = max(0.35, min(0.90, float(min_prob or 0.55)))
    side = target_side or ("CE" if float(snap.get("change_pct", 0.0)) >= 0 else "PE")
    trend_score = int(snap.get("trend_score", 0))
    rsi = float(snap.get("rsi_14", 50.0))
    pcr = float(snap.get("pcr_overall", 1.0))
    chg_pct = float(snap.get("change_pct", 0.0))
    atr_pct = float(regime.get("atr_pct", 1.0))
    reg_state = regime.get("state", "RANGE_BOUND")

    res_dist = 0.8
    sup_dist = 0.8
    if snap.get("next_resistance") and snap.get("spot"):
        res_dist = abs(((float(snap["next_resistance"]["price"]) - float(snap["spot"])) / max(float(snap["spot"]), 1.0)) * 100.0)
    if snap.get("next_support") and snap.get("spot"):
        sup_dist = abs(((float(snap["spot"]) - float(snap["next_support"]["price"])) / max(float(snap["spot"]), 1.0)) * 100.0)

    # 1) Prefer real sklearn triple-barrier meta-classifier trained on timeframe-matched bars
    use_5m_meta = str(snap.get("signal_timeframe") or "1d") == "5m" and bool(snap.get("meta_bars"))
    meta_bars = (snap.get("meta_bars") if use_5m_meta else snap.get("history_bars")) or []
    sk_out = _train_sklearn_triple_barrier_prob(
        meta_bars,
        side,
        float(tb_plan.get("sl_pct", 25.0)),
        float(tb_plan.get("target_pct", 45.0)),
        int(tb_plan.get("horizon_bars", 10)),
        use_triple_barrier,
        is_intraday=use_5m_meta,
    )
    if sk_out:
        win_prob = sk_out["win_prob"]
        model = sk_out["model"]
        sample_count = sk_out["sample_count"]
        cv_auc = sk_out["cv_auc"]
    else:
        # 2) Pure-stdlib calibrated logistic meta-scorer (works cleanly before venv setup)
        dir_sign = 1.0 if side == "CE" else -1.0
        trend_align = max(-3.0, min(3.0, dir_sign * trend_score)) * 0.28
        mom_align = max(-1.5, min(1.5, dir_sign * chg_pct * 1.4)) * 0.22
        pcr_align = max(-1.0, min(1.0, dir_sign * (pcr - 1.0) * 3.0)) * 0.22
        headroom = (res_dist if side == "CE" else sup_dist)
        headroom_score = (0.28 if headroom >= 0.55 else (-0.22 if headroom < 0.20 else 0.05))
        rsi_score = 0.0
        if side == "CE":
            rsi_score = 0.22 if (35 <= rsi <= 68) else (-0.28 if rsi > 74 else 0.05)
        else:
            rsi_score = 0.22 if (32 <= rsi <= 65) else (-0.28 if rsi < 26 else 0.05)
        regime_adj = 0.0
        if reg_state == "HIGH_VOL_SHOCK":
            regime_adj = -0.75
        elif (reg_state == "TRENDING_BULL" and side == "CE") or (reg_state == "TRENDING_BEAR" and side == "PE"):
            regime_adj = 0.28
        elif reg_state == "RANGE_BOUND" and signal_kind in ("REJECTION", "SUPPORT_BOUNCE"):
            regime_adj = 0.20
        elif reg_state == "RANGE_BOUND" and signal_kind in ("BREAKOUT", "TREND_CE", "TREND_PE", "BREAKDOWN"):
            regime_adj = -0.25
        # Triple-barrier R:R adjustment (higher target requires slightly higher conviction)
        rr = float(tb_plan.get("reward_risk", 1.8))
        rr_adj = -0.06 * max(0.0, rr - 1.6) if use_triple_barrier else 0.0
        vol_adj = -0.20 if atr_pct > 2.2 else (0.08 if atr_pct < 1.1 else 0.0)

        logit = 0.08 + trend_align + mom_align + pcr_align + headroom_score + rsi_score + regime_adj + rr_adj + vol_adj
        # Lightly blend existing ml_summary direction probability if analyze.py produced one
        ml_sum = snap.get("ml_summary") or {}
        base_ml_prob = None
        ml_auc = None
        if isinstance(ml_sum, dict):
            raw_p_up = ml_sum.get("next_day_prob_up")
            ens = ml_sum.get("ensemble") if isinstance(ml_sum.get("ensemble"), dict) else {}
            if raw_p_up is None and ens.get("live_prob_up_pct") is not None:
                try:
                    raw_p_up = float(ens["live_prob_up_pct"]) / 100.0
                except (TypeError, ValueError):
                    raw_p_up = None
            if raw_p_up is not None:
                try:
                    p_up = float(raw_p_up)
                    if p_up > 1.0:
                        p_up = p_up / 100.0
                    p_up = max(0.01, min(0.99, p_up))
                    base_ml_prob = p_up if side == "CE" else (1.0 - p_up)
                except (TypeError, ValueError):
                    base_ml_prob = None
            raw_auc = ml_sum.get("best_auc") if ml_sum.get("best_auc") is not None else ens.get("roc_auc")
            if raw_auc is not None:
                try:
                    ml_auc = float(raw_auc)
                except (TypeError, ValueError):
                    ml_auc = None

        raw_prob = _sigmoid(logit)
        if base_ml_prob is not None:
            win_prob = round(max(0.05, min(0.95, 0.55 * base_ml_prob + 0.45 * raw_prob)), 4)
            model = "hybrid_ml_meta_triple_barrier" if use_triple_barrier else "hybrid_ml_meta"
            cv_auc = ml_auc if ml_auc is not None else 0.5
        else:
            win_prob = round(max(0.05, min(0.95, raw_prob)), 4)
            model = "stdlib_logistic_triple_barrier" if use_triple_barrier else "stdlib_logistic_meta"
            cv_auc = None
        sample_count = len(snap.get("history_bars") or [])

    passed = True if not enabled else (win_prob >= threshold)
    summary = (
        f"Win prob {win_prob * 100:.1f}% vs min {threshold * 100:.0f}% ({'PASS' if passed else 'FILTERED'}, {model})"
        if enabled
        else f"Disabled (est. win prob {win_prob * 100:.1f}%, {model})"
    )
    return {
        "enabled": bool(enabled),
        "win_prob": win_prob,
        "min_prob": round(threshold, 3),
        "passed": bool(passed),
        "model": model,
        "sample_count": int(sample_count),
        "cv_auc": cv_auc,
        "summary": summary,
    }


def compute_vol_aware_sizing(
    base_lots: int,
    lot_size: int,
    est_premium: float,
    equity: float,
    risk_per_trade_pct: float,
    base_sl_pct: float,
    base_tgt_pct: float,
    atr_pct: float,
    iv: float,
    symbol: str,
    regime: dict[str, Any],
    meta_label: dict[str, Any],
    enabled: bool = False,
    signal_tf: str = "1d",
) -> dict[str, Any]:
    """Scale lot count inversely with volatility/confidence and adapt SL/TGT dynamically."""
    lots_cap = max(1, int(base_lots or 1))
    ls = max(1, int(lot_size or 75))
    eq = max(1000.0, float(equity or 100000.0))
    risk_pct = max(0.25, min(10.0, float(risk_per_trade_pct or 1.0)))
    sl0 = max(2.0, float(base_sl_pct or 25.0))
    tgt0 = max(5.0, float(base_tgt_pct or 45.0))
    prem = max(1.0, float(est_premium or 100.0))

    if not enabled:
        risk_budget = eq * (risk_pct / 100.0)
        loss_per_lot = max(1.0, prem * ls * (sl0 / 100.0))
        return {
            "enabled": False,
            "base_lots": lots_cap,
            "recommended_lots": lots_cap,
            "effective_stop_loss_pct": round(sl0, 2),
            "effective_target_pct": round(tgt0, 2),
            "risk_per_trade_pct": round(risk_pct, 2),
            "vol_ratio": 1.0,
            "risk_budget": round(risk_budget, 2),
            "est_loss_per_lot": round(loss_per_lot, 2),
            "risk_budget_exceeded": bool(loss_per_lot > risk_budget),
            "summary": f"Fixed {lots_cap} lot(s) · SL {sl0:.1f}% / TGT {tgt0:.1f}%",
        }

    is_index = symbol.upper().startswith("^") or symbol.upper() in ("NIFTY", "NIFTY50", "BANKNIFTY", "FINNIFTY")
    baseline_atr = 0.95 if is_index else 1.75
    baseline_iv = 0.16 if is_index else 0.24
    atr_ratio = max(0.55, min(2.2, float(atr_pct or baseline_atr) / baseline_atr))
    iv_ratio = max(0.65, min(2.0, float(iv or baseline_iv) / baseline_iv))
    vol_ratio = max(0.65, min(1.85, 0.60 * atr_ratio + 0.40 * iv_ratio))

    # Dynamic SL/TGT: slightly wider stop in noisy regimes to prevent whipsaw, keeping healthy R:R
    sl_scale = max(0.80, min(1.45, 0.70 + 0.30 * vol_ratio))
    eff_sl_pct = round(max(5.0, min(75.0, sl0 * sl_scale)), 2)
    min_rr = 1.15 if signal_tf == "5m" else 1.35
    base_rr = max(min_rr, tgt0 / max(sl0, 1e-6))
    eff_tgt_pct = round(max(eff_sl_pct * min_rr, min(250.0, eff_sl_pct * base_rr)), 2)
    if signal_tf == "5m":
        eff_tgt_pct = round(min(eff_tgt_pct, max(tgt0, tgt0 * 1.10)), 2)

    # Inverse-vol + risk-budget + confidence sizing (never exceeds user's configured max lots or risk budget)
    risk_budget = eq * (risk_pct / 100.0)
    loss_per_lot = max(1.0, prem * ls * (eff_sl_pct / 100.0))
    budget_lots = risk_budget / loss_per_lot
    inv_vol_factor = min(1.0, 1.0 / max(0.85, vol_ratio))
    conf_factor = 1.0
    if meta_label.get("enabled"):
        wp = float(meta_label.get("win_prob", 0.55))
        conf_factor = 1.0 if wp >= 0.65 else (0.75 if wp >= 0.55 else 0.50)
    if regime.get("state") == "HIGH_VOL_SHOCK":
        conf_factor = min(conf_factor, 0.50)

    raw_lots = min(float(lots_cap), budget_lots) * inv_vol_factor * conf_factor
    risk_budget_exceeded = bool(loss_per_lot > risk_budget)
    if risk_budget_exceeded:
        rec_lots = 0
        summary = (
            f"0/{lots_cap} lot(s) [RISK_BUDGET_BLOCK] · "
            f"1-lot SL risk ~₹{loss_per_lot:,.0f} exceeds budget ₹{risk_budget:,.0f} "
            f"({risk_pct:.2f}% of ₹{eq:,.0f}) · Dyn SL {eff_sl_pct:.1f}% / TGT {eff_tgt_pct:.1f}%"
        )
    else:
        max_affordable_lots = max(1, min(lots_cap, int(math.floor(budget_lots))))
        rec_lots = max(1, min(max_affordable_lots, int(math.floor(raw_lots + 0.15))))
        summary = (
            f"{rec_lots}/{lots_cap} lot(s) (vol×{vol_ratio:.2f}) · "
            f"Dyn SL {eff_sl_pct:.1f}% / TGT {eff_tgt_pct:.1f}% · "
            f"Budget ₹{risk_budget:,.0f} (~₹{loss_per_lot:,.0f}/lot)"
        )
    return {
        "enabled": True,
        "base_lots": lots_cap,
        "recommended_lots": rec_lots,
        "effective_stop_loss_pct": eff_sl_pct,
        "effective_target_pct": eff_tgt_pct,
        "risk_per_trade_pct": round(risk_pct, 2),
        "vol_ratio": round(vol_ratio, 3),
        "risk_budget": round(risk_budget, 2),
        "est_loss_per_lot": round(loss_per_lot, 2),
        "risk_budget_exceeded": risk_budget_exceeded,
        "summary": summary,
    }


def analyze_option_contract(
    snap: dict[str, Any],
    symbol: str,
    source: str,
    spot: float,
    strike: float,
    option_type: str,
    expiry: str,
    dte: float,
    atm_iv: float,
    target_pct: float,
    signal_kind: str = "",
    atr: float = 0.0,
    room_pts: Optional[float] = None,
    chg_pct: Optional[float] = None,
    intraday_ctx: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Analyze the candidate CE/PE option contract's LTP, OI buildup, CE/PE pin, IV, PCR, OI walls & Greeks."""
    chain = snap.get("option_chain") or []
    opt_type = option_type.upper()
    opp_type = "PE" if opt_type == "CE" else "CE"
    prefix = "call" if opt_type == "CE" else "put"
    opp_prefix = "put" if opt_type == "CE" else "call"
    pcr = float(snap.get("pcr_overall", 1.0) or 1.0)
    is_index = symbol.upper().startswith("^") or symbol.upper() in ("NIFTY", "NIFTY50", "BANKNIFTY", "FINNIFTY")
    spot_chg_pct = float(chg_pct if chg_pct is not None else snap.get("change_pct", 0.0) or 0.0)
    strike_step = infer_strike_step(spot, symbol)

    matched_row = None
    best_diff = float("inf")
    for row in chain:
        try:
            diff = abs(float(row.get("strike", 0)) - float(strike))
        except (TypeError, ValueError):
            continue
        if diff < best_diff:
            best_diff = diff
            matched_row = row
    if matched_row is not None and best_diff > max(1.0, strike_step * 0.55):
        matched_row = None

    chain_ltp = float(matched_row.get(f"{prefix}_ltp", 0) or 0) if matched_row else 0.0
    oi = int(matched_row.get(f"{prefix}_oi", 0) or 0) if matched_row else 0
    chg_oi = int(matched_row.get(f"{prefix}_chg_oi", 0) or 0) if matched_row else 0
    opp_oi = int(matched_row.get(f"{opp_prefix}_oi", 0) or 0) if matched_row else 0
    opp_chg_oi = int(matched_row.get(f"{opp_prefix}_chg_oi", 0) or 0) if matched_row else 0
    volume = int(matched_row.get(f"{prefix}_volume", 0) or 0) if matched_row else 0
    raw_row_iv = float(matched_row.get(f"{prefix}_iv", 0) or 0) if matched_row else 0.0
    if raw_row_iv > 0:
        contract_iv = max(0.05, min(1.50, raw_row_iv / 100.0 if raw_row_iv > 1.5 else raw_row_iv))
    else:
        contract_iv = max(0.05, min(1.50, float(atm_iv or 0.16)))

    ltp_source = "chain" if chain_ltp > 0 else "bs_est"
    ltp = round(chain_ltp, 2) if chain_ltp > 0 else black_scholes_price(spot, strike, opt_type, dte, contract_iv)
    greeks = black_scholes_greeks(spot, strike, opt_type, dte, contract_iv)
    delta = greeks["delta"]
    theta_per_day = greeks["theta_per_day"]
    theta_pct_per_day = round(abs(theta_per_day) / max(ltp, 0.01) * 100.0, 2)
    req_spot_move_pts = round((ltp * (max(5.0, float(target_pct or 28.0)) / 100.0)) / max(abs(delta), 0.15), 1)

    # Identify dominant OI walls from the option chain
    chain_has_oi = any((int(r.get("call_oi", 0) or 0) > 0 or int(r.get("put_oi", 0) or 0) > 0) for r in chain)
    call_wall_strike = None
    call_wall_oi = 0
    put_wall_strike = None
    put_wall_oi = 0
    avg_call_oi = 0.0
    avg_put_oi = 0.0
    if chain_has_oi:
        call_above = [r for r in chain if float(r.get("strike", 0) or 0) >= spot and int(r.get("call_oi", 0) or 0) > 0]
        put_below = [r for r in chain if float(r.get("strike", 0) or 0) <= spot and int(r.get("put_oi", 0) or 0) > 0]
        if call_above:
            top_c = max(call_above, key=lambda r: int(r.get("call_oi", 0) or 0))
            call_wall_strike = float(top_c["strike"])
            call_wall_oi = int(top_c["call_oi"])
            avg_call_oi = sum(int(r.get("call_oi", 0) or 0) for r in call_above) / len(call_above)
        if put_below:
            top_p = max(put_below, key=lambda r: int(r.get("put_oi", 0) or 0))
            put_wall_strike = float(top_p["strike"])
            put_wall_oi = int(top_p["put_oi"])
            avg_put_oi = sum(int(r.get("put_oi", 0) or 0) for r in put_below) / len(put_below)

    # Classify OI buildup using BOTH price direction and opposing-leg fresh OI (distinguishes Long Buildup vs Short Buildup vs Straddle Pin)
    near_atm = abs(spot - float(strike)) / max(spot, 1.0) * 100.0 <= 0.25
    fresh_writing_ratio = (chg_oi / max(1.0, float(oi))) if oi > 0 else 0.0
    opp_fresh_ratio = (opp_chg_oi / max(1.0, float(opp_oi))) if opp_oi > 0 else 0.0
    # Normalize fresh-OI threshold near expiry where ATM rollover naturally swells intraday OI change
    writing_ratio_thresh = 0.60 if dte <= 1 else (0.50 if dte <= 2 else 0.45)
    move_with_side = (spot_chg_pct >= 0.15) if opt_type == "CE" else (spot_chg_pct <= -0.15)
    daily_move_with_side = move_with_side
    move_against_side = (spot_chg_pct <= -0.15) if opt_type == "CE" else (spot_chg_pct >= 0.15)
    intraday_note = ""
    if isinstance(intraday_ctx, dict) and intraday_ctx:
        id_atr = float(intraday_ctx.get("atr_14") or 0.0)
        id_ema9 = float(intraday_ctx.get("ema_9") or 0.0)
        id_last_open = float(intraday_ctx.get("last_open") or 0.0)
        id_peak = max((float(intraday_ctx.get(k) or 0.0) for k in ("post_orb_high", "recent_high_6", "recent_high_3")), default=0.0)
        trough_vals = [float(intraday_ctx.get(k) or 0.0) for k in ("post_orb_low", "recent_low_6", "recent_low_3") if float(intraday_ctx.get(k) or 0.0) > 0]
        id_trough = min(trough_vals) if trough_vals else 0.0
        pullback_thresh = max(20.0, id_atr * 1.2)
        intraday_bear_pb = bool(
            (id_peak > 0 and (id_peak - spot) >= pullback_thresh and ((id_ema9 > 0 and spot < id_ema9) or (id_last_open > 0 and spot < id_last_open)))
            or (id_ema9 > 0 and spot < id_ema9 and id_last_open > 0 and spot < id_last_open)
        )
        intraday_bull_bounce = bool(
            (id_trough > 0 and (spot - id_trough) >= pullback_thresh and ((id_ema9 > 0 and spot > id_ema9) or (id_last_open > 0 and spot > id_last_open)))
            or (id_ema9 > 0 and spot > id_ema9 and id_last_open > 0 and spot > id_last_open)
        )
        if opt_type == "CE" and intraday_bear_pb:
            move_with_side = False
            move_against_side = True
            intraday_note = "intraday_pb"
        elif opt_type == "PE" and intraday_bull_bounce:
            move_with_side = False
            move_against_side = True
            intraday_note = "intraday_bounce"
        elif opt_type == "PE" and intraday_bear_pb and not move_with_side:
            move_with_side = True
            move_against_side = False
            intraday_note = "intraday_drop"
        elif opt_type == "CE" and intraday_bull_bounce and not move_with_side:
            move_with_side = True
            move_against_side = False
            intraday_note = "intraday_reclaim"

    is_straddle_pin = (
        chain_has_oi
        and near_atm
        and oi >= 100000
        and opp_oi >= 100000
        and chg_oi > 0
        and opp_chg_oi > 0
        and (min(chg_oi, opp_chg_oi) / max(chg_oi, opp_chg_oi)) >= 0.45
        and max(fresh_writing_ratio, opp_fresh_ratio) >= 0.35
    )

    if is_straddle_pin:
        buildup_type = "STRADDLE_PIN"
    elif chg_oi > 0 and move_with_side:
        buildup_type = "LONG_BUILDUP"
    elif chg_oi > 0:
        buildup_type = "SHORT_BUILDUP"
    elif chg_oi < 0 and move_with_side:
        buildup_type = "SHORT_COVERING"
    elif chg_oi < 0 and move_against_side:
        buildup_type = "LONG_UNWINDING"
    else:
        buildup_type = "NEUTRAL"

    # Prepare actionable alternate expiry & ITM1 strike suggestion when near-expiry theta is steep
    suggested_expiry = None
    suggested_expiry_dte = None
    for exp_item in snap.get("live_expiries") or []:
        if str(exp_item.get("date", "")) > str(expiry) and float(exp_item.get("dte", 0) or 0) >= 3:
            suggested_expiry = str(exp_item["date"])
            suggested_expiry_dte = float(exp_item["dte"])
            break
    if not suggested_expiry and dte <= 2:
        try:
            cur_exp_dt = datetime.strptime(str(expiry), "%Y-%m-%d").date()
            next_dt = cur_exp_dt + timedelta(days=7)
            suggested_expiry = next_dt.strftime("%Y-%m-%d")
            suggested_expiry_dte = round(float(dte) + 7.0, 0)
        except Exception:
            suggested_expiry = None
    suggested_strike = round(float(strike) - strike_step, 2) if opt_type == "CE" else round(float(strike) + strike_step, 2)

    # Option-level entry gates
    passed = True
    block_kind = None
    block_reason = ""
    if source == "5paisa" and not chain:
        passed = False
        block_kind = "OPTION_CHAIN_MISSING"
        err = snap.get("option_chain_error") or "no chain data returned"
        block_reason = f"Live 5paisa option chain unavailable ({err}); refusing blind entry."
    elif source == "5paisa" and ltp_source != "chain":
        passed = False
        block_kind = "OPTION_NO_LTP"
        block_reason = f"No live 5paisa LTP found for {strike:g} {opt_type} ({expiry}); refusing estimated-premium entry."
    elif chain_has_oi and oi < 100 and volume < 10:
        passed = False
        block_kind = "OPTION_ILLIQUID"
        block_reason = f"Selected {strike:g} {opt_type} is illiquid (OI {oi}, Vol {volume})."
    elif opt_type == "CE" and pcr < 0.65:
        passed = False
        block_kind = "OPTION_PCR_CONFLICT"
        block_reason = f"Option chain PCR {pcr:.2f} is heavily bearish (< 0.65); skipping CE entry."
    elif opt_type == "PE" and pcr > 1.45:
        passed = False
        block_kind = "OPTION_PCR_CONFLICT"
        block_reason = f"Option chain PCR {pcr:.2f} is heavily bullish (> 1.45); skipping PE entry."
    elif contract_iv > (0.55 if is_index else 0.85):
        passed = False
        block_kind = "OPTION_IV_HIGH"
        block_reason = f"Contract IV {contract_iv * 100:.1f}% is elevated (crush risk)."
    elif (
        opt_type == "CE"
        and signal_kind not in ("BREAKOUT",)
        and call_wall_strike is not None
        and avg_call_oi > 0
        and call_wall_oi >= avg_call_oi * 1.6
        and 0 <= ((call_wall_strike - spot) / max(spot, 1.0)) * 100.0 <= 0.15
    ):
        passed = False
        block_kind = "OPTION_CALL_WALL"
        block_reason = f"Spot sits right below heavy Call OI wall at {call_wall_strike:g} (OI {call_wall_oi:,})."
    elif (
        opt_type == "PE"
        and signal_kind not in ("BREAKDOWN",)
        and put_wall_strike is not None
        and avg_put_oi > 0
        and put_wall_oi >= avg_put_oi * 1.6
        and 0 <= ((spot - put_wall_strike) / max(spot, 1.0)) * 100.0 <= 0.15
    ):
        passed = False
        block_kind = "OPTION_PUT_WALL"
        block_reason = f"Spot sits right above heavy Put OI wall at {put_wall_strike:g} (OI {put_wall_oi:,})."
    elif (
        signal_kind not in ("BREAKOUT", "BREAKDOWN")
        and is_straddle_pin
        and (not daily_move_with_side or intraday_note in ("intraday_drop", "intraday_reclaim"))
    ):
        passed = False
        block_kind = "OPTION_STRADDLE_PIN"
        block_reason = (
            f"Two-sided straddle pin at ATM {strike:g} ({opt_type} chg {chg_oi:+,} vs {opp_type} chg {opp_chg_oi:+,}, spot {spot_chg_pct:+.2f}%) — "
            f"wait for clean breakout/breakdown."
        )
    elif (
        signal_kind not in ("BREAKOUT", "BREAKDOWN")
        and chain_has_oi
        and near_atm
        and oi >= 100000
        and fresh_writing_ratio >= writing_ratio_thresh
        and buildup_type == "SHORT_BUILDUP"
    ):
        passed = False
        block_kind = "OPTION_WRITING_WALL"
        block_reason = (
            f"Short buildup at ATM {strike:g} {opt_type} (chg {chg_oi:+,} / {fresh_writing_ratio * 100:.0f}% vs {writing_ratio_thresh * 100:.0f}% thresh at {dte:g} DTE, "
            f"spot {spot_chg_pct:+.2f}%) — writers defending this level."
        )
    elif (dte <= 1 and theta_pct_per_day > 35.0) or (dte <= 2 and theta_pct_per_day > 28.0):
        passed = False
        block_kind = "OPTION_THETA_HIGH"
        alt_exp_txt = f"{suggested_expiry} (~{suggested_expiry_dte:g} DTE)" if suggested_expiry else "next weekly expiry"
        block_reason = (
            f"Near-expiry theta decay too steep ({theta_pct_per_day:.1f}%/day, Θ {theta_per_day:.2f} at {dte:g} DTE). "
            f"Try {alt_exp_txt} or ITM1 ({suggested_strike:g} {opt_type})."
        )
    elif atr > 0 and req_spot_move_pts > atr * 1.10:
        passed = False
        block_kind = "OPTION_TARGET_UNREACHABLE"
        block_reason = f"Target +{target_pct:.0f}% needs {req_spot_move_pts:.0f} pts (>1.1× daily ATR {atr:.0f}); lower target % or pick higher-delta strike."
    elif (
        room_pts is not None
        and room_pts > 0
        and signal_kind not in ("BREAKOUT", "BREAKDOWN", "ORB_BREAKOUT_CE", "ORB_BREAKDOWN_PE", "FAILED_BREAKOUT_PE", "FAILED_BREAKDOWN_CE", "PULLBACK_PE", "PULLBACK_CE")
        and req_spot_move_pts > room_pts * 1.35
    ):
        passed = False
        block_kind = "OPTION_TARGET_UNREACHABLE"
        block_reason = f"Target +{target_pct:.0f}% needs {req_spot_move_pts:.0f} pts, exceeding room to nearby S/R ({room_pts:.0f} pts)."

    oi_txt = f"OI {oi:,}" + (f" (chg {chg_oi:+,})" if chg_oi else "") if chain_has_oi else "OI n/a"
    opp_txt = f" vs {opp_type} chg {opp_chg_oi:+,}" if (chain_has_oi and opp_chg_oi) else ""
    vol_txt = f"Vol {volume:,}" if volume > 0 else ""
    buildup_label = f"{buildup_type}·{intraday_note}" if intraday_note else buildup_type
    summary = (
        f"Opt {strike:g} {opt_type} [{buildup_label}] · LTP ₹{ltp:.2f} ({ltp_source}) · IV {contract_iv * 100:.1f}% · "
        f"PCR {pcr:.2f} · {oi_txt}{opp_txt}"
        + (f" · {vol_txt}" if vol_txt else "")
        + f" · Δ {delta:+.2f} · Θ {theta_per_day:.2f}/d ({theta_pct_per_day:.0f}%/d) · Need {req_spot_move_pts:.0f} pts for +{target_pct:.0f}% TGT"
    )
    return {
        "passed": passed,
        "block_kind": block_kind,
        "block_reason": block_reason,
        "buildup_type": buildup_type,
        "ltp": ltp,
        "ltp_source": ltp_source,
        "oi": oi,
        "chg_oi": chg_oi,
        "opp_oi": opp_oi,
        "opp_chg_oi": opp_chg_oi,
        "volume": volume,
        "iv": round(contract_iv, 4),
        "pcr_overall": round(pcr, 3),
        "delta": delta,
        "theta_per_day": theta_per_day,
        "theta_pct_per_day": theta_pct_per_day,
        "required_spot_move_pts": req_spot_move_pts,
        "call_wall_strike": call_wall_strike,
        "put_wall_strike": put_wall_strike,
        "suggested_expiry": suggested_expiry,
        "suggested_strike": suggested_strike,
        "chain_available": bool(chain),
        "summary": summary,
    }


AUTO_SWITCH_PROFILES: dict[str, dict[str, float | int]] = {
    "CONSERVATIVE": {
        "slope_thresh": 0.30,
        "min_score_delta": 1,
        "min_score_floor": 2,
        "atr_buf_mult": 1.35,
        "res_buf_mult": 1.35,
        "rsi_bounce_max": 36.0,
        "breakdown_score_req": -2,
        "meta_prob_shift": 0.05,
        "sl_mult": 1.00,
        "tgt_mult": 1.00,
        "risk_mult": 1.00,
    },
    "NEUTRAL": {
        "slope_thresh": 0.15,
        "min_score_delta": 0,
        "min_score_floor": 0,
        "atr_buf_mult": 1.00,
        "res_buf_mult": 1.00,
        "rsi_bounce_max": 44.0,
        "breakdown_score_req": -1,
        "meta_prob_shift": 0.0,
        "sl_mult": 1.00,
        "tgt_mult": 1.00,
        "risk_mult": 1.00,
    },
    "AGGRESSIVE": {
        "slope_thresh": 0.05,
        "min_score_delta": -1,
        "min_score_floor": 0,
        "atr_buf_mult": 0.70,
        "res_buf_mult": 0.65,
        "rsi_bounce_max": 52.0,
        "breakdown_score_req": 0,
        "meta_prob_shift": -0.05,
        "sl_mult": 1.00,
        "tgt_mult": 1.00,
        "risk_mult": 1.00,
    },
}


def _lookup_chain_leg(
    chain: list[dict[str, Any]],
    strike: float,
    opt_type: str,
    spot: float,
    dte: float,
    atm_iv: float,
    symbol: str,
    expiry: str,
    strike_step: float,
) -> dict[str, Any]:
    """Resolve leg LTP, IV, Greeks, OI, and scrip_code from live chain (or Black-Scholes fallback)."""
    opt = opt_type.upper()
    prefix = "call" if opt == "CE" else "put"
    matched = None
    best_diff = float("inf")
    for row in (chain or []):
        try:
            diff = abs(float(row.get("strike", 0) or 0) - float(strike))
        except (TypeError, ValueError):
            continue
        if diff < best_diff:
            best_diff = diff
            matched = row
    if matched is not None and best_diff > max(1.0, strike_step * 0.55):
        matched = None

    chain_ltp = float(matched.get(f"{prefix}_ltp", 0) or 0) if matched else 0.0
    raw_iv = float(matched.get(f"{prefix}_iv", 0) or 0) if matched else 0.0
    leg_iv = max(0.05, min(1.50, (raw_iv / 100.0 if raw_iv > 1.5 else raw_iv) if raw_iv > 0 else float(atm_iv or 0.16)))
    ltp = round(chain_ltp, 2) if chain_ltp > 0 else round(black_scholes_price(spot, strike, opt, dte, leg_iv), 2)
    greeks = black_scholes_greeks(spot, strike, opt, dte, leg_iv)
    sc_raw = matched.get(f"{prefix}_scrip_code") if matched else None
    scrip_code = int(sc_raw) if sc_raw and str(sc_raw).isdigit() and int(sc_raw) > 0 else None
    return {
        "option_type": opt,
        "strike": round(float(strike), 2),
        "expiry": expiry,
        "dte": round(float(dte), 2),
        "contract_symbol": make_contract_symbol(symbol, expiry, strike, opt),
        "ltp": ltp,
        "ltp_source": "chain" if chain_ltp > 0 else "bs_est",
        "iv": round(leg_iv, 4),
        "delta": round(float(greeks["delta"]), 3),
        "theta_per_day": round(float(greeks["theta_per_day"]), 2),
        "oi": int(matched.get(f"{prefix}_oi", 0) or 0) if matched else 0,
        "scrip_code": scrip_code,
    }


def _pick_short_strike_by_delta(
    spot: float,
    opt_type: str,
    target_delta: float,
    strike_step: float,
    dte: float,
    iv: float,
    anchor_level: Optional[float] = None,
    wall_strike: Optional[float] = None,
) -> float:
    """Pick an OTM short strike targeting target_delta, anchored outside ORB/OI walls when nearby."""
    opt = opt_type.upper()
    atm = round(spot / strike_step) * strike_step
    min_otm_pts = max(strike_step, round((spot * 0.004) / strike_step) * strike_step)
    best_k = atm + min_otm_pts if opt == "CE" else atm - min_otm_pts
    best_err = float("inf")
    tgt_d = max(0.10, min(0.38, float(target_delta or 0.22)))

    for step_idx in range(1, 14):
        cand = atm + step_idx * strike_step if opt == "CE" else atm - step_idx * strike_step
        if opt == "CE" and cand < spot + min_otm_pts * 0.75:
            continue
        if opt == "PE" and cand > spot - min_otm_pts * 0.75:
            continue
        d = abs(float(black_scholes_greeks(spot, cand, opt, dte, iv)["delta"]))
        err = abs(d - tgt_d)
        if err < best_err:
            best_err = err
            best_k = cand

    # Respect ORB boundary if slightly further OTM (keeps short strike outside opening range)
    if anchor_level is not None and anchor_level > 0:
        if opt == "CE" and anchor_level > best_k and (anchor_level - best_k) <= strike_step * 2.5:
            best_k = math.ceil(anchor_level / strike_step) * strike_step
        elif opt == "PE" and anchor_level < best_k and (best_k - anchor_level) <= strike_step * 2.5:
            best_k = math.floor(anchor_level / strike_step) * strike_step

    # Snap onto heavy institutional OI wall when within 2 strike steps further OTM
    if wall_strike is not None and wall_strike > 0:
        if opt == "CE" and best_k <= wall_strike <= best_k + strike_step * 2.0:
            best_k = float(wall_strike)
        elif opt == "PE" and best_k - strike_step * 2.0 <= wall_strike <= best_k:
            best_k = float(wall_strike)

    return round(float(best_k), 2)


def build_credit_spread_plan(
    *,
    spread_type: str,
    snap: dict[str, Any],
    symbol: str,
    source: str,
    spot: float,
    expiry: str,
    dte: float,
    iv: float,
    strike_step: float,
    lot_size: int,
    lots: int,
    wing_width_pts: float = 200.0,
    short_delta: float = 0.22,
    profit_target_pct: float = 55.0,
    sl_credit_mult: float = 1.5,
    anchor_level: Optional[float] = None,
    wall_strike: Optional[float] = None,
) -> dict[str, Any]:
    """Build a 2-leg defined-risk Credit Spread ordered SEBI Hedge-First ([BUY HEDGE, SELL SHORT])."""
    chain = snap.get("option_chain") or []
    is_call_spread = spread_type == "BEAR_CALL_SPREAD"
    opt_type = "CE" if is_call_spread else "PE"
    width = max(strike_step * 2.0, round(float(wing_width_pts or 200.0) / strike_step) * strike_step)
    short_k = _pick_short_strike_by_delta(
        spot, opt_type, short_delta, strike_step, dte, iv,
        anchor_level=anchor_level, wall_strike=wall_strike,
    )
    hedge_k = round(short_k + width if is_call_spread else max(strike_step, short_k - width), 2)

    short_leg = _lookup_chain_leg(chain, short_k, opt_type, spot, dte, iv, symbol, expiry, strike_step)
    hedge_leg = _lookup_chain_leg(chain, hedge_k, opt_type, spot, dte, iv, symbol, expiry, strike_step)
    qty = max(1, int(lots or 1)) * max(1, int(lot_size or 65))
    net_credit = round(float(short_leg["ltp"]) - float(hedge_leg["ltp"]), 2)
    max_loss_unit = round(max(1.0, width - max(0.0, net_credit)), 2)
    max_profit_rs = round(max(0.0, net_credit) * qty, 2)
    max_loss_rs = round(max_loss_unit * qty, 2)
    target_profit_rs = round(max_profit_rs * (max(20.0, min(90.0, float(profit_target_pct or 55.0))) / 100.0), 2)
    sl_loss_rs = round(min(max_loss_rs, max_profit_rs * max(0.5, min(3.5, float(sl_credit_mult or 1.5)))), 2)
    breakeven = round(short_k + net_credit if is_call_spread else short_k - net_credit, 2)
    credit_ratio = round(net_credit / max(width, 1.0), 3)

    passed = True
    block_reason = ""
    if source == "5paisa" and not chain:
        passed = False
        block_reason = "Live 5paisa option chain unavailable; refusing blind credit spread entry."
    elif net_credit < 6.0 or credit_ratio < 0.04:
        passed = False
        block_reason = f"Net credit too thin (₹{net_credit:.2f} on {width:g}pt width, {credit_ratio * 100:.1f}%); wait for better premium."

    # Strictly SEBI Hedge-First order: BUY wing FIRST, SELL short leg SECOND
    legs = [
        {**hedge_leg, "side": "BUY", "leg_role": "HEDGE_LEG", "lots": lots, "lot_size": lot_size, "quantity": qty},
        {**short_leg, "side": "SELL", "leg_role": "SHORT_LEG", "lots": lots, "lot_size": lot_size, "quantity": qty},
    ]
    summary = (
        f"{spread_type}: SELL {short_k:g} {opt_type} (₹{short_leg['ltp']:.1f}, Δ {short_leg['delta']:+.2f}) / "
        f"BUY {hedge_k:g} {opt_type} (₹{hedge_leg['ltp']:.1f}) · Net Cr ₹{net_credit:.1f} "
        f"(Max Profit ₹{max_profit_rs:,.0f} / Max Loss ₹{max_loss_rs:,.0f} / BE {breakeven:g})"
    )
    return {
        "passed": passed,
        "block_reason": block_reason,
        "spread_type": spread_type,
        "expiry": expiry,
        "dte": round(float(dte), 2),
        "wing_width_pts": width,
        "short_strike": short_k,
        "hedge_strike": hedge_k,
        "option_type": opt_type,
        "net_credit": net_credit,
        "max_profit_rs": max_profit_rs,
        "max_loss_rs": max_loss_rs,
        "target_profit_rs": target_profit_rs,
        "sl_loss_rs": sl_loss_rs,
        "profit_target_pct": round(float(profit_target_pct or 55.0), 1),
        "sl_credit_mult": round(float(sl_credit_mult or 1.5), 2),
        "breakeven": breakeven,
        "credit_width_ratio": credit_ratio,
        "legs": legs,
        "summary": summary,
    }


def build_iron_condor_plan(
    *,
    snap: dict[str, Any],
    symbol: str,
    source: str,
    spot: float,
    expiry: str,
    dte: float,
    iv: float,
    strike_step: float,
    lot_size: int,
    lots: int,
    wing_width_pts: float = 200.0,
    short_delta: float = 0.18,
    profit_target_pct: float = 45.0,
    sl_credit_mult: float = 1.5,
    orb_high: Optional[float] = None,
    orb_low: Optional[float] = None,
    call_wall: Optional[float] = None,
    put_wall: Optional[float] = None,
) -> dict[str, Any]:
    """Build a 4-leg defined-risk Range Iron Condor ordered SEBI Hedge-First ([BUY CE, BUY PE, SELL CE, SELL PE])."""
    ic_delta = min(0.20, max(0.12, float(short_delta or 0.18)))
    ce_part = build_credit_spread_plan(
        spread_type="BEAR_CALL_SPREAD", snap=snap, symbol=symbol, source=source, spot=spot,
        expiry=expiry, dte=dte, iv=iv, strike_step=strike_step, lot_size=lot_size, lots=lots,
        wing_width_pts=wing_width_pts, short_delta=ic_delta, profit_target_pct=profit_target_pct,
        sl_credit_mult=sl_credit_mult, anchor_level=orb_high, wall_strike=call_wall,
    )
    pe_part = build_credit_spread_plan(
        spread_type="BULL_PUT_SPREAD", snap=snap, symbol=symbol, source=source, spot=spot,
        expiry=expiry, dte=dte, iv=iv, strike_step=strike_step, lot_size=lot_size, lots=lots,
        wing_width_pts=wing_width_pts, short_delta=ic_delta, profit_target_pct=profit_target_pct,
        sl_credit_mult=sl_credit_mult, anchor_level=orb_low, wall_strike=put_wall,
    )
    qty = max(1, int(lots or 1)) * max(1, int(lot_size or 65))
    width = ce_part["wing_width_pts"]
    net_credit = round(float(ce_part["net_credit"]) + float(pe_part["net_credit"]), 2)
    max_profit_rs = round(max(0.0, net_credit) * qty, 2)
    max_loss_rs = round(max(1.0, width - max(0.0, net_credit)) * qty, 2)
    target_profit_rs = round(max_profit_rs * (max(20.0, min(85.0, float(profit_target_pct or 45.0))) / 100.0), 2)
    sl_loss_rs = round(min(max_loss_rs, max_profit_rs * max(0.5, min(3.5, float(sl_credit_mult or 1.5)))), 2)
    upper_be = round(float(ce_part["short_strike"]) + net_credit, 2)
    lower_be = round(float(pe_part["short_strike"]) - net_credit, 2)

    passed = True
    block_reason = ""
    if source == "5paisa" and not (snap.get("option_chain") or []):
        passed = False
        block_reason = "Live 5paisa option chain unavailable; refusing blind Iron Condor entry."
    elif ce_part["net_credit"] < 4.0 or pe_part["net_credit"] < 4.0 or net_credit < 12.0:
        passed = False
        block_reason = f"Iron Condor credit too thin (CE ₹{ce_part['net_credit']:.1f} + PE ₹{pe_part['net_credit']:.1f} = ₹{net_credit:.1f}); wait for better IV."

    # Strictly SEBI Hedge-First: both BUY wings first, then both SELL short legs
    legs = [
        ce_part["legs"][0],  # BUY CE Hedge
        pe_part["legs"][0],  # BUY PE Hedge
        ce_part["legs"][1],  # SELL CE Short
        pe_part["legs"][1],  # SELL PE Short
    ]
    summary = (
        f"IRON_CONDOR_RANGE: SELL {pe_part['short_strike']:g} PE / {ce_part['short_strike']:g} CE "
        f"+ BUY {pe_part['hedge_strike']:g} PE / {ce_part['hedge_strike']:g} CE · "
        f"Net Cr ₹{net_credit:.1f} (Max Profit ₹{max_profit_rs:,.0f} / Max Loss ₹{max_loss_rs:,.0f} / BE {lower_be:g}–{upper_be:g})"
    )
    return {
        "passed": passed,
        "block_reason": block_reason,
        "spread_type": "IRON_CONDOR_RANGE",
        "expiry": expiry,
        "dte": round(float(dte), 2),
        "wing_width_pts": width,
        "call_short_strike": ce_part["short_strike"],
        "call_hedge_strike": ce_part["hedge_strike"],
        "put_short_strike": pe_part["short_strike"],
        "put_hedge_strike": pe_part["hedge_strike"],
        "net_credit": net_credit,
        "max_profit_rs": max_profit_rs,
        "max_loss_rs": max_loss_rs,
        "target_profit_rs": target_profit_rs,
        "sl_loss_rs": sl_loss_rs,
        "profit_target_pct": round(float(profit_target_pct or 45.0), 1),
        "sl_credit_mult": round(float(sl_credit_mult or 1.5), 2),
        "upper_breakeven": upper_be,
        "lower_breakeven": lower_be,
        "legs": legs,
        "summary": summary,
    }


def evaluate_signal(payload: dict[str, Any]) -> dict[str, Any]:
    """Determine BUY_CE / BUY_PE / HOLD from expected direction, smoothed resistance, and selected quant/ML strategies."""
    cfg = payload.get("config") or {}
    symbol = str(cfg.get("symbol") or "^NSEI").upper().strip()
    source = str(cfg.get("data_source") or "sample")
    option_type_pref = str(cfg.get("option_type") or "AUTO").upper().strip()
    strategy_mode = str(cfg.get("strategy_mode") or "AUTO_SWITCH_CE_PE").upper().strip()
    raw_auto_profile = str(cfg.get("auto_switch_profile") or cfg.get("autoSwitchProfile") or "NEUTRAL").upper().strip()
    auto_switch_profile = raw_auto_profile if raw_auto_profile in AUTO_SWITCH_PROFILES else "NEUTRAL"
    # Profile multipliers ONLY apply when strategy_mode == AUTO_SWITCH_CE_PE
    profile_active = strategy_mode == "AUTO_SWITCH_CE_PE"
    prof = AUTO_SWITCH_PROFILES[auto_switch_profile] if profile_active else AUTO_SWITCH_PROFILES["NEUTRAL"]

    strike_mode = str(cfg.get("strike_mode") or "ATM").upper().strip()
    res_buf_pct = float(cfg.get("resistance_buffer_pct", 0.35)) * float(prof["res_buf_mult"])
    base_min_score = int(cfg.get("min_signal_score", 1))
    min_score = max(int(prof["min_score_floor"]), min(4, base_min_score + int(prof["min_score_delta"])))
    use_dynamic = bool(cfg.get("use_dynamic_thresholds", True))
    use_news_filter = bool(cfg.get("use_news_filter", False))
    use_regime_filter = bool(cfg.get("use_regime_filter", False)) or strategy_mode == "REGIME_ADAPTIVE"
    use_meta_labeling = bool(cfg.get("use_meta_labeling", False))
    raw_meta_min_prob = float(cfg.get("meta_min_prob", 0.55) or 0.55)
    meta_min_prob = max(0.35, min(0.90, raw_meta_min_prob + float(prof["meta_prob_shift"])))
    use_triple_barrier = bool(cfg.get("use_triple_barrier", False))
    tb_horizon_bars = int(cfg.get("tb_horizon_bars", 10) or 10)
    use_vol_sizing = bool(cfg.get("use_vol_sizing", False))
    use_self_learning = bool(cfg.get("use_self_learning", False))
    learning_state = payload.get("learning_state") if isinstance(payload.get("learning_state"), dict) else None
    risk_per_trade_pct = max(0.25, min(10.0, float(cfg.get("risk_per_trade_pct", 1.0) or 1.0) * float(prof["risk_mult"])))
    base_lots = int(cfg.get("lots", 1) or 1)
    base_sl_pct = max(2.0, min(95.0, float(cfg.get("stop_loss_pct", 25.0) or 25.0) * float(prof["sl_mult"])))
    base_tgt_pct = max(5.0, min(500.0, float(cfg.get("target_pct", 45.0) or 45.0) * float(prof["tgt_mult"])))
    account_equity = float(payload.get("account_equity") or cfg.get("account_equity") or 100000.0)
    cfg_bo_pts = float(cfg.get("breakout_buffer_pts", 15.0) or 15.0)
    cfg_rej_pts = float(cfg.get("rejection_drop_pts", 25.0) or 25.0)
    cfg_band_pts = float(cfg.get("resistance_test_band_pts", 20.0) or 20.0)
    prev_smoothed_raw = cfg.get("smoothed_resistance")
    tested_res_prev = bool(cfg.get("tested_resistance", False))
    seed_spot = payload.get("override_spot")
    live_spot_raw = payload.get("live_spot")
    broker_creds = payload.get("broker_credentials")

    raw_sel_exp_cfg = str(cfg.get("selected_expiry") or "").strip()
    snap = (
        _stdlib_market_snapshot(symbol, seed_spot=seed_spot)
        if seed_spot
        else _full_market_snapshot(symbol, source=source, broker_creds=broker_creds, selected_expiry=raw_sel_exp_cfg)
    )
    if live_spot_raw is not None:
        try:
            live_spot_f = float(live_spot_raw)
            if live_spot_f > 0 and math.isfinite(live_spot_f):
                snap = dict(snap)
                snap["spot"] = round(live_spot_f, 2)
                pc = float(snap.get("prev_close") or 0.0)
                if pc > 0:
                    snap["change_pct"] = round(((live_spot_f - pc) / pc) * 100.0, 2)
        except (TypeError, ValueError):
            pass

    spot = float(snap["spot"])
    prev_close = float(snap["prev_close"])
    chg_pct = float(snap["change_pct"])
    atr = float(snap.get("atr_14") or spot * 0.009)
    ema20 = float(snap.get("ema_20") or spot)
    ema50 = float(snap.get("ema_50") or spot)
    trend_score = int(snap["trend_score"])
    rsi = float(snap["rsi_14"])
    iv = float(snap.get("iv", 0.16))
    next_res = snap.get("next_resistance") or {"price": round(spot * 1.008, 2), "distance_pct": 0.8}
    next_sup = snap.get("next_support") or {"price": round(spot * 0.992, 2), "distance_pct": -0.8}
    raw_res_price = float(next_res["price"])
    sup_price = float(next_sup["price"])

    # Smoothed resistance tracking (0.7 * fresh + 0.3 * prior, reset if symbol/spot shifted >15%)
    smoothed_res = raw_res_price
    if prev_smoothed_raw is not None:
        try:
            prev_res = float(prev_smoothed_raw)
            if prev_res > 0 and abs(prev_res - raw_res_price) / max(raw_res_price, 1.0) <= 0.15:
                smoothed_res = round(0.7 * raw_res_price + 0.3 * prev_res, 2)
        except (TypeError, ValueError):
            smoothed_res = raw_res_price

    signal_tf = str(snap.get("signal_timeframe") or "1d")
    intraday = snap.get("intraday") or {}
    macro_atr = float(snap.get("daily_atr_14") or (atr * math.sqrt(75.0) if signal_tf == "5m" else atr))

    if use_dynamic:
        if signal_tf == "5m":
            bo_buf_pts, rej_drop_pts, test_band_pts = estimate_intraday_thresholds_from_atr(
                spot, atr, cfg_bo_pts, cfg_rej_pts, cfg_band_pts
            )
        else:
            bo_buf_pts, rej_drop_pts, test_band_pts = estimate_dynamic_thresholds_from_atr(
                spot, atr, cfg_bo_pts, cfg_rej_pts, cfg_band_pts
            )
    else:
        bo_buf_pts, rej_drop_pts, test_band_pts = round(cfg_bo_pts, 2), round(cfg_rej_pts, 2), round(cfg_band_pts, 2)

    atr_buf_mult = float(prof["atr_buf_mult"])
    if atr_buf_mult != 1.0:
        bo_buf_pts = round(max(0.5, bo_buf_pts * atr_buf_mult), 2)
        rej_drop_pts = round(max(1.0, rej_drop_pts * atr_buf_mult), 2)
        test_band_pts = round(max(0.5, test_band_pts * atr_buf_mult), 2)

    res_dist_pct = ((smoothed_res - spot) / max(spot, 1e-6)) * 100.0
    sup_dist_pct = ((spot - sup_price) / max(spot, 1e-6)) * 100.0

    # Latch resistance test when underlying spot OR recent 30m 5m highs enter the test band
    recent_high_6 = float(intraday.get("recent_high_6") or 0.0) if intraday else 0.0
    tested_resistance = (
        tested_res_prev
        or (spot >= (smoothed_res - test_band_pts))
        or (recent_high_6 > 0 and recent_high_6 >= (smoothed_res - test_band_pts))
    )

    # Expected direction classification (matching option_trader_v1.py semantics)
    slope_thresh = float(prof["slope_thresh"])
    if (chg_pct >= slope_thresh and trend_score >= min_score) or trend_score >= max(2, min_score):
        direction = "BULLISH"
    elif (chg_pct <= -slope_thresh and trend_score <= -min_score) or trend_score <= -max(2, min_score):
        direction = "BEARISH"
    else:
        direction = "FLAT"

    # Strategy 1: Market Regime Classifier (keep daily macro ATR for volatility shock scaling)
    regime_state = classify_market_regime(
        spot=spot,
        prev_close=prev_close,
        chg_pct=chg_pct,
        atr=macro_atr,
        rsi=rsi,
        ema20=ema20,
        ema50=ema50,
        trend_score=trend_score,
        iv=iv,
        symbol=symbol,
        enabled=use_regime_filter,
    )

    near_resistance = abs(res_dist_pct) <= res_buf_pct or spot >= (smoothed_res - test_band_pts)
    near_support = abs(sup_dist_pct) <= res_buf_pct

    # Spot-anchored breakout / rejection triggers (fixes PE-vs-CE resistance mismatch from v1)
    breakout_triggered = spot >= (smoothed_res + bo_buf_pts)
    max_rej_dist = max(rej_drop_pts * 3.5, atr * 2.5)
    rejection_triggered = (
        tested_resistance
        and spot <= (smoothed_res - rej_drop_pts)
        and (smoothed_res - spot) <= max_rej_dist
    )

    # Intraday 5m Opening Range Breakout (15m ORB), Failed-Breakout Reversals, Pullbacks & VWAP/TWAP triggers
    orb_breakout_ce = False
    orb_breakdown_pe = False
    failed_breakout_pe = False
    failed_breakdown_ce = False
    failed_bo_armed_lvl = None
    vwap_reclaim_ce = False
    vwap_reject_pe = False
    pullback_pe = False
    pullback_ce = False
    bear_trend_day = False
    bull_trend_day = False
    intraday_fade_pe = False
    intraday_reclaim_ce = False
    sharp_top_rejection_pe = False
    recent_peak = 0.0
    recent_trough = 0.0
    last_open = spot
    ema_9 = ema20
    orb_high = 0.0
    orb_low = 0.0
    vwap_val = 0.0
    tf_tag = ""
    if signal_tf == "5m" and intraday:
        vwap_val = float(intraday.get("vwap") or 0.0)
        prev_vwap = float(intraday.get("prev_vwap") or vwap_val)
        prev_bar_close = float(intraday.get("prev_bar_close") or spot)
        recent_above_vwap_2 = bool(intraday.get("recent_above_vwap_2", prev_bar_close >= prev_vwap))
        recent_below_vwap_2 = bool(intraday.get("recent_below_vwap_2", prev_bar_close <= prev_vwap))
        last_open = float(intraday.get("last_open") or spot)
        ema_9 = float(intraday.get("ema_9") or ema20)
        orb_high = float(intraday.get("orb_high") or 0.0)
        orb_low = float(intraday.get("orb_low") or 0.0)
        post_orb_high = float(intraday.get("post_orb_high") or 0.0)
        post_orb_low = float(intraday.get("post_orb_low") or 0.0)
        recent_high_3 = float(intraday.get("recent_high_3") or spot)
        recent_low_3 = float(intraday.get("recent_low_3") or spot)
        recent_low_6 = float(intraday.get("recent_low_6") or 0.0)
        recent_peak = max((v for v in (post_orb_high, recent_high_6, recent_high_3) if v > 0), default=0.0)
        recent_trough = min((v for v in (post_orb_low, recent_low_6, recent_low_3) if v > 0), default=0.0)
        orb_ready = bool(intraday.get("orb_ready"))
        vwap_lbl = str(intraday.get("vwap_mode") or "VWAP")

        peak_drop = (recent_peak - spot) if recent_peak > 0 else 0.0
        trough_bounce = (spot - recent_trough) if recent_trough > 0 else 0.0
        sharp_top_rejection_pe = bool(
            (tested_resistance or (orb_high > 0 and recent_peak >= orb_high))
            and peak_drop >= max(25.0, rej_drop_pts * 1.5, atr * 1.5)
            and ema_9 > 0
            and spot < ema_9
            and spot < last_open
            and 28.0 <= rsi <= 62.0
        )

        bear_trend_day = bool(
            orb_ready
            and orb_low > 0
            and spot < orb_low
            and (vwap_val <= 0 or spot < vwap_val)
        )
        bull_trend_day = bool(
            orb_ready
            and orb_high > 0
            and spot > orb_high
            and (vwap_val <= 0 or spot > vwap_val)
        )

        # Gap-up fade / gap-down reclaim continuations: capture sustained intraday trends even while spot hasn't crossed prev_close yet
        fade_move_thresh = max(25.0, atr * 1.6)
        intraday_fade_pe = bool(
            ema_9 > 0
            and ema20 > 0
            and ema_9 < ema20
            and spot < ema_9
            and (vwap_val <= 0 or spot < vwap_val)
            and peak_drop >= fade_move_thresh
        )
        intraday_reclaim_ce = bool(
            ema_9 > 0
            and ema20 > 0
            and ema_9 > ema20
            and spot > ema_9
            and (vwap_val <= 0 or spot > vwap_val)
            and trough_bounce >= fade_move_thresh
        )

        if orb_ready and orb_high > orb_low > 0:
            max_orb_ext = min(65.0, max(35.0, atr * 1.8))
            max_fail_ext = min(75.0, max(45.0, atr * 2.2))
            orb_breakout_ce = (
                spot >= (orb_high + bo_buf_pts)
                and (spot - orb_high) <= max_orb_ext
                and ema_9 >= ema20
                and (vwap_val <= 0 or spot >= vwap_val)
            )
            orb_breakdown_pe = (
                spot <= (orb_low - bo_buf_pts)
                and (orb_low - spot) <= max_orb_ext
                and ema_9 <= ema20
                and (vwap_val <= 0 or spot <= vwap_val)
            )
            # Failed ORB Breakout (bull trap above ORB High rolling back below ORB High)
            if post_orb_high >= (orb_high + bo_buf_pts * 0.75):
                fail_drop_lvl = round(orb_high - max(3.0, bo_buf_pts * 0.4), 2)
                failed_bo_armed_lvl = fail_drop_lvl
                failed_breakout_pe = (
                    spot <= fail_drop_lvl
                    and (orb_high - spot) <= max_fail_ext
                    and (spot < ema_9 or (post_orb_high - spot) >= rej_drop_pts * 1.2)
                    and spot < last_open
                    and 28.0 <= rsi <= 58.0
                )
            # Failed ORB Breakdown (bear trap below ORB Low reclaiming back above ORB Low)
            if post_orb_low > 0 and post_orb_low <= (orb_low - bo_buf_pts * 0.75):
                fail_reclaim_lvl = round(orb_low + max(3.0, bo_buf_pts * 0.4), 2)
                failed_breakdown_ce = (
                    spot >= fail_reclaim_lvl
                    and (spot - orb_low) <= max_fail_ext
                    and (spot > ema_9 or (spot - post_orb_low) >= rej_drop_pts * 1.2)
                    and spot > last_open
                    and 42.0 <= rsi <= 72.0
                )
        if vwap_val > 0:
            max_vwap_ext = min(22.0, max(12.0, atr * 1.1))
            vwap_reclaim_ce = (
                recent_below_vwap_2
                and spot > vwap_val
                and (spot - vwap_val) <= max_vwap_ext
                and spot < (smoothed_res - bo_buf_pts)
                and spot >= ema_9
                and (spot > last_open or spot > prev_bar_close)
                and 40.0 <= rsi <= 74.0
            )
            vwap_reject_pe = (
                recent_above_vwap_2
                and spot < vwap_val
                and (vwap_val - spot) <= max_vwap_ext
                and spot > (sup_price + bo_buf_pts)
                and spot <= ema_9
                and (spot < last_open or spot < prev_bar_close)
                and 26.0 <= rsi <= 60.0
            )

        # Trend-day & gap-fade EMA9/EMA20 pullback continuation re-entries (catches dead-cat bounce peaks & dip-buys)
        pb_touch_tol = max(4.0, atr * 0.30)
        pb_max_ext = max(25.0, atr * 1.8)
        pullback_pe = (
            (bear_trend_day or intraday_fade_pe)
            and ema_9 < ema20
            and recent_high_3 >= (ema_9 - pb_touch_tol)
            and spot < ema_9
            and (ema_9 - spot) <= pb_max_ext
            and (spot < last_open or spot < prev_bar_close)
            and 28.0 <= rsi <= 58.0
        )
        pullback_ce = (
            (bull_trend_day or intraday_reclaim_ce)
            and ema_9 > ema20
            and recent_low_3 <= (ema_9 + pb_touch_tol)
            and spot > ema_9
            and (spot - ema_9) <= pb_max_ext
            and (spot > last_open or spot > prev_bar_close)
            and 42.0 <= rsi <= 72.0
        )

        orb_txt = f" · ORB {orb_low:.0f}–{orb_high:.0f}" if orb_high > orb_low > 0 else ""
        try:
            from engine.kalman_gate import compute_kalman_5m_signal

            kalman_state = compute_kalman_5m_signal(snap.get("meta_bars"), live_spot=spot)
        except Exception:
            kalman_state = {"enabled": False, "mode": "shadow", "direction": "WAIT", "reason": "UNAVAILABLE", "z_slope": None}
        kf_txt = ""
        if kalman_state.get("z_slope") is not None:
            kf_txt = f" · KF {kalman_state['direction']} ({kalman_state['z_slope']:+.2f}σ)"
        tf_tag = f"[5m · {vwap_lbl} {vwap_val:.0f}{orb_txt}{kf_txt}] "
    else:
        kalman_state = {"enabled": True, "mode": "shadow", "direction": "WAIT", "reason": "NON_5M_TF", "z_slope": None}

    # On confirmed 5m trend days, measure S/R headroom against macro levels so rolling 5m lows/highs don't block TREND_PE / TREND_CE
    eff_near_resistance = near_resistance
    eff_near_support = near_support
    eff_res_dist_pct = res_dist_pct
    eff_sup_dist_pct = sup_dist_pct
    eff_res_label = smoothed_res
    eff_sup_label = sup_price
    if bear_trend_day or intraday_fade_pe:
        macro_sup_px = float((intraday or {}).get("macro_support") or (snap.get("macro_support") or {}).get("price") or 0.0)
        if 0.0 < macro_sup_px < spot:
            eff_sup_dist_pct = round(((spot - macro_sup_px) / max(spot, 1e-6)) * 100.0, 2)
            eff_near_support = abs(eff_sup_dist_pct) <= res_buf_pct
            eff_sup_label = macro_sup_px
        else:
            eff_near_support = False
    if bull_trend_day or intraday_reclaim_ce:
        macro_res_px = float((intraday or {}).get("macro_resistance") or (snap.get("macro_resistance") or {}).get("price") or 0.0)
        if macro_res_px > spot:
            eff_res_dist_pct = round(((macro_res_px - spot) / max(spot, 1e-6)) * 100.0, 2)
            eff_near_resistance = abs(eff_res_dist_pct) <= res_buf_pct
            eff_res_label = macro_res_px
        else:
            eff_near_resistance = False

    can_buy_ce = strategy_mode in ("AUTO_SWITCH_CE_PE", "BREAKOUT_BUY_CE", "REGIME_ADAPTIVE", "ML_META_STRATEGY")
    can_buy_pe = strategy_mode in ("AUTO_SWITCH_CE_PE", "REJECTION_BUY_PE", "REGIME_ADAPTIVE", "ML_META_STRATEGY")

    recommended_action = "HOLD"
    recommended_type = None
    signal_kind = "NONE"
    breakdown_score_req = int(prof["breakdown_score_req"])
    rsi_bounce_max = float(prof["rsi_bounce_max"])
    meta_ctx = f"Dir {direction} (score {trend_score}, chg {chg_pct:+.2f}%, RSI {rsi:.1f})"
    failed_bo_txt = f" | FailedBO PE <= {failed_bo_armed_lvl:.2f}" if failed_bo_armed_lvl is not None else ""
    if strategy_mode == "BREAKOUT_BUY_CE":
        reason = (
            f"{tf_tag}Waiting for CE setup — Breakout >= {smoothed_res + bo_buf_pts:.2f} "
            f"(Res {smoothed_res:.2f} + {bo_buf_pts:.2f}) or support bounce near {sup_price:.2f} "
            f"(RSI <= {rsi_bounce_max:.0f}). {meta_ctx}."
        )
    elif strategy_mode == "REJECTION_BUY_PE":
        reason = (
            f"{tf_tag}Waiting for PE setup — Rejection <= {smoothed_res - rej_drop_pts:.2f} "
            f"after testing Res {smoothed_res:.2f} (tested={tested_resistance}){failed_bo_txt} or breakdown < {sup_price - bo_buf_pts:.2f} "
            f"(score <= {breakdown_score_req}). {meta_ctx}."
        )
    else:
        reason = (
            f"{tf_tag}Waiting for clean trigger — CE Breakout >= {smoothed_res + bo_buf_pts:.2f} | "
            f"PE Rejection <= {smoothed_res - rej_drop_pts:.2f} (tested={tested_resistance}){failed_bo_txt} | "
            f"Breakdown < {sup_price - bo_buf_pts:.2f} | Bounce ~{sup_price:.2f}. {meta_ctx}."
        )

    if can_buy_ce and direction == "BULLISH" and breakout_triggered:
        recommended_action = "BUY_CE"
        recommended_type = "CE"
        signal_kind = "BREAKOUT"
        reason = f"{tf_tag}Resistance BREAKOUT: spot {spot:.2f} >= {smoothed_res + bo_buf_pts:.2f} (Res {smoothed_res:.2f} + {bo_buf_pts:.2f}, Dir {direction})."
    elif can_buy_pe and direction in ("BEARISH", "FLAT") and rejection_triggered:
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "REJECTION"
        reason = f"{tf_tag}Resistance REJECTION: spot {spot:.2f} <= {smoothed_res - rej_drop_pts:.2f} (Res {smoothed_res:.2f} - {rej_drop_pts:.2f}, tested=True)."
    elif can_buy_pe and direction == "BULLISH" and sharp_top_rejection_pe:
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "SHARP_REJECTION_PE"
        reason = (
            f"{tf_tag}Sharp Top REJECTION PE: dropped {recent_peak - spot:.1f} pts off high {recent_peak:.2f} "
            f"below EMA9 {ema_9:.2f} on bearish 5m bar (spot {spot:.2f}, RSI {rsi:.1f})."
        )
    elif can_buy_ce and orb_breakout_ce:
        recommended_action = "BUY_CE"
        recommended_type = "CE"
        signal_kind = "ORB_BREAKOUT_CE"
        reason = f"{tf_tag}15m ORB BREAKOUT CE: spot {spot:.2f} >= ORB High {float(intraday.get('orb_high') or 0):.2f} + {bo_buf_pts:.2f} (EMA9>=EMA20, above {intraday.get('vwap_mode', 'VWAP')})."
    elif can_buy_pe and orb_breakdown_pe:
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "ORB_BREAKDOWN_PE"
        reason = f"{tf_tag}15m ORB BREAKDOWN PE: spot {spot:.2f} <= ORB Low {float(intraday.get('orb_low') or 0):.2f} - {bo_buf_pts:.2f} (EMA9<=EMA20, below {intraday.get('vwap_mode', 'VWAP')})."
    elif can_buy_pe and failed_breakout_pe:
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "FAILED_BREAKOUT_PE"
        reason = f"{tf_tag}Failed ORB Breakout PE: spiked to {float(intraday.get('post_orb_high') or 0):.2f}, failed back below ORB High {float(intraday.get('orb_high') or 0):.2f} & EMA9 (spot {spot:.2f}, RSI {rsi:.1f})."
    elif can_buy_ce and failed_breakdown_ce:
        recommended_action = "BUY_CE"
        recommended_type = "CE"
        signal_kind = "FAILED_BREAKDOWN_CE"
        reason = f"{tf_tag}Failed ORB Breakdown CE: dipped to {float(intraday.get('post_orb_low') or 0):.2f}, reclaimed above ORB Low {float(intraday.get('orb_low') or 0):.2f} & EMA9 (spot {spot:.2f}, RSI {rsi:.1f})."
    elif can_buy_ce and vwap_reclaim_ce:
        recommended_action = "BUY_CE"
        recommended_type = "CE"
        signal_kind = "VWAP_RECLAIM_CE"
        reason = f"{tf_tag}Intraday {intraday.get('vwap_mode', 'VWAP')} RECLAIM CE: reclaimed {float(intraday.get('vwap') or 0):.2f} with bullish candle (RSI {rsi:.1f})."
    elif can_buy_pe and vwap_reject_pe:
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "VWAP_REJECT_PE"
        reason = f"{tf_tag}Intraday {intraday.get('vwap_mode', 'VWAP')} REJECT PE: slipped below {float(intraday.get('vwap') or 0):.2f} with bearish candle (RSI {rsi:.1f})."
    elif can_buy_pe and pullback_pe:
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "PULLBACK_PE"
        reason = f"{tf_tag}Bear-Trend Pullback PE: bounced near EMA9 {ema_9:.2f} (3-bar high {float(intraday.get('recent_high_3') or spot):.2f}) and rejected below EMA9 (spot {spot:.2f}, RSI {rsi:.1f})."
    elif can_buy_ce and pullback_ce:
        recommended_action = "BUY_CE"
        recommended_type = "CE"
        signal_kind = "PULLBACK_CE"
        reason = f"{tf_tag}Bull-Trend Pullback CE: dipped near EMA9 {ema_9:.2f} (3-bar low {float(intraday.get('recent_low_3') or spot):.2f}) and resumed above EMA9 (spot {spot:.2f}, RSI {rsi:.1f})."
    elif can_buy_ce and direction == "BULLISH" and not eff_near_resistance and (spot >= prev_close or intraday_reclaim_ce) and (signal_tf != "5m" or (rsi <= 74.0 and (spot - ema_9) <= max(35.0, atr * 2.5))):
        recommended_action = "BUY_CE"
        recommended_type = "CE"
        signal_kind = "TREND_CE"
        fade_note = " (gap-down reclaim)" if (intraday_reclaim_ce and spot < prev_close) else ""
        reason = f"{tf_tag}Bullish direction{fade_note} ({chg_pct:+.2f}%, score {trend_score}) with {eff_res_dist_pct:.2f}% headroom to Res {eff_res_label:.2f}."
    elif can_buy_pe and direction == "BEARISH" and not eff_near_support and (spot < prev_close or intraday_fade_pe) and (signal_tf != "5m" or (rsi >= 26.0 and (ema_9 - spot) <= max(35.0, atr * 2.5))):
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "TREND_PE"
        fade_note = " (gap-up fade)" if (intraday_fade_pe and spot >= prev_close) else ""
        reason = f"{tf_tag}Bearish direction{fade_note} ({chg_pct:+.2f}%, score {trend_score}) with {eff_sup_dist_pct:.2f}% room to Sup {eff_sup_label:.2f}."
    elif can_buy_pe and spot < sup_price - bo_buf_pts and trend_score <= breakdown_score_req:
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "BREAKDOWN"
        reason = f"{tf_tag}Support BREAKDOWN: spot {spot:.2f} < {sup_price - bo_buf_pts:.2f} (RSI {rsi:.1f})."
    elif can_buy_ce and near_support and chg_pct >= -0.05 and rsi <= rsi_bounce_max and not intraday_fade_pe:
        recommended_action = "BUY_CE"
        recommended_type = "CE"
        signal_kind = "SUPPORT_BOUNCE"
        reason = f"{tf_tag}Support bounce near {sup_price:.2f} (RSI {rsi:.1f})."

    # Intraday session-high/low exhaustion guard: never chase CE on a sharp pullback off the recent high (or PE off the low)
    if signal_tf == "5m" and intraday and recommended_type == "CE" and recent_peak > 0:
        drop_from_peak = recent_peak - spot
        if (
            signal_kind not in ("FAILED_BREAKDOWN_CE", "SUPPORT_BOUNCE")
            and drop_from_peak >= max(22.0, atr * 1.3)
            and (spot < ema_9 or spot < last_open)
        ):
            recommended_action = "HOLD"
            recommended_type = None
            signal_kind = "EXHAUSTION_GUARD"
            reason = (
                f"{tf_tag}Blocked CE pullback/exhaustion: spot {spot:.2f} is {drop_from_peak:.1f} pts "
                f"below recent high {recent_peak:.2f} without reclaiming EMA9 {ema_9:.2f}."
            )
    elif signal_tf == "5m" and intraday and recommended_type == "PE" and recent_trough > 0:
        bounce_from_trough = spot - recent_trough
        if (
            signal_kind not in ("FAILED_BREAKOUT_PE", "REJECTION", "SHARP_REJECTION_PE")
            and bounce_from_trough >= max(22.0, atr * 1.3)
            and (spot > ema_9 or spot > last_open)
        ):
            recommended_action = "HOLD"
            recommended_type = None
            signal_kind = "EXHAUSTION_GUARD"
            reason = (
                f"{tf_tag}Blocked PE bounce/exhaustion: spot {spot:.2f} is {bounce_from_trough:.1f} pts "
                f"above recent low {recent_trough:.2f} without breaking below EMA9 {ema_9:.2f}."
            )

    # Tested session floor/ceiling & extreme-PCR guard: never short PE right into a double-bottom floor (or buy CE into a double-top) without a clean break
    if signal_tf == "5m" and intraday and recommended_type in ("PE", "CE"):
        pcr_val = float(snap.get("pcr_overall", 1.0) or 1.0)
        zone_pts = max(15.0, atr * 1.1)
        if recommended_type == "PE" and sup_price > 0 and signal_kind not in ("BREAKDOWN",):
            dist_to_floor = spot - sup_price
            at_tested_floor = spot >= (sup_price - bo_buf_pts) and dist_to_floor <= zone_pts
            oversold_without_break = pcr_val <= 0.70 and spot >= (sup_price - bo_buf_pts)
            if at_tested_floor or oversold_without_break:
                recommended_action = "HOLD"
                recommended_type = None
                signal_kind = "FLOOR_GUARD"
                why = f"PCR {pcr_val:.2f} <= 0.70 (oversold)" if oversold_without_break and not at_tested_floor else f"{dist_to_floor:+.1f} pts from floor {sup_price:.2f} (PCR {pcr_val:.2f})"
                reason = (
                    f"{tf_tag}Blocked PE at tested session floor ({why}) — "
                    f"wait for clean breakdown < {sup_price - bo_buf_pts:.2f} or pullback bounce."
                )
        elif recommended_type == "CE" and smoothed_res > 0 and signal_kind not in ("BREAKOUT",):
            dist_to_ceil = smoothed_res - spot
            at_tested_ceil = spot <= (smoothed_res + bo_buf_pts) and dist_to_ceil <= zone_pts
            overbought_without_break = pcr_val >= 1.40 and spot <= (smoothed_res + bo_buf_pts)
            if at_tested_ceil or overbought_without_break:
                recommended_action = "HOLD"
                recommended_type = None
                signal_kind = "CEILING_GUARD"
                why = f"PCR {pcr_val:.2f} >= 1.40 (overbought)" if overbought_without_break and not at_tested_ceil else f"{dist_to_ceil:+.1f} pts from ceiling {smoothed_res:.2f} (PCR {pcr_val:.2f})"
                reason = (
                    f"{tf_tag}Blocked CE at tested session ceiling ({why}) — "
                    f"wait for clean breakout > {smoothed_res + bo_buf_pts:.2f} or pullback dip."
                )

    # Dead-cat bounce / counter-trend trap guard on confirmed 5m trend days (ORB + TWAP + Kalman)
    if (
        recommended_type == "CE"
        and bear_trend_day
        and kalman_state.get("direction") == "DOWN"
        and signal_kind not in ("BREAKOUT", "ORB_BREAKOUT_CE", "VWAP_RECLAIM_CE", "FAILED_BREAKDOWN_CE")
    ):
        recommended_action = "HOLD"
        recommended_type = None
        signal_kind = "TREND_DAY_GUARD"
        reason = (
            f"{tf_tag}Blocked counter-trend CE during bear trend day "
            f"(below ORB Low {orb_low:.0f} & {intraday.get('vwap_mode', 'TWAP')} {vwap_val:.0f}, KF DOWN)."
        )
    elif (
        recommended_type == "PE"
        and bull_trend_day
        and kalman_state.get("direction") == "UP"
        and signal_kind not in ("BREAKDOWN", "ORB_BREAKDOWN_PE", "VWAP_REJECT_PE", "FAILED_BREAKOUT_PE", "SHARP_REJECTION_PE")
    ):
        recommended_action = "HOLD"
        recommended_type = None
        signal_kind = "TREND_DAY_GUARD"
        reason = (
            f"{tf_tag}Blocked counter-trend PE during bull trend day "
            f"(above ORB High {orb_high:.0f} & {intraday.get('vwap_mode', 'TWAP')} {vwap_val:.0f}, KF UP)."
        )

    if profile_active:
        reason = f"[{auto_switch_profile}] {reason}"

    # Strategy 1 Gate: Regime Filter routing
    if recommended_type and use_regime_filter:
        allow_counter_fade = (intraday_fade_pe if recommended_type == "PE" else intraday_reclaim_ce)
        reg_ok, reg_msg = _check_regime_gate(regime_state, recommended_type, signal_kind, allow_counter_fade=allow_counter_fade)
        regime_state["allowed"] = reg_ok
        if not reg_ok:
            reason = f"{tf_tag}{reg_msg}"
            recommended_action = "HOLD"
            recommended_type = None
            signal_kind = "REGIME_BLOCKED"

    # Entry-price quality check (gives REGIME_ADAPTIVE real pullback & range-edge timing instead of mid-range/chased entries)
    range_span = max(1.0, smoothed_res - sup_price)
    range_pos = round(max(0.0, min(1.0, (spot - sup_price) / range_span)), 2)
    spot_vs_ema20_atr = round((spot - ema20) / max(atr, 1.0), 2)
    extended_atr_mult = 1.6 if signal_tf == "5m" else 0.75
    reg_name = regime_state.get("state", "RANGE_BOUND")
    if reg_name == "TRENDING_BULL":
        ideal_entry_spot = round(max(sup_price, min(spot, ema20 + 0.15 * atr)), 2)
        entry_quality = "EXTENDED" if spot_vs_ema20_atr > extended_atr_mult else ("OPTIMAL" if -0.35 <= spot_vs_ema20_atr <= 0.45 else "ACCEPTABLE")
        ep_note = f"Ideal CE pullback zone ≈ {ideal_entry_spot:.2f} (spot {spot_vs_ema20_atr:+.2f}×ATR vs EMA20)"
    elif reg_name == "TRENDING_BEAR":
        ideal_entry_spot = round(min(smoothed_res, max(spot, ema20 - 0.15 * atr)), 2)
        entry_quality = "EXTENDED" if spot_vs_ema20_atr < -extended_atr_mult else ("OPTIMAL" if -0.45 <= spot_vs_ema20_atr <= 0.35 else "ACCEPTABLE")
        ep_note = f"Ideal PE pullback zone ≈ {ideal_entry_spot:.2f} (spot {spot_vs_ema20_atr:+.2f}×ATR vs EMA20)"
    else:
        if range_pos < 0.30:
            ideal_entry_spot = round(sup_price + 0.15 * range_span, 2)
            entry_quality = "OPTIMAL"
            ep_note = f"Near range support (pos {range_pos:.0%}, ideal CE ≈ {ideal_entry_spot:.2f})"
        elif range_pos > 0.70:
            ideal_entry_spot = round(smoothed_res - 0.15 * range_span, 2)
            entry_quality = "OPTIMAL"
            ep_note = f"Near range resistance (pos {range_pos:.0%}, ideal PE ≈ {ideal_entry_spot:.2f})"
        else:
            ideal_entry_spot = round(sup_price + 0.15 * range_span if spot <= (sup_price + smoothed_res) / 2.0 else smoothed_res - 0.15 * range_span, 2)
            entry_quality = "MID_RANGE"
            ep_note = f"Mid-range spot (pos {range_pos:.0%} between {sup_price:.0f}–{smoothed_res:.0f}); wait near edge ≈ {ideal_entry_spot:.2f}"

    if strategy_mode == "REGIME_ADAPTIVE":
        bar_open = float((intraday or {}).get("last_open") or spot)
        if reg_name == "RANGE_BOUND" and recommended_type is None and signal_kind == "NONE":
            if range_pos < 0.30 and rsi <= 46.0 and not bear_trend_day and (signal_tf != "5m" or spot > bar_open):
                recommended_action = "BUY_CE"
                recommended_type = "CE"
                signal_kind = "SUPPORT_BOUNCE"
                reason = f"{tf_tag}Range-edge CE bounce at {spot:.2f} (pos {range_pos:.0%}, RSI {rsi:.1f}, target {smoothed_res:.2f})."
            elif range_pos > 0.70 and rsi >= 54.0 and not bull_trend_day and (signal_tf != "5m" or spot < bar_open):
                recommended_action = "BUY_PE"
                recommended_type = "PE"
                signal_kind = "REJECTION"
                reason = f"{tf_tag}Range-edge PE rejection at {spot:.2f} (pos {range_pos:.0%}, RSI {rsi:.1f}, target {sup_price:.2f})."
        if recommended_type and reg_name == "RANGE_BOUND" and entry_quality == "MID_RANGE" and signal_kind not in ("VWAP_RECLAIM_CE", "VWAP_REJECT_PE"):
            reason = f"{tf_tag}[ENTRY_PRICE] {ep_note}."
            recommended_action = "HOLD"
            recommended_type = None
            signal_kind = "REGIME_WAIT_EDGE"
        elif (
            recommended_type
            and reg_name in ("TRENDING_BULL", "TRENDING_BEAR")
            and entry_quality == "EXTENDED"
            and signal_kind not in ("BREAKOUT", "BREAKDOWN", "ORB_BREAKOUT_CE", "ORB_BREAKDOWN_PE", "PULLBACK_PE", "PULLBACK_CE", "FAILED_BREAKOUT_PE", "FAILED_BREAKDOWN_CE")
        ):
            reason = f"{tf_tag}[ENTRY_PRICE] Avoiding chased entry — {ep_note}."
            recommended_action = "HOLD"
            recommended_type = None
            signal_kind = "REGIME_WAIT_PULLBACK"

    entry_price_plan = {
        "quality": entry_quality,
        "ideal_entry_spot": ideal_entry_spot,
        "spot_vs_ema20_atr": spot_vs_ema20_atr,
        "range_pos": range_pos,
        "note": ep_note,
    }

    # Strategy 3: Triple-Barrier Targets (use macro daily ATR for session-scale projection)
    tb_plan = compute_triple_barrier_plan(
        spot=spot,
        atr=macro_atr,
        stop_loss_pct=base_sl_pct,
        target_pct=base_tgt_pct,
        horizon_bars=tb_horizon_bars,
        target_side=recommended_type,
        enabled=use_triple_barrier,
        resistance_price=smoothed_res,
        support_price=sup_price,
    )

    # Strategy 2: ML Meta-Labeling Filter (layered on top of primary signal + triple-barrier labels)
    meta_label = score_meta_label(
        snap=snap,
        target_side=recommended_type,
        signal_kind=signal_kind,
        regime=regime_state,
        tb_plan=tb_plan,
        min_prob=meta_min_prob,
        enabled=use_meta_labeling,
        use_triple_barrier=use_triple_barrier,
    )
    # Self-Learning Integration (Approaches 1, 2, 3)
    self_learning_info: dict[str, Any] = {
        "enabled": bool(use_self_learning),
        "has_state": bool(learning_state),
        "champion_auc": None,
        "champion_prob": None,
        "champion_updated_at": None,
        "trade_feedback_prob": None,
        "adaptive_min_prob": round(meta_min_prob, 3),
        "bandit_weight": 1.0,
        "bandit_status": "OFF" if not use_self_learning else "NO_DATA",
        "bandit_trades": 0,
        "bandit_win_rate_pct": None,
        "note": "Disabled" if not use_self_learning else "No learned state yet — click Retrain Now.",
    }
    if use_self_learning and learning_state:
        from engine.self_learner import lookup_regime_strategy_weight, predict_trade_feedback_prob

        champ = learning_state.get("champion") if isinstance(learning_state.get("champion"), dict) else None
        if champ:
            self_learning_info["champion_auc"] = champ.get("roc_auc")
            self_learning_info["champion_updated_at"] = champ.get("trained_at")
            if champ.get("live_prob_up") is not None:
                p_up = float(champ["live_prob_up"])
                champ_side = recommended_type or ("CE" if chg_pct >= 0 else "PE")
                self_learning_info["champion_prob"] = round(p_up if champ_side == "CE" else (1.0 - p_up), 4)

        entry_ctx = {
            "trend_score": trend_score,
            "change_pct": chg_pct,
            "rsi_14": rsi,
            "pcr_overall": snap.get("pcr_overall", 1.0),
            "atr_pct": regime_state["atr_pct"],
            "res_dist_pct": res_dist_pct,
            "sup_dist_pct": sup_dist_pct,
            "regime_state": regime_state["state"],
            "signal_kind": signal_kind,
        }
        tmodel = learning_state.get("trade_model") if isinstance(learning_state.get("trade_model"), dict) else None
        fb_side = recommended_type or ("CE" if chg_pct >= 0 else "PE")
        fb_prob = predict_trade_feedback_prob(tmodel, entry_ctx, fb_side)
        self_learning_info["trade_feedback_prob"] = fb_prob
        if tmodel and tmodel.get("recommended_min_prob") is not None:
            self_learning_info["adaptive_min_prob"] = round(max(meta_min_prob, float(tmodel["recommended_min_prob"])), 3)

        # Blend Champion + Trade-Feedback probabilities into meta_label score
        blend_parts = [(0.50, float(meta_label["win_prob"]))]
        if self_learning_info["champion_prob"] is not None:
            blend_parts.append((0.25, float(self_learning_info["champion_prob"])))
        if fb_prob is not None:
            blend_parts.append((0.25, float(fb_prob)))
        w_sum = sum(wt for wt, _ in blend_parts)
        blended_prob = sum(wt * pr for wt, pr in blend_parts) / max(w_sum, 1e-6)
        meta_label["win_prob"] = round(max(0.05, min(0.95, blended_prob)), 4)
        meta_label["min_prob"] = self_learning_info["adaptive_min_prob"]
        meta_label["passed"] = True if not use_meta_labeling else (meta_label["win_prob"] >= meta_label["min_prob"])

        # Regime-aware contextual bandit check (Approach 3)
        bandit = lookup_regime_strategy_weight(learning_state, regime_state["state"], signal_kind)
        self_learning_info["bandit_weight"] = float(bandit.get("weight", 1.0))
        self_learning_info["bandit_status"] = str(bandit.get("status", "WARMING_UP"))
        self_learning_info["bandit_trades"] = int(bandit.get("trades", 0))
        self_learning_info["bandit_win_rate_pct"] = bandit.get("win_rate_pct")
        self_learning_info["note"] = (
            f"Bandit {self_learning_info['bandit_status']} ({self_learning_info['bandit_weight']:.2f}×) · "
            f"Champ AUC {self_learning_info['champion_auc'] if self_learning_info['champion_auc'] is not None else '—'}"
        )

        if recommended_type and self_learning_info["bandit_status"] == "PAUSED":
            reason = (
                f"{tf_tag}Auto-paused {signal_kind} in {regime_state['state']} by Self-Learning Drift Guard "
                f"({self_learning_info['bandit_trades']} trades, WR {self_learning_info['bandit_win_rate_pct']}%)."
            )
            recommended_action = "HOLD"
            recommended_type = None
            signal_kind = "DRIFT_PAUSED"

    if recommended_type and use_meta_labeling and not meta_label["passed"]:
        reason = f"{tf_tag}Filtered {recommended_type} ({signal_kind}) by Meta-Labeling: {meta_label['win_prob'] * 100:.1f}% < {meta_label['min_prob'] * 100:.0f}% ({meta_label['model']})."
        recommended_action = "HOLD"
        recommended_type = None
        signal_kind = "META_FILTERED"

    # Optional News Sentiment Gate (pairs with Triple-Barrier to block event shocks)
    news_gate = {"signal": "DISABLED", "score": 0.0, "count": 0, "is_spike": False}
    if recommended_type:
        news_ok, news_gate = _check_news_gate(symbol, recommended_type, use_news_filter)
        if not news_ok:
            reason = f"{tf_tag}Blocked {recommended_type} by News Gate ({news_gate['signal']}, score {news_gate['score']:+.2f}, spike={news_gate['is_spike']})."
            recommended_action = "HOLD"
            recommended_type = None
            signal_kind = "NEWS_BLOCKED"

    # Honor explicit CE/PE option_type filter if user restricted it
    allowed_by_selection = True
    if option_type_pref in ("CE", "PE") and recommended_type and recommended_type != option_type_pref:
        allowed_by_selection = False
        reason = f"Signal favors {recommended_type} ({signal_kind}), skipped because option type is restricted to {option_type_pref}."
        recommended_action = "HOLD"

    final_opt_type = option_type_pref if option_type_pref in ("CE", "PE") else (recommended_type or ("CE" if chg_pct >= 0 else "PE"))
    strike_step = infer_strike_step(spot, symbol)

    raw_sel_strike = cfg.get("selected_strike")
    strike = None
    if raw_sel_strike is not None and str(raw_sel_strike).strip() != "":
        try:
            cand = float(raw_sel_strike)
            if cand > 0:
                strike = round(cand, 2)
        except (TypeError, ValueError):
            strike = None
    if strike is None:
        strike = select_strike(spot, strike_step, final_opt_type, strike_mode)

    default_expiry, default_dte = next_weekly_expiry(symbol)
    live_expiries: list[dict[str, Any]] = list(snap.get("live_expiries") or [])
    if live_expiries:
        default_expiry = live_expiries[0]["date"]
        default_dte = live_expiries[0]["dte"]
    elif source == "5paisa" and broker_creds:
        try:
            _fp_client = _build_user_5paisa_client(broker_creds)
            live_expiries = get_live_expiries_5paisa(_fp_client, symbol)
            if live_expiries:
                default_expiry = live_expiries[0]["date"]
                default_dte = live_expiries[0]["dte"]
        except Exception:
            live_expiries = []

    raw_sel_exp = str(cfg.get("selected_expiry") or "").strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", raw_sel_exp):
        if live_expiries:
            matched = next((e for e in live_expiries if e["date"] == raw_sel_exp), None)
            if matched:
                expiry, dte = matched["date"], matched["dte"]
            else:
                # Stale/old-Thursday saved expiry — use nearest real active 5paisa expiry
                expiry, dte = live_expiries[0]["date"], live_expiries[0]["dte"]
        else:
            expiry = raw_sel_exp
            try:
                exp_dt = datetime.strptime(expiry, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                now_ist = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
                dte = float(max(1, (exp_dt.date() - now_ist.date()).days))
            except Exception:
                dte = default_dte
    else:
        expiry, dte = default_expiry, default_dte

    macro_res_dict = snap.get("macro_resistance") or {}
    macro_sup_dict = snap.get("macro_support") or {}
    macro_res_p = float(macro_res_dict.get("price") or 0.0)
    macro_sup_p = float(macro_sup_dict.get("price") or 0.0)
    if signal_tf == "5m":
        if final_opt_type == "CE":
            room_pts = (macro_res_p - spot) if macro_res_p > spot else None
        else:
            room_pts = (spot - macro_sup_p) if (0.0 < macro_sup_p < spot) else None
    else:
        room_pts = (smoothed_res - spot) if final_opt_type == "CE" else (spot - sup_price)
        if room_pts <= 0:
            room_pts = None

    option_analysis = analyze_option_contract(
        snap=snap,
        symbol=symbol,
        source=source,
        spot=spot,
        strike=strike,
        option_type=final_opt_type,
        expiry=expiry,
        dte=dte,
        atm_iv=iv,
        target_pct=base_tgt_pct,
        signal_kind=signal_kind,
        atr=macro_atr,
        room_pts=room_pts,
        chg_pct=chg_pct,
        intraday_ctx=({**intraday, "atr_14": atr} if signal_tf == "5m" and intraday else None),
    )
    est_premium = float(option_analysis["ltp"])
    iv = float(option_analysis["iv"])

    if recommended_action in ("BUY_CE", "BUY_PE") and not option_analysis["passed"]:
        reason = f"{tf_tag}[OPTION_CHECK] {option_analysis['block_reason']} | {option_analysis['summary']}"
        recommended_action = "HOLD"
        recommended_type = None
        signal_kind = str(option_analysis["block_kind"] or "OPTION_BLOCKED")
    elif recommended_action in ("BUY_CE", "BUY_PE"):
        reason = f"{reason} | {entry_price_plan['note']} | {option_analysis['summary']}"
    elif signal_kind == "NONE" and strategy_mode in ("REGIME_ADAPTIVE", "ML_META_STRATEGY"):
        reason = f"{reason} {entry_price_plan['note']}."

    lot_size = int(cfg.get("lot_size") or infer_lot_size(symbol))

    # Option Selling Strategies (Defined-Risk, SEBI Hedge-First): CREDIT_SPREAD & IRON_CONDOR_RANGE
    recommended_spread: Optional[dict[str, Any]] = None
    if strategy_mode in ("CREDIT_SPREAD", "IRON_CONDOR_RANGE"):
        wing_w = float(cfg.get("spread_wing_width_pts", 200.0) or 200.0)
        short_d = float(cfg.get("spread_short_delta", 0.22) or 0.22)
        sp_tgt_pct = float(cfg.get("spread_profit_target_pct", 55.0) or 55.0)
        sp_sl_mult = float(cfg.get("spread_sl_credit_mult", 1.5) or 1.5)
        reg_state_str = str(regime_state.get("state") or "RANGE_BOUND")
        kf_dir = str(kalman_state.get("direction") or "WAIT")
        c_wall = option_analysis.get("call_wall_strike")
        p_wall = option_analysis.get("put_wall_strike")
        orb_width_pct = ((orb_high - orb_low) / max(spot, 1.0)) * 100.0 if (orb_high > orb_low > 0) else 0.0

        recommended_action = "HOLD"
        recommended_type = None
        signal_kind = "NONE"

        if reg_state_str == "HIGH_VOL_SHOCK":
            signal_kind = "HIGH_VOL_SHOCK_BLOCK"
            reason = f"{tf_tag}[OPTION_SELL] Blocked {strategy_mode} during HIGH_VOL_SHOCK (ATR {regime_state['atr_pct']:.2f}%, IV {iv * 100:.1f}%)."
        elif strategy_mode == "CREDIT_SPREAD":
            bear_setup = (
                reg_state_str == "TRENDING_BEAR"
                or bear_trend_day
                or (direction == "BEARISH" and spot < prev_close)
                or failed_breakout_pe
                or rejection_triggered
                or vwap_reject_pe
                or pullback_pe
            ) and kf_dir != "UP"
            bull_setup = (
                reg_state_str == "TRENDING_BULL"
                or bull_trend_day
                or (direction == "BULLISH" and spot >= prev_close)
                or failed_breakdown_ce
                or vwap_reclaim_ce
                or pullback_ce
            ) and kf_dir != "DOWN"

            if option_type_pref == "CE":
                bull_setup = False
            elif option_type_pref == "PE":
                bear_setup = False

            chosen_spread_type = None
            if bear_setup and not bull_setup:
                chosen_spread_type = "BEAR_CALL_SPREAD"
            elif bull_setup and not bear_setup:
                chosen_spread_type = "BULL_PUT_SPREAD"
            elif bear_setup and bull_setup:
                chosen_spread_type = "BEAR_CALL_SPREAD" if chg_pct < 0 else "BULL_PUT_SPREAD"

            if chosen_spread_type:
                sp_plan = build_credit_spread_plan(
                    spread_type=chosen_spread_type,
                    snap=snap,
                    symbol=symbol,
                    source=source,
                    spot=spot,
                    expiry=expiry,
                    dte=dte,
                    iv=iv,
                    strike_step=strike_step,
                    lot_size=lot_size,
                    lots=base_lots,
                    wing_width_pts=wing_w,
                    short_delta=short_d,
                    profit_target_pct=sp_tgt_pct,
                    sl_credit_mult=sp_sl_mult,
                    anchor_level=(orb_high if chosen_spread_type == "BEAR_CALL_SPREAD" else orb_low) if (orb_high > orb_low > 0) else None,
                    wall_strike=c_wall if chosen_spread_type == "BEAR_CALL_SPREAD" else p_wall,
                )
                recommended_spread = sp_plan
                if sp_plan["passed"]:
                    recommended_action = "SELL_CALL_SPREAD" if chosen_spread_type == "BEAR_CALL_SPREAD" else "SELL_PUT_SPREAD"
                    recommended_type = sp_plan["option_type"]
                    signal_kind = chosen_spread_type
                    reason = f"{tf_tag}[OPTION_SELL] {sp_plan['summary']} | TGT {sp_plan['profit_target_pct']:.0f}% credit (₹{sp_plan['target_profit_rs']:,.0f}) · SL {sp_plan['sl_credit_mult']:.1f}× credit (₹{sp_plan['sl_loss_rs']:,.0f})."
                else:
                    signal_kind = "SPREAD_CREDIT_THIN"
                    reason = f"{tf_tag}[OPTION_SELL] {sp_plan['block_reason']} | {sp_plan['summary']}"
            else:
                reason = f"{tf_tag}[OPTION_SELL] Waiting for directional/rejection confirmation for Credit Spread ({meta_ctx}, Regime {reg_state_str}, KF {kf_dir})."
        elif strategy_mode == "IRON_CONDOR_RANGE":
            is_calm_range = (
                reg_state_str == "RANGE_BOUND"
                and not bear_trend_day
                and not bull_trend_day
                and kf_dir == "WAIT"
                and (orb_width_pct <= 0.85)
            )
            if is_calm_range:
                ic_plan = build_iron_condor_plan(
                    snap=snap,
                    symbol=symbol,
                    source=source,
                    spot=spot,
                    expiry=expiry,
                    dte=dte,
                    iv=iv,
                    strike_step=strike_step,
                    lot_size=lot_size,
                    lots=base_lots,
                    wing_width_pts=wing_w,
                    short_delta=min(0.20, short_d),
                    profit_target_pct=min(55.0, sp_tgt_pct),
                    sl_credit_mult=sp_sl_mult,
                    orb_high=orb_high if orb_high > 0 else None,
                    orb_low=orb_low if orb_low > 0 else None,
                    call_wall=c_wall,
                    put_wall=p_wall,
                )
                recommended_spread = ic_plan
                if ic_plan["passed"]:
                    recommended_action = "SELL_IRON_CONDOR"
                    recommended_type = "IRON_CONDOR"
                    signal_kind = "IRON_CONDOR_RANGE"
                    reason = f"{tf_tag}[OPTION_SELL] {ic_plan['summary']} | TGT {ic_plan['profit_target_pct']:.0f}% credit (₹{ic_plan['target_profit_rs']:,.0f}) · SL {ic_plan['sl_credit_mult']:.1f}× credit (₹{ic_plan['sl_loss_rs']:,.0f})."
                else:
                    signal_kind = "SPREAD_CREDIT_THIN"
                    reason = f"{tf_tag}[OPTION_SELL] {ic_plan['block_reason']} | {ic_plan['summary']}"
            else:
                signal_kind = "IC_REGIME_WAIT"
                reason = (
                    f"{tf_tag}[OPTION_SELL] Iron Condor paused — requires RANGE_BOUND + KF WAIT + calm ORB (<=0.85%). "
                    f"Current: Regime {reg_state_str}, KF {kf_dir}, ORB width {orb_width_pct:.2f}%."
                )

    # Strategy 4: Volatility-Aware Sizing & Dynamic Stops
    sizing = compute_vol_aware_sizing(
        base_lots=base_lots,
        lot_size=lot_size,
        est_premium=est_premium,
        equity=account_equity,
        risk_per_trade_pct=risk_per_trade_pct,
        base_sl_pct=base_sl_pct,
        base_tgt_pct=base_tgt_pct,
        atr_pct=float(regime_state["atr_pct"]),
        iv=iv,
        symbol=symbol,
        regime=regime_state,
        meta_label=meta_label,
        enabled=use_vol_sizing,
        signal_tf=signal_tf,
    )
    if (
        use_self_learning
        and self_learning_info["bandit_weight"] not in (0.0, 1.0)
        and sizing.get("recommended_lots", 0) >= 1
        and not sizing.get("risk_budget_exceeded")
    ):
        scaled = max(1, min(base_lots, int(math.floor(sizing["recommended_lots"] * self_learning_info["bandit_weight"] + 0.15))))
        if scaled != sizing["recommended_lots"]:
            sizing["recommended_lots"] = scaled
            sizing["summary"] += f" · Bandit×{self_learning_info['bandit_weight']:.2f}"
    if use_vol_sizing and use_triple_barrier:
        tb_plan["sl_pct"] = sizing["effective_stop_loss_pct"]
        tb_plan["target_pct"] = sizing["effective_target_pct"]
        tb_plan["reward_risk"] = round(sizing["effective_target_pct"] / max(sizing["effective_stop_loss_pct"], 1e-6), 2)
        cap_note = f" (spot TP capped at {tb_plan['target_capped_at']})" if tb_plan.get("target_capped_at") else ""
        tb_plan["barrier_note"] = (
            f"TP +{tb_plan['target_pct']:.1f}% / SL -{tb_plan['sl_pct']:.1f}% / "
            f"Time-Stop {tb_plan['horizon_bars']} bars ({tb_plan['max_hold_minutes']}m), R:R {tb_plan['reward_risk']:.2f}{cap_note}"
        )

    protective_exit_side = None
    protective_exit_reason = ""
    if failed_breakout_pe or orb_breakdown_pe or sharp_top_rejection_pe or (rejection_triggered and direction in ("BEARISH", "FLAT")):
        protective_exit_side = "CE"
        protective_exit_reason = (
            "FAILED_BREAKOUT_PE" if failed_breakout_pe else (
                "ORB_BREAKDOWN_PE" if orb_breakdown_pe else (
                    "SHARP_REJECTION_PE" if sharp_top_rejection_pe else "REJECTION"
                )
            )
        )
    elif failed_breakdown_ce or orb_breakout_ce or (breakout_triggered and direction == "BULLISH"):
        protective_exit_side = "PE"
        protective_exit_reason = (
            "FAILED_BREAKDOWN_CE" if failed_breakdown_ce else ("ORB_BREAKOUT_CE" if orb_breakout_ce else "BREAKOUT")
        )

    contract_scrip_code = None
    try:
        sc_field = "call_scrip_code" if final_opt_type == "CE" else "put_scrip_code"
        for row in (snap.get("option_chain") or []):
            if abs(float(row.get("strike") or 0) - float(strike)) < 0.01:
                sc_raw = row.get(sc_field)
                if sc_raw:
                    contract_scrip_code = int(sc_raw)
                break
    except (TypeError, ValueError):
        contract_scrip_code = None

    return {
        "ok": True,
        "symbol": symbol,
        "spot": spot,
        "prev_close": prev_close,
        "change_pct": chg_pct,
        "direction": direction,
        "trend_score": trend_score,
        "rsi_14": rsi,
        "atr_14": round(atr, 2),
        "next_resistance": next_res,
        "smoothed_resistance": smoothed_res,
        "next_support": next_sup,
        "res_distance_pct": round(res_dist_pct, 2),
        "sup_distance_pct": round(sup_dist_pct, 2),
        "near_resistance": near_resistance,
        "near_support": near_support,
        "tested_resistance": tested_resistance,
        "breakout_buffer_pts": bo_buf_pts,
        "rejection_drop_pts": rej_drop_pts,
        "resistance_test_band_pts": test_band_pts,
        "use_dynamic_thresholds": use_dynamic,
        "resistance_breakout_invalidation": breakout_triggered,
        "protective_exit_side": protective_exit_side,
        "protective_exit_reason": protective_exit_reason,
        "recommended_spread": recommended_spread,
        "strategy_mode": strategy_mode,
        "auto_switch_profile": auto_switch_profile,
        "auto_switch_profile_active": profile_active,
        "signal_kind": signal_kind,
        "signal_timeframe": signal_tf,
        "ema_9": round(ema_9, 2),
        "ema_20": round(ema20, 2),
        "intraday": intraday or None,
        "kalman": kalman_state,
        "news_gate": news_gate,
        "regime_state": regime_state,
        "entry_price_plan": entry_price_plan,
        "meta_label": meta_label,
        "triple_barrier": tb_plan,
        "option_analysis": option_analysis,
        "sizing": sizing,
        "self_learning": self_learning_info,
        "pcr_overall": snap.get("pcr_overall", 1.0),
        "iv": round(iv, 4),
        "action": recommended_action,
        "selected_option_type": option_type_pref,
        "allowed_by_selection": allowed_by_selection,
        "recommended_contract": {
            "option_type": final_opt_type,
            "strike": strike,
            "expiry": expiry,
            "dte": dte,
            "contract_symbol": make_contract_symbol(symbol, expiry, strike, final_opt_type),
            "ltp": est_premium,
            "lot_size": lot_size,
            "scrip_code": contract_scrip_code,
        },
        "reason": reason,
        "engine_mode": snap.get("engine_mode", "stdlib_sim"),
        "is_simulated": bool(snap.get("is_simulated", snap.get("engine_mode") in ("stdlib_sim", "sample_fallback"))),
        "options_is_demo": bool(snap.get("options_is_demo", False)),
        "fallback_notice": snap.get("fallback_notice") or None,
        "option_chain_error": snap.get("option_chain_error") or None,
        "note": snap.get("note", ""),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _parse_5paisa_order_response(resp: Any) -> tuple[bool, str, str]:
    """Strictly validate py5paisa place_order response across wrapped and flat dict shapes.

    Returns (ok, order_id, message). Never fabricates an order ID on failure or empty response.
    """
    if not isinstance(resp, dict) or not resp:
        return False, "", f"Empty or unexpected 5paisa response: {str(resp)[:200]}"

    head = resp.get("head") if isinstance(resp.get("head"), dict) else {}
    body = resp.get("body") if isinstance(resp.get("body"), dict) else resp

    head_status = head.get("status") if head.get("status") is not None else head.get("Status")
    body_status = body.get("Status") if body.get("Status") is not None else body.get("status")
    rms_code = body.get("RMSResponseCode") if body.get("RMSResponseCode") is not None else body.get("rmsResponseCode")
    msg = str(
        body.get("Message")
        or body.get("message")
        or head.get("statusDescription")
        or head.get("Status_description")
        or ""
    ).strip()

    if head_status is not None and str(head_status) not in ("0", ""):
        return False, "", f"5paisa order failed (head status={head_status}): {msg or str(resp)[:200]}"
    if body_status is not None and str(body_status) != "0":
        return False, "", f"5paisa order rejected (Status={body_status}): {msg or str(resp)[:200]}"
    if rms_code is not None and str(rms_code) not in ("0", ""):
        return False, "", f"5paisa RMS rejected (RMSResponseCode={rms_code}): {msg or str(resp)[:200]}"

    raw_id = body.get("BrokerOrderID")
    if raw_id in (None, "", 0, "0"):
        raw_id = body.get("ExchOrderID")
    if raw_id in (None, "", 0, "0"):
        return False, "", f"5paisa did not return a BrokerOrderID (Status={body_status}): {msg or str(resp)[:200]}"

    return True, str(raw_id), msg or "Submitted"


def quote_option(payload: dict[str, Any]) -> dict[str, Any]:
    mode = str(payload.get("mode") or "paper").lower().strip()
    prefer_live_quote = bool(payload.get("prefer_live_quote"))
    symbol = str(payload.get("symbol") or "^NSEI").upper().strip()
    option_type = str(payload.get("option_type") or "CE").upper().strip()
    strike = float(payload.get("strike") or 24450.0)
    expiry = str(payload.get("expiry") or "").strip()
    spot = float(payload.get("spot") or DEFAULT_SPOT_SEEDS.get(symbol, 24450.0))
    iv = float(payload.get("iv") or (0.16 if symbol.startswith("^") else 0.24))
    dte = float(payload.get("dte") or 5.0)
    broker_creds = payload.get("broker_credentials")

    if (mode == "live" or prefer_live_quote) and broker_creds:
        try:
            client = _build_user_5paisa_client(broker_creds)
            item = _resolve_option_item_5paisa(client, symbol, strike, option_type, expiry)
            live_ltp = float((item or {}).get("LastRate") or 0)
            raw_sc = (item or {}).get("ScripCode")
            scrip_code = None
            if raw_sc:
                try:
                    scrip_code = int(raw_sc)
                except (TypeError, ValueError):
                    scrip_code = None
            if live_ltp > 0:
                return {
                    "ok": True,
                    "symbol": symbol,
                    "option_type": option_type,
                    "strike": strike,
                    "expiry": expiry or None,
                    "spot": round(spot, 2),
                    "ltp": round(live_ltp, 2),
                    "scrip_code": scrip_code,
                    "source": "5paisa_live",
                }
        except Exception as exc:
            return {
                "ok": True,
                "symbol": symbol,
                "option_type": option_type,
                "strike": strike,
                "expiry": expiry or None,
                "spot": round(spot, 2),
                "ltp": black_scholes_price(spot, strike, option_type, dte, iv),
                "scrip_code": None,
                "source": "black_scholes_fallback",
                "warning": str(exc),
            }

    ltp = black_scholes_price(spot, strike, option_type, dte, iv)
    return {
        "ok": True,
        "symbol": symbol,
        "option_type": option_type,
        "strike": strike,
        "spot": round(spot, 2),
        "ltp": ltp,
        "scrip_code": None,
        "source": "black_scholes",
    }


def execute_order(payload: dict[str, Any], side: str) -> dict[str, Any]:
    mode = str(payload.get("mode") or "paper").lower().strip()
    symbol = str(payload.get("symbol") or "^NSEI").upper().strip()
    option_type = str(payload.get("option_type") or "CE").upper().strip()
    side = str(side or "").upper().strip()
    broker_creds = payload.get("broker_credentials")
    if broker_creds is not None and not isinstance(broker_creds, dict):
        return {"ok": False, "error": "Broker credentials must be an object."}
    if mode not in ("paper", "live"):
        return {"ok": False, "error": "Order mode must be paper or live."}
    if side not in ("BUY", "SELL"):
        return {"ok": False, "error": "Order side must be BUY or SELL."}
    if option_type not in ("CE", "PE"):
        return {"ok": False, "error": "Option type must be CE or PE."}

    def finite_number(value: Any, label: str, default: Optional[float] = None) -> float:
        if value is None or value == "":
            if default is not None:
                return default
            raise ValueError(f"{label} is required.")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label} must be a number.") from exc
        if not math.isfinite(number):
            raise ValueError(f"{label} must be finite.")
        return number

    def finite_integer(value: Any, label: str, default: Optional[int] = None) -> int:
        number = finite_number(value, label, float(default) if default is not None else None)
        if not number.is_integer():
            raise ValueError(f"{label} must be a whole number.")
        return int(number)

    try:
        strike = finite_number(payload.get("strike"), "Strike", 24450.0)
        lot_size = finite_integer(payload.get("lot_size"), "Lot size", infer_lot_size(symbol))
        raw_lots = payload.get("lots")
        raw_quantity = payload.get("quantity")
        if raw_lots in (None, ""):
            if raw_quantity in (None, ""):
                lots = 1
            else:
                provided_quantity = finite_integer(raw_quantity, "Quantity")
                if lot_size <= 0 or provided_quantity % lot_size:
                    raise ValueError("Quantity must be an exact multiple of lot size.")
                lots = provided_quantity // lot_size
        else:
            lots = finite_integer(raw_lots, "Lots")
        quantity = (
            finite_integer(raw_quantity, "Quantity")
            if raw_quantity not in (None, "")
            else lots * lot_size
        )
        expiry = str(payload.get("expiry") or next_weekly_expiry(symbol)[0]).strip()
        if datetime.strptime(expiry, "%Y-%m-%d").strftime("%Y-%m-%d") != expiry:
            raise ValueError("Expiry must use YYYY-MM-DD format.")
        broker_name = str(payload.get("broker") or "5paisa").lower().strip()
        raw_order_type = payload.get("order_type") or (
            broker_creds.get("order_type") if broker_creds else None
        )
        order_type = str(raw_order_type or "LIMIT").upper().strip()
        price_default = 100.0 if mode == "paper" else (0.0 if order_type == "MARKET" else None)
        price = finite_number(payload.get("price"), "Price", price_default)
        limit_buffer_pct = finite_number(
            payload.get("limit_buffer_pct")
            if payload.get("limit_buffer_pct") is not None
            else (broker_creds.get("limit_buffer_pct") if broker_creds else None),
            "Limit buffer",
            2.0,
        )
    except (ValueError, TypeError, OverflowError) as exc:
        return {"ok": False, "error": str(exc)}
    if strike <= 0:
        return {"ok": False, "error": "Strike must be greater than zero."}
    if not 1 <= lot_size <= 5000 or not 1 <= lots <= 50:
        return {"ok": False, "error": "Lot size must be 1–5000 and lots must be 1–50."}
    if quantity <= 0 or quantity != lots * lot_size:
        return {"ok": False, "error": "Quantity must equal lots multiplied by lot size."}
    if order_type not in ("LIMIT", "MARKET"):
        return {"ok": False, "error": "Order type must be LIMIT or MARKET."}
    if price < 0 or (order_type == "LIMIT" and price <= 0):
        return {"ok": False, "error": "LIMIT orders require a price greater than zero."}
    is_intraday = bool(payload.get("is_intraday", True))

    if mode == "paper":
        slip_bps = 8.0
        fill = price * (1.0 + slip_bps / 10000.0) if side == "BUY" else price * (1.0 - slip_bps / 10000.0)
        fill = round(max(0.5, fill), 2)
        fees = estimate_fees(fill, quantity)
        return {
            "ok": True,
            "mode": "paper",
            "broker": "paper",
            "order_id": f"PAPER-{int(datetime.now(timezone.utc).timestamp() * 1000)}",
            "side": side,
            "fill_price": fill,
            "quantity": quantity,
            "lots": lots,
            "fees": fees,
            "status": "FILLED",
            "message": f"Paper {side} filled {quantity} qty @ {fill:.2f} (est. fees {fees:.2f}).",
        }

    # LIVE execution requires per-user decrypted broker credentials
    if not broker_creds:
        return {
            "ok": False,
            "error": f"No {broker_name} broker credentials linked for this account. Link your keys in Account → My Broker.",
        }

    try:
        from engine.brokers import OrderRequest, get_broker_adapter

        adapter = get_broker_adapter(broker_name)
        req = OrderRequest(
            symbol=symbol,
            option_type=option_type,
            strike=strike,
            expiry=expiry,
            side=side,
            quantity=quantity,
            lots=lots,
            lot_size=lot_size,
            price=price,
            is_intraday=is_intraday,
            order_type=order_type,
            limit_buffer_pct=limit_buffer_pct,
        )
        return adapter.place_order(broker_creds, req).to_dict()
    except Exception as exc:
        return {"ok": False, "broker": broker_name, "error": f"{broker_name} live order failed: {exc}"}


def test_broker(payload: dict[str, Any]) -> dict[str, Any]:
    broker_name = str(payload.get("broker") or "5paisa").lower().strip()
    creds = payload.get("broker_credentials") or {}
    if not creds:
        return {"ok": False, "broker": broker_name, "error": "No credentials provided."}
    try:
        from engine.brokers import get_broker_adapter

        adapter = get_broker_adapter(broker_name)
        return adapter.test_connection(creds)
    except Exception as exc:
        return {"ok": False, "broker": broker_name, "error": str(exc)}


def list_contracts(payload: dict[str, Any]) -> dict[str, Any]:
    """Return upcoming weekly expiries and selectable CE/PE strikes around spot."""
    symbol = str(payload.get("symbol") or "^NSEI").upper().strip()
    source = str(payload.get("data_source") or "sample").lower().strip()
    broker_creds = payload.get("broker_credentials")
    requested_expiry = str(payload.get("expiry") or "").strip()

    snap = _full_market_snapshot(
        symbol,
        source=source,
        broker_creds=broker_creds,
        selected_expiry=requested_expiry,
    )
    spot = float(snap["spot"])
    iv = float(snap.get("iv", 0.16))
    strike_step = infer_strike_step(spot, symbol)
    lot_size = infer_lot_size(symbol)
    atm_strike = round(spot / strike_step) * strike_step

    # Prefer real active exchange expiries from 5paisa when connected
    expiries: list[dict[str, Any]] = []
    if source == "5paisa" and broker_creds:
        try:
            _fp_client = _build_user_5paisa_client(broker_creds)
            live_exps = get_live_expiries_5paisa(_fp_client, symbol)
            expiries = [
                {"date": e["date"], "label": e["label"], "dte": e["dte"]}
                for e in live_exps[:6]
            ]
        except Exception:
            expiries = []

    if not expiries:
        # Fallback: nearest 4 weekly Tuesday expiries for NIFTY, or monthly last-Tuesday expiries otherwise
        base_exp, base_dte = next_weekly_expiry(symbol)
        base_dt = datetime.strptime(base_exp, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        now_ist_date = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).date()
        if _is_weekly_expiry_symbol(symbol):
            for i in range(4):
                exp_dt = base_dt + timedelta(days=7 * i)
                expiries.append({
                    "date": exp_dt.strftime("%Y-%m-%d"),
                    "label": exp_dt.strftime("%d %b %Y"),
                    "dte": float(max(1, base_dte + 7 * i)),
                })
        else:
            year, month = base_dt.year, base_dt.month
            for i in range(4):
                exp_dt = _last_tuesday_of_month(year, month)
                dte = float(max(1, (exp_dt.date() - now_ist_date).days))
                expiries.append({
                    "date": exp_dt.strftime("%Y-%m-%d"),
                    "label": exp_dt.strftime("%d %b %Y"),
                    "dte": dte,
                })
                month += 1
                if month > 12:
                    year += 1
                    month = 1

    selected_exp = expiries[0]
    if requested_expiry:
        for e in expiries:
            if e["date"] == requested_expiry:
                selected_exp = e
                break

    chain_map: dict[float, dict[str, Any]] = {}
    for row in snap.get("option_chain", []) or []:
        k = round(float(row.get("strike", 0) or 0), 2)
        if k > 0:
            chain_map[k] = row

    contracts = []
    for offset in range(-7, 8):
        strike = round(atm_strike + offset * strike_step, 2)
        if strike <= 0:
            continue
        live_row = chain_map.get(strike)
        ce_ltp = float(live_row.get("call_ltp", 0) or 0) if live_row else 0.0
        pe_ltp = float(live_row.get("put_ltp", 0) or 0) if live_row else 0.0
        if ce_ltp <= 0:
            ce_ltp = black_scholes_price(spot, strike, "CE", selected_exp["dte"], iv)
        if pe_ltp <= 0:
            pe_ltp = black_scholes_price(spot, strike, "PE", selected_exp["dte"], iv)

        ce_iv = float(live_row.get("call_iv", 0) or round(iv * 100, 1)) if live_row else round(iv * 100, 1)
        pe_iv = float(live_row.get("put_iv", 0) or round(iv * 100, 1)) if live_row else round(iv * 100, 1)
        ce_oi = int(live_row.get("call_oi", 0) or 0) if live_row else 0
        pe_oi = int(live_row.get("put_oi", 0) or 0) if live_row else 0

        if offset == 0:
            ce_money = pe_money = "ATM"
        elif offset < 0:
            ce_money, pe_money = f"ITM{abs(offset)}", f"OTM{abs(offset)}"
        else:
            ce_money, pe_money = f"OTM{offset}", f"ITM{offset}"

        contracts.append({
            "strike": strike,
            "is_atm": offset == 0,
            "distance_pct": round(((strike - spot) / max(spot, 1e-6)) * 100.0, 2),
            "ce_symbol": make_contract_symbol(symbol, selected_exp["date"], strike, "CE"),
            "pe_symbol": make_contract_symbol(symbol, selected_exp["date"], strike, "PE"),
            "call_ltp": round(ce_ltp, 2),
            "put_ltp": round(pe_ltp, 2),
            "call_iv": round(ce_iv, 2),
            "put_iv": round(pe_iv, 2),
            "call_oi": ce_oi,
            "put_oi": pe_oi,
            "ce_moneyness": ce_money,
            "pe_moneyness": pe_money,
        })

    return {
        "ok": True,
        "symbol": symbol,
        "spot": round(spot, 2),
        "atm_strike": atm_strike,
        "strike_step": strike_step,
        "lot_size": lot_size,
        "expiry": selected_exp["date"],
        "expiries": expiries,
        "contracts": contracts,
        "engine_mode": snap.get("engine_mode", "stdlib_sim"),
        "is_simulated": snap.get("engine_mode") != "5paisa_live",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _synthetic_sample_bars(symbol: str, count: int = 120) -> list[dict[str, Any]]:
    """Deterministic OHLCV series strictly for sample demo mode when pandas/data_loader aren't installed."""
    base = float(DEFAULT_SPOT_SEEDS.get(symbol.upper().strip(), 24450.0))
    rng = random.Random(f"wf:{symbol.upper().strip()}")
    now = datetime.now(timezone.utc)
    bars = []
    px = base * 0.94
    for i in range(count):
        dt = (now - timedelta(days=count - i)).strftime("%Y-%m-%d")
        drift = 0.00055 + math.sin(i / 7.5) * 0.0032
        shock = rng.uniform(-0.0085, 0.0085)
        o = px
        c = max(10.0, o * (1.0 + drift + shock))
        hi = max(o, c) * (1.0 + abs(rng.uniform(0.001, 0.006)))
        lo = min(o, c) * (1.0 - abs(rng.uniform(0.001, 0.006)))
        bars.append({"date": dt, "open": round(o, 2), "high": round(hi, 2), "low": round(lo, 2), "close": round(c, 2), "volume": int(rng.randint(100000, 900000))})
        px = c
    return bars


def retrain_learning_action(payload: dict[str, Any]) -> dict[str, Any]:
    """Run Approaches 1, 2, and 3 (walk-forward champion/challenger, trade feedback, regime bandit)."""
    from engine.self_learner import run_learning_cycle

    cfg = payload.get("config") or {}
    symbol = str(cfg.get("symbol") or payload.get("symbol") or "^NSEI").upper().strip()
    source = str(cfg.get("data_source") or payload.get("data_source") or "sample").lower().strip()
    broker_creds = payload.get("broker_credentials")
    closed_trades = payload.get("closed_trades") or []
    previous_state = payload.get("previous_state") if isinstance(payload.get("previous_state"), dict) else None
    horizon = max(1, min(10, int(payload.get("horizon") or 1)))
    cost_bps = float(payload.get("cost_bps") or 5.0)

    history_bars: list[dict[str, Any]] = list(payload.get("history_bars") or [])
    if not history_bars:
        snap = _full_market_snapshot(symbol, source=source, broker_creds=broker_creds)
        history_bars = list(snap.get("history_bars") or [])
    if not history_bars and source == "sample":
        history_bars = _synthetic_sample_bars(symbol, count=120)
        source = "sample_synth"

    current_params = payload.get("current_params") if isinstance(payload.get("current_params"), dict) else {
        "target_pct": float(cfg.get("target_pct", 25.0) or 25.0),
        "stop_loss_pct": float(cfg.get("stop_loss_pct", 20.0) or 20.0),
        "trailing_sl_pct": float(cfg.get("trailing_sl_pct", 15.0) or 15.0),
        "pnl_drop_exit_pct": float(cfg.get("pnl_drop_exit_pct", 15.0) or 0.0),
        "breakout_buffer_pts": float(cfg.get("breakout_buffer_pts", 15.0) or 15.0),
        "rejection_drop_pts": float(cfg.get("rejection_drop_pts", 25.0) or 25.0),
    }

    return run_learning_cycle(
        symbol=symbol,
        source=source,
        history_bars=history_bars,
        closed_trades=closed_trades,
        previous_state=previous_state,
        horizon=horizon,
        cost_bps=cost_bps,
        current_params=current_params,
    )


def main() -> None:
    raw = sys.stdin.read().strip()
    if not raw:
        print(json.dumps({"ok": False, "error": "Empty stdin JSON payload."}))
        sys.exit(1)

    try:
        payload = json.loads(raw)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"Invalid JSON payload: {exc}"}))
        sys.exit(1)

    action = str(payload.get("action") or "").lower().strip()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            if action == "evaluate":
                result = evaluate_signal(payload)
            elif action == "retrain_learning":
                result = retrain_learning_action(payload)
            elif action == "list_contracts":
                result = list_contracts(payload)
            elif action == "quote":
                result = quote_option(payload)
            elif action == "open_order":
                ord_side = str(payload.get("side") or "BUY").upper().strip()
                result = execute_order(payload, side=ord_side)
            elif action == "close_order":
                ord_side = str(payload.get("side") or "SELL").upper().strip()
                result = execute_order(payload, side=ord_side)
            elif action == "test_broker":
                result = test_broker(payload)
            else:
                result = {"ok": False, "error": f"Unknown action: {action}"}
        print(json.dumps(result))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Motilal Oswal OpenAPI (MOFSL v5) BrokerExecutionAdapter.

Supports both Production (https://openapi.motilaloswal.com) and UAT Sandbox
(https://openapi.motilaloswaluat.com) via `creds["use_uat"] = True`, daily
NSEFO scrip-master caching, and SEBI-compliant MPP-safe LIMIT order defaults.
"""

from __future__ import annotations

import os
import socket
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from engine.brokers.base import (
    BaseBrokerAdapter,
    BrokerCapabilities,
    OrderRequest,
    OrderResult,
    round_to_tick,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SCRIP_CACHE_FILE = ROOT_DIR / "data" / "mofsl_nsefo_scrips.csv"

MOFSL_PROD_BASE = "https://openapi.motilaloswal.com"
MOFSL_UAT_BASE = "https://openapi.motilaloswaluat.com"
MOFSL_PORTAL_LOGIN = "https://invest.motilaloswal.com/OpenAPI/Login.aspx"

try:
    IST: Any = ZoneInfo("Asia/Kolkata")
except Exception:
    IST = timezone(timedelta(hours=5, minutes=30))

_UNDERLYING_MAP: dict[str, str] = {
    "^NSEI": "NIFTY",
    "NIFTY": "NIFTY",
    "NIFTY50": "NIFTY",
    "^NSEBANK": "BANKNIFTY",
    "BANKNIFTY": "BANKNIFTY",
    "FINNIFTY": "FINNIFTY",
    "MIDCPNIFTY": "MIDCPNIFTY",
}


def _normalize_underlying(symbol: str) -> str:
    sym = str(symbol or "").upper().strip()
    if sym in _UNDERLYING_MAP:
        return _UNDERLYING_MAP[sym]
    if sym.endswith((".NS", ".BO")):
        return sym.rsplit(".", 1)[0]
    return sym.lstrip("^")


def _default_local_ip() -> str:
    try:
        return socket.gethostbyname(socket.gethostname())
    except Exception:
        return "127.0.0.1"


def _default_mac() -> str:
    node = uuid.getnode()
    return ":".join(f"{(node >> ele) & 0xFF:02X}" for ele in range(40, -1, -8))


class MofslAdapter(BaseBrokerAdapter):
    name = "mofsl"
    display_name = "Motilal Oswal (MOFSL)"
    capabilities = BrokerCapabilities(
        supports_fno_options=True,
        supports_intraday=True,
        supports_uat_sandbox=True,
        requires_static_ip=True,
        daily_token_reset_ist="06:00",
        quantity_unit="lots",
        portal_login_url=MOFSL_PORTAL_LOGIN,
    )

    def _base_url(self, creds: dict[str, Any]) -> str:
        return MOFSL_UAT_BASE if bool(creds.get("use_uat")) else MOFSL_PROD_BASE

    def _headers(self, creds: dict[str, Any]) -> dict[str, str]:
        api_key = str(creds.get("api_key") or "").strip()
        auth_token = str(creds.get("access_token") or creds.get("auth_token") or "").strip()
        client_code = str(creds.get("client_code") or "").strip()
        public_ip = str(creds.get("public_ip") or creds.get("client_public_ip") or "").strip() or "127.0.0.1"
        local_ip = str(creds.get("local_ip") or creds.get("client_local_ip") or "").strip() or _default_local_ip()
        mac_addr = str(creds.get("mac_address") or "").strip() or _default_mac()
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "MOSL/V.1.1.0",
            "ApiKey": api_key,
            "Authorization": auth_token,
            "ClientLocalIp": local_ip,
            "ClientPublicIp": public_ip,
            "MacAddress": mac_addr,
            "SourceId": "WEB",
        }
        if client_code:
            headers["vendorinfo"] = client_code
        return headers

    def _post_json(self, creds: dict[str, Any], path: str, body: Optional[dict[str, Any]] = None, timeout: float = 15.0) -> dict[str, Any]:
        url = f"{self._base_url(creds)}{path}"
        resp = requests.post(url, headers=self._headers(creds), json=body or {}, timeout=timeout)
        try:
            data = resp.json()
        except Exception:
            data = {"status": "ERROR", "message": f"HTTP {resp.status_code}: {resp.text[:240]}"}
        if not isinstance(data, dict):
            return {"status": "ERROR", "message": f"Unexpected response from Motilal Oswal: {str(data)[:200]}"}
        if resp.status_code >= 400 and str(data.get("status", "")).upper() != "SUCCESS":
            data.setdefault("status", "ERROR")
            data.setdefault("message", f"HTTP {resp.status_code}")
        return data

    def test_connection(self, creds: dict[str, Any]) -> dict[str, Any]:
        token = (creds or {}).get("access_token") or (creds or {}).get("auth_token")
        if not creds or not creds.get("api_key") or not token:
            return {
                "ok": False,
                "broker": self.name,
                "error": "Motilal Oswal API Key and daily Access Token are required.",
            }
        try:
            client_code = str(creds.get("client_code") or "").strip()
            body = {"clientcode": client_code} if client_code else {}
            res = self._post_json(creds, "/rest/login/v5/getprofile", body=body, timeout=15.0)
            ok = str(res.get("status") or "").upper() == "SUCCESS"
            env_label = "UAT Sandbox" if creds.get("use_uat") else "Production"
            if not ok:
                msg = res.get("message") or "Motilal Oswal session verification failed (tokens expire daily at 6:00 AM IST)."
                err_code = res.get("errorcode") or ""
                return {
                    "ok": False,
                    "broker": self.name,
                    "is_uat": bool(creds.get("use_uat")),
                    "error": f"{msg}{f' ({err_code})' if err_code else ''}",
                    "checked_at": datetime.now(timezone.utc).isoformat(),
                }
            profile = res.get("data") if isinstance(res.get("data"), dict) else res
            name = profile.get("name") or profile.get("Name") or client_code or "Verified Client"
            return {
                "ok": True,
                "broker": self.name,
                "is_uat": bool(creds.get("use_uat")),
                "message": f"Motilal Oswal ({env_label}) verified for {name}.",
                "profile": {
                    "name": name,
                    "exchanges": profile.get("exchanges") or profile.get("Exchanges") or "",
                },
                "checked_at": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as exc:
            return {"ok": False, "broker": self.name, "error": f"Motilal Oswal test failed: {exc}"}

    def _load_nsefo_scrips(self, creds: dict[str, Any], force_refresh: bool = False) -> pd.DataFrame:
        today_ist = datetime.now(IST).date().isoformat()
        if not force_refresh and SCRIP_CACHE_FILE.exists():
            try:
                mtime_date = datetime.fromtimestamp(SCRIP_CACHE_FILE.stat().st_mtime, tz=IST).date().isoformat()
                if mtime_date == today_ist and SCRIP_CACHE_FILE.stat().st_size > 1024:
                    return pd.read_csv(SCRIP_CACHE_FILE, low_memory=False)
            except Exception:
                pass

        url = f"{self._base_url(creds)}/getscripmastercsv?name=NSEFO"
        resp = requests.get(url, headers=self._headers(creds), timeout=20.0)
        resp.raise_for_status()
        if not resp.content or len(resp.content) < 100:
            raise RuntimeError("Motilal Oswal returned an empty NSEFO scrip master.")
        SCRIP_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = SCRIP_CACHE_FILE.with_name(f"{SCRIP_CACHE_FILE.name}.{os.getpid()}.tmp")
        tmp.write_bytes(resp.content)
        os.replace(tmp, SCRIP_CACHE_FILE)
        return pd.read_csv(SCRIP_CACHE_FILE, low_memory=False)

    @staticmethod
    def _match_contract_in_df(
        df: pd.DataFrame,
        symbol: str,
        strike: float,
        option_type: str,
        expiry: str,
    ) -> dict[str, Any]:
        col_map = {str(c).strip().lower(): c for c in df.columns}

        def pick(*names: str) -> Optional[str]:
            for n in names:
                if n.lower() in col_map:
                    return col_map[n.lower()]
            return None

        tok_col = pick("symboltoken", "scripcode", "token")
        sym_col = pick("symbolname", "symbol", "underlying", "scripshortname")
        exp_col = pick("expirydate", "expiry", "expdate")
        strk_col = pick("strikeprice", "strike")
        opt_col = pick("optiontype", "opttype", "cp")
        lot_col = pick("minlotqty", "lotsize", "boardlotquantity", "marketlot")

        if not all([tok_col, sym_col, exp_col, strk_col, opt_col]):
            return {
                "ok": False,
                "error": f"Unexpected Motilal Oswal NSEFO scrip master columns: {list(df.columns)[:10]}",
            }

        underlying = _normalize_underlying(symbol)
        opt_clean = str(option_type or "CE").upper().strip()
        exp_clean = str(expiry or "").strip()[:10]

        sub = df[df[sym_col].astype(str).str.strip().str.upper() == underlying].copy()
        if sub.empty:
            return {"ok": False, "error": f"Underlying '{underlying}' not found in Motilal Oswal NSEFO scrip master."}

        sub["_opt"] = sub[opt_col].astype(str).str.strip().str.upper()
        sub = sub[sub["_opt"] == opt_clean]
        if sub.empty:
            return {"ok": False, "error": f"No {opt_clean} contracts found for {underlying}."}

        sub["_strike"] = pd.to_numeric(sub[strk_col], errors="coerce")
        sub["_exp"] = pd.to_datetime(sub[exp_col], errors="coerce").dt.strftime("%Y-%m-%d")

        # Handle paise-scaled strikes (e.g., 2500000 for 25000) if present
        med_strike = float(sub["_strike"].dropna().median()) if not sub["_strike"].dropna().empty else 0.0
        target_strike = float(strike) * 100.0 if (med_strike > 500_000 and strike < 200_000) else float(strike)

        matched = sub[(sub["_strike"] - target_strike).abs() <= max(1.0, target_strike * 0.0005)]
        if exp_clean:
            by_exp = matched[matched["_exp"] == exp_clean]
            if not by_exp.empty:
                matched = by_exp
            else:
                # Nearest upcoming expiry on or after requested date
                upcoming = matched[matched["_exp"] >= exp_clean].sort_values("_exp")
                if not upcoming.empty:
                    matched = upcoming.head(1)
        else:
            today_iso = datetime.now(IST).date().isoformat()
            upcoming = matched[matched["_exp"] >= today_iso].sort_values("_exp")
            if not upcoming.empty:
                matched = upcoming.head(1)

        if matched.empty:
            return {
                "ok": False,
                "error": f"Could not resolve Motilal Oswal symboltoken for {underlying} {exp_clean} {strike} {opt_clean}.",
            }

        row = matched.iloc[0]
        token_val = int(pd.to_numeric(row[tok_col], errors="coerce"))
        lot_size = int(pd.to_numeric(row[lot_col], errors="coerce")) if lot_col and pd.notna(row[lot_col]) else 75
        return {
            "ok": True,
            "symboltoken": token_val,
            "scrip_code": token_val,
            "expiry": str(row["_exp"]),
            "lot_size": max(1, lot_size),
            "underlying": underlying,
        }

    def resolve_contract(
        self,
        creds: dict[str, Any],
        symbol: str,
        strike: float,
        option_type: str,
        expiry: str,
    ) -> dict[str, Any]:
        try:
            df = self._load_nsefo_scrips(creds)
            return self._match_contract_in_df(df, symbol, strike, option_type, expiry)
        except Exception as exc:
            return {"ok": False, "error": f"Failed to load Motilal Oswal NSEFO scrip master: {exc}"}

    def place_order(self, creds: dict[str, Any], req: OrderRequest) -> OrderResult:
        is_uat = bool(creds.get("use_uat"))
        token = (creds or {}).get("access_token") or (creds or {}).get("auth_token")
        if not creds or not creds.get("api_key") or not token:
            return OrderResult(
                ok=False,
                broker=self.name,
                side=req.side,
                is_uat=is_uat,
                error="Motilal Oswal API Key and daily Access Token are missing. Update them in Account → My Broker.",
            )

        resolved = self.resolve_contract(creds, req.symbol, req.strike, req.option_type, req.expiry)
        if not resolved.get("ok"):
            return OrderResult(
                ok=False,
                broker=self.name,
                side=req.side,
                is_uat=is_uat,
                error=str(resolved.get("error") or "Contract resolution failed."),
            )

        symboltoken = int(resolved["symboltoken"])
        official_lot = int(resolved.get("lot_size") or req.lot_size or 75)
        lots = int(req.lots) if int(req.lots or 0) >= 1 else max(1, round(int(req.quantity) / max(1, official_lot)))
        effective_qty = lots * official_lot

        # Default to SEBI MPP-safe LIMIT order with configurable buffer (+2% BUY / -2% SELL)
        order_type = str(creds.get("order_type") or req.order_type or "LIMIT").upper().strip()
        if order_type not in ("LIMIT", "MARKET"):
            order_type = "LIMIT"
        buf_pct = float(creds.get("limit_buffer_pct") if creds.get("limit_buffer_pct") is not None else req.limit_buffer_pct)
        buf_pct = max(0.25, min(15.0, buf_pct))

        ref_price = float(req.price or 0.0)
        if order_type == "LIMIT" and ref_price > 0:
            order_price = (
                round_to_tick(ref_price * (1.0 + buf_pct / 100.0))
                if req.side.upper() == "BUY"
                else round_to_tick(max(0.05, ref_price * (1.0 - buf_pct / 100.0)))
            )
        else:
            order_price = 0.0
            order_type = "MARKET"

        product_type = str(creds.get("product_type") or ("Normal" if req.is_intraday else "Normal")).strip() or "Normal"
        if product_type not in ("Normal", "ValuePlus", "Delivery", "SellFromDP"):
            product_type = "Normal"

        payload = {
            "clientcode": "",  # Blank for direct investor client; required only for Dealer logins
            "exchange": "NSEFO",
            "symboltoken": symboltoken,
            "buyorsell": "BUY" if req.side.upper() == "BUY" else "SELL",
            "ordertype": order_type,
            "producttype": product_type,
            "orderduration": "DAY",
            "price": order_price,
            "triggerprice": 0,
            "quantityinlot": lots,
            "disclosedquantity": 0,
            "amoorder": "N",
            "algoid": str(creds.get("algo_id") or "").strip(),
            "goodtilldate": "",
            "tag": str(req.tag or "MKTSCOPE")[:10],
        }

        try:
            res = self._post_json(creds, "/rest/trans/v2/placeorder", body=payload, timeout=15.0)
            ok = str(res.get("status") or "").upper() == "SUCCESS"
            order_id = str(res.get("uniqueorderid") or "").strip()
            msg = str(res.get("message") or "").strip()
            err_code = str(res.get("errorcode") or "").strip()
            if not ok or not order_id:
                return OrderResult(
                    ok=False,
                    broker=self.name,
                    side=req.side.upper(),
                    scrip_code=symboltoken,
                    is_uat=is_uat,
                    error=f"Motilal Oswal order rejected: {msg or 'Unknown error'}{f' ({err_code})' if err_code else ''}",
                    raw=res,
                )

            from engine.auto_trader import estimate_fees

            fees = estimate_fees(ref_price or order_price, effective_qty)
            env_tag = "UAT" if is_uat else "LIVE"
            return OrderResult(
                ok=True,
                broker=self.name,
                mode="live",
                order_id=order_id,
                scrip_code=symboltoken,
                side=req.side.upper(),
                fill_price=round(ref_price if ref_price > 0 else order_price, 2),
                quantity=effective_qty,
                lots=lots,
                fees=fees,
                status="SUBMITTED",
                is_uat=is_uat,
                message=(
                    f"Motilal Oswal ({env_tag}) {req.side.upper()} {lots}L ({effective_qty} qty) "
                    f"{order_type}{f' @ ₹{order_price:.2f}' if order_price > 0 else ''} submitted (OrderID: {order_id}). {msg}"
                ),
                raw=res,
            )
        except Exception as exc:
            return OrderResult(
                ok=False,
                broker=self.name,
                side=req.side.upper(),
                scrip_code=symboltoken,
                is_uat=is_uat,
                error=f"Motilal Oswal order request failed: {exc}",
            )

    def cancel_order(self, creds: dict[str, Any], order_id: str) -> dict[str, Any]:
        try:
            res = self._post_json(creds, "/rest/trans/v2/cancelorder", body={"clientcode": "", "uniqueorderid": str(order_id)})
            ok = str(res.get("status") or "").upper() == "SUCCESS"
            return {"ok": ok, "broker": self.name, "order_id": order_id, "message": res.get("message", ""), "raw": res}
        except Exception as exc:
            return {"ok": False, "broker": self.name, "error": str(exc)}

    def get_order_book(self, creds: dict[str, Any]) -> dict[str, Any]:
        try:
            res = self._post_json(creds, "/rest/book/v5/getorderbook", body={})
            ok = str(res.get("status") or "").upper() == "SUCCESS"
            orders = res.get("data") if isinstance(res.get("data"), list) else []
            return {"ok": ok, "broker": self.name, "orders": orders, "message": res.get("message", "")}
        except Exception as exc:
            return {"ok": False, "broker": self.name, "error": str(exc)}

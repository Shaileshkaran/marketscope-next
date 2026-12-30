"""Motilal Oswal OpenAPI v5 MarketDataProvider adapter (per-user BYOB live data).

Reads per-user Motilal Oswal credentials strictly from managed child-process
environment variables (set from the caller's own encrypted vault row, never shared).
Combines historical daily OHLCV + NSE F&O Bhavcopy OI with live Motilal Oswal
spot LTP (`/rest/marketdata/v1/getltpdata`) when available.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd
import requests

from engine.brokers.mofsl import MOFSL_PROD_BASE, MOFSL_UAT_BASE, MofslAdapter
from engine.data_loader import MarketMeta
from engine.providers.base import BaseMarketDataProvider, MarketBundle, ProviderCapabilities
from engine.providers.eod_free import EodFreeProvider

# Standard NSE index scrip tokens used by Motilal Oswal OpenAPI v5 getltpdata
_MOFSL_INDEX_TOKENS: dict[str, tuple[str, int]] = {
    "^NSEI": ("NSE", 999920000),
    "NIFTY": ("NSE", 999920000),
    "^NSEBANK": ("NSE", 999920005),
    "BANKNIFTY": ("NSE", 999920005),
    "FINNIFTY": ("NSE", 999920041),
}


def _read_mofsl_env_creds() -> Optional[dict[str, Any]]:
    api_key = os.environ.get("MOFSL_API_KEY", "").strip()
    access_token = os.environ.get("MOFSL_ACCESS_TOKEN", "").strip()
    if not api_key or not access_token:
        return None
    return {
        "api_key": api_key,
        "access_token": access_token,
        "client_code": os.environ.get("MOFSL_CLIENT_CODE", "").strip(),
        "public_ip": os.environ.get("MOFSL_PUBLIC_IP", "").strip() or "127.0.0.1",
        "use_uat": os.environ.get("MOFSL_USE_UAT", "").strip().lower() in ("1", "true", "yes"),
    }


def fetch_mofsl_spot_ltp(symbol: str, creds: dict[str, Any]) -> Optional[float]:
    sym = str(symbol or "^NSEI").upper().strip()
    token_info = _MOFSL_INDEX_TOKENS.get(sym)
    if not token_info:
        return None
    exchange, scripcode = token_info
    adapter = MofslAdapter()
    base = MOFSL_UAT_BASE if creds.get("use_uat") else MOFSL_PROD_BASE
    url = f"{base}/rest/marketdata/v1/getltpdata"
    body = {
        "clientcode": creds.get("client_code") or "",
        "exchange": exchange,
        "scripcode": int(scripcode),
    }
    try:
        resp = requests.post(url, headers=adapter._headers(creds), json=body, timeout=8.0)
        data = resp.json() if resp.content else {}
        if not isinstance(data, dict) or str(data.get("status", "")).upper() != "SUCCESS":
            return None
        payload = data.get("data") if isinstance(data.get("data"), dict) else data
        raw_ltp = payload.get("ltp") or payload.get("LTP") or payload.get("lasttradedprice")
        if raw_ltp is None:
            return None
        ltp = float(raw_ltp)
        # Handle paise-scaled responses (e.g. 2450000 for 24500.00)
        if ltp > 500_000:
            ltp = ltp / 100.0
        return round(ltp, 2) if ltp > 0 else None
    except Exception:
        return None


class MofslProvider(BaseMarketDataProvider):
    name = "mofsl"
    capabilities = ProviderCapabilities(
        supports_intraday=True,
        supports_live_option_chain=False,
        supports_eod_option_chain=True,
        supports_greeks=False,
        requires_user_auth=True,
        redistribution_safe=False,
    )

    def get_ohlcv(self, symbol: str, period: str = "2y", interval: str = "1d") -> tuple[pd.DataFrame, MarketMeta]:
        bundle = self.get_bundle(symbol, period=period, interval=interval)
        return bundle.ohlcv, bundle.meta

    def get_bundle(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
        expiry: Optional[str] = None,
    ) -> MarketBundle:
        creds = _read_mofsl_env_creds()
        if not creds:
            raise RuntimeError(
                "Motilal Oswal credentials are not linked or verified for this account. "
                "Verify your Motilal Oswal connection in Account → My Broker."
            )

        try:
            base_bundle = EodFreeProvider(prefer_cache=True).get_bundle(symbol, period=period, interval=interval, expiry=expiry)
        except Exception:
            from engine.providers.sample_provider import SampleProvider
            base_bundle = SampleProvider().get_bundle(symbol, period=period, interval=interval, expiry=expiry)
        df = base_bundle.ohlcv.copy()
        meta = base_bundle.meta
        env_label = "UAT" if creds.get("use_uat") else "Live"
        live_ltp = fetch_mofsl_spot_ltp(symbol, creds)

        if live_ltp is not None and live_ltp > 0 and not df.empty:
            idx = df.index[-1]
            df.at[idx, "close"] = live_ltp
            if float(df.at[idx, "high"]) < live_ltp:
                df.at[idx, "high"] = live_ltp
            if float(df.at[idx, "low"]) > live_ltp:
                df.at[idx, "low"] = live_ltp
            meta.source = "mofsl"
            meta.is_demo = False
            meta.note = f"Motilal Oswal ({env_label}) live spot LTP ₹{live_ltp:,.2f} overlaid on EOD history + NSE OI."
            freshness = "live"
        else:
            meta.source = "mofsl"
            meta.is_demo = bool(base_bundle.meta.is_demo)
            meta.note = f"Motilal Oswal ({env_label}) connected — using EOD/Yahoo spot + NSE OI (live LTP unavailable outside market hours or on UAT)."
            freshness = "live"

        return MarketBundle(
            ohlcv=df,
            meta=meta,
            option_chain=base_bundle.option_chain,
            option_chain_is_demo=base_bundle.option_chain_is_demo,
            option_chain_source=base_bundle.option_chain_source,
            option_expiry=base_bundle.option_expiry,
            data_freshness=freshness,
            as_of_iso=datetime.now(timezone.utc).isoformat(),
        )

    def health_check(self) -> dict[str, Any]:
        base = super().health_check()
        creds = _read_mofsl_env_creds()
        base["ok"] = bool(creds)
        base["configured"] = bool(creds)
        return base

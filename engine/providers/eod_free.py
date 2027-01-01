"""Free ₹0/month EOD MarketDataProvider combining yfinance/nifty50_cache + NSE F&O Bhavcopy.

Designed as the default provider for the <25-user invite-only beta:
- Reads local `data/nifty50/<SYMBOL>.csv` when fresh (or falls back to yfinance).
- Enriches Nifty / BankNifty / NSE F&O stocks with real EOD option chains & OI walls
  from cached NSE F&O Bhavcopy (falling back to labeled synthetic chain only when
  no Bhavcopy exists for that symbol).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd

from engine.data_loader import (
    MarketMeta,
    fetch_live_yfinance,
    generate_sample_option_chain,
    infer_round_step,
    infer_strike_step,
)
from engine.nifty50_downloader import NIFTY50_CONSTITUENTS, SENSEX30_CONSTITUENTS, load_cached_stock_csv
from engine.providers.base import BaseMarketDataProvider, MarketBundle, ProviderCapabilities
from engine.providers.bhavcopy_fo import get_bhavcopy_status, load_eod_option_chain

_NIFTY50_MAP = {
    c["symbol"]: c
    for c in [
        {"symbol": "^NSEI", "name": "NIFTY 50"},
        {"symbol": "^NSEBANK", "name": "BANK NIFTY"},
        {"symbol": "^BSESN", "name": "BSE SENSEX"},
        *NIFTY50_CONSTITUENTS,
        *SENSEX30_CONSTITUENTS,
    ]
}

try:
    _IST = ZoneInfo("Asia/Kolkata")
except Exception:
    _IST = timezone(timedelta(hours=5, minutes=30))


def _is_cached_df_fresh(df: pd.DataFrame, max_calendar_days: int = 3) -> bool:
    if df is None or df.empty or "date" not in df.columns:
        return False
    try:
        last_dt = datetime.strptime(str(df["date"].iloc[-1])[:10], "%Y-%m-%d").date()
        today_ist = datetime.now(_IST).date()
        return (today_ist - last_dt).days <= max_calendar_days
    except Exception:
        return False


class EodFreeProvider(BaseMarketDataProvider):
    name = "eod_free"
    capabilities = ProviderCapabilities(
        supports_intraday=False,
        supports_live_option_chain=False,
        supports_eod_option_chain=True,
        supports_greeks=False,
        requires_user_auth=False,
        redistribution_safe=True,
    )

    def __init__(self, prefer_cache: bool = True, allow_bhavcopy_download: bool = False) -> None:
        self.prefer_cache = prefer_cache
        self.allow_bhavcopy_download = allow_bhavcopy_download

    def get_ohlcv(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
    ) -> tuple[pd.DataFrame, MarketMeta]:
        sym = symbol.upper().strip()
        cached_df = load_cached_stock_csv(sym)

        if self.prefer_cache and cached_df is not None and _is_cached_df_fresh(cached_df):
            spot_tmp = float(cached_df["close"].iloc[-1])
            info = _NIFTY50_MAP.get(sym, {"name": "NIFTY 50" if sym == "^NSEI" else sym})
            meta = MarketMeta(
                symbol=sym,
                name=info["name"],
                source="eod_free",
                asset_type="index" if sym.startswith("^") else "stock",
                currency="INR" if (sym.endswith((".NS", ".BO")) or sym.startswith(("^NSE", "^BSE"))) else "USD",
                round_step=infer_round_step(spot_tmp, sym),
                strike_step=infer_strike_step(spot_tmp, sym),
                is_demo=False,
                note=f"Cached EOD OHLCV ({len(cached_df)} bars through {cached_df['date'].iloc[-1]}).",
            )
            return cached_df, meta

        try:
            df, meta = fetch_live_yfinance(sym, period=period, interval=interval)
            meta.source = "eod_free"
            meta.note = f"Free EOD feed via Yahoo Finance ({len(df)} {interval} bars through {df['date'].iloc[-1]})."
            return df, meta
        except Exception:
            if cached_df is not None and not cached_df.empty:
                spot_tmp = float(cached_df["close"].iloc[-1])
                info = _NIFTY50_MAP.get(sym, {"name": "NIFTY 50" if sym == "^NSEI" else sym})
                meta = MarketMeta(
                    symbol=sym,
                    name=info["name"],
                    source="eod_free",
                    asset_type="index" if sym.startswith("^") else "stock",
                    currency="INR" if (sym.endswith((".NS", ".BO")) or sym.startswith(("^NSE", "^BSE"))) else "USD",
                    round_step=infer_round_step(spot_tmp, sym),
                    strike_step=infer_strike_step(spot_tmp, sym),
                    is_demo=False,
                    note=f"Cached EOD OHLCV fallback ({len(cached_df)} bars through {cached_df['date'].iloc[-1]}).",
                )
                return cached_df, meta
            raise

    def get_option_chain(
        self,
        symbol: str,
        spot: float,
        expiry: Optional[str] = None,
    ) -> tuple[Optional[pd.DataFrame], Optional[str], bool]:
        chain_df, exp_iso, _trade_dt = load_eod_option_chain(
            symbol,
            spot=spot,
            expiry=expiry,
            allow_download=self.allow_bhavcopy_download,
        )
        if chain_df is not None and not chain_df.empty:
            return chain_df, exp_iso, False
        return None, None, True

    def get_bundle(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
        expiry: Optional[str] = None,
    ) -> MarketBundle:
        df, meta = self.get_ohlcv(symbol, period=period, interval=interval)
        spot = float(df["close"].iloc[-1])
        chain_df, exp_iso, trade_dt = load_eod_option_chain(
            symbol,
            spot=spot,
            expiry=expiry,
            allow_download=self.allow_bhavcopy_download,
        )
        if chain_df is not None and not chain_df.empty:
            opt_df = chain_df
            opt_is_demo = False
            opt_src = f"nse_bhavcopy ({trade_dt})" if trade_dt else "nse_bhavcopy"
            meta.note = f"{meta.note} EOD Option Chain from NSE F&O Bhavcopy ({trade_dt}, exp {exp_iso})."
        else:
            opt_df = generate_sample_option_chain(spot, symbol=meta.symbol, strike_step=meta.strike_step)
            opt_is_demo = True
            opt_src = "sample"

        return MarketBundle(
            ohlcv=df,
            meta=meta,
            option_chain=opt_df,
            option_chain_is_demo=opt_is_demo,
            option_chain_source=opt_src,
            option_expiry=exp_iso,
            data_freshness="eod",
            as_of_iso=str(df["date"].iloc[-1]),
            extra={"bhavcopy_trade_date": trade_dt},
        )

    def health_check(self) -> dict:
        base = super().health_check()
        base["bhavcopy"] = get_bhavcopy_status()
        return base

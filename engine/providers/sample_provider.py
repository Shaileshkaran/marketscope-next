"""Sample, Live Yahoo Finance, Nifty50 Cache, and CSV MarketDataProvider adapters."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from engine.data_loader import (
    MarketMeta,
    fetch_live_yfinance,
    generate_sample_ohlcv,
    generate_sample_option_chain,
    infer_round_step,
    infer_strike_step,
    load_ohlcv_csv,
    load_options_csv,
)
from engine.nifty50_downloader import NIFTY50_CONSTITUENTS, load_cached_stock_csv
from engine.providers.base import BaseMarketDataProvider, MarketBundle, ProviderCapabilities
from engine.providers.bhavcopy_fo import load_eod_option_chain

_NIFTY50_MAP = {c["symbol"]: c for c in NIFTY50_CONSTITUENTS}


class SampleProvider(BaseMarketDataProvider):
    name = "sample"
    capabilities = ProviderCapabilities(
        supports_intraday=False,
        supports_live_option_chain=False,
        supports_eod_option_chain=False,
        supports_greeks=False,
        requires_user_auth=False,
        redistribution_safe=True,
    )

    def get_ohlcv(self, symbol: str, period: str = "2y", interval: str = "1d") -> tuple[pd.DataFrame, MarketMeta]:
        return generate_sample_ohlcv(symbol)

    def get_option_chain(
        self,
        symbol: str,
        spot: float,
        expiry: Optional[str] = None,
    ) -> tuple[Optional[pd.DataFrame], Optional[str], bool]:
        return generate_sample_option_chain(spot, symbol=symbol), None, True

    def get_bundle(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
        expiry: Optional[str] = None,
    ) -> MarketBundle:
        df, meta = self.get_ohlcv(symbol, period=period, interval=interval)
        spot = float(df["close"].iloc[-1])
        opt_df = generate_sample_option_chain(spot, symbol=meta.symbol, strike_step=meta.strike_step)
        return MarketBundle(
            ohlcv=df,
            meta=meta,
            option_chain=opt_df,
            option_chain_is_demo=True,
            option_chain_source="sample",
            data_freshness="synthetic",
            as_of_iso=str(df["date"].iloc[-1]),
        )


class YahooLiveProvider(BaseMarketDataProvider):
    name = "live"
    capabilities = ProviderCapabilities(
        supports_intraday=False,
        supports_live_option_chain=False,
        supports_eod_option_chain=True,
        supports_greeks=False,
        requires_user_auth=False,
        redistribution_safe=True,
    )

    def get_ohlcv(self, symbol: str, period: str = "2y", interval: str = "1d") -> tuple[pd.DataFrame, MarketMeta]:
        return fetch_live_yfinance(symbol, period=period, interval=interval)

    def get_bundle(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
        expiry: Optional[str] = None,
    ) -> MarketBundle:
        df, meta = self.get_ohlcv(symbol, period=period, interval=interval)
        spot = float(df["close"].iloc[-1])
        # Use cached NSE F&O Bhavcopy when available instead of synthetic OI walls
        chain_df, exp_iso, trade_dt = load_eod_option_chain(symbol, spot=spot, expiry=expiry, allow_download=False)
        if chain_df is not None and not chain_df.empty:
            opt_df, opt_is_demo, opt_src = chain_df, False, f"nse_bhavcopy ({trade_dt})"
        else:
            opt_df = generate_sample_option_chain(spot, symbol=meta.symbol, strike_step=meta.strike_step)
            opt_is_demo, opt_src = True, "sample"
        return MarketBundle(
            ohlcv=df,
            meta=meta,
            option_chain=opt_df,
            option_chain_is_demo=opt_is_demo,
            option_chain_source=opt_src,
            option_expiry=exp_iso,
            data_freshness="delayed_15m",
            as_of_iso=str(df["date"].iloc[-1]),
        )


class Nifty50CacheProvider(BaseMarketDataProvider):
    name = "nifty50_cache"
    capabilities = ProviderCapabilities(
        supports_intraday=False,
        supports_live_option_chain=False,
        supports_eod_option_chain=True,
        supports_greeks=False,
        requires_user_auth=False,
        redistribution_safe=True,
    )

    def get_ohlcv(self, symbol: str, period: str = "2y", interval: str = "1d") -> tuple[pd.DataFrame, MarketMeta]:
        sym = symbol.upper().strip()
        cached_df = load_cached_stock_csv(sym)
        if cached_df is not None:
            spot_tmp = float(cached_df["close"].iloc[-1])
            info = _NIFTY50_MAP.get(sym, {"name": sym, "sector": "Index"})
            meta = MarketMeta(
                symbol=sym,
                name=info["name"],
                source="nifty50_cache",
                asset_type="index" if sym.startswith("^") else "stock",
                currency="INR",
                round_step=infer_round_step(spot_tmp, sym),
                strike_step=infer_strike_step(spot_tmp, sym),
                is_demo=False,
                note=f"Loaded {len(cached_df)} cached bars from local Nifty 50 dataset ({cached_df['date'].iloc[0]} to {cached_df['date'].iloc[-1]}).",
            )
            return cached_df, meta
        return fetch_live_yfinance(sym, period=period, interval=interval)

    def get_bundle(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
        expiry: Optional[str] = None,
    ) -> MarketBundle:
        df, meta = self.get_ohlcv(symbol, period=period, interval=interval)
        spot = float(df["close"].iloc[-1])
        chain_df, exp_iso, trade_dt = load_eod_option_chain(symbol, spot=spot, expiry=expiry, allow_download=False)
        if chain_df is not None and not chain_df.empty:
            opt_df, opt_is_demo, opt_src = chain_df, False, f"nse_bhavcopy ({trade_dt})"
        else:
            opt_df = generate_sample_option_chain(spot, symbol=meta.symbol, strike_step=meta.strike_step)
            opt_is_demo, opt_src = True, "sample"
        return MarketBundle(
            ohlcv=df,
            meta=meta,
            option_chain=opt_df,
            option_chain_is_demo=opt_is_demo,
            option_chain_source=opt_src,
            option_expiry=exp_iso,
            data_freshness="eod",
            as_of_iso=str(df["date"].iloc[-1]),
        )


class CsvProvider(BaseMarketDataProvider):
    name = "csv"
    capabilities = ProviderCapabilities(
        supports_intraday=False,
        supports_live_option_chain=False,
        supports_eod_option_chain=True,
        supports_greeks=False,
        requires_user_auth=False,
        redistribution_safe=True,
    )

    def __init__(self, ohlcv_csv_path: str, options_csv_path: Optional[str] = None) -> None:
        self.ohlcv_csv_path = ohlcv_csv_path
        self.options_csv_path = options_csv_path

    def get_ohlcv(self, symbol: str, period: str = "2y", interval: str = "1d") -> tuple[pd.DataFrame, MarketMeta]:
        return load_ohlcv_csv(self.ohlcv_csv_path, symbol=symbol, is_text=False)

    def get_bundle(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
        expiry: Optional[str] = None,
    ) -> MarketBundle:
        df, meta = self.get_ohlcv(symbol, period=period, interval=interval)
        spot = float(df["close"].iloc[-1])
        if self.options_csv_path:
            opt_df = load_options_csv(self.options_csv_path, is_text=False)
            opt_is_demo, opt_src = False, "csv"
        else:
            opt_df = generate_sample_option_chain(spot, symbol=meta.symbol, strike_step=meta.strike_step)
            opt_is_demo, opt_src = True, "sample"
        return MarketBundle(
            ohlcv=df,
            meta=meta,
            option_chain=opt_df,
            option_chain_is_demo=opt_is_demo,
            option_chain_source=opt_src,
            data_freshness="eod",
            as_of_iso=str(df["date"].iloc[-1]),
        )

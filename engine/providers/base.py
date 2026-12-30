"""Pluggable MarketDataProvider protocol and normalized MarketBundle container.

Decouples analytics (analyze.py) and strategy evaluation (auto_trader.py) from
individual data vendors so MarketScope can run at ₹0/mo on EOD Bhavcopy + yfinance
today and drop in BYO-Broker or TrueData commercial feeds later without touching
the analysis engine or frontend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Protocol

import pandas as pd

from engine.data_loader import MarketMeta


@dataclass(frozen=True)
class ProviderCapabilities:
    supports_intraday: bool = False
    supports_live_option_chain: bool = False
    supports_eod_option_chain: bool = False
    supports_greeks: bool = False
    requires_user_auth: bool = False
    redistribution_safe: bool = True  # False for single-owner broker tokens


@dataclass
class MarketBundle:
    ohlcv: pd.DataFrame
    meta: MarketMeta
    option_chain: Optional[pd.DataFrame] = None
    option_chain_is_demo: bool = True
    option_chain_source: str = "sample"
    option_expiry: Optional[str] = None
    data_freshness: str = "eod"  # "live" | "delayed_15m" | "eod" | "synthetic"
    as_of_iso: Optional[str] = None
    fallback_notice: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)


class MarketDataProvider(Protocol):
    name: str
    capabilities: ProviderCapabilities

    def get_ohlcv(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
    ) -> tuple[pd.DataFrame, MarketMeta]:
        ...

    def get_option_chain(
        self,
        symbol: str,
        spot: float,
        expiry: Optional[str] = None,
    ) -> tuple[Optional[pd.DataFrame], Optional[str], bool]:
        """Return (chain_df, expiry_iso, is_demo)."""
        ...

    def get_bundle(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
        expiry: Optional[str] = None,
    ) -> MarketBundle:
        ...

    def health_check(self) -> dict[str, Any]:
        ...


class BaseMarketDataProvider:
    """Base helper providing a standard get_bundle() composition."""

    name: str = "base"
    capabilities: ProviderCapabilities = ProviderCapabilities()

    def get_ohlcv(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
    ) -> tuple[pd.DataFrame, MarketMeta]:
        raise NotImplementedError

    def get_option_chain(
        self,
        symbol: str,
        spot: float,
        expiry: Optional[str] = None,
    ) -> tuple[Optional[pd.DataFrame], Optional[str], bool]:
        return None, None, True

    def get_bundle(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
        expiry: Optional[str] = None,
    ) -> MarketBundle:
        df, meta = self.get_ohlcv(symbol, period=period, interval=interval)
        spot = float(df["close"].iloc[-1]) if not df.empty else 0.0
        opt_df, opt_exp, opt_is_demo = self.get_option_chain(symbol, spot=spot, expiry=expiry)
        last_date = str(df["date"].iloc[-1]) if not df.empty else datetime.now(timezone.utc).strftime("%Y-%m-%d")
        freshness = "synthetic" if meta.is_demo else ("live" if self.capabilities.supports_intraday else "eod")
        return MarketBundle(
            ohlcv=df,
            meta=meta,
            option_chain=opt_df,
            option_chain_is_demo=opt_is_demo,
            option_chain_source="sample" if opt_is_demo else self.name,
            option_expiry=opt_exp,
            data_freshness=freshness,
            as_of_iso=last_date,
        )

    def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "ok": True,
            "capabilities": {
                "supports_intraday": self.capabilities.supports_intraday,
                "supports_live_option_chain": self.capabilities.supports_live_option_chain,
                "supports_eod_option_chain": self.capabilities.supports_eod_option_chain,
                "supports_greeks": self.capabilities.supports_greeks,
                "requires_user_auth": self.capabilities.requires_user_auth,
                "redistribution_safe": self.capabilities.redistribution_safe,
            },
        }

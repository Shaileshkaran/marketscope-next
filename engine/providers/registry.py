"""Central registry resolving source names to MarketDataProvider implementations."""

from __future__ import annotations

from typing import Any, Optional

from engine.providers.base import MarketDataProvider
from engine.providers.broker_5paisa_provider import FivePaisaProvider
from engine.providers.broker_mofsl_provider import MofslProvider
from engine.providers.eod_free import EodFreeProvider
from engine.providers.sample_provider import (
    CsvProvider,
    Nifty50CacheProvider,
    SampleProvider,
    YahooLiveProvider,
)
from engine.providers.truedata_provider import TrueDataProvider

PROVIDER_ALIASES: dict[str, str] = {
    "eod_free": "eod_free",
    "eod": "eod_free",
    "free": "eod_free",
    "live": "live",
    "yfinance": "live",
    "nifty50_cache": "nifty50_cache",
    "sample": "sample",
    "demo": "sample",
    "csv": "csv",
    "5paisa": "5paisa",
    "broker_5paisa": "5paisa",
    "mofsl": "mofsl",
    "motilal": "mofsl",
    "motilaloswal": "mofsl",
    "truedata": "truedata",
}

VALID_SOURCES = ("eod_free", "sample", "live", "5paisa", "mofsl", "csv", "nifty50_cache", "truedata")


def resolve_provider_name(source: str) -> str:
    clean = str(source or "sample").strip().lower()
    return PROVIDER_ALIASES.get(clean, "sample")


def get_provider(
    source: str,
    *,
    ohlcv_csv_path: Optional[str] = None,
    options_csv_path: Optional[str] = None,
    allow_bhavcopy_download: bool = False,
) -> MarketDataProvider:
    canonical = resolve_provider_name(source)
    if canonical == "csv" and ohlcv_csv_path:
        return CsvProvider(ohlcv_csv_path=ohlcv_csv_path, options_csv_path=options_csv_path)
    if canonical == "eod_free":
        return EodFreeProvider(prefer_cache=True, allow_bhavcopy_download=allow_bhavcopy_download)
    if canonical == "live":
        return YahooLiveProvider()
    if canonical == "nifty50_cache":
        return Nifty50CacheProvider()
    if canonical == "5paisa":
        return FivePaisaProvider()
    if canonical == "mofsl":
        return MofslProvider()
    if canonical == "truedata":
        return TrueDataProvider()
    return SampleProvider()


def list_providers() -> list[dict[str, Any]]:
    instances = [
        EodFreeProvider(),
        YahooLiveProvider(),
        Nifty50CacheProvider(),
        SampleProvider(),
        FivePaisaProvider(),
        MofslProvider(),
        TrueDataProvider(),
    ]
    return [inst.health_check() for inst in instances]

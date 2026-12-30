"""Phase 3 drop-in stub for TrueData Market Data API (NSE-authorised vendor).

Not active during ₹0/mo invite-only beta. When commercial redistribution approval
and TrueData API credentials are acquired, implement the REST/WebSocket calls
inside this class without modifying analyze.py, auto_trader.py, or marketscope-web.

Expected environment variables (when enabled):
  - TRUEDATA_USERNAME
  - TRUEDATA_PASSWORD
  - TRUEDATA_REST_URL (optional, defaults to https://history.truedata.in)
  - TRUEDATA_LIVE_PORT (optional, e.g. 8084)
"""

from __future__ import annotations

import os
from typing import Optional

import pandas as pd

from engine.data_loader import MarketMeta
from engine.providers.base import BaseMarketDataProvider, ProviderCapabilities


class TrueDataProvider(BaseMarketDataProvider):
    name = "truedata"
    capabilities = ProviderCapabilities(
        supports_intraday=True,
        supports_live_option_chain=True,
        supports_eod_option_chain=True,
        supports_greeks=True,
        requires_user_auth=False,
        redistribution_safe=True,  # Only once NSE commercial redistribution license is approved
    )

    def __init__(self) -> None:
        self.username = os.getenv("TRUEDATA_USERNAME", "").strip()
        self.password = os.getenv("TRUEDATA_PASSWORD", "").strip()
        self.rest_url = os.getenv("TRUEDATA_REST_URL", "https://history.truedata.in").strip()

    @property
    def configured(self) -> bool:
        return bool(self.username and self.password)

    def get_ohlcv(self, symbol: str, period: str = "2y", interval: str = "1d") -> tuple[pd.DataFrame, MarketMeta]:
        if not self.configured:
            raise RuntimeError(
                "TrueData Market Data API is not configured (set TRUEDATA_USERNAME and TRUEDATA_PASSWORD "
                "after obtaining TrueData API & NSE commercial approval). Use eod_free for ₹0/mo EOD data."
            )
        raise NotImplementedError(
            "TrueDataProvider.get_ohlcv() is a Phase 3 stub — install `truedata` SDK and wire REST/WS history here."
        )

    def get_option_chain(
        self,
        symbol: str,
        spot: float,
        expiry: Optional[str] = None,
    ) -> tuple[Optional[pd.DataFrame], Optional[str], bool]:
        if not self.configured:
            return None, None, True
        raise NotImplementedError(
            "TrueDataProvider.get_option_chain() is a Phase 3 stub — wire TrueData Option Chain + Greeks endpoint here."
        )

    def health_check(self) -> dict:
        base = super().health_check()
        base["ok"] = self.configured
        base["configured"] = self.configured
        base["phase"] = "phase_3_stub"
        return base

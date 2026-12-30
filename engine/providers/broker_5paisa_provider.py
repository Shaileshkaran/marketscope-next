"""5paisa OpenAPI MarketDataProvider adapter wrapping engine/broker_5paisa.py."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from engine.broker_5paisa import fetch_5paisa_data, get_credential_status
from engine.data_loader import MarketMeta, generate_sample_option_chain
from engine.providers.base import BaseMarketDataProvider, MarketBundle, ProviderCapabilities


class FivePaisaProvider(BaseMarketDataProvider):
    name = "5paisa"
    capabilities = ProviderCapabilities(
        supports_intraday=True,
        supports_live_option_chain=True,
        supports_eod_option_chain=True,
        supports_greeks=False,
        requires_user_auth=True,
        redistribution_safe=False,  # Personal/owner broker session — never redistribute commercially
    )

    def get_ohlcv(self, symbol: str, period: str = "2y", interval: str = "1d") -> tuple[pd.DataFrame, MarketMeta]:
        df, _opt_df, meta = fetch_5paisa_data(symbol, period=period, interval=interval)
        return df, meta

    def get_bundle(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
        expiry: Optional[str] = None,
    ) -> MarketBundle:
        df, live_opt_df, meta = fetch_5paisa_data(symbol, period=period, interval=interval)
        spot = float(df["close"].iloc[-1])
        if live_opt_df is not None and not live_opt_df.empty:
            opt_df = live_opt_df
            opt_is_demo = False
            opt_src = "5paisa"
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
            data_freshness="live",
            as_of_iso=datetime.now(timezone.utc).isoformat(),
        )

    def health_check(self) -> dict:
        base = super().health_check()
        status = get_credential_status()
        base["ok"] = bool(status.get("configured"))
        base["credentials"] = status
        return base

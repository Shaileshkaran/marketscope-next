"""Pluggable multi-broker execution adapters for MarketScope."""

from engine.brokers.base import (
    BaseBrokerAdapter,
    BrokerCapabilities,
    BrokerExecutionAdapter,
    OrderRequest,
    OrderResult,
    round_to_tick,
)
from engine.brokers.fivepaisa import FivePaisaAdapter
from engine.brokers.mofsl import MofslAdapter
from engine.brokers.registry import SUPPORTED_BROKERS, get_broker_adapter, list_brokers, resolve_broker_name

__all__ = [
    "BaseBrokerAdapter",
    "BrokerCapabilities",
    "BrokerExecutionAdapter",
    "FivePaisaAdapter",
    "MofslAdapter",
    "OrderRequest",
    "OrderResult",
    "SUPPORTED_BROKERS",
    "get_broker_adapter",
    "list_brokers",
    "resolve_broker_name",
    "round_to_tick",
]

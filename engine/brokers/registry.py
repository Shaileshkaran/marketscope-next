"""Registry resolving broker IDs to BrokerExecutionAdapter implementations."""

from __future__ import annotations

from typing import Any

from engine.brokers.base import BrokerExecutionAdapter
from engine.brokers.fivepaisa import FivePaisaAdapter
from engine.brokers.mofsl import MofslAdapter

SUPPORTED_BROKERS = ("5paisa", "mofsl")

_ALIASES: dict[str, str] = {
    "5paisa": "5paisa",
    "fivepaisa": "5paisa",
    "mofsl": "mofsl",
    "motilal": "mofsl",
    "motilaloswal": "mofsl",
}


def resolve_broker_name(broker: str) -> str:
    clean = str(broker or "5paisa").strip().lower()
    return _ALIASES.get(clean, clean)


def get_broker_adapter(broker: str) -> BrokerExecutionAdapter:
    canonical = resolve_broker_name(broker)
    if canonical == "5paisa":
        return FivePaisaAdapter()
    if canonical == "mofsl":
        return MofslAdapter()
    raise ValueError(f"Unsupported execution broker: '{broker}'. Supported: {', '.join(SUPPORTED_BROKERS)}")


def list_brokers() -> list[dict[str, Any]]:
    return [FivePaisaAdapter().metadata(), MofslAdapter().metadata()]

"""Pluggable BrokerExecutionAdapter protocol and normalized OrderRequest/OrderResult types.

Decouples live order execution from market data feeds so each approved user can
link and trade through their own broker account (5paisa, Motilal Oswal, and
future Dhan/Upstox/Zerodha/Angel One adapters) with strict per-user isolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol


def round_to_tick(price: float, tick: float = 0.05) -> float:
    if price <= 0:
        return tick
    return round(round(price / tick) * tick, 2)


@dataclass(frozen=True)
class BrokerCapabilities:
    supports_fno_options: bool = True
    supports_intraday: bool = True
    supports_uat_sandbox: bool = False
    requires_static_ip: bool = True
    daily_token_reset_ist: str = "06:00"
    quantity_unit: str = "shares"  # "shares" (5paisa) | "lots" (mofsl)
    portal_login_url: str = ""


@dataclass
class OrderRequest:
    symbol: str
    option_type: str  # "CE" | "PE"
    strike: float
    expiry: str  # "YYYY-MM-DD"
    side: str  # "BUY" | "SELL"
    quantity: int  # total shares (e.g. 75)
    lots: int = 1
    lot_size: int = 75
    price: float = 0.0
    is_intraday: bool = True
    order_type: str = "LIMIT"  # "LIMIT" (MPP-safe default) | "MARKET"
    limit_buffer_pct: float = 2.0
    client_order_id: str = ""
    tag: str = "MKTSCOPE"


@dataclass
class OrderResult:
    ok: bool
    broker: str
    mode: str = "live"
    order_id: str = ""
    scrip_code: Optional[Any] = None
    side: str = "BUY"
    fill_price: float = 0.0
    signal_price: float = 0.0
    slippage_rs: float = 0.0
    fill_source: str = "estimated"
    quantity: int = 0
    lots: int = 0
    fees: float = 0.0
    status: str = "SUBMITTED"
    message: str = ""
    error: Optional[str] = None
    is_uat: bool = False
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": self.ok,
            "mode": self.mode,
            "broker": self.broker,
            "order_id": self.order_id,
            "scrip_code": self.scrip_code,
            "side": self.side,
            "fill_price": round(float(self.fill_price), 2),
            "signal_price": round(float(self.signal_price), 2),
            "slippage_rs": round(float(self.slippage_rs), 2),
            "fill_source": self.fill_source,
            "quantity": int(self.quantity),
            "lots": int(self.lots),
            "fees": round(float(self.fees), 2),
            "status": self.status,
            "message": self.message,
            "is_uat": bool(self.is_uat),
        }
        if self.error:
            out["error"] = self.error
        return out


class BrokerExecutionAdapter(Protocol):
    name: str
    display_name: str
    capabilities: BrokerCapabilities

    def test_connection(self, creds: dict[str, Any]) -> dict[str, Any]:
        ...

    def resolve_contract(
        self,
        creds: dict[str, Any],
        symbol: str,
        strike: float,
        option_type: str,
        expiry: str,
    ) -> dict[str, Any]:
        ...

    def place_order(self, creds: dict[str, Any], req: OrderRequest) -> OrderResult:
        ...

    def cancel_order(self, creds: dict[str, Any], order_id: str) -> dict[str, Any]:
        ...

    def get_order_book(self, creds: dict[str, Any]) -> dict[str, Any]:
        ...

    def build_order_ticket(self, req: OrderRequest) -> dict[str, Any]:
        ...


class BaseBrokerAdapter:
    name: str = "base"
    display_name: str = "Base Broker"
    capabilities: BrokerCapabilities = BrokerCapabilities()

    def build_order_ticket(self, req: OrderRequest) -> dict[str, Any]:
        buf = max(0.0, float(req.limit_buffer_pct or 0.0)) / 100.0
        limit_price = (
            round_to_tick(req.price * (1.0 + buf))
            if req.side.upper() == "BUY"
            else round_to_tick(max(0.05, req.price * (1.0 - buf)))
        )
        return {
            "broker": self.name,
            "symbol": req.symbol,
            "expiry": req.expiry,
            "strike": req.strike,
            "option_type": req.option_type,
            "side": req.side.upper(),
            "lots": req.lots,
            "quantity": req.quantity,
            "order_type": req.order_type,
            "reference_price": round(float(req.price), 2),
            "protected_limit_price": limit_price,
            "summary": (
                f"{req.side.upper()} {req.symbol} {req.expiry} {int(req.strike) if req.strike == int(req.strike) else req.strike} "
                f"{req.option_type} · {req.lots} lot(s) ({req.quantity} qty) · LIMIT ₹{limit_price:.2f}"
            ),
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "broker": self.name,
            "displayName": self.display_name,
            "capabilities": {
                "supportsFnoOptions": self.capabilities.supports_fno_options,
                "supportsIntraday": self.capabilities.supports_intraday,
                "supportsUatSandbox": self.capabilities.supports_uat_sandbox,
                "requiresStaticIp": self.capabilities.requires_static_ip,
                "dailyTokenResetIst": self.capabilities.daily_token_reset_ist,
                "quantityUnit": self.capabilities.quantity_unit,
                "portalLoginUrl": self.capabilities.portal_login_url,
            },
        }

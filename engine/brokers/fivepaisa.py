"""5paisa OpenAPI execution adapter wrapping existing MarketScope 5paisa client helpers."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from engine.brokers.base import BaseBrokerAdapter, BrokerCapabilities, OrderRequest, OrderResult


class FivePaisaAdapter(BaseBrokerAdapter):
    name = "5paisa"
    display_name = "5paisa OpenAPI"
    capabilities = BrokerCapabilities(
        supports_fno_options=True,
        supports_intraday=True,
        supports_uat_sandbox=False,
        requires_static_ip=True,
        daily_token_reset_ist="23:59",
        quantity_unit="shares",
        portal_login_url="https://dev-openapi.5paisa.com/WebVendorLogin/VLogin/Index",
    )

    def test_connection(self, creds: dict[str, Any]) -> dict[str, Any]:
        if not creds:
            return {"ok": False, "broker": self.name, "error": "No 5paisa credentials provided."}
        try:
            from engine.auto_trader import _build_user_5paisa_client

            client = _build_user_5paisa_client(creds)
            ok = True
            detail = "5paisa session initialized."
            if hasattr(client, "jwt_validate"):
                res = client.jwt_validate()
                if isinstance(res, str) and "invalid" in res.lower():
                    ok = False
                    detail = "5paisa JWT validation failed — generate a fresh daily Access Token."
                else:
                    detail = "5paisa JWT session verified."
            return {
                "ok": ok,
                "broker": self.name,
                "message": detail,
                "checked_at": datetime.now(timezone.utc).isoformat(),
            }
        except ImportError:
            return {
                "ok": False,
                "broker": self.name,
                "error": "py5paisa is not installed in the active Python environment. Run setup script to install engine/requirements.txt.",
            }
        except Exception as exc:
            return {"ok": False, "broker": self.name, "error": str(exc)}

    def resolve_contract(
        self,
        creds: dict[str, Any],
        symbol: str,
        strike: float,
        option_type: str,
        expiry: str,
    ) -> dict[str, Any]:
        from engine.auto_trader import _build_user_5paisa_client, _resolve_option_scrip_5paisa

        client = _build_user_5paisa_client(creds)
        scrip_code = _resolve_option_scrip_5paisa(client, symbol, strike, option_type, expiry)
        if not scrip_code:
            return {
                "ok": False,
                "error": f"Could not resolve 5paisa F&O ScripCode for {symbol} {expiry} {strike} {option_type}.",
            }
        return {"ok": True, "scrip_code": scrip_code}

    def place_order(self, creds: dict[str, Any], req: OrderRequest) -> OrderResult:
        if not creds:
            return OrderResult(
                ok=False,
                broker=self.name,
                side=req.side,
                error="No 5paisa broker credentials linked for this account. Link your keys in My Broker or Admin Console.",
            )
        side = str(req.side or "").upper().strip()
        order_type = str(req.order_type or "LIMIT").upper().strip()
        try:
            price = float(req.price)
            raw_quantity = float(req.quantity)
            quantity = int(raw_quantity)
            strike = float(req.strike)
            raw_lots = float(req.lots)
            raw_lot_size = float(req.lot_size)
            lots = int(raw_lots)
            lot_size = int(raw_lot_size)
            limit_buffer_pct = float(req.limit_buffer_pct)
        except (TypeError, ValueError, OverflowError):
            return OrderResult(ok=False, broker=self.name, side=side, error="Invalid quantity, reference price, or limit buffer.")
        if side not in ("BUY", "SELL"):
            return OrderResult(ok=False, broker=self.name, side=side, error="Order side must be BUY or SELL.")
        option_type = str(req.option_type or "").upper().strip()
        if option_type not in ("CE", "PE"):
            return OrderResult(ok=False, broker=self.name, side=side, error="Option type must be CE or PE.")
        if order_type not in ("LIMIT", "MARKET"):
            return OrderResult(ok=False, broker=self.name, side=side, error="Order type must be LIMIT or MARKET.")
        if (
            not math.isfinite(raw_quantity)
            or not raw_quantity.is_integer()
            or not math.isfinite(raw_lots)
            or not raw_lots.is_integer()
            or not math.isfinite(raw_lot_size)
            or not raw_lot_size.is_integer()
            or quantity <= 0
            or lots <= 0
            or lot_size <= 0
            or quantity != lots * lot_size
        ):
            return OrderResult(ok=False, broker=self.name, side=side, error="Quantity must be a positive whole number equal to lots multiplied by lot size.")
        if not math.isfinite(strike) or strike <= 0:
            return OrderResult(ok=False, broker=self.name, side=side, error="Strike must be a finite number greater than zero.")
        if not str(req.symbol or "").strip():
            return OrderResult(ok=False, broker=self.name, side=side, error="Underlying symbol is required.")
        if not math.isfinite(price) or price < 0 or (order_type == "LIMIT" and price <= 0):
            return OrderResult(ok=False, broker=self.name, side=side, error="A LIMIT order requires a finite reference price greater than zero.")
        if not math.isfinite(limit_buffer_pct):
            return OrderResult(ok=False, broker=self.name, side=side, error="Limit buffer must be a finite number.")
        try:
            expiry = str(req.expiry or "").strip()
            if datetime.strptime(expiry, "%Y-%m-%d").strftime("%Y-%m-%d") != expiry:
                raise ValueError
        except ValueError:
            return OrderResult(ok=False, broker=self.name, side=side, error="Expiry must use YYYY-MM-DD format.")
        try:
            from engine.auto_trader import (
                _build_user_5paisa_client,
                _parse_5paisa_order_response,
                _resolve_option_scrip_5paisa,
                estimate_fees,
            )

            client = _build_user_5paisa_client(creds)
            scrip_code = _resolve_option_scrip_5paisa(client, req.symbol, strike, option_type, expiry)
            if not scrip_code:
                return OrderResult(
                    ok=False,
                    broker=self.name,
                    side=side,
                    error=f"Could not resolve 5paisa F&O ScripCode for {req.symbol} {req.expiry} {req.strike} {req.option_type}.",
                )
            order_side = "B" if side == "BUY" else "S"
            protected_price = 0.0
            if order_type == "LIMIT":
                buffer = min(15.0, max(0.25, limit_buffer_pct)) / 100.0
                raw_limit = price * (1.0 + buffer if side == "BUY" else 1.0 - buffer)
                tick_units = raw_limit / 0.05
                ticks = math.ceil(tick_units - 1e-10) if side == "BUY" else math.floor(tick_units + 1e-10)
                protected_price = round(max(1, ticks) * 0.05, 2)
            order_args = {
                "OrderType": order_side,
                "Exchange": "N",
                "ExchangeType": "D",
                "ScripCode": scrip_code,
                "Qty": quantity,
                "Price": protected_price,
                "IsIntraday": bool(req.is_intraday),
            }
            if req.client_order_id:
                import inspect

                try:
                    if "RemoteOrderID" in inspect.signature(client.place_order).parameters:
                        order_args["RemoteOrderID"] = str(req.client_order_id)[:20]
                except (TypeError, ValueError):
                    pass
            resp = client.place_order(**order_args)
            ok, order_id, msg = _parse_5paisa_order_response(resp)
            if not ok:
                return OrderResult(ok=False, broker=self.name, side=side, scrip_code=scrip_code, error=msg)
            signal_price = round(price, 2)
            fill_price, fill_source, slippage_rs, order_status = _reconcile_fill_from_order_book(
                client,
                order_id=order_id,
                signal_price=signal_price,
                side=side,
            )
            if fill_source == "order_book":
                order_status = "FILLED"
            if order_status in {"REJECTED", "CANCELLED", "CANCELED", "FAILED"}:
                return OrderResult(
                    ok=False,
                    broker=self.name,
                    side=side,
                    order_id=order_id,
                    scrip_code=scrip_code,
                    status=order_status,
                    error=f"5paisa order {order_status.lower()} after submission (OrderID: {order_id}).",
                )
            fees = estimate_fees(fill_price if fill_source == "order_book" else signal_price, quantity)
            slip_note = f" | slip ₹{slippage_rs:+.2f} ({fill_source})" if fill_source == "order_book" else " (est. fill)"
            return OrderResult(
                ok=True,
                broker=self.name,
                mode="live",
                order_id=order_id,
                scrip_code=scrip_code,
                side=side,
                fill_price=fill_price if fill_source == "order_book" else 0.0,
                signal_price=signal_price,
                slippage_rs=slippage_rs,
                fill_source=fill_source,
                quantity=quantity,
                lots=lots,
                fees=fees,
                status=order_status,
                message=(
                    f"5paisa live {side} {order_type} order submitted (OrderID: {order_id}){slip_note}. "
                    f"{f'Protected limit ₹{protected_price:.2f}. ' if order_type == 'LIMIT' else ''}{msg}"
                ),
            )
        except Exception as exc:
            return OrderResult(ok=False, broker=self.name, side=side, error=f"5paisa live order failed: {exc}")

    def cancel_order(self, creds: dict[str, Any], order_id: str) -> dict[str, Any]:
        return {"ok": False, "broker": self.name, "error": "Cancel order is not yet wired for 5paisa."}

    def get_order_book(self, creds: dict[str, Any]) -> dict[str, Any]:
        try:
            from engine.auto_trader import _build_user_5paisa_client

            client = _build_user_5paisa_client(creds)
            rows = client.order_book() if hasattr(client, "order_book") else []
            return {"ok": True, "broker": self.name, "orders": rows if isinstance(rows, list) else []}
        except Exception as exc:
            return {"ok": False, "broker": self.name, "error": str(exc)}


def _reconcile_fill_from_order_book(
    client: Any,
    order_id: str,
    signal_price: float,
    side: str = "BUY",
) -> tuple[float, str, float, str]:
    estimated_price = round(float(signal_price or 0.0), 2)
    target_id = str(order_id or "").strip()
    if not target_id or not hasattr(client, "order_book"):
        return estimated_price, "estimated", 0.0, "SUBMITTED"
    try:
        rows = client.order_book()
        if not isinstance(rows, list):
            return estimated_price, "estimated", 0.0, "SUBMITTED"
        for row in rows:
            if not isinstance(row, dict):
                continue
            row_ids = {
                str(row.get(key) or "").strip()
                for key in ("BrokerOrderId", "BrokerOrderID", "ExchOrderID", "ExchOrderId", "OrderID", "OrderId")
            }
            if target_id not in row_ids:
                continue
            fill = 0.0
            for key in ("AveragePrice", "AvgPrice", "TradedPrice", "ExecutedPrice"):
                try:
                    candidate = float(row.get(key) or 0.0)
                    if candidate > 0 and math.isfinite(candidate):
                        fill = candidate
                        break
                except (TypeError, ValueError, OverflowError):
                    continue
            status = str(row.get("OrderStatus") or row.get("Status") or "SUBMITTED").strip().upper()
            if fill > 0:
                slip = (fill - estimated_price) if side == "BUY" else (estimated_price - fill)
                return round(fill, 2), "order_book", round(slip, 2), "FILLED"
            return estimated_price, "estimated", 0.0, status or "SUBMITTED"
    except Exception:
        return estimated_price, "estimated", 0.0, "SUBMITTED"
    return estimated_price, "estimated", 0.0, "SUBMITTED"

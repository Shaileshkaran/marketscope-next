"""Trading orders."""

from __future__ import annotations

import math
import random
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from engine.trading_market_data import (
    _build_user_5paisa_client,
    _full_market_snapshot,
    _resolve_option_item_5paisa,
    get_live_expiries_5paisa,
)
from engine.trading_pricing import (
    DEFAULT_SPOT_SEEDS,
    _is_weekly_expiry_symbol,
    _last_tuesday_of_month,
    black_scholes_price,
    estimate_fees,
    infer_lot_size,
    infer_strike_step,
    make_contract_symbol,
    next_weekly_expiry,
)


def _parse_5paisa_order_response(resp: Any) -> tuple[bool, str, str]:
    """Strictly validate py5paisa place_order response across wrapped and flat dict shapes.

    Returns (ok, order_id, message). Never fabricates an order ID on failure or empty response.
    """
    if not isinstance(resp, dict) or not resp:
        return False, "", f"Empty or unexpected 5paisa response: {str(resp)[:200]}"

    head = resp.get("head") if isinstance(resp.get("head"), dict) else {}
    body = resp.get("body") if isinstance(resp.get("body"), dict) else resp

    head_status = head.get("status") if head.get("status") is not None else head.get("Status")
    body_status = body.get("Status") if body.get("Status") is not None else body.get("status")
    rms_code = body.get("RMSResponseCode") if body.get("RMSResponseCode") is not None else body.get("rmsResponseCode")
    msg = str(
        body.get("Message")
        or body.get("message")
        or head.get("statusDescription")
        or head.get("Status_description")
        or ""
    ).strip()

    if head_status is not None and str(head_status) not in ("0", ""):
        return False, "", f"5paisa order failed (head status={head_status}): {msg or str(resp)[:200]}"
    if body_status is not None and str(body_status) != "0":
        return False, "", f"5paisa order rejected (Status={body_status}): {msg or str(resp)[:200]}"
    if rms_code is not None and str(rms_code) not in ("0", ""):
        return False, "", f"5paisa RMS rejected (RMSResponseCode={rms_code}): {msg or str(resp)[:200]}"

    raw_id = body.get("BrokerOrderID")
    if raw_id in (None, "", 0, "0"):
        raw_id = body.get("ExchOrderID")
    if raw_id in (None, "", 0, "0"):
        return False, "", f"5paisa did not return a BrokerOrderID (Status={body_status}): {msg or str(resp)[:200]}"

    return True, str(raw_id), msg or "Submitted"


def quote_option(payload: dict[str, Any]) -> dict[str, Any]:
    mode = str(payload.get("mode") or "paper").lower().strip()
    prefer_live_quote = bool(payload.get("prefer_live_quote"))
    symbol = str(payload.get("symbol") or "^NSEI").upper().strip()
    option_type = str(payload.get("option_type") or "CE").upper().strip()
    strike = float(payload.get("strike") or 24450.0)
    expiry = str(payload.get("expiry") or "").strip()
    spot = float(payload.get("spot") or DEFAULT_SPOT_SEEDS.get(symbol, 24450.0))
    iv = float(payload.get("iv") or (0.16 if symbol.startswith("^") else 0.24))
    dte = float(payload.get("dte") or 5.0)
    broker_creds = payload.get("broker_credentials")

    if mode == "live" or prefer_live_quote:
        if not broker_creds:
            return {
                "ok": False,
                "symbol": symbol,
                "option_type": option_type,
                "strike": strike,
                "expiry": expiry or None,
                "spot": round(spot, 2),
                "ltp": None,
                "scrip_code": None,
                "source": "unavailable",
                "error": "A live 5paisa quote is unavailable because broker market-data credentials are missing.",
            }
        try:
            client = _build_user_5paisa_client(broker_creds)
            requested_scrip_code = 0
            try:
                requested_scrip_code = int(payload.get("scrip_code") or 0)
            except (TypeError, ValueError, OverflowError):
                requested_scrip_code = 0
            if requested_scrip_code > 0:
                fetch_market_feed = getattr(client, "fetch_market_feed", None)
                if not callable(fetch_market_feed):
                    return {
                        "ok": False,
                        "symbol": symbol,
                        "option_type": option_type,
                        "strike": strike,
                        "expiry": expiry or None,
                        "spot": round(spot, 2),
                        "ltp": None,
                        "scrip_code": requested_scrip_code,
                        "source": "unavailable",
                        "error": "5paisa live market-feed API is unavailable; the previous PnL mark was retained.",
                    }
                feed = fetch_market_feed([{
                    "Exch": "N",
                    "ExchType": "D",
                    "ScripCode": requested_scrip_code,
                }])
                live_ltp = _market_feed_ltp(feed, requested_scrip_code)
                if live_ltp > 0:
                    return {
                        "ok": True,
                        "symbol": symbol,
                        "option_type": option_type,
                        "strike": strike,
                        "expiry": expiry or None,
                        "spot": round(spot, 2),
                        "ltp": round(live_ltp, 2),
                        "scrip_code": requested_scrip_code,
                        "source": "5paisa_market_feed",
                    }
                return {
                    "ok": False,
                    "symbol": symbol,
                    "option_type": option_type,
                    "strike": strike,
                    "expiry": expiry or None,
                    "spot": round(spot, 2),
                    "ltp": None,
                    "scrip_code": requested_scrip_code,
                    "source": "unavailable",
                    "error": "5paisa returned no positive live market-feed price; the previous PnL mark was retained.",
                }

            item = _resolve_option_item_5paisa(client, symbol, strike, option_type, expiry)
            live_ltp = float((item or {}).get("LastRate") or 0)
            raw_sc = (item or {}).get("ScripCode")
            scrip_code = None
            if raw_sc:
                try:
                    scrip_code = int(raw_sc)
                except (TypeError, ValueError):
                    scrip_code = None
            if live_ltp > 0:
                return {
                    "ok": True,
                    "symbol": symbol,
                    "option_type": option_type,
                    "strike": strike,
                    "expiry": expiry or None,
                    "spot": round(spot, 2),
                    "ltp": round(live_ltp, 2),
                    "scrip_code": scrip_code,
                    "source": "5paisa_live",
                }
            return {
                "ok": False,
                "symbol": symbol,
                "option_type": option_type,
                "strike": strike,
                "expiry": expiry or None,
                "spot": round(spot, 2),
                "ltp": None,
                "scrip_code": scrip_code,
                "source": "unavailable",
                "error": "5paisa returned no positive live option price; the previous PnL mark was retained.",
            }
        except Exception as exc:
            return {
                "ok": False,
                "symbol": symbol,
                "option_type": option_type,
                "strike": strike,
                "expiry": expiry or None,
                "spot": round(spot, 2),
                "ltp": None,
                "scrip_code": None,
                "source": "unavailable",
                "error": f"5paisa live option quote failed; the previous PnL mark was retained: {exc}",
            }

    ltp = black_scholes_price(spot, strike, option_type, dte, iv)
    return {
        "ok": True,
        "symbol": symbol,
        "option_type": option_type,
        "strike": strike,
        "spot": round(spot, 2),
        "ltp": ltp,
        "scrip_code": None,
        "source": "black_scholes",
    }


def _market_feed_ltp(response: Any, scrip_code: int) -> float:
    if isinstance(response, dict):
        rows = response.get("Data") or response.get("data") or []
        if isinstance(rows, dict):
            rows = [rows]
    elif isinstance(response, list):
        rows = response
    else:
        rows = []

    for row in rows:
        if not isinstance(row, dict):
            continue
        raw_code = row.get("ScripCode", row.get("scrip_code"))
        if raw_code is not None:
            try:
                if int(raw_code) != scrip_code:
                    continue
            except (TypeError, ValueError, OverflowError):
                continue
        try:
            ltp = float(row.get("LastRate") or row.get("LTP") or row.get("ltp") or 0)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(ltp) and ltp > 0:
            return ltp
    return 0.0


def execute_order(payload: dict[str, Any], side: str) -> dict[str, Any]:
    mode = str(payload.get("mode") or "paper").lower().strip()
    symbol = str(payload.get("symbol") or "^NSEI").upper().strip()
    option_type = str(payload.get("option_type") or "CE").upper().strip()
    side = str(side or "").upper().strip()
    broker_creds = payload.get("broker_credentials")
    if broker_creds is not None and not isinstance(broker_creds, dict):
        return {"ok": False, "error": "Broker credentials must be an object."}
    if mode not in ("paper", "live"):
        return {"ok": False, "error": "Order mode must be paper or live."}
    if side not in ("BUY", "SELL"):
        return {"ok": False, "error": "Order side must be BUY or SELL."}
    if option_type not in ("CE", "PE"):
        return {"ok": False, "error": "Option type must be CE or PE."}

    def finite_number(value: Any, label: str, default: Optional[float] = None) -> float:
        if value is None or value == "":
            if default is not None:
                return default
            raise ValueError(f"{label} is required.")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label} must be a number.") from exc
        if not math.isfinite(number):
            raise ValueError(f"{label} must be finite.")
        return number

    def finite_integer(value: Any, label: str, default: Optional[int] = None) -> int:
        number = finite_number(value, label, float(default) if default is not None else None)
        if not number.is_integer():
            raise ValueError(f"{label} must be a whole number.")
        return int(number)

    try:
        strike = finite_number(payload.get("strike"), "Strike", 24450.0)
        lot_size = finite_integer(payload.get("lot_size"), "Lot size", infer_lot_size(symbol))
        raw_lots = payload.get("lots")
        raw_quantity = payload.get("quantity")
        if raw_lots in (None, ""):
            if raw_quantity in (None, ""):
                lots = 1
            else:
                provided_quantity = finite_integer(raw_quantity, "Quantity")
                if lot_size <= 0 or provided_quantity % lot_size:
                    raise ValueError("Quantity must be an exact multiple of lot size.")
                lots = provided_quantity // lot_size
        else:
            lots = finite_integer(raw_lots, "Lots")
        quantity = (
            finite_integer(raw_quantity, "Quantity")
            if raw_quantity not in (None, "")
            else lots * lot_size
        )
        expiry = str(payload.get("expiry") or next_weekly_expiry(symbol)[0]).strip()
        if datetime.strptime(expiry, "%Y-%m-%d").strftime("%Y-%m-%d") != expiry:
            raise ValueError("Expiry must use YYYY-MM-DD format.")
        broker_name = str(payload.get("broker") or "5paisa").lower().strip()
        raw_order_type = payload.get("order_type") or (
            broker_creds.get("order_type") if broker_creds else None
        )
        order_type = str(raw_order_type or "LIMIT").upper().strip()
        price_default = 100.0 if mode == "paper" else (0.0 if order_type == "MARKET" else None)
        price = finite_number(payload.get("price"), "Price", price_default)
        limit_buffer_pct = finite_number(
            payload.get("limit_buffer_pct")
            if payload.get("limit_buffer_pct") is not None
            else (broker_creds.get("limit_buffer_pct") if broker_creds else None),
            "Limit buffer",
            2.0,
        )
    except (ValueError, TypeError, OverflowError) as exc:
        return {"ok": False, "error": str(exc)}
    if strike <= 0:
        return {"ok": False, "error": "Strike must be greater than zero."}
    if not 1 <= lot_size <= 5000 or not 1 <= lots <= 50:
        return {"ok": False, "error": "Lot size must be 1–5000 and lots must be 1–50."}
    if quantity <= 0 or quantity != lots * lot_size:
        return {"ok": False, "error": "Quantity must equal lots multiplied by lot size."}
    if order_type not in ("LIMIT", "MARKET"):
        return {"ok": False, "error": "Order type must be LIMIT or MARKET."}
    if price < 0 or (order_type == "LIMIT" and price <= 0):
        return {"ok": False, "error": "LIMIT orders require a price greater than zero."}
    is_intraday = bool(payload.get("is_intraday", True))

    if mode == "paper":
        slip_bps = 8.0
        fill = price * (1.0 + slip_bps / 10000.0) if side == "BUY" else price * (1.0 - slip_bps / 10000.0)
        fill = round(max(0.5, fill), 2)
        fees = estimate_fees(fill, quantity)
        return {
            "ok": True,
            "mode": "paper",
            "broker": "paper",
            "order_id": f"PAPER-{int(datetime.now(timezone.utc).timestamp() * 1000)}",
            "side": side,
            "fill_price": fill,
            "quantity": quantity,
            "lots": lots,
            "fees": fees,
            "status": "FILLED",
            "message": f"Paper {side} filled {quantity} qty @ {fill:.2f} (est. fees {fees:.2f}).",
        }

    # LIVE execution requires per-user decrypted broker credentials
    if not broker_creds:
        return {
            "ok": False,
            "error": f"No {broker_name} broker credentials linked for this account. Link your keys in Account → My Broker.",
        }

    try:
        from engine.brokers import OrderRequest, get_broker_adapter

        adapter = get_broker_adapter(broker_name)
        req = OrderRequest(
            symbol=symbol,
            option_type=option_type,
            strike=strike,
            expiry=expiry,
            side=side,
            quantity=quantity,
            lots=lots,
            lot_size=lot_size,
            price=price,
            is_intraday=is_intraday,
            order_type=order_type,
            limit_buffer_pct=limit_buffer_pct,
            client_order_id=str(payload.get("client_order_id") or ""),
        )
        return adapter.place_order(broker_creds, req).to_dict()
    except Exception as exc:
        return {"ok": False, "broker": broker_name, "error": f"{broker_name} live order failed: {exc}"}


def test_broker(payload: dict[str, Any]) -> dict[str, Any]:
    broker_name = str(payload.get("broker") or "5paisa").lower().strip()
    creds = payload.get("broker_credentials") or {}
    if not creds:
        return {"ok": False, "broker": broker_name, "error": "No credentials provided."}
    try:
        from engine.brokers import get_broker_adapter

        adapter = get_broker_adapter(broker_name)
        return adapter.test_connection(creds)
    except Exception as exc:
        return {"ok": False, "broker": broker_name, "error": str(exc)}


def list_contracts(payload: dict[str, Any]) -> dict[str, Any]:
    """Return upcoming weekly expiries and selectable CE/PE strikes around spot."""
    symbol = str(payload.get("symbol") or "^NSEI").upper().strip()
    source = str(payload.get("data_source") or "sample").lower().strip()
    broker_creds = payload.get("broker_credentials")
    requested_expiry = str(payload.get("expiry") or "").strip()

    snap = _full_market_snapshot(
        symbol,
        source=source,
        broker_creds=broker_creds,
        selected_expiry=requested_expiry,
    )
    spot = float(snap["spot"])
    iv = float(snap.get("iv", 0.16))
    strike_step = infer_strike_step(spot, symbol)
    lot_size = infer_lot_size(symbol)
    atm_strike = round(spot / strike_step) * strike_step

    # Prefer real active exchange expiries from 5paisa when connected
    expiries: list[dict[str, Any]] = []
    if source == "5paisa" and broker_creds:
        try:
            _fp_client = _build_user_5paisa_client(broker_creds)
            live_exps = get_live_expiries_5paisa(_fp_client, symbol)
            expiries = [
                {"date": e["date"], "label": e["label"], "dte": e["dte"]}
                for e in live_exps[:6]
            ]
        except Exception:
            expiries = []

    if not expiries:
        # Fallback: nearest 4 weekly Tuesday expiries for NIFTY, or monthly last-Tuesday expiries otherwise
        base_exp, base_dte = next_weekly_expiry(symbol)
        base_dt = datetime.strptime(base_exp, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        now_ist_date = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).date()
        if _is_weekly_expiry_symbol(symbol):
            for i in range(4):
                exp_dt = base_dt + timedelta(days=7 * i)
                expiries.append({
                    "date": exp_dt.strftime("%Y-%m-%d"),
                    "label": exp_dt.strftime("%d %b %Y"),
                    "dte": float(max(1, base_dte + 7 * i)),
                })
        else:
            year, month = base_dt.year, base_dt.month
            for i in range(4):
                exp_dt = _last_tuesday_of_month(year, month)
                dte = float(max(1, (exp_dt.date() - now_ist_date).days))
                expiries.append({
                    "date": exp_dt.strftime("%Y-%m-%d"),
                    "label": exp_dt.strftime("%d %b %Y"),
                    "dte": dte,
                })
                month += 1
                if month > 12:
                    year += 1
                    month = 1

    selected_exp = expiries[0]
    if requested_expiry:
        for e in expiries:
            if e["date"] == requested_expiry:
                selected_exp = e
                break

    chain_map: dict[float, dict[str, Any]] = {}
    for row in snap.get("option_chain", []) or []:
        k = round(float(row.get("strike", 0) or 0), 2)
        if k > 0:
            chain_map[k] = row

    contracts = []
    for offset in range(-7, 8):
        strike = round(atm_strike + offset * strike_step, 2)
        if strike <= 0:
            continue
        live_row = chain_map.get(strike)
        ce_ltp = float(live_row.get("call_ltp", 0) or 0) if live_row else 0.0
        pe_ltp = float(live_row.get("put_ltp", 0) or 0) if live_row else 0.0
        if ce_ltp <= 0:
            ce_ltp = black_scholes_price(spot, strike, "CE", selected_exp["dte"], iv)
        if pe_ltp <= 0:
            pe_ltp = black_scholes_price(spot, strike, "PE", selected_exp["dte"], iv)

        ce_iv = float(live_row.get("call_iv", 0) or round(iv * 100, 1)) if live_row else round(iv * 100, 1)
        pe_iv = float(live_row.get("put_iv", 0) or round(iv * 100, 1)) if live_row else round(iv * 100, 1)
        ce_oi = int(live_row.get("call_oi", 0) or 0) if live_row else 0
        pe_oi = int(live_row.get("put_oi", 0) or 0) if live_row else 0

        if offset == 0:
            ce_money = pe_money = "ATM"
        elif offset < 0:
            ce_money, pe_money = f"ITM{abs(offset)}", f"OTM{abs(offset)}"
        else:
            ce_money, pe_money = f"OTM{offset}", f"ITM{offset}"

        contracts.append({
            "strike": strike,
            "is_atm": offset == 0,
            "distance_pct": round(((strike - spot) / max(spot, 1e-6)) * 100.0, 2),
            "ce_symbol": make_contract_symbol(symbol, selected_exp["date"], strike, "CE"),
            "pe_symbol": make_contract_symbol(symbol, selected_exp["date"], strike, "PE"),
            "call_ltp": round(ce_ltp, 2),
            "put_ltp": round(pe_ltp, 2),
            "call_iv": round(ce_iv, 2),
            "put_iv": round(pe_iv, 2),
            "call_oi": ce_oi,
            "put_oi": pe_oi,
            "ce_moneyness": ce_money,
            "pe_moneyness": pe_money,
        })

    return {
        "ok": True,
        "symbol": symbol,
        "spot": round(spot, 2),
        "atm_strike": atm_strike,
        "strike_step": strike_step,
        "lot_size": lot_size,
        "expiry": selected_exp["date"],
        "expiries": expiries,
        "contracts": contracts,
        "engine_mode": snap.get("engine_mode", "stdlib_sim"),
        "is_simulated": snap.get("engine_mode") != "5paisa_live",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _synthetic_sample_bars(symbol: str, count: int = 120) -> list[dict[str, Any]]:
    """Deterministic OHLCV series strictly for sample demo mode when pandas/data_loader aren't installed."""
    base = float(DEFAULT_SPOT_SEEDS.get(symbol.upper().strip(), 24450.0))
    rng = random.Random(f"wf:{symbol.upper().strip()}")
    now = datetime.now(timezone.utc)
    bars = []
    px = base * 0.94
    for i in range(count):
        dt = (now - timedelta(days=count - i)).strftime("%Y-%m-%d")
        drift = 0.00055 + math.sin(i / 7.5) * 0.0032
        shock = rng.uniform(-0.0085, 0.0085)
        o = px
        c = max(10.0, o * (1.0 + drift + shock))
        hi = max(o, c) * (1.0 + abs(rng.uniform(0.001, 0.006)))
        lo = min(o, c) * (1.0 - abs(rng.uniform(0.001, 0.006)))
        bars.append({"date": dt, "open": round(o, 2), "high": round(hi, 2), "low": round(lo, 2), "close": round(c, 2), "volume": int(rng.randint(100000, 900000))})
        px = c
    return bars


def retrain_learning_action(payload: dict[str, Any]) -> dict[str, Any]:
    """Run Approaches 1, 2, and 3 (walk-forward champion/challenger, trade feedback, regime bandit)."""
    from engine.self_learner import run_learning_cycle

    cfg = payload.get("config") or {}
    symbol = str(cfg.get("symbol") or payload.get("symbol") or "^NSEI").upper().strip()
    source = str(cfg.get("data_source") or payload.get("data_source") or "sample").lower().strip()
    broker_creds = payload.get("broker_credentials")
    closed_trades = payload.get("closed_trades") or []
    previous_state = payload.get("previous_state") if isinstance(payload.get("previous_state"), dict) else None
    horizon = max(1, min(10, int(payload.get("horizon") or 1)))
    cost_bps = float(payload.get("cost_bps") or 5.0)

    history_bars: list[dict[str, Any]] = list(payload.get("history_bars") or [])
    if not history_bars:
        snap = _full_market_snapshot(symbol, source=source, broker_creds=broker_creds)
        history_bars = list(snap.get("history_bars") or [])
    if not history_bars and source == "sample":
        history_bars = _synthetic_sample_bars(symbol, count=120)
        source = "sample_synth"

    current_params = payload.get("current_params") if isinstance(payload.get("current_params"), dict) else {
        "target_pct": float(cfg.get("target_pct", 25.0) or 25.0),
        "stop_loss_pct": float(cfg.get("stop_loss_pct", 20.0) or 20.0),
        "trailing_sl_pct": float(cfg.get("trailing_sl_pct", 15.0) or 15.0),
        "pnl_drop_exit_pct": float(cfg.get("pnl_drop_exit_pct", 15.0) or 0.0),
        "breakout_buffer_pts": float(cfg.get("breakout_buffer_pts", 15.0) or 15.0),
        "rejection_drop_pts": float(cfg.get("rejection_drop_pts", 25.0) or 25.0),
    }

    return run_learning_cycle(
        symbol=symbol,
        source=source,
        history_bars=history_bars,
        closed_trades=closed_trades,
        previous_state=previous_state,
        horizon=horizon,
        cost_bps=cost_bps,
        current_params=current_params,
    )

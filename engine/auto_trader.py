#!/usr/bin/env python3
"""Automated options trading engine compatibility facade and CLI.

The implementation is split across focused pricing, market-data, strategy,
option-analysis, decision, and execution modules. Legacy imports from this
module remain supported, and the CLI continues to accept JSON on stdin.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

# Keep broker network behavior configurable for accounts with IPv4 allowlists.
if os.environ.get("FIVEPAISA_FORCE_IPV4", "1").strip().lower() not in ("0", "false", "no", "off"):
    _ORIG_AUTO_TRADER_GETADDRINFO = socket.getaddrinfo

    def _auto_trader_ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        target_family = family
        host_str = host.decode("utf-8", errors="ignore") if isinstance(host, (bytes, bytearray)) else str(host or "")
        if ":" not in host_str:
            target_family = socket.AF_INET
        return _ORIG_AUTO_TRADER_GETADDRINFO(host, port, target_family, type, proto, flags)

    socket.getaddrinfo = _auto_trader_ipv4_getaddrinfo  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.trading_pricing import (
    DEFAULT_LOT_SIZES,
    DEFAULT_SPOT_SEEDS,
    WEEKLY_EXPIRY_SYMBOLS,
    _is_weekly_expiry_symbol,
    _last_tuesday_of_month,
    _norm_cdf,
    black_scholes_greeks,
    black_scholes_price,
    estimate_fees,
    infer_lot_size,
    infer_strike_step,
    make_contract_symbol,
    next_weekly_expiry,
    select_strike,
)
from engine.trading_market_data import (
    _build_user_5paisa_client,
    _compute_intraday_5m_context,
    _enrich_snapshot_yfinance_5m,
    _full_market_snapshot,
    _resolve_option_item_5paisa,
    _resolve_option_scrip_5paisa,
    _snapshot_from_user_5paisa,
    _stdlib_market_snapshot,
    get_live_expiries_5paisa,
)
from engine.trading_strategy import (
    _check_news_gate,
    _check_regime_gate,
    _sigmoid,
    _train_sklearn_triple_barrier_prob,
    classify_market_regime,
    compute_triple_barrier_plan,
    compute_vol_aware_sizing,
    estimate_dynamic_thresholds_from_atr,
    estimate_intraday_thresholds_from_atr,
    score_meta_label,
)
from engine.trading_options import (
    _lookup_chain_leg,
    _pick_short_strike_by_delta,
    analyze_option_contract,
    build_credit_spread_plan,
    build_iron_condor_plan,
)
from engine.trading_decision import AUTO_SWITCH_PROFILES, evaluate_signal
from engine.trading_orders import (
    _parse_5paisa_order_response,
    _synthetic_sample_bars,
    execute_order,
    list_contracts,
    quote_option,
    retrain_learning_action,
    test_broker,
)


def main() -> None:
    raw = sys.stdin.read().strip()
    if not raw:
        print(json.dumps({"ok": False, "error": "Empty stdin JSON payload."}))
        sys.exit(1)

    try:
        payload = json.loads(raw)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"Invalid JSON payload: {exc}"}))
        sys.exit(1)

    action = str(payload.get("action") or "").lower().strip()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            if action == "evaluate":
                result = evaluate_signal(payload)
            elif action == "retrain_learning":
                result = retrain_learning_action(payload)
            elif action == "list_contracts":
                result = list_contracts(payload)
            elif action == "quote":
                result = quote_option(payload)
            elif action == "open_order":
                ord_side = str(payload.get("side") or "BUY").upper().strip()
                result = execute_order(payload, side=ord_side)
            elif action == "close_order":
                ord_side = str(payload.get("side") or "SELL").upper().strip()
                result = execute_order(payload, side=ord_side)
            elif action == "test_broker":
                result = test_broker(payload)
            else:
                result = {"ok": False, "error": f"Unknown action: {action}"}
        print(json.dumps(result))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        sys.exit(1)


if __name__ == "__main__":
    main()

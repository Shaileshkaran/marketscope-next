"""Trading options."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any, Optional

from engine.trading_pricing import (
    black_scholes_greeks,
    black_scholes_price,
    infer_strike_step,
    make_contract_symbol,
)


def analyze_option_contract(
    snap: dict[str, Any],
    symbol: str,
    source: str,
    spot: float,
    strike: float,
    option_type: str,
    expiry: str,
    dte: float,
    atm_iv: float,
    target_pct: float,
    signal_kind: str = "",
    atr: float = 0.0,
    room_pts: Optional[float] = None,
    chg_pct: Optional[float] = None,
    intraday_ctx: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Analyze the candidate CE/PE option contract's LTP, OI buildup, CE/PE pin, IV, PCR, OI walls & Greeks."""
    chain = snap.get("option_chain") or []
    opt_type = option_type.upper()
    opp_type = "PE" if opt_type == "CE" else "CE"
    prefix = "call" if opt_type == "CE" else "put"
    opp_prefix = "put" if opt_type == "CE" else "call"
    pcr = float(snap.get("pcr_overall", 1.0) or 1.0)
    is_index = symbol.upper().startswith("^") or symbol.upper() in ("NIFTY", "NIFTY50", "BANKNIFTY", "FINNIFTY")
    spot_chg_pct = float(chg_pct if chg_pct is not None else snap.get("change_pct", 0.0) or 0.0)
    strike_step = infer_strike_step(spot, symbol)

    matched_row = None
    best_diff = float("inf")
    for row in chain:
        try:
            diff = abs(float(row.get("strike", 0)) - float(strike))
        except (TypeError, ValueError):
            continue
        if diff < best_diff:
            best_diff = diff
            matched_row = row
    if matched_row is not None and best_diff > max(1.0, strike_step * 0.55):
        matched_row = None

    chain_ltp = float(matched_row.get(f"{prefix}_ltp", 0) or 0) if matched_row else 0.0
    oi = int(matched_row.get(f"{prefix}_oi", 0) or 0) if matched_row else 0
    chg_oi = int(matched_row.get(f"{prefix}_chg_oi", 0) or 0) if matched_row else 0
    opp_oi = int(matched_row.get(f"{opp_prefix}_oi", 0) or 0) if matched_row else 0
    opp_chg_oi = int(matched_row.get(f"{opp_prefix}_chg_oi", 0) or 0) if matched_row else 0
    volume = int(matched_row.get(f"{prefix}_volume", 0) or 0) if matched_row else 0
    raw_row_iv = float(matched_row.get(f"{prefix}_iv", 0) or 0) if matched_row else 0.0
    if raw_row_iv > 0:
        contract_iv = max(0.05, min(1.50, raw_row_iv / 100.0 if raw_row_iv > 1.5 else raw_row_iv))
    else:
        contract_iv = max(0.05, min(1.50, float(atm_iv or 0.16)))

    ltp_source = "chain" if chain_ltp > 0 else "bs_est"
    ltp = round(chain_ltp, 2) if chain_ltp > 0 else black_scholes_price(spot, strike, opt_type, dte, contract_iv)
    greeks = black_scholes_greeks(spot, strike, opt_type, dte, contract_iv)
    delta = greeks["delta"]
    theta_per_day = greeks["theta_per_day"]
    theta_pct_per_day = round(abs(theta_per_day) / max(ltp, 0.01) * 100.0, 2)
    req_spot_move_pts = round((ltp * (max(5.0, float(target_pct or 28.0)) / 100.0)) / max(abs(delta), 0.15), 1)

    # Identify dominant OI walls from the option chain
    chain_has_oi = any((int(r.get("call_oi", 0) or 0) > 0 or int(r.get("put_oi", 0) or 0) > 0) for r in chain)
    call_wall_strike = None
    call_wall_oi = 0
    put_wall_strike = None
    put_wall_oi = 0
    avg_call_oi = 0.0
    avg_put_oi = 0.0
    if chain_has_oi:
        call_above = [r for r in chain if float(r.get("strike", 0) or 0) >= spot and int(r.get("call_oi", 0) or 0) > 0]
        put_below = [r for r in chain if float(r.get("strike", 0) or 0) <= spot and int(r.get("put_oi", 0) or 0) > 0]
        if call_above:
            top_c = max(call_above, key=lambda r: int(r.get("call_oi", 0) or 0))
            call_wall_strike = float(top_c["strike"])
            call_wall_oi = int(top_c["call_oi"])
            avg_call_oi = sum(int(r.get("call_oi", 0) or 0) for r in call_above) / len(call_above)
        if put_below:
            top_p = max(put_below, key=lambda r: int(r.get("put_oi", 0) or 0))
            put_wall_strike = float(top_p["strike"])
            put_wall_oi = int(top_p["put_oi"])
            avg_put_oi = sum(int(r.get("put_oi", 0) or 0) for r in put_below) / len(put_below)

    # Classify OI buildup using BOTH price direction and opposing-leg fresh OI (distinguishes Long Buildup vs Short Buildup vs Straddle Pin)
    near_atm = abs(spot - float(strike)) / max(spot, 1.0) * 100.0 <= 0.25
    fresh_writing_ratio = (chg_oi / max(1.0, float(oi))) if oi > 0 else 0.0
    opp_fresh_ratio = (opp_chg_oi / max(1.0, float(opp_oi))) if opp_oi > 0 else 0.0
    # Normalize fresh-OI threshold near expiry where ATM rollover naturally swells intraday OI change
    writing_ratio_thresh = 0.60 if dte <= 1 else (0.50 if dte <= 2 else 0.45)
    move_with_side = (spot_chg_pct >= 0.15) if opt_type == "CE" else (spot_chg_pct <= -0.15)
    daily_move_with_side = move_with_side
    move_against_side = (spot_chg_pct <= -0.15) if opt_type == "CE" else (spot_chg_pct >= 0.15)
    intraday_note = ""
    if isinstance(intraday_ctx, dict) and intraday_ctx:
        id_atr = float(intraday_ctx.get("atr_14") or 0.0)
        id_ema9 = float(intraday_ctx.get("ema_9") or 0.0)
        id_last_open = float(intraday_ctx.get("last_open") or 0.0)
        id_peak = max((float(intraday_ctx.get(k) or 0.0) for k in ("post_orb_high", "recent_high_6", "recent_high_3")), default=0.0)
        trough_vals = [float(intraday_ctx.get(k) or 0.0) for k in ("post_orb_low", "recent_low_6", "recent_low_3") if float(intraday_ctx.get(k) or 0.0) > 0]
        id_trough = min(trough_vals) if trough_vals else 0.0
        pullback_thresh = max(20.0, id_atr * 1.2)
        intraday_bear_pb = bool(
            (id_peak > 0 and (id_peak - spot) >= pullback_thresh and ((id_ema9 > 0 and spot < id_ema9) or (id_last_open > 0 and spot < id_last_open)))
            or (id_ema9 > 0 and spot < id_ema9 and id_last_open > 0 and spot < id_last_open)
        )
        intraday_bull_bounce = bool(
            (id_trough > 0 and (spot - id_trough) >= pullback_thresh and ((id_ema9 > 0 and spot > id_ema9) or (id_last_open > 0 and spot > id_last_open)))
            or (id_ema9 > 0 and spot > id_ema9 and id_last_open > 0 and spot > id_last_open)
        )
        if opt_type == "CE" and intraday_bear_pb:
            move_with_side = False
            move_against_side = True
            intraday_note = "intraday_pb"
        elif opt_type == "PE" and intraday_bull_bounce:
            move_with_side = False
            move_against_side = True
            intraday_note = "intraday_bounce"
        elif opt_type == "PE" and intraday_bear_pb and not move_with_side:
            move_with_side = True
            move_against_side = False
            intraday_note = "intraday_drop"
        elif opt_type == "CE" and intraday_bull_bounce and not move_with_side:
            move_with_side = True
            move_against_side = False
            intraday_note = "intraday_reclaim"

    is_straddle_pin = (
        chain_has_oi
        and near_atm
        and oi >= 100000
        and opp_oi >= 100000
        and chg_oi > 0
        and opp_chg_oi > 0
        and (min(chg_oi, opp_chg_oi) / max(chg_oi, opp_chg_oi)) >= 0.45
        and max(fresh_writing_ratio, opp_fresh_ratio) >= 0.35
    )

    if is_straddle_pin:
        buildup_type = "STRADDLE_PIN"
    elif chg_oi > 0 and move_with_side:
        buildup_type = "LONG_BUILDUP"
    elif chg_oi > 0:
        buildup_type = "SHORT_BUILDUP"
    elif chg_oi < 0 and move_with_side:
        buildup_type = "SHORT_COVERING"
    elif chg_oi < 0 and move_against_side:
        buildup_type = "LONG_UNWINDING"
    else:
        buildup_type = "NEUTRAL"

    # Prepare actionable alternate expiry & ITM1 strike suggestion when near-expiry theta is steep
    suggested_expiry = None
    suggested_expiry_dte = None
    for exp_item in snap.get("live_expiries") or []:
        if str(exp_item.get("date", "")) > str(expiry) and float(exp_item.get("dte", 0) or 0) >= 3:
            suggested_expiry = str(exp_item["date"])
            suggested_expiry_dte = float(exp_item["dte"])
            break
    if not suggested_expiry and dte <= 2:
        try:
            cur_exp_dt = datetime.strptime(str(expiry), "%Y-%m-%d").date()
            next_dt = cur_exp_dt + timedelta(days=7)
            suggested_expiry = next_dt.strftime("%Y-%m-%d")
            suggested_expiry_dte = round(float(dte) + 7.0, 0)
        except Exception:
            suggested_expiry = None
    suggested_strike = round(float(strike) - strike_step, 2) if opt_type == "CE" else round(float(strike) + strike_step, 2)

    # Option-level entry gates
    passed = True
    block_kind = None
    block_reason = ""
    if source == "5paisa" and not chain:
        passed = False
        block_kind = "OPTION_CHAIN_MISSING"
        err = snap.get("option_chain_error") or "no chain data returned"
        block_reason = f"Live 5paisa option chain unavailable ({err}); refusing blind entry."
    elif source == "5paisa" and ltp_source != "chain":
        passed = False
        block_kind = "OPTION_NO_LTP"
        block_reason = f"No live 5paisa LTP found for {strike:g} {opt_type} ({expiry}); refusing estimated-premium entry."
    elif chain_has_oi and oi < 100 and volume < 10:
        passed = False
        block_kind = "OPTION_ILLIQUID"
        block_reason = f"Selected {strike:g} {opt_type} is illiquid (OI {oi}, Vol {volume})."
    elif opt_type == "CE" and pcr < 0.65:
        passed = False
        block_kind = "OPTION_PCR_CONFLICT"
        block_reason = f"Option chain PCR {pcr:.2f} is heavily bearish (< 0.65); skipping CE entry."
    elif opt_type == "PE" and pcr > 1.45:
        passed = False
        block_kind = "OPTION_PCR_CONFLICT"
        block_reason = f"Option chain PCR {pcr:.2f} is heavily bullish (> 1.45); skipping PE entry."
    elif contract_iv > (0.55 if is_index else 0.85):
        passed = False
        block_kind = "OPTION_IV_HIGH"
        block_reason = f"Contract IV {contract_iv * 100:.1f}% is elevated (crush risk)."
    elif (
        opt_type == "CE"
        and signal_kind not in ("BREAKOUT",)
        and call_wall_strike is not None
        and avg_call_oi > 0
        and call_wall_oi >= avg_call_oi * 1.6
        and 0 <= ((call_wall_strike - spot) / max(spot, 1.0)) * 100.0 <= 0.15
    ):
        passed = False
        block_kind = "OPTION_CALL_WALL"
        block_reason = f"Spot sits right below heavy Call OI wall at {call_wall_strike:g} (OI {call_wall_oi:,})."
    elif (
        opt_type == "PE"
        and signal_kind not in ("BREAKDOWN",)
        and put_wall_strike is not None
        and avg_put_oi > 0
        and put_wall_oi >= avg_put_oi * 1.6
        and 0 <= ((spot - put_wall_strike) / max(spot, 1.0)) * 100.0 <= 0.15
    ):
        passed = False
        block_kind = "OPTION_PUT_WALL"
        block_reason = f"Spot sits right above heavy Put OI wall at {put_wall_strike:g} (OI {put_wall_oi:,})."
    elif (
        signal_kind not in ("BREAKOUT", "BREAKDOWN")
        and is_straddle_pin
        and (not daily_move_with_side or intraday_note in ("intraday_drop", "intraday_reclaim"))
    ):
        passed = False
        block_kind = "OPTION_STRADDLE_PIN"
        block_reason = (
            f"Two-sided straddle pin at ATM {strike:g} ({opt_type} chg {chg_oi:+,} vs {opp_type} chg {opp_chg_oi:+,}, spot {spot_chg_pct:+.2f}%) — "
            f"wait for clean breakout/breakdown."
        )
    elif (
        signal_kind not in ("BREAKOUT", "BREAKDOWN")
        and chain_has_oi
        and near_atm
        and oi >= 100000
        and fresh_writing_ratio >= writing_ratio_thresh
        and buildup_type == "SHORT_BUILDUP"
    ):
        passed = False
        block_kind = "OPTION_WRITING_WALL"
        block_reason = (
            f"Short buildup at ATM {strike:g} {opt_type} (chg {chg_oi:+,} / {fresh_writing_ratio * 100:.0f}% vs {writing_ratio_thresh * 100:.0f}% thresh at {dte:g} DTE, "
            f"spot {spot_chg_pct:+.2f}%) — writers defending this level."
        )
    elif (dte <= 1 and theta_pct_per_day > 35.0) or (dte <= 2 and theta_pct_per_day > 28.0):
        passed = False
        block_kind = "OPTION_THETA_HIGH"
        alt_exp_txt = f"{suggested_expiry} (~{suggested_expiry_dte:g} DTE)" if suggested_expiry else "next weekly expiry"
        block_reason = (
            f"Near-expiry theta decay too steep ({theta_pct_per_day:.1f}%/day, Θ {theta_per_day:.2f} at {dte:g} DTE). "
            f"Try {alt_exp_txt} or ITM1 ({suggested_strike:g} {opt_type})."
        )
    elif atr > 0 and req_spot_move_pts > atr * 1.10:
        passed = False
        block_kind = "OPTION_TARGET_UNREACHABLE"
        block_reason = f"Target +{target_pct:.0f}% needs {req_spot_move_pts:.0f} pts (>1.1× daily ATR {atr:.0f}); lower target % or pick higher-delta strike."
    elif (
        room_pts is not None
        and room_pts > 0
        and signal_kind not in ("BREAKOUT", "BREAKDOWN", "ORB_BREAKOUT_CE", "ORB_BREAKDOWN_PE", "FAILED_BREAKOUT_PE", "FAILED_BREAKDOWN_CE", "PULLBACK_PE", "PULLBACK_CE")
        and req_spot_move_pts > room_pts * 1.35
    ):
        passed = False
        block_kind = "OPTION_TARGET_UNREACHABLE"
        block_reason = f"Target +{target_pct:.0f}% needs {req_spot_move_pts:.0f} pts, exceeding room to nearby S/R ({room_pts:.0f} pts)."

    oi_txt = f"OI {oi:,}" + (f" (chg {chg_oi:+,})" if chg_oi else "") if chain_has_oi else "OI n/a"
    opp_txt = f" vs {opp_type} chg {opp_chg_oi:+,}" if (chain_has_oi and opp_chg_oi) else ""
    vol_txt = f"Vol {volume:,}" if volume > 0 else ""
    buildup_label = f"{buildup_type}·{intraday_note}" if intraday_note else buildup_type
    summary = (
        f"Opt {strike:g} {opt_type} [{buildup_label}] · LTP ₹{ltp:.2f} ({ltp_source}) · IV {contract_iv * 100:.1f}% · "
        f"PCR {pcr:.2f} · {oi_txt}{opp_txt}"
        + (f" · {vol_txt}" if vol_txt else "")
        + f" · Δ {delta:+.2f} · Θ {theta_per_day:.2f}/d ({theta_pct_per_day:.0f}%/d) · Need {req_spot_move_pts:.0f} pts for +{target_pct:.0f}% TGT"
    )
    return {
        "passed": passed,
        "block_kind": block_kind,
        "block_reason": block_reason,
        "buildup_type": buildup_type,
        "ltp": ltp,
        "ltp_source": ltp_source,
        "oi": oi,
        "chg_oi": chg_oi,
        "opp_oi": opp_oi,
        "opp_chg_oi": opp_chg_oi,
        "volume": volume,
        "iv": round(contract_iv, 4),
        "pcr_overall": round(pcr, 3),
        "delta": delta,
        "theta_per_day": theta_per_day,
        "theta_pct_per_day": theta_pct_per_day,
        "required_spot_move_pts": req_spot_move_pts,
        "call_wall_strike": call_wall_strike,
        "put_wall_strike": put_wall_strike,
        "suggested_expiry": suggested_expiry,
        "suggested_strike": suggested_strike,
        "chain_available": bool(chain),
        "summary": summary,
    }


def _lookup_chain_leg(
    chain: list[dict[str, Any]],
    strike: float,
    opt_type: str,
    spot: float,
    dte: float,
    atm_iv: float,
    symbol: str,
    expiry: str,
    strike_step: float,
) -> dict[str, Any]:
    """Resolve leg LTP, IV, Greeks, OI, and scrip_code from live chain (or Black-Scholes fallback)."""
    opt = opt_type.upper()
    prefix = "call" if opt == "CE" else "put"
    matched = None
    best_diff = float("inf")
    for row in (chain or []):
        try:
            diff = abs(float(row.get("strike", 0) or 0) - float(strike))
        except (TypeError, ValueError):
            continue
        if diff < best_diff:
            best_diff = diff
            matched = row
    if matched is not None and best_diff > max(1.0, strike_step * 0.55):
        matched = None

    chain_ltp = float(matched.get(f"{prefix}_ltp", 0) or 0) if matched else 0.0
    raw_iv = float(matched.get(f"{prefix}_iv", 0) or 0) if matched else 0.0
    leg_iv = max(0.05, min(1.50, (raw_iv / 100.0 if raw_iv > 1.5 else raw_iv) if raw_iv > 0 else float(atm_iv or 0.16)))
    ltp = round(chain_ltp, 2) if chain_ltp > 0 else round(black_scholes_price(spot, strike, opt, dte, leg_iv), 2)
    greeks = black_scholes_greeks(spot, strike, opt, dte, leg_iv)
    sc_raw = matched.get(f"{prefix}_scrip_code") if matched else None
    scrip_code = int(sc_raw) if sc_raw and str(sc_raw).isdigit() and int(sc_raw) > 0 else None
    return {
        "option_type": opt,
        "strike": round(float(strike), 2),
        "expiry": expiry,
        "dte": round(float(dte), 2),
        "contract_symbol": make_contract_symbol(symbol, expiry, strike, opt),
        "ltp": ltp,
        "ltp_source": "chain" if chain_ltp > 0 else "bs_est",
        "iv": round(leg_iv, 4),
        "delta": round(float(greeks["delta"]), 3),
        "theta_per_day": round(float(greeks["theta_per_day"]), 2),
        "oi": int(matched.get(f"{prefix}_oi", 0) or 0) if matched else 0,
        "scrip_code": scrip_code,
    }


def _pick_short_strike_by_delta(
    spot: float,
    opt_type: str,
    target_delta: float,
    strike_step: float,
    dte: float,
    iv: float,
    anchor_level: Optional[float] = None,
    wall_strike: Optional[float] = None,
) -> float:
    """Pick an OTM short strike targeting target_delta, anchored outside ORB/OI walls when nearby."""
    opt = opt_type.upper()
    atm = round(spot / strike_step) * strike_step
    min_otm_pts = max(strike_step, round((spot * 0.004) / strike_step) * strike_step)
    best_k = atm + min_otm_pts if opt == "CE" else atm - min_otm_pts
    best_err = float("inf")
    tgt_d = max(0.10, min(0.38, float(target_delta or 0.22)))

    for step_idx in range(1, 14):
        cand = atm + step_idx * strike_step if opt == "CE" else atm - step_idx * strike_step
        if opt == "CE" and cand < spot + min_otm_pts * 0.75:
            continue
        if opt == "PE" and cand > spot - min_otm_pts * 0.75:
            continue
        d = abs(float(black_scholes_greeks(spot, cand, opt, dte, iv)["delta"]))
        err = abs(d - tgt_d)
        if err < best_err:
            best_err = err
            best_k = cand

    # Respect ORB boundary if slightly further OTM (keeps short strike outside opening range)
    if anchor_level is not None and anchor_level > 0:
        if opt == "CE" and anchor_level > best_k and (anchor_level - best_k) <= strike_step * 2.5:
            best_k = math.ceil(anchor_level / strike_step) * strike_step
        elif opt == "PE" and anchor_level < best_k and (best_k - anchor_level) <= strike_step * 2.5:
            best_k = math.floor(anchor_level / strike_step) * strike_step

    # Snap onto heavy institutional OI wall when within 2 strike steps further OTM
    if wall_strike is not None and wall_strike > 0:
        if opt == "CE" and best_k <= wall_strike <= best_k + strike_step * 2.0:
            best_k = float(wall_strike)
        elif opt == "PE" and best_k - strike_step * 2.0 <= wall_strike <= best_k:
            best_k = float(wall_strike)

    return round(float(best_k), 2)


def build_credit_spread_plan(
    *,
    spread_type: str,
    snap: dict[str, Any],
    symbol: str,
    source: str,
    spot: float,
    expiry: str,
    dte: float,
    iv: float,
    strike_step: float,
    lot_size: int,
    lots: int,
    wing_width_pts: float = 200.0,
    short_delta: float = 0.22,
    profit_target_pct: float = 55.0,
    sl_credit_mult: float = 1.5,
    anchor_level: Optional[float] = None,
    wall_strike: Optional[float] = None,
) -> dict[str, Any]:
    """Build a 2-leg defined-risk Credit Spread ordered SEBI Hedge-First ([BUY HEDGE, SELL SHORT])."""
    chain = snap.get("option_chain") or []
    is_call_spread = spread_type == "BEAR_CALL_SPREAD"
    opt_type = "CE" if is_call_spread else "PE"
    width = max(strike_step * 2.0, round(float(wing_width_pts or 200.0) / strike_step) * strike_step)
    short_k = _pick_short_strike_by_delta(
        spot, opt_type, short_delta, strike_step, dte, iv,
        anchor_level=anchor_level, wall_strike=wall_strike,
    )
    hedge_k = round(short_k + width if is_call_spread else max(strike_step, short_k - width), 2)

    short_leg = _lookup_chain_leg(chain, short_k, opt_type, spot, dte, iv, symbol, expiry, strike_step)
    hedge_leg = _lookup_chain_leg(chain, hedge_k, opt_type, spot, dte, iv, symbol, expiry, strike_step)
    qty = max(1, int(lots or 1)) * max(1, int(lot_size or 65))
    net_credit = round(float(short_leg["ltp"]) - float(hedge_leg["ltp"]), 2)
    max_loss_unit = round(max(1.0, width - max(0.0, net_credit)), 2)
    max_profit_rs = round(max(0.0, net_credit) * qty, 2)
    max_loss_rs = round(max_loss_unit * qty, 2)
    target_profit_rs = round(max_profit_rs * (max(20.0, min(90.0, float(profit_target_pct or 55.0))) / 100.0), 2)
    sl_loss_rs = round(min(max_loss_rs, max_profit_rs * max(0.5, min(3.5, float(sl_credit_mult or 1.5)))), 2)
    breakeven = round(short_k + net_credit if is_call_spread else short_k - net_credit, 2)
    credit_ratio = round(net_credit / max(width, 1.0), 3)

    passed = True
    block_reason = ""
    if source == "5paisa" and not chain:
        passed = False
        block_reason = "Live 5paisa option chain unavailable; refusing blind credit spread entry."
    elif net_credit < 6.0 or credit_ratio < 0.04:
        passed = False
        block_reason = f"Net credit too thin (₹{net_credit:.2f} on {width:g}pt width, {credit_ratio * 100:.1f}%); wait for better premium."

    # Strictly SEBI Hedge-First order: BUY wing FIRST, SELL short leg SECOND
    legs = [
        {**hedge_leg, "side": "BUY", "leg_role": "HEDGE_LEG", "lots": lots, "lot_size": lot_size, "quantity": qty},
        {**short_leg, "side": "SELL", "leg_role": "SHORT_LEG", "lots": lots, "lot_size": lot_size, "quantity": qty},
    ]
    summary = (
        f"{spread_type}: SELL {short_k:g} {opt_type} (₹{short_leg['ltp']:.1f}, Δ {short_leg['delta']:+.2f}) / "
        f"BUY {hedge_k:g} {opt_type} (₹{hedge_leg['ltp']:.1f}) · Net Cr ₹{net_credit:.1f} "
        f"(Max Profit ₹{max_profit_rs:,.0f} / Max Loss ₹{max_loss_rs:,.0f} / BE {breakeven:g})"
    )
    return {
        "passed": passed,
        "block_reason": block_reason,
        "spread_type": spread_type,
        "expiry": expiry,
        "dte": round(float(dte), 2),
        "wing_width_pts": width,
        "short_strike": short_k,
        "hedge_strike": hedge_k,
        "option_type": opt_type,
        "net_credit": net_credit,
        "max_profit_rs": max_profit_rs,
        "max_loss_rs": max_loss_rs,
        "target_profit_rs": target_profit_rs,
        "sl_loss_rs": sl_loss_rs,
        "profit_target_pct": round(float(profit_target_pct or 55.0), 1),
        "sl_credit_mult": round(float(sl_credit_mult or 1.5), 2),
        "breakeven": breakeven,
        "credit_width_ratio": credit_ratio,
        "legs": legs,
        "summary": summary,
    }


def build_iron_condor_plan(
    *,
    snap: dict[str, Any],
    symbol: str,
    source: str,
    spot: float,
    expiry: str,
    dte: float,
    iv: float,
    strike_step: float,
    lot_size: int,
    lots: int,
    wing_width_pts: float = 200.0,
    short_delta: float = 0.18,
    profit_target_pct: float = 45.0,
    sl_credit_mult: float = 1.5,
    orb_high: Optional[float] = None,
    orb_low: Optional[float] = None,
    call_wall: Optional[float] = None,
    put_wall: Optional[float] = None,
) -> dict[str, Any]:
    """Build a 4-leg defined-risk Range Iron Condor ordered SEBI Hedge-First ([BUY CE, BUY PE, SELL CE, SELL PE])."""
    ic_delta = min(0.20, max(0.12, float(short_delta or 0.18)))
    ce_part = build_credit_spread_plan(
        spread_type="BEAR_CALL_SPREAD", snap=snap, symbol=symbol, source=source, spot=spot,
        expiry=expiry, dte=dte, iv=iv, strike_step=strike_step, lot_size=lot_size, lots=lots,
        wing_width_pts=wing_width_pts, short_delta=ic_delta, profit_target_pct=profit_target_pct,
        sl_credit_mult=sl_credit_mult, anchor_level=orb_high, wall_strike=call_wall,
    )
    pe_part = build_credit_spread_plan(
        spread_type="BULL_PUT_SPREAD", snap=snap, symbol=symbol, source=source, spot=spot,
        expiry=expiry, dte=dte, iv=iv, strike_step=strike_step, lot_size=lot_size, lots=lots,
        wing_width_pts=wing_width_pts, short_delta=ic_delta, profit_target_pct=profit_target_pct,
        sl_credit_mult=sl_credit_mult, anchor_level=orb_low, wall_strike=put_wall,
    )
    qty = max(1, int(lots or 1)) * max(1, int(lot_size or 65))
    width = ce_part["wing_width_pts"]
    net_credit = round(float(ce_part["net_credit"]) + float(pe_part["net_credit"]), 2)
    max_profit_rs = round(max(0.0, net_credit) * qty, 2)
    max_loss_rs = round(max(1.0, width - max(0.0, net_credit)) * qty, 2)
    target_profit_rs = round(max_profit_rs * (max(20.0, min(85.0, float(profit_target_pct or 45.0))) / 100.0), 2)
    sl_loss_rs = round(min(max_loss_rs, max_profit_rs * max(0.5, min(3.5, float(sl_credit_mult or 1.5)))), 2)
    upper_be = round(float(ce_part["short_strike"]) + net_credit, 2)
    lower_be = round(float(pe_part["short_strike"]) - net_credit, 2)

    passed = True
    block_reason = ""
    if source == "5paisa" and not (snap.get("option_chain") or []):
        passed = False
        block_reason = "Live 5paisa option chain unavailable; refusing blind Iron Condor entry."
    elif ce_part["net_credit"] < 4.0 or pe_part["net_credit"] < 4.0 or net_credit < 12.0:
        passed = False
        block_reason = f"Iron Condor credit too thin (CE ₹{ce_part['net_credit']:.1f} + PE ₹{pe_part['net_credit']:.1f} = ₹{net_credit:.1f}); wait for better IV."

    # Strictly SEBI Hedge-First: both BUY wings first, then both SELL short legs
    legs = [
        ce_part["legs"][0],  # BUY CE Hedge
        pe_part["legs"][0],  # BUY PE Hedge
        ce_part["legs"][1],  # SELL CE Short
        pe_part["legs"][1],  # SELL PE Short
    ]
    summary = (
        f"IRON_CONDOR_RANGE: SELL {pe_part['short_strike']:g} PE / {ce_part['short_strike']:g} CE "
        f"+ BUY {pe_part['hedge_strike']:g} PE / {ce_part['hedge_strike']:g} CE · "
        f"Net Cr ₹{net_credit:.1f} (Max Profit ₹{max_profit_rs:,.0f} / Max Loss ₹{max_loss_rs:,.0f} / BE {lower_be:g}–{upper_be:g})"
    )
    return {
        "passed": passed,
        "block_reason": block_reason,
        "spread_type": "IRON_CONDOR_RANGE",
        "expiry": expiry,
        "dte": round(float(dte), 2),
        "wing_width_pts": width,
        "call_short_strike": ce_part["short_strike"],
        "call_hedge_strike": ce_part["hedge_strike"],
        "put_short_strike": pe_part["short_strike"],
        "put_hedge_strike": pe_part["hedge_strike"],
        "net_credit": net_credit,
        "max_profit_rs": max_profit_rs,
        "max_loss_rs": max_loss_rs,
        "target_profit_rs": target_profit_rs,
        "sl_loss_rs": sl_loss_rs,
        "profit_target_pct": round(float(profit_target_pct or 45.0), 1),
        "sl_credit_mult": round(float(sl_credit_mult or 1.5), 2),
        "upper_breakeven": upper_be,
        "lower_breakeven": lower_be,
        "legs": legs,
        "summary": summary,
    }

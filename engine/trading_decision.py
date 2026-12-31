"""Trading decision."""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from engine.trading_market_data import (
    _build_user_5paisa_client,
    _full_market_snapshot,
    _stdlib_market_snapshot,
    get_live_expiries_5paisa,
)
from engine.trading_options import (
    analyze_option_contract,
    build_credit_spread_plan,
    build_iron_condor_plan,
)
from engine.trading_pricing import (
    infer_lot_size,
    infer_strike_step,
    make_contract_symbol,
    next_weekly_expiry,
    select_strike,
)
from engine.trading_strategy import (
    _check_news_gate,
    _check_regime_gate,
    classify_market_regime,
    compute_triple_barrier_plan,
    compute_vwap_reversion_candidate,
    compute_vol_aware_sizing,
    estimate_dynamic_thresholds_from_atr,
    estimate_intraday_thresholds_from_atr,
    score_meta_label,
)

AUTO_SWITCH_PROFILES: dict[str, dict[str, float | int]] = {
    "CONSERVATIVE": {
        "slope_thresh": 0.30,
        "min_score_delta": 1,
        "min_score_floor": 2,
        "atr_buf_mult": 1.35,
        "res_buf_mult": 1.35,
        "rsi_bounce_max": 36.0,
        "breakdown_score_req": -2,
        "meta_prob_shift": 0.05,
        "sl_mult": 1.00,
        "tgt_mult": 1.00,
        "risk_mult": 1.00,
    },
    "NEUTRAL": {
        "slope_thresh": 0.15,
        "min_score_delta": 0,
        "min_score_floor": 0,
        "atr_buf_mult": 1.00,
        "res_buf_mult": 1.00,
        "rsi_bounce_max": 44.0,
        "breakdown_score_req": -1,
        "meta_prob_shift": 0.0,
        "sl_mult": 1.00,
        "tgt_mult": 1.00,
        "risk_mult": 1.00,
    },
    "AGGRESSIVE": {
        "slope_thresh": 0.05,
        "min_score_delta": -1,
        "min_score_floor": 0,
        "atr_buf_mult": 0.70,
        "res_buf_mult": 0.65,
        "rsi_bounce_max": 52.0,
        "breakdown_score_req": 0,
        "meta_prob_shift": -0.05,
        "sl_mult": 1.00,
        "tgt_mult": 1.00,
        "risk_mult": 1.00,
    },
}


def evaluate_signal(payload: dict[str, Any]) -> dict[str, Any]:
    """Determine BUY_CE / BUY_PE / HOLD from expected direction, smoothed resistance, and selected quant/ML strategies."""
    cfg = payload.get("config") or {}
    symbol = str(cfg.get("symbol") or "^NSEI").upper().strip()
    source = str(cfg.get("data_source") or "sample")
    option_type_pref = str(cfg.get("option_type") or "AUTO").upper().strip()
    strategy_mode = str(cfg.get("strategy_mode") or "AUTO_SWITCH_CE_PE").upper().strip()
    raw_auto_profile = str(cfg.get("auto_switch_profile") or cfg.get("autoSwitchProfile") or "NEUTRAL").upper().strip()
    auto_switch_profile = raw_auto_profile if raw_auto_profile in AUTO_SWITCH_PROFILES else "NEUTRAL"
    # Profile multipliers ONLY apply when strategy_mode == AUTO_SWITCH_CE_PE
    profile_active = strategy_mode == "AUTO_SWITCH_CE_PE"
    prof = AUTO_SWITCH_PROFILES[auto_switch_profile] if profile_active else AUTO_SWITCH_PROFILES["NEUTRAL"]

    strike_mode = str(cfg.get("strike_mode") or "ATM").upper().strip()
    res_buf_pct = float(cfg.get("resistance_buffer_pct", 0.35)) * float(prof["res_buf_mult"])
    base_min_score = int(cfg.get("min_signal_score", 1))
    min_score = max(int(prof["min_score_floor"]), min(4, base_min_score + int(prof["min_score_delta"])))
    use_dynamic = bool(cfg.get("use_dynamic_thresholds", True))
    use_news_filter = bool(cfg.get("use_news_filter", False))
    use_regime_filter = bool(cfg.get("use_regime_filter", False)) or strategy_mode == "REGIME_ADAPTIVE"
    use_meta_labeling = bool(cfg.get("use_meta_labeling", False))
    raw_meta_min_prob = float(cfg.get("meta_min_prob", 0.55) or 0.55)
    meta_min_prob = max(0.35, min(0.90, raw_meta_min_prob + float(prof["meta_prob_shift"])))
    use_triple_barrier = bool(cfg.get("use_triple_barrier", False))
    tb_horizon_bars = int(cfg.get("tb_horizon_bars", 10) or 10)
    use_vol_sizing = bool(cfg.get("use_vol_sizing", False))
    use_self_learning = bool(cfg.get("use_self_learning", False))
    learning_state = payload.get("learning_state") if isinstance(payload.get("learning_state"), dict) else None
    risk_per_trade_pct = max(0.25, min(10.0, float(cfg.get("risk_per_trade_pct", 1.0) or 1.0) * float(prof["risk_mult"])))
    base_lots = int(cfg.get("lots", 1) or 1)
    base_sl_pct = max(2.0, min(95.0, float(cfg.get("stop_loss_pct", 25.0) or 25.0) * float(prof["sl_mult"])))
    base_tgt_pct = max(5.0, min(500.0, float(cfg.get("target_pct", 45.0) or 45.0) * float(prof["tgt_mult"])))
    account_equity = float(payload.get("account_equity") or cfg.get("account_equity") or 100000.0)
    cfg_bo_pts = float(cfg.get("breakout_buffer_pts", 15.0) or 15.0)
    cfg_rej_pts = float(cfg.get("rejection_drop_pts", 25.0) or 25.0)
    cfg_band_pts = float(cfg.get("resistance_test_band_pts", 20.0) or 20.0)
    prev_smoothed_raw = cfg.get("smoothed_resistance")
    tested_res_prev = bool(cfg.get("tested_resistance", False))
    seed_spot = payload.get("override_spot")
    live_spot_raw = payload.get("live_spot")
    broker_creds = payload.get("broker_credentials")

    raw_sel_exp_cfg = str(cfg.get("selected_expiry") or "").strip()
    snap = (
        _stdlib_market_snapshot(symbol, seed_spot=seed_spot)
        if seed_spot
        else _full_market_snapshot(symbol, source=source, broker_creds=broker_creds, selected_expiry=raw_sel_exp_cfg)
    )
    if live_spot_raw is not None:
        try:
            live_spot_f = float(live_spot_raw)
            if live_spot_f > 0 and math.isfinite(live_spot_f):
                snap = dict(snap)
                snap["spot"] = round(live_spot_f, 2)
                pc = float(snap.get("prev_close") or 0.0)
                if pc > 0:
                    snap["change_pct"] = round(((live_spot_f - pc) / pc) * 100.0, 2)
        except (TypeError, ValueError):
            pass

    spot = float(snap["spot"])
    prev_close = float(snap["prev_close"])
    chg_pct = float(snap["change_pct"])
    atr = float(snap.get("atr_14") or spot * 0.009)
    ema20 = float(snap.get("ema_20") or spot)
    ema50 = float(snap.get("ema_50") or spot)
    trend_score = int(snap["trend_score"])
    rsi = float(snap["rsi_14"])
    iv = float(snap.get("iv", 0.16))
    next_res = snap.get("next_resistance") or {"price": round(spot * 1.008, 2), "distance_pct": 0.8}
    next_sup = snap.get("next_support") or {"price": round(spot * 0.992, 2), "distance_pct": -0.8}
    raw_res_price = float(next_res["price"])
    sup_price = float(next_sup["price"])

    # Smoothed resistance tracking (0.7 * fresh + 0.3 * prior, reset if symbol/spot shifted >15%)
    smoothed_res = raw_res_price
    if prev_smoothed_raw is not None:
        try:
            prev_res = float(prev_smoothed_raw)
            if prev_res > 0 and abs(prev_res - raw_res_price) / max(raw_res_price, 1.0) <= 0.15:
                smoothed_res = round(0.7 * raw_res_price + 0.3 * prev_res, 2)
        except (TypeError, ValueError):
            smoothed_res = raw_res_price

    signal_tf = str(snap.get("signal_timeframe") or "1d")
    intraday = snap.get("intraday") or {}
    macro_atr = float(snap.get("daily_atr_14") or (atr * math.sqrt(75.0) if signal_tf == "5m" else atr))

    if use_dynamic:
        if signal_tf == "5m":
            bo_buf_pts, rej_drop_pts, test_band_pts = estimate_intraday_thresholds_from_atr(
                spot, atr, cfg_bo_pts, cfg_rej_pts, cfg_band_pts
            )
        else:
            bo_buf_pts, rej_drop_pts, test_band_pts = estimate_dynamic_thresholds_from_atr(
                spot, atr, cfg_bo_pts, cfg_rej_pts, cfg_band_pts
            )
    else:
        bo_buf_pts, rej_drop_pts, test_band_pts = round(cfg_bo_pts, 2), round(cfg_rej_pts, 2), round(cfg_band_pts, 2)

    atr_buf_mult = float(prof["atr_buf_mult"])
    if atr_buf_mult != 1.0:
        bo_buf_pts = round(max(0.5, bo_buf_pts * atr_buf_mult), 2)
        rej_drop_pts = round(max(1.0, rej_drop_pts * atr_buf_mult), 2)
        test_band_pts = round(max(0.5, test_band_pts * atr_buf_mult), 2)

    res_dist_pct = ((smoothed_res - spot) / max(spot, 1e-6)) * 100.0
    sup_dist_pct = ((spot - sup_price) / max(spot, 1e-6)) * 100.0

    # Latch resistance test when underlying spot OR recent 30m 5m highs enter the test band
    recent_high_6 = float(intraday.get("recent_high_6") or 0.0) if intraday else 0.0
    tested_resistance = (
        tested_res_prev
        or (spot >= (smoothed_res - test_band_pts))
        or (recent_high_6 > 0 and recent_high_6 >= (smoothed_res - test_band_pts))
    )

    # Expected direction classification (matching option_trader_v1.py semantics)
    slope_thresh = float(prof["slope_thresh"])
    if (chg_pct >= slope_thresh and trend_score >= min_score) or trend_score >= max(2, min_score):
        direction = "BULLISH"
    elif (chg_pct <= -slope_thresh and trend_score <= -min_score) or trend_score <= -max(2, min_score):
        direction = "BEARISH"
    else:
        direction = "FLAT"

    # Strategy 1: Market Regime Classifier (keep daily macro ATR for volatility shock scaling)
    regime_state = classify_market_regime(
        spot=spot,
        prev_close=prev_close,
        chg_pct=chg_pct,
        atr=macro_atr,
        rsi=rsi,
        ema20=ema20,
        ema50=ema50,
        trend_score=trend_score,
        iv=iv,
        symbol=symbol,
        enabled=use_regime_filter,
    )

    near_resistance = abs(res_dist_pct) <= res_buf_pct or spot >= (smoothed_res - test_band_pts)
    near_support = abs(sup_dist_pct) <= res_buf_pct

    # Spot-anchored breakout / rejection triggers (fixes PE-vs-CE resistance mismatch from v1)
    breakout_triggered = spot >= (smoothed_res + bo_buf_pts)
    max_rej_dist = max(rej_drop_pts * 3.5, atr * 2.5)
    rejection_triggered = (
        tested_resistance
        and spot <= (smoothed_res - rej_drop_pts)
        and (smoothed_res - spot) <= max_rej_dist
    )

    # Intraday 5m Opening Range Breakout (15m ORB), Failed-Breakout Reversals, Pullbacks & VWAP/TWAP triggers
    orb_breakout_ce = False
    orb_breakdown_pe = False
    failed_breakout_pe = False
    failed_breakdown_ce = False
    failed_bo_armed_lvl = None
    vwap_reclaim_ce = False
    vwap_reject_pe = False
    pullback_pe = False
    pullback_ce = False
    bear_trend_day = False
    bull_trend_day = False
    intraday_fade_pe = False
    intraday_reclaim_ce = False
    sharp_top_rejection_pe = False
    recent_peak = 0.0
    recent_trough = 0.0
    last_open = spot
    ema_9 = ema20
    orb_high = 0.0
    orb_low = 0.0
    vwap_val = 0.0
    tf_tag = ""
    if signal_tf == "5m" and intraday:
        vwap_val = float(intraday.get("vwap") or 0.0)
        prev_vwap = float(intraday.get("prev_vwap") or vwap_val)
        prev_bar_close = float(intraday.get("prev_bar_close") or spot)
        recent_above_vwap_2 = bool(intraday.get("recent_above_vwap_2", prev_bar_close >= prev_vwap))
        recent_below_vwap_2 = bool(intraday.get("recent_below_vwap_2", prev_bar_close <= prev_vwap))
        last_open = float(intraday.get("last_open") or spot)
        ema_9 = float(intraday.get("ema_9") or ema20)
        orb_high = float(intraday.get("orb_high") or 0.0)
        orb_low = float(intraday.get("orb_low") or 0.0)
        post_orb_high = float(intraday.get("post_orb_high") or 0.0)
        post_orb_low = float(intraday.get("post_orb_low") or 0.0)
        recent_high_3 = float(intraday.get("recent_high_3") or spot)
        recent_low_3 = float(intraday.get("recent_low_3") or spot)
        recent_low_6 = float(intraday.get("recent_low_6") or 0.0)
        recent_peak = max((v for v in (post_orb_high, recent_high_6, recent_high_3) if v > 0), default=0.0)
        recent_trough = min((v for v in (post_orb_low, recent_low_6, recent_low_3) if v > 0), default=0.0)
        orb_ready = bool(intraday.get("orb_ready"))
        vwap_lbl = str(intraday.get("vwap_mode") or "VWAP")

        peak_drop = (recent_peak - spot) if recent_peak > 0 else 0.0
        trough_bounce = (spot - recent_trough) if recent_trough > 0 else 0.0
        sharp_top_rejection_pe = bool(
            (tested_resistance or (orb_high > 0 and recent_peak >= orb_high))
            and peak_drop >= max(25.0, rej_drop_pts * 1.5, atr * 1.5)
            and ema_9 > 0
            and spot < ema_9
            and spot < last_open
            and 28.0 <= rsi <= 62.0
        )

        bear_trend_day = bool(
            orb_ready
            and orb_low > 0
            and spot < orb_low
            and (vwap_val <= 0 or spot < vwap_val)
        )
        bull_trend_day = bool(
            orb_ready
            and orb_high > 0
            and spot > orb_high
            and (vwap_val <= 0 or spot > vwap_val)
        )

        # Gap-up fade / gap-down reclaim continuations: capture sustained intraday trends even while spot hasn't crossed prev_close yet
        fade_move_thresh = max(25.0, atr * 1.6)
        intraday_fade_pe = bool(
            ema_9 > 0
            and ema20 > 0
            and ema_9 < ema20
            and spot < ema_9
            and (vwap_val <= 0 or spot < vwap_val)
            and peak_drop >= fade_move_thresh
        )
        intraday_reclaim_ce = bool(
            ema_9 > 0
            and ema20 > 0
            and ema_9 > ema20
            and spot > ema_9
            and (vwap_val <= 0 or spot > vwap_val)
            and trough_bounce >= fade_move_thresh
        )

        if orb_ready and orb_high > orb_low > 0:
            max_orb_ext = min(65.0, max(35.0, atr * 1.8))
            max_fail_ext = min(75.0, max(45.0, atr * 2.2))
            orb_breakout_ce = (
                spot >= (orb_high + bo_buf_pts)
                and (spot - orb_high) <= max_orb_ext
                and ema_9 >= ema20
                and (vwap_val <= 0 or spot >= vwap_val)
            )
            orb_breakdown_pe = (
                spot <= (orb_low - bo_buf_pts)
                and (orb_low - spot) <= max_orb_ext
                and ema_9 <= ema20
                and (vwap_val <= 0 or spot <= vwap_val)
            )
            # Failed ORB Breakout (bull trap above ORB High rolling back below ORB High)
            if post_orb_high >= (orb_high + bo_buf_pts * 0.75):
                fail_drop_lvl = round(orb_high - max(3.0, bo_buf_pts * 0.4), 2)
                failed_bo_armed_lvl = fail_drop_lvl
                failed_breakout_pe = (
                    spot <= fail_drop_lvl
                    and (orb_high - spot) <= max_fail_ext
                    and (spot < ema_9 or (post_orb_high - spot) >= rej_drop_pts * 1.2)
                    and spot < last_open
                    and 28.0 <= rsi <= 58.0
                )
            # Failed ORB Breakdown (bear trap below ORB Low reclaiming back above ORB Low)
            if post_orb_low > 0 and post_orb_low <= (orb_low - bo_buf_pts * 0.75):
                fail_reclaim_lvl = round(orb_low + max(3.0, bo_buf_pts * 0.4), 2)
                failed_breakdown_ce = (
                    spot >= fail_reclaim_lvl
                    and (spot - orb_low) <= max_fail_ext
                    and (spot > ema_9 or (spot - post_orb_low) >= rej_drop_pts * 1.2)
                    and spot > last_open
                    and 42.0 <= rsi <= 72.0
                )
        if vwap_val > 0:
            max_vwap_ext = min(22.0, max(12.0, atr * 1.1))
            vwap_reclaim_ce = (
                recent_below_vwap_2
                and spot > vwap_val
                and (spot - vwap_val) <= max_vwap_ext
                and spot < (smoothed_res - bo_buf_pts)
                and spot >= ema_9
                and (spot > last_open or spot > prev_bar_close)
                and 40.0 <= rsi <= 74.0
            )
            vwap_reject_pe = (
                recent_above_vwap_2
                and spot < vwap_val
                and (vwap_val - spot) <= max_vwap_ext
                and spot > (sup_price + bo_buf_pts)
                and spot <= ema_9
                and (spot < last_open or spot < prev_bar_close)
                and 26.0 <= rsi <= 60.0
            )

        # Trend-day & gap-fade EMA9/EMA20 pullback continuation re-entries (catches dead-cat bounce peaks & dip-buys)
        pb_touch_tol = max(4.0, atr * 0.30)
        pb_max_ext = max(25.0, atr * 1.8)
        pullback_pe = (
            (bear_trend_day or intraday_fade_pe)
            and ema_9 < ema20
            and recent_high_3 >= (ema_9 - pb_touch_tol)
            and spot < ema_9
            and (ema_9 - spot) <= pb_max_ext
            and (spot < last_open or spot < prev_bar_close)
            and 28.0 <= rsi <= 58.0
        )
        pullback_ce = (
            (bull_trend_day or intraday_reclaim_ce)
            and ema_9 > ema20
            and recent_low_3 <= (ema_9 + pb_touch_tol)
            and spot > ema_9
            and (spot - ema_9) <= pb_max_ext
            and (spot > last_open or spot > prev_bar_close)
            and 42.0 <= rsi <= 72.0
        )

        orb_txt = f" · ORB {orb_low:.0f}–{orb_high:.0f}" if orb_high > orb_low > 0 else ""
        try:
            from engine.kalman_gate import compute_kalman_5m_signal

            kalman_state = compute_kalman_5m_signal(snap.get("meta_bars"), live_spot=spot)
        except Exception:
            kalman_state = {"enabled": False, "mode": "shadow", "direction": "WAIT", "reason": "UNAVAILABLE", "z_slope": None}
        kf_txt = ""
        if kalman_state.get("z_slope") is not None:
            kf_txt = f" · KF {kalman_state['direction']} ({kalman_state['z_slope']:+.2f}σ)"
        tf_tag = f"[5m · {vwap_lbl} {vwap_val:.0f}{orb_txt}{kf_txt}] "
    else:
        kalman_state = {"enabled": True, "mode": "shadow", "direction": "WAIT", "reason": "NON_5M_TF", "z_slope": None}

    vwap_reversion_candidate = compute_vwap_reversion_candidate(
        intraday if signal_tf == "5m" else None,
        regime_state,
        spot=spot,
        atr=atr,
        rsi=rsi,
        trend_day=bear_trend_day or bull_trend_day,
    )

    # On confirmed 5m trend days, measure S/R headroom against macro levels so rolling 5m lows/highs don't block TREND_PE / TREND_CE
    eff_near_resistance = near_resistance
    eff_near_support = near_support
    eff_res_dist_pct = res_dist_pct
    eff_sup_dist_pct = sup_dist_pct
    eff_res_label = smoothed_res
    eff_sup_label = sup_price
    if bear_trend_day or intraday_fade_pe:
        macro_sup_px = float((intraday or {}).get("macro_support") or (snap.get("macro_support") or {}).get("price") or 0.0)
        if 0.0 < macro_sup_px < spot:
            eff_sup_dist_pct = round(((spot - macro_sup_px) / max(spot, 1e-6)) * 100.0, 2)
            eff_near_support = abs(eff_sup_dist_pct) <= res_buf_pct
            eff_sup_label = macro_sup_px
        else:
            eff_near_support = False
    if bull_trend_day or intraday_reclaim_ce:
        macro_res_px = float((intraday or {}).get("macro_resistance") or (snap.get("macro_resistance") or {}).get("price") or 0.0)
        if macro_res_px > spot:
            eff_res_dist_pct = round(((macro_res_px - spot) / max(spot, 1e-6)) * 100.0, 2)
            eff_near_resistance = abs(eff_res_dist_pct) <= res_buf_pct
            eff_res_label = macro_res_px
        else:
            eff_near_resistance = False

    can_buy_ce = strategy_mode in ("AUTO_SWITCH_CE_PE", "BREAKOUT_BUY_CE", "REGIME_ADAPTIVE", "ML_META_STRATEGY")
    can_buy_pe = strategy_mode in ("AUTO_SWITCH_CE_PE", "REJECTION_BUY_PE", "REGIME_ADAPTIVE", "ML_META_STRATEGY")

    recommended_action = "HOLD"
    recommended_type = None
    signal_kind = "NONE"
    breakdown_score_req = int(prof["breakdown_score_req"])
    rsi_bounce_max = float(prof["rsi_bounce_max"])
    meta_ctx = f"Dir {direction} (score {trend_score}, chg {chg_pct:+.2f}%, RSI {rsi:.1f})"
    failed_bo_txt = f" | FailedBO PE <= {failed_bo_armed_lvl:.2f}" if failed_bo_armed_lvl is not None else ""
    if strategy_mode == "BREAKOUT_BUY_CE":
        reason = (
            f"{tf_tag}Waiting for CE setup — Breakout >= {smoothed_res + bo_buf_pts:.2f} "
            f"(Res {smoothed_res:.2f} + {bo_buf_pts:.2f}) or support bounce near {sup_price:.2f} "
            f"(RSI <= {rsi_bounce_max:.0f}). {meta_ctx}."
        )
    elif strategy_mode == "REJECTION_BUY_PE":
        reason = (
            f"{tf_tag}Waiting for PE setup — Rejection <= {smoothed_res - rej_drop_pts:.2f} "
            f"after testing Res {smoothed_res:.2f} (tested={tested_resistance}){failed_bo_txt} or breakdown < {sup_price - bo_buf_pts:.2f} "
            f"(score <= {breakdown_score_req}). {meta_ctx}."
        )
    else:
        reason = (
            f"{tf_tag}Waiting for clean trigger — CE Breakout >= {smoothed_res + bo_buf_pts:.2f} | "
            f"PE Rejection <= {smoothed_res - rej_drop_pts:.2f} (tested={tested_resistance}){failed_bo_txt} | "
            f"Breakdown < {sup_price - bo_buf_pts:.2f} | Bounce ~{sup_price:.2f}. {meta_ctx}."
        )

    if can_buy_ce and direction == "BULLISH" and breakout_triggered:
        recommended_action = "BUY_CE"
        recommended_type = "CE"
        signal_kind = "BREAKOUT"
        reason = f"{tf_tag}Resistance BREAKOUT: spot {spot:.2f} >= {smoothed_res + bo_buf_pts:.2f} (Res {smoothed_res:.2f} + {bo_buf_pts:.2f}, Dir {direction})."
    elif can_buy_pe and direction in ("BEARISH", "FLAT") and rejection_triggered:
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "REJECTION"
        reason = f"{tf_tag}Resistance REJECTION: spot {spot:.2f} <= {smoothed_res - rej_drop_pts:.2f} (Res {smoothed_res:.2f} - {rej_drop_pts:.2f}, tested=True)."
    elif can_buy_pe and direction == "BULLISH" and sharp_top_rejection_pe:
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "SHARP_REJECTION_PE"
        reason = (
            f"{tf_tag}Sharp Top REJECTION PE: dropped {recent_peak - spot:.1f} pts off high {recent_peak:.2f} "
            f"below EMA9 {ema_9:.2f} on bearish 5m bar (spot {spot:.2f}, RSI {rsi:.1f})."
        )
    elif can_buy_ce and orb_breakout_ce:
        recommended_action = "BUY_CE"
        recommended_type = "CE"
        signal_kind = "ORB_BREAKOUT_CE"
        reason = f"{tf_tag}15m ORB BREAKOUT CE: spot {spot:.2f} >= ORB High {float(intraday.get('orb_high') or 0):.2f} + {bo_buf_pts:.2f} (EMA9>=EMA20, above {intraday.get('vwap_mode', 'VWAP')})."
    elif can_buy_pe and orb_breakdown_pe:
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "ORB_BREAKDOWN_PE"
        reason = f"{tf_tag}15m ORB BREAKDOWN PE: spot {spot:.2f} <= ORB Low {float(intraday.get('orb_low') or 0):.2f} - {bo_buf_pts:.2f} (EMA9<=EMA20, below {intraday.get('vwap_mode', 'VWAP')})."
    elif can_buy_pe and failed_breakout_pe:
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "FAILED_BREAKOUT_PE"
        reason = f"{tf_tag}Failed ORB Breakout PE: spiked to {float(intraday.get('post_orb_high') or 0):.2f}, failed back below ORB High {float(intraday.get('orb_high') or 0):.2f} & EMA9 (spot {spot:.2f}, RSI {rsi:.1f})."
    elif can_buy_ce and failed_breakdown_ce:
        recommended_action = "BUY_CE"
        recommended_type = "CE"
        signal_kind = "FAILED_BREAKDOWN_CE"
        reason = f"{tf_tag}Failed ORB Breakdown CE: dipped to {float(intraday.get('post_orb_low') or 0):.2f}, reclaimed above ORB Low {float(intraday.get('orb_low') or 0):.2f} & EMA9 (spot {spot:.2f}, RSI {rsi:.1f})."
    elif can_buy_ce and vwap_reclaim_ce:
        recommended_action = "BUY_CE"
        recommended_type = "CE"
        signal_kind = "VWAP_RECLAIM_CE"
        reason = f"{tf_tag}Intraday {intraday.get('vwap_mode', 'VWAP')} RECLAIM CE: reclaimed {float(intraday.get('vwap') or 0):.2f} with bullish candle (RSI {rsi:.1f})."
    elif can_buy_pe and vwap_reject_pe:
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "VWAP_REJECT_PE"
        reason = f"{tf_tag}Intraday {intraday.get('vwap_mode', 'VWAP')} REJECT PE: slipped below {float(intraday.get('vwap') or 0):.2f} with bearish candle (RSI {rsi:.1f})."
    elif can_buy_pe and pullback_pe:
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "PULLBACK_PE"
        reason = f"{tf_tag}Bear-Trend Pullback PE: bounced near EMA9 {ema_9:.2f} (3-bar high {float(intraday.get('recent_high_3') or spot):.2f}) and rejected below EMA9 (spot {spot:.2f}, RSI {rsi:.1f})."
    elif can_buy_ce and pullback_ce:
        recommended_action = "BUY_CE"
        recommended_type = "CE"
        signal_kind = "PULLBACK_CE"
        reason = f"{tf_tag}Bull-Trend Pullback CE: dipped near EMA9 {ema_9:.2f} (3-bar low {float(intraday.get('recent_low_3') or spot):.2f}) and resumed above EMA9 (spot {spot:.2f}, RSI {rsi:.1f})."
    elif can_buy_ce and direction == "BULLISH" and not eff_near_resistance and (spot >= prev_close or intraday_reclaim_ce) and (signal_tf != "5m" or (rsi <= 74.0 and (spot - ema_9) <= max(35.0, atr * 2.5))):
        recommended_action = "BUY_CE"
        recommended_type = "CE"
        signal_kind = "TREND_CE"
        fade_note = " (gap-down reclaim)" if (intraday_reclaim_ce and spot < prev_close) else ""
        reason = f"{tf_tag}Bullish direction{fade_note} ({chg_pct:+.2f}%, score {trend_score}) with {eff_res_dist_pct:.2f}% headroom to Res {eff_res_label:.2f}."
    elif can_buy_pe and direction == "BEARISH" and not eff_near_support and (spot < prev_close or intraday_fade_pe) and (signal_tf != "5m" or (rsi >= 26.0 and (ema_9 - spot) <= max(35.0, atr * 2.5))):
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "TREND_PE"
        fade_note = " (gap-up fade)" if (intraday_fade_pe and spot >= prev_close) else ""
        reason = f"{tf_tag}Bearish direction{fade_note} ({chg_pct:+.2f}%, score {trend_score}) with {eff_sup_dist_pct:.2f}% room to Sup {eff_sup_label:.2f}."
    elif can_buy_pe and spot < sup_price - bo_buf_pts and trend_score <= breakdown_score_req:
        recommended_action = "BUY_PE"
        recommended_type = "PE"
        signal_kind = "BREAKDOWN"
        reason = f"{tf_tag}Support BREAKDOWN: spot {spot:.2f} < {sup_price - bo_buf_pts:.2f} (RSI {rsi:.1f})."
    elif can_buy_ce and near_support and chg_pct >= -0.05 and rsi <= rsi_bounce_max and not intraday_fade_pe:
        recommended_action = "BUY_CE"
        recommended_type = "CE"
        signal_kind = "SUPPORT_BOUNCE"
        reason = f"{tf_tag}Support bounce near {sup_price:.2f} (RSI {rsi:.1f})."

    # Intraday session-high/low exhaustion guard: never chase CE on a sharp pullback off the recent high (or PE off the low)
    if signal_tf == "5m" and intraday and recommended_type == "CE" and recent_peak > 0:
        drop_from_peak = recent_peak - spot
        if (
            signal_kind not in ("FAILED_BREAKDOWN_CE", "SUPPORT_BOUNCE")
            and drop_from_peak >= max(22.0, atr * 1.3)
            and (spot < ema_9 or spot < last_open)
        ):
            recommended_action = "HOLD"
            recommended_type = None
            signal_kind = "EXHAUSTION_GUARD"
            reason = (
                f"{tf_tag}Blocked CE pullback/exhaustion: spot {spot:.2f} is {drop_from_peak:.1f} pts "
                f"below recent high {recent_peak:.2f} without reclaiming EMA9 {ema_9:.2f}."
            )
    elif signal_tf == "5m" and intraday and recommended_type == "PE" and recent_trough > 0:
        bounce_from_trough = spot - recent_trough
        if (
            signal_kind not in ("FAILED_BREAKOUT_PE", "REJECTION", "SHARP_REJECTION_PE")
            and bounce_from_trough >= max(22.0, atr * 1.3)
            and (spot > ema_9 or spot > last_open)
        ):
            recommended_action = "HOLD"
            recommended_type = None
            signal_kind = "EXHAUSTION_GUARD"
            reason = (
                f"{tf_tag}Blocked PE bounce/exhaustion: spot {spot:.2f} is {bounce_from_trough:.1f} pts "
                f"above recent low {recent_trough:.2f} without breaking below EMA9 {ema_9:.2f}."
            )

    # Tested session floor/ceiling & extreme-PCR guard: never short PE right into a double-bottom floor (or buy CE into a double-top) without a clean break
    if signal_tf == "5m" and intraday and recommended_type in ("PE", "CE"):
        pcr_val = float(snap.get("pcr_overall", 1.0) or 1.0)
        zone_pts = max(15.0, atr * 1.1)
        if recommended_type == "PE" and sup_price > 0 and signal_kind not in ("BREAKDOWN",):
            dist_to_floor = spot - sup_price
            at_tested_floor = spot >= (sup_price - bo_buf_pts) and dist_to_floor <= zone_pts
            oversold_without_break = pcr_val <= 0.70 and spot >= (sup_price - bo_buf_pts)
            if at_tested_floor or oversold_without_break:
                recommended_action = "HOLD"
                recommended_type = None
                signal_kind = "FLOOR_GUARD"
                why = f"PCR {pcr_val:.2f} <= 0.70 (oversold)" if oversold_without_break and not at_tested_floor else f"{dist_to_floor:+.1f} pts from floor {sup_price:.2f} (PCR {pcr_val:.2f})"
                reason = (
                    f"{tf_tag}Blocked PE at tested session floor ({why}) — "
                    f"wait for clean breakdown < {sup_price - bo_buf_pts:.2f} or pullback bounce."
                )
        elif recommended_type == "CE" and smoothed_res > 0 and signal_kind not in ("BREAKOUT",):
            dist_to_ceil = smoothed_res - spot
            at_tested_ceil = spot <= (smoothed_res + bo_buf_pts) and dist_to_ceil <= zone_pts
            overbought_without_break = pcr_val >= 1.40 and spot <= (smoothed_res + bo_buf_pts)
            if at_tested_ceil or overbought_without_break:
                recommended_action = "HOLD"
                recommended_type = None
                signal_kind = "CEILING_GUARD"
                why = f"PCR {pcr_val:.2f} >= 1.40 (overbought)" if overbought_without_break and not at_tested_ceil else f"{dist_to_ceil:+.1f} pts from ceiling {smoothed_res:.2f} (PCR {pcr_val:.2f})"
                reason = (
                    f"{tf_tag}Blocked CE at tested session ceiling ({why}) — "
                    f"wait for clean breakout > {smoothed_res + bo_buf_pts:.2f} or pullback dip."
                )

    # Dead-cat bounce / counter-trend trap guard on confirmed 5m trend days (ORB + TWAP + Kalman)
    if (
        recommended_type == "CE"
        and bear_trend_day
        and kalman_state.get("direction") == "DOWN"
        and signal_kind not in ("BREAKOUT", "ORB_BREAKOUT_CE", "VWAP_RECLAIM_CE", "FAILED_BREAKDOWN_CE")
    ):
        recommended_action = "HOLD"
        recommended_type = None
        signal_kind = "TREND_DAY_GUARD"
        reason = (
            f"{tf_tag}Blocked counter-trend CE during bear trend day "
            f"(below ORB Low {orb_low:.0f} & {intraday.get('vwap_mode', 'TWAP')} {vwap_val:.0f}, KF DOWN)."
        )
    elif (
        recommended_type == "PE"
        and bull_trend_day
        and kalman_state.get("direction") == "UP"
        and signal_kind not in ("BREAKDOWN", "ORB_BREAKDOWN_PE", "VWAP_REJECT_PE", "FAILED_BREAKOUT_PE", "SHARP_REJECTION_PE")
    ):
        recommended_action = "HOLD"
        recommended_type = None
        signal_kind = "TREND_DAY_GUARD"
        reason = (
            f"{tf_tag}Blocked counter-trend PE during bull trend day "
            f"(above ORB High {orb_high:.0f} & {intraday.get('vwap_mode', 'TWAP')} {vwap_val:.0f}, KF UP)."
        )

    if profile_active:
        reason = f"[{auto_switch_profile}] {reason}"

    # Strategy 1 Gate: Regime Filter routing
    if recommended_type and use_regime_filter:
        allow_counter_fade = (intraday_fade_pe if recommended_type == "PE" else intraday_reclaim_ce)
        reg_ok, reg_msg = _check_regime_gate(regime_state, recommended_type, signal_kind, allow_counter_fade=allow_counter_fade)
        regime_state["allowed"] = reg_ok
        if not reg_ok:
            reason = f"{tf_tag}{reg_msg}"
            recommended_action = "HOLD"
            recommended_type = None
            signal_kind = "REGIME_BLOCKED"

    # Entry-price quality check (gives REGIME_ADAPTIVE real pullback & range-edge timing instead of mid-range/chased entries)
    range_span = max(1.0, smoothed_res - sup_price)
    range_pos = round(max(0.0, min(1.0, (spot - sup_price) / range_span)), 2)
    spot_vs_ema20_atr = round((spot - ema20) / max(atr, 1.0), 2)
    extended_atr_mult = 1.6 if signal_tf == "5m" else 0.75
    reg_name = regime_state.get("state", "RANGE_BOUND")
    if reg_name == "TRENDING_BULL":
        ideal_entry_spot = round(max(sup_price, min(spot, ema20 + 0.15 * atr)), 2)
        entry_quality = "EXTENDED" if spot_vs_ema20_atr > extended_atr_mult else ("OPTIMAL" if -0.35 <= spot_vs_ema20_atr <= 0.45 else "ACCEPTABLE")
        ep_note = f"Ideal CE pullback zone ≈ {ideal_entry_spot:.2f} (spot {spot_vs_ema20_atr:+.2f}×ATR vs EMA20)"
    elif reg_name == "TRENDING_BEAR":
        ideal_entry_spot = round(min(smoothed_res, max(spot, ema20 - 0.15 * atr)), 2)
        entry_quality = "EXTENDED" if spot_vs_ema20_atr < -extended_atr_mult else ("OPTIMAL" if -0.45 <= spot_vs_ema20_atr <= 0.35 else "ACCEPTABLE")
        ep_note = f"Ideal PE pullback zone ≈ {ideal_entry_spot:.2f} (spot {spot_vs_ema20_atr:+.2f}×ATR vs EMA20)"
    else:
        if range_pos < 0.30:
            ideal_entry_spot = round(sup_price + 0.15 * range_span, 2)
            entry_quality = "OPTIMAL"
            ep_note = f"Near range support (pos {range_pos:.0%}, ideal CE ≈ {ideal_entry_spot:.2f})"
        elif range_pos > 0.70:
            ideal_entry_spot = round(smoothed_res - 0.15 * range_span, 2)
            entry_quality = "OPTIMAL"
            ep_note = f"Near range resistance (pos {range_pos:.0%}, ideal PE ≈ {ideal_entry_spot:.2f})"
        else:
            ideal_entry_spot = round(sup_price + 0.15 * range_span if spot <= (sup_price + smoothed_res) / 2.0 else smoothed_res - 0.15 * range_span, 2)
            entry_quality = "MID_RANGE"
            ep_note = f"Mid-range spot (pos {range_pos:.0%} between {sup_price:.0f}–{smoothed_res:.0f}); wait near edge ≈ {ideal_entry_spot:.2f}"

    if strategy_mode == "REGIME_ADAPTIVE":
        bar_open = float((intraday or {}).get("last_open") or spot)
        if reg_name == "RANGE_BOUND" and recommended_type is None and signal_kind == "NONE":
            if range_pos < 0.30 and rsi <= 46.0 and not bear_trend_day and (signal_tf != "5m" or spot > bar_open):
                recommended_action = "BUY_CE"
                recommended_type = "CE"
                signal_kind = "SUPPORT_BOUNCE"
                reason = f"{tf_tag}Range-edge CE bounce at {spot:.2f} (pos {range_pos:.0%}, RSI {rsi:.1f}, target {smoothed_res:.2f})."
            elif range_pos > 0.70 and rsi >= 54.0 and not bull_trend_day and (signal_tf != "5m" or spot < bar_open):
                recommended_action = "BUY_PE"
                recommended_type = "PE"
                signal_kind = "REJECTION"
                reason = f"{tf_tag}Range-edge PE rejection at {spot:.2f} (pos {range_pos:.0%}, RSI {rsi:.1f}, target {sup_price:.2f})."
        if recommended_type and reg_name == "RANGE_BOUND" and entry_quality == "MID_RANGE" and signal_kind not in ("VWAP_RECLAIM_CE", "VWAP_REJECT_PE"):
            reason = f"{tf_tag}[ENTRY_PRICE] {ep_note}."
            recommended_action = "HOLD"
            recommended_type = None
            signal_kind = "REGIME_WAIT_EDGE"
        elif (
            recommended_type
            and reg_name in ("TRENDING_BULL", "TRENDING_BEAR")
            and entry_quality == "EXTENDED"
            and signal_kind not in ("BREAKOUT", "BREAKDOWN", "ORB_BREAKOUT_CE", "ORB_BREAKDOWN_PE", "PULLBACK_PE", "PULLBACK_CE", "FAILED_BREAKOUT_PE", "FAILED_BREAKDOWN_CE")
        ):
            reason = f"{tf_tag}[ENTRY_PRICE] Avoiding chased entry — {ep_note}."
            recommended_action = "HOLD"
            recommended_type = None
            signal_kind = "REGIME_WAIT_PULLBACK"

    entry_price_plan = {
        "quality": entry_quality,
        "ideal_entry_spot": ideal_entry_spot,
        "spot_vs_ema20_atr": spot_vs_ema20_atr,
        "range_pos": range_pos,
        "note": ep_note,
    }

    # Strategy 3: Triple-Barrier Targets (use macro daily ATR for session-scale projection)
    tb_plan = compute_triple_barrier_plan(
        spot=spot,
        atr=macro_atr,
        stop_loss_pct=base_sl_pct,
        target_pct=base_tgt_pct,
        horizon_bars=tb_horizon_bars,
        target_side=recommended_type,
        enabled=use_triple_barrier,
        resistance_price=smoothed_res,
        support_price=sup_price,
    )

    # Strategy 2: ML Meta-Labeling Filter (layered on top of primary signal + triple-barrier labels)
    meta_label = score_meta_label(
        snap=snap,
        target_side=recommended_type,
        signal_kind=signal_kind,
        regime=regime_state,
        tb_plan=tb_plan,
        min_prob=meta_min_prob,
        enabled=use_meta_labeling,
        use_triple_barrier=use_triple_barrier,
    )
    # Self-Learning Integration (Approaches 1, 2, 3)
    self_learning_info: dict[str, Any] = {
        "enabled": bool(use_self_learning),
        "has_state": bool(learning_state),
        "champion_auc": None,
        "champion_prob": None,
        "champion_updated_at": None,
        "trade_feedback_prob": None,
        "adaptive_min_prob": round(meta_min_prob, 3),
        "bandit_weight": 1.0,
        "bandit_status": "OFF" if not use_self_learning else "NO_DATA",
        "bandit_trades": 0,
        "bandit_win_rate_pct": None,
        "note": "Disabled" if not use_self_learning else "No learned state yet — click Retrain Now.",
    }
    if use_self_learning and learning_state:
        from engine.self_learner import lookup_regime_strategy_weight, predict_trade_feedback_prob

        champ = learning_state.get("champion") if isinstance(learning_state.get("champion"), dict) else None
        if champ:
            self_learning_info["champion_auc"] = champ.get("roc_auc")
            self_learning_info["champion_updated_at"] = champ.get("trained_at")
            if champ.get("live_prob_up") is not None:
                p_up = float(champ["live_prob_up"])
                champ_side = recommended_type or ("CE" if chg_pct >= 0 else "PE")
                self_learning_info["champion_prob"] = round(p_up if champ_side == "CE" else (1.0 - p_up), 4)

        entry_ctx = {
            "trend_score": trend_score,
            "change_pct": chg_pct,
            "rsi_14": rsi,
            "pcr_overall": snap.get("pcr_overall", 1.0),
            "atr_pct": regime_state["atr_pct"],
            "res_dist_pct": res_dist_pct,
            "sup_dist_pct": sup_dist_pct,
            "regime_state": regime_state["state"],
            "signal_kind": signal_kind,
        }
        tmodel = learning_state.get("trade_model") if isinstance(learning_state.get("trade_model"), dict) else None
        fb_side = recommended_type or ("CE" if chg_pct >= 0 else "PE")
        fb_prob = predict_trade_feedback_prob(tmodel, entry_ctx, fb_side)
        self_learning_info["trade_feedback_prob"] = fb_prob
        if tmodel and tmodel.get("recommended_min_prob") is not None:
            self_learning_info["adaptive_min_prob"] = round(max(meta_min_prob, float(tmodel["recommended_min_prob"])), 3)

        # Blend Champion + Trade-Feedback probabilities into meta_label score
        blend_parts = [(0.50, float(meta_label["win_prob"]))]
        if self_learning_info["champion_prob"] is not None:
            blend_parts.append((0.25, float(self_learning_info["champion_prob"])))
        if fb_prob is not None:
            blend_parts.append((0.25, float(fb_prob)))
        w_sum = sum(wt for wt, _ in blend_parts)
        blended_prob = sum(wt * pr for wt, pr in blend_parts) / max(w_sum, 1e-6)
        meta_label["win_prob"] = round(max(0.05, min(0.95, blended_prob)), 4)
        meta_label["min_prob"] = self_learning_info["adaptive_min_prob"]
        meta_label["passed"] = True if not use_meta_labeling else (meta_label["win_prob"] >= meta_label["min_prob"])

        # Regime-aware contextual bandit check (Approach 3)
        bandit = lookup_regime_strategy_weight(learning_state, regime_state["state"], signal_kind)
        self_learning_info["bandit_weight"] = float(bandit.get("weight", 1.0))
        self_learning_info["bandit_status"] = str(bandit.get("status", "WARMING_UP"))
        self_learning_info["bandit_trades"] = int(bandit.get("trades", 0))
        self_learning_info["bandit_win_rate_pct"] = bandit.get("win_rate_pct")
        self_learning_info["note"] = (
            f"Bandit {self_learning_info['bandit_status']} ({self_learning_info['bandit_weight']:.2f}×) · "
            f"Champ AUC {self_learning_info['champion_auc'] if self_learning_info['champion_auc'] is not None else '—'}"
        )

        if recommended_type and self_learning_info["bandit_status"] == "PAUSED":
            reason = (
                f"{tf_tag}Auto-paused {signal_kind} in {regime_state['state']} by Self-Learning Drift Guard "
                f"({self_learning_info['bandit_trades']} trades, WR {self_learning_info['bandit_win_rate_pct']}%)."
            )
            recommended_action = "HOLD"
            recommended_type = None
            signal_kind = "DRIFT_PAUSED"

    if recommended_type and use_meta_labeling and not meta_label["passed"]:
        reason = f"{tf_tag}Filtered {recommended_type} ({signal_kind}) by Meta-Labeling: {meta_label['win_prob'] * 100:.1f}% < {meta_label['min_prob'] * 100:.0f}% ({meta_label['model']})."
        recommended_action = "HOLD"
        recommended_type = None
        signal_kind = "META_FILTERED"

    # Optional News Sentiment Gate (pairs with Triple-Barrier to block event shocks)
    news_gate = {"signal": "DISABLED", "score": 0.0, "count": 0, "is_spike": False}
    if recommended_type:
        news_ok, news_gate = _check_news_gate(symbol, recommended_type, use_news_filter)
        if not news_ok:
            reason = f"{tf_tag}Blocked {recommended_type} by News Gate ({news_gate['signal']}, score {news_gate['score']:+.2f}, spike={news_gate['is_spike']})."
            recommended_action = "HOLD"
            recommended_type = None
            signal_kind = "NEWS_BLOCKED"

    # Honor explicit CE/PE option_type filter if user restricted it
    allowed_by_selection = True
    if option_type_pref in ("CE", "PE") and recommended_type and recommended_type != option_type_pref:
        allowed_by_selection = False
        reason = f"Signal favors {recommended_type} ({signal_kind}), skipped because option type is restricted to {option_type_pref}."
        recommended_action = "HOLD"
        recommended_type = None

    final_opt_type = option_type_pref if option_type_pref in ("CE", "PE") else (recommended_type or ("CE" if chg_pct >= 0 else "PE"))
    strike_step = infer_strike_step(spot, symbol)

    raw_sel_strike = cfg.get("selected_strike")
    strike = None
    if raw_sel_strike is not None and str(raw_sel_strike).strip() != "":
        try:
            cand = float(raw_sel_strike)
            if cand > 0:
                strike = round(cand, 2)
        except (TypeError, ValueError):
            strike = None
    if strike is None:
        strike = select_strike(spot, strike_step, final_opt_type, strike_mode)

    default_expiry, default_dte = next_weekly_expiry(symbol)
    live_expiries: list[dict[str, Any]] = list(snap.get("live_expiries") or [])
    if live_expiries:
        default_expiry = live_expiries[0]["date"]
        default_dte = live_expiries[0]["dte"]
    elif source == "5paisa" and broker_creds:
        try:
            _fp_client = _build_user_5paisa_client(broker_creds)
            live_expiries = get_live_expiries_5paisa(_fp_client, symbol)
            if live_expiries:
                default_expiry = live_expiries[0]["date"]
                default_dte = live_expiries[0]["dte"]
        except Exception:
            live_expiries = []

    raw_sel_exp = str(cfg.get("selected_expiry") or "").strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", raw_sel_exp):
        if live_expiries:
            matched = next((e for e in live_expiries if e["date"] == raw_sel_exp), None)
            if matched:
                expiry, dte = matched["date"], matched["dte"]
            else:
                # Stale/old-Thursday saved expiry — use nearest real active 5paisa expiry
                expiry, dte = live_expiries[0]["date"], live_expiries[0]["dte"]
        else:
            expiry = raw_sel_exp
            try:
                exp_dt = datetime.strptime(expiry, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                now_ist = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
                dte = float(max(1, (exp_dt.date() - now_ist.date()).days))
            except Exception:
                dte = default_dte
    else:
        expiry, dte = default_expiry, default_dte

    macro_res_dict = snap.get("macro_resistance") or {}
    macro_sup_dict = snap.get("macro_support") or {}
    macro_res_p = float(macro_res_dict.get("price") or 0.0)
    macro_sup_p = float(macro_sup_dict.get("price") or 0.0)
    if signal_tf == "5m":
        if final_opt_type == "CE":
            room_pts = (macro_res_p - spot) if macro_res_p > spot else None
        else:
            room_pts = (spot - macro_sup_p) if (0.0 < macro_sup_p < spot) else None
    else:
        room_pts = (smoothed_res - spot) if final_opt_type == "CE" else (spot - sup_price)
        if room_pts <= 0:
            room_pts = None

    option_analysis = analyze_option_contract(
        snap=snap,
        symbol=symbol,
        source=source,
        spot=spot,
        strike=strike,
        option_type=final_opt_type,
        expiry=expiry,
        dte=dte,
        atm_iv=iv,
        target_pct=base_tgt_pct,
        signal_kind=signal_kind,
        atr=macro_atr,
        room_pts=room_pts,
        chg_pct=chg_pct,
        intraday_ctx=({**intraday, "atr_14": atr} if signal_tf == "5m" and intraday else None),
    )
    est_premium = float(option_analysis["ltp"])
    iv = float(option_analysis["iv"])

    if recommended_action in ("BUY_CE", "BUY_PE") and not option_analysis["passed"]:
        reason = f"{tf_tag}[OPTION_CHECK] {option_analysis['block_reason']} | {option_analysis['summary']}"
        recommended_action = "HOLD"
        recommended_type = None
        signal_kind = str(option_analysis["block_kind"] or "OPTION_BLOCKED")
    elif recommended_action in ("BUY_CE", "BUY_PE"):
        reason = f"{reason} | {entry_price_plan['note']} | {option_analysis['summary']}"
    elif signal_kind == "NONE" and strategy_mode in ("REGIME_ADAPTIVE", "ML_META_STRATEGY"):
        reason = f"{reason} {entry_price_plan['note']}."

    lot_size = int(cfg.get("lot_size") or infer_lot_size(symbol))

    # Option Selling Strategies (Defined-Risk, SEBI Hedge-First): CREDIT_SPREAD & IRON_CONDOR_RANGE
    recommended_spread: Optional[dict[str, Any]] = None
    if strategy_mode in ("CREDIT_SPREAD", "IRON_CONDOR_RANGE"):
        wing_w = float(cfg.get("spread_wing_width_pts", 200.0) or 200.0)
        short_d = float(cfg.get("spread_short_delta", 0.22) or 0.22)
        sp_tgt_pct = float(cfg.get("spread_profit_target_pct", 55.0) or 55.0)
        sp_sl_mult = float(cfg.get("spread_sl_credit_mult", 1.5) or 1.5)
        reg_state_str = str(regime_state.get("state") or "RANGE_BOUND")
        kf_dir = str(kalman_state.get("direction") or "WAIT")
        c_wall = option_analysis.get("call_wall_strike")
        p_wall = option_analysis.get("put_wall_strike")
        orb_width_pct = ((orb_high - orb_low) / max(spot, 1.0)) * 100.0 if (orb_high > orb_low > 0) else 0.0

        recommended_action = "HOLD"
        recommended_type = None
        signal_kind = "NONE"

        if reg_state_str == "HIGH_VOL_SHOCK":
            signal_kind = "HIGH_VOL_SHOCK_BLOCK"
            reason = f"{tf_tag}[OPTION_SELL] Blocked {strategy_mode} during HIGH_VOL_SHOCK (ATR {regime_state['atr_pct']:.2f}%, IV {iv * 100:.1f}%)."
        elif strategy_mode == "CREDIT_SPREAD":
            bear_setup = (
                reg_state_str == "TRENDING_BEAR"
                or bear_trend_day
                or (direction == "BEARISH" and spot < prev_close)
                or failed_breakout_pe
                or rejection_triggered
                or vwap_reject_pe
                or pullback_pe
            ) and kf_dir != "UP"
            bull_setup = (
                reg_state_str == "TRENDING_BULL"
                or bull_trend_day
                or (direction == "BULLISH" and spot >= prev_close)
                or failed_breakdown_ce
                or vwap_reclaim_ce
                or pullback_ce
            ) and kf_dir != "DOWN"

            if option_type_pref == "CE":
                bull_setup = False
            elif option_type_pref == "PE":
                bear_setup = False

            chosen_spread_type = None
            if bear_setup and not bull_setup:
                chosen_spread_type = "BEAR_CALL_SPREAD"
            elif bull_setup and not bear_setup:
                chosen_spread_type = "BULL_PUT_SPREAD"
            elif bear_setup and bull_setup:
                chosen_spread_type = "BEAR_CALL_SPREAD" if chg_pct < 0 else "BULL_PUT_SPREAD"

            if chosen_spread_type:
                sp_plan = build_credit_spread_plan(
                    spread_type=chosen_spread_type,
                    snap=snap,
                    symbol=symbol,
                    source=source,
                    spot=spot,
                    expiry=expiry,
                    dte=dte,
                    iv=iv,
                    strike_step=strike_step,
                    lot_size=lot_size,
                    lots=base_lots,
                    wing_width_pts=wing_w,
                    short_delta=short_d,
                    profit_target_pct=sp_tgt_pct,
                    sl_credit_mult=sp_sl_mult,
                    anchor_level=(orb_high if chosen_spread_type == "BEAR_CALL_SPREAD" else orb_low) if (orb_high > orb_low > 0) else None,
                    wall_strike=c_wall if chosen_spread_type == "BEAR_CALL_SPREAD" else p_wall,
                )
                recommended_spread = sp_plan
                if sp_plan["passed"]:
                    recommended_action = "SELL_CALL_SPREAD" if chosen_spread_type == "BEAR_CALL_SPREAD" else "SELL_PUT_SPREAD"
                    recommended_type = sp_plan["option_type"]
                    signal_kind = chosen_spread_type
                    reason = f"{tf_tag}[OPTION_SELL] {sp_plan['summary']} | TGT {sp_plan['profit_target_pct']:.0f}% credit (₹{sp_plan['target_profit_rs']:,.0f}) · SL {sp_plan['sl_credit_mult']:.1f}× credit (₹{sp_plan['sl_loss_rs']:,.0f})."
                else:
                    signal_kind = "SPREAD_CREDIT_THIN"
                    reason = f"{tf_tag}[OPTION_SELL] {sp_plan['block_reason']} | {sp_plan['summary']}"
            else:
                reason = f"{tf_tag}[OPTION_SELL] Waiting for directional/rejection confirmation for Credit Spread ({meta_ctx}, Regime {reg_state_str}, KF {kf_dir})."
        elif strategy_mode == "IRON_CONDOR_RANGE":
            is_calm_range = (
                reg_state_str == "RANGE_BOUND"
                and not bear_trend_day
                and not bull_trend_day
                and kf_dir == "WAIT"
                and (orb_width_pct <= 0.85)
            )
            if is_calm_range:
                ic_plan = build_iron_condor_plan(
                    snap=snap,
                    symbol=symbol,
                    source=source,
                    spot=spot,
                    expiry=expiry,
                    dte=dte,
                    iv=iv,
                    strike_step=strike_step,
                    lot_size=lot_size,
                    lots=base_lots,
                    wing_width_pts=wing_w,
                    short_delta=min(0.20, short_d),
                    profit_target_pct=min(55.0, sp_tgt_pct),
                    sl_credit_mult=sp_sl_mult,
                    orb_high=orb_high if orb_high > 0 else None,
                    orb_low=orb_low if orb_low > 0 else None,
                    call_wall=c_wall,
                    put_wall=p_wall,
                )
                recommended_spread = ic_plan
                if ic_plan["passed"]:
                    recommended_action = "SELL_IRON_CONDOR"
                    recommended_type = "IRON_CONDOR"
                    signal_kind = "IRON_CONDOR_RANGE"
                    reason = f"{tf_tag}[OPTION_SELL] {ic_plan['summary']} | TGT {ic_plan['profit_target_pct']:.0f}% credit (₹{ic_plan['target_profit_rs']:,.0f}) · SL {ic_plan['sl_credit_mult']:.1f}× credit (₹{ic_plan['sl_loss_rs']:,.0f})."
                else:
                    signal_kind = "SPREAD_CREDIT_THIN"
                    reason = f"{tf_tag}[OPTION_SELL] {ic_plan['block_reason']} | {ic_plan['summary']}"
            else:
                signal_kind = "IC_REGIME_WAIT"
                reason = (
                    f"{tf_tag}[OPTION_SELL] Iron Condor paused — requires RANGE_BOUND + KF WAIT + calm ORB (<=0.85%). "
                    f"Current: Regime {reg_state_str}, KF {kf_dir}, ORB width {orb_width_pct:.2f}%."
                )

    # Strategy 4: Volatility-Aware Sizing & Dynamic Stops
    sizing = compute_vol_aware_sizing(
        base_lots=base_lots,
        lot_size=lot_size,
        est_premium=est_premium,
        equity=account_equity,
        risk_per_trade_pct=risk_per_trade_pct,
        base_sl_pct=base_sl_pct,
        base_tgt_pct=base_tgt_pct,
        atr_pct=float(regime_state["atr_pct"]),
        iv=iv,
        symbol=symbol,
        regime=regime_state,
        meta_label=meta_label,
        enabled=use_vol_sizing,
        signal_tf=signal_tf,
    )
    if (
        use_self_learning
        and self_learning_info["bandit_weight"] not in (0.0, 1.0)
        and sizing.get("recommended_lots", 0) >= 1
        and not sizing.get("risk_budget_exceeded")
    ):
        scaled = max(1, min(base_lots, int(math.floor(sizing["recommended_lots"] * self_learning_info["bandit_weight"] + 0.15))))
        if scaled != sizing["recommended_lots"]:
            sizing["recommended_lots"] = scaled
            sizing["summary"] += f" · Bandit×{self_learning_info['bandit_weight']:.2f}"
    if use_vol_sizing and use_triple_barrier:
        tb_plan["sl_pct"] = sizing["effective_stop_loss_pct"]
        tb_plan["target_pct"] = sizing["effective_target_pct"]
        tb_plan["reward_risk"] = round(sizing["effective_target_pct"] / max(sizing["effective_stop_loss_pct"], 1e-6), 2)
        cap_note = f" (spot TP capped at {tb_plan['target_capped_at']})" if tb_plan.get("target_capped_at") else ""
        tb_plan["barrier_note"] = (
            f"TP +{tb_plan['target_pct']:.1f}% / SL -{tb_plan['sl_pct']:.1f}% / "
            f"Time-Stop {tb_plan['horizon_bars']} bars ({tb_plan['max_hold_minutes']}m), R:R {tb_plan['reward_risk']:.2f}{cap_note}"
        )

    protective_exit_side = None
    protective_exit_reason = ""
    if failed_breakout_pe or orb_breakdown_pe or sharp_top_rejection_pe or (rejection_triggered and direction in ("BEARISH", "FLAT")):
        protective_exit_side = "CE"
        protective_exit_reason = (
            "FAILED_BREAKOUT_PE" if failed_breakout_pe else (
                "ORB_BREAKDOWN_PE" if orb_breakdown_pe else (
                    "SHARP_REJECTION_PE" if sharp_top_rejection_pe else "REJECTION"
                )
            )
        )
    elif failed_breakdown_ce or orb_breakout_ce or (breakout_triggered and direction == "BULLISH"):
        protective_exit_side = "PE"
        protective_exit_reason = (
            "FAILED_BREAKDOWN_CE" if failed_breakdown_ce else ("ORB_BREAKOUT_CE" if orb_breakout_ce else "BREAKOUT")
        )

    contract_scrip_code = None
    try:
        sc_field = "call_scrip_code" if final_opt_type == "CE" else "put_scrip_code"
        for row in (snap.get("option_chain") or []):
            if abs(float(row.get("strike") or 0) - float(strike)) < 0.01:
                sc_raw = row.get(sc_field)
                if sc_raw:
                    contract_scrip_code = int(sc_raw)
                break
    except (TypeError, ValueError):
        contract_scrip_code = None

    return {
        "ok": True,
        "symbol": symbol,
        "spot": spot,
        "prev_close": prev_close,
        "change_pct": chg_pct,
        "direction": direction,
        "trend_score": trend_score,
        "rsi_14": rsi,
        "atr_14": round(atr, 2),
        "next_resistance": next_res,
        "smoothed_resistance": smoothed_res,
        "next_support": next_sup,
        "res_distance_pct": round(res_dist_pct, 2),
        "sup_distance_pct": round(sup_dist_pct, 2),
        "near_resistance": near_resistance,
        "near_support": near_support,
        "tested_resistance": tested_resistance,
        "breakout_buffer_pts": bo_buf_pts,
        "rejection_drop_pts": rej_drop_pts,
        "resistance_test_band_pts": test_band_pts,
        "use_dynamic_thresholds": use_dynamic,
        "resistance_breakout_invalidation": breakout_triggered,
        "protective_exit_side": protective_exit_side,
        "protective_exit_reason": protective_exit_reason,
        "recommended_spread": recommended_spread,
        "strategy_mode": strategy_mode,
        "auto_switch_profile": auto_switch_profile,
        "auto_switch_profile_active": profile_active,
        "signal_kind": signal_kind,
        "signal_timeframe": signal_tf,
        "ema_9": round(ema_9, 2),
        "ema_20": round(ema20, 2),
        "intraday": intraday or None,
        "kalman": kalman_state,
        "news_gate": news_gate,
        "regime_state": regime_state,
        "strategy_candidates": {
            "vwap_reversion": vwap_reversion_candidate,
        },
        "entry_price_plan": entry_price_plan,
        "meta_label": meta_label,
        "triple_barrier": tb_plan,
        "option_analysis": option_analysis,
        "sizing": sizing,
        "self_learning": self_learning_info,
        "pcr_overall": snap.get("pcr_overall", 1.0),
        "iv": round(iv, 4),
        "action": recommended_action,
        "selected_option_type": option_type_pref,
        "allowed_by_selection": allowed_by_selection,
        "intraday_bars": (
            (snap.get("meta_bars") or [])[-12:]
            if payload.get("include_intraday_bars") and str(snap.get("signal_timeframe") or "").lower() == "5m"
            else []
        ),
        "recommended_contract": {
            "option_type": final_opt_type,
            "strike": strike,
            "expiry": expiry,
            "dte": dte,
            "contract_symbol": make_contract_symbol(symbol, expiry, strike, final_opt_type),
            "ltp": est_premium,
            "lot_size": lot_size,
            "scrip_code": contract_scrip_code,
        },
        "reason": reason,
        "engine_mode": snap.get("engine_mode", "stdlib_sim"),
        "is_simulated": bool(snap.get("is_simulated", snap.get("engine_mode") in ("stdlib_sim", "sample_fallback"))),
        "options_is_demo": bool(snap.get("options_is_demo", False)),
        "fallback_notice": snap.get("fallback_notice") or None,
        "option_chain_error": snap.get("option_chain_error") or None,
        "note": snap.get("note", ""),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

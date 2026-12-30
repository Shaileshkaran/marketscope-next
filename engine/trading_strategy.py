"""Trading strategy."""

from __future__ import annotations

import inspect
import math
from typing import Any, Optional


def estimate_dynamic_thresholds_from_atr(
    spot: float,
    atr: float,
    fallback_bo: float = 15.0,
    fallback_rej: float = 25.0,
    fallback_band: float = 20.0,
) -> tuple[float, float, float]:
    """Scale breakout buffer, rejection drop, and resistance test band dynamically from underlying ATR."""
    if spot <= 0 or atr <= 0:
        return round(fallback_bo, 2), round(fallback_rej, 2), round(fallback_band, 2)
    bo_buf = min(max(atr * 0.10, spot * 0.0005, 0.50), max(spot * 0.005, 15.0))
    rej_drop = min(max(atr * 0.22, spot * 0.0012, 2.00), max(spot * 0.012, 35.0))
    test_band = min(max(atr * 0.18, spot * 0.0010, 0.75), max(spot * 0.008, 25.0))
    return round(bo_buf, 2), round(rej_drop, 2), round(test_band, 2)


def estimate_intraday_thresholds_from_atr(
    spot: float,
    atr_5m: float,
    fallback_bo: float = 8.0,
    fallback_rej: float = 12.0,
    fallback_band: float = 12.0,
) -> tuple[float, float, float]:
    """Scale realistic intraday breakout/rejection/test buffers from 5m ATR."""
    if spot <= 0 or atr_5m <= 0:
        return round(fallback_bo, 2), round(fallback_rej, 2), round(fallback_band, 2)
    bo_buf = min(max(atr_5m * 0.25, spot * 0.0002, 4.0), max(spot * 0.0008, 16.0))
    rej_drop = min(max(atr_5m * 0.40, spot * 0.00035, 6.0), max(spot * 0.0012, 24.0))
    test_band = min(max(atr_5m * 0.45, spot * 0.0004, 8.0), max(spot * 0.0014, 24.0))
    return round(bo_buf, 2), round(rej_drop, 2), round(test_band, 2)


def _check_news_gate(symbol: str, target_side: str, enabled: bool) -> tuple[bool, dict[str, Any]]:
    """Optional news sentiment filter inspired by option_trader_v1.py (blocks counter-news or spikes)."""
    if not enabled:
        return True, {"signal": "DISABLED", "score": 0.0, "count": 0, "is_spike": False}
    try:
        from engine.news_sentiment import analyze_news_sentiment

        res = analyze_news_sentiment(symbol=symbol, max_items=10, use_finbert=False, allow_live=True)
        if res.get("is_demo"):
            return False, {
                "signal": "UNAVAILABLE",
                "score": 0.0,
                "count": int(res.get("article_count") or 0),
                "is_spike": False,
                "error": str(res.get("source_note") or "Live news data is unavailable.")[:180],
            }
        lbl = str(res.get("label") or "Neutral").upper()
        raw_score = res.get("overall_score") if res.get("overall_score") is not None else res.get("compound_score", 0.0)
        raw_count = res.get("article_count") if res.get("article_count") is not None else res.get("total_articles", 0)
        score = float(raw_score or 0.0)
        count = int(raw_count or 0)
        is_spike = count >= 8 and abs(score) >= 0.45
        state = {"signal": lbl, "score": round(score, 3), "count": count, "is_spike": is_spike}
        if is_spike:
            return False, state
        if target_side == "CE" and "BEAR" in lbl:
            return False, state
        if target_side == "PE" and "BULL" in lbl:
            return False, state
        return True, state
    except Exception as exc:
        return False, {
            "signal": "UNAVAILABLE",
            "score": 0.0,
            "count": 0,
            "is_spike": False,
            "error": f"{type(exc).__name__}: {str(exc)[:160]}",
        }


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(40.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-40.0, x))
    return z / (1.0 + z)


def classify_market_regime(
    spot: float,
    prev_close: float,
    chg_pct: float,
    atr: float,
    rsi: float,
    ema20: float,
    ema50: float,
    trend_score: int,
    iv: float,
    symbol: str,
    enabled: bool = False,
) -> dict[str, Any]:
    """Statistical regime classifier: TRENDING_BULL, TRENDING_BEAR, RANGE_BOUND, or HIGH_VOL_SHOCK."""
    is_index = symbol.upper().startswith("^") or symbol.upper() in ("NIFTY", "NIFTY50", "BANKNIFTY", "FINNIFTY")
    atr_pct = (atr / max(spot, 1e-6)) * 100.0
    shock_atr = 1.8 if is_index else 3.2
    shock_iv = 0.30 if is_index else 0.45
    ema_spread_pct = ((ema20 - ema50) / max(spot, 1e-6)) * 100.0
    trend_strength = abs(trend_score) + (1 if abs(chg_pct) >= 0.35 else 0) + (1 if abs(ema_spread_pct) >= 0.25 else 0)

    if atr_pct >= shock_atr or iv >= shock_iv or abs(chg_pct) >= 2.2:
        state = "HIGH_VOL_SHOCK"
        allow_breakout = False
        allow_reversion = False
        summary = f"Volatility shock (ATR {atr_pct:.2f}%, IV {iv * 100:.1f}%, move {chg_pct:+.2f}%) — pause new directional entries."
    elif (trend_score >= 2 or (trend_score >= 1 and spot >= ema20 >= ema50 and chg_pct >= 0.20)) and rsi >= 48.0:
        state = "TRENDING_BULL"
        allow_breakout = True
        allow_reversion = False
        summary = f"Bullish trend regime (score {trend_score}, EMA20>=EMA50, RSI {rsi:.1f}) — favor CE breakouts & pullbacks."
    elif (trend_score <= -2 or (trend_score <= -1 and spot <= ema20 <= ema50 and chg_pct <= -0.20)) and rsi <= 52.0:
        state = "TRENDING_BEAR"
        allow_breakout = True
        allow_reversion = False
        summary = f"Bearish trend regime (score {trend_score}, EMA20<=EMA50, RSI {rsi:.1f}) — favor PE breakdowns & trend."
    else:
        state = "RANGE_BOUND"
        allow_breakout = False
        allow_reversion = True
        summary = f"Range-bound regime (score {trend_score}, ATR {atr_pct:.2f}%, RSI {rsi:.1f}) — skip breakouts, allow rejections/bounces."

    return {
        "enabled": bool(enabled),
        "state": state,
        "atr_pct": round(atr_pct, 3),
        "iv": round(iv, 4),
        "ema_spread_pct": round(ema_spread_pct, 3),
        "trend_strength": int(trend_strength),
        "allow_breakout": allow_breakout,
        "allow_reversion": allow_reversion,
        "allowed": True,
        "summary": summary,
    }


def _check_regime_gate(
    regime: dict[str, Any],
    target_side: str,
    signal_kind: str,
    allow_counter_fade: bool = False,
) -> tuple[bool, str]:
    """Enforce regime-based strategy routing when Regime Filter is enabled."""
    if not regime.get("enabled"):
        return True, ""
    state = regime.get("state", "RANGE_BOUND")
    if state == "HIGH_VOL_SHOCK":
        return False, f"Blocked {target_side} by Regime Filter (HIGH_VOL_SHOCK: ATR {regime['atr_pct']:.2f}%, IV {regime['iv'] * 100:.1f}%)."
    if state == "RANGE_BOUND" and signal_kind in ("BREAKOUT", "TREND_CE", "TREND_PE", "BREAKDOWN", "ORB_BREAKOUT_CE", "ORB_BREAKDOWN_PE"):
        return False, f"Blocked {signal_kind} by Regime Filter (RANGE_BOUND skips breakout/trend entries to avoid whipsaws)."
    if state == "TRENDING_BULL" and target_side == "PE" and not allow_counter_fade and signal_kind not in ("BREAKDOWN", "ORB_BREAKDOWN_PE", "FAILED_BREAKOUT_PE", "SHARP_REJECTION_PE"):
        return False, f"Blocked counter-trend PE ({signal_kind}) by Regime Filter (TRENDING_BULL)."
    if state == "TRENDING_BEAR" and target_side == "CE" and not allow_counter_fade and signal_kind not in ("BREAKOUT", "ORB_BREAKOUT_CE", "FAILED_BREAKDOWN_CE"):
        return False, f"Blocked counter-trend CE ({signal_kind}) by Regime Filter (TRENDING_BEAR)."
    return True, ""


def _finite_number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def compute_vwap_reversion_candidate(
    intraday: Optional[dict[str, Any]],
    regime: dict[str, Any],
    spot: float,
    atr: float,
    rsi: float,
    trend_day: bool = False,
) -> dict[str, Any]:
    """Build a shadow-only VWAP/TWAP reversion candidate from confirmed intraday context."""
    candidate: dict[str, Any] = {
        "mode": "SHADOW",
        "available": False,
        "candidate": False,
        "option_type": None,
        "entry_spot": None,
        "target_spot": None,
        "stop_spot": None,
        "risk_reward": None,
        "anchor_spot": None,
        "anchor_mode": None,
        "deviation_atr": None,
        "reason": "Requires 5m intraday data.",
    }
    if not intraday:
        return candidate

    fields = {
        "vwap": _finite_number(intraday.get("vwap")),
        "last_open": _finite_number(intraday.get("last_open")),
        "prev_bar_close": _finite_number(intraday.get("prev_bar_close")),
        "recent_high_3": _finite_number(intraday.get("recent_high_3")),
        "recent_low_3": _finite_number(intraday.get("recent_low_3")),
        "spot": _finite_number(spot),
        "atr": _finite_number(atr),
        "rsi": _finite_number(rsi),
    }
    if any(value is None for value in fields.values()):
        candidate["reason"] = "Skipped: incomplete or invalid 5m price/indicator data."
        return candidate

    values = {key: float(value) for key, value in fields.items() if value is not None}
    anchor_mode = str(intraday.get("vwap_mode") or "").upper()
    if (
        anchor_mode not in ("VWAP", "TWAP")
        or values["vwap"] <= 0
        or values["spot"] <= 0
        or values["atr"] <= 0
    ):
        candidate["reason"] = "Skipped: valid VWAP/TWAP anchor and positive ATR are required."
        return candidate

    deviation_atr = (values["spot"] - values["vwap"]) / values["atr"]
    candidate.update({
        "available": True,
        "anchor_spot": round(values["vwap"], 2),
        "anchor_mode": anchor_mode,
        "deviation_atr": round(deviation_atr, 2),
    })
    if regime.get("state") != "RANGE_BOUND" or not regime.get("allow_reversion"):
        candidate["reason"] = "Skipped: VWAP reversion is only considered in RANGE_BOUND regimes."
        return candidate
    if trend_day:
        candidate["reason"] = "Skipped: confirmed intraday trend day."
        return candidate
    if not 0.8 <= abs(deviation_atr) <= 2.5:
        candidate["reason"] = "Waiting for a 0.8–2.5 ATR stretch from the VWAP/TWAP anchor."
        return candidate

    if (
        deviation_atr >= 0.8
        and values["rsi"] >= 58.0
        and values["spot"] < values["last_open"]
        and values["spot"] < values["prev_bar_close"]
    ):
        option_type = "PE"
        stop_spot = max(
            values["recent_high_3"],
            values["last_open"],
            values["spot"] + values["atr"] * 0.4,
        ) + max(0.5, values["atr"] * 0.15)
    elif (
        deviation_atr <= -0.8
        and values["rsi"] <= 42.0
        and values["spot"] > values["last_open"]
        and values["spot"] > values["prev_bar_close"]
    ):
        option_type = "CE"
        stop_spot = min(
            values["recent_low_3"],
            values["last_open"],
            values["spot"] - values["atr"] * 0.4,
        ) - max(0.5, values["atr"] * 0.15)
    else:
        candidate["reason"] = "Waiting for an RSI extreme and a confirmed reversal candle."
        return candidate

    reward = abs(values["spot"] - values["vwap"])
    risk = abs(stop_spot - values["spot"])
    risk_reward = reward / max(risk, 1e-9)
    if risk_reward < 1.0:
        candidate["reason"] = "Skipped: reversion target offers less than 1:1 reward/risk."
        return candidate

    candidate.update({
        "candidate": True,
        "option_type": option_type,
        "entry_spot": round(values["spot"], 2),
        "target_spot": round(values["vwap"], 2),
        "stop_spot": round(stop_spot, 2),
        "risk_reward": round(risk_reward, 2),
        "reason": (
            f"{option_type} shadow candidate: {anchor_mode} stretch {deviation_atr:+.2f} ATR "
            f"with reversal confirmation; target is the {anchor_mode} anchor."
        ),
    })
    return candidate


def compute_triple_barrier_plan(
    spot: float,
    atr: float,
    stop_loss_pct: float,
    target_pct: float,
    horizon_bars: int,
    target_side: Optional[str],
    enabled: bool = False,
    resistance_price: Optional[float] = None,
    support_price: Optional[float] = None,
) -> dict[str, Any]:
    """Construct Triple-Barrier Take-Profit, Stop-Loss, and vertical Time-Expiry barriers."""
    h_bars = max(2, min(60, int(horizon_bars or 10)))
    max_hold_minutes = h_bars * 15
    sl_p = max(2.0, float(stop_loss_pct or 15.0))
    tgt_p = max(5.0, float(target_pct or 28.0))
    rr = round(tgt_p / max(sl_p, 1e-6), 2)

    # Underlying spot barrier projections: daily ATR scaled to intraday horizon (~25 fifteen-minute bars per NSE session)
    atr_move = max(spot * 0.0025, atr * math.sqrt(max(0.08, h_bars / 25.0)))
    upper_mult = max(0.55, min(1.80, (tgt_p / 28.0) * 1.00))
    lower_mult = max(0.35, min(1.30, (sl_p / 15.0) * 0.68))
    raw_up_dist = atr_move * upper_mult
    dn_dist = atr_move * lower_mult
    min_reward = dn_dist * 1.10
    target_capped_at = None

    if target_side == "PE":
        spot_tp = round(max(1.0, spot - raw_up_dist), 2)
        if support_price and support_price > 0 and (spot - min_reward) >= support_price > spot_tp:
            spot_tp = round(float(support_price), 2)
            target_capped_at = "S1"
        spot_sl = round(spot + dn_dist, 2)
    else:
        spot_tp = round(spot + raw_up_dist, 2)
        if resistance_price and resistance_price > 0 and (spot + min_reward) <= resistance_price < spot_tp:
            spot_tp = round(float(resistance_price), 2)
            target_capped_at = "R1"
        spot_sl = round(max(1.0, spot - dn_dist), 2)

    cap_note = f" (spot TP capped at {target_capped_at})" if target_capped_at else ""
    return {
        "enabled": bool(enabled),
        "horizon_bars": h_bars,
        "max_hold_minutes": max_hold_minutes,
        "sl_pct": round(sl_p, 2),
        "target_pct": round(tgt_p, 2),
        "reward_risk": rr,
        "spot_tp_barrier": spot_tp,
        "spot_sl_barrier": spot_sl,
        "target_capped_at": target_capped_at,
        "barrier_note": f"TP +{tgt_p:.1f}% / SL -{sl_p:.1f}% / Time-Stop {h_bars} bars ({max_hold_minutes}m), R:R {rr:.2f}{cap_note}",
    }


def _train_sklearn_triple_barrier_prob(
    history_bars: list[dict[str, Any]],
    target_side: str,
    sl_pct: float,
    tgt_pct: float,
    horizon_bars: int,
    use_triple_barrier: bool,
    is_intraday: bool = False,
) -> Optional[dict[str, Any]]:
    """Train a strictly chronological sklearn meta-classifier on historical OHLCV bars when available."""
    if not history_bars or len(history_bars) < 48:
        return None
    try:
        import numpy as np
        import pandas as pd
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from engine.walk_forward import purged_time_series_splits
    except Exception:
        return None

    try:
        df = pd.DataFrame(history_bars).copy()
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
        if len(df) < 48:
            return None

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        ema20 = pd.to_numeric(df.get("ema_20"), errors="coerce") if "ema_20" in df.columns else close.ewm(span=20, adjust=False).mean()
        ema50 = pd.to_numeric(df.get("ema_50"), errors="coerce") if "ema_50" in df.columns else close.ewm(span=50, adjust=False).mean()
        rsi = pd.to_numeric(df.get("rsi_14"), errors="coerce") if "rsi_14" in df.columns else pd.Series(50.0, index=df.index)

        tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14, min_periods=1).mean()

        feats = pd.DataFrame(index=df.index)
        feats["ret_1"] = close.pct_change(1).fillna(0.0)
        feats["ret_3"] = close.pct_change(3).fillna(0.0)
        feats["ret_5"] = close.pct_change(5).fillna(0.0)
        feats["dist_ema20"] = ((close - ema20) / close).fillna(0.0)
        feats["dist_ema50"] = ((close - ema50) / close).fillna(0.0)
        feats["ema_spread"] = ((ema20 - ema50) / close).fillna(0.0)
        feats["rsi_norm"] = ((rsi - 50.0) / 50.0).fillna(0.0)
        feats["atr_pct"] = (atr / close).fillna(0.01)
        bar_rng = (high - low).replace(0.0, np.nan)
        feats["body_ratio"] = ((close - df["open"]) / bar_rng).fillna(0.0).clip(-1.0, 1.0)
        feats = feats.replace([np.inf, -np.inf], 0.0)

        h = (
            max(3, min(12, int(horizon_bars if use_triple_barrier else 6)))
            if is_intraday
            else max(3, min(15, int(horizon_bars if use_triple_barrier else 5)))
        )
        # Convert option-level SL/TGT into realistic underlying spot barrier ratios
        up_mult = max(0.8, min(2.5, (tgt_pct / 45.0) * 1.2))
        dn_mult = max(0.6, min(2.0, (sl_pct / 25.0) * 0.9))

        labels = np.full(len(df), -1, dtype=int)
        sign = 1.0 if target_side == "CE" else -1.0
        closes_arr = close.to_numpy()
        highs_arr = high.to_numpy()
        lows_arr = low.to_numpy()
        atr_arr = atr.to_numpy()
        atr_floor_pct = 0.0004 if is_intraday else 0.005

        for i in range(len(df) - h):
            entry = closes_arr[i]
            cur_atr = max(entry * atr_floor_pct, atr_arr[i])
            if sign > 0:
                tp_lvl = entry + cur_atr * up_mult
                sl_lvl = entry - cur_atr * dn_mult
            else:
                tp_lvl = entry - cur_atr * up_mult
                sl_lvl = entry + cur_atr * dn_mult

            outcome = None
            for j in range(i + 1, min(len(df), i + 1 + h)):
                hit_tp = (highs_arr[j] >= tp_lvl) if sign > 0 else (lows_arr[j] <= tp_lvl)
                hit_sl = (lows_arr[j] <= sl_lvl) if sign > 0 else (highs_arr[j] >= sl_lvl)
                if hit_tp and not hit_sl:
                    outcome = 1
                    break
                if hit_sl and not hit_tp:
                    outcome = 0
                    break
                if hit_tp and hit_sl:
                    outcome = 0
                    break
            if outcome is None:
                ret_h = sign * (closes_arr[i + h] - entry) / max(entry, 1e-6)
                outcome = 1 if ret_h > 0 else 0
            labels[i] = outcome

        valid_mask = labels >= 0
        X_train = feats.to_numpy()[valid_mask]
        y_train = labels[valid_mask]
        if len(y_train) < 35 or len(np.unique(y_train)) < 2:
            return None

        tf_suffix = "_5m" if is_intraday else ""
        if len(y_train) >= 65:
            model_name = ("sklearn_gb_triple_barrier" if use_triple_barrier else "sklearn_gb_meta") + tf_suffix
            clf = GradientBoostingClassifier(n_estimators=70, max_depth=2, learning_rate=0.06, subsample=0.85, random_state=42)
        else:
            model_name = ("sklearn_logreg_triple_barrier" if use_triple_barrier else "sklearn_logreg_meta") + tf_suffix
            lr_params = inspect.signature(LogisticRegression.__init__).parameters
            lr_clf = (
                LogisticRegression(alpha=1.0 / 0.8, max_iter=500, random_state=42)
                if "alpha" in lr_params
                else LogisticRegression(C=0.8, max_iter=500, random_state=42)
            )
            clf = Pipeline([("scaler", StandardScaler()), ("clf", lr_clf)])

        # Strictly chronological walk-forward OOF AUC
        oof_preds = []
        oof_true = []
        folds = list(
            purged_time_series_splits(
                n_samples=len(y_train),
                n_splits=3,
                purge_bars=h,
                min_train_size=max(20, h + 10),
            )
        )
        if not folds or any(len(np.unique(y_train[tr_idx])) < 2 for tr_idx, _ in folds):
            return None
        for tr_idx, va_idx in folds:
            clf.fit(X_train[tr_idx], y_train[tr_idx])
            oof_preds.extend(clf.predict_proba(X_train[va_idx])[:, 1].tolist())
            oof_true.extend(y_train[va_idx].tolist())

        if len(oof_true) < 8 or len(set(oof_true)) < 2:
            return None
        try:
            cv_auc = round(float(roc_auc_score(oof_true, oof_preds)), 3)
        except ValueError:
            cv_auc = 0.5

        clf.fit(X_train, y_train)
        prob_now = float(clf.predict_proba(feats.to_numpy()[-1:])[0, 1])
        return {
            "win_prob": round(max(0.05, min(0.95, prob_now)), 4),
            "model": model_name,
            "sample_count": int(len(y_train)),
            "cv_auc": cv_auc,
        }
    except Exception:
        return None


def score_meta_label(
    snap: dict[str, Any],
    target_side: Optional[str],
    signal_kind: str,
    regime: dict[str, Any],
    tb_plan: dict[str, Any],
    min_prob: float,
    enabled: bool,
    use_triple_barrier: bool,
) -> dict[str, Any]:
    """Meta-labeling probability gate layered on top of primary breakout/rejection rules."""
    threshold = max(0.35, min(0.90, float(min_prob or 0.55)))
    side = target_side or ("CE" if float(snap.get("change_pct", 0.0)) >= 0 else "PE")
    trend_score = int(snap.get("trend_score", 0))
    rsi = float(snap.get("rsi_14", 50.0))
    pcr = float(snap.get("pcr_overall", 1.0))
    chg_pct = float(snap.get("change_pct", 0.0))
    atr_pct = float(regime.get("atr_pct", 1.0))
    reg_state = regime.get("state", "RANGE_BOUND")

    res_dist = 0.8
    sup_dist = 0.8
    if snap.get("next_resistance") and snap.get("spot"):
        res_dist = abs(((float(snap["next_resistance"]["price"]) - float(snap["spot"])) / max(float(snap["spot"]), 1.0)) * 100.0)
    if snap.get("next_support") and snap.get("spot"):
        sup_dist = abs(((float(snap["spot"]) - float(snap["next_support"]["price"])) / max(float(snap["spot"]), 1.0)) * 100.0)

    # 1) Prefer real sklearn triple-barrier meta-classifier trained on timeframe-matched bars
    use_5m_meta = str(snap.get("signal_timeframe") or "1d") == "5m" and bool(snap.get("meta_bars"))
    meta_bars = (snap.get("meta_bars") if use_5m_meta else snap.get("history_bars")) or []
    sk_out = _train_sklearn_triple_barrier_prob(
        meta_bars,
        side,
        float(tb_plan.get("sl_pct", 25.0)),
        float(tb_plan.get("target_pct", 45.0)),
        int(tb_plan.get("horizon_bars", 10)),
        use_triple_barrier,
        is_intraday=use_5m_meta,
    )
    if sk_out:
        win_prob = sk_out["win_prob"]
        model = sk_out["model"]
        sample_count = sk_out["sample_count"]
        cv_auc = sk_out["cv_auc"]
    else:
        # 2) Pure-stdlib calibrated logistic meta-scorer (works cleanly before venv setup)
        dir_sign = 1.0 if side == "CE" else -1.0
        trend_align = max(-3.0, min(3.0, dir_sign * trend_score)) * 0.28
        mom_align = max(-1.5, min(1.5, dir_sign * chg_pct * 1.4)) * 0.22
        pcr_align = max(-1.0, min(1.0, dir_sign * (pcr - 1.0) * 3.0)) * 0.22
        headroom = (res_dist if side == "CE" else sup_dist)
        headroom_score = (0.28 if headroom >= 0.55 else (-0.22 if headroom < 0.20 else 0.05))
        rsi_score = 0.0
        if side == "CE":
            rsi_score = 0.22 if (35 <= rsi <= 68) else (-0.28 if rsi > 74 else 0.05)
        else:
            rsi_score = 0.22 if (32 <= rsi <= 65) else (-0.28 if rsi < 26 else 0.05)
        regime_adj = 0.0
        if reg_state == "HIGH_VOL_SHOCK":
            regime_adj = -0.75
        elif (reg_state == "TRENDING_BULL" and side == "CE") or (reg_state == "TRENDING_BEAR" and side == "PE"):
            regime_adj = 0.28
        elif reg_state == "RANGE_BOUND" and signal_kind in ("REJECTION", "SUPPORT_BOUNCE"):
            regime_adj = 0.20
        elif reg_state == "RANGE_BOUND" and signal_kind in ("BREAKOUT", "TREND_CE", "TREND_PE", "BREAKDOWN"):
            regime_adj = -0.25
        # Triple-barrier R:R adjustment (higher target requires slightly higher conviction)
        rr = float(tb_plan.get("reward_risk", 1.8))
        rr_adj = -0.06 * max(0.0, rr - 1.6) if use_triple_barrier else 0.0
        vol_adj = -0.20 if atr_pct > 2.2 else (0.08 if atr_pct < 1.1 else 0.0)

        logit = 0.08 + trend_align + mom_align + pcr_align + headroom_score + rsi_score + regime_adj + rr_adj + vol_adj
        # Lightly blend existing ml_summary direction probability if analyze.py produced one
        ml_sum = snap.get("ml_summary") or {}
        base_ml_prob = None
        ml_auc = None
        if isinstance(ml_sum, dict):
            raw_p_up = ml_sum.get("next_day_prob_up")
            ens = ml_sum.get("ensemble") if isinstance(ml_sum.get("ensemble"), dict) else {}
            if raw_p_up is None and ens.get("live_prob_up_pct") is not None:
                try:
                    raw_p_up = float(ens["live_prob_up_pct"]) / 100.0
                except (TypeError, ValueError):
                    raw_p_up = None
            if raw_p_up is not None:
                try:
                    p_up = float(raw_p_up)
                    if p_up > 1.0:
                        p_up = p_up / 100.0
                    p_up = max(0.01, min(0.99, p_up))
                    base_ml_prob = p_up if side == "CE" else (1.0 - p_up)
                except (TypeError, ValueError):
                    base_ml_prob = None
            raw_auc = ml_sum.get("best_auc") if ml_sum.get("best_auc") is not None else ens.get("roc_auc")
            if raw_auc is not None:
                try:
                    ml_auc = float(raw_auc)
                except (TypeError, ValueError):
                    ml_auc = None

        raw_prob = _sigmoid(logit)
        if base_ml_prob is not None:
            win_prob = round(max(0.05, min(0.95, 0.55 * base_ml_prob + 0.45 * raw_prob)), 4)
            model = "hybrid_ml_meta_triple_barrier" if use_triple_barrier else "hybrid_ml_meta"
            cv_auc = ml_auc if ml_auc is not None else 0.5
        else:
            win_prob = round(max(0.05, min(0.95, raw_prob)), 4)
            model = "stdlib_logistic_triple_barrier" if use_triple_barrier else "stdlib_logistic_meta"
            cv_auc = None
        sample_count = len(snap.get("history_bars") or [])

    passed = True if not enabled else (win_prob >= threshold)
    summary = (
        f"Win prob {win_prob * 100:.1f}% vs min {threshold * 100:.0f}% ({'PASS' if passed else 'FILTERED'}, {model})"
        if enabled
        else f"Disabled (est. win prob {win_prob * 100:.1f}%, {model})"
    )
    return {
        "enabled": bool(enabled),
        "win_prob": win_prob,
        "min_prob": round(threshold, 3),
        "passed": bool(passed),
        "model": model,
        "sample_count": int(sample_count),
        "cv_auc": cv_auc,
        "summary": summary,
    }


def compute_vol_aware_sizing(
    base_lots: int,
    lot_size: int,
    est_premium: float,
    equity: float,
    risk_per_trade_pct: float,
    base_sl_pct: float,
    base_tgt_pct: float,
    atr_pct: float,
    iv: float,
    symbol: str,
    regime: dict[str, Any],
    meta_label: dict[str, Any],
    enabled: bool = False,
    signal_tf: str = "1d",
) -> dict[str, Any]:
    """Scale lot count inversely with volatility/confidence and adapt SL/TGT dynamically."""
    lots_cap = max(1, int(base_lots or 1))
    ls = max(1, int(lot_size or 75))
    eq = max(1000.0, float(equity or 100000.0))
    risk_pct = max(0.25, min(10.0, float(risk_per_trade_pct or 1.0)))
    sl0 = max(2.0, float(base_sl_pct or 25.0))
    tgt0 = max(5.0, float(base_tgt_pct or 45.0))
    prem = max(1.0, float(est_premium or 100.0))

    if not enabled:
        risk_budget = eq * (risk_pct / 100.0)
        loss_per_lot = max(1.0, prem * ls * (sl0 / 100.0))
        return {
            "enabled": False,
            "base_lots": lots_cap,
            "recommended_lots": lots_cap,
            "effective_stop_loss_pct": round(sl0, 2),
            "effective_target_pct": round(tgt0, 2),
            "risk_per_trade_pct": round(risk_pct, 2),
            "vol_ratio": 1.0,
            "risk_budget": round(risk_budget, 2),
            "est_loss_per_lot": round(loss_per_lot, 2),
            "risk_budget_exceeded": bool(loss_per_lot > risk_budget),
            "summary": f"Fixed {lots_cap} lot(s) · SL {sl0:.1f}% / TGT {tgt0:.1f}%",
        }

    is_index = symbol.upper().startswith("^") or symbol.upper() in ("NIFTY", "NIFTY50", "BANKNIFTY", "FINNIFTY")
    baseline_atr = 0.95 if is_index else 1.75
    baseline_iv = 0.16 if is_index else 0.24
    atr_ratio = max(0.55, min(2.2, float(atr_pct or baseline_atr) / baseline_atr))
    iv_ratio = max(0.65, min(2.0, float(iv or baseline_iv) / baseline_iv))
    vol_ratio = max(0.65, min(1.85, 0.60 * atr_ratio + 0.40 * iv_ratio))

    # Dynamic SL/TGT: slightly wider stop in noisy regimes to prevent whipsaw, keeping healthy R:R
    sl_scale = max(0.80, min(1.45, 0.70 + 0.30 * vol_ratio))
    eff_sl_pct = round(max(5.0, min(75.0, sl0 * sl_scale)), 2)
    min_rr = 1.15 if signal_tf == "5m" else 1.35
    base_rr = max(min_rr, tgt0 / max(sl0, 1e-6))
    eff_tgt_pct = round(max(eff_sl_pct * min_rr, min(250.0, eff_sl_pct * base_rr)), 2)
    if signal_tf == "5m":
        eff_tgt_pct = round(min(eff_tgt_pct, max(tgt0, tgt0 * 1.10)), 2)

    # Inverse-vol + risk-budget + confidence sizing (never exceeds user's configured max lots or risk budget)
    risk_budget = eq * (risk_pct / 100.0)
    loss_per_lot = max(1.0, prem * ls * (eff_sl_pct / 100.0))
    budget_lots = risk_budget / loss_per_lot
    inv_vol_factor = min(1.0, 1.0 / max(0.85, vol_ratio))
    conf_factor = 1.0
    if meta_label.get("enabled"):
        wp = float(meta_label.get("win_prob", 0.55))
        conf_factor = 1.0 if wp >= 0.65 else (0.75 if wp >= 0.55 else 0.50)
    if regime.get("state") == "HIGH_VOL_SHOCK":
        conf_factor = min(conf_factor, 0.50)

    raw_lots = min(float(lots_cap), budget_lots) * inv_vol_factor * conf_factor
    risk_budget_exceeded = bool(loss_per_lot > risk_budget)
    if risk_budget_exceeded:
        rec_lots = 0
        summary = (
            f"0/{lots_cap} lot(s) [RISK_BUDGET_BLOCK] · "
            f"1-lot SL risk ~₹{loss_per_lot:,.0f} exceeds budget ₹{risk_budget:,.0f} "
            f"({risk_pct:.2f}% of ₹{eq:,.0f}) · Dyn SL {eff_sl_pct:.1f}% / TGT {eff_tgt_pct:.1f}%"
        )
    else:
        max_affordable_lots = max(1, min(lots_cap, int(math.floor(budget_lots))))
        rec_lots = max(1, min(max_affordable_lots, int(math.floor(raw_lots + 0.15))))
        summary = (
            f"{rec_lots}/{lots_cap} lot(s) (vol×{vol_ratio:.2f}) · "
            f"Dyn SL {eff_sl_pct:.1f}% / TGT {eff_tgt_pct:.1f}% · "
            f"Budget ₹{risk_budget:,.0f} (~₹{loss_per_lot:,.0f}/lot)"
        )
    return {
        "enabled": True,
        "base_lots": lots_cap,
        "recommended_lots": rec_lots,
        "effective_stop_loss_pct": eff_sl_pct,
        "effective_target_pct": eff_tgt_pct,
        "risk_per_trade_pct": round(risk_pct, 2),
        "vol_ratio": round(vol_ratio, 3),
        "risk_budget": round(risk_budget, 2),
        "est_loss_per_lot": round(loss_per_lot, 2),
        "risk_budget_exceeded": risk_budget_exceeded,
        "summary": summary,
    }

#!/usr/bin/env python3
"""Self-Learning Fine-Tuning Engine for MarketScope.

Implements three safe, leak-free learning loops over historical bars and
closed user trade outcomes (works with sklearn/pandas/numpy when installed,
and falls back cleanly to pure-stdlib regularized logistic learning):

1. Scheduled Walk-Forward Retraining + Champion vs. Challenger Gate:
   Trains a challenger model on a rolling chronological window using purged
   TimeSeriesSplit validation. Only promotes the challenger over the active
   champion when out-of-sample post-cost rank score improves cleanly.

2. Trade-History Outcome Feedback Meta-Labeler:
   Learns from the user's own closed trades (entry features, regime, signal
   kind, exit event, realized PnL) to estimate the probability that a new
   setup hits target before stop-loss, plus an adaptive min-probability floor.

3. Regime-Aware Strategy Weighting (Contextual Bandit + Decay / Drift Pause):
   Tracks exponentially time-decayed win rate, expectancy, and profit factor
   per (regime_state, signal_kind). Automatically boosts strong setups,
   down-weights decaying ones, and pauses severe concept-drift cells.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Optional


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(40.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-40.0, x))
    return z / (1.0 + z)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso_days_ago(ts: Optional[str], now_dt: datetime) -> float:
    if not ts:
        return 0.0
    try:
        clean = str(ts).replace("Z", "+00:00")
        dt = datetime.fromisoformat(clean)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (now_dt - dt).total_seconds() / 86400.0)
    except Exception:
        return 0.0


def _brier(y_true: list[int], y_prob: list[float]) -> float:
    if not y_true:
        return 0.25
    return sum((p - float(y)) ** 2 for y, p in zip(y_true, y_prob)) / len(y_true)


def _approx_auc(y_true: list[int], y_prob: list[float]) -> float:
    """Rank-based Mann-Whitney U ROC-AUC in pure Python stdlib."""
    pos = [p for y, p in zip(y_true, y_prob) if y == 1]
    neg = [p for y, p in zip(y_true, y_prob) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for pp in pos:
        for pn in neg:
            if pp > pn:
                wins += 1.0
            elif pp == pn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _fit_stdlib_logreg(
    X: list[list[float]],
    y: list[int],
    l2: float = 1.5,
    lr: float = 0.12,
    epochs: int = 260,
) -> tuple[list[float], float]:
    """L2-regularized logistic regression via batch gradient descent (pure stdlib)."""
    n = len(X)
    if n == 0:
        return [], 0.0
    d = len(X[0])
    w = [0.0] * d
    b = 0.0
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for xi, yi in zip(X, y):
            z = b + sum(wj * xij for wj, xij in zip(w, xi))
            err = _sigmoid(z) - float(yi)
            gb += err
            for j in range(d):
                gw[j] += err * xi[j]
        for j in range(d):
            w[j] -= lr * (gw[j] / n + (l2 / n) * w[j])
        b -= lr * (gb / n)
    return w, b


def _standardize_fit(X: list[list[float]]) -> tuple[list[float], list[float]]:
    if not X:
        return [], []
    n = len(X)
    d = len(X[0])
    means = [sum(row[j] for row in X) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in X) / max(1, n)
        s = math.sqrt(var)
        stds.append(s if s > 1e-6 else 1.0)
    return means, stds


def _standardize_apply(
    X: list[list[float]], means: list[float], stds: list[float]
) -> list[list[float]]:
    return [
        [max(-5.0, min(5.0, (row[j] - means[j]) / stds[j])) for j in range(len(means))]
        for row in X
    ]


def _extract_bar_features_stdlib(bars: list[dict[str, Any]]) -> tuple[list[list[float]], list[int], list[float]]:
    """Build strictly causal bar features and 1-step forward direction labels (pure stdlib)."""
    closes = [float(b.get("close", 0.0) or 0.0) for b in bars]
    highs = [float(b.get("high", 0.0) or 0.0) for b in bars]
    lows = [float(b.get("low", 0.0) or 0.0) for b in bars]
    opens = [float(b.get("open", 0.0) or 0.0) for b in bars]
    n = len(closes)
    X: list[list[float]] = []
    y: list[int] = []
    fwd_rets: list[float] = []
    for i in range(10, n - 1):
        c = closes[i]
        if c <= 0 or closes[i - 1] <= 0 or closes[i - 5] <= 0 or closes[i - 10] <= 0:
            continue
        r1 = (c - closes[i - 1]) / closes[i - 1]
        r3 = (c - closes[i - 3]) / closes[i - 3]
        r5 = (c - closes[i - 5]) / closes[i - 5]
        r10 = (c - closes[i - 10]) / closes[i - 10]
        ma10 = sum(closes[i - 9 : i + 1]) / 10.0
        dist_ma = (c - ma10) / c
        rng_sum = sum(abs(highs[k] - lows[k]) / max(closes[k], 1e-6) for k in range(i - 4, i + 1)) / 5.0
        bar_rng = max(1e-6, highs[i] - lows[i])
        body = (c - opens[i]) / bar_rng
        fret = (closes[i + 1] - c) / c
        X.append([r1, r3, r5, r10, dist_ma, rng_sum, body])
        y.append(1 if fret > 0 else 0)
        fwd_rets.append(fret)
    return X, y, fwd_rets


# ---------------------------------------------------------------------------
# Approach 1: Walk-Forward Retraining + Champion vs. Challenger Gate
# ---------------------------------------------------------------------------


def train_champion_challenger(
    symbol: str,
    source: str,
    history_bars: list[dict[str, Any]],
    current_champion: Optional[dict[str, Any]] = None,
    horizon: int = 1,
    cost_bps: float = 5.0,
    min_margin: float = 0.005,
) -> dict[str, Any]:
    """Run purged walk-forward validation and only promote challenger if it beats champion OOS."""
    now = _now_iso()
    champ = current_champion if isinstance(current_champion, dict) and current_champion.get("roc_auc") is not None else None
    challenger: Optional[dict[str, Any]] = None
    engine_used = "unavailable"
    reason = ""

    # Path A: Full sklearn walk-forward via engine.ml_backtest (reuses existing purged TimeSeriesSplit)
    try:
        import pandas as pd
        from engine.levels import compute_indicators
        from engine.ml_backtest import run_ml_walkforward

        if history_bars and len(history_bars) >= 85:
            df = pd.DataFrame(history_bars)
            for col in ("open", "high", "low", "close", "volume"):
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
            if len(df) >= 85:
                df_ind = compute_indicators(df)
                ml_res = run_ml_walkforward(df_ind, horizon=horizon, cost_bps=cost_bps, threshold=0.54)
                if ml_res.get("available"):
                    ens = ml_res["ensemble"]
                    bt = ml_res["backtest"]
                    auc = float(ens["roc_auc"])
                    brier = float(ens["brier_score"])
                    pf = float(bt.get("profit_factor", 1.0) or 1.0)
                    rank_score = round(auc - 0.35 * brier + 0.08 * min(2.0, max(-1.0, pf - 1.0)), 4)
                    challenger = {
                        "model_type": "sklearn_3model_ensemble",
                        "best_single_model": ens.get("best_single_model", "Ensemble"),
                        "roc_auc": round(auc, 4),
                        "brier_score": round(brier, 4),
                        "accuracy_pct": float(ens["oos_accuracy_pct"]),
                        "profit_factor": round(pf, 3),
                        "num_trades": int(bt.get("num_trades", 0)),
                        "oos_samples": int(ml_res["oos_samples"]),
                        "labeled_samples": int(ml_res["labeled_samples"]),
                        "live_prob_up": round(float(ens["live_prob_up_pct"]) / 100.0, 4),
                        "rank_score": rank_score,
                        "trained_at": now,
                        "symbol": symbol,
                        "source": source,
                        "horizon": horizon,
                        "cost_bps": cost_bps,
                    }
                    engine_used = "sklearn_walkforward"
    except Exception as exc:
        reason = f"sklearn walk-forward skipped ({exc})"

    # Path B: Pure-stdlib purged chronological walk-forward logistic regression
    if challenger is None and history_bars and len(history_bars) >= 35:
        X_all, y_all, fwd_rets = _extract_bar_features_stdlib(history_bars)
        if len(X_all) >= 24 and len(set(y_all)) >= 2:
            # Expanding 3-fold purged chronological split
            n = len(X_all)
            split_points = [int(n * 0.50), int(n * 0.67), int(n * 0.83), n]
            oof_y: list[int] = []
            oof_p: list[float] = []
            oof_r: list[float] = []
            purge = max(1, int(horizon))
            for k in range(3):
                tr_end = max(10, split_points[k] - purge)
                va_start = split_points[k]
                va_end = split_points[k + 1]
                if va_end <= va_start or tr_end < 10:
                    continue
                X_tr, y_tr = X_all[:tr_end], y_all[:tr_end]
                if len(set(y_tr)) < 2:
                    continue
                means, stds = _standardize_fit(X_tr)
                X_tr_s = _standardize_apply(X_tr, means, stds)
                X_va_s = _standardize_apply(X_all[va_start:va_end], means, stds)
                w, b = _fit_stdlib_logreg(X_tr_s, y_tr, l2=2.0, lr=0.10, epochs=220)
                for row_s, yi, ri in zip(X_va_s, y_all[va_start:va_end], fwd_rets[va_start:va_end]):
                    p = _sigmoid(b + sum(wj * xj for wj, xj in zip(w, row_s)))
                    oof_p.append(p)
                    oof_y.append(yi)
                    oof_r.append(ri)

            if len(oof_y) >= 8 and len(set(oof_y)) >= 2:
                auc = _approx_auc(oof_y, oof_p)
                brier = _brier(oof_y, oof_p)
                acc = sum(1 for y_i, p_i in zip(oof_y, oof_p) if (1 if p_i >= 0.5 else 0) == y_i) / len(oof_y)
                cost = (cost_bps / 10000.0) * 2.0
                gross_win = 0.0
                gross_loss = 0.0
                trades = 0
                for p_i, r_i in zip(oof_p, oof_r):
                    if p_i >= 0.54:
                        net = r_i - cost
                        trades += 1
                    elif p_i <= 0.46:
                        net = -r_i - cost
                        trades += 1
                    else:
                        continue
                    if net > 0:
                        gross_win += net
                    else:
                        gross_loss += abs(net)
                pf = (gross_win / gross_loss) if gross_loss > 0 else (2.0 if gross_win > 0 else 1.0)
                rank_score = round(auc - 0.35 * brier + 0.08 * min(2.0, max(-1.0, pf - 1.0)), 4)

                # Fit final weights on full rolling window for live scoring
                means, stds = _standardize_fit(X_all)
                X_s = _standardize_apply(X_all, means, stds)
                w, b = _fit_stdlib_logreg(X_s, y_all, l2=2.0, lr=0.10, epochs=240)
                live_prob = _sigmoid(b + sum(wj * xj for wj, xj in zip(w, X_s[-1])))

                challenger = {
                    "model_type": "stdlib_purged_logreg",
                    "best_single_model": "Logistic (Stdlib)",
                    "roc_auc": round(auc, 4),
                    "brier_score": round(brier, 4),
                    "accuracy_pct": round(acc * 100.0, 2),
                    "profit_factor": round(pf, 3),
                    "num_trades": trades,
                    "oos_samples": len(oof_y),
                    "labeled_samples": len(X_all),
                    "live_prob_up": round(live_prob, 4),
                    "rank_score": rank_score,
                    "weights": [round(x, 5) for x in w],
                    "bias": round(b, 5),
                    "means": [round(x, 6) for x in means],
                    "stds": [round(x, 6) for x in stds],
                    "trained_at": now,
                    "symbol": symbol,
                    "source": source,
                    "horizon": horizon,
                    "cost_bps": cost_bps,
                }
                engine_used = "stdlib_walkforward"

    if challenger is None:
        return {
            "champion": champ,
            "challenger": None,
            "promoted": False,
            "decision": "SKIPPED_INSUFFICIENT_DATA",
            "engine_used": engine_used,
            "note": reason or "Need at least 35 OHLCV bars (85+ for full sklearn ensemble) for walk-forward retraining.",
            "checked_at": now,
        }

    # Champion vs. Challenger Promotion Gate
    if champ is None:
        promoted = challenger["roc_auc"] >= 0.48 and challenger["oos_samples"] >= 8
        decision = "PROMOTED_INITIAL" if promoted else "REJECTED_LOW_QUALITY"
        active = challenger if promoted else None
        note = (
            f"Initial champion promoted ({challenger['model_type']}, AUC {challenger['roc_auc']:.3f}, Brier {challenger['brier_score']:.3f}, PF {challenger['profit_factor']:.2f})."
            if promoted
            else f"Initial challenger held back (AUC {challenger['roc_auc']:.3f} too low or too few OOS bars)."
        )
    else:
        champ_score = float(champ.get("rank_score", float(champ.get("roc_auc", 0.5)) - 0.35 * float(champ.get("brier_score", 0.25))))
        diff = challenger["rank_score"] - champ_score
        if diff > min_margin and challenger["roc_auc"] >= 0.50:
            promoted = True
            decision = "PROMOTED_BETTER"
            active = challenger
            note = (
                f"Challenger promoted! Rank {challenger['rank_score']:.4f} vs Champion {champ_score:.4f} "
                f"(+{diff:.4f}; AUC {challenger['roc_auc']:.3f}, PF {challenger['profit_factor']:.2f})."
            )
        else:
            promoted = False
            decision = "KEPT_CHAMPION"
            active = champ
            note = (
                f"Kept existing Champion (rank {champ_score:.4f}) over Challenger ({challenger['rank_score']:.4f}, "
                f"Δ={diff:+.4f}, min margin +{min_margin:.3f})."
            )

    return {
        "champion": active,
        "challenger": {k: v for k, v in challenger.items() if k not in ("weights", "means", "stds")},
        "promoted": promoted,
        "decision": decision,
        "engine_used": engine_used,
        "note": note,
        "checked_at": now,
    }


# ---------------------------------------------------------------------------
# Approach 2: Trade-History Outcome Feedback Meta-Labeler
# ---------------------------------------------------------------------------


def _trade_feature_vector(entry_ctx: dict[str, Any], option_type: str = "CE") -> list[float]:
    """Build causal 8-feature vector from a trade's recorded entry context."""
    sign = 1.0 if str(option_type or "CE").upper() == "CE" else -1.0
    trend_score = float(entry_ctx.get("trend_score", 0.0) or 0.0)
    chg_pct = float(entry_ctx.get("change_pct", 0.0) or 0.0)
    rsi = float(entry_ctx.get("rsi_14", 50.0) or 50.0)
    pcr = float(entry_ctx.get("pcr_overall", 1.0) or 1.0)
    atr_pct = float(entry_ctx.get("atr_pct", 1.0) or 1.0)
    res_dist = float(entry_ctx.get("res_dist_pct", 0.6) or 0.6)
    sup_dist = float(entry_ctx.get("sup_dist_pct", 0.6) or 0.6)
    headroom = res_dist if sign > 0 else sup_dist
    reg = str(entry_ctx.get("regime_state", "RANGE_BOUND") or "RANGE_BOUND").upper()
    reg_align = 1.0 if ((reg == "TRENDING_BULL" and sign > 0) or (reg == "TRENDING_BEAR" and sign < 0)) else (
        -1.0 if reg == "HIGH_VOL_SHOCK" else 0.0
    )
    sig_kind = str(entry_ctx.get("signal_kind", "NONE") or "NONE").upper()
    is_breakout = 1.0 if sig_kind in ("BREAKOUT", "BREAKDOWN") else 0.0

    return [
        max(-3.0, min(3.0, sign * trend_score)) / 3.0,
        max(-3.0, min(3.0, sign * chg_pct)) / 2.0,
        (rsi - 50.0) / 25.0 * sign,
        max(-1.0, min(1.0, (pcr - 1.0) * 2.5)) * sign,
        max(0.0, min(4.0, atr_pct)) / 2.0,
        max(-1.0, min(3.0, headroom)) / 1.5,
        reg_align,
        is_breakout,
    ]


def train_trade_outcome_model(
    closed_trades: list[dict[str, Any]],
    prior_model: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Train a calibrated meta-classifier on the user's own closed trades with OOF promotion gate."""
    now = _now_iso()
    X: list[list[float]] = []
    y: list[int] = []
    pnls: list[float] = []

    # Sort chronologically so OOF validation respects time order
    sorted_trades = sorted(
        [t for t in (closed_trades or []) if t.get("status", "CLOSED") == "CLOSED"],
        key=lambda t: str(t.get("closed_at") or t.get("opened_at") or ""),
    )
    for t in sorted_trades:
        ctx = t.get("entry_context") or {}
        if not isinstance(ctx, dict):
            ctx = {}
        opt_type = str(t.get("option_type") or ctx.get("option_type") or "CE").upper()
        pnl = float(t.get("realized_pnl", 0.0) or 0.0)
        exit_ev = str(t.get("exit_event") or "").upper()
        won = 1 if (pnl > 0 or exit_ev == "TARGET_HIT") else 0
        X.append(_trade_feature_vector(ctx, opt_type))
        y.append(won)
        pnls.append(pnl)

    n = len(y)
    if n < 8 or len(set(y)) < 2:
        return {
            "active": bool(prior_model and prior_model.get("active")),
            "model": prior_model,
            "samples": n,
            "promoted": False,
            "win_rate_pct": round((sum(y) / n) * 100.0, 1) if n > 0 else 0.0,
            "recommended_min_prob": float(prior_model.get("recommended_min_prob", 0.55)) if prior_model else 0.55,
            "note": f"Need at least 8 closed trades with both wins & losses to train trade-feedback model (have {n}).",
            "checked_at": now,
        }

    # Chronological holdout (last 30%, min 3 trades) for Champion vs. Challenger check
    split_idx = max(5, min(n - 3, int(n * 0.70)))
    X_tr, y_tr = X[:split_idx], y[:split_idx]
    X_va, y_va = X[split_idx:], y[split_idx:]
    if len(set(y_tr)) < 2:
        split_idx = n
        X_tr, y_tr = X, y
        X_va, y_va = X, y

    means_tr, stds_tr = _standardize_fit(X_tr)
    w_tr, b_tr = _fit_stdlib_logreg(_standardize_apply(X_tr, means_tr, stds_tr), y_tr, l2=2.5, lr=0.10, epochs=240)
    va_probs = [
        _sigmoid(b_tr + sum(wj * xj for wj, xj in zip(w_tr, row_s)))
        for row_s in _standardize_apply(X_va, means_tr, stds_tr)
    ]
    oof_brier = _brier(y_va, va_probs)
    oof_auc = _approx_auc(y_va, va_probs)
    oof_acc = sum(1 for yi, pi in zip(y_va, va_probs) if (1 if pi >= 0.5 else 0) == yi) / max(1, len(y_va))

    # Fit on full closed-trade history for live inference
    means, stds = _standardize_fit(X)
    w, b = _fit_stdlib_logreg(_standardize_apply(X, means, stds), y, l2=2.5, lr=0.10, epochs=280)

    win_rate = sum(y) / n
    avg_pnl = sum(pnls) / n
    # Adaptive probability threshold: tighten slightly when expectancy is negative, ease slightly when winning
    rec_min_prob = 0.55
    if avg_pnl < 0 or win_rate < 0.45:
        rec_min_prob = min(0.72, 0.58 + (0.45 - min(0.45, win_rate)) * 0.40)
    elif win_rate >= 0.58 and avg_pnl > 0:
        rec_min_prob = max(0.50, 0.55 - (win_rate - 0.55) * 0.15)

    candidate = {
        "active": True,
        "model_type": "trade_outcome_logreg",
        "samples": n,
        "wins": int(sum(y)),
        "losses": int(n - sum(y)),
        "win_rate_pct": round(win_rate * 100.0, 1),
        "avg_realized_pnl": round(avg_pnl, 2),
        "oof_accuracy_pct": round(oof_acc * 100.0, 1),
        "oof_auc": round(oof_auc, 3),
        "oof_brier": round(oof_brier, 4),
        "recommended_min_prob": round(rec_min_prob, 3),
        "weights": [round(x, 5) for x in w],
        "bias": round(b, 5),
        "means": [round(x, 6) for x in means],
        "stds": [round(x, 6) for x in stds],
        "trained_at": now,
    }

    prior_brier = float(prior_model.get("oof_brier", 0.28)) if prior_model and prior_model.get("active") else 0.28
    promoted = oof_brier <= (prior_brier + 0.01) or n >= int((prior_model or {}).get("samples", 0)) + 5
    chosen = candidate if promoted else prior_model
    note = (
        f"Trade-feedback model updated ({n} trades, WR {win_rate * 100:.1f}%, OOF Brier {oof_brier:.3f}, adaptive min prob {rec_min_prob * 100:.0f}%)."
        if promoted
        else f"Kept prior trade-feedback model (prior Brier {prior_brier:.3f} < new {oof_brier:.3f})."
    )
    return {
        "active": bool(chosen and chosen.get("active")),
        "model": chosen,
        "samples": n,
        "promoted": promoted,
        "win_rate_pct": round(win_rate * 100.0, 1),
        "oof_accuracy_pct": round(oof_acc * 100.0, 1),
        "oof_auc": round(oof_auc, 3),
        "oof_brier": round(oof_brier, 4),
        "recommended_min_prob": float((chosen or candidate).get("recommended_min_prob", 0.55)),
        "note": note,
        "checked_at": now,
    }


def predict_trade_feedback_prob(
    trade_model: Optional[dict[str, Any]],
    entry_ctx: dict[str, Any],
    option_type: str = "CE",
) -> Optional[float]:
    if not trade_model or not trade_model.get("active"):
        return None
    w = trade_model.get("weights") or []
    means = trade_model.get("means") or []
    stds = trade_model.get("stds") or []
    if not w or len(w) != len(means) or len(w) != len(stds):
        return None
    vec = _trade_feature_vector(entry_ctx, option_type)
    if len(vec) != len(w):
        return None
    xs = [max(-5.0, min(5.0, (vec[j] - means[j]) / max(stds[j], 1e-6))) for j in range(len(w))]
    z = float(trade_model.get("bias", 0.0)) + sum(wj * xj for wj, xj in zip(w, xs))
    return round(max(0.05, min(0.95, _sigmoid(z))), 4)


# ---------------------------------------------------------------------------
# Approach 3: Regime-Aware Strategy Weighting (Contextual Bandit + Decay)
# ---------------------------------------------------------------------------


def compute_regime_strategy_weights(
    closed_trades: list[dict[str, Any]],
    half_life_days: float = 14.0,
    min_trades_to_gate: int = 4,
) -> dict[str, Any]:
    """Compute exponentially decayed contextual bandit weights per (regime_state, signal_kind)."""
    now_dt = datetime.now(timezone.utc)
    hl = max(2.0, float(half_life_days or 14.0))
    lam = math.log(2.0) / hl
    buckets: dict[str, dict[str, Any]] = {}

    for t in (closed_trades or []):
        if t.get("status", "CLOSED") != "CLOSED":
            continue
        ctx = t.get("entry_context") or {}
        if not isinstance(ctx, dict):
            ctx = {}
        regime = str(ctx.get("regime_state") or "UNKNOWN").upper()
        sig_kind = str(ctx.get("signal_kind") or "MANUAL").upper()
        key = f"{regime}|{sig_kind}"
        pnl = float(t.get("realized_pnl", 0.0) or 0.0)
        age = _parse_iso_days_ago(t.get("closed_at") or t.get("opened_at"), now_dt)
        decay_w = math.exp(-lam * age)

        b = buckets.setdefault(
            key,
            {
                "key": key,
                "regime_state": regime,
                "signal_kind": sig_kind,
                "raw_trades": 0,
                "decayed_n": 0.0,
                "decayed_wins": 0.0,
                "decayed_pnl": 0.0,
                "decayed_gross_win": 0.0,
                "decayed_gross_loss": 0.0,
            },
        )
        b["raw_trades"] += 1
        b["decayed_n"] += decay_w
        b["decayed_pnl"] += decay_w * pnl
        if pnl > 0:
            b["decayed_wins"] += decay_w
            b["decayed_gross_win"] += decay_w * pnl
        else:
            b["decayed_gross_loss"] += decay_w * abs(pnl)

    cells: dict[str, dict[str, Any]] = {}
    paused_count = 0
    boosted_count = 0

    for key, b in buckets.items():
        dn = b["decayed_n"]
        # Bayesian smoothing toward 50% prior so tiny samples don't flip wildly
        smoothed_wr = (b["decayed_wins"] + 1.5) / (dn + 3.0)
        expectancy = b["decayed_pnl"] / max(dn, 1e-6)
        pf = (b["decayed_gross_win"] / b["decayed_gross_loss"]) if b["decayed_gross_loss"] > 0 else (2.0 if b["decayed_gross_win"] > 0 else 0.0)

        if b["raw_trades"] < min_trades_to_gate or dn < (min_trades_to_gate * 0.55):
            weight = 1.0
            status = "WARMING_UP"
        elif smoothed_wr < 0.38 and expectancy < 0:
            weight = 0.0
            status = "PAUSED"
            paused_count += 1
        elif smoothed_wr < 0.50 or expectancy < 0:
            weight = round(max(0.45, min(0.85, smoothed_wr * 1.45)), 2)
            status = "DOWNWEIGHTED"
        elif smoothed_wr >= 0.60 and pf >= 1.35:
            weight = round(min(1.25, 1.0 + (smoothed_wr - 0.55) * 0.8), 2)
            status = "BOOSTED"
            boosted_count += 1
        else:
            weight = 1.0
            status = "ACTIVE"

        cells[key] = {
            "key": key,
            "regime_state": b["regime_state"],
            "signal_kind": b["signal_kind"],
            "trades": b["raw_trades"],
            "effective_trades": round(dn, 2),
            "win_rate_pct": round(smoothed_wr * 100.0, 1),
            "expectancy": round(expectancy, 2),
            "profit_factor": round(pf, 2),
            "weight": weight,
            "status": status,
        }

    return {
        "half_life_days": hl,
        "min_trades_to_gate": int(min_trades_to_gate),
        "total_cells": len(cells),
        "paused_count": paused_count,
        "boosted_count": boosted_count,
        "cells": cells,
        "updated_at": now_dt.isoformat(),
    }


def lookup_regime_strategy_weight(
    learning_state: Optional[dict[str, Any]],
    regime_state: str,
    signal_kind: str,
) -> dict[str, Any]:
    if not learning_state or not isinstance(learning_state, dict):
        return {"weight": 1.0, "status": "NO_DATA", "trades": 0, "win_rate_pct": None, "expectancy": None}
    matrix = (learning_state.get("regime_weights") or {}).get("cells") or {}
    key = f"{str(regime_state or 'UNKNOWN').upper()}|{str(signal_kind or 'MANUAL').upper()}"
    if key in matrix:
        return matrix[key]
    return {"weight": 1.0, "status": "WARMING_UP", "trades": 0, "win_rate_pct": None, "expectancy": None}


def _weighted_quantile(values: list[float], weights: list[float], q: float) -> Optional[float]:
    """Compute exponentially weighted quantile in pure stdlib."""
    pairs = [(float(v), max(1e-6, float(w))) for v, w in zip(values, weights) if v is not None and math.isfinite(float(v))]
    if not pairs:
        return None
    pairs.sort(key=lambda x: x[0])
    total_w = sum(w for _, w in pairs)
    if total_w <= 0:
        return pairs[len(pairs) // 2][0]
    target = max(0.0, min(1.0, float(q))) * total_w
    acc = 0.0
    for val, w in pairs:
        acc += w
        if acc >= target:
            return val
    return pairs[-1][0]


def _damp_and_clamp(
    current: float,
    raw_target: float,
    lo: float,
    hi: float,
    damp_alpha: float = 0.25,
    max_rel_step: float = 0.15,
) -> float:
    """Apply conservative EMA damping (25% step) + ±15% weekly step cap + hard safety clamps."""
    cur = max(lo, min(hi, float(current)))
    clamped_target = max(lo, min(hi, float(raw_target)))
    damped = cur + damp_alpha * (clamped_target - cur)
    max_delta = max(1.0, abs(cur) * max_rel_step)
    if damped > cur + max_delta:
        damped = cur + max_delta
    elif damped < cur - max_delta:
        damped = cur - max_delta
    return round(max(lo, min(hi, damped)), 1)


def _compute_bucket_profile(
    bucket_name: str,
    trades: list[dict[str, Any]],
    current_params: dict[str, Any],
    now_dt: datetime,
    half_life_days: float = 14.0,
    min_trades: int = 12,
) -> dict[str, Any]:
    """Derive bounded exit & trigger parameter recommendations from MFE/MAE/post-exit telemetry."""
    hl = max(3.0, float(half_life_days or 14.0))
    lam = math.log(2.0) / hl

    cur_tgt = float(current_params.get("target_pct", 25.0) or 25.0)
    cur_sl = float(current_params.get("stop_loss_pct", 20.0) or 20.0)
    cur_trail = float(current_params.get("trailing_sl_pct", 15.0) or 15.0)
    cur_drop = float(current_params.get("pnl_drop_exit_pct", 15.0) or 0.0)
    cur_bo = float(current_params.get("breakout_buffer_pts", 15.0) or 15.0)
    cur_rej = float(current_params.get("rejection_drop_pts", 25.0) or 25.0)

    n = len(trades)
    if n == 0:
        default_drop = 0.0 if bucket_name == "TRENDING" else 15.0
        default_tgt = 25.0 if bucket_name == "TRENDING" else 18.0
        return {
            "bucket": bucket_name,
            "status": "WARMING_UP",
            "ready": False,
            "trades": 0,
            "min_trades": min_trades,
            "win_rate_pct": None,
            "avg_mfe_pct": None,
            "avg_mae_pct": None,
            "avg_time_to_mfe_min": None,
            "avg_post_exit_15m_pct": None,
            "params": {
                "target_pct": default_tgt,
                "stop_loss_pct": 20.0,
                "trailing_sl_pct": 15.0 if bucket_name == "TRENDING" else 12.0,
                "pnl_drop_exit_pct": default_drop,
                "breakout_buffer_pts": cur_bo,
                "rejection_drop_pts": cur_rej,
            },
            "recommendations": [],
            "note": f"Warming up (0/{min_trades} closed {bucket_name.lower()} trades).",
        }

    win_mfes: list[float] = []
    win_mfe_w: list[float] = []
    win_maes: list[float] = []
    win_mae_w: list[float] = []
    all_mfes: list[float] = []
    all_maes: list[float] = []
    mfe_times: list[float] = []
    post_exit_vals: list[float] = []
    profit_lock_post: list[float] = []
    trail_post: list[float] = []
    win_givebacks: list[float] = []
    bo_rej_total = 0
    bo_rej_losses = 0
    wins = 0

    for t in trades:
        pnl = float(t.get("realized_pnl", 0.0) or 0.0)
        entry_px = float(t.get("entry_price", 0.0) or 0.0)
        exit_px = float(t.get("exit_price", 0.0) or 0.0)
        realized_pct = ((exit_px - entry_px) / entry_px * 100.0) if (entry_px > 0 and exit_px > 0) else 0.0
        age = _parse_iso_days_ago(t.get("closed_at") or t.get("opened_at"), now_dt)
        w = math.exp(-lam * age)

        mfe = t.get("mfe_pct")
        mae = t.get("mae_pct")
        t_mfe = t.get("time_to_mfe_min")
        pe15 = t.get("post_exit_15m_pct")
        exit_ev = str(t.get("exit_event") or "").upper()
        ctx = t.get("entry_context") if isinstance(t.get("entry_context"), dict) else {}
        sig_kind = str(ctx.get("signal_kind") or "").upper()

        if mfe is not None and math.isfinite(float(mfe)):
            all_mfes.append(float(mfe))
        if mae is not None and math.isfinite(float(mae)):
            all_maes.append(float(mae))
        if t_mfe is not None and math.isfinite(float(t_mfe)):
            mfe_times.append(float(t_mfe))
        if pe15 is not None and math.isfinite(float(pe15)):
            post_exit_vals.append(float(pe15))
            if exit_ev == "PROFIT_LOCK":
                profit_lock_post.append(float(pe15))
            elif exit_ev in ("TRAIL_SL", "SL_HIT", "TRAILING_SL"):
                trail_post.append(float(pe15))

        if pnl > 0:
            wins += 1
            if mfe is not None and math.isfinite(float(mfe)) and float(mfe) > 0:
                win_mfes.append(float(mfe))
                win_mfe_w.append(w)
                win_givebacks.append(max(0.0, float(mfe) - realized_pct))
            if mae is not None and math.isfinite(float(mae)):
                win_maes.append(abs(min(0.0, float(mae))))
                win_mae_w.append(w)

        if sig_kind in ("BREAKOUT", "REJECTION", "ORB_BREAKOUT_CE", "ORB_BREAKDOWN_PE", "FAILED_BREAKOUT_PE", "FAILED_BREAKDOWN_CE"):
            bo_rej_total += 1
            if pnl <= 0:
                bo_rej_losses += 1

    wr_pct = round((wins / max(1, n)) * 100.0, 1)
    avg_mfe = round(sum(all_mfes) / len(all_mfes), 1) if all_mfes else None
    avg_mae = round(sum(all_maes) / len(all_maes), 1) if all_maes else None
    avg_t_mfe = round(sum(mfe_times) / len(mfe_times), 1) if mfe_times else None
    avg_post15 = round(sum(post_exit_vals) / len(post_exit_vals), 1) if post_exit_vals else None

    ready = n >= min_trades
    recs: list[dict[str, Any]] = []

    # 1. Target % from 68th percentile of winning trades' MFE
    q68_mfe = _weighted_quantile(win_mfes, win_mfe_w, 0.68)
    raw_tgt = q68_mfe if q68_mfe is not None else (25.0 if bucket_name == "TRENDING" else 18.0)
    sug_tgt = _damp_and_clamp(cur_tgt, raw_tgt, 15.0, 35.0) if ready else cur_tgt
    recs.append({
        "param": "target_pct",
        "label": "Target %",
        "current": round(cur_tgt, 1),
        "suggested": sug_tgt,
        "raw_target": round(max(15.0, min(35.0, raw_tgt)), 1),
        "delta": round(sug_tgt - cur_tgt, 1),
        "changed": ready and abs(sug_tgt - cur_tgt) >= 0.5,
        "reason": (
            f"68th-pct winning MFE is +{q68_mfe:.1f}% across {len(win_mfes)} winners (clamped 15–35%, 25% damped)."
            if q68_mfe is not None
            else "Insufficient winning MFE telemetry yet."
        ),
    })

    # 2. Stop Loss % from 80th percentile of winning trades' MAE * 1.12
    q80_mae = _weighted_quantile(win_maes, win_mae_w, 0.80)
    raw_sl = (q80_mae * 1.12) if (q80_mae is not None and q80_mae > 1.0) else cur_sl
    sug_sl = _damp_and_clamp(cur_sl, raw_sl, 12.0, 25.0) if ready else cur_sl
    recs.append({
        "param": "stop_loss_pct",
        "label": "Stop Loss %",
        "current": round(cur_sl, 1),
        "suggested": sug_sl,
        "raw_target": round(max(12.0, min(25.0, raw_sl)), 1),
        "delta": round(sug_sl - cur_sl, 1),
        "changed": ready and abs(sug_sl - cur_sl) >= 0.5,
        "reason": (
            f"80th-pct winning MAE drawdown is -{q80_mae:.1f}% (+12% cushion → {max(12.0, min(25.0, raw_sl)):.1f}%, clamped 12–25%)."
            if q80_mae is not None and q80_mae > 1.0
            else "Insufficient winning MAE drawdown telemetry yet."
        ),
    })

    # 3. Trailing SL % from MFE giveback & post-exit continuation
    avg_giveback = (sum(win_givebacks) / len(win_givebacks)) if win_givebacks else 0.0
    avg_trail_post = (sum(trail_post) / len(trail_post)) if trail_post else 0.0
    if avg_giveback > 10.0:
        raw_trail = max(8.0, cur_trail - 3.0)
        trail_reason = f"Winners gave back avg {avg_giveback:.1f}% from peak MFE → tighten trail slightly."
    elif len(trail_post) >= 3 and avg_trail_post >= 8.0:
        raw_trail = min(18.0, cur_trail + 2.0)
        trail_reason = f"Stopped trades continued +{avg_trail_post:.1f}% 15m post-exit → widen trail slightly."
    else:
        raw_trail = cur_trail
        trail_reason = f"Giveback ({avg_giveback:.1f}%) within balanced range."
    sug_trail = _damp_and_clamp(cur_trail, raw_trail, 8.0, 18.0) if ready else cur_trail
    recs.append({
        "param": "trailing_sl_pct",
        "label": "Trailing SL %",
        "current": round(cur_trail, 1),
        "suggested": sug_trail,
        "raw_target": round(max(8.0, min(18.0, raw_trail)), 1),
        "delta": round(sug_trail - cur_trail, 1),
        "changed": ready and abs(sug_trail - cur_trail) >= 0.5,
        "reason": trail_reason,
    })

    # 4. Profit Drop Exit % (0% in TRENDING when exits leave profit on table; 15-20% in RANGE_BOUND)
    avg_pl_post = (sum(profit_lock_post) / len(profit_lock_post)) if profit_lock_post else (avg_post15 or 0.0)
    if bucket_name == "TRENDING":
        if avg_pl_post >= 6.0 or avg_giveback >= 8.0 or (q68_mfe is not None and q68_mfe >= 22.0):
            sug_drop = 0.0 if ready else cur_drop
            drop_reason = f"Trending regime (avg MFE +{avg_mfe or 0:.1f}%, post-exit +{avg_pl_post:.1f}%) → disable Profit Drop Exit (0%) so stepped Trailing SL rides trends."
        else:
            sug_drop = _damp_and_clamp(cur_drop if cur_drop > 0 else 18.0, 20.0, 15.0, 25.0) if ready else cur_drop
            drop_reason = "Moderate trend extensions → keep wide 20% Profit Drop Exit."
    else:
        raw_drop = 15.0 if (avg_mfe is not None and avg_mfe < 18.0) else 20.0
        sug_drop = _damp_and_clamp(cur_drop if cur_drop > 0 else 15.0, raw_drop, 15.0, 25.0) if ready else cur_drop
        drop_reason = f"Range-bound regime (avg MFE +{avg_mfe or 0:.1f}%) → lock gains with {sug_drop:.0f}% Profit Drop Exit before mean-reversion."
    recs.append({
        "param": "pnl_drop_exit_pct",
        "label": "Profit Drop Exit %",
        "current": round(cur_drop, 1),
        "suggested": sug_drop,
        "raw_target": sug_drop,
        "delta": round(sug_drop - cur_drop, 1),
        "changed": ready and abs(sug_drop - cur_drop) >= 0.5,
        "reason": drop_reason,
    })

    # 5. Breakout Buffer & Rejection Drop Pts from false-breakout/rejection rate
    false_rate = (bo_rej_losses / bo_rej_total) if bo_rej_total >= 4 else None
    if false_rate is not None and false_rate > 0.45:
        raw_bo = cur_bo * 1.12
        raw_rej = cur_rej * 1.12
        buf_reason = f"False breakout/rejection rate is {false_rate * 100:.0f}% ({bo_rej_losses}/{bo_rej_total}) → widen buffers ~10%."
    elif false_rate is not None and false_rate < 0.30:
        raw_bo = cur_bo * 0.95
        raw_rej = cur_rej * 0.95
        buf_reason = f"Clean breakout/rejection hit rate ({(1 - false_rate) * 100:.0f}%) → slight buffer refinement."
    else:
        raw_bo = cur_bo
        raw_rej = cur_rej
        buf_reason = "Breakout/rejection buffers well calibrated."
    sug_bo = _damp_and_clamp(cur_bo, raw_bo, 8.0, 30.0) if ready else cur_bo
    sug_rej = _damp_and_clamp(cur_rej, raw_rej, 10.0, 40.0) if ready else cur_rej
    recs.append({
        "param": "breakout_buffer_pts",
        "label": "Breakout Buffer (pts)",
        "current": round(cur_bo, 1),
        "suggested": sug_bo,
        "raw_target": round(max(8.0, min(30.0, raw_bo)), 1),
        "delta": round(sug_bo - cur_bo, 1),
        "changed": ready and abs(sug_bo - cur_bo) >= 0.5,
        "reason": buf_reason,
    })
    recs.append({
        "param": "rejection_drop_pts",
        "label": "Rejection Drop (pts)",
        "current": round(cur_rej, 1),
        "suggested": sug_rej,
        "raw_target": round(max(10.0, min(40.0, raw_rej)), 1),
        "delta": round(sug_rej - cur_rej, 1),
        "changed": ready and abs(sug_rej - cur_rej) >= 0.5,
        "reason": buf_reason,
    })

    changed_cnt = sum(1 for r in recs if r["changed"])
    return {
        "bucket": bucket_name,
        "status": "READY" if ready else "WARMING_UP",
        "ready": ready,
        "trades": n,
        "min_trades": min_trades,
        "win_rate_pct": wr_pct,
        "avg_mfe_pct": avg_mfe,
        "avg_mae_pct": avg_mae,
        "avg_time_to_mfe_min": avg_t_mfe,
        "avg_post_exit_15m_pct": avg_post15,
        "params": {
            "target_pct": sug_tgt,
            "stop_loss_pct": sug_sl,
            "trailing_sl_pct": sug_trail,
            "pnl_drop_exit_pct": sug_drop,
            "breakout_buffer_pts": sug_bo,
            "rejection_drop_pts": sug_rej,
        },
        "recommendations": recs,
        "changed_count": changed_cnt,
        "note": (
            f"{n} {bucket_name.lower()} trades (WR {wr_pct:.1f}%, avg MFE +{avg_mfe or 0:.1f}%, avg MAE {avg_mae or 0:.1f}%) · {changed_cnt} param update(s) ready."
            if ready
            else f"Warming up ({n}/{min_trades} closed {bucket_name.lower()} trades; avg MFE +{avg_mfe or 0:.1f}% / MAE {avg_mae or 0:.1f}%)."
        ),
    }


def compute_parameter_recommendations(
    closed_trades: list[dict[str, Any]],
    current_params: Optional[dict[str, Any]] = None,
    half_life_days: float = 14.0,
    min_trades_per_regime: int = 12,
) -> dict[str, Any]:
    """Bounded MFE/MAE/post-exit parameter advisor + Trend/Range dual-profile learner + rollback circuit-breaker."""
    now_dt = datetime.now(timezone.utc)
    cur = dict(current_params or {})
    valid_trades = [t for t in (closed_trades or []) if t.get("status", "CLOSED") == "CLOSED"]

    trend_trades = []
    range_trades = []
    for t in valid_trades:
        ctx = t.get("entry_context") if isinstance(t.get("entry_context"), dict) else {}
        rg = str(ctx.get("regime_state") or "UNKNOWN").upper()
        if rg in ("TRENDING_BULL", "TRENDING_BEAR"):
            trend_trades.append(t)
        else:
            range_trades.append(t)

    overall = _compute_bucket_profile("OVERALL", valid_trades, cur, now_dt, half_life_days, min_trades=min_trades_per_regime)
    trend = _compute_bucket_profile("TRENDING", trend_trades, cur, now_dt, half_life_days, min_trades=min_trades_per_regime)
    range_prof = _compute_bucket_profile("RANGE_BOUND", range_trades, cur, now_dt, half_life_days, min_trades=min_trades_per_regime)

    # Automatic rollback circuit-breaker check over most recent 8 closed trades
    recent_8 = valid_trades[:8]
    recent_wins = sum(1 for t in recent_8 if float(t.get("realized_pnl", 0.0) or 0.0) > 0)
    recent_wr = round((recent_wins / len(recent_8)) * 100.0, 1) if recent_8 else None
    recent_5_pnl = round(sum(float(t.get("realized_pnl", 0.0) or 0.0) for t in valid_trades[:5]), 2)
    should_rollback = bool(len(recent_8) >= 8 and recent_wr is not None and recent_wr < 35.0 and recent_5_pnl < 0)
    drift_alert = {
        "should_rollback": should_rollback,
        "recent_trades": len(recent_8),
        "recent_win_rate_pct": recent_wr,
        "recent_5_pnl": recent_5_pnl,
        "note": (
            f"Drift alert: last {len(recent_8)} trades win rate dropped to {recent_wr:.1f}% (last 5 PnL ₹{recent_5_pnl:+,.0f}) — rollback to previous Champion recommended."
            if should_rollback
            else f"Healthy ({len(recent_8)} recent trades" + (f", WR {recent_wr:.1f}%" if recent_wr is not None else "") + ")."
        ),
    }

    return {
        "ready": bool(overall["ready"] or trend["ready"] or range_prof["ready"]),
        "total_trades": len(valid_trades),
        "min_trades": int(min_trades_per_regime),
        "overall": overall,
        "profiles": {
            "trend": trend,
            "range": range_prof,
        },
        "drift_alert": drift_alert,
        "updated_at": now_dt.isoformat(),
    }


def run_learning_cycle(
    symbol: str,
    source: str,
    history_bars: list[dict[str, Any]],
    closed_trades: list[dict[str, Any]],
    previous_state: Optional[dict[str, Any]] = None,
    horizon: int = 1,
    cost_bps: float = 5.0,
    current_params: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Execute all 4 self-learning approaches (WF Champion, Trade Meta-Labeler, Regime Bandit, MFE/MAE Parameter Advisor)."""
    prev = previous_state if isinstance(previous_state, dict) else {}
    now = _now_iso()

    # 1. Walk-Forward Retraining + Champion vs. Challenger
    wf = train_champion_challenger(
        symbol=symbol,
        source=source,
        history_bars=history_bars,
        current_champion=prev.get("champion"),
        horizon=horizon,
        cost_bps=cost_bps,
    )

    # 2. Trade-History Outcome Feedback Meta-Labeler
    fb = train_trade_outcome_model(
        closed_trades=closed_trades,
        prior_model=prev.get("trade_model"),
    )

    # 3. Regime-Aware Strategy Weighting (Contextual Bandit + Decay)
    rw = compute_regime_strategy_weights(closed_trades=closed_trades)

    # 4. Bounded MFE/MAE/Post-Exit Parameter Advisor & Dual Trend/Range Profiles
    pa = compute_parameter_recommendations(
        closed_trades=closed_trades,
        current_params=current_params,
    )

    hist_log = list(prev.get("history_log") or [])
    hist_log.insert(
        0,
        {
            "timestamp": now,
            "wf_decision": wf["decision"],
            "wf_promoted": wf["promoted"],
            "wf_auc": (wf.get("champion") or {}).get("roc_auc"),
            "trade_samples": fb["samples"],
            "trade_promoted": fb["promoted"],
            "paused_cells": rw["paused_count"],
            "advisor_ready": pa["ready"],
            "advisor_changes": pa["overall"].get("changed_count", 0),
        },
    )
    hist_log = hist_log[:20]

    new_state = {
        "symbol": symbol,
        "source": source,
        "champion": wf["champion"],
        "last_walkforward": {
            "decision": wf["decision"],
            "promoted": wf["promoted"],
            "engine_used": wf["engine_used"],
            "challenger": wf["challenger"],
            "note": wf["note"],
            "checked_at": wf["checked_at"],
        },
        "trade_model": fb["model"],
        "last_trade_feedback": {
            "active": fb["active"],
            "samples": fb["samples"],
            "promoted": fb["promoted"],
            "win_rate_pct": fb["win_rate_pct"],
            "oof_accuracy_pct": fb.get("oof_accuracy_pct"),
            "oof_auc": fb.get("oof_auc"),
            "oof_brier": fb.get("oof_brier"),
            "recommended_min_prob": fb["recommended_min_prob"],
            "note": fb["note"],
            "checked_at": fb["checked_at"],
        },
        "regime_weights": rw,
        "param_advisor": pa,
        "history_log": hist_log,
        "last_retrained_at": now,
    }
    return {
        "ok": True,
        "state": new_state,
        "summary": (
            f"{wf['note']} | {fb['note']} | "
            f"Bandit: {rw['total_cells']} cell(s), {rw['paused_count']} paused, {rw['boosted_count']} boosted | "
            f"Advisor: {pa['overall']['note']}"
        ),
    }

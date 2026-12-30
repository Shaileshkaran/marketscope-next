"""Walk-forward ML directional & resistance-hit models with realistic backtesting."""

from __future__ import annotations

import inspect
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from engine.disk_cache import ml_cache_key, ohlcv_fingerprint, read_cache, write_cache
from engine.walk_forward import purged_time_series_splits

warnings.filterwarnings("ignore", category=FutureWarning)
ML_CACHE_TTL_SEC = 21600


def _make_logistic_regression(c_value: float, **kwargs: Any) -> LogisticRegression:
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1.0 / float(c_value), **kwargs)
    return LogisticRegression(C=float(c_value), **kwargs)


FEATURE_LABELS = {
    "ret_1d": "1-Day Return",
    "ret_3d": "3-Day Return",
    "ret_5d": "5-Day Return",
    "ret_10d": "10-Day Return",
    "dist_ema20": "Dist. to EMA 20",
    "dist_ema50": "Dist. to EMA 50",
    "dist_ema200": "Dist. to EMA 200",
    "ema20_50_spread": "EMA 20/50 Spread",
    "rsi_14": "RSI (14)",
    "macd_hist_norm": "MACD Histogram %",
    "bb_pctb": "Bollinger %B",
    "atr_pct": "ATR Volatility %",
    "vol_ratio": "Relative Volume",
    "dist_prev_high20": "Dist. to 20d High",
    "dist_prev_low20": "Dist. to 20d Low",
    "body_ratio": "Candle Body Ratio",
    "upper_wick_ratio": "Upper Wick Ratio",
}


def build_features(df_ind: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal (no look-ahead) features from indicator DataFrame."""
    f = pd.DataFrame(index=df_ind.index)
    close = df_ind["close"].astype(float)
    high = df_ind["high"].astype(float)
    low = df_ind["low"].astype(float)
    open_p = df_ind["open"].astype(float)

    f["ret_1d"] = close.pct_change(1)
    f["ret_3d"] = close.pct_change(3)
    f["ret_5d"] = close.pct_change(5)
    f["ret_10d"] = close.pct_change(10)

    f["dist_ema20"] = (close - df_ind["ema_20"]) / close
    f["dist_ema50"] = (close - df_ind["ema_50"]) / close
    f["dist_ema200"] = (close - df_ind["ema_200"]) / close
    f["ema20_50_spread"] = (df_ind["ema_20"] - df_ind["ema_50"]) / close

    f["rsi_14"] = (df_ind["rsi_14"] - 50.0) / 50.0
    f["macd_hist_norm"] = df_ind["macd_hist"] / close
    f["bb_pctb"] = df_ind["bb_pctb"]
    f["atr_pct"] = df_ind["atr_pct"]
    f["vol_ratio"] = df_ind["vol_ratio"].clip(0.1, 5.0)

    # Prior 20-day high/low (excluding current bar close? Include current bar for live signal, no future bars!)
    rolling_h20 = high.rolling(20).max()
    rolling_l20 = low.rolling(20).min()
    f["dist_prev_high20"] = (rolling_h20 - close) / close
    f["dist_prev_low20"] = (close - rolling_l20) / close

    bar_range = (high - low).replace(0.0, np.nan)
    f["body_ratio"] = ((close - open_p) / bar_range).fillna(0.0).clip(-1.0, 1.0)
    f["upper_wick_ratio"] = ((high - np.maximum(open_p, close)) / bar_range).fillna(0.0).clip(0.0, 1.0)

    return f.replace([np.inf, -np.inf], np.nan)


def _make_models() -> dict[str, Any]:
    return {
        "logistic": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", _make_logistic_regression(0.4, max_iter=1000, random_state=42)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=180,
            max_depth=5,
            min_samples_leaf=8,
            random_state=42,
            n_jobs=1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            random_state=42,
        ),
    }


DISPLAY_NAMES = {
    "logistic": "Logistic Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    try:
        return round(float(roc_auc_score(y_true, y_prob)), 3)
    except Exception:
        return 0.5


def _compute_backtest_metrics(
    dates: list[str],
    closes: np.ndarray,
    forward_rets: np.ndarray,
    probs: np.ndarray,
    horizon: int,
    threshold: float,
    cost_bps: float,
) -> dict[str, Any]:
    """Simulate a non-overlapping walk-forward long-only / flat-or-short-aware directional backtest."""
    cost_rate = cost_bps / 10000.0
    equity = 1.0
    bnh_equity = 1.0
    peak_equity = 1.0
    max_dd = 0.0

    step_returns: list[float] = []
    curve = []
    trades = []
    prev_pos = 0

    # Walk forward in non-overlapping horizon blocks so overlapping returns aren't double-counted
    for i in range(0, len(forward_rets), horizon):
        p = float(probs[i])
        ret = float(forward_rets[i])
        dt = dates[i]

        # Directional rule: Long if P(Up) >= threshold, Short if P(Up) <= (1 - threshold), else Flat
        if p >= threshold:
            pos = 1
        elif p <= (1.0 - threshold):
            pos = -1
        else:
            pos = 0

        turnover = abs(pos - prev_pos)
        net_ret = pos * ret - turnover * cost_rate
        equity *= 1.0 + net_ret
        bnh_equity *= 1.0 + ret

        if equity > peak_equity:
            peak_equity = equity
        dd = (equity - peak_equity) / peak_equity
        if dd < max_dd:
            max_dd = dd

        step_returns.append(net_ret)
        curve.append(
            {
                "date": dt,
                "strategy": round(equity * 100.0, 2),
                "buy_hold": round(bnh_equity * 100.0, 2),
                "drawdown_pct": round(dd * 100.0, 2),
                "signal": "LONG" if pos == 1 else ("SHORT" if pos == -1 else "FLAT"),
            }
        )

        if pos != 0:
            trades.append(
                {
                    "date": dt,
                    "direction": "LONG" if pos == 1 else "SHORT",
                    "prob_up": round(p * 100.0, 1),
                    "entry_price": round(float(closes[i]), 2),
                    "horizon_ret_pct": round(ret * 100.0, 2),
                    "net_pnl_pct": round(net_ret * 100.0, 2),
                    "outcome": "WIN" if net_ret > 0 else "LOSS",
                }
            )
        prev_pos = pos

    arr = np.array(step_returns, dtype=float)
    periods_per_year = 252.0 / max(1, horizon)
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sharpe = float((np.mean(arr) / std) * np.sqrt(periods_per_year)) if std > 1e-8 else 0.0

    wins = [t for t in trades if t["net_pnl_pct"] > 0]
    losses = [t for t in trades if t["net_pnl_pct"] <= 0]
    gross_win = sum(t["net_pnl_pct"] for t in wins)
    gross_loss = abs(sum(t["net_pnl_pct"] for t in losses))
    profit_factor = round(gross_win / gross_loss, 2) if gross_loss > 1e-6 else (9.99 if gross_win > 0 else 0.0)
    win_rate = round((len(wins) / len(trades)) * 100.0, 1) if trades else 0.0

    return {
        "total_return_pct": round((equity - 1.0) * 100.0, 2),
        "buy_hold_return_pct": round((bnh_equity - 1.0) * 100.0, 2),
        "excess_return_pct": round((equity - bnh_equity) * 100.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "sharpe_ratio": round(sharpe, 2),
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "num_trades": len(trades),
        "equity_curve": curve,
        "recent_trades": trades[-18:][::-1],
    }


def run_ml_and_backtest(
    df_ind: pd.DataFrame,
    horizon: int = 1,
    cost_bps: float = 5.0,
    threshold: float = 0.54,
    symbol: str = "",
    cache_ttl_sec: int = ML_CACHE_TTL_SEC,
    bypass_cache: bool = False,
) -> dict[str, Any]:
    """Train walk-forward ML models for direction & resistance touch probability."""
    horizon = int(np.clip(horizon, 1, 10))
    ml_key = None
    if cache_ttl_sec > 0 and len(df_ind) > 0:
        last_date = str(df_ind["date"].iloc[-1])
        last_close = float(df_ind["close"].iloc[-1])
        scope = symbol.strip() if symbol else f"anon|{df_ind['date'].iloc[0]}|{round(float(df_ind['close'].iloc[0]), 2)}"
        ml_key = ml_cache_key(
            symbol=scope,
            last_date=last_date,
            bars_len=len(df_ind),
            last_close=last_close,
            horizon=horizon,
            cost_bps=cost_bps,
            threshold=threshold,
            data_fingerprint=ohlcv_fingerprint(df_ind),
        )
        if not bypass_cache:
            cached = read_cache("ml", ml_key, cache_ttl_sec)
            if cached is not None:
                return {**cached, "cache_hit": True}

    features = build_features(df_ind)

    close = df_ind["close"].astype(float)
    high = df_ind["high"].astype(float)
    low = df_ind["low"].astype(float)

    # Forward return over selected horizon (strictly label only!)
    fwd_ret = close.shift(-horizon) / close - 1.0
    y_dir = (fwd_ret > 0.0).astype(float)

    # Classic Pivot R1 calculated from current bar H/L/C -> tests if future horizon touches R1
    pivot = (high + low + close) / 3.0
    r1 = 2.0 * pivot - low
    future_max_high = pd.concat([high.shift(-k) for k in range(1, horizon + 1)], axis=1).max(axis=1)
    y_res_hit = (future_max_high >= r1).astype(float)

    valid_mask = features.notna().all(axis=1) & fwd_ret.notna() & y_res_hit.notna()
    X_all = features.loc[valid_mask]
    y_all = y_dir.loc[valid_mask].astype(int).values
    y_res_all = y_res_hit.loc[valid_mask].astype(int).values
    ret_all = fwd_ret.loc[valid_mask].values
    dates_all = df_ind.loc[valid_mask, "date"].tolist()
    closes_all = close.loc[valid_mask].values

    # Live feature row (most recent bar where features are complete)
    live_valid = features.dropna()
    if live_valid.empty or len(X_all) < 70:
        return {
            "available": False,
            "reason": f"Need at least 70 clean labeled bars after indicator warm-up for ML walk-forward validation (got {len(X_all)}).",
        }
    X_live = live_valid.iloc[[-1]]
    live_date = str(df_ind.loc[live_valid.index[-1], "date"])

    # Walk-forward CV (no shuffling!)
    n_splits = 5 if len(X_all) >= 220 else 3
    folds = list(
        purged_time_series_splits(
            n_samples=len(X_all),
            n_splits=n_splits,
            purge_bars=horizon,
            min_train_size=max(20, horizon + 10),
        )
    )
    if not folds:
        return {
            "available": False,
            "reason": "Not enough samples for a purged walk-forward validation fold.",
        }
    if any(len(np.unique(y_all[train_idx])) < 2 for train_idx, _ in folds):
        return {
            "available": False,
            "reason": "Purged walk-forward training fold contains only one directional class.",
        }

    model_defs = _make_models()
    model_results: list[dict[str, Any]] = []
    oos_probs_by_model: dict[str, np.ndarray] = {}
    oos_indices_ref: np.ndarray | None = None
    best_model_name = "logistic"
    best_score = -1.0

    for name, template in model_defs.items():
        oof_probs = []
        oof_true = []
        oof_idx = []

        for train_idx, test_idx in folds:
            model = _make_models()[name]
            model.fit(X_all.iloc[train_idx], y_all[train_idx])
            probs = model.predict_proba(X_all.iloc[test_idx])[:, 1]
            oof_probs.append(probs)
            oof_true.append(y_all[test_idx])
            oof_idx.append(test_idx)

        probs_cat = np.concatenate(oof_probs)
        true_cat = np.concatenate(oof_true)
        idx_cat = np.concatenate(oof_idx)
        preds_cat = (probs_cat >= 0.5).astype(int)

        acc = round(float(accuracy_score(true_cat, preds_cat)) * 100.0, 2)
        prec = round(float(precision_score(true_cat, preds_cat, zero_division=0)) * 100.0, 2)
        rec = round(float(recall_score(true_cat, preds_cat, zero_division=0)) * 100.0, 2)
        brier = round(float(brier_score_loss(true_cat, probs_cat)), 4)
        auc = _safe_auc(true_cat, probs_cat)

        # Fit on full labeled history for live probability estimate
        full_model = _make_models()[name]
        full_model.fit(X_all, y_all)
        live_prob_up = float(full_model.predict_proba(X_live)[0, 1])

        bt = _compute_backtest_metrics(
            dates=[dates_all[i] for i in idx_cat],
            closes=closes_all[idx_cat],
            forward_rets=ret_all[idx_cat],
            probs=probs_cat,
            horizon=horizon,
            threshold=threshold,
            cost_bps=cost_bps,
        )

        # Selection metric blends AUC + calibration (1 - brier)
        rank_score = auc - brier * 0.35
        if rank_score > best_score:
            best_score = rank_score
            best_model_name = name

        oos_probs_by_model[name] = probs_cat
        oos_indices_ref = idx_cat

        model_results.append(
            {
                "id": name,
                "name": DISPLAY_NAMES[name],
                "oos_accuracy_pct": acc,
                "precision_pct": prec,
                "recall_pct": rec,
                "roc_auc": auc,
                "brier_score": brier,
                "live_prob_up_pct": round(live_prob_up * 100.0, 1),
                "live_prob_down_pct": round((1.0 - live_prob_up) * 100.0, 1),
                "backtest": {k: v for k, v in bt.items() if k not in ("equity_curve", "recent_trades")},
                "_full_bt": bt,
            }
        )

    # Ensemble average probability (equal weight across 3 diverse models)
    assert oos_indices_ref is not None
    ens_probs = np.mean([oos_probs_by_model[k] for k in model_defs.keys()], axis=0)
    ens_true = y_all[oos_indices_ref]
    ens_preds = (ens_probs >= 0.5).astype(int)
    ens_live_prob = float(np.mean([m["live_prob_up_pct"] for m in model_results]) / 100.0)
    ens_bt = _compute_backtest_metrics(
        dates=[dates_all[i] for i in oos_indices_ref],
        closes=closes_all[oos_indices_ref],
        forward_rets=ret_all[oos_indices_ref],
        probs=ens_probs,
        horizon=horizon,
        threshold=threshold,
        cost_bps=cost_bps,
    )

    # Secondary model: Probability of touching next R1 pivot within horizon
    resistance_folds = [
        (train_idx, test_idx)
        for train_idx, test_idx in folds
        if len(np.unique(y_res_all[train_idx])) >= 2
    ]
    if not resistance_folds:
        return {
            "available": False,
            "reason": "Purged walk-forward folds do not contain both resistance-touch classes.",
        }
    res_clf = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    res_oof_probs = []
    res_oof_true = []
    for train_idx, test_idx in resistance_folds:
        res_clf_fold = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
        res_clf_fold.fit(X_all.iloc[train_idx], y_res_all[train_idx])
        res_oof_probs.append(res_clf_fold.predict_proba(X_all.iloc[test_idx])[:, 1])
        res_oof_true.append(y_res_all[test_idx])
    res_probs_cat = np.concatenate(res_oof_probs)
    res_true_cat = np.concatenate(res_oof_true)
    res_clf.fit(X_all, y_res_all)
    live_res_hit_prob = float(res_clf.predict_proba(X_live)[0, 1])

    # Feature importance from Random Forest fitted on full labeled data
    rf_full = _make_models()["random_forest"]
    rf_full.fit(X_all, y_all)
    importances = sorted(
        [
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "importance_pct": round(float(imp) * 100.0, 1),
            }
            for col, imp in zip(X_all.columns, rf_full.feature_importances_)
        ],
        key=lambda x: -x["importance_pct"],
    )[:10]

    # Pick directional bias label with calibrated neutrality band
    if ens_live_prob >= threshold:
        ml_bias = "Bullish Edge"
    elif ens_live_prob <= (1.0 - threshold):
        ml_bias = "Bearish Edge"
    else:
        ml_bias = "Neutral / Coin-Flip Zone"

    # Honest statistical reliability warnings
    ens_auc = _safe_auc(ens_true, ens_probs)
    ens_acc = round(float(accuracy_score(ens_true, ens_preds)) * 100.0, 2)
    warnings: list[str] = []
    if len(X_all) < 250:
        warnings.append(f"Limited sample ({len(X_all)} labeled bars). Larger histories (500+ bars) reduce variance.")
    if ens_auc < 0.53:
        warnings.append(
            f"Weak directional separation out-of-sample (Ensemble AUC {ens_auc:.3f}). Treat directional probabilities as low-confidence."
        )
    if ens_bt["num_trades"] < 15:
        warnings.append(
            f"Only {ens_bt['num_trades']} non-overlapping backtest trades triggered at threshold {threshold:.2f}."
        )

    best_entry = next(m for m in model_results if m["id"] == best_model_name)
    active_bt = ens_bt

    # Strip private helper key before JSON serialization
    clean_models = [{k: v for k, v in m.items() if k != "_full_bt"} for m in model_results]

    result = {
        "available": True,
        "horizon_days": horizon,
        "cost_bps": cost_bps,
        "signal_threshold": threshold,
        "live_signal_date": live_date,
        "labeled_samples": int(len(X_all)),
        "oos_samples": int(len(oos_indices_ref)),
        "cv_folds": n_splits,
        "base_rate_up_pct": round(float(np.mean(y_all)) * 100.0, 1),
        "ensemble": {
            "name": "3-Model Ensemble",
            "live_prob_up_pct": round(ens_live_prob * 100.0, 1),
            "live_prob_down_pct": round((1.0 - ens_live_prob) * 100.0, 1),
            "bias": ml_bias,
            "oos_accuracy_pct": ens_acc,
            "roc_auc": ens_auc,
            "brier_score": round(float(brier_score_loss(ens_true, ens_probs)), 4),
            "best_single_model": best_entry["name"],
        },
        "resistance_hit_model": {
            "target_label": f"High touches Daily Pivot R1 within {horizon}d",
            "live_prob_hit_pct": round(live_res_hit_prob * 100.0, 1),
            "base_rate_hit_pct": round(float(np.mean(y_res_all)) * 100.0, 1),
            "oos_accuracy_pct": round(float(accuracy_score(res_true_cat, (res_probs_cat >= 0.5).astype(int))) * 100.0, 1),
            "roc_auc": _safe_auc(res_true_cat, res_probs_cat),
        },
        "models": clean_models,
        "backtest": active_bt,
        "feature_importance": importances,
        "warnings": warnings,
    }
    if ml_key and cache_ttl_sec > 0:
        write_cache("ml", ml_key, result, max_files=160)
    return result

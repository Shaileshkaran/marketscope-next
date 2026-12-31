"""Purged & embargoed day-based walk-forward CV and post-fee trading metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

from engine.tick_dl.config import ValidationConfig
from engine.tick_dl.labeling import WindowSample


@dataclass
class WalkForwardFold:
    fold_id: int
    train_days: List[str]
    val_days: List[str]
    test_days: List[str]
    train_idx: List[int]
    val_idx: List[int]
    test_idx: List[int]


def _purge_indices(
    candidate_idx: List[int],
    blocked_idx: List[int],
    samples: Sequence[WindowSample],
    embargo_bars: int,
) -> List[int]:
    """Remove any candidate sample whose label interval overlaps blocked windows on the same day."""
    if not blocked_idx:
        return candidate_idx
    blocked_ranges: Dict[str, List[tuple[int, int]]] = {}
    for bi in blocked_idx:
        s = samples[bi]
        blocked_ranges.setdefault(s.day_key, []).append((s.start_idx - embargo_bars, s.horizon_end_idx + embargo_bars))
    kept: List[int] = []
    for ci in candidate_idx:
        s = samples[ci]
        ranges = blocked_ranges.get(s.day_key)
        if not ranges:
            kept.append(ci)
            continue
        overlaps = any(not (s.horizon_end_idx < lo or s.start_idx > hi) for lo, hi in ranges)
        if not overlaps:
            kept.append(ci)
    return kept


def make_purged_walk_forward_folds(
    samples: Sequence[WindowSample],
    cfg: ValidationConfig,
) -> List[WalkForwardFold]:
    """Build strictly chronological expanding walk-forward folds with day-level embargo."""
    days = sorted({s.day_key for s in samples})
    min_tr = max(2, cfg.min_train_days)
    v_len = max(1, cfg.val_days)
    t_len = max(1, cfg.test_days)
    emb = max(0, cfg.embargo_days)

    if len(days) < min_tr + emb + v_len + emb + t_len:
        # Relax gracefully for small demo datasets so users can still run smoke evals
        if len(days) < 4:
            return []
        t_len = 1
        v_len = 1
        emb = 0
        min_tr = max(2, len(days) - 2)

    day_to_indices: Dict[str, List[int]] = {}
    for idx, s in enumerate(samples):
        day_to_indices.setdefault(s.day_key, []).append(idx)

    folds: List[WalkForwardFold] = []
    fold_id = 0
    tr_end = min_tr
    while tr_end + emb + v_len + emb + t_len <= len(days):
        tr_days = days[:tr_end]
        va_start = tr_end + emb
        va_days = days[va_start : va_start + v_len]
        te_start = va_start + v_len + emb
        te_days = days[te_start : te_start + t_len]

        raw_tr = [i for d in tr_days for i in day_to_indices[d]]
        raw_va = [i for d in va_days for i in day_to_indices[d]]
        raw_te = [i for d in te_days for i in day_to_indices[d]]

        clean_tr = _purge_indices(raw_tr, raw_va + raw_te, samples, cfg.embargo_bars)
        clean_va = _purge_indices(raw_va, raw_te, samples, cfg.embargo_bars)

        if clean_tr and clean_va and raw_te:
            folds.append(
                WalkForwardFold(
                    fold_id=fold_id,
                    train_days=tr_days,
                    val_days=va_days,
                    test_days=te_days,
                    train_idx=clean_tr,
                    val_idx=clean_va,
                    test_idx=raw_te,
                )
            )
            fold_id += 1
        tr_end += t_len

    return folds


def evaluate_predictions(
    samples: Sequence[WindowSample],
    probs: Sequence[Sequence[float]],  # shape [N, 3] for [CHOP, UP, DOWN]
    prob_threshold: float = 0.48,
    round_trip_fee_bps: float = 1.5,
) -> Dict[str, float]:
    """Compute classification calibration (Brier/logloss) and post-fee trading expectancy."""
    n = len(samples)
    if n == 0 or len(probs) != n:
        return {"n_samples": 0, "accuracy": 0.0, "brier": 1.0, "log_loss": 1.1, "trades": 0, "win_rate": 0.0, "net_expectancy_bps": 0.0, "profit_factor": 0.0}

    correct = 0
    brier_sum = 0.0
    logloss_sum = 0.0
    fee_ret = round_trip_fee_bps / 10_000.0

    trade_rets: List[float] = []
    wins = 0
    gross_win = 0.0
    gross_loss = 0.0

    # Non-overlapping simulated entries per day to avoid double-counting overlapping windows
    busy_until: Dict[str, int] = {}

    for s, p in zip(samples, probs):
        p0, p1, p2 = float(p[0]), float(p[1]), float(p[2])
        pred = 0 if (p0 >= p1 and p0 >= p2) else (1 if p1 >= p2 else 2)
        if pred == s.label:
            correct += 1

        y0, y1, y2 = (1.0 if s.label == 0 else 0.0), (1.0 if s.label == 1 else 0.0), (1.0 if s.label == 2 else 0.0)
        brier_sum += (p0 - y0) ** 2 + (p1 - y1) ** 2 + (p2 - y2) ** 2
        py = max(1e-7, min(1.0, [p0, p1, p2][s.label]))
        logloss_sum += -math.log(py)

        # Trading simulation (UP=long, DOWN=short) with fee deduction & overlap lock
        if s.end_idx <= busy_until.get(s.day_key, -1):
            continue
        if p1 >= prob_threshold and p1 > p2 and p1 > p0:
            net_r = s.barrier_ret - fee_ret
            busy_until[s.day_key] = s.horizon_end_idx
        elif p2 >= prob_threshold and p2 > p1 and p2 > p0:
            net_r = (-s.barrier_ret) - fee_ret
            busy_until[s.day_key] = s.horizon_end_idx
        else:
            continue

        trade_rets.append(net_r)
        if net_r > 0:
            wins += 1
            gross_win += net_r
        else:
            gross_loss += abs(net_r)

    n_trades = len(trade_rets)
    win_rate = (wins / n_trades) if n_trades else 0.0
    net_exp_bps = (sum(trade_rets) / n_trades * 10_000.0) if n_trades else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 1e-12 else (99.0 if gross_win > 0 else 0.0)

    return {
        "n_samples": n,
        "accuracy": round(correct / n, 4),
        "brier": round(brier_sum / n, 4),
        "log_loss": round(logloss_sum / n, 4),
        "trades": n_trades,
        "win_rate": round(win_rate, 4),
        "net_expectancy_bps": round(net_exp_bps, 2),
        "profit_factor": round(pf, 3),
        "total_net_bps": round(sum(trade_rets) * 10_000.0, 2),
    }

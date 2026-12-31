"""Triple-barrier labeling and sliding-window builder for tick deep learning.

Labels match `marketscope-next` execution semantics:
  0 = CHOP / TIMEOUT (neither barrier hit cleanly before horizon)
  1 = UP / CE target hit first
  2 = DOWN / PE target hit first
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

from engine.tick_dl.config import LabelConfig
from engine.tick_dl.features import FeatureTable


@dataclass
class WindowSample:
    day_key: str
    start_idx: int
    end_idx: int  # decision bar index t (inclusive)
    horizon_end_idx: int  # last bar touched during labeling (for purging overlaps!)
    ts_end_ms: float
    features: List[List[float]]  # shape [seq_len, n_features]
    label: int  # 0=CHOP, 1=UP/CE, 2=DOWN/PE
    barrier_ret: float  # realized return over barrier touch (signed for spot)
    mfe: float  # max favorable excursion within horizon (long perspective)
    mae: float  # max adverse excursion within horizon (long perspective)
    touch_offset: int  # bars from t to barrier resolution


def _rolling_vol_pct(closes: Sequence[float], end_idx: int, lookback: int = 20) -> float:
    start = max(1, end_idx - lookback + 1)
    rets: List[float] = []
    for i in range(start, end_idx + 1):
        if closes[i - 1] > 0:
            rets.append(math.log(closes[i] / closes[i - 1]))
    if len(rets) < 3:
        return 0.0008
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return math.sqrt(var)


def triple_barrier_label(
    closes: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    decision_idx: int,
    cfg: LabelConfig,
) -> tuple[int, float, float, float, int]:
    """Compute triple-barrier label strictly inside a single trading day."""
    entry = closes[decision_idx]
    max_j = min(len(closes) - 1, decision_idx + cfg.horizon_bars)

    if cfg.use_vol_barriers:
        sigma = _rolling_vol_pct(closes, decision_idx, lookback=min(20, max(5, cfg.seq_len // 2)))
        up_pct = max(cfg.vol_floor_pct, min(cfg.vol_cap_pct, sigma * cfg.vol_mult_up * math.sqrt(max(1, cfg.horizon_bars / 4.0))))
        dn_pct = max(cfg.vol_floor_pct, min(cfg.vol_cap_pct, sigma * cfg.vol_mult_dn * math.sqrt(max(1, cfg.horizon_bars / 4.0))))
    else:
        up_pct = cfg.up_pct
        dn_pct = cfg.dn_pct

    up_lvl = entry * (1.0 + up_pct)
    dn_lvl = entry * (1.0 - dn_pct)
    mfe = 0.0
    mae = 0.0

    for j in range(decision_idx + 1, max_j + 1):
        hi_ret = (highs[j] - entry) / entry
        lo_ret = (lows[j] - entry) / entry
        if hi_ret > mfe:
            mfe = hi_ret
        if lo_ret < mae:
            mae = lo_ret

        hit_up = highs[j] >= up_lvl
        hit_dn = lows[j] <= dn_lvl
        if hit_up and hit_dn:
            # Conservative tie-break: avoid optimistic bias when both hit in same bar
            return cfg.ambiguous_label, (closes[j] - entry) / entry, mfe, mae, j - decision_idx
        if hit_up:
            return 1, up_pct, mfe, mae, j - decision_idx
        if hit_dn:
            return 2, -dn_pct, mfe, mae, j - decision_idx

    timeout_ret = (closes[max_j] - entry) / entry
    return 0, timeout_ret, mfe, mae, max_j - decision_idx


def build_labeled_windows(
    tables_by_day: Dict[str, FeatureTable],
    cfg: LabelConfig,
) -> List[WindowSample]:
    """Build non-crossing-day sliding windows with triple-barrier metadata."""
    samples: List[WindowSample] = []
    seq_len = max(8, cfg.seq_len)
    stride = max(1, cfg.stride)
    horizon = max(1, cfg.horizon_bars)

    for day_key in sorted(tables_by_day.keys()):
        ft = tables_by_day[day_key]
        n = len(ft.bars)
        if n < seq_len + horizon + 1:
            continue
        closes = [b.close for b in ft.bars]
        highs = [b.high for b in ft.bars]
        lows = [b.low for b in ft.bars]

        for end_idx in range(seq_len - 1, n - horizon, stride):
            start_idx = end_idx - seq_len + 1
            label, ret, mfe, mae, offset = triple_barrier_label(closes, highs, lows, end_idx, cfg)
            horizon_end = end_idx + offset
            samples.append(
                WindowSample(
                    day_key=day_key,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    horizon_end_idx=horizon_end,
                    ts_end_ms=ft.bars[end_idx].ts_end_ms,
                    features=[list(r) for r in ft.rows[start_idx : end_idx + 1]],
                    label=label,
                    barrier_ret=ret,
                    mfe=mfe,
                    mae=mae,
                    touch_offset=offset,
                )
            )
    return samples


def summarize_labels(samples: Sequence[WindowSample]) -> Dict[str, object]:
    total = len(samples)
    counts = {0: 0, 1: 0, 2: 0}
    for s in samples:
        counts[s.label] = counts.get(s.label, 0) + 1
    return {
        "total": total,
        "counts": {"chop": counts[0], "up_ce": counts[1], "down_pe": counts[2]},
        "pct": {
            "chop": round(100.0 * counts[0] / total, 2) if total else 0.0,
            "up_ce": round(100.0 * counts[1] / total, 2) if total else 0.0,
            "down_pe": round(100.0 * counts[2] / total, 2) if total else 0.0,
        },
        "days": len({s.day_key for s in samples}),
    }

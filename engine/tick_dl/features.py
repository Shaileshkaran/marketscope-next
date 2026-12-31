"""Stationary microstructure + cross-asset feature builder and leak-free scaler."""

from __future__ import annotations

import datetime
import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from engine.tick_dl.bars import Bar
from engine.tick_dl.config import FeatureConfig, default_feature_names

IST_OFFSET = datetime.timedelta(hours=5, minutes=30)
SESSION_START_SEC = 9 * 3600 + 15 * 60
SESSION_LEN_SEC = (15 * 3600 + 30 * 60) - SESSION_START_SEC


def _mean_std(vals: Sequence[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 1.0
    m = sum(vals) / n
    if n < 2:
        return m, 1.0
    var = sum((v - m) ** 2 for v in vals) / n
    return m, math.sqrt(var) if var > 1e-18 else 1.0


def _clip(x: float, limit: float) -> float:
    if not math.isfinite(x):
        return 0.0
    return max(-limit, min(limit, x))


def _tod_sin_cos(ts_ms: float) -> tuple[float, float]:
    ist = datetime.datetime.fromtimestamp(ts_ms / 1000.0, tz=datetime.timezone.utc).replace(tzinfo=None) + IST_OFFSET
    sec = ist.hour * 3600 + ist.minute * 60 + ist.second
    frac = max(0.0, min(1.0, (sec - SESSION_START_SEC) / SESSION_LEN_SEC))
    ang = 2.0 * math.pi * frac
    return math.sin(ang), math.cos(ang)


@dataclass
class FeatureTable:
    day_key: str
    names: List[str]
    rows: List[List[float]]
    bars: List[Bar]


def extract_features_for_day(
    day_key: str,
    bars: Sequence[Bar],
    cfg: FeatureConfig,
) -> FeatureTable:
    """Extract strictly causal, stationary features for one trading day's bars."""
    names = default_feature_names(cfg.include_cross_asset)
    rows: List[List[float]] = []

    alpha_fast = 2.0 / (max(2, cfg.ema_fast) + 1.0)
    alpha_slow = 2.0 / (max(3, cfg.ema_slow) + 1.0)
    ema_fast = 0.0
    ema_slow = 0.0
    cum_pv = 0.0
    cum_vol = 0.0

    ret_win: deque[float] = deque(maxlen=max(5, cfg.vol_window))
    rv_win: deque[float] = deque(maxlen=max(10, cfg.z_window))
    vv_win: deque[float] = deque(maxlen=max(10, cfg.z_window))
    basis_win: deque[float] = deque(maxlen=max(10, cfg.z_window))
    ov_win: deque[float] = deque(maxlen=max(10, cfg.z_window))

    prev_close: Optional[float] = None
    prev_ce: Optional[float] = None
    prev_pe: Optional[float] = None
    prev_fut: Optional[float] = None
    prev_ce_vol: Optional[float] = None
    prev_pe_vol: Optional[float] = None

    clip_z = cfg.clip_z

    for bar in bars:
        c = bar.close
        if prev_close is None:
            ema_fast = c
            ema_slow = c
            log_ret = 0.0
        else:
            ema_fast = alpha_fast * c + (1.0 - alpha_fast) * ema_fast
            ema_slow = alpha_slow * c + (1.0 - alpha_slow) * ema_slow
            log_ret = math.log(c / prev_close) if prev_close > 0 else 0.0

        w = bar.volume_delta if bar.volume_delta > 0 else float(bar.tick_count)
        cum_pv += bar.vwap * w
        cum_vol += w
        sess_vwap = cum_pv / cum_vol if cum_vol > 0 else c

        ret_win.append(log_ret)
        _, rv = _mean_std(ret_win)
        rv_win.append(rv)
        rv_m, rv_s = _mean_std(rv_win)
        rv_z = _clip((rv - rv_m) / rv_s, clip_z)

        dur_sec = max(0.1, bar.duration_ms / 1000.0)
        log_dt = math.log1p(dur_sec)
        vol_vel = bar.volume_delta / dur_sec
        vv_win.append(vol_vel)
        vv_m, vv_s = _mean_std(vv_win)
        vol_vel_z = _clip((vol_vel - vv_m) / vv_s, clip_z)

        range_pct = (bar.high - bar.low) / max(1e-6, c)
        body_pct = (bar.close - bar.open) / max(1e-6, c)
        spread_bps = (bar.avg_spread / max(1e-6, c)) * 10_000.0

        px_scale = max(1e-5, rv * c)
        vwap_z = _clip((c - sess_vwap) / px_scale, clip_z)
        ema_spread_z = _clip((ema_fast - ema_slow) / px_scale, clip_z)
        tod_sin, tod_cos = _tod_sin_cos(bar.ts_end_ms)

        feat = [
            log_ret,
            log_dt,
            range_pct,
            body_pct,
            spread_bps,
            _clip(bar.micro_skew, 2.0),
            vol_vel_z,
            rv_z,
            vwap_z,
            ema_spread_z,
            tod_sin,
            tod_cos,
        ]

        if cfg.include_cross_asset:
            ce_ltp = bar.aux.get("ce_ltp", 0.0)
            pe_ltp = bar.aux.get("pe_ltp", 0.0)
            fut_ltp = bar.aux.get("fut_ltp", 0.0)
            ce_ret = math.log(ce_ltp / prev_ce) if (ce_ltp > 0 and prev_ce and prev_ce > 0) else 0.0
            pe_ret = math.log(pe_ltp / prev_pe) if (pe_ltp > 0 and prev_pe and prev_pe > 0) else 0.0
            fut_ret = math.log(fut_ltp / prev_fut) if (fut_ltp > 0 and prev_fut and prev_fut > 0) else 0.0

            ce_b, ce_a = bar.aux.get("ce_bid", 0.0), bar.aux.get("ce_ask", 0.0)
            pe_b, pe_a = bar.aux.get("pe_bid", 0.0), bar.aux.get("pe_ask", 0.0)
            ce_spr_bps = ((ce_a - ce_b) / ce_ltp * 10_000.0) if (ce_ltp > 0 and ce_a > ce_b > 0) else 0.0
            pe_spr_bps = ((pe_a - pe_b) / pe_ltp * 10_000.0) if (pe_ltp > 0 and pe_a > pe_b > 0) else 0.0
            opt_skew_ret = ce_ret - pe_ret

            fut_basis = (fut_ltp - c) if fut_ltp > 0 else 0.0
            basis_win.append(fut_basis)
            bm, bs = _mean_std(basis_win)
            fut_basis_z = _clip((fut_basis - bm) / bs, clip_z)

            ce_v = bar.aux.get("ce_vol", 0.0)
            pe_v = bar.aux.get("pe_vol", 0.0)
            d_ce_v = max(0.0, ce_v - prev_ce_vol) if (prev_ce_vol is not None and ce_v >= prev_ce_vol) else 0.0
            d_pe_v = max(0.0, pe_v - prev_pe_vol) if (prev_pe_vol is not None and pe_v >= prev_pe_vol) else 0.0
            opt_vol_ratio = math.log((d_ce_v + 1.0) / (d_pe_v + 1.0))
            ov_win.append(opt_vol_ratio)
            om, os_ = _mean_std(ov_win)
            opt_vol_ratio_z = _clip((opt_vol_ratio - om) / os_, clip_z)

            feat.extend([
                _clip(ce_ret, 0.5),
                _clip(pe_ret, 0.5),
                _clip(fut_ret, 0.05),
                _clip(ce_spr_bps, 500.0),
                _clip(pe_spr_bps, 500.0),
                _clip(opt_skew_ret, 0.5),
                fut_basis_z,
                opt_vol_ratio_z,
            ])

            if ce_ltp > 0:
                prev_ce = ce_ltp
            if pe_ltp > 0:
                prev_pe = pe_ltp
            if fut_ltp > 0:
                prev_fut = fut_ltp
            if ce_v > 0:
                prev_ce_vol = ce_v
            if pe_v > 0:
                prev_pe_vol = pe_v

        rows.append(feat)
        prev_close = c

    return FeatureTable(day_key=day_key, names=names, rows=rows, bars=list(bars))


def extract_features_by_day(
    bars_by_day: Dict[str, List[Bar]],
    cfg: FeatureConfig,
) -> Dict[str, FeatureTable]:
    return {day: extract_features_for_day(day, bars, cfg) for day, bars in sorted(bars_by_day.items())}


@dataclass
class FeatureScaler:
    """Day-safe z-score scaler fitted strictly on training split."""

    names: List[str]
    means: List[float]
    stds: List[float]
    clip_z: float = 6.0

    @classmethod
    def fit(cls, sequences: Sequence[Sequence[Sequence[float]]], names: List[str], clip_z: float = 6.0) -> "FeatureScaler":
        dim = len(names)
        sums = [0.0] * dim
        sq_sums = [0.0] * dim
        count = 0
        for seq in sequences:
            for row in seq:
                count += 1
                for j in range(dim):
                    v = row[j]
                    sums[j] += v
                    sq_sums[j] += v * v
        if count == 0:
            return cls(names=list(names), means=[0.0] * dim, stds=[1.0] * dim, clip_z=clip_z)
        means = [s / count for s in sums]
        stds: List[float] = []
        for j in range(dim):
            var = max(0.0, sq_sums[j] / count - means[j] ** 2)
            stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
        return cls(names=list(names), means=means, stds=stds, clip_z=clip_z)

    def transform_row(self, row: Sequence[float]) -> List[float]:
        return [_clip((row[j] - self.means[j]) / self.stds[j], self.clip_z) for j in range(len(self.means))]

    def transform_sequence(self, seq: Sequence[Sequence[float]]) -> List[List[float]]:
        return [self.transform_row(r) for r in seq]

    def to_dict(self) -> Dict[str, object]:
        return {"names": self.names, "means": self.means, "stds": self.stds, "clip_z": self.clip_z}

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "FeatureScaler":
        return cls(
            names=[str(x) for x in data["names"]],  # type: ignore[index]
            means=[float(x) for x in data["means"]],  # type: ignore[index]
            stds=[float(x) for x in data["stds"]],  # type: ignore[index]
            clip_z=float(data.get("clip_z", 6.0)),  # type: ignore[arg-type]
        )

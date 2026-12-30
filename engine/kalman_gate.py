"""Retuned causal 5m-OHLCV Kalman Filter direction signal (shadow mode).

Uses log-price local linear trend state [level, slope]^T with realistic 5m NIFTY
log-return noise variance (r_meas=5e-7, q_level=2e-7, q_slope=5e-8) and hysteresis
deadband (z_entry=0.35, z_exit=0.15) to avoid whipsaws. Zero external dependencies
(pure stdlib math, <1ms runtime on 180 bars).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class Kalman5mConfig:
    vol_window: int = 12          # 12 x 5m = 60m rolling return volatility
    min_vol_periods: int = 4
    z_entry: float = 0.35         # threshold to enter UP / DOWN
    z_exit: float = 0.15          # hysteresis deadband while holding state
    min_abs_slope_bps: float = 1.5
    q_level: float = 2e-7
    q_slope: float = 5e-8
    r_meas: float = 5e-7


def _sample_std(vals: list[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    return math.sqrt(max(0.0, var))


def compute_kalman_5m_signal(
    bars: Optional[list[dict[str, Any]]],
    live_spot: Optional[float] = None,
    cfg: Optional[Kalman5mConfig] = None,
) -> dict[str, Any]:
    """Run causal 2-state local-linear-trend Kalman filter over 5m bar closes.

    Returns a shadow-mode diagnostic dict (never blocks trades on its own).
    """
    cfg = cfg or Kalman5mConfig()
    if not bars:
        return {
            "enabled": True,
            "mode": "shadow",
            "direction": "WAIT",
            "reason": "NO_5M_BARS",
            "slope_bps": None,
            "vol_bps": None,
            "z_slope": None,
            "bars_used": 0,
        }

    # Build (session_date, close) sequence from 5m bars
    series: list[tuple[str, float]] = []
    for b in bars:
        try:
            c = float(b.get("close") or 0.0)
        except (TypeError, ValueError):
            continue
        if c <= 0 or not math.isfinite(c):
            continue
        dt_str = str(b.get("date") or b.get("ts") or "")
        day = dt_str[:10] if len(dt_str) >= 10 else "session"
        series.append((day, c))

    if live_spot is not None and series:
        try:
            ls = float(live_spot)
            if ls > 0 and math.isfinite(ls):
                # Overlay live WS spot onto the latest forming 5m bar
                series[-1] = (series[-1][0], ls)
        except (TypeError, ValueError):
            pass

    if not series:
        return {
            "enabled": True,
            "mode": "shadow",
            "direction": "WAIT",
            "reason": "NO_VALID_CLOSES",
            "slope_bps": None,
            "vol_bps": None,
            "z_slope": None,
            "bars_used": 0,
        }

    # Keep only the latest session so overnight gaps never corrupt 5m slope
    latest_day = series[-1][0]
    day_series = [(d, c) for d, c in series if d == latest_day]
    if len(day_series) < 2:
        day_series = series[-24:]

    # 2x2 Kalman state x = [x0 (level), x1 (slope)], covariance P = [[p00, p01], [p10, p11]]
    x0, x1 = 0.0, 0.0
    p00, p01, p10, p11 = 0.1, 0.0, 0.0, 0.1
    initialized = False
    prev_state = "WAIT"
    last_log_p: Optional[float] = None
    obs_rets_bps: list[float] = []

    last_slope_bps: Optional[float] = None
    last_vol_bps: Optional[float] = None
    last_z: Optional[float] = None
    last_dir = "WAIT"
    last_reason = "WARMUP_INIT"

    for _, price in day_series:
        y_t = math.log(price)
        if not initialized:
            x0, x1 = y_t, 0.0
            p00, p01, p10, p11 = 1e-4, 0.0, 0.0, 1e-5
            initialized = True
            last_log_p = y_t
            last_slope_bps = 0.0
            last_dir = "WAIT"
            last_reason = "WARMUP_INIT"
            prev_state = "WAIT"
            continue

        # Predict: F = [[1, 1], [0, 1]]
        xp0 = x0 + x1
        xp1 = x1
        pp00 = p00 + p01 + p10 + p11 + cfg.q_level
        pp01 = p01 + p11
        pp10 = p10 + p11
        pp11 = p11 + cfg.q_slope

        # Update: H = [1, 0]
        innov = y_t - xp0
        s_var = pp00 + cfg.r_meas
        k0 = pp00 / s_var
        k1 = pp10 / s_var

        x0 = xp0 + k0 * innov
        x1 = xp1 + k1 * innov

        # P = (I - K H) P_pred
        p00 = (1.0 - k0) * pp00
        p01 = (1.0 - k0) * pp01
        p10 = pp10 - k1 * pp00
        p11 = pp11 - k1 * pp01

        if last_log_p is not None:
            obs_rets_bps.append((y_t - last_log_p) * 1e4)
        last_log_p = y_t

        slope_bps = x1 * 1e4
        last_slope_bps = slope_bps

        if len(obs_rets_bps) < cfg.min_vol_periods:
            last_dir = "WAIT"
            last_reason = "VOL_WARMUP"
            prev_state = "WAIT"
            continue

        sigma_bps = _sample_std(obs_rets_bps[-cfg.vol_window :])
        last_vol_bps = sigma_bps
        if not math.isfinite(sigma_bps) or sigma_bps <= 1e-6:
            last_dir = "WAIT"
            last_reason = "ZERO_VOL"
            prev_state = "WAIT"
            continue

        z = slope_bps / sigma_bps
        last_z = z
        abs_slope_ok = abs(slope_bps) >= cfg.min_abs_slope_bps

        if prev_state == "WAIT":
            if z >= cfg.z_entry and abs_slope_ok:
                state, reason = "UP", "OK_UP"
            elif z <= -cfg.z_entry and abs_slope_ok:
                state, reason = "DOWN", "OK_DOWN"
            else:
                state, reason = "WAIT", "DEADBAND"
        elif prev_state == "UP":
            if z >= cfg.z_exit and abs_slope_ok:
                state, reason = "UP", "HOLD_UP"
            elif z <= -cfg.z_entry and abs_slope_ok:
                state, reason = "DOWN", "FLIP_DOWN"
            else:
                state, reason = "WAIT", "EXIT_UP_TO_WAIT"
        else:
            if z <= -cfg.z_exit and abs_slope_ok:
                state, reason = "DOWN", "HOLD_DOWN"
            elif z >= cfg.z_entry and abs_slope_ok:
                state, reason = "UP", "FLIP_UP"
            else:
                state, reason = "WAIT", "EXIT_DOWN_TO_WAIT"

        last_dir = state
        last_reason = reason
        prev_state = state

    return {
        "enabled": True,
        "mode": "shadow",
        "direction": last_dir,
        "reason": last_reason,
        "slope_bps": round(last_slope_bps, 2) if last_slope_bps is not None else None,
        "vol_bps": round(last_vol_bps, 2) if last_vol_bps is not None else None,
        "z_slope": round(last_z, 2) if last_z is not None else None,
        "bars_used": len(day_series),
    }

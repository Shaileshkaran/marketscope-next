"""Linear and non-linear slope estimators (pure stdlib, fast)."""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Optional, Tuple


def _solve_linear_system(a: List[List[float]], b: List[float]) -> Optional[List[float]]:
    """Gaussian elimination with partial pivoting for small dense systems."""
    m = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(m):
        pivot = max(range(col, m), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-12:
            return None
        mat[col], mat[pivot] = mat[pivot], mat[col]
        div = mat[col][col]
        for j in range(col, m + 1):
            mat[col][j] /= div
        for r in range(m):
            if r == col:
                continue
            factor = mat[r][col]
            for j in range(col, m + 1):
                mat[r][j] -= factor * mat[col][j]
    return [mat[i][m] for i in range(m)]


def _poly_fit(t: List[float], y: List[float], deg: int) -> Tuple[List[float], List[float], float]:
    """Fit polynomial of degree `deg` on centered/scaled time t in [0, 1]. Returns (coeffs, fitted, R²)."""
    n = len(y)
    m = deg + 1
    ata = [[0.0] * m for _ in range(m)]
    atb = [0.0] * m
    for ti, yi in zip(t, y):
        pows = [ti ** k for k in range(2 * deg + 1)]
        for i in range(m):
            atb[i] += pows[i] * yi
            for j in range(m):
                ata[i][j] += pows[i + j]
    # Tiny ridge term for numerical stability on flat series
    for i in range(1, m):
        ata[i][i] += 1e-10
    coeffs = _solve_linear_system(ata, atb) or [sum(y) / n] + [0.0] * deg
    fitted = [sum(coeffs[k] * (ti ** k) for k in range(m)) for ti in t]
    mean_y = sum(y) / n
    ss_tot = sum((yi - mean_y) ** 2 for yi in y)
    ss_res = sum((yi - fi) ** 2 for yi, fi in zip(y, fitted))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return coeffs, fitted, r2


def _theil_sen_slope(x_min: List[float], y: List[float], max_pairs: int = 1200) -> float:
    """Robust median pairwise slope (subsampled deterministically for large N)."""
    n = len(y)
    step = max(1, n // 50)
    idx = list(range(0, n, step))
    slopes: List[float] = []
    for a_i in range(len(idx)):
        i = idx[a_i]
        for b_i in range(a_i + 1, len(idx)):
            j = idx[b_i]
            dx = x_min[j] - x_min[i]
            if dx > 1e-6:
                slopes.append((y[j] - y[i]) / dx)
                if len(slopes) >= max_pairs:
                    break
        if len(slopes) >= max_pairs:
            break
    return statistics.median(slopes) if slopes else 0.0


def _kernel_local_linear_end_slope(x_min: List[float], y: List[float]) -> Tuple[float, float]:
    """Gaussian-weighted local linear regression slope at the latest point."""
    x_end = x_min[-1]
    span = max(1e-3, x_end - x_min[0])
    bw = max(span * 0.16, 1e-3)
    s0 = s1 = s2 = sy = sxy = 0.0
    for xi, yi in zip(x_min, y):
        u = (xi - x_end) / bw
        if u < -4.0:
            continue
        w = math.exp(-0.5 * u * u)
        dx = xi - x_end
        s0 += w
        s1 += w * dx
        s2 += w * dx * dx
        sy += w * yi
        sxy += w * dx * yi
    denom = s0 * s2 - s1 * s1
    if abs(denom) < 1e-12:
        return 0.0, y[-1]
    slope = (s0 * sxy - s1 * sy) / denom
    intercept = (sy - slope * s1) / s0
    return slope, intercept


def _piecewise_two_segment(x_min: List[float], y: List[float]) -> Dict[str, Any]:
    """Find best 2-segment continuous hinge breakpoint minimizing SSE."""
    n = len(y)
    if n < 30:
        return {"breakpoint_pct": 50.0, "slope_1_pts_per_min": 0.0, "slope_2_pts_per_min": 0.0, "r2": 0.0}
    mean_y = sum(y) / n
    ss_tot = sum((yi - mean_y) ** 2 for yi in y)
    best = None
    candidates = [int(n * f) for f in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]
    for k in candidates:
        bk = x_min[k]
        # Model: y = a + b1*(x-bk) + b2*max(0, x-bk)
        ata = [[0.0] * 3 for _ in range(3)]
        atb = [0.0] * 3
        for xi, yi in zip(x_min, y):
            d = xi - bk
            f = [1.0, d, d if d > 0 else 0.0]
            for i in range(3):
                atb[i] += f[i] * yi
                for j in range(3):
                    ata[i][j] += f[i] * f[j]
        c = _solve_linear_system(ata, atb)
        if not c:
            continue
        sse = 0.0
        for xi, yi in zip(x_min, y):
            d = xi - bk
            pred = c[0] + c[1] * d + c[2] * (d if d > 0 else 0.0)
            sse += (yi - pred) ** 2
        if best is None or sse < best[0]:
            best = (sse, k, c[1], c[1] + c[2])
    if best is None:
        return {"breakpoint_pct": 50.0, "slope_1_pts_per_min": 0.0, "slope_2_pts_per_min": 0.0, "r2": 0.0}
    sse, k, s1, s2 = best
    r2 = (1.0 - sse / ss_tot) if ss_tot > 1e-12 else 0.0
    return {
        "breakpoint_idx": k,
        "breakpoint_pct": round(100.0 * k / max(1, n - 1), 1),
        "slope_1_pts_per_min": round(s1, 4),
        "slope_2_pts_per_min": round(s2, 4),
        "r2": round(r2, 4),
    }


def _ols_simple(x_min: List[float], y: List[float]) -> Dict[str, Any]:
    n = len(y)
    mx = sum(x_min) / n
    my = sum(y) / n
    sxx = sum((xi - mx) ** 2 for xi in x_min)
    if sxx <= 1e-12:
        return {"slope": 0.0, "intercept": my, "r2": 0.0, "t_stat": 0.0, "fitted": [my] * n}
    sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(x_min, y))
    slope = sxy / sxx
    intercept = my - slope * mx
    fitted = [intercept + slope * xi for xi in x_min]
    ss_res = sum((yi - fi) ** 2 for yi, fi in zip(y, fitted))
    ss_tot = sum((yi - my) ** 2 for yi in y)
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    se = math.sqrt(max(0.0, ss_res / max(1, n - 2)) / sxx)
    t_stat = (slope / se) if se > 1e-12 else 0.0
    return {"slope": slope, "intercept": intercept, "r2": r2, "t_stat": t_stat, "fitted": fitted}


def compute_all_slopes(prices: List[float], times_ms: List[float]) -> Dict[str, Any]:
    t0 = times_ms[0]
    x_min = [max(0.0, (t - t0) / 60000.0) for t in times_ms]
    span_min = max(1e-3, x_min[-1])
    t_norm = [x / span_min for x in x_min]

    ols = _ols_simple(x_min, prices)
    ts_slope = _theil_sen_slope(x_min, prices)

    # Exponential (log-price) slope: % per minute
    log_p = [math.log(max(1e-6, p)) for p in prices]
    ols_log = _ols_simple(x_min, log_p)

    # Quadratic & Cubic polynomial fits (convert derivative at end back to pts/min)
    c2, fit2, r2_2 = _poly_fit(t_norm, prices, 2)
    c3, _fit3, r2_3 = _poly_fit(t_norm, prices, 3)
    quad_end_slope = (c2[1] + 2.0 * c2[2]) / span_min
    quad_curvature = (2.0 * c2[2]) / (span_min * span_min)
    cubic_end_slope = (c3[1] + 2.0 * c3[2] + 3.0 * c3[3]) / span_min

    # Kernel local linear slope at latest timestamp
    kern_slope, _kern_val = _kernel_local_linear_end_slope(x_min, prices)

    # Piecewise 2-segment continuous hinge
    pw = _piecewise_two_segment(x_min, prices)

    # Rolling short / medium / long OLS window slopes (pts/min)
    rolling = {}
    n = len(prices)
    for label, frac in (("short_15pct", 0.15), ("medium_35pct", 0.35), ("long_70pct", 0.70)):
        w = max(12, int(n * frac))
        if w < n:
            r = _ols_simple(x_min[-w:], prices[-w:])
            rolling[label] = {"points": w, "slope_pts_per_min": round(r["slope"], 4), "r2": round(r["r2"], 4)}

    direction = "UP" if ols["slope"] > 0 and kern_slope > 0 else ("DOWN" if ols["slope"] < 0 and kern_slope < 0 else "MIXED")

    return {
        "consensus_direction": direction,
        "linear": {
            "ols_pts_per_min": round(ols["slope"], 4),
            "ols_r2": round(ols["r2"], 4),
            "ols_t_stat": round(ols["t_stat"], 2),
            "theil_sen_pts_per_min": round(ts_slope, 4),
            "log_pct_per_min": round(ols_log["slope"] * 100.0, 5),
            "log_r2": round(ols_log["r2"], 4),
        },
        "nonlinear": {
            "quadratic_end_pts_per_min": round(quad_end_slope, 4),
            "quadratic_curvature": round(quad_curvature, 5),
            "quadratic_r2": round(r2_2, 4),
            "cubic_end_pts_per_min": round(cubic_end_slope, 4),
            "cubic_r2": round(r2_3, 4),
            "kernel_local_end_pts_per_min": round(kern_slope, 4),
            "piecewise_2seg": pw,
        },
        "rolling": rolling,
        "_ols_fit": ols["fitted"],
        "_poly2_fit": fit2,
    }

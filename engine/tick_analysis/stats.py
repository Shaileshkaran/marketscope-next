"""Descriptive & distributional tick statistics (pure stdlib)."""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List


def _quantile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _moments(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "var": 0.0, "skew": 0.0, "excess_kurt": 0.0}
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / max(1, n - 1)
    std = math.sqrt(max(0.0, var))
    if std <= 1e-12 or n < 3:
        return {"mean": mean, "std": std, "var": var, "skew": 0.0, "excess_kurt": 0.0}
    m3 = sum(((x - mean) / std) ** 3 for x in vals) / n
    m4 = sum(((x - mean) / std) ** 4 for x in vals) / n
    return {"mean": mean, "std": std, "var": var, "skew": m3, "excess_kurt": m4 - 3.0}


def _acf(vals: List[float], max_lag: int = 5) -> List[Dict[str, Any]]:
    n = len(vals)
    if n < max_lag + 3:
        return []
    mean = sum(vals) / n
    denom = sum((x - mean) ** 2 for x in vals)
    if denom <= 1e-18:
        return [{"lag": k, "acf": 0.0} for k in range(1, max_lag + 1)]
    out = []
    for k in range(1, max_lag + 1):
        num = sum((vals[i] - mean) * (vals[i - k] - mean) for i in range(k, n))
        out.append({"lag": k, "acf": round(num / denom, 4)})
    return out


def _hurst_rs(returns: List[float]) -> float:
    """Rescaled-range (R/S) Hurst exponent estimate (0.5=random walk, >0.5=trending, <0.5=mean-reverting)."""
    n = len(returns)
    if n < 32:
        return 0.5
    win_sizes = [w for w in (12, 24, 48, 96, 192) if w <= n // 2]
    if len(win_sizes) < 2:
        win_sizes = [max(8, n // 4), max(16, n // 2)]
    log_w: List[float] = []
    log_rs: List[float] = []
    for w in win_sizes:
        rs_vals: List[float] = []
        for start in range(0, n - w + 1, max(1, w // 2)):
            chunk = returns[start:start + w]
            mu = sum(chunk) / w
            dev = 0.0
            d_min = 0.0
            d_max = 0.0
            for x in chunk:
                dev += (x - mu)
                if dev < d_min:
                    d_min = dev
                if dev > d_max:
                    d_max = dev
            s = math.sqrt(sum((x - mu) ** 2 for x in chunk) / w)
            if s > 1e-12:
                rs_vals.append((d_max - d_min) / s)
        if rs_vals:
            avg_rs = sum(rs_vals) / len(rs_vals)
            if avg_rs > 0:
                log_w.append(math.log(w))
                log_rs.append(math.log(avg_rs))
    if len(log_w) < 2:
        return 0.5
    mx = sum(log_w) / len(log_w)
    my = sum(log_rs) / len(log_rs)
    denom = sum((x - mx) ** 2 for x in log_w)
    if denom <= 1e-12:
        return 0.5
    h = sum((x - mx) * (y - my) for x, y in zip(log_w, log_rs)) / denom
    return round(max(0.05, min(0.95, h)), 3)


def compute_statistics(prices: List[float], returns: List[float], times_ms: List[float]) -> Dict[str, Any]:
    sp = sorted(prices)
    sr = sorted(returns)
    pm = _moments(prices)
    rm = _moments(returns)
    n_r = len(returns)

    # Jarque-Bera normality statistic on log returns
    jb_stat = (n_r / 6.0) * (rm["skew"] ** 2 + 0.25 * (rm["excess_kurt"] ** 2)) if n_r > 4 else 0.0
    # Chi-square(df=2) survival function has exact closed form: exp(-jb / 2)
    jb_pvalue = math.exp(-0.5 * jb_stat) if jb_stat >= 0 else 1.0

    # Annualized volatility estimate based on average bar spacing and 252 × 6.25h NSE year
    dur_sec = max(1.0, (times_ms[-1] - times_ms[0]) / 1000.0)
    avg_dt_sec = dur_sec / max(1, n_r)
    steps_per_year = (252.0 * 6.25 * 3600.0) / max(0.25, avg_dt_sec)
    realized_vol_pct = math.sqrt(sum(r * r for r in returns)) * 100.0
    ann_vol_pct = rm["std"] * math.sqrt(steps_per_year) * 100.0

    total_ret_pct = ((prices[-1] - prices[0]) / max(1e-9, prices[0])) * 100.0
    up_ticks = sum(1 for r in returns if r > 0)
    dn_ticks = sum(1 for r in returns if r < 0)
    hurst = _hurst_rs(returns)
    hurst_label = "Trending" if hurst > 0.56 else ("Mean-Reverting" if hurst < 0.44 else "Random Walk")

    return {
        "count": len(prices),
        "price": {
            "open": round(prices[0], 2),
            "close": round(prices[-1], 2),
            "min": round(sp[0], 2),
            "max": round(sp[-1], 2),
            "range": round(sp[-1] - sp[0], 2),
            "mean": round(pm["mean"], 2),
            "median": round(statistics.median(sp), 2),
            "std": round(pm["std"], 2),
            "change_pts": round(prices[-1] - prices[0], 2),
            "change_pct": round(total_ret_pct, 4),
            "quantiles": {
                "p05": round(_quantile(sp, 0.05), 2),
                "p25": round(_quantile(sp, 0.25), 2),
                "p50": round(_quantile(sp, 0.50), 2),
                "p75": round(_quantile(sp, 0.75), 2),
                "p95": round(_quantile(sp, 0.95), 2),
            },
        },
        "returns": {
            "mean_bps": round(rm["mean"] * 10000.0, 4),
            "std_bps": round(rm["std"] * 10000.0, 4),
            "skewness": round(rm["skew"], 3),
            "excess_kurtosis": round(rm["excess_kurt"], 3),
            "realized_vol_pct": round(realized_vol_pct, 4),
            "annualized_vol_pct": round(ann_vol_pct, 2),
            "jarque_bera": round(jb_stat, 2),
            "jb_p_value": round(jb_pvalue, 5),
            "is_normal_5pct": bool(jb_pvalue >= 0.05),
            "up_moves": up_ticks,
            "down_moves": dn_ticks,
            "flat_moves": max(0, n_r - up_ticks - dn_ticks),
            "quantiles_bps": {
                "p01": round(_quantile(sr, 0.01) * 10000.0, 3),
                "p05": round(_quantile(sr, 0.05) * 10000.0, 3),
                "p50": round(_quantile(sr, 0.50) * 10000.0, 3),
                "p95": round(_quantile(sr, 0.95) * 10000.0, 3),
                "p99": round(_quantile(sr, 0.99) * 10000.0, 3),
            },
        },
        "hurst_exponent": hurst,
        "hurst_regime": hurst_label,
        "acf": _acf(returns, max_lag=5),
    }

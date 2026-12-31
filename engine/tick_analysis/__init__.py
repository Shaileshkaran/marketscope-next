"""Modular, pure-stdlib quantitative tick-data analysis package."""

from __future__ import annotations

import time
from typing import Any, Dict

from .bayesian_mcmc import run_bayesian_mcmc
from .loader import load_and_prepare_ticks
from .regimes import analyze_regimes
from .slopes import compute_all_slopes
from .stats import compute_statistics
from .timeseries import run_time_series_models


def analyze_ticks(payload: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    prep = load_and_prepare_ticks(payload)
    if not prep.get("ok"):
        return prep

    times_ms = prep["times_ms"]
    labels = prep["labels"]
    prices = prep["prices"]
    volumes = prep["volumes"]
    returns = prep["returns"]

    stats_res = compute_statistics(prices, returns, times_ms)
    slopes_res = compute_all_slopes(prices, times_ms)
    mcmc_res = run_bayesian_mcmc(
        returns,
        draws=int(payload.get("mcmc_draws") or 1200),
        burn_in=int(payload.get("mcmc_burn_in") or 300),
        seed=int(payload.get("seed") or 42),
    )
    ts_res = run_time_series_models(prices, returns, forecast_steps=int(payload.get("forecast_steps") or 10))
    reg_res = analyze_regimes(prices, returns)

    # Compact downsampled chart arrays (~180 points max) for crisp, fast SVG rendering
    n = len(prices)
    stride = max(1, (n + 179) // 180)
    idx_list = list(range(0, n, stride))
    if idx_list[-1] != n - 1:
        idx_list.append(n - 1)

    kalman_path = ts_res.get("_kalman_smooth") or prices
    ols_path = slopes_res.get("_ols_fit") or prices
    poly_path = slopes_res.get("_poly2_fit") or prices
    viterbi_path = reg_res.get("_viterbi_path") or [0] * n
    garch_vol = ts_res.get("_garch_vol_pct") or []

    chart_series = [
        {
            "t": labels[i],
            "p": round(prices[i], 2),
            "kalman": round(kalman_path[i], 2),
            "ols": round(ols_path[i], 2),
            "poly2": round(poly_path[i], 2),
            "regime": int(viterbi_path[i]) if i < len(viterbi_path) else 0,
            "garch_vol_pct": round(garch_vol[i - 1], 4) if (0 < i <= len(garch_vol)) else None,
        }
        for i in idx_list
    ]

    # Strip internal full-length arrays before serializing JSON
    slopes_res.pop("_ols_fit", None)
    slopes_res.pop("_poly2_fit", None)
    ts_res.pop("_kalman_smooth", None)
    ts_res.pop("_garch_vol_pct", None)
    reg_res.pop("_viterbi_path", None)

    return {
        "ok": True,
        "meta": prep["meta"],
        "stats": stats_res,
        "slopes": slopes_res,
        "bayesian_mcmc": mcmc_res,
        "timeseries": ts_res,
        "regimes": reg_res,
        "chart_series": chart_series,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


__all__ = ["analyze_ticks"]

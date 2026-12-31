#!/usr/bin/env python3
"""High-frequency market microstructure modeling with ACD, Hawkes, and Competing Risks.

Implements, validates, and compares:
1. ACD(1,1) models on diurnally de-seasonalized trade durations (x_i = tau_i / s(t_i)):
   - Weibull ACD(1,1) with unit-mean errors
   - Generalized Gamma ACD(1,1) with unit-mean errors (Stacy / Lunde)
   - Log-ACD(1,1) (Bauwens & Giot Type I) with lagged spread and OBI, unit-mean Weibull errors
2. Univariate exponential Hawkes process via exact O(N) Ozaki recursion (alpha/beta < 1).
3. Bivariate exponential Hawkes process for signed buy/sell trade streams via O(N)
   recursion, reporting self- and cross-excitation and branching-matrix spectral radius rho(B).
4. Competing-risks cause-specific Weibull proportional hazards for the next mid-price move
   (up vs. down) with exact piecewise-constant time-varying OBI, spread, and recent volume.

DATA & ANTI-LEAKAGE RULES
-------------------------
- Expects CSV columns: timestamp, price, size, bid, ask, bid_size, ask_size, side.
- Filters strictly to exchange trading hours (configurable via --session-start/--session-end/--tz).
- Handles zero durations by aggregating identical-timestamp trades (VWAP price, summed size,
  last quote snapshot); for bivariate Hawkes, aggregates per (timestamp, side) and applies a
  deterministic tie-breaker only if buy and sell share an identical raw timestamp (count logged).
- Fits the intraday Fourier seasonality curve, covariate scalers, and all model parameters
  strictly on the chronological training split; test likelihoods carry forward causal states.
- Evaluates residuals via the time-rescaling theorem: Exp(1) QQ plots, Kolmogorov-Smirnov test,
  and Ljung-Box autocorrelation test on residuals and squared residuals.
- Compares AIC, BIC, and out-of-sample log-likelihood ONLY across models describing the same
  event stream (Group A: raw-time trade arrivals with Jacobian adjustment -log s(t_i) for ACD;
  Group B: signed buy/sell stream; Group C: mid-price move competing risks).

REQUIREMENTS
------------
    numpy>=1.24.0
    scipy>=1.10.0
    pandas>=2.0.0
    numba>=0.58.0
    matplotlib>=3.7.0

Run `python engine/microstructure_acd_hawkes.py --print-requirements` to emit this list, or
run with no `--csv` flag to simulate ground-truth data and verify parameter recovery.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize, special, stats  # noqa: E402

try:
    from numba import njit  # type: ignore[import-not-found]

    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def njit(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        """Fallback no-op decorator when numba is unavailable."""
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]

        def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return _wrap


REQUIREMENTS_TXT = """numpy>=1.24.0
scipy>=1.10.0
pandas>=2.0.0
numba>=0.58.0
matplotlib>=3.7.0
"""

EPS = 1e-12
TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class TradeStream:
    """Cleaned, exchange-hours, strictly positive-duration trade stream."""

    times: np.ndarray  # seconds since start of first session (strictly increasing)
    tod_frac: np.ndarray  # time-of-day fraction in [0, 1] within session hours
    durations: np.ndarray  # tau_i = times[i] - times[i-1] for i>=1, len = N-1
    prices: np.ndarray
    sizes: np.ndarray
    spreads: np.ndarray
    obis: np.ndarray
    sides: np.ndarray  # 0=buy, 1=sell
    t_start: float
    t_end: float
    n_zero_agg: int = 0


@dataclass
class SignedStream:
    """Aggregated signed trade stream for bivariate Hawkes (0=buy, 1=sell)."""

    times: np.ndarray
    types: np.ndarray  # int64 in {0, 1}
    t_start: float
    t_end: float
    n_cross_side_ties: int = 0


@dataclass
class CompetingRisksData:
    """Piecewise-constant covariate intervals between consecutive mid-price moves."""

    move_durations: np.ndarray  # tau_j > 0, shape [M]
    causes: np.ndarray  # 0=up, 1=down, shape [M]
    move_times: np.ndarray  # t_j (move timestamp), shape [M]
    sub_start: np.ndarray  # sub-interval elapsed start u_r, shape [S]
    sub_end: np.ndarray  # sub-interval elapsed end u_{r+1}, shape [S]
    sub_event_idx: np.ndarray  # move index j for sub-interval r, shape [S]
    sub_x: np.ndarray  # standardized covariates [obi, spread, recent_vol], shape [S, 3]
    raw_last_x: np.ndarray  # raw last covariates at move j^-, shape [M, 3]
    last_sub_idx: np.ndarray  # index of final sub-interval for move j, shape [M]
    feature_names: Tuple[str, str, str] = ("obi", "spread", "recent_vol")


@dataclass
class ModelFit:
    """Uniform result structure for MLE estimation, diagnostics, and tables."""

    name: str
    event_group: str  # "A_trade_arrivals" | "B_signed_stream" | "C_mid_moves"
    param_names: List[str]
    params: np.ndarray
    std_errors: np.ndarray
    train_ll: float
    test_ll: float
    n_train: int
    n_test: int
    aic: float
    bic: float
    train_residuals: np.ndarray
    test_residuals: np.ndarray
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    true_params: Optional[Dict[str, float]] = None
    extra: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Numba-accelerated likelihood & residual kernels
# ---------------------------------------------------------------------------


@njit(cache=True)
def _weibull_acd_nll_and_resid(
    x: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float,
    psi_init: float,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Exact Weibull ACD(1,1) negative log-likelihood with unit-mean errors.

    Returns (nll, psi, resid, last_psi).
    """
    n = x.shape[0]
    psi = np.empty(n, dtype=np.float64)
    resid = np.empty(n, dtype=np.float64)
    if omega <= 0.0 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 0.9995 or gamma <= 0.05:
        return 1e15, psi, resid, psi_init

    lam = math.exp(math.lgamma(1.0 + 1.0 / gamma))
    log_gamma = math.log(gamma)
    p_cur = psi_init if psi_init > 1e-12 else 1.0
    ll = 0.0

    for i in range(n):
        if i == 0:
            p_cur = psi_init if psi_init > 1e-12 else 1.0
        else:
            p_cur = omega + alpha * x[i - 1] + beta * p_cur
        if p_cur <= 1e-12 or not math.isfinite(p_cur):
            return 1e15, psi, resid, p_cur
        psi[i] = p_cur
        xi = x[i] if x[i] > 1e-12 else 1e-12
        u = lam * xi / p_cur
        log_u = math.log(u)
        g_log_u = gamma * log_u
        if g_log_u > 700.0:
            return 1e15, psi, resid, p_cur
        ug = math.exp(g_log_u)
        resid[i] = ug
        ll += log_gamma - math.log(xi) + g_log_u - ug

    if not math.isfinite(ll):
        return 1e15, psi, resid, p_cur
    return -ll, psi, resid, p_cur


@njit(cache=True)
def _gengamma_acd_nll(
    x: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float,
    p_shape: float,
    psi_init: float,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Exact Generalized Gamma ACD(1,1) NLL with unit-mean errors.

    Returns (nll, psi, u_pow_gamma, last_psi) where CDF uses gammaincc(p_shape, u_pow_gamma).
    """
    n = x.shape[0]
    psi = np.empty(n, dtype=np.float64)
    z = np.empty(n, dtype=np.float64)
    if (
        omega <= 0.0
        or alpha < 0.0
        or beta < 0.0
        or (alpha + beta) >= 0.9995
        or gamma <= 0.05
        or p_shape <= 0.05
    ):
        return 1e15, psi, z, psi_init

    lg_p = math.lgamma(p_shape)
    log_lam = math.lgamma(p_shape + 1.0 / gamma) - lg_p
    log_gamma = math.log(gamma)
    gp = gamma * p_shape
    p_cur = psi_init if psi_init > 1e-12 else 1.0
    ll = 0.0

    for i in range(n):
        if i == 0:
            p_cur = psi_init if psi_init > 1e-12 else 1.0
        else:
            p_cur = omega + alpha * x[i - 1] + beta * p_cur
        if p_cur <= 1e-12 or not math.isfinite(p_cur):
            return 1e15, psi, z, p_cur
        psi[i] = p_cur
        xi = x[i] if x[i] > 1e-12 else 1e-12
        log_u = log_lam + math.log(xi) - math.log(p_cur)
        g_log_u = gamma * log_u
        if g_log_u > 700.0 or not math.isfinite(log_u):
            return 1e15, psi, z, p_cur
        ug = math.exp(g_log_u)
        z[i] = ug
        ll += log_gamma - lg_p - math.log(xi) + gp * log_u - ug

    if not math.isfinite(ll):
        return 1e15, psi, z, p_cur
    return -ll, psi, z, p_cur


@njit(cache=True)
def _log_acd_weibull_nll_and_resid(
    x: np.ndarray,
    log_x_lag: np.ndarray,
    spread_lag: np.ndarray,
    obi_lag: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    delta_spread: float,
    delta_obi: float,
    gamma: float,
    log_psi_init: float,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Bauwens-Giot Log-ACD(1,1) with lagged spread & OBI and unit-mean Weibull errors."""
    n = x.shape[0]
    psi = np.empty(n, dtype=np.float64)
    resid = np.empty(n, dtype=np.float64)
    if gamma <= 0.05 or abs(beta) >= 0.999 or abs(alpha + beta) >= 0.999:
        return 1e15, psi, resid, log_psi_init

    lam = math.exp(math.lgamma(1.0 + 1.0 / gamma))
    log_gamma = math.log(gamma)
    lp = log_psi_init
    ll = 0.0

    for i in range(n):
        if i == 0:
            lp = log_psi_init
        else:
            lp = (
                omega
                + alpha * log_x_lag[i]
                + beta * lp
                + delta_spread * spread_lag[i]
                + delta_obi * obi_lag[i]
            )
        if lp > 20.0:
            lp = 20.0
        elif lp < -20.0:
            lp = -20.0
        p_cur = math.exp(lp)
        psi[i] = p_cur
        xi = x[i] if x[i] > 1e-12 else 1e-12
        log_u = math.log(lam * xi) - lp
        g_log_u = gamma * log_u
        if g_log_u > 700.0:
            return 1e15, psi, resid, lp
        ug = math.exp(g_log_u)
        resid[i] = ug
        ll += log_gamma - math.log(xi) + g_log_u - ug

    if not math.isfinite(ll):
        return 1e15, psi, resid, lp
    return -ll, psi, resid, lp


@njit(cache=True)
def _hawkes_uni_nll_and_resid(
    times: np.ndarray,
    t_start: float,
    t_end: float,
    mu: float,
    alpha: float,
    beta: float,
    r_init: float,
    t_prev_init: float,
) -> Tuple[float, np.ndarray, float, float]:
    """Exact O(N) Ozaki recursive log-likelihood and residuals for univariate Hawkes.

    Models events in `times` observed on `[t_start, t_end]` carrying causal state `r_init`
    evaluated at `t_prev_init <= t_start`.
    Returns (nll, residuals, r_end_at_t_end, last_event_time).
    """
    n = times.shape[0]
    resid = np.empty(max(0, n - 1), dtype=np.float64)
    if mu <= 1e-12 or alpha < 0.0 or beta <= 1e-9 or (alpha / beta) >= 0.9995:
        return 1e15, resid, r_init, t_prev_init

    br = alpha / beta
    r_state = r_init
    t_prev = t_prev_init
    ll = 0.0
    int_sum = 0.0

    # Carry initial state decay contribution over [t_start, t_end]
    r_at_start = r_init * math.exp(-beta * max(0.0, t_start - t_prev_init))
    int_sum += r_at_start * (-math.expm1(-beta * max(0.0, t_end - t_start)))

    r_after_prev = r_at_start
    t_ev_prev = t_start
    for i in range(n):
        ti = times[i]
        dt = ti - t_prev
        if dt < 0.0:
            return 1e15, resid, r_state, t_prev
        r_state = r_state * math.exp(-beta * dt)
        lam = mu + alpha * r_state
        if lam <= 1e-15 or not math.isfinite(lam):
            return 1e15, resid, r_state, t_prev
        ll += math.log(lam)
        if i >= 1:
            dt_ev = ti - t_ev_prev
            resid[i - 1] = mu * dt_ev + br * r_after_prev * (-math.expm1(-beta * dt_ev))
        r_state += 1.0
        r_after_prev = r_state
        t_ev_prev = ti
        t_prev = ti
        int_sum += -math.expm1(-beta * max(0.0, t_end - ti))

    comp = mu * max(0.0, t_end - t_start) + br * int_sum
    r_end = r_state * math.exp(-beta * max(0.0, t_end - t_prev))
    nll = -(ll - comp)
    if not math.isfinite(nll):
        return 1e15, resid, r_end, t_end
    return nll, resid, r_end, t_end


@njit(cache=True)
def _hawkes_biv_nll_and_resid(
    times: np.ndarray,
    types: np.ndarray,
    t_start: float,
    t_end: float,
    mu0: float,
    mu1: float,
    a00: float,
    a01: float,
    a10: float,
    a11: float,
    b00: float,
    b01: float,
    b10: float,
    b11: float,
    r00_i: float,
    r01_i: float,
    r10_i: float,
    r11_i: float,
    t_prev_init: float,
) -> Tuple[float, np.ndarray, np.ndarray, float, float, float, float, float]:
    """Exact O(N) recursive NLL and per-type time-rescaling residuals for bivariate Hawkes."""
    n = times.shape[0]
    n0 = 0
    n1 = 0
    for i in range(n):
        if types[i] == 0:
            n0 += 1
        else:
            n1 += 1
    res0 = np.empty(max(0, n0 - 1), dtype=np.float64)
    res1 = np.empty(max(0, n1 - 1), dtype=np.float64)

    if mu0 <= 1e-12 or mu1 <= 1e-12:
        return 1e15, res0, res1, r00_i, r01_i, r10_i, r11_i, t_prev_init
    if a00 < 0.0 or a01 < 0.0 or a10 < 0.0 or a11 < 0.0:
        return 1e15, res0, res1, r00_i, r01_i, r10_i, r11_i, t_prev_init
    if b00 <= 1e-9 or b01 <= 1e-9 or b10 <= 1e-9 or b11 <= 1e-9:
        return 1e15, res0, res1, r00_i, r01_i, r10_i, r11_i, t_prev_init

    br00 = a00 / b00
    br01 = a01 / b01
    br10 = a10 / b10
    br11 = a11 / b11
    disc = (br00 - br11) * (br00 - br11) + 4.0 * br01 * br10
    rho = 0.5 * ((br00 + br11) + math.sqrt(max(0.0, disc)))
    if rho >= 0.999:
        return 1e15 + 1e7 * (rho - 0.999) ** 2, res0, res1, r00_i, r01_i, r10_i, r11_i, t_prev_init

    r00, r01, r10, r11 = r00_i, r01_i, r10_i, r11_i
    dt_s = max(0.0, t_start - t_prev_init)
    int00 = r00 * math.exp(-b00 * dt_s) * (-math.expm1(-b00 * max(0.0, t_end - t_start)))
    int01 = r01 * math.exp(-b01 * dt_s) * (-math.expm1(-b01 * max(0.0, t_end - t_start)))
    int10 = r10 * math.exp(-b10 * dt_s) * (-math.expm1(-b10 * max(0.0, t_end - t_start)))
    int11 = r11 * math.exp(-b11 * dt_s) * (-math.expm1(-b11 * max(0.0, t_end - t_start)))

    t_prev = t_prev_init
    ll = 0.0
    cum0 = 0.0
    cum1 = 0.0
    seen0 = 0
    seen1 = 0

    for i in range(n):
        ti = times[i]
        dt = ti - t_prev
        if dt < 0.0:
            return 1e15, res0, res1, r00, r01, r10, r11, t_prev
        # Exact step integral over (t_prev, ti] using post-event states at t_prev^+
        if i > 0 or dt_s > 0.0:
            if seen0 > 0:
                cum0 += (
                    mu0 * dt
                    + br00 * r00 * (-math.expm1(-b00 * dt))
                    + br01 * r01 * (-math.expm1(-b01 * dt))
                )
            if seen1 > 0:
                cum1 += (
                    mu1 * dt
                    + br10 * r10 * (-math.expm1(-b10 * dt))
                    + br11 * r11 * (-math.expm1(-b11 * dt))
                )

        r00 *= math.exp(-b00 * dt)
        r01 *= math.exp(-b01 * dt)
        r10 *= math.exp(-b10 * dt)
        r11 *= math.exp(-b11 * dt)

        rem = max(0.0, t_end - ti)
        if types[i] == 0:
            lam = mu0 + a00 * r00 + a01 * r01
            if lam <= 1e-15 or not math.isfinite(lam):
                return 1e15, res0, res1, r00, r01, r10, r11, t_prev
            ll += math.log(lam)
            if seen0 > 0:
                res0[seen0 - 1] = cum0
            cum0 = 0.0
            seen0 += 1
            r00 += 1.0
            r10 += 1.0
            int00 += -math.expm1(-b00 * rem)
            int10 += -math.expm1(-b10 * rem)
        else:
            lam = mu1 + a10 * r10 + a11 * r11
            if lam <= 1e-15 or not math.isfinite(lam):
                return 1e15, res0, res1, r00, r01, r10, r11, t_prev
            ll += math.log(lam)
            if seen1 > 0:
                res1[seen1 - 1] = cum1
            cum1 = 0.0
            seen1 += 1
            r01 += 1.0
            r11 += 1.0
            int01 += -math.expm1(-b01 * rem)
            int11 += -math.expm1(-b11 * rem)
        t_prev = ti

    span = max(0.0, t_end - t_start)
    comp = (
        (mu0 + mu1) * span
        + br00 * int00
        + br01 * int01
        + br10 * int10
        + br11 * int11
    )
    dt_end = max(0.0, t_end - t_prev)
    r00 *= math.exp(-b00 * dt_end)
    r01 *= math.exp(-b01 * dt_end)
    r10 *= math.exp(-b10 * dt_end)
    r11 *= math.exp(-b11 * dt_end)
    nll = -(ll - comp)
    if not math.isfinite(nll):
        return 1e15, res0, res1, r00, r01, r10, r11, t_end
    return nll, res0, res1, r00, r01, r10, r11, t_end


@njit(cache=True)
def _competing_risks_nll_and_resid(
    move_durations: np.ndarray,
    causes: np.ndarray,
    sub_start: np.ndarray,
    sub_end: np.ndarray,
    sub_event_idx: np.ndarray,
    sub_x: np.ndarray,
    last_sub_idx: np.ndarray,
    k0: float,
    b0_0: float,
    b0_1: float,
    b0_2: float,
    b0_3: float,
    k1: float,
    b1_0: float,
    b1_1: float,
    b1_2: float,
    b1_3: float,
) -> Tuple[float, np.ndarray]:
    """Exact competing-risks Weibull PH NLL with piecewise-constant time-varying covariates.

    h_c(u | z) = k_c * u^(k_c - 1) * exp(b_c0 + z^T b_c), c in {0=up, 1=down}.
    """
    m = move_durations.shape[0]
    resid = np.zeros(m, dtype=np.float64)
    if k0 <= 0.1 or k1 <= 0.1 or k0 > 10.0 or k1 > 10.0:
        return 1e15, resid

    s_len = sub_start.shape[0]
    for r in range(s_len):
        ev = sub_event_idx[r]
        u0 = sub_start[r]
        u1 = sub_end[r]
        eta0 = b0_0 + b0_1 * sub_x[r, 0] + b0_2 * sub_x[r, 1] + b0_3 * sub_x[r, 2]
        eta1 = b1_0 + b1_1 * sub_x[r, 0] + b1_2 * sub_x[r, 1] + b1_3 * sub_x[r, 2]
        if eta0 > 30.0 or eta0 < -30.0 or eta1 > 30.0 or eta1 < -30.0:
            return 1e15, resid
        dh0 = (u1 ** k0 - u0 ** k0) * math.exp(eta0)
        dh1 = (u1 ** k1 - u0 ** k1) * math.exp(eta1)
        resid[ev] += dh0 + dh1

    ll = 0.0
    log_k0 = math.log(k0)
    log_k1 = math.log(k1)
    for j in range(m):
        tau = move_durations[j] if move_durations[j] > 1e-12 else 1e-12
        lr = last_sub_idx[j]
        if causes[j] == 0:
            eta = b0_0 + b0_1 * sub_x[lr, 0] + b0_2 * sub_x[lr, 1] + b0_3 * sub_x[lr, 2]
            ll += log_k0 + (k0 - 1.0) * math.log(tau) + eta - resid[j]
        else:
            eta = b1_0 + b1_1 * sub_x[lr, 0] + b1_2 * sub_x[lr, 1] + b1_3 * sub_x[lr, 2]
            ll += log_k1 + (k1 - 1.0) * math.log(tau) + eta - resid[j]

    if not math.isfinite(ll):
        return 1e15, resid
    return -ll, resid


# ---------------------------------------------------------------------------
# Simulation (known ground-truth parameters for recovery checks)
# ---------------------------------------------------------------------------


def _simulate_weibull_acd(
    n: int,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float,
    seed: int = 101,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.gamma(1.0 + 1.0 / gamma)
    x = np.empty(n, dtype=np.float64)
    psi = omega / max(1e-6, 1.0 - alpha - beta)
    for i in range(n):
        if i > 0:
            psi = omega + alpha * x[i - 1] + beta * psi
        eps = scale * rng.weibull(gamma)
        x[i] = max(1e-6, psi * eps)
    return x


def _simulate_log_acd_weibull(
    n: int,
    omega: float,
    alpha: float,
    beta: float,
    delta_spread: float,
    delta_obi: float,
    gamma: float,
    seed: int = 102,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.gamma(1.0 + 1.0 / gamma)
    spread = np.abs(rng.normal(0.0, 1.0, size=n))
    spread = (spread - spread.mean()) / max(1e-6, spread.std())
    obi = np.clip(rng.normal(0.0, 0.45, size=n), -1.0, 1.0)
    x = np.empty(n, dtype=np.float64)
    log_psi = omega / max(1e-6, 1.0 - beta)
    for i in range(n):
        if i > 0:
            log_psi = (
                omega
                + alpha * math.log(max(1e-6, x[i - 1]))
                + beta * log_psi
                + delta_spread * spread[i - 1]
                + delta_obi * obi[i - 1]
            )
            log_psi = float(np.clip(log_psi, -8.0, 8.0))
        x[i] = max(1e-6, math.exp(log_psi) * scale * rng.weibull(gamma))
    return x, spread, obi


def _simulate_univariate_hawkes(
    horizon: float,
    mu: float,
    alpha: float,
    beta: float,
    seed: int = 202,
) -> np.ndarray:
    """Exact Ogata thinning simulation for univariate exponential Hawkes."""
    rng = np.random.default_rng(seed)
    events: List[float] = []
    t = 0.0
    r_state = 0.0
    while t < horizon:
        lam_bar = mu + alpha * r_state
        u1 = max(1e-15, rng.random())
        t += -math.log(u1) / max(1e-12, lam_bar)
        if t >= horizon:
            break
        r_state *= math.exp(-beta * (-math.log(u1) / max(1e-12, lam_bar)))
        lam_t = mu + alpha * r_state
        if rng.random() * lam_bar <= lam_t:
            events.append(t)
            r_state += 1.0
    return np.asarray(events, dtype=np.float64)


def _simulate_bivariate_hawkes(
    horizon: float,
    mu: Sequence[float],
    alpha: np.ndarray,
    beta: np.ndarray,
    seed: int = 303,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Ogata thinning simulation for bivariate exponential Hawkes."""
    rng = np.random.default_rng(seed)
    times: List[float] = []
    types: List[int] = []
    t = 0.0
    r_mat = np.zeros((2, 2), dtype=np.float64)
    while t < horizon:
        lam0_bar = mu[0] + alpha[0, 0] * r_mat[0, 0] + alpha[0, 1] * r_mat[0, 1]
        lam1_bar = mu[1] + alpha[1, 0] * r_mat[1, 0] + alpha[1, 1] * r_mat[1, 1]
        lam_bar = lam0_bar + lam1_bar
        dt = -math.log(max(1e-15, rng.random())) / max(1e-12, lam_bar)
        t += dt
        if t >= horizon:
            break
        r_mat *= np.exp(-beta * dt)
        lam0 = mu[0] + alpha[0, 0] * r_mat[0, 0] + alpha[0, 1] * r_mat[0, 1]
        lam1 = mu[1] + alpha[1, 0] * r_mat[1, 0] + alpha[1, 1] * r_mat[1, 1]
        u = rng.random() * lam_bar
        if u <= lam0:
            times.append(t)
            types.append(0)
            r_mat[:, 0] += 1.0
        elif u <= lam0 + lam1:
            times.append(t)
            types.append(1)
            r_mat[:, 1] += 1.0
    return np.asarray(times, dtype=np.float64), np.asarray(types, dtype=np.int64)


def _simulate_competing_risks_ticks(
    n_moves: int,
    k0: float,
    beta0: Sequence[float],
    k1: float,
    beta1: Sequence[float],
    tick_size: float = 0.05,
    start_iso: str = "2026-12-30T09:15:00+05:30",
    seed: int = 404,
) -> pd.DataFrame:
    """Simulate L1 order-book ticks driven by exact piecewise-constant Weibull competing risks."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start_iso)
    cur_t = 0.0
    mid = 25000.0
    rows: List[Dict[str, Any]] = []
    recent_vol = 0.0

    for _ in range(n_moves):
        # 1 to 3 intermediate quote refreshes per mid-price move interval
        n_sub = int(rng.integers(1, 4))
        u_elapsed = 0.0
        moved = False
        for s_idx in range(n_sub):
            obi = float(np.clip(rng.normal(0.0, 0.55), -0.95, 0.95))
            spread_z = float(np.clip(rng.normal(0.0, 1.0), -2.5, 2.5))
            spread_ticks = max(1.0, round(2.0 + spread_z))
            spread = spread_ticks * tick_size
            vol_z = float(np.clip(rng.normal(0.0, 1.0), -2.5, 2.5))
            rate0 = math.exp(beta0[0] + beta0[1] * obi + beta0[2] * spread_z + beta0[3] * vol_z)
            rate1 = math.exp(beta1[0] + beta1[1] * obi + beta1[2] * spread_z + beta1[3] * vol_z)

            # Sample next cause-specific jump time from truncated conditional Weibull hazard
            e0 = -math.log(max(1e-15, rng.random()))
            e1 = -math.log(max(1e-15, rng.random()))
            t_hit0 = (u_elapsed ** k0 + e0 / rate0) ** (1.0 / k0)
            t_hit1 = (u_elapsed ** k1 + e1 / rate1) ** (1.0 / k1)
            t_hit = min(t_hit0, t_hit1)
            cause = 0 if t_hit0 <= t_hit1 else 1

            sub_cap = u_elapsed + float(rng.uniform(0.35, 1.2))
            if s_idx < n_sub - 1 and sub_cap < t_hit:
                # Quote refresh before mid-price move
                cur_t += sub_cap - u_elapsed
                u_elapsed = sub_cap
                bid = mid - 0.5 * spread
                ask = mid + 0.5 * spread
                tot_sz = float(rng.integers(50, 400))
                bsz = max(1.0, round(0.5 * tot_sz * (1.0 + obi)))
                asz = max(1.0, tot_sz - bsz)
                recent_vol = max(1.0, round(100.0 * math.exp(0.5 * vol_z)))
                rows.append({
                    "timestamp": t0 + pd.Timedelta(seconds=cur_t),
                    "price": round(ask if obi > 0 else bid, 2),
                    "size": recent_vol,
                    "bid": round(bid, 2),
                    "ask": round(ask, 2),
                    "bid_size": bsz,
                    "ask_size": asz,
                    "side": "buy" if obi >= 0 else "sell",
                })
            else:
                # Mid-price move occurs here
                cur_t += t_hit - u_elapsed
                mid += tick_size if cause == 0 else -tick_size
                bid = mid - 0.5 * spread
                ask = mid + 0.5 * spread
                tot_sz = float(rng.integers(50, 400))
                bsz = max(1.0, round(0.5 * tot_sz * (1.0 + obi)))
                asz = max(1.0, tot_sz - bsz)
                recent_vol = max(1.0, round(100.0 * math.exp(0.5 * vol_z)))
                rows.append({
                    "timestamp": t0 + pd.Timedelta(seconds=cur_t),
                    "price": round(ask if cause == 0 else bid, 2),
                    "size": recent_vol,
                    "bid": round(bid, 2),
                    "ask": round(ask, 2),
                    "bid_size": bsz,
                    "ask_size": asz,
                    "side": "buy" if cause == 0 else "sell",
                })
                moved = True
                break
        if not moved:
            # Ensure progress
            cur_t += 0.5
    return pd.DataFrame(rows)


def simulate_full_benchmark(
    n_acd: int = 3000,
    hawkes_horizon: float = 1800.0,
    n_cr_moves: int = 1200,
    tz: str = "Asia/Kolkata",
    seed: int = 42,
) -> Dict[str, Any]:
    """Build a synthetic tick DataFrame (bivariate Hawkes + zero-duration bursts + seasonality)
    plus ground-truth benchmarks for parameter recovery tests.
    """
    rng = np.random.default_rng(seed)

    # 1. Ground-truth ACD(1,1) Weibull & Log-ACD recovery samples
    wacd_true = {"omega": 0.08, "alpha": 0.12, "beta": 0.80, "gamma": 1.35}
    wacd_x = _simulate_weibull_acd(n_acd, **wacd_true, seed=seed + 1)

    log_true = {"omega": -0.05, "alpha": 0.18, "beta": 0.72, "delta_spread": 0.12, "delta_obi": -0.20, "gamma": 1.25}
    log_x, log_spread, log_obi = _simulate_log_acd_weibull(n_acd, **log_true, seed=seed + 2)

    # 2. Ground-truth Univariate Hawkes sample
    uni_true = {"mu": 0.80, "alpha": 0.90, "beta": 1.80}
    uni_t = _simulate_univariate_hawkes(hawkes_horizon, **uni_true, seed=seed + 3)

    # 3. Ground-truth Bivariate Hawkes sample (converted into full tick CSV format!)
    biv_true_mu = [0.55, 0.50]
    biv_true_alpha = np.array([[0.70, 0.32], [0.28, 0.65]], dtype=np.float64)
    biv_true_beta = np.array([[1.80, 1.40], [1.50, 1.70]], dtype=np.float64)
    biv_times, biv_types = _simulate_bivariate_hawkes(
        hawkes_horizon, biv_true_mu, biv_true_alpha, biv_true_beta, seed=seed + 4
    )

    # Build a synthetic tick DataFrame in exchange hours from the bivariate Hawkes stream
    # Inject ~2% exact duplicate timestamps to exercise zero-duration aggregation.
    start_ts = pd.Timestamp("2026-12-30 09:30:00", tz=tz)
    price = 25000.0
    tick_rows: List[Dict[str, Any]] = []
    for i, (t_sec, side_i) in enumerate(zip(biv_times, biv_types)):
        if i > 0 and rng.random() < 0.02:
            ts = start_ts + pd.Timedelta(seconds=float(biv_times[i - 1]))
        else:
            ts = start_ts + pd.Timedelta(seconds=float(t_sec))
        spread = float(rng.choice([0.10, 0.15, 0.20, 0.25]))
        obi = float(np.clip(rng.normal(0.30 if side_i == 0 else -0.30, 0.35), -0.95, 0.95))
        price += 0.05 if side_i == 0 else -0.05
        bid = price - 0.5 * spread
        ask = price + 0.5 * spread
        tot_sz = float(rng.integers(50, 500))
        bsz = max(1.0, round(0.5 * tot_sz * (1.0 + obi)))
        asz = max(1.0, tot_sz - bsz)
        sz = float(rng.integers(1, 20) * 25)
        tick_rows.append({
            "timestamp": ts,
            "price": round(ask if side_i == 0 else bid, 2),
            "size": sz,
            "bid": round(bid, 2),
            "ask": round(ask, 2),
            "bid_size": bsz,
            "ask_size": asz,
            "side": "buy" if side_i == 0 else "sell",
        })
    ticks_df = pd.DataFrame(tick_rows)

    # 4. Ground-truth Competing Risks tick DataFrame
    cr_true = {
        "k0": 1.25,
        "b0": [-0.35, 0.90, -0.30, 0.25],
        "k1": 1.15,
        "b1": [-0.40, -0.85, -0.25, 0.20],
    }
    cr_df = _simulate_competing_risks_ticks(
        n_cr_moves, cr_true["k0"], cr_true["b0"], cr_true["k1"], cr_true["b1"], seed=seed + 5
    )

    return {
        "ticks_df": ticks_df,
        "cr_df": cr_df,
        "acd_recovery": {
            "wacd_x": wacd_x,
            "wacd_true": wacd_true,
            "log_x": log_x,
            "log_spread": log_spread,
            "log_obi": log_obi,
            "log_true": log_true,
        },
        "uni_recovery": {"times": uni_t, "t_end": hawkes_horizon, "true": uni_true},
        "biv_recovery": {
            "times": biv_times,
            "types": biv_types,
            "t_end": hawkes_horizon,
            "mu": biv_true_mu,
            "alpha": biv_true_alpha,
            "beta": biv_true_beta,
        },
        "cr_true": cr_true,
    }


# ---------------------------------------------------------------------------
# CSV loading, exchange-hours filter, zero-duration aggregation, seasonality
# ---------------------------------------------------------------------------


def _normalize_side(series: pd.Series) -> np.ndarray:
    mapping = {"b": 0, "buy": 0, "bid": 0, "1": 0, "+1": 0, "s": 1, "sell": 1, "ask": 1, "-1": 1, "0": 1}
    out = np.zeros(len(series), dtype=np.int64)
    vals = series.astype(str).str.strip().str.lower().values
    for i, v in enumerate(vals):
        out[i] = mapping.get(v, 0 if (i % 2 == 0) else 1)
    return out


def _parse_hhmm_minutes(hhmm: str) -> int:
    parts = hhmm.strip().split(":")
    return int(parts[0]) * 60 + int(parts[1])


def load_tick_csv(csv_path: Path, tz: str = "Asia/Kolkata") -> pd.DataFrame:
    """Load and validate a tick CSV containing timestamp, price, size, bid, ask, bid_size, ask_size, side."""
    required = ["timestamp", "price", "size", "bid", "ask", "bid_size", "ask_size", "side"]
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    ts_raw = df["timestamp"]
    if pd.api.types.is_numeric_dtype(ts_raw):
        med = float(ts_raw.dropna().median())
        unit = "ns" if med > 1e17 else ("us" if med > 1e14 else ("ms" if med > 1e11 else "s"))
        ts = pd.to_datetime(ts_raw, unit=unit, utc=True).dt.tz_convert(tz)
    else:
        ts = pd.to_datetime(ts_raw, errors="coerce")
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize(tz)
        else:
            ts = ts.dt.tz_convert(tz)

    out = df[required].copy()
    out["timestamp"] = ts
    for col in ["price", "size", "bid", "ask", "bid_size", "ask_size"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["timestamp", "price", "bid", "ask"]).sort_values("timestamp").reset_index(drop=True)
    out = out[(out["price"] > 0) & (out["ask"] >= out["bid"]) & (out["size"] >= 0)].reset_index(drop=True)
    return out


def filter_exchange_hours(
    df: pd.DataFrame,
    session_start: str = "09:15",
    session_end: str = "15:30",
    tz: str = "Asia/Kolkata",
) -> pd.DataFrame:
    """Keep rows falling inside exchange trading hours."""
    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(tz)
    else:
        ts = ts.dt.tz_convert(tz)
    s_min = _parse_hhmm_minutes(session_start)
    e_min = _parse_hhmm_minutes(session_end)
    mins = ts.dt.hour * 60 + ts.dt.minute + ts.dt.second / 60.0
    mask = (mins >= s_min) & (mins <= e_min)
    kept = df.loc[mask].copy()
    kept["timestamp"] = ts.loc[mask]
    return kept.sort_values("timestamp").reset_index(drop=True)


def build_trade_stream(
    df: pd.DataFrame,
    session_start: str = "09:15",
    session_end: str = "15:30",
) -> TradeStream:
    """Aggregate identical-timestamp trades to guarantee strictly positive inter-trade durations."""
    work = df.copy()
    work["side_bin"] = _normalize_side(work["side"])
    work["pv"] = work["price"] * work["size"].clip(lower=1e-9)
    work["w"] = work["size"].clip(lower=1e-9)
    work["sv"] = np.where(work["side_bin"] == 0, work["w"], -work["w"])
    n_raw = len(work)

    agg = (
        work.groupby("timestamp", sort=True)
        .agg(
            pv=("pv", "sum"),
            w=("w", "sum"),
            size=("size", "sum"),
            bid=("bid", "last"),
            ask=("ask", "last"),
            bid_size=("bid_size", "last"),
            ask_size=("ask_size", "last"),
            sv=("sv", "sum"),
        )
        .reset_index()
    )
    agg["price"] = agg["pv"] / agg["w"].clip(lower=EPS)
    agg["side_bin"] = np.where(agg["sv"] >= 0, 0, 1)
    n_zero_agg = n_raw - len(agg)

    ts = pd.to_datetime(agg["timestamp"])
    t0 = ts.iloc[0]
    times = (ts - t0).dt.total_seconds().to_numpy(dtype=np.float64)
    # Remove any sub-nanosecond rounding artifacts if present
    strict_mask = np.ones(len(times), dtype=bool)
    strict_mask[1:] = np.diff(times) > 0.0
    agg = agg.loc[strict_mask].reset_index(drop=True)
    times = times[strict_mask]

    s_min = _parse_hhmm_minutes(session_start)
    e_min = _parse_hhmm_minutes(session_end)
    span_min = max(1.0, float(e_min - s_min))
    ts_kept = pd.to_datetime(agg["timestamp"])
    mins = (ts_kept.dt.hour * 60 + ts_kept.dt.minute + ts_kept.dt.second / 60.0).to_numpy(dtype=np.float64)
    tod_frac = np.clip((mins - s_min) / span_min, 0.0, 1.0)

    mid = 0.5 * (agg["bid"].to_numpy(dtype=np.float64) + agg["ask"].to_numpy(dtype=np.float64))
    spreads = (agg["ask"].to_numpy(dtype=np.float64) - agg["bid"].to_numpy(dtype=np.float64)) / np.maximum(EPS, mid) * 10_000.0
    bsz = agg["bid_size"].to_numpy(dtype=np.float64)
    asz = agg["ask_size"].to_numpy(dtype=np.float64)
    obis = (bsz - asz) / np.maximum(EPS, bsz + asz)

    return TradeStream(
        times=times,
        tod_frac=tod_frac,
        durations=np.diff(times),
        prices=agg["price"].to_numpy(dtype=np.float64),
        sizes=agg["size"].to_numpy(dtype=np.float64),
        spreads=spreads,
        obis=np.clip(obis, -1.0, 1.0),
        sides=agg["side_bin"].to_numpy(dtype=np.int64),
        t_start=float(times[0]),
        t_end=float(times[-1]),
        n_zero_agg=int(n_zero_agg),
    )


def build_signed_stream(df: pd.DataFrame) -> SignedStream:
    """Aggregate identical-(timestamp, side) trades for bivariate Hawkes estimation."""
    work = df.copy()
    work["side_bin"] = _normalize_side(work["side"])
    agg = work.groupby(["timestamp", "side_bin"], sort=True).size().reset_index(name="cnt")
    t0 = pd.to_datetime(agg["timestamp"]).iloc[0]
    times = (pd.to_datetime(agg["timestamp"]) - t0).dt.total_seconds().to_numpy(dtype=np.float64)
    types = agg["side_bin"].to_numpy(dtype=np.int64)

    # Deterministic 1-microsecond tie-break when buy and sell share exact raw timestamp
    n_ties = 0
    for i in range(1, len(times)):
        if times[i] <= times[i - 1]:
            times[i] = times[i - 1] + 1e-6
            n_ties += 1

    return SignedStream(
        times=times,
        types=types,
        t_start=float(times[0]),
        t_end=float(times[-1]),
        n_cross_side_ties=n_ties,
    )


def build_competing_risks_data(
    df: pd.DataFrame,
    vol_window_trades: int = 10,
) -> CompetingRisksData:
    """Build exact piecewise-constant covariate sub-intervals between mid-price moves."""
    work = df.copy().sort_values("timestamp").reset_index(drop=True)
    # Collapse exact duplicate timestamps keeping last quote snapshot and summed volume
    agg = (
        work.groupby("timestamp", sort=True)
        .agg(
            size=("size", "sum"),
            bid=("bid", "last"),
            ask=("ask", "last"),
            bid_size=("bid_size", "last"),
            ask_size=("ask_size", "last"),
        )
        .reset_index()
    )
    ts = pd.to_datetime(agg["timestamp"])
    times = (ts - ts.iloc[0]).dt.total_seconds().to_numpy(dtype=np.float64)
    bid = agg["bid"].to_numpy(dtype=np.float64)
    ask = agg["ask"].to_numpy(dtype=np.float64)
    mid = 0.5 * (bid + ask)
    bsz = agg["bid_size"].to_numpy(dtype=np.float64)
    asz = agg["ask_size"].to_numpy(dtype=np.float64)
    sz = agg["size"].to_numpy(dtype=np.float64)

    obi = np.clip((bsz - asz) / np.maximum(EPS, bsz + asz), -1.0, 1.0)
    spread = np.maximum(0.0, ask - bid)
    recent_vol = pd.Series(sz).rolling(max(1, vol_window_trades), min_periods=1).sum().to_numpy(dtype=np.float64)
    recent_vol = np.log1p(np.maximum(0.0, recent_vol))

    move_durations: List[float] = []
    causes: List[int] = []
    move_times: List[float] = []
    sub_start: List[float] = []
    sub_end: List[float] = []
    sub_event_idx: List[int] = []
    sub_x: List[List[float]] = []
    raw_last_x: List[List[float]] = []
    last_sub_idx: List[int] = []

    prev_move_idx = 0
    prev_mid = mid[0]

    for i in range(1, len(mid)):
        if abs(mid[i] - prev_mid) > 1e-9:
            t_start = times[prev_move_idx]
            t_end = times[i]
            tau = t_end - t_start
            if tau <= 1e-9:
                prev_move_idx = i
                prev_mid = mid[i]
                continue
            ev_idx = len(move_durations)
            move_durations.append(tau)
            causes.append(0 if mid[i] > prev_mid else 1)
            move_times.append(t_end)

            # Sub-intervals use strictly causal covariates observed at start of each sub-interval
            for k in range(prev_move_idx, i):
                u0 = times[k] - t_start
                u1 = times[k + 1] - t_start
                if u1 <= u0:
                    continue
                sub_start.append(u0)
                sub_end.append(u1)
                sub_event_idx.append(ev_idx)
                sub_x.append([obi[k], spread[k], recent_vol[k]])

            last_idx = len(sub_start) - 1
            last_sub_idx.append(last_idx)
            raw_last_x.append(sub_x[last_idx])
            prev_move_idx = i
            prev_mid = mid[i]

    return CompetingRisksData(
        move_durations=np.asarray(move_durations, dtype=np.float64),
        causes=np.asarray(causes, dtype=np.int64),
        move_times=np.asarray(move_times, dtype=np.float64),
        sub_start=np.asarray(sub_start, dtype=np.float64),
        sub_end=np.asarray(sub_end, dtype=np.float64),
        sub_event_idx=np.asarray(sub_event_idx, dtype=np.int64),
        sub_x=np.asarray(sub_x, dtype=np.float64),
        raw_last_x=np.asarray(raw_last_x, dtype=np.float64),
        last_sub_idx=np.asarray(last_sub_idx, dtype=np.int64),
    )


def subset_competing_risks(
    cr: CompetingRisksData,
    start_ev: int,
    end_ev: int,
    mean_std: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[CompetingRisksData, Tuple[np.ndarray, np.ndarray]]:
    """Slice competing-risks data chronologically and standardize covariates on train only."""
    ev_mask = (cr.sub_event_idx >= start_ev) & (cr.sub_event_idx < end_ev)
    sub_x_raw = cr.sub_x[ev_mask].copy()
    if mean_std is None:
        # Leave OBI raw in [-1, 1] for direct interpretability; standardize spread & recent_vol
        means = np.array([0.0, sub_x_raw[:, 1].mean(), sub_x_raw[:, 2].mean()], dtype=np.float64)
        stds = np.array(
            [1.0, max(1e-6, sub_x_raw[:, 1].std()), max(1e-6, sub_x_raw[:, 2].std())],
            dtype=np.float64,
        )
    else:
        means, stds = mean_std

    sub_x_std = (sub_x_raw - means) / stds
    sub_ev = cr.sub_event_idx[ev_mask] - start_ev
    m = end_ev - start_ev
    last_sub = np.empty(m, dtype=np.int64)
    for r in range(len(sub_ev)):
        last_sub[sub_ev[r]] = r

    sliced = CompetingRisksData(
        move_durations=cr.move_durations[start_ev:end_ev],
        causes=cr.causes[start_ev:end_ev],
        move_times=cr.move_times[start_ev:end_ev],
        sub_start=cr.sub_start[ev_mask],
        sub_end=cr.sub_end[ev_mask],
        sub_event_idx=sub_ev,
        sub_x=sub_x_std,
        raw_last_x=cr.raw_last_x[start_ev:end_ev],
        last_sub_idx=last_sub,
    )
    return sliced, (means, stds)


# ---------------------------------------------------------------------------
# Intraday seasonality (Fourier curve fit strictly on training durations)
# ---------------------------------------------------------------------------


def _fourier_design(tod_frac: np.ndarray, n_harmonics: int = 3) -> np.ndarray:
    cols = [np.ones_like(tod_frac)]
    for k in range(1, n_harmonics + 1):
        cols.append(np.sin(TWO_PI * k * tod_frac))
        cols.append(np.cos(TWO_PI * k * tod_frac))
    return np.column_stack(cols)


def fit_diurnal_seasonality(
    tod_train: np.ndarray,
    dur_train: np.ndarray,
    n_harmonics: int = 3,
) -> Dict[str, Any]:
    """Fit Fourier diurnal factor s(u) on log(durations) strictly on train, normalized so mean(x)=1."""
    x_mat = _fourier_design(tod_train, n_harmonics=n_harmonics)
    y = np.log(np.maximum(1e-9, dur_train))
    coef, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=None)
    s_raw = np.exp(np.clip(x_mat @ coef, -15.0, 15.0))
    adj_mean = float(np.mean(dur_train / np.maximum(EPS, s_raw)))
    return {"coef": coef, "n_harmonics": n_harmonics, "scale": max(EPS, adj_mean)}


def apply_diurnal_seasonality(tod: np.ndarray, model: Dict[str, Any]) -> np.ndarray:
    """Evaluate positive diurnal factor s(t) on any time-of-day array."""
    x_mat = _fourier_design(tod, n_harmonics=int(model["n_harmonics"]))
    return np.exp(np.clip(x_mat @ model["coef"], -15.0, 15.0)) * float(model["scale"])


# ---------------------------------------------------------------------------
# Optimization, numerical Hessian, Delta-method SEs, residual diagnostics
# ---------------------------------------------------------------------------


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _logit(p: float) -> float:
    pc = max(1e-6, min(1.0 - 1e-6, p))
    return math.log(pc / (1.0 - pc))


def _multistart_mle(
    obj: Callable[[np.ndarray], float],
    starts: Sequence[np.ndarray],
    bounds: Optional[Sequence[Tuple[float, float]]] = None,
) -> optimize.OptimizeResult:
    best: Optional[optimize.OptimizeResult] = None
    for s0 in starts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = optimize.minimize(
                obj,
                np.asarray(s0, dtype=np.float64),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 600, "ftol": 1e-10},
            )
            if not np.isfinite(res.fun) or res.fun >= 1e14:
                continue
            if best is None or res.fun < best.fun:
                best = res
    if best is None:
        raise RuntimeError("MLE failed to converge from all starting points.")
    return best


def _numerical_hessian(fn: Callable[[np.ndarray], float], theta: np.ndarray, rel_step: float = 1e-4) -> np.ndarray:
    """Central finite-difference Hessian of scalar objective `fn` at `theta`."""
    d = len(theta)
    h = np.zeros((d, d), dtype=np.float64)
    eps = np.maximum(1e-5, rel_step * (1.0 + np.abs(theta)))
    f0 = fn(theta)
    for i in range(d):
        ei = np.zeros(d)
        ei[i] = eps[i]
        fp = fn(theta + ei)
        fm = fn(theta - ei)
        h[i, i] = (fp - 2.0 * f0 + fm) / (eps[i] ** 2)
        for j in range(i + 1, d):
            ej = np.zeros(d)
            ej[j] = eps[j]
            fpp = fn(theta + ei + ej)
            fpm = fn(theta + ei - ej)
            fmp = fn(theta - ei + ej)
            fmm = fn(theta - ei - ej)
            hij = (fpp - fpm - fmp + fmm) / (4.0 * eps[i] * eps[j])
            h[i, j] = hij
            h[j, i] = hij
    return h


def _delta_method_se(
    nll_fn: Callable[[np.ndarray], float],
    theta_hat: np.ndarray,
    transform_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Compute standard errors of natural parameters `transform_fn(theta)` via Delta method."""
    hess = _numerical_hessian(nll_fn, theta_hat)
    try:
        cov_theta = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        cov_theta = np.linalg.pinv(hess)
    # Symmetrize and ensure non-negative variances
    cov_theta = 0.5 * (cov_theta + cov_theta.T)

    p0 = transform_fn(theta_hat)
    d = len(theta_hat)
    m = len(p0)
    jac = np.zeros((m, d), dtype=np.float64)
    eps = np.maximum(1e-5, 1e-4 * (1.0 + np.abs(theta_hat)))
    for i in range(d):
        ei = np.zeros(d)
        ei[i] = eps[i]
        jac[:, i] = (transform_fn(theta_hat + ei) - transform_fn(theta_hat - ei)) / (2.0 * eps[i])
    cov_p = jac @ cov_theta @ jac.T
    diag = np.diag(cov_p)
    return np.where(np.isfinite(diag) & (diag >= 0.0), np.sqrt(np.maximum(0.0, diag)), np.nan)


def ljung_box_test(x: np.ndarray, lags: int = 15) -> Tuple[float, float]:
    """Compute Ljung-Box Q statistic and chi-square p-value without statsmodels."""
    arr = x[np.isfinite(x)]
    n = len(arr)
    if n < lags + 5:
        return float("nan"), float("nan")
    xc = arr - arr.mean()
    denom = float(np.dot(xc, xc))
    if denom <= EPS:
        return 0.0, 1.0
    q = 0.0
    for k in range(1, lags + 1):
        rk = float(np.dot(xc[k:], xc[:-k])) / denom
        q += (rk * rk) / (n - k)
    q *= n * (n + 2.0)
    pval = float(stats.chi2.sf(q, df=lags))
    return float(q), pval


def time_rescaling_diagnostics(resid: np.ndarray, lags: int = 15) -> Dict[str, Any]:
    """Validate integrated hazard residuals against i.i.d. Exp(1)."""
    r = resid[np.isfinite(resid) & (resid > 0.0)]
    if len(r) < 20:
        return {"n": len(r), "mean": float("nan"), "std": float("nan"), "ks_stat": float("nan"), "ks_p": float("nan"), "lb_q": float("nan"), "lb_p": float("nan"), "lb2_p": float("nan")}
    ks_res = stats.kstest(r, "expon", args=(0.0, 1.0))
    lb_q, lb_p = ljung_box_test(r, lags=lags)
    _, lb2_p = ljung_box_test((r - r.mean()) ** 2, lags=lags)
    return {
        "n": int(len(r)),
        "mean": float(np.mean(r)),
        "std": float(np.std(r, ddof=1)),
        "ks_stat": float(ks_res.statistic),
        "ks_p": float(ks_res.pvalue),
        "lb_q": lb_q,
        "lb_p": lb_p,
        "lb2_p": lb2_p,
    }


def _aic_bic(train_ll: float, k: int, n_train: int) -> Tuple[float, float]:
    aic = 2.0 * k - 2.0 * train_ll
    bic = k * math.log(max(2, n_train)) - 2.0 * train_ll
    return aic, bic


# ---------------------------------------------------------------------------
# Model fitting wrappers
# ---------------------------------------------------------------------------


def fit_weibull_acd(
    x_train: np.ndarray,
    x_test: np.ndarray,
    s_train: Optional[np.ndarray] = None,
    s_test: Optional[np.ndarray] = None,
    n_starts: int = 5,
    seed: int = 1,
    true_params: Optional[Dict[str, float]] = None,
) -> ModelFit:
    """Fit unit-mean Weibull ACD(1,1) by multi-start MLE with optional Jacobian adjustment."""
    rng = np.random.default_rng(seed)
    x_mean = float(np.mean(x_train))

    def unpack(th: np.ndarray) -> np.ndarray:
        omega = math.exp(th[0])
        pers = 0.995 * _sigmoid(th[1])
        share = _sigmoid(th[2])
        alpha = pers * share
        beta = pers * (1.0 - share)
        gamma = 0.1 + math.exp(th[3])
        return np.array([omega, alpha, beta, gamma], dtype=np.float64)

    def nll_fn(th: np.ndarray) -> float:
        om, al, be, ga = unpack(th)
        nll, _, _, _ = _weibull_acd_nll_and_resid(x_train, om, al, be, ga, x_mean)
        return nll

    starts = [np.array([math.log(max(1e-3, 0.08 * x_mean)), _logit(0.90), _logit(0.15), math.log(1.1)])]
    for _ in range(max(0, n_starts - 1)):
        starts.append(starts[0] + rng.normal(0.0, 0.6, size=4))
    bounds = [(-12.0, 4.0), (-6.0, 6.0), (-6.0, 6.0), (-5.0, 3.0)]
    res = _multistart_mle(nll_fn, starts, bounds=bounds)
    p_hat = unpack(res.x)
    se = _delta_method_se(nll_fn, res.x, unpack)

    nll_tr, psi_tr, res_tr, last_psi = _weibull_acd_nll_and_resid(x_train, *p_hat, x_mean)
    next_psi_te = p_hat[0] + p_hat[1] * x_train[-1] + p_hat[2] * last_psi
    nll_te, psi_te, res_te, _ = _weibull_acd_nll_and_resid(x_test, *p_hat, next_psi_te)

    # Jacobian converts de-seasonalized density f(x_i) into raw-time density f(tau_i) = f(x_i)/s(t_i)
    jac_tr = float(np.sum(np.log(np.maximum(EPS, s_train)))) if s_train is not None else 0.0
    jac_te = float(np.sum(np.log(np.maximum(EPS, s_test)))) if s_test is not None else 0.0
    train_ll = -nll_tr - jac_tr
    test_ll = -nll_te - jac_te
    aic, bic = _aic_bic(train_ll, len(p_hat), len(x_train))

    return ModelFit(
        name="ACD(1,1) Weibull",
        event_group="A_trade_arrivals",
        param_names=["omega", "alpha", "beta", "gamma"],
        params=p_hat,
        std_errors=se,
        train_ll=train_ll,
        test_ll=test_ll,
        n_train=len(x_train),
        n_test=len(x_test),
        aic=aic,
        bic=bic,
        train_residuals=res_tr,
        test_residuals=res_te,
        diagnostics=time_rescaling_diagnostics(res_te),
        true_params=true_params,
        extra={"psi_train": psi_tr, "psi_test": psi_te},
    )


def fit_gengamma_acd(
    x_train: np.ndarray,
    x_test: np.ndarray,
    s_train: Optional[np.ndarray] = None,
    s_test: Optional[np.ndarray] = None,
    n_starts: int = 5,
    seed: int = 2,
) -> ModelFit:
    """Fit unit-mean Generalized Gamma ACD(1,1) (Lunde 1999) by multi-start MLE."""
    rng = np.random.default_rng(seed)
    x_mean = float(np.mean(x_train))

    def unpack(th: np.ndarray) -> np.ndarray:
        omega = math.exp(th[0])
        pers = 0.995 * _sigmoid(th[1])
        share = _sigmoid(th[2])
        alpha = pers * share
        beta = pers * (1.0 - share)
        gamma = 0.1 + math.exp(th[3])
        p_shape = 0.1 + math.exp(th[4])
        return np.array([omega, alpha, beta, gamma, p_shape], dtype=np.float64)

    def nll_fn(th: np.ndarray) -> float:
        om, al, be, ga, ps = unpack(th)
        nll, _, _, _ = _gengamma_acd_nll(x_train, om, al, be, ga, ps, x_mean)
        return nll

    starts = [np.array([math.log(max(1e-3, 0.08 * x_mean)), _logit(0.90), _logit(0.15), math.log(1.0), math.log(0.9)])]
    for _ in range(max(0, n_starts - 1)):
        starts.append(starts[0] + rng.normal(0.0, 0.55, size=5))
    bounds = [(-12.0, 4.0), (-6.0, 6.0), (-6.0, 6.0), (-4.0, 2.5), (-4.0, 3.0)]
    res = _multistart_mle(nll_fn, starts, bounds=bounds)
    p_hat = unpack(res.x)
    se = _delta_method_se(nll_fn, res.x, unpack)

    nll_tr, psi_tr, z_tr, last_psi = _gengamma_acd_nll(x_train, *p_hat, x_mean)
    next_psi_te = p_hat[0] + p_hat[1] * x_train[-1] + p_hat[2] * last_psi
    nll_te, psi_te, z_te, _ = _gengamma_acd_nll(x_test, *p_hat, next_psi_te)

    # Exact Exp(1) residuals via regularized upper incomplete gamma function
    surv_tr = np.clip(special.gammaincc(p_hat[4], z_tr), 1e-15, 1.0)
    surv_te = np.clip(special.gammaincc(p_hat[4], z_te), 1e-15, 1.0)
    res_tr = -np.log(surv_tr)
    res_te = -np.log(surv_te)

    jac_tr = float(np.sum(np.log(np.maximum(EPS, s_train)))) if s_train is not None else 0.0
    jac_te = float(np.sum(np.log(np.maximum(EPS, s_test)))) if s_test is not None else 0.0
    train_ll = -nll_tr - jac_tr
    test_ll = -nll_te - jac_te
    aic, bic = _aic_bic(train_ll, len(p_hat), len(x_train))

    return ModelFit(
        name="ACD(1,1) GenGamma",
        event_group="A_trade_arrivals",
        param_names=["omega", "alpha", "beta", "gamma", "p_shape"],
        params=p_hat,
        std_errors=se,
        train_ll=train_ll,
        test_ll=test_ll,
        n_train=len(x_train),
        n_test=len(x_test),
        aic=aic,
        bic=bic,
        train_residuals=res_tr,
        test_residuals=res_te,
        diagnostics=time_rescaling_diagnostics(res_te),
        extra={"psi_train": psi_tr, "psi_test": psi_te},
    )


def fit_log_acd_weibull(
    x_train: np.ndarray,
    x_test: np.ndarray,
    spread_train: np.ndarray,
    spread_test: np.ndarray,
    obi_train: np.ndarray,
    obi_test: np.ndarray,
    s_train: Optional[np.ndarray] = None,
    s_test: Optional[np.ndarray] = None,
    n_starts: int = 5,
    seed: int = 3,
    true_params: Optional[Dict[str, float]] = None,
) -> ModelFit:
    """Fit Log-ACD(1,1) (Type I) with lagged standardized spread and OBI."""
    rng = np.random.default_rng(seed)
    sp_mu, sp_sd = float(spread_train.mean()), max(1e-6, float(spread_train.std()))
    sp_tr_z = (spread_train - sp_mu) / sp_sd
    sp_te_z = (spread_test - sp_mu) / sp_sd

    log_x_tr_lag = np.empty_like(x_train)
    log_x_tr_lag[0] = math.log(max(1e-6, float(np.mean(x_train))))
    log_x_tr_lag[1:] = np.log(np.maximum(1e-6, x_train[:-1]))
    sp_tr_lag = np.concatenate([[sp_tr_z[0]], sp_tr_z[:-1]])
    obi_tr_lag = np.concatenate([[obi_train[0]], obi_train[:-1]])

    log_x_te_lag = np.concatenate([[math.log(max(1e-6, x_train[-1]))], np.log(np.maximum(1e-6, x_test[:-1]))])
    sp_te_lag = np.concatenate([[sp_tr_z[-1]], sp_te_z[:-1]])
    obi_te_lag = np.concatenate([[obi_train[-1]], obi_test[:-1]])
    lp_init = float(np.mean(np.log(np.maximum(1e-6, x_train))))

    def unpack(th: np.ndarray) -> np.ndarray:
        omega = th[0]
        pers = 0.99 * math.tanh(th[1])
        share = 0.5 * math.tanh(th[2])
        alpha = pers * share
        beta = pers - alpha
        d_sp = th[3]
        d_obi = th[4]
        gamma = 0.1 + math.exp(th[5])
        return np.array([omega, alpha, beta, d_sp, d_obi, gamma], dtype=np.float64)

    def nll_fn(th: np.ndarray) -> float:
        om, al, be, dsp, dob, ga = unpack(th)
        nll, _, _, _ = _log_acd_weibull_nll_and_resid(
            x_train, log_x_tr_lag, sp_tr_lag, obi_tr_lag, om, al, be, dsp, dob, ga, lp_init
        )
        return nll

    starts = [np.array([0.0, 1.3, 0.3, 0.0, 0.0, math.log(1.1)])]
    for _ in range(max(0, n_starts - 1)):
        starts.append(starts[0] + rng.normal(0.0, 0.45, size=6))
    bounds = [(-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0), (-3.0, 3.0), (-3.0, 3.0), (-4.0, 2.5)]
    res = _multistart_mle(nll_fn, starts, bounds=bounds)
    p_hat = unpack(res.x)
    se = _delta_method_se(nll_fn, res.x, unpack)

    nll_tr, psi_tr, res_tr, last_lp = _log_acd_weibull_nll_and_resid(
        x_train, log_x_tr_lag, sp_tr_lag, obi_tr_lag, *p_hat, lp_init
    )
    lp_te0 = (
        p_hat[0]
        + p_hat[1] * log_x_te_lag[0]
        + p_hat[2] * last_lp
        + p_hat[3] * sp_te_lag[0]
        + p_hat[4] * obi_te_lag[0]
    )
    nll_te, psi_te, res_te, _ = _log_acd_weibull_nll_and_resid(
        x_test, log_x_te_lag, sp_te_lag, obi_te_lag, *p_hat, lp_te0
    )

    jac_tr = float(np.sum(np.log(np.maximum(EPS, s_train)))) if s_train is not None else 0.0
    jac_te = float(np.sum(np.log(np.maximum(EPS, s_test)))) if s_test is not None else 0.0
    train_ll = -nll_tr - jac_tr
    test_ll = -nll_te - jac_te
    aic, bic = _aic_bic(train_ll, len(p_hat), len(x_train))

    return ModelFit(
        name="Log-ACD(1,1) + OBI/Spr",
        event_group="A_trade_arrivals",
        param_names=["omega", "alpha", "beta", "delta_spread", "delta_obi", "gamma"],
        params=p_hat,
        std_errors=se,
        train_ll=train_ll,
        test_ll=test_ll,
        n_train=len(x_train),
        n_test=len(x_test),
        aic=aic,
        bic=bic,
        train_residuals=res_tr,
        test_residuals=res_te,
        diagnostics=time_rescaling_diagnostics(res_te),
        true_params=true_params,
        extra={"psi_train": psi_tr, "psi_test": psi_te},
    )


def fit_univariate_hawkes(
    times_train: np.ndarray,
    times_test: np.ndarray,
    t_start: float,
    t_split: float,
    t_end: float,
    n_starts: int = 5,
    seed: int = 4,
    true_params: Optional[Dict[str, float]] = None,
) -> ModelFit:
    """Fit univariate exponential Hawkes with O(N) recursion and enforced alpha/beta < 1."""
    rng = np.random.default_rng(seed)
    base_rate = len(times_train) / max(1e-6, t_split - t_start)

    def unpack(th: np.ndarray) -> np.ndarray:
        mu = math.exp(th[0])
        branch = 0.995 * _sigmoid(th[1])
        beta = math.exp(th[2])
        alpha = branch * beta
        return np.array([mu, alpha, beta, branch], dtype=np.float64)

    def nll_fn(th: np.ndarray) -> float:
        mu, al, be, _ = unpack(th)
        nll, _, _, _ = _hawkes_uni_nll_and_resid(times_train, t_start, t_split, mu, al, be, 0.0, t_start)
        return nll

    starts = [np.array([math.log(max(1e-3, 0.5 * base_rate)), _logit(0.45), math.log(1.5)])]
    for _ in range(max(0, n_starts - 1)):
        starts.append(starts[0] + rng.normal(0.0, 0.8, size=3))
    bounds = [(-10.0, 8.0), (-6.0, 6.0), (-6.0, 8.0)]
    res = _multistart_mle(nll_fn, starts, bounds=bounds)
    p_hat = unpack(res.x)
    se = _delta_method_se(nll_fn, res.x, unpack)

    nll_tr, res_tr, r_split, t_last = _hawkes_uni_nll_and_resid(
        times_train, t_start, t_split, p_hat[0], p_hat[1], p_hat[2], 0.0, t_start
    )
    # Strictly causal carryover of state R at t_split into the out-of-sample test interval
    nll_te, res_te, _, _ = _hawkes_uni_nll_and_resid(
        times_test, t_split, t_end, p_hat[0], p_hat[1], p_hat[2], r_split, t_last
    )
    train_ll = -nll_tr
    test_ll = -nll_te
    # k=3 free parameters (mu, alpha, beta); branching ratio is derived
    aic, bic = _aic_bic(train_ll, 3, max(1, len(times_train) - 1))

    return ModelFit(
        name="Univariate Hawkes",
        event_group="A_trade_arrivals",
        param_names=["mu", "alpha", "beta", "branching_ratio"],
        params=p_hat,
        std_errors=se,
        train_ll=train_ll,
        test_ll=test_ll,
        n_train=max(1, len(times_train) - 1),
        n_test=max(1, len(times_test)),
        aic=aic,
        bic=bic,
        train_residuals=res_tr,
        test_residuals=res_te,
        diagnostics=time_rescaling_diagnostics(res_te),
        true_params=true_params,
        extra={"r_split": r_split},
    )


def _spectral_radius_2x2(b: np.ndarray) -> float:
    disc = (b[0, 0] - b[1, 1]) ** 2 + 4.0 * b[0, 1] * b[1, 0]
    return float(0.5 * ((b[0, 0] + b[1, 1]) + math.sqrt(max(0.0, disc))))


def fit_bivariate_hawkes(
    times_train: np.ndarray,
    types_train: np.ndarray,
    times_test: np.ndarray,
    types_test: np.ndarray,
    t_start: float,
    t_split: float,
    t_end: float,
    n_starts: int = 5,
    seed: int = 5,
    true_params: Optional[Dict[str, float]] = None,
) -> ModelFit:
    """Fit bivariate exponential Hawkes (0=buy, 1=sell) reporting branching matrix & spectral radius."""
    rng = np.random.default_rng(seed)
    span = max(1e-6, t_split - t_start)
    r0_base = max(1e-3, float(np.sum(types_train == 0)) / span)
    r1_base = max(1e-3, float(np.sum(types_train == 1)) / span)

    def unpack(th: np.ndarray) -> np.ndarray:
        mu0, mu1 = math.exp(th[0]), math.exp(th[1])
        br00, br01, br10, br11 = math.exp(th[2]), math.exp(th[3]), math.exp(th[4]), math.exp(th[5])
        b00, b01, b10, b11 = math.exp(th[6]), math.exp(th[7]), math.exp(th[8]), math.exp(th[9])
        a00, a01, a10, a11 = br00 * b00, br01 * b01, br10 * b10, br11 * b11
        disc = (br00 - br11) ** 2 + 4.0 * br01 * br10
        rho = 0.5 * ((br00 + br11) + math.sqrt(max(0.0, disc)))
        return np.array(
            [mu0, mu1, a00, a01, a10, a11, b00, b01, b10, b11, br00, br01, br10, br11, rho],
            dtype=np.float64,
        )

    def nll_fn(th: np.ndarray) -> float:
        p = unpack(th)
        nll, _, _, _, _, _, _, _ = _hawkes_biv_nll_and_resid(
            times_train, types_train, t_start, t_split,
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9],
            0.0, 0.0, 0.0, 0.0, t_start,
        )
        return nll

    base = np.array([
        math.log(0.5 * r0_base), math.log(0.5 * r1_base),
        math.log(0.30), math.log(0.15), math.log(0.15), math.log(0.30),
        math.log(1.5), math.log(1.5), math.log(1.5), math.log(1.5),
    ])
    starts = [base]
    for _ in range(max(0, n_starts - 1)):
        starts.append(base + rng.normal(0.0, 0.5, size=10))
    bounds = [(-10.0, 8.0)] * 2 + [(-8.0, 1.0)] * 4 + [(-6.0, 7.0)] * 4
    res = _multistart_mle(nll_fn, starts, bounds=bounds)
    p_hat = unpack(res.x)
    se = _delta_method_se(nll_fn, res.x, unpack)

    nll_tr, r0_tr, r1_tr, s00, s01, s10, s11, t_last = _hawkes_biv_nll_and_resid(
        times_train, types_train, t_start, t_split,
        p_hat[0], p_hat[1], p_hat[2], p_hat[3], p_hat[4], p_hat[5],
        p_hat[6], p_hat[7], p_hat[8], p_hat[9],
        0.0, 0.0, 0.0, 0.0, t_start,
    )
    nll_te, r0_te, r1_te, _, _, _, _, _ = _hawkes_biv_nll_and_resid(
        times_test, types_test, t_split, t_end,
        p_hat[0], p_hat[1], p_hat[2], p_hat[3], p_hat[4], p_hat[5],
        p_hat[6], p_hat[7], p_hat[8], p_hat[9],
        s00, s01, s10, s11, t_last,
    )
    train_ll = -nll_tr
    test_ll = -nll_te
    aic, bic = _aic_bic(train_ll, 10, len(times_train))

    return ModelFit(
        name="Bivariate Hawkes (Buy/Sell)",
        event_group="B_signed_stream",
        param_names=[
            "mu_buy", "mu_sell",
            "alpha_bb", "alpha_bs", "alpha_sb", "alpha_ss",
            "beta_bb", "beta_bs", "beta_sb", "beta_ss",
            "B_bb(self)", "B_bs(sell->buy)", "B_sb(buy->sell)", "B_ss(self)",
            "spectral_radius_rho",
        ],
        params=p_hat,
        std_errors=se,
        train_ll=train_ll,
        test_ll=test_ll,
        n_train=len(times_train),
        n_test=len(times_test),
        aic=aic,
        bic=bic,
        train_residuals=np.concatenate([r0_tr, r1_tr]),
        test_residuals=np.concatenate([r0_te, r1_te]),
        diagnostics={
            "buy": time_rescaling_diagnostics(r0_te),
            "sell": time_rescaling_diagnostics(r1_te),
            **time_rescaling_diagnostics(np.concatenate([r0_te, r1_te])),
        },
        true_params=true_params,
        extra={"split_state": (s00, s01, s10, s11, t_last)},
    )


def fit_competing_risks(
    cr_train: CompetingRisksData,
    cr_test: CompetingRisksData,
    n_starts: int = 5,
    seed: int = 6,
    true_params: Optional[Dict[str, float]] = None,
) -> ModelFit:
    """Fit cause-specific Weibull PH competing-risks model for mid-price moves (up vs down)."""
    rng = np.random.default_rng(seed)
    mean_dur = max(1e-3, float(np.mean(cr_train.move_durations)))
    p_up = max(0.05, min(0.95, float(np.mean(cr_train.causes == 0))))

    def unpack(th: np.ndarray) -> np.ndarray:
        k0 = math.exp(th[0])
        k1 = math.exp(th[5])
        return np.array([k0, th[1], th[2], th[3], th[4], k1, th[6], th[7], th[8], th[9]], dtype=np.float64)

    def nll_fn(th: np.ndarray) -> float:
        p = unpack(th)
        nll, _ = _competing_risks_nll_and_resid(
            cr_train.move_durations, cr_train.causes,
            cr_train.sub_start, cr_train.sub_end, cr_train.sub_event_idx,
            cr_train.sub_x, cr_train.last_sub_idx,
            *p,
        )
        return nll

    b0_init = math.log(p_up / mean_dur)
    b1_init = math.log((1.0 - p_up) / mean_dur)
    base = np.array([0.0, b0_init, 0.0, 0.0, 0.0, 0.0, b1_init, 0.0, 0.0, 0.0])
    starts = [base]
    for _ in range(max(0, n_starts - 1)):
        starts.append(base + rng.normal(0.0, 0.25, size=10))
    bounds = [(-1.5, 1.5)] + [(-10.0, 10.0)] * 4 + [(-1.5, 1.5)] + [(-10.0, 10.0)] * 4
    res = _multistart_mle(nll_fn, starts, bounds=bounds)
    p_hat = unpack(res.x)
    se = _delta_method_se(nll_fn, res.x, unpack)

    nll_tr, res_tr = _competing_risks_nll_and_resid(
        cr_train.move_durations, cr_train.causes,
        cr_train.sub_start, cr_train.sub_end, cr_train.sub_event_idx,
        cr_train.sub_x, cr_train.last_sub_idx,
        *p_hat,
    )
    nll_te, res_te = _competing_risks_nll_and_resid(
        cr_test.move_durations, cr_test.causes,
        cr_test.sub_start, cr_test.sub_end, cr_test.sub_event_idx,
        cr_test.sub_x, cr_test.last_sub_idx,
        *p_hat,
    )
    train_ll = -nll_tr
    test_ll = -nll_te
    aic, bic = _aic_bic(train_ll, 10, len(cr_train.move_durations))

    return ModelFit(
        name="Competing Risks (Up vs Down)",
        event_group="C_mid_moves",
        param_names=[
            "k_up", "b0_up", "b_obi_up", "b_spread_up", "b_vol_up",
            "k_down", "b0_down", "b_obi_down", "b_spread_down", "b_vol_down",
        ],
        params=p_hat,
        std_errors=se,
        train_ll=train_ll,
        test_ll=test_ll,
        n_train=len(cr_train.move_durations),
        n_test=len(cr_test.move_durations),
        aic=aic,
        bic=bic,
        train_residuals=res_tr,
        test_residuals=res_te,
        diagnostics=time_rescaling_diagnostics(res_te),
        true_params=true_params,
    )


# ---------------------------------------------------------------------------
# Intensity evaluation & plotting
# ---------------------------------------------------------------------------


def _eval_uni_intensity_grid(
    grid_t: np.ndarray,
    hist_times: np.ndarray,
    mu: float,
    alpha: float,
    beta: float,
) -> np.ndarray:
    out = np.empty_like(grid_t)
    j = 0
    r = 0.0
    t_prev = float(hist_times[0]) if len(hist_times) else float(grid_t[0])
    n_h = len(hist_times)
    for i, tg in enumerate(grid_t):
        while j < n_h and hist_times[j] < tg:
            r *= math.exp(-beta * max(0.0, hist_times[j] - t_prev))
            r += 1.0
            t_prev = float(hist_times[j])
            j += 1
        r_tg = r * math.exp(-beta * max(0.0, float(tg) - t_prev))
        out[i] = mu + alpha * r_tg
    return out


def _eval_biv_intensity_grid(
    grid_t: np.ndarray,
    hist_times: np.ndarray,
    hist_types: np.ndarray,
    p: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    mu0, mu1 = float(p[0]), float(p[1])
    a = np.array([[p[2], p[3]], [p[4], p[5]]], dtype=np.float64)
    b = np.array([[p[6], p[7]], [p[8], p[9]]], dtype=np.float64)
    l0 = np.empty_like(grid_t)
    l1 = np.empty_like(grid_t)
    r = np.zeros((2, 2), dtype=np.float64)
    j = 0
    t_prev = float(hist_times[0]) if len(hist_times) else float(grid_t[0])
    n_h = len(hist_times)
    for i, tg in enumerate(grid_t):
        while j < n_h and hist_times[j] < tg:
            dt = max(0.0, float(hist_times[j]) - t_prev)
            r *= np.exp(-b * dt)
            r[:, int(hist_types[j])] += 1.0
            t_prev = float(hist_times[j])
            j += 1
        rt = r * np.exp(-b * max(0.0, float(tg) - t_prev))
        l0[i] = mu0 + a[0, 0] * rt[0, 0] + a[0, 1] * rt[0, 1]
        l1[i] = mu1 + a[1, 0] * rt[1, 0] + a[1, 1] * rt[1, 1]
    return l0, l1


def _competing_risks_prob_up(p: np.ndarray, obi: float, spread_z: float = 0.0, vol_z: float = 0.0) -> float:
    """Compute P(mid moves up before down | z) by log-grid numerical quadrature."""
    k0, b00, b01, b02, b03, k1, b10, b11, b12, b13 = p
    r0 = math.exp(b00 + b01 * obi + b02 * spread_z + b03 * vol_z)
    r1 = math.exp(b10 + b11 * obi + b12 * spread_z + b13 * vol_z)
    t_grid = np.geomspace(1e-4, 60.0, 400)
    h0 = k0 * (t_grid ** (k0 - 1.0)) * r0
    h1 = k1 * (t_grid ** (k1 - 1.0)) * r1
    surv = np.exp(-np.clip((t_grid ** k0) * r0 + (t_grid ** k1) * r1, 0.0, 80.0))
    p_up = float(np.trapezoid(h0 * surv, t_grid) if hasattr(np, "trapezoid") else np.trapz(h0 * surv, t_grid))
    p_dn = float(np.trapezoid(h1 * surv, t_grid) if hasattr(np, "trapezoid") else np.trapz(h1 * surv, t_grid))
    tot = p_up + p_dn
    return p_up / tot if tot > EPS else 0.5


def save_plots(
    out_dir: Path,
    stream: TradeStream,
    season_model: Dict[str, Any],
    signed: SignedStream,
    uni_fit: ModelFit,
    biv_fit: ModelFit,
    cr_fit: ModelFit,
    all_fits: Sequence[ModelFit],
    t_split: float,
) -> List[Path]:
    """Generate diagnostic, seasonality, intensity, and competing-risks hazard plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    # 1. Diurnal seasonality + raw vs adjusted durations
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    u_grid = np.linspace(0.0, 1.0, 200)
    s_grid = apply_diurnal_seasonality(u_grid, season_model)
    axes[0].plot(u_grid, s_grid, lw=2.0, color="#0ea5e9")
    axes[0].set_title("Estimated Intraday Diurnal Factor s(t)")
    axes[0].set_xlabel("Session Fraction (0=Open, 1=Close)")
    axes[0].set_ylabel("Expected Duration Scale (s)")
    axes[0].grid(alpha=0.25)

    adj_d = stream.durations / np.maximum(EPS, apply_diurnal_seasonality(stream.tod_frac[1:], season_model))
    axes[1].hist(np.clip(stream.durations, 0, np.percentile(stream.durations, 98)), bins=40, alpha=0.5, label="Raw tau (s)", density=True)
    axes[1].hist(np.clip(adj_d, 0, np.percentile(adj_d, 98)), bins=40, alpha=0.5, label="De-seasonalized x", density=True)
    axes[1].set_title("Raw vs De-seasonalized Durations")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    p1 = out_dir / "acd_seasonality_and_diagnostics.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    saved.append(p1)

    # 2. Fitted Univariate & Bivariate Hawkes intensities on a test-window zoom
    win_start = t_split
    win_end = min(stream.t_end, t_split + min(120.0, max(20.0, 0.25 * (stream.t_end - t_split))))
    g = np.linspace(win_start, win_end, 400)
    lam_u = _eval_uni_intensity_grid(g, stream.times, uni_fit.params[0], uni_fit.params[1], uni_fit.params[2])
    lam_b, lam_s = _eval_biv_intensity_grid(g, signed.times, signed.types, biv_fit.params)

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    axes[0].plot(g - win_start, lam_u, color="#2563eb", lw=1.4, label="Univariate Hawkes λ(t)")
    ev_u = stream.times[(stream.times >= win_start) & (stream.times <= win_end)] - win_start
    axes[0].scatter(ev_u, np.zeros_like(ev_u), marker="|", s=45, color="#1e293b", alpha=0.6, label="Trades")
    axes[0].set_title("Fitted Univariate Hawkes Intensity (OOS Window)")
    axes[0].set_ylabel("Events / s")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.25)

    axes[1].plot(g - win_start, lam_b, color="#16a34a", lw=1.3, label="Buy intensity λ_buy(t)")
    axes[1].plot(g - win_start, lam_s, color="#dc2626", lw=1.3, label="Sell intensity λ_sell(t)")
    ev_m = (signed.times >= win_start) & (signed.times <= win_end)
    eb = signed.times[ev_m & (signed.types == 0)] - win_start
    es = signed.times[ev_m & (signed.types == 1)] - win_start
    axes[1].scatter(eb, np.zeros_like(eb), marker="|", s=45, color="#16a34a", alpha=0.7)
    axes[1].scatter(es, np.zeros_like(es) - 0.05 * max(1.0, float(lam_s.max())), marker="|", s=45, color="#dc2626", alpha=0.7)
    axes[1].set_title(f"Fitted Bivariate Hawkes (Spectral Radius ρ={biv_fit.params[-1]:.3f})")
    axes[1].set_xlabel("Seconds into OOS Window")
    axes[1].set_ylabel("Events / s")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    p2 = out_dir / "hawkes_intensity.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    saved.append(p2)

    # 3. Competing-risks hazards & P(up | OBI)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    tau_g = np.linspace(0.05, 5.0, 200)
    k0, b00, b01, b02, b03, k1, b10, b11, b12, b13 = cr_fit.params
    h_up_p = k0 * (tau_g ** (k0 - 1.0)) * math.exp(b00 + b01 * 0.5)
    h_dn_p = k1 * (tau_g ** (k1 - 1.0)) * math.exp(b10 + b11 * 0.5)
    h_up_n = k0 * (tau_g ** (k0 - 1.0)) * math.exp(b00 - b01 * 0.5)
    h_dn_n = k1 * (tau_g ** (k1 - 1.0)) * math.exp(b10 - b11 * 0.5)
    axes[0].plot(tau_g, h_up_p, color="#16a34a", label="h_up (OBI=+0.5)")
    axes[0].plot(tau_g, h_dn_p, color="#dc2626", ls="--", label="h_down (OBI=+0.5)")
    axes[0].plot(tau_g, h_up_n, color="#16a34a", ls=":", label="h_up (OBI=-0.5)")
    axes[0].plot(tau_g, h_dn_n, color="#dc2626", label="h_down (OBI=-0.5)")
    axes[0].set_title("Cause-Specific Weibull Hazards")
    axes[0].set_xlabel("Waiting Time τ (s)")
    axes[0].set_ylabel("Hazard Rate")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    obi_g = np.linspace(-0.95, 0.95, 60)
    p_up_g = [_competing_risks_prob_up(cr_fit.params, float(o)) for o in obi_g]
    axes[1].plot(obi_g, p_up_g, color="#4f46e5", lw=2.0)
    axes[1].axhline(0.5, color="#94a3b8", ls="--", lw=1.0)
    axes[1].set_title("Implied P(Next Mid Move = Up | OBI)")
    axes[1].set_xlabel("Order Book Imbalance (OBI)")
    axes[1].set_ylabel("Probability")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    p3 = out_dir / "competing_risks_hazards.png"
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    saved.append(p3)

    # 4. Time-rescaling Exp(1) QQ plots for all models
    n_m = len(all_fits)
    ncols = 3
    nrows = math.ceil(n_m / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.5, 3.8 * nrows))
    flat_ax = np.atleast_1d(axes).ravel()
    for ax, fit in zip(flat_ax, all_fits):
        r = fit.test_residuals[np.isfinite(fit.test_residuals) & (fit.test_residuals > 0)]
        r_sorted = np.sort(r)
        probs = (np.arange(1, len(r_sorted) + 1) - 0.5) / max(1, len(r_sorted))
        theo = stats.expon.ppf(probs, scale=1.0)
        cap = float(np.percentile(np.concatenate([theo, r_sorted]), 99)) if len(r_sorted) else 5.0
        ax.scatter(theo, r_sorted, s=8, alpha=0.55, color="#0284c7")
        ax.plot([0, cap], [0, cap], color="#dc2626", lw=1.2, ls="--")
        ax.set_xlim(0, cap)
        ax.set_ylim(0, cap)
        d = fit.diagnostics
        ax.set_title(f"{fit.name}\nKS p={d['ks_p']:.3f} | LB p={d['lb_p']:.3f}", fontsize=9)
        ax.set_xlabel("Exp(1) Theoretical Quantiles")
        ax.set_ylabel("Residual Quantiles")
        ax.grid(alpha=0.25)
    for ax in flat_ax[n_m:]:
        ax.axis("off")
    fig.tight_layout()
    p4 = out_dir / "residuals_qq_acf.png"
    fig.savefig(p4, dpi=140)
    plt.close(fig)
    saved.append(p4)

    return saved


# ---------------------------------------------------------------------------
# Tabular reporting
# ---------------------------------------------------------------------------


def print_parameter_table(fit: ModelFit) -> None:
    print(f"\n=== {fit.name} [{fit.event_group}] ===")
    has_true = fit.true_params is not None
    header = f"{'Parameter':<22} {'Estimate':>11} {'StdErr':>11}"
    if has_true:
        header += f" {'True':>11} {'z-bias':>9}"
    print(header)
    print("-" * len(header))
    for name, est, se in zip(fit.param_names, fit.params, fit.std_errors):
        se_str = f"{se:11.5f}" if np.isfinite(se) else f"{'nan':>11}"
        line = f"{name:<22} {est:11.5f} {se_str}"
        if has_true and fit.true_params is not None and name in fit.true_params:
            tv = fit.true_params[name]
            zb = (est - tv) / se if (np.isfinite(se) and se > 1e-12) else float("nan")
            zb_str = f"{zb:9.2f}" if np.isfinite(zb) else f"{'nan':>9}"
            line += f" {tv:11.5f} {zb_str}"
        print(line)
    d = fit.diagnostics
    print(
        f"  OOS Exp(1) residuals (n={d['n']}): mean={d['mean']:.3f}, std={d['std']:.3f}, "
        f"KS={d['ks_stat']:.3f} (p={d['ks_p']:.3f}), LB={d['lb_q']:.2f} (p={d['lb_p']:.3f}), LB² p={d['lb2_p']:.3f}"
    )


def print_comparison_table(fits: Sequence[ModelFit]) -> None:
    groups: Dict[str, List[ModelFit]] = {}
    for f in fits:
        groups.setdefault(f.event_group, []).append(f)

    labels = {
        "A_trade_arrivals": "GROUP A — Raw-Time Trade Arrivals (Comparable; ACD uses Jacobian -log s(t_i))",
        "B_signed_stream": "GROUP B — Signed Buy/Sell Trade Stream (Marked process; NOT comparable to A/C)",
        "C_mid_moves": "GROUP C — Mid-Price Moves Up vs Down (Competing risks; NOT comparable to A/B)",
    }
    print("\n" + "=" * 102)
    print("MODEL COMPARISON TABLE (grouped strictly by identical event space)")
    print("=" * 102)
    for g_key in ["A_trade_arrivals", "B_signed_stream", "C_mid_moves"]:
        if g_key not in groups:
            continue
        print(f"\n{labels[g_key]}")
        print(f"{'Model':<28} {'TrainLL':>11} {'TestLL':>11} {'TestLL/ev':>10} {'AIC':>11} {'BIC':>11} {'KS p':>7} {'LB p':>7}")
        print("-" * 102)
        for f in sorted(groups[g_key], key=lambda m: m.aic):
            d = f.diagnostics
            print(
                f"{f.name:<28} {f.train_ll:11.2f} {f.test_ll:11.2f} {f.test_ll / max(1, f.n_test):10.4f} "
                f"{f.aic:11.2f} {f.bic:11.2f} {d['ks_p']:7.3f} {d['lb_p']:7.3f}"
            )


def _fit_to_summary_dict(fit: ModelFit) -> Dict[str, Any]:
    return {
        "name": fit.name,
        "event_group": fit.event_group,
        "params": {k: float(v) for k, v in zip(fit.param_names, fit.params)},
        "std_errors": {k: (float(v) if np.isfinite(v) else None) for k, v in zip(fit.param_names, fit.std_errors)},
        "train_ll": float(fit.train_ll),
        "test_ll": float(fit.test_ll),
        "n_train": int(fit.n_train),
        "n_test": int(fit.n_test),
        "aic": float(fit.aic),
        "bic": float(fit.bic),
        "diagnostics": {k: v for k, v in fit.diagnostics.items() if not isinstance(v, np.ndarray)},
        "true_params": fit.true_params,
    }


# ---------------------------------------------------------------------------
# CLI & main orchestration
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Model HFT tick data with ACD, Hawkes, and Competing Risks.")
    p.add_argument("--csv", type=str, default=None, help="Path to tick CSV (omit to run simulation + recovery check)")
    p.add_argument("--tz", type=str, default="Asia/Kolkata", help="Exchange timezone (default: Asia/Kolkata)")
    p.add_argument("--session-start", type=str, default="09:15", help="Exchange session start HH:MM")
    p.add_argument("--session-end", type=str, default="15:30", help="Exchange session end HH:MM")
    p.add_argument("--train-ratio", type=float, default=0.70, help="Chronological train split fraction")
    p.add_argument("--harmonics", type=int, default=3, help="Fourier harmonics for intraday seasonality")
    p.add_argument("--n-starts", type=int, default=5, help="Multi-start MLE restarts per model")
    p.add_argument("--vol-window", type=int, default=10, help="Rolling trade count for competing-risks recent volume")
    p.add_argument("--out-dir", type=str, default="microstructure_out", help="Directory for plots and JSON summary")
    p.add_argument("--no-plots", action="store_true", help="Skip saving PNG diagnostic plots")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--print-requirements", action="store_true", help="Print pip requirements and exit")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.print_requirements:
        print(REQUIREMENTS_TXT, end="")
        return 0

    print(f"Numba JIT enabled: {HAS_NUMBA}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    recovery_fits: List[ModelFit] = []
    if args.csv:
        print(f"Loading CSV: {args.csv}")
        raw_df = load_tick_csv(Path(args.csv), tz=args.tz)
        df = filter_exchange_hours(raw_df, args.session_start, args.session_end, tz=args.tz)
        cr_df = df
        print(f"Rows after exchange-hours filter ({args.session_start}-{args.session_end} {args.tz}): {len(df)} / {len(raw_df)}")
    else:
        print("No --csv supplied: simulating benchmark data with known ground-truth parameters...")
        sim = simulate_full_benchmark(tz=args.tz, seed=args.seed)
        df = filter_exchange_hours(sim["ticks_df"], args.session_start, args.session_end, tz=args.tz)
        cr_df = sim["cr_df"]

        # Ground-truth parameter recovery checks (each model on its own exact DGP)
        print("\n" + "#" * 102)
        print("SIMULATION PARAMETER RECOVERY CHECKS (exact DGPs)")
        print("#" * 102)
        acd_r = sim["acd_recovery"]
        cut_a = int(len(acd_r["wacd_x"]) * args.train_ratio)
        w_rec = fit_weibull_acd(
            acd_r["wacd_x"][:cut_a], acd_r["wacd_x"][cut_a:],
            n_starts=args.n_starts, seed=args.seed + 10, true_params=acd_r["wacd_true"],
        )
        l_rec = fit_log_acd_weibull(
            acd_r["log_x"][:cut_a], acd_r["log_x"][cut_a:],
            acd_r["log_spread"][:cut_a], acd_r["log_spread"][cut_a:],
            acd_r["log_obi"][:cut_a], acd_r["log_obi"][cut_a:],
            n_starts=args.n_starts, seed=args.seed + 11, true_params=acd_r["log_true"],
        )
        ut = sim["uni_recovery"]["times"]
        u_end = sim["uni_recovery"]["t_end"]
        u_split = args.train_ratio * u_end
        u_tr = ut[ut <= u_split]
        u_te = ut[ut > u_split]
        u_rec = fit_univariate_hawkes(
            u_tr, u_te, 0.0, u_split, u_end,
            n_starts=args.n_starts, seed=args.seed + 12,
            true_params={**sim["uni_recovery"]["true"], "branching_ratio": sim["uni_recovery"]["true"]["alpha"] / sim["uni_recovery"]["true"]["beta"]},
        )
        bt = sim["biv_recovery"]["times"]
        by = sim["biv_recovery"]["types"]
        b_end = sim["biv_recovery"]["t_end"]
        b_split = args.train_ratio * b_end
        ba = sim["biv_recovery"]["alpha"]
        bb = sim["biv_recovery"]["beta"]
        b_br = ba / bb
        b_true_map = {
            "mu_buy": sim["biv_recovery"]["mu"][0],
            "mu_sell": sim["biv_recovery"]["mu"][1],
            "alpha_bb": float(ba[0, 0]), "alpha_bs": float(ba[0, 1]),
            "alpha_sb": float(ba[1, 0]), "alpha_ss": float(ba[1, 1]),
            "beta_bb": float(bb[0, 0]), "beta_bs": float(bb[0, 1]),
            "beta_sb": float(bb[1, 0]), "beta_ss": float(bb[1, 1]),
            "B_bb(self)": float(b_br[0, 0]), "B_bs(sell->buy)": float(b_br[0, 1]),
            "B_sb(buy->sell)": float(b_br[1, 0]), "B_ss(self)": float(b_br[1, 1]),
            "spectral_radius_rho": _spectral_radius_2x2(b_br),
        }
        b_rec = fit_bivariate_hawkes(
            bt[bt <= b_split], by[bt <= b_split], bt[bt > b_split], by[bt > b_split],
            0.0, b_split, b_end, n_starts=args.n_starts, seed=args.seed + 13, true_params=b_true_map,
        )
        recovery_fits = [w_rec, l_rec, u_rec, b_rec]
        for rf in recovery_fits:
            print_parameter_table(rf)

    # Full unified tick pipeline (real CSV or simulated tick stream)
    stream = build_trade_stream(df, args.session_start, args.session_end)
    signed = build_signed_stream(df)
    cr_all = build_competing_risks_data(cr_df, vol_window_trades=args.vol_window)
    print(
        f"\nAggregated trade stream: {len(stream.times)} events ({stream.n_zero_agg} zero-duration trades aggregated) | "
        f"Signed stream: {len(signed.times)} events ({signed.n_cross_side_ties} cross-side ties) | "
        f"Mid-price moves: {len(cr_all.move_durations)}"
    )

    n_ev = len(stream.times)
    split_idx = int(n_ev * args.train_ratio)
    t_split = float(stream.times[split_idx - 1])

    # Fit seasonality strictly on training durations (no look-ahead)
    dur_tr = stream.durations[: split_idx - 1]
    dur_te = stream.durations[split_idx - 1 :]
    tod_tr = stream.tod_frac[1:split_idx]
    tod_te = stream.tod_frac[split_idx:]
    season_model = fit_diurnal_seasonality(tod_tr, dur_tr, n_harmonics=args.harmonics)
    s_tr = apply_diurnal_seasonality(tod_tr, season_model)
    s_te = apply_diurnal_seasonality(tod_te, season_model)
    x_tr = dur_tr / np.maximum(EPS, s_tr)
    x_te = dur_te / np.maximum(EPS, s_te)

    # Group A: strictly comparable raw-time trade-arrival models
    wacd_fit = fit_weibull_acd(x_tr, x_te, s_tr, s_te, n_starts=args.n_starts, seed=args.seed)
    ggacd_fit = fit_gengamma_acd(x_tr, x_te, s_tr, s_te, n_starts=args.n_starts, seed=args.seed + 1)
    log_fit = fit_log_acd_weibull(
        x_tr, x_te,
        stream.spreads[1:split_idx], stream.spreads[split_idx:],
        stream.obis[1:split_idx], stream.obis[split_idx:],
        s_tr, s_te,
        n_starts=args.n_starts, seed=args.seed + 2,
    )
    uni_fit = fit_univariate_hawkes(
        stream.times[:split_idx], stream.times[split_idx:],
        stream.t_start, t_split, stream.t_end,
        n_starts=args.n_starts, seed=args.seed + 3,
    )

    # Group B: signed buy/sell stream (bivariate Hawkes)
    s_mask = signed.times <= t_split
    biv_fit = fit_bivariate_hawkes(
        signed.times[s_mask], signed.types[s_mask],
        signed.times[~s_mask], signed.types[~s_mask],
        signed.t_start, t_split, signed.t_end,
        n_starts=args.n_starts, seed=args.seed + 4,
    )

    # Group C: mid-price move competing risks (covariates scaled strictly on train)
    cr_split = int(len(cr_all.move_durations) * args.train_ratio)
    cr_tr, cr_scaler = subset_competing_risks(cr_all, 0, cr_split, mean_std=None)
    cr_te, _ = subset_competing_risks(cr_all, cr_split, len(cr_all.move_durations), mean_std=cr_scaler)
    cr_true_map = None
    if not args.csv:
        ct = sim["cr_true"]
        cr_true_map = {
            "k_up": ct["k0"], "b0_up": ct["b0"][0], "b_obi_up": ct["b0"][1], "b_spread_up": ct["b0"][2], "b_vol_up": ct["b0"][3],
            "k_down": ct["k1"], "b0_down": ct["b1"][0], "b_obi_down": ct["b1"][1], "b_spread_down": ct["b1"][2], "b_vol_down": ct["b1"][3],
        }
    cr_fit = fit_competing_risks(cr_tr, cr_te, n_starts=args.n_starts, seed=args.seed + 5, true_params=cr_true_map)

    all_fits = [wacd_fit, ggacd_fit, log_fit, uni_fit, biv_fit, cr_fit]
    print("\n" + "#" * 102)
    print("UNIFIED TICK DATASET ESTIMATES & DIAGNOSTICS")
    print("#" * 102)
    for fit in all_fits:
        print_parameter_table(fit)
    print_comparison_table(all_fits)

    saved_plots: List[Path] = []
    if not args.no_plots:
        saved_plots = save_plots(out_dir, stream, season_model, signed, uni_fit, biv_fit, cr_fit, all_fits, t_split)
        print("\nSaved plots:")
        for sp in saved_plots:
            print(f"  - {sp}")

    summary = {
        "source": args.csv or "simulation",
        "numba_enabled": HAS_NUMBA,
        "models": [_fit_to_summary_dict(f) for f in all_fits],
        "recovery_models": [_fit_to_summary_dict(f) for f in recovery_fits],
        "plots": [str(p) for p in saved_plots],
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved JSON summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

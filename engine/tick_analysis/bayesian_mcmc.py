"""Bayesian Student-t Metropolis-Hastings MCMC distribution estimator (pure stdlib).

Estimates the joint posterior p(mu, log_sigma, log_nu | returns) for log-returns
in basis points (bps), capturing both return drift and fat tails:
  - Weakly informative Normal prior on mu
  - Half-Normal/log-Normal prior on sigma
  - Weakly informative prior on degrees of freedom nu (2.2 .. 40)
Computes burn-in, acceptance rate, lag-1 ESS estimate, 90%/95% credible bands,
P(mu > 0), posterior mean histogram, and posterior predictive next-step quantiles.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List


def _log_student_t_likelihood(xs: List[float], mu: float, sigma: float, nu: float) -> float:
    c = (
        math.lgamma(0.5 * (nu + 1.0))
        - math.lgamma(0.5 * nu)
        - 0.5 * math.log(nu * math.pi)
        - math.log(sigma)
    )
    inv_nu_sig2 = 1.0 / (nu * sigma * sigma)
    exp_term = -0.5 * (nu + 1.0)
    total = len(xs) * c
    for x in xs:
        d = x - mu
        total += exp_term * math.log1p(d * d * inv_nu_sig2)
    return total


def _quantile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _ess(samples: List[float]) -> float:
    n = len(samples)
    if n < 20:
        return float(n)
    mu = sum(samples) / n
    var = sum((x - mu) ** 2 for x in samples)
    if var <= 1e-18:
        return float(n)
    num = sum((samples[i] - mu) * (samples[i - 1] - mu) for i in range(1, n))
    rho1 = max(-0.99, min(0.99, num / var))
    return round(max(1.0, n * (1.0 - rho1) / (1.0 + rho1)), 1)


def _student_t_sample(rng: random.Random, nu: float) -> float:
    z = rng.gauss(0.0, 1.0)
    chi2 = rng.gammavariate(0.5 * nu, 2.0)
    return z / math.sqrt(max(1e-9, chi2 / nu))


def _summarize(samples: List[float]) -> Dict[str, Any]:
    s = sorted(samples)
    n = len(s)
    mu = sum(s) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in s) / max(1, n - 1))
    return {
        "mean": round(mu, 4),
        "sd": round(sd, 4),
        "median": round(_quantile(s, 0.50), 4),
        "ci90": [round(_quantile(s, 0.05), 4), round(_quantile(s, 0.95), 4)],
        "ci95": [round(_quantile(s, 0.025), 4), round(_quantile(s, 0.975), 4)],
        "ess": _ess(samples),
    }


def _histogram(vals: List[float], bins: int = 16) -> List[Dict[str, float]]:
    if not vals:
        return []
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span <= 1e-9:
        return [{"center": round(lo, 4), "count": len(vals)}]
    width = span / bins
    counts = [0] * bins
    for v in vals:
        idx = min(bins - 1, max(0, int((v - lo) / width)))
        counts[idx] += 1
    return [{"center": round(lo + (i + 0.5) * width, 4), "count": counts[i]} for i in range(bins)]


def run_bayesian_mcmc(
    returns: List[float],
    draws: int = 1200,
    burn_in: int = 300,
    seed: int = 42,
) -> Dict[str, Any]:
    # Work in basis points for well-conditioned proposal scales
    xs = [r * 10000.0 for r in returns]
    # Subsample deterministically if extremely large so MCMC completes in <250ms
    if len(xs) > 400:
        stride = max(1, len(xs) // 400)
        xs = xs[::stride]

    n = len(xs)
    if n < 15:
        return {"ok": False, "error": "Need at least 15 return observations for Bayesian MCMC."}

    draws = max(400, min(4000, int(draws)))
    burn_in = max(100, min(1500, int(burn_in)))
    rng = random.Random(seed)

    emp_mu = sum(xs) / n
    emp_sd = max(0.05, math.sqrt(sum((x - emp_mu) ** 2 for x in xs) / max(1, n - 1)))

    # Initial state
    mu = emp_mu
    log_sig = math.log(emp_sd)
    log_nu = math.log(6.0)

    prior_mu_sd = max(5.0, emp_sd * 5.0)
    prior_log_sig_mu = math.log(emp_sd)

    def log_post(m: float, ls: float, ln: float) -> float:
        if ls < -7.0 or ls > 7.0 or ln < math.log(2.2) or ln > math.log(45.0):
            return -1e30
        sig = math.exp(ls)
        nu = math.exp(ln)
        lp = -0.5 * (m / prior_mu_sd) ** 2 - 0.5 * ((ls - prior_log_sig_mu) / 1.5) ** 2 - 0.5 * ((ln - math.log(8.0)) / 1.0) ** 2
        return lp + _log_student_t_likelihood(xs, m, sig, nu)

    cur_lp = log_post(mu, log_sig, log_nu)

    step_mu = max(0.02, emp_sd / math.sqrt(n) * 1.4)
    step_ls = max(0.04, 1.3 / math.sqrt(n))
    step_ln = 0.25

    accepted = 0
    total_iters = burn_in + draws
    mu_samples: List[float] = []
    sig_samples: List[float] = []
    nu_samples: List[float] = []
    pred_samples: List[float] = []

    for it in range(total_iters):
        p_mu = mu + rng.gauss(0.0, step_mu)
        p_ls = log_sig + rng.gauss(0.0, step_ls)
        p_ln = log_nu + rng.gauss(0.0, step_ln)
        prop_lp = log_post(p_mu, p_ls, p_ln)
        if math.log(max(1e-15, rng.random())) < (prop_lp - cur_lp):
            mu, log_sig, log_nu, cur_lp = p_mu, p_ls, p_ln, prop_lp
            if it >= burn_in:
                accepted += 1
        if it >= burn_in:
            sig = math.exp(log_sig)
            nu = math.exp(log_nu)
            mu_samples.append(mu)
            sig_samples.append(sig)
            nu_samples.append(nu)
            pred_samples.append(mu + sig * _student_t_sample(rng, nu))

    p_pos = sum(1 for m in mu_samples if m > 0) / len(mu_samples)
    pred_sorted = sorted(pred_samples)
    mu_sum = _summarize(mu_samples)
    sig_sum = _summarize(sig_samples)
    nu_sum = _summarize(nu_samples)

    tail_label = (
        "Heavy Tails (Fat-Tailed)" if nu_sum["median"] < 6.0
        else ("Moderate Tails" if nu_sum["median"] < 15.0 else "Near-Gaussian Tails")
    )

    return {
        "ok": True,
        "method": "Student-t Metropolis-Hastings MCMC",
        "obs_used": n,
        "draws": draws,
        "burn_in": burn_in,
        "acceptance_rate_pct": round(100.0 * accepted / draws, 1),
        "units": "bps per observation",
        "prob_positive_drift_pct": round(100.0 * p_pos, 1),
        "tail_regime": tail_label,
        "mu_bps": mu_sum,
        "sigma_bps": sig_sum,
        "nu_df": nu_sum,
        "predictive_next_bps": {
            "p05": round(_quantile(pred_sorted, 0.05), 3),
            "p25": round(_quantile(pred_sorted, 0.25), 3),
            "p50": round(_quantile(pred_sorted, 0.50), 3),
            "p75": round(_quantile(pred_sorted, 0.75), 3),
            "p95": round(_quantile(pred_sorted, 0.95), 3),
        },
        "mu_histogram": _histogram(mu_samples, bins=16),
    }

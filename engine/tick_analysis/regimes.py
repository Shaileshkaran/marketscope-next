"""Regime-switching algorithms (pure stdlib):
  - 3-State Gaussian HMM fitted via Baum-Welch EM + Viterbi path
  - Transition matrix & expected regime durations
  - 2-State rolling-volatility variance-switching classifier
  - CUSUM structural change-point detector
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

STATE_NAMES = ("CALM", "NORMAL_TREND", "HIGH_VOL")


def _log_gauss(x: float, mu: float, sigma: float) -> float:
    s = max(1e-8, sigma)
    z = (x - mu) / s
    return -0.5 * math.log(2.0 * math.pi) - math.log(s) - 0.5 * z * z


def _logsumexp(vals: List[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def _fit_hmm_3state(returns: List[float], max_iter: int = 12) -> Dict[str, Any]:
    xs = [r * 10000.0 for r in returns]  # bps
    n = len(xs)
    if n < 30:
        return {"ok": False, "error": "Need at least 30 returns for 3-state HMM."}

    abs_sorted = sorted(abs(x) for x in xs)
    q30 = max(0.05, abs_sorted[int(0.30 * (n - 1))])
    q65 = max(q30 * 1.4, abs_sorted[int(0.65 * (n - 1))])
    q90 = max(q65 * 1.4, abs_sorted[int(0.90 * (n - 1))])

    k = 3
    pi = [0.45, 0.35, 0.20]
    trans = [
        [0.88, 0.09, 0.03],
        [0.10, 0.82, 0.08],
        [0.05, 0.15, 0.80],
    ]
    mus = [0.0, sum(xs) / n, 0.0]
    sigs = [q30, q65, q90]

    gamma: List[List[float]] = []
    for _ in range(max_iter):
        # Forward (log-space scaled via probabilities)
        alpha = [[0.0] * k for _ in range(n)]
        scales = [1.0] * n
        em0 = [math.exp(max(-40.0, _log_gauss(xs[0], mus[s], sigs[s]))) for s in range(k)]
        tot0 = sum(pi[s] * em0[s] for s in range(k)) or 1e-300
        scales[0] = tot0
        for s in range(k):
            alpha[0][s] = (pi[s] * em0[s]) / tot0

        for t in range(1, n):
            em = [math.exp(max(-40.0, _log_gauss(xs[t], mus[s], sigs[s]))) for s in range(k)]
            tot = 0.0
            for j in range(k):
                val = sum(alpha[t - 1][i] * trans[i][j] for i in range(k)) * em[j]
                alpha[t][j] = val
                tot += val
            tot = tot or 1e-300
            scales[t] = tot
            for j in range(k):
                alpha[t][j] /= tot

        # Backward
        beta = [[1.0] * k for _ in range(n)]
        for t in range(n - 2, -1, -1):
            em_nxt = [math.exp(max(-40.0, _log_gauss(xs[t + 1], mus[s], sigs[s]))) for s in range(k)]
            sc = scales[t + 1] or 1e-300
            for i in range(k):
                beta[t][i] = sum(trans[i][j] * em_nxt[j] * beta[t + 1][j] for j in range(k)) / sc

        # Gamma
        gamma = []
        for t in range(n):
            row = [alpha[t][s] * beta[t][s] for s in range(k)]
            s_tot = sum(row) or 1.0
            gamma.append([v / s_tot for v in row])

        # Xi sums & M-step
        xi_sum = [[0.0] * k for _ in range(k)]
        for t in range(n - 1):
            em_nxt = [math.exp(max(-40.0, _log_gauss(xs[t + 1], mus[s], sigs[s]))) for s in range(k)]
            denom = 0.0
            tmp = [[0.0] * k for _ in range(k)]
            for i in range(k):
                for j in range(k):
                    v = alpha[t][i] * trans[i][j] * em_nxt[j] * beta[t + 1][j]
                    tmp[i][j] = v
                    denom += v
            denom = denom or 1e-300
            for i in range(k):
                for j in range(k):
                    xi_sum[i][j] += tmp[i][j] / denom

        pi = [max(0.01, gamma[0][s]) for s in range(k)]
        pi_s = sum(pi)
        pi = [v / pi_s for v in pi]

        for i in range(k):
            row_tot = sum(xi_sum[i]) or 1.0
            trans[i] = [max(0.005, xi_sum[i][j] / row_tot) for j in range(k)]
            rn = sum(trans[i])
            trans[i] = [v / rn for v in trans[i]]

            w_sum = sum(gamma[t][i] for t in range(n)) or 1.0
            mus[i] = sum(gamma[t][i] * xs[t] for t in range(n)) / w_sum
            var_i = sum(gamma[t][i] * ((xs[t] - mus[i]) ** 2) for t in range(n)) / w_sum
            sigs[i] = max(0.04, math.sqrt(var_i))

    # Order states by ascending volatility so labels are always consistent
    order = sorted(range(k), key=lambda s: sigs[s])
    inv = {old: new for new, old in enumerate(order)}
    mus = [mus[i] for i in order]
    sigs = [sigs[i] for i in order]
    trans = [[trans[order[i]][order[j]] for j in range(k)] for i in range(k)]
    pi = [pi[i] for i in order]
    gamma = [[g[i] for i in order] for g in gamma]

    # Viterbi most-likely state sequence
    dp = [[0.0] * k for _ in range(n)]
    ptr = [[0] * k for _ in range(n)]
    for s in range(k):
        dp[0][s] = math.log(max(1e-12, pi[s])) + _log_gauss(xs[0], mus[s], sigs[s])
    for t in range(1, n):
        for j in range(k):
            best_i, best_v = max(
                ((i, dp[t - 1][i] + math.log(max(1e-12, trans[i][j]))) for i in range(k)),
                key=lambda x: x[1],
            )
            dp[t][j] = best_v + _log_gauss(xs[t], mus[j], sigs[j])
            ptr[t][j] = best_i
    path = [0] * n
    path[-1] = max(range(k), key=lambda s: dp[-1][s])
    for t in range(n - 2, -1, -1):
        path[t] = ptr[t + 1][path[t + 1]]

    # Prepend state 0 for price-indexed alignment
    viterbi_aligned = [path[0]] + path
    counts = [sum(1 for s in path if s == i) for i in range(k)]
    states_info = [
        {
            "id": i,
            "name": STATE_NAMES[i],
            "mean_bps": round(mus[i], 3),
            "sigma_bps": round(sigs[i], 3),
            "occupancy_pct": round(100.0 * counts[i] / n, 1),
            "expected_duration_ticks": round(1.0 / max(0.01, 1.0 - trans[i][i]), 1),
            "current_prob": round(gamma[-1][i], 4),
        }
        for i in range(k)
    ]
    current_state = STATE_NAMES[path[-1]]
    return {
        "ok": True,
        "states": states_info,
        "current_regime": current_state,
        "transition_matrix": [[round(v, 3) for v in row] for row in trans],
        "_viterbi_path": viterbi_aligned,
    }


def _detect_cusum_changepoints(returns: List[float], threshold_sig: float = 3.0) -> List[Dict[str, Any]]:
    """Detect structural shifts in mean return via two-sided CUSUM."""
    n = len(returns)
    if n < 30:
        return []
    mu = sum(returns) / n
    sd = max(1e-8, math.sqrt(sum((x - mu) ** 2 for x in returns) / max(1, n - 1)))
    k = 0.5 * sd
    h = threshold_sig * sd
    s_pos = 0.0
    s_neg = 0.0
    events: List[Dict[str, Any]] = []
    last_idx = -15
    for i, x in enumerate(returns):
        d = x - mu
        s_pos = max(0.0, s_pos + d - k)
        s_neg = max(0.0, s_neg - d - k)
        if (s_pos > h or s_neg > h) and (i - last_idx >= 12):
            events.append({
                "idx": i + 1,
                "pct_of_window": round(100.0 * i / max(1, n - 1), 1),
                "direction": "UP_SHIFT" if s_pos > s_neg else "DOWN_SHIFT",
            })
            s_pos = s_neg = 0.0
            last_idx = i
    return events[:12]


def _variance_switch_2state(returns: List[float]) -> Dict[str, Any]:
    n = len(returns)
    if n < 30:
        return {"low_vol_pct": 50.0, "high_vol_pct": 50.0, "vol_ratio": 1.0}
    w = max(8, min(20, n // 8))
    rolling_stds: List[float] = []
    for i in range(w, n + 1):
        chunk = returns[i - w:i]
        m = sum(chunk) / w
        rolling_stds.append(math.sqrt(sum((x - m) ** 2 for x in chunk) / w))
    med = sorted(rolling_stds)[len(rolling_stds) // 2]
    hi = sum(1 for s in rolling_stds if s > med * 1.25)
    lo = len(rolling_stds) - hi
    return {
        "window_ticks": w,
        "low_vol_pct": round(100.0 * lo / max(1, len(rolling_stds)), 1),
        "high_vol_pct": round(100.0 * hi / max(1, len(rolling_stds)), 1),
        "vol_ratio_latest_vs_median": round(rolling_stds[-1] / max(1e-9, med), 2),
    }


def analyze_regimes(prices: List[float], returns: List[float]) -> Dict[str, Any]:
    hmm = _fit_hmm_3state(returns)
    viterbi = hmm.pop("_viterbi_path", [0] * len(prices))
    var_switch = _variance_switch_2state(returns)
    cusum = _detect_cusum_changepoints(returns)
    return {
        "hmm_3state": hmm,
        "variance_switch_2state": var_switch,
        "cusum_changepoints": cusum,
        "_viterbi_path": viterbi,
    }

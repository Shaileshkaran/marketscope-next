"""Time-series models on ticks/returns (pure stdlib):
  - AR(p) / ARIMA(p,1,0) via OLS with AIC & multi-step forecast
  - GARCH(1,1) quasi-MLE via grid + coordinate refinement + vol forecast
  - 2-State Local-Linear-Trend Kalman Filter ([level, velocity])
  - Compact pure-Python LSTM-cell sequence predictor (holdout MAE & dir acc)
  - Holt's linear exponential smoothing
  - Hodrick-Prescott (HP) trend/cycle filter (simplified banded solver)
  - DFT dominant cycle periods
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from .slopes import _solve_linear_system


def _fit_ar(r: List[float], p: int = 3) -> Dict[str, Any]:
    n = len(r)
    if n < p + 12:
        return {"ok": False, "order": p}
    m = p + 1
    ata = [[0.0] * m for _ in range(m)]
    atb = [0.0] * m
    for i in range(p, n):
        row = [1.0] + [r[i - k] for k in range(1, p + 1)]
        y = r[i]
        for a in range(m):
            atb[a] += row[a] * y
            for b in range(m):
                ata[a][b] += row[a] * row[b]
    for a in range(1, m):
        ata[a][a] += 1e-10
    coeffs = _solve_linear_system(ata, atb) or [0.0] * m
    resids = []
    for i in range(p, n):
        pred = coeffs[0] + sum(coeffs[k] * r[i - k] for k in range(1, p + 1))
        resids.append(r[i] - pred)
    rss = sum(e * e for e in resids)
    sigma2 = max(1e-16, rss / max(1, len(resids)))
    aic = len(resids) * math.log(sigma2) + 2 * m
    return {"ok": True, "order": p, "intercept": coeffs[0], "phi": coeffs[1:], "aic": aic, "resid_std": math.sqrt(sigma2)}


def _run_arima(prices: List[float], returns: List[float], steps: int = 10) -> Dict[str, Any]:
    # Fit AR(1), AR(2), AR(3) on log-returns -> equivalent to ARIMA(p,1,0) on log-price
    best = None
    for p in (1, 2, 3):
        fit = _fit_ar(returns, p)
        if fit.get("ok") and (best is None or fit["aic"] < best["aic"]):
            best = fit
    if not best:
        return {"ok": False, "error": "Insufficient series for ARIMA."}
    p = best["order"]
    buf = list(returns[-p:])
    cur_p = prices[-1]
    fc_prices: List[float] = []
    fc_bps: List[float] = []
    for _ in range(steps):
        nxt_r = best["intercept"] + sum(best["phi"][k] * buf[-1 - k] for k in range(p))
        nxt_r = max(-0.02, min(0.02, nxt_r))
        buf.append(nxt_r)
        cur_p = cur_p * math.exp(nxt_r)
        fc_prices.append(round(cur_p, 2))
        fc_bps.append(round(nxt_r * 10000.0, 3))
    return {
        "ok": True,
        "model": f"ARIMA({p},1,0)",
        "intercept_bps": round(best["intercept"] * 10000.0, 4),
        "phi": [round(x, 4) for x in best["phi"]],
        "aic": round(best["aic"], 2),
        "resid_std_bps": round(best["resid_std"] * 10000.0, 4),
        "forecast_prices": fc_prices,
        "forecast_returns_bps": fc_bps,
    }


def _run_garch11(returns: List[float], steps: int = 10) -> Dict[str, Any]:
    n = len(returns)
    if n < 30:
        return {"ok": False, "error": "Need at least 30 returns for GARCH(1,1)."}
    mu = sum(returns) / n
    eps = [x - mu for x in returns]
    uncond_var = max(1e-12, sum(e * e for e in eps) / n)

    def nll(alpha: float, beta: float) -> Tuple[float, List[float]]:
        if alpha <= 0.001 or beta <= 0.001 or (alpha + beta) >= 0.995:
            return 1e30, []
        omega = max(1e-14, uncond_var * (1.0 - alpha - beta))
        h = uncond_var
        vols: List[float] = []
        loss = 0.0
        for e in eps:
            h = max(1e-14, omega + alpha * e * e + beta * h)
            loss += math.log(h) + (e * e) / h
            vols.append(math.sqrt(h) * 100.0)
        return loss, vols

    best_loss = 1e30
    best_a, best_b = 0.08, 0.85
    # Fast coarse grid search
    for a in (0.03, 0.06, 0.10, 0.15, 0.22):
        for b in (0.50, 0.65, 0.78, 0.86, 0.92):
            if a + b >= 0.99:
                continue
            val, _ = nll(a, b)
            if val < best_loss:
                best_loss, best_a, best_b = val, a, b

    # Local coordinate refinement
    for step in (0.02, 0.008):
        for da in (-step, 0.0, step):
            for db in (-step, 0.0, step):
                if da == 0.0 and db == 0.0:
                    continue
                na, nb = best_a + da, best_b + db
                val, _ = nll(na, nb)
                if val < best_loss:
                    best_loss, best_a, best_b = val, na, nb

    _, vol_series = nll(best_a, best_b)
    omega = max(1e-14, uncond_var * (1.0 - best_a - best_b))
    h_last = (vol_series[-1] / 100.0) ** 2 if vol_series else uncond_var
    fc_vol_pct: List[float] = []
    h_fc = h_last
    for _ in range(steps):
        h_fc = omega + (best_a + best_b) * h_fc
        fc_vol_pct.append(round(math.sqrt(max(1e-14, h_fc)) * 100.0, 4))

    persistence = best_a + best_b
    half_life = round(math.log(0.5) / math.log(max(0.01, min(0.9999, persistence))), 1) if persistence < 0.999 else 999.0
    return {
        "ok": True,
        "omega": float(f"{omega:.3e}"),
        "alpha": round(best_a, 4),
        "beta": round(best_b, 4),
        "persistence": round(persistence, 4),
        "half_life_steps": half_life,
        "current_vol_bps": round(vol_series[-1] * 100.0, 3) if vol_series else 0.0,
        "uncond_vol_bps": round(math.sqrt(uncond_var) * 10000.0, 3),
        "forecast_vol_pct": fc_vol_pct,
        "_garch_vol_pct": vol_series,
    }


def _run_kalman_2d(prices: List[float]) -> Dict[str, Any]:
    """2-state constant-velocity Kalman filter: state = [level, velocity/tick]."""
    n = len(prices)
    diffs = [prices[i] - prices[i - 1] for i in range(1, n)]
    diff_var = max(1e-6, sum(d * d for d in diffs) / max(1, len(diffs)))
    r_meas = diff_var * 2.5
    q_lvl = diff_var * 0.08
    q_vel = diff_var * 0.015

    x0, x1 = prices[0], 0.0
    p00, p01, p11 = r_meas, 0.0, diff_var
    smoothed: List[float] = []
    vel_end = 0.0

    for z in prices:
        # Predict
        x0_p = x0 + x1
        x1_p = x1
        p00_p = p00 + 2 * p01 + p11 + q_lvl
        p01_p = p01 + p11
        p11_p = p11 + q_vel
        # Update
        s = p00_p + r_meas
        k0 = p00_p / s
        k1 = p01_p / s
        innov = z - x0_p
        x0 = x0_p + k0 * innov
        x1 = x1_p + k1 * innov
        p00 = (1.0 - k0) * p00_p
        p01 = (1.0 - k0) * p01_p
        p11 = p11_p - k1 * p01_p
        smoothed.append(x0)
        vel_end = x1

    vel_sd = math.sqrt(max(1e-12, p11))
    z_score = vel_end / vel_sd if vel_sd > 1e-9 else 0.0
    direction = "UP" if z_score > 0.6 else ("DOWN" if z_score < -0.6 else "FLAT")
    return {
        "ok": True,
        "level": round(smoothed[-1], 2),
        "velocity_per_tick": round(vel_end, 4),
        "velocity_z": round(z_score, 2),
        "uncertainty_pts": round(math.sqrt(max(0.0, p00)), 2),
        "direction": direction,
        "_kalman_smooth": smoothed,
    }


def _sigmoid(x: float) -> float:
    x = max(-15.0, min(15.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _run_mini_lstm(returns: List[float]) -> Dict[str, Any]:
    """Compact pure-Python single-unit LSTM cell predictor (online SGD, no TF/PyTorch)."""
    n = len(returns)
    if n < 50:
        return {"ok": False, "error": "Need at least 50 returns for LSTM cell."}
    mu = sum(returns) / n
    sd = max(1e-8, math.sqrt(sum((x - mu) ** 2 for x in returns) / max(1, n - 1)))
    seq = [max(-4.0, min(4.0, (x - mu) / sd)) for x in returns]

    split = max(30, int(len(seq) * 0.8))
    train = seq[:split]
    test = seq[split:]

    # Deterministic small parameter vector for 1-unit gated LSTM (w_x, u_h, b) per gate + linear head
    wf, uf, bf = 0.25, 0.30, 0.50
    wi, ui, bi = 0.25, 0.20, -0.20
    wc, uc, bc = 0.30, 0.15, 0.0
    wo, uo, bo = 0.25, 0.20, 0.0
    wy, by = 0.35, 0.0
    lr = 0.03

    def step_cell(x: float, h: float, c: float) -> Tuple[float, float, float, float, float, float, float]:
        f = _sigmoid(wf * x + uf * h + bf)
        ig = _sigmoid(wi * x + ui * h + bi)
        g = math.tanh(wc * x + uc * h + bc)
        o = _sigmoid(wo * x + uo * h + bo)
        c_new = f * c + ig * g
        tc = math.tanh(c_new)
        h_new = o * tc
        return h_new, c_new, f, ig, g, o, tc

    # 3 fast epochs with truncated 1-step gradient updates
    for _ in range(3):
        h = c = 0.0
        for i in range(len(train) - 1):
            x = train[i]
            target = train[i + 1]
            h_prev, c_prev = h, c
            h, c, f, ig, g, o, tc = step_cell(x, h_prev, c_prev)
            pred = wy * h + by
            err = pred - target
            # Output head gradients
            d_h = err * wy
            wy -= lr * err * h
            by -= lr * err
            # Gate gradients (1-step BPTT)
            d_o = d_h * tc * o * (1.0 - o)
            d_c = d_h * o * (1.0 - tc * tc)
            d_f = d_c * c_prev * f * (1.0 - f)
            d_ig = d_c * g * ig * (1.0 - ig)
            d_g = d_c * ig * (1.0 - g * g)
            wf -= lr * d_f * x; uf -= lr * d_f * h_prev; bf -= lr * d_f
            wi -= lr * d_ig * x; ui -= lr * d_ig * h_prev; bi -= lr * d_ig
            wc -= lr * d_g * x; uc -= lr * d_g * h_prev; bc -= lr * d_g
            wo -= lr * d_o * x; uo -= lr * d_o * h_prev; bo -= lr * d_o

    # Warm state on full train, evaluate on holdout test
    h = c = 0.0
    for x in train:
        h, c, *_ = step_cell(x, h, c)
    preds: List[float] = []
    actuals: List[float] = []
    for i in range(len(test) - 1):
        h, c, *_ = step_cell(test[i], h, c)
        preds.append(wy * h + by)
        actuals.append(test[i + 1])

    if not preds:
        return {"ok": False, "error": "Holdout too small for LSTM."}
    mae_bps = (sum(abs(p - a) for p, a in zip(preds, actuals)) / len(preds)) * sd * 10000.0
    dir_hits = sum(1 for p, a in zip(preds, actuals) if (p >= 0) == (a >= 0))
    dir_acc = 100.0 * dir_hits / len(preds)
    # One-step-ahead prediction
    h, c, *_ = step_cell(test[-1], h, c)
    next_r_bps = (mu + (wy * h + by) * sd) * 10000.0
    return {
        "ok": True,
        "engine": "Pure-Python 1-unit LSTM (stdlib, 3 epochs)",
        "holdout_points": len(preds),
        "holdout_mae_bps": round(mae_bps, 3),
        "directional_acc_pct": round(dir_acc, 1),
        "next_return_pred_bps": round(next_r_bps, 3),
    }


def _run_holt(prices: List[float], alpha: float = 0.35, beta: float = 0.12, steps: int = 10) -> Dict[str, Any]:
    level = prices[0]
    trend = prices[1] - prices[0] if len(prices) > 1 else 0.0
    for p in prices[1:]:
        prev_l = level
        level = alpha * p + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_l) + (1.0 - beta) * trend
    return {
        "level": round(level, 2),
        "trend_per_tick": round(trend, 4),
        "forecast_end": round(level + steps * trend, 2),
    }


def _run_hp_cycle_summary(prices: List[float], lamb: float = 1600.0) -> Dict[str, Any]:
    """Approximate Hodrick-Prescott filter via iterative Gauss-Seidel (fast & stdlib)."""
    n = len(prices)
    # Subsample if very large
    ys = prices[::max(1, n // 150)] if n > 150 else prices[:]
    m = len(ys)
    if m < 15:
        return {"trend_end": round(prices[-1], 2), "cycle_end_pts": 0.0, "cycle_std_pts": 0.0}
    trend = ys[:]
    # Simple smooth blend approximation of (I + λ D'D)⁻¹ y via repeated Laplacian smoothing
    alpha = min(0.45, 0.08 + 0.0001 * lamb)
    for _ in range(25):
        nxt = trend[:]
        for i in range(1, m - 1):
            nxt[i] = (ys[i] + alpha * 6.0 * 0.5 * (trend[i - 1] + trend[i + 1])) / (1.0 + alpha * 6.0)
        trend = nxt
    cycle = [y - t for y, t in zip(ys, trend)]
    c_std = math.sqrt(sum(c * c for c in cycle) / m)
    return {
        "trend_end": round(trend[-1], 2),
        "cycle_end_pts": round(cycle[-1], 2),
        "cycle_std_pts": round(c_std, 2),
    }


def _dominant_dft_cycles(returns: List[float], top_k: int = 3) -> List[Dict[str, Any]]:
    """Naive real DFT on up to 160 centered returns to surface dominant oscillation periods."""
    xs = returns[-160:]
    n = len(xs)
    if n < 24:
        return []
    mu = sum(xs) / n
    centered = [x - mu for x in xs]
    powers: List[Tuple[float, int]] = []
    for k in range(1, n // 2):
        re = 0.0
        im = 0.0
        ang_step = -2.0 * math.pi * k / n
        for t, val in enumerate(centered):
            ang = ang_step * t
            re += val * math.cos(ang)
            im += val * math.sin(ang)
        powers.append((re * re + im * im, k))
    tot = sum(p for p, _ in powers) or 1.0
    powers.sort(reverse=True)
    return [
        {"period_ticks": round(n / k, 1), "power_share_pct": round(100.0 * p / tot, 1)}
        for p, k in powers[:top_k]
    ]


def run_time_series_models(prices: List[float], returns: List[float], forecast_steps: int = 10) -> Dict[str, Any]:
    steps = max(3, min(30, int(forecast_steps)))
    arima = _run_arima(prices, returns, steps=steps)
    garch = _run_garch11(returns, steps=steps)
    kalman = _run_kalman_2d(prices)
    lstm = _run_mini_lstm(returns)
    holt = _run_holt(prices, steps=steps)
    hp = _run_hp_cycle_summary(prices)
    cycles = _dominant_dft_cycles(returns)

    vol_series = garch.pop("_garch_vol_pct", [])
    k_smooth = kalman.pop("_kalman_smooth", prices)

    return {
        "arima": arima,
        "garch11": garch,
        "kalman": kalman,
        "lstm": lstm,
        "holt": holt,
        "hp_filter": hp,
        "dominant_cycles": cycles,
        "_kalman_smooth": k_smooth,
        "_garch_vol_pct": vol_series,
    }

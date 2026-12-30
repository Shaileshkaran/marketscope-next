#!/usr/bin/env python3
"""
MarketScope Experiment Lab Engine — Intraday Zero-Drift Volatility & S/R Touch Odds.

Supports:
  --train   Downloads 60d of 5-minute bars (default ^NSEI), fits U-shaped intraday
            seasonality, runs zero-drift (mu=0) SV-t MCMC + ASIS (2 chains) and
            2-state HMM FFBS Gibbs, validates out-of-sample (last 20 days), and
            writes a versioned state snapshot to data/labs/intraday_vol_artifact.json.
  --state   Prints the latest saved artifact (or engine/labs_baseline_snapshot.json)
            as JSON to stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.ndimage as ndimage
import scipy.special as sp
import scipy.stats as stats
from sklearn.mixture import GaussianMixture
import yfinance as yf

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_PATH = ROOT_DIR / "data" / "labs" / "intraday_vol_artifact.json"
BASELINE_PATH = Path(__file__).resolve().parent / "labs_baseline_snapshot.json"

TRAIN_DAYS = 40
N_CHAINS = 2
SV_ITER = 3600
SV_BURNIN = 1400
SV_THIN = 2
HMM_ITER = 1200
HMM_BURNIN = 500
N_PATHS = 2500
BARRIER_OFFSETS_PCT = [-0.006, -0.004, -0.0025, 0.0025, 0.004, 0.006]


def build_log_chi2_mixture(n_comp: int = 10, seed: int = 123):
    rng = np.random.default_rng(seed)
    x = np.log(rng.standard_normal(120_000) ** 2 + 1e-12)
    gmm = GaussianMixture(
        n_components=n_comp, covariance_type="diag", max_iter=250, n_init=1, random_state=seed
    )
    gmm.fit(x.reshape(-1, 1))
    order = np.argsort(gmm.means_.ravel())[::-1]
    return (
        gmm.weights_[order],
        gmm.means_.ravel()[order],
        gmm.covariances_.ravel()[order],
    )


def sample_h_tridiagonal(y_star, m_s, v_s, omega, phi, sigma_eta, rng):
    T = len(y_star)
    inv_v = 1.0 / v_s
    inv_sig2 = 1.0 / (sigma_eta ** 2)

    main_diag = inv_v.copy()
    main_diag[0] += (1.0 - phi ** 2) * inv_sig2 + (phi ** 2) * inv_sig2
    if T > 2:
        main_diag[1:-1] += (1.0 + phi ** 2) * inv_sig2
    main_diag[-1] += inv_sig2
    off_diag = np.full(T - 1, -phi * inv_sig2)

    b = (y_star - m_s) * inv_v
    b[0] += (1.0 - phi ** 2) * omega * inv_sig2 - phi * (1.0 - phi) * omega * inv_sig2
    if T > 2:
        b[1:-1] += (1.0 - phi) ** 2 * omega * inv_sig2
    b[-1] += (1.0 - phi) * omega * inv_sig2

    ab = np.zeros((2, T))
    ab[0, 1:] = off_diag
    ab[1, :] = main_diag
    U = la.cholesky_banded(ab, lower=False)
    m = la.cho_solve_banded((U, False), b)
    z = la.solve_banded((0, 1), U, rng.standard_normal(T))
    return m + z


def run_svt_chain(r, mix_w, mix_m, mix_v, n_iter, burnin, thin, seed):
    rng = np.random.default_rng(seed)
    T = len(r)
    log_mix_w = np.log(mix_w)
    inv_mix_v = 1.0 / mix_v
    log_norm_c = -0.5 * np.log(mix_v)

    omega_0, V_omega0 = float(np.log(np.var(r) + 1e-6)), 4.0
    a_phi, b_phi = 20.0, 2.0
    a_sig, b_sig = 3.0, 0.04

    omega = float(np.log(np.var(r) + 1e-6))
    phi = 0.92
    sigma_eta = 0.16
    nu = 12.0
    lam = np.ones(T)
    h = np.full(T, omega) + 0.1 * rng.standard_normal(T)
    offset = 1e-4

    d_om, d_ph, d_sg, d_nu, d_hl = [], [], [], [], []
    for it in range(n_iter):
        y_star = np.log((r ** 2) / lam + offset)
        diff = y_star[:, None] - h[:, None] - mix_m[None, :]
        lp = log_mix_w[None, :] + log_norm_c[None, :] - 0.5 * (diff ** 2) * inv_mix_v[None, :]
        lp -= lp.max(axis=1, keepdims=True)
        probs = np.exp(lp)
        probs /= probs.sum(axis=1, keepdims=True)
        s = np.clip((rng.random(T)[:, None] > np.cumsum(probs, axis=1)).sum(axis=1), 0, len(mix_w) - 1)

        h = sample_h_tridiagonal(y_star, mix_m[s], mix_v[s], omega, phi, sigma_eta, rng)
        lam = np.clip(
            1.0 / rng.gamma(0.5 * (nu + 1.0), 1.0 / (0.5 * (nu + (r ** 2) * np.exp(-np.clip(h, -15, 15))))),
            1e-4, 1e4
        )

        inv_s2 = 1.0 / (sigma_eta ** 2)
        prec_w = (1.0 / V_omega0) + inv_s2 * ((1.0 - phi ** 2) + (T - 1) * (1.0 - phi) ** 2)
        rhs_w = (omega_0 / V_omega0) + inv_s2 * (
            (1.0 - phi ** 2) * h[0] + (1.0 - phi) * np.sum(h[1:] - phi * h[:-1])
        )
        V_w = 1.0 / prec_w
        omega = rng.normal(V_w * rhs_w, np.sqrt(V_w))

        h_d = h - omega
        den = np.sum(h_d[:-1] ** 2)
        if den > 1e-8:
            phi_prop = rng.normal(np.sum(h_d[:-1] * h_d[1:]) / den, sigma_eta / np.sqrt(den))
            if abs(phi_prop) < 0.998:
                def log_p_phi(p):
                    return (
                        (a_phi - 1.0) * np.log((1.0 + p) / 2.0)
                        + (b_phi - 1.0) * np.log((1.0 - p) / 2.0)
                        + 0.5 * np.log(1.0 - p ** 2)
                        - 0.5 * (1.0 - p ** 2) * (h_d[0] ** 2) * inv_s2
                    )
                if np.log(rng.random()) < log_p_phi(phi_prop) - log_p_phi(phi):
                    phi = phi_prop

        h_d = h - omega
        ssr = (1.0 - phi ** 2) * (h_d[0] ** 2) + np.sum((h_d[1:] - phi * h_d[:-1]) ** 2)
        sigma_eta = float(np.sqrt(np.clip(1.0 / rng.gamma(a_sig + 0.5 * T, 1.0 / (b_sig + 0.5 * ssr)), 1e-5, 2.0)))

        # ASIS non-centered interweaving for (omega, sigma_eta)
        h_tilde = (h - omega) / sigma_eta
        y_adj = y_star - mix_m[s]
        inv_vs = inv_mix_v[s]
        V_w_nc = 1.0 / ((1.0 / V_omega0) + np.sum(inv_vs))
        omega = rng.normal(V_w_nc * ((omega_0 / V_omega0) + np.sum(inv_vs * (y_adj - sigma_eta * h_tilde))), np.sqrt(V_w_nc))
        resid_nc = y_adj - omega
        ls_cur = float(np.log(sigma_eta))
        ls_prop = ls_cur + rng.normal(0.0, 0.12)
        if -5.75 < ls_prop < 0.35:
            def log_p_ls(ls):
                se = np.exp(ls)
                return -0.5 * np.sum(inv_vs * ((resid_nc - se * h_tilde) ** 2)) - 2.0 * a_sig * ls - b_sig * np.exp(-2.0 * ls)
            if np.log(rng.random()) < log_p_ls(ls_prop) - log_p_ls(ls_cur):
                sigma_eta = float(np.exp(ls_prop))
        h = omega + sigma_eta * h_tilde

        theta_cur = np.log(nu - 2.2)
        theta_prop = theta_cur + rng.normal(0.0, 0.14)
        nu_prop = 2.2 + np.exp(np.clip(theta_prop, -5.0, 4.0))

        def lp_nu(v, th):
            return (
                T * (0.5 * v * np.log(0.5 * v) - sp.gammaln(0.5 * v))
                - (0.5 * v + 1.0) * np.sum(np.log(lam))
                - 0.5 * v * np.sum(1.0 / lam)
                + np.log(v - 2.2) - 0.12 * (v - 2.2) + th
            )

        if np.log(rng.random()) < lp_nu(nu_prop, theta_prop) - lp_nu(nu, theta_cur):
            nu = nu_prop

        if it >= burnin and (it - burnin) % thin == 0:
            d_om.append(omega)
            d_ph.append(phi)
            d_sg.append(sigma_eta)
            d_nu.append(nu)
            d_hl.append(h[-1])

    return {
        "omega": np.array(d_om),
        "phi": np.array(d_ph),
        "sigma_eta": np.array(d_sg),
        "nu": np.array(d_nu),
        "h_last": np.array(d_hl),
    }


def rhat_ess(chains):
    halves = []
    for c in chains:
        mid = len(c) // 2
        halves.extend([c[:mid], c[mid : 2 * mid]])
    arr = np.vstack(halves)
    _, n = arr.shape
    W = arr.var(axis=1, ddof=1).mean()
    B = n * arr.mean(axis=1).var(ddof=1)
    rhat = float(np.sqrt((((n - 1) / n) * W + (1.0 / n) * B) / W)) if W > 0 else 1.0
    flat = np.concatenate(chains)
    flat = flat - flat.mean()
    var = np.var(flat)
    if var <= 0:
        return rhat, int(len(flat))
    rho_sum = 0.0
    for lag in range(1, min(100, len(flat) // 4)):
        rho = float(np.dot(flat[:-lag], flat[lag:]) / (len(flat) * var))
        if rho <= 0.02:
            break
        rho_sum += rho
    return rhat, int(round(len(flat) / (1.0 + 2.0 * rho_sum)))


def fit_hmm2(r, n_iter=HMM_ITER, burnin=HMM_BURNIN, seed=2526):
    rng = np.random.default_rng(seed)
    T = len(r)
    r2 = r ** 2
    alpha_p = np.array([[18.0, 2.0], [3.0, 17.0]])
    v0, s0 = 3.0, np.var(r)
    sig2 = np.array([0.45 * np.var(r), 2.2 * np.var(r)])
    P = np.array([[0.95, 0.05], [0.10, 0.90]])
    d_sig, d_P = [], []

    for it in range(n_iter):
        ll = -0.5 * (np.log(2.0 * np.pi * sig2[None, :]) + r2[:, None] / sig2[None, :])
        lik = np.exp(ll - ll.max(axis=1, keepdims=True))
        p00, p01, p10, p11 = float(P[0, 0]), float(P[0, 1]), float(P[1, 0]), float(P[1, 1])
        filt = np.empty((T, 2))
        f0, f1 = 0.7 * lik[0, 0], 0.3 * lik[0, 1]
        s = f0 + f1 + 1e-300
        f0, f1 = f0 / s, f1 / s
        filt[0, 0], filt[0, 1] = f0, f1
        for t in range(1, T):
            pr0, pr1 = f0 * p00 + f1 * p10, f0 * p01 + f1 * p11
            f0, f1 = pr0 * lik[t, 0], pr1 * lik[t, 1]
            s = f0 + f1 + 1e-300
            f0, f1 = f0 / s, f1 / s
            filt[t, 0], filt[t, 1] = f0, f1
        u_b = rng.random(T)
        states = np.empty(T, dtype=np.int64)
        st = 1 if u_b[T - 1] < filt[T - 1, 1] else 0
        states[T - 1] = st
        for t in range(T - 2, -1, -1):
            b0, b1 = (filt[t, 0] * p00, filt[t, 1] * p10) if st == 0 else (filt[t, 0] * p01, filt[t, 1] * p11)
            st = 1 if u_b[t] * (b0 + b1 + 1e-300) < b1 else 0
            states[t] = st
        cnt = np.zeros((2, 2))
        np.add.at(cnt, (states[:-1], states[1:]), 1)
        P[0] = rng.dirichlet(alpha_p[0] + cnt[0])
        P[1] = rng.dirichlet(alpha_p[1] + cnt[1])
        for k in (0, 1):
            idx = states == k
            sig2[k] = 1.0 / rng.gamma(0.5 * (v0 + idx.sum()), 1.0 / (0.5 * (s0 + r2[idx].sum())))
        if sig2[0] > sig2[1]:
            sig2, P = sig2[::-1], P[::-1, ::-1]
        if it >= burnin:
            d_sig.append(np.sqrt(sig2.copy()))
            d_P.append(P.copy())

    return np.mean(d_sig, axis=0), np.mean(d_P, axis=0)


def hmm_filter(r, sigma, P):
    sig2 = sigma ** 2
    p00, p01, p10, p11 = float(P[0, 0]), float(P[0, 1]), float(P[1, 0]), float(P[1, 1])
    s20, s21 = float(sig2[0]), float(sig2[1])
    ll = -0.5 * (np.log(2.0 * np.pi * sig2[None, :]) + (r[:, None] ** 2) / sig2[None, :])
    lik = np.exp(ll - ll.max(axis=1, keepdims=True))
    f0, f1 = 0.7, 0.3
    p_hi, pred_sd = np.empty(len(r)), np.empty(len(r))
    for t in range(len(r)):
        pr0, pr1 = f0 * p00 + f1 * p10, f0 * p01 + f1 * p11
        pred_sd[t] = np.sqrt(pr0 * s20 + pr1 * s21)
        f0, f1 = pr0 * lik[t, 0], pr1 * lik[t, 1]
        s = f0 + f1 + 1e-300
        f0, f1 = f0 / s, f1 / s
        p_hi[t] = f1
    return p_hi, pred_sd


def particle_filter_svt(r_d, mult, omega, phi, sigma_eta, nu, h_init, n_part=1000, seed=999):
    rng = np.random.default_rng(seed)
    h_p = rng.choice(h_init, size=n_part, replace=True)
    t_norm = float(sp.gammaln(0.5 * (nu + 1.0)) - sp.gammaln(0.5 * nu) - 0.5 * np.log(nu * np.pi))
    half_nup1 = 0.5 * (nu + 1.0)
    log_N = float(np.log(n_part))
    t_sf = np.sqrt(nu / (nu - 2.0))

    T = len(r_d)
    pred_sd = np.empty(T)
    log_sc = np.empty(T)
    cov95 = np.empty(T, dtype=bool)
    h_mean = np.empty(T)
    lat_ms = np.empty(T)
    for t in range(T):
        t0 = time.perf_counter()
        h_pred = omega + phi * (h_p - omega) + sigma_eta * rng.standard_normal(n_part)
        sc_d = np.exp(0.5 * np.clip(h_pred, -12, 12))
        s_t = mult[t]
        sc_r = s_t * sc_d
        ys = sc_r * rng.standard_t(nu, size=n_part)
        q025, q975 = np.quantile(ys, [0.025, 0.975])
        y_obs = r_d[t] * s_t
        cov95[t] = q025 <= y_obs <= q975
        pred_sd[t] = float(np.mean(sc_r) * t_sf)
        lw = t_norm - np.log(sc_d) - half_nup1 * np.log1p(((r_d[t] / sc_d) ** 2) / nu)
        lpr = lw - np.log(s_t)
        mlp = float(lpr.max())
        log_sc[t] = mlp + float(np.log(np.sum(np.exp(lpr - mlp)))) - log_N
        w = np.exp(lw - lw.max())
        w /= w.sum()
        h_mean[t] = float(np.sum(w * h_pred))
        if 1.0 / np.sum(w ** 2) < 0.6 * n_part:
            pos = (np.arange(n_part) + rng.random()) / n_part
            h_p = h_pred[np.clip(np.searchsorted(np.cumsum(w), pos), 0, n_part - 1)]
        else:
            h_p = h_pred
        lat_ms[t] = (time.perf_counter() - t0) * 1000.0
    return pred_sd, log_sc, cov95, h_mean, float(lat_ms.mean()), float(np.quantile(lat_ms, 0.95))


def train_and_build_artifact(symbol: str = "^NSEI", period: str = "60d") -> dict:
    df = yf.download(symbol, period=period, interval="5m", auto_adjust=False, progress=False)
    if df is None or len(df) < 300:
        raise ValueError(f"Insufficient 5m intraday data returned by Yahoo Finance for {symbol}.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = df.index.tz_convert("Asia/Kolkata")
    df = df.sort_index()
    df["date"] = df.index.date
    df["time_str"] = df.index.strftime("%H:%M")
    df["log_ret_pct"] = df.groupby("date")["Close"].transform(lambda s: np.log(s / s.shift(1)) * 100.0)
    ret_df = df.dropna(subset=["log_ret_pct"]).copy()

    all_dates = sorted(ret_df["date"].unique())
    split_d = min(TRAIN_DAYS, max(15, int(len(all_dates) * 0.67)))
    train_df = ret_df[ret_df["date"].isin(all_dates[:split_d])].copy()
    test_df = ret_df[ret_df["date"].isin(all_dates[split_d:])].copy()

    def robust_rms(x):
        a = x.to_numpy()
        lo, hi = np.quantile(a, [0.01, 0.99])
        return float(np.sqrt(np.mean(np.clip(a, lo, hi) ** 2)))

    raw_sv = train_df.groupby("time_str")["log_ret_pct"].apply(robust_rms).sort_index()
    smooth = ndimage.gaussian_filter1d(raw_sv.to_numpy(), sigma=1.6, mode="nearest")
    seas = pd.Series(smooth / np.sqrt(np.mean(smooth ** 2)), index=raw_sv.index)

    mult_tr = seas.reindex(train_df["time_str"]).fillna(1.0).to_numpy()
    mult_te = seas.reindex(test_df["time_str"]).fillna(1.0).to_numpy()
    r_tr_raw = train_df["log_ret_pct"].to_numpy()
    r_te_raw = test_df["log_ret_pct"].to_numpy()
    r_tr_d = r_tr_raw / mult_tr
    r_te_d = r_te_raw / mult_te

    mix_w, mix_m, mix_v = build_log_chi2_mixture()
    chains = [run_svt_chain(r_tr_d, mix_w, mix_m, mix_v, SV_ITER, SV_BURNIN, SV_THIN, 2026 + i * 101) for i in range(N_CHAINS)]
    sv_post = {k: np.concatenate([c[k] for c in chains]) for k in ["omega", "phi", "sigma_eta", "nu", "h_last"]}
    rhats, esses = {}, {}
    for p in ["omega", "phi", "sigma_eta", "nu"]:
        rh, es = rhat_ess([c[p] for c in chains])
        rhats[p] = round(rh, 3)
        esses[p] = es

    om, ph, sg, nu = [float(sv_post[p].mean()) for p in ["omega", "phi", "sigma_eta", "nu"]]
    hmm_sig, hmm_P = fit_hmm2(r_tr_d)

    naive_std = float(np.sqrt(np.mean(r_tr_raw ** 2)))
    seas_sd = float(np.sqrt(np.mean(r_tr_d ** 2)))

    var_e = float(np.mean(r_tr_d[-50:] ** 2))
    ew_d = np.empty(len(r_te_d))
    ew_r = np.empty(len(r_te_d))
    for t in range(len(r_te_d)):
        ew_d[t] = np.sqrt(var_e)
        ew_r[t] = ew_d[t] * mult_te[t]
        var_e = 0.94 * var_e + 0.06 * (r_te_d[t] ** 2)

    hmm_p_hi, hmm_d = hmm_filter(r_te_d, hmm_sig, hmm_P)
    hmm_r = hmm_d * mult_te
    sv_r, sv_ls, sv_cov95, h_mean, lat_avg, lat_p95 = particle_filter_svt(r_te_d, mult_te, om, ph, sg, nu, sv_post["h_last"])

    def qlike(sd):
        v = np.clip(sd ** 2, 1e-10, None)
        return float(np.mean(np.log(v) + (r_te_raw ** 2) / v))

    def vc30(sd):
        r6 = pd.Series(r_te_raw).rolling(6).std().shift(-5).to_numpy()
        ok = ~np.isnan(r6)
        return float(np.corrcoef(sd[ok], r6[ok])[0, 1]) if np.std(sd[ok]) > 1e-12 else 0.0

    # Barrier OOS test
    rng = np.random.default_rng(777)
    idx_map = {ix: p for p, ix in enumerate(test_df.index)}
    b_rows = []
    for dt in sorted(test_df["date"].unique()):
        ddf = test_df[test_df["date"] == dt]
        for ck in ["10:00", "11:30", "13:00"]:
            if ck not in set(ddf["time_str"]):
                continue
            cr = ddf[ddf["time_str"] == ck].iloc[0]
            pos = idx_map[cr.name]
            rem = ddf[ddf["time_str"] > ck]
            if len(rem) < 3:
                continue
            H = len(rem)
            rm = seas.reindex(rem["time_str"]).fillna(1.0).to_numpy()
            spot_c = float(cr["Close"])
            mx_o, mn_o = float(rem["High"].max()), float(rem["Low"].min())

            pn_p = spot_c * np.exp(np.cumsum(rng.normal(0, naive_std, (N_PATHS, H)), axis=1) / 100.0)
            ps_p = spot_c * np.exp(np.cumsum(rng.normal(0, rm[None, :] * seas_sd, (N_PATHS, H)), axis=1) / 100.0)
            pe_p = spot_c * np.exp(np.cumsum(rng.normal(0, rm[None, :] * ew_d[pos], (N_PATHS, H)), axis=1) / 100.0)

            d_idx = rng.integers(0, len(sv_post["phi"]), size=N_PATHS)
            hc = np.full(N_PATHS, float(h_mean[pos]))
            cr_sv = np.zeros(N_PATHS)
            mxl, mnl = np.zeros(N_PATHS), np.zeros(N_PATHS)
            for stp in range(H):
                hc = sv_post["omega"][d_idx] + sv_post["phi"][d_idx] * (hc - sv_post["omega"][d_idx]) + sv_post["sigma_eta"][d_idx] * rng.standard_normal(N_PATHS)
                sc = rm[stp] * np.exp(0.5 * np.clip(hc, -12, 12))
                c2 = rng.chisquare(sv_post["nu"][d_idx])
                cr_sv += (sc * rng.standard_normal(N_PATHS) / np.sqrt(c2 / sv_post["nu"][d_idx])) / 100.0
                mxl = np.maximum(mxl, cr_sv)
                mnl = np.minimum(mnl, cr_sv)
            mx_sv, mn_sv = spot_c * np.exp(mxl), spot_c * np.exp(mnl)
            for off in BARRIER_OFFSETS_PCT:
                lvl = spot_c * (1.0 + off)
                if off > 0:
                    y = int(mx_o >= lvl)
                    b_rows.append((y, float((pn_p.max(1) >= lvl).mean()), float((ps_p.max(1) >= lvl).mean()), float((pe_p.max(1) >= lvl).mean()), float((mx_sv >= lvl).mean())))
                else:
                    y = int(mn_o <= lvl)
                    b_rows.append((y, float((pn_p.min(1) <= lvl).mean()), float((ps_p.min(1) <= lvl).mean()), float((pe_p.min(1) <= lvl).mean()), float((mn_sv <= lvl).mean())))
    ba = np.array(b_rows) if b_rows else np.zeros((1, 5))
    def br_ll(col):
        p = np.clip(ba[:, col], 1e-4, 1 - 1e-4)
        y = ba[:, 0]
        return float(np.mean((p - y) ** 2)), float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    bn, lln = br_ll(1)
    bs, lls = br_ll(2)
    be, lle = br_ll(3)
    bv, llv = br_ll(4)

    # Latest session fan chart
    last_dt = all_dates[-1]
    ldf = test_df[test_df["date"] == last_dt]
    ckpt_str = "10:00" if "10:00" in set(ldf["time_str"]) else ldf["time_str"].iloc[0]
    cr = ldf[ldf["time_str"] == ckpt_str].iloc[0]
    spot_l = float(cr["Close"])
    pos_l = idx_map[cr.name]
    rem_l = ldf[ldf["time_str"] > ckpt_str]
    if len(rem_l) < 3:
        rem_l = ldf
        pos_l = idx_map[ldf.index[0]]
        spot_l = float(ldf["Close"].iloc[0])
        ckpt_str = ldf["time_str"].iloc[0]
    H_l = len(rem_l)
    rm_l = seas.reindex(rem_l["time_str"]).fillna(1.0).to_numpy()
    h0_l, ew0_l = float(h_mean[pos_l]), float(ew_d[pos_l])

    psv = np.zeros((N_PATHS, H_l + 1))
    pew = np.zeros((N_PATHS, H_l + 1))
    psv[:, 0], pew[:, 0] = spot_l, spot_l
    hc, csv, cew = np.full(N_PATHS, h0_l), np.zeros(N_PATHS), np.zeros(N_PATHS)
    for stp in range(H_l):
        hc = om + ph * (hc - om) + sg * rng.standard_normal(N_PATHS)
        csv += (rm_l[stp] * np.exp(0.5 * np.clip(hc, -12, 12)) * rng.standard_t(nu, N_PATHS)) / 100.0
        cew += (rm_l[stp] * ew0_l * rng.standard_normal(N_PATHS)) / 100.0
        psv[:, stp + 1] = spot_l * np.exp(csv)
        pew[:, stp + 1] = spot_l * np.exp(cew)

    def qp(arr):
        qs = np.quantile(arr, [0.025, 0.10, 0.25, 0.50, 0.75, 0.90, 0.975], axis=0)
        return {k: [round(float(v), 2) for v in qs[i]] for i, k in enumerate(["q025", "q10", "q25", "q50", "q75", "q90", "q975"])}

    prev_hi = hmm_p_hi[:-1] > 0.5
    nxt_abs = np.abs(r_te_raw[1:])
    if prev_hi.any() and (~prev_hi).any():
        lo_mean = float(np.mean(nxt_abs[~prev_hi]))
        raw_ratio = float(np.mean(nxt_abs[prev_hi]) / lo_mean) if lo_mean > 0 else 1.0
        hv_ratio = raw_ratio if np.isfinite(raw_ratio) else 1.0
    else:
        hv_ratio = 1.0
    all_conv = all(v < 1.05 for v in rhats.values()) and all(e >= 400 for e in esses.values())

    or_df = df[(df["date"] == last_dt) & (df["time_str"] <= ckpt_str)]
    pd_df = df[df["date"] == all_dates[-2]]
    specs = [
        ("PDH", float(pd_df["High"].max()), "upper"),
        ("+0.4% Resistance", spot_l * 1.004, "upper"),
        ("ORH", float(or_df["High"].max()), "upper"),
        ("ORL", float(or_df["Low"].min()), "lower"),
        ("-0.4% Support", spot_l * 0.996, "lower"),
        ("PDL", float(pd_df["Low"].min()), "lower"),
    ]
    rn_l = spot_l * np.exp(np.cumsum(rng.normal(0, naive_std, (N_PATHS, H_l)), axis=1) / 100.0)
    rs_l = spot_l * np.exp(np.cumsum(rng.normal(0, rm_l[None, :] * seas_sd, (N_PATHS, H_l)), axis=1) / 100.0)
    default_levels = []
    for lbl, pr, side in specs:
        fn = (lambda p: float((p.max(1) >= pr).mean())) if side == "upper" else (lambda p: float((p.min(1) <= pr).mean()))
        pn, ps, pe, pv = fn(rn_l), fn(rs_l), fn(pew[:, 1:]), fn(psv[:, 1:])
        default_levels.append({
            "label": lbl, "price": round(pr, 2), "distance_pct": round((pr - spot_l) / spot_l * 100.0, 3), "side": side,
            "touch_prob": {"naive_gaussian": round(pn, 4), "seasonal_gaussian": round(ps, 4), "seasonal_ewma": round(pe, 4), "svt_mcmc": round(pv, 4)},
            "model_spread_pp": round(abs(pv - pe) * 100.0, 1),
        })

    warnings_list = []
    if not all_conv:
        warnings_list.append("MCMC R-hat > 1.05 or ESS < 400 on one or more SV-t parameters (short window).")
    warnings_list.append("Yahoo spot ^NSEI lacks volume and may include a 15:25 IST closing-auction spike.")
    warnings_list.append("Experimental: zero-drift volatility & touch odds only — not a directional signal.")

    artifact = {
        "schema_version": "1.0",
        "status": "experimental",
        "source_kind": "live_trained",
        "symbol": symbol,
        "display_symbol": "NIFTY 50 (^NSEI)" if symbol == "^NSEI" else symbol,
        "as_of": f"{last_dt}T{ckpt_str}:00+05:30",
        "horizon_end": f"{last_dt}T15:25:00+05:30",
        "spot": round(spot_l, 2),
        "drift_mode": "zero",
        "model_version": f"svt-mcmc-zerodrift-{last_dt}",
        "health_status": "OK" if all_conv else "WARN",
        "regime": {
            "label": "HIGH_VOL" if hmm_p_hi[pos_l] > 0.5 else "CALM",
            "p_high_vol": round(float(hmm_p_hi[pos_l]), 4),
            "threshold": 0.50,
            "expected_abs_ret_ratio_high_vs_calm": round(hv_ratio, 2),
            "calm_sigma_5m_pct": round(float(hmm_sig[0]), 4),
            "high_vol_sigma_5m_pct": round(float(hmm_sig[1]), 4),
        },
        "current_volatility": {
            "naive_std_5m_pct": round(naive_std, 5),
            "seas_deseas_std_5m_pct": round(seas_sd, 5),
            "ewma_deseas_5m_pct": round(ew0_l, 5),
            "svt_filtered_h": round(h0_l, 4),
            "svt_params": {"omega": round(om, 5), "phi": round(ph, 5), "sigma_eta": round(sg, 5), "nu": round(nu, 3)},
            "next_bar_5m_std_pct": {
                "seasonal_ewma": round(float(ew0_l * rm_l[0]), 4),
                "svt_mcmc": round(float(np.exp(0.5 * h0_l) * np.sqrt(nu / (nu - 2.0)) * rm_l[0]), 4),
            },
            "next_30m_std_pct": {
                "seasonal_ewma": round(float(ew0_l * np.sqrt(np.sum(rm_l[:6] ** 2))), 3),
                "svt_mcmc": round(float(np.std((psv[:, min(6, H_l)] / spot_l - 1.0) * 100.0)), 3),
            },
            "remaining_session_std_pct": {
                "seasonal_ewma": round(float(ew0_l * np.sqrt(np.sum(rm_l ** 2))), 3),
                "svt_mcmc": round(float(np.std((psv[:, -1] / spot_l - 1.0) * 100.0)), 3),
            },
        },
        "remaining_mult": [round(float(x), 4) for x in rm_l],
        "fan_chart": {
            "timestamps": [ckpt_str] + rem_l["time_str"].tolist(),
            "n_paths": N_PATHS,
            "actual": [round(spot_l, 2)] + [round(float(x), 2) for x in rem_l["Close"].to_numpy()],
            "quantiles_svt": qp(psv),
            "quantiles_ewma": qp(pew),
        },
        "default_levels": default_levels,
        "latency_ms": {"particle_filter": round(lat_avg, 2), "particle_filter_p95": round(lat_p95, 2)},
        "model_health": {
            "model_version": f"svt-mcmc-zerodrift-{last_dt}",
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "data_source": f"yahoo_5m_{symbol}",
            "train_window": {"days": int(split_d), "bars": int(len(train_df)), "range": f"{all_dates[0]} to {all_dates[split_d - 1]}"},
            "test_window": {"days": int(len(all_dates) - split_d), "bars": int(len(test_df)), "range": f"{all_dates[split_d]} to {all_dates[-1]}"},
            "seasonality": {
                "open_to_midday_ratio": round(float(seas.loc["09:20":"09:45"].mean() / seas.loc["12:00":"13:30"].mean()), 2),
                "close_to_midday_ratio": round(float(seas.loc["14:55":"15:25"].mean() / seas.loc["12:00":"13:30"].mean()), 2),
            },
            "rolling_oos_metrics": {
                "n_bars": int(len(test_df)),
                "n_barrier_events": int(len(ba)),
                "actual_touch_rate": round(float(ba[:, 0].mean()), 4),
                "log_score": {
                    "naive_gaussian": round(float(stats.norm.logpdf(r_te_raw, 0, naive_std).mean()), 4),
                    "seasonal_gaussian": round(float(stats.norm.logpdf(r_te_raw, 0, mult_te * seas_sd).mean()), 4),
                    "seasonal_ewma": round(float(stats.norm.logpdf(r_te_raw, 0, ew_r).mean()), 4),
                    "hmm_2state": round(float(stats.norm.logpdf(r_te_raw, 0, hmm_r).mean()), 4),
                    "svt_mcmc_pf": round(float(sv_ls.mean()), 4),
                },
                "qlike": {
                    "naive_gaussian": round(qlike(np.full_like(r_te_raw, naive_std)), 4),
                    "seasonal_gaussian": round(qlike(mult_te * seas_sd), 4),
                    "seasonal_ewma": round(qlike(ew_r), 4),
                    "hmm_2state": round(qlike(hmm_r), 4),
                    "svt_mcmc_pf": round(qlike(sv_r), 4),
                },
                "vol_corr_30m": {
                    "naive_gaussian": 0.0,
                    "seasonal_gaussian": round(vc30(mult_te * seas_sd), 3),
                    "seasonal_ewma": round(vc30(ew_r), 3),
                    "hmm_2state": round(vc30(hmm_r), 3),
                    "svt_mcmc_pf": round(vc30(sv_r), 3),
                },
                "cov_95": {
                    "naive_gaussian": round(float((np.abs(r_te_raw) <= 1.96 * naive_std).mean()), 4),
                    "seasonal_gaussian": round(float((np.abs(r_te_raw) <= 1.96 * mult_te * seas_sd).mean()), 4),
                    "seasonal_ewma": round(float((np.abs(r_te_raw) <= 1.96 * ew_r).mean()), 4),
                    "hmm_2state": round(float((np.abs(r_te_raw) <= 1.96 * hmm_r).mean()), 4),
                    "svt_mcmc_pf": round(float(sv_cov95.mean()), 4),
                },
                "brier_360": {"naive_gaussian": round(bn, 4), "seasonal_gaussian": round(bs, 4), "seasonal_ewma": round(be, 4), "svt_mcmc": round(bv, 4)},
                "log_loss_360": {"naive_gaussian": round(lln, 4), "seasonal_gaussian": round(lls, 4), "seasonal_ewma": round(lle, 4), "svt_mcmc": round(llv, 4)},
                "bss_vs_naive": {
                    "seasonal_gaussian": round(1.0 - bs / bn, 3) if bn > 0 else 0.0,
                    "seasonal_ewma": round(1.0 - be / bn, 3) if bn > 0 else 0.0,
                    "svt_mcmc": round(1.0 - bv / bn, 3) if bn > 0 else 0.0,
                },
            },
            "mcmc_diagnostics": {"rhat": rhats, "ess": esses, "all_converged": all_conv},
            "status": "OK" if all_conv else "WARN",
            "warnings": warnings_list,
            "graduation_gates": [
                {"name": "Clean 5m Futures Feed (1+ yr)", "passed": False, "detail": f"Currently {period} Yahoo 5m ({symbol})"},
                {"name": "Multi-Regime Walk-Forward BSS > +0.03", "passed": bool((1.0 - bv / bn) > 0.03) if bn > 0 else False, "detail": f"Latest OOS BSS: {(1.0 - bv / bn):+.3f}" if bn > 0 else "N/A"},
                {"name": "MCMC Convergence (R̂ < 1.05, ESS ≥ 400)", "passed": all_conv, "detail": " · ".join(f"{k}={v:.2f}" for k, v in rhats.items())},
                {"name": "4–8 Wks Live Decision Value Logged", "passed": False, "detail": "Pending experimental tab shadow logging"},
            ],
        },
    }

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ARTIFACT_PATH.with_suffix(ARTIFACT_PATH.suffix + ".tmp")
    tmp_path.write_text(json.dumps(artifact, indent=2, allow_nan=False))
    tmp_path.replace(ARTIFACT_PATH)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="MarketScope Intraday Volatility Lab Engine")
    parser.add_argument("--train", action="store_true", help="Train zero-drift SV-t MCMC + HMM on 5m Yahoo data")
    parser.add_argument("--state", action="store_true", help="Return latest saved lab state JSON")
    parser.add_argument("--symbol", default="^NSEI", help="Ticker symbol (default ^NSEI)")
    parser.add_argument("--period", default="60d", help="Yahoo 5m period (default 60d)")
    args = parser.parse_args()

    try:
        if args.train:
            payload = train_and_build_artifact(symbol=args.symbol, period=args.period)
        else:
            src = ARTIFACT_PATH if ARTIFACT_PATH.exists() else BASELINE_PATH
            if not src.exists():
                raise FileNotFoundError("No lab artifact or baseline snapshot found.")
            payload = json.loads(src.read_text())
        print(json.dumps(payload, allow_nan=False))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

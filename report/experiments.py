#!/usr/bin/env python3
"""
Reproducible Monte Carlo and Variance Reduction Benchmark Suite
CSI 4103: Great Algorithms Final Report

Generates exact analytical ground-truth values, concrete worked-batch numbers,
single-date (M=1) and multi-date (M=20) CVA benchmarks, finite-sample bias
measurements, wall-clock work-normalized efficiency, and failure-mode sweeps.
Outputs all verified metrics to report/results.json.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

# Baseline seasoned 1-year stock forward parameters
S0 = 100.0
K_BASE = 100.0
R_RATE = 0.03
SIGMA = 0.20
T_BASE = 1.0


def bs_call_moments(s0: float, k: float, r: float, sigma: float, t: float) -> dict[str, float]:
    """Exact analytical moments for Y = exp(-rT) max(S_T - K, 0) and X = exp(-rT) S_T."""
    disc = math.exp(-r * t)
    vol_sqrt_t = sigma * math.sqrt(t)
    d1 = (math.log(s0 / k) + (r + 0.5 * sigma * sigma) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    ey = s0 * norm.cdf(d1) - disc * k * norm.cdf(d2)
    ex = s0
    ex2 = (s0 ** 2) * math.exp(sigma * sigma * t)
    var_x = ex2 - ex * ex

    # E[X * Y] = E[(D S_T)^2 1_{S_T > K}] - D K E[(D S_T) 1_{S_T > K}]
    exy = ex2 * norm.cdf(d1 + vol_sqrt_t) - disc * k * s0 * norm.cdf(d1)
    cov_xy = exy - ex * ey

    # E[Y^2] = E[(D S_T)^2 1_{S_T > K}] - 2 D K E[(D S_T) 1_{S_T > K}] + (D K)^2 P(S_T > K)
    ey2 = (
        ex2 * norm.cdf(d1 + vol_sqrt_t)
        - 2.0 * disc * k * s0 * norm.cdf(d1)
        + (disc * k) ** 2 * norm.cdf(d2)
    )
    var_y = ey2 - ey * ey

    c_star = cov_xy / var_x
    rho_xy = cov_xy / math.sqrt(var_x * var_y)
    rho_sq = rho_xy * rho_xy
    var_cv_oracle = var_y * (1.0 - rho_sq)
    vrf_cv_oracle = 1.0 / (1.0 - rho_sq)

    # Exact antithetic pair correlation rho_anti = Cov(Y(Z), Y(-Z)) / Var(Y)
    # and residual antithetic correlation for h(Z) = Y(Z) - c_star * (X(Z) - S0)
    drift = (r - 0.5 * sigma * sigma) * t

    def y_of_z(z: float) -> float:
        st = s0 * math.exp(drift + vol_sqrt_t * z)
        return disc * max(st - k, 0.0)

    def x_of_z(z: float) -> float:
        return s0 * math.exp(-0.5 * sigma * sigma * t + vol_sqrt_t * z)

    def h_of_z(z: float) -> float:
        return y_of_z(z) - c_star * (x_of_z(z) - s0)

    z_kink = (math.log(k / s0) - drift) / vol_sqrt_t
    kink_pts = sorted({p for p in (z_kink, -z_kink) if -10.0 < p < 10.0})

    ey_anti_prod, _ = quad(
        lambda z: y_of_z(z) * y_of_z(-z) * norm.pdf(z),
        -10.0,
        10.0,
        points=kink_pts,
        epsabs=1e-12,
        epsrel=1e-12,
        limit=200,
    )
    cov_y_anti = ey_anti_prod - ey * ey
    rho_anti = cov_y_anti / var_y
    vrf_av = 1.0 / (1.0 + rho_anti)

    eh_anti_prod, _ = quad(
        lambda z: h_of_z(z) * h_of_z(-z) * norm.pdf(z),
        -10.0,
        10.0,
        points=kink_pts,
        epsabs=1e-12,
        epsrel=1e-12,
        limit=200,
    )
    cov_h_anti = eh_anti_prod - ey * ey
    rho_h_anti = cov_h_anti / var_cv_oracle
    vrf_av_cv_oracle = 1.0 / ((1.0 - rho_sq) * (1.0 + rho_h_anti))

    return {
        "S0": s0,
        "K": k,
        "r": r,
        "sigma": sigma,
        "T": t,
        "discount": disc,
        "d1": float(d1),
        "d2": float(d2),
        "p_itm": float(norm.cdf(d2)),
        "E_Y": float(ey),
        "Var_Y": float(var_y),
        "SD_Y": float(math.sqrt(var_y)),
        "E_X": float(ex),
        "Var_X": float(var_x),
        "SD_X": float(math.sqrt(var_x)),
        "Cov_XY": float(cov_xy),
        "c_star": float(c_star),
        "rho_XY": float(rho_xy),
        "rho_XY_sq": float(rho_sq),
        "Var_CV_oracle": float(var_cv_oracle),
        "VRF_CV_oracle": float(vrf_cv_oracle),
        "Cov_Y_anti": float(cov_y_anti),
        "rho_anti": float(rho_anti),
        "VRF_AV": float(vrf_av),
        "Cov_h_anti": float(cov_h_anti),
        "rho_h_anti": float(rho_h_anti),
        "VRF_AV_CV_oracle": float(vrf_av_cv_oracle),
    }


def paired_box_muller(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """
    Paired Box-Muller transform using both cos and sin outputs (zero wasted uniforms).
    Draws ceil(total / 2) pairs of Uniform(0, 1] x Uniform[0, 1) variates.
    """
    total = int(np.prod(shape))
    pairs = (total + 1) // 2
    u1 = 1.0 - rng.random(size=pairs)
    u2 = rng.random(size=pairs)
    r = np.sqrt(-2.0 * np.log(u1))
    theta = 2.0 * np.pi * u2
    out = np.empty(2 * pairs, dtype=np.float64)
    out[0::2] = r * np.cos(theta)
    out[1::2] = r * np.sin(theta)
    return out[:total].reshape(shape)


def eval_forward_y(z: np.ndarray, s0: float = S0, k: float = K_BASE,
                   r: float = R_RATE, sigma: float = SIGMA, t: float = T_BASE) -> np.ndarray:
    """Vectorized evaluation of discounted forward exposure Y only (no unused control array)."""
    disc = math.exp(-r * t)
    st = s0 * np.exp((r - 0.5 * sigma * sigma) * t + sigma * math.sqrt(t) * z)
    return disc * np.maximum(st - k, 0.0)


def eval_forward_xy(z: np.ndarray, s0: float = S0, k: float = K_BASE,
                    r: float = R_RATE, sigma: float = SIGMA, t: float = T_BASE) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized evaluation of discounted stock X and discounted forward exposure Y."""
    disc = math.exp(-r * t)
    st = s0 * np.exp((r - 0.5 * sigma * sigma) * t + sigma * math.sqrt(t) * z)
    x = disc * st
    y = disc * np.maximum(st - k, 0.0)
    return x, y


def pilot_size(n: int, frac: float = 0.10) -> int:
    """Even-rounded pilot size N_0 = max(16, 2 * ceil((frac / 2) * N))."""
    return max(16, 2 * math.ceil(0.5 * frac * n))


def benchmark_interleaved(fns: dict[str, Callable[[], object]], r_time: int, rounds: int = 9) -> dict[str, float]:
    """
    Fair wall-clock benchmark: runs warmup passes, calls gc.collect() before each round,
    and runs `rounds` interleaved rounds with rotating method order across all methods,
    returning median ms per 1,000 runs.
    """
    names = list(fns.keys())
    for name in names:
        fns[name]()  # warmup

    samples: dict[str, list[float]] = {name: [] for name in names}
    for r_idx in range(rounds):
        gc.collect()
        order = names[r_idx % len(names):] + names[:r_idx % len(names)]
        for name in order:
            fn = fns[name]
            t0 = time.perf_counter()
            fn()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 * (1000.0 / r_time)
            samples[name].append(elapsed_ms)

    return {name: float(np.median(vals)) for name, vals in samples.items()}


def sample_ols_slope(x: np.ndarray, y: np.ndarray, axis: int = -1) -> np.ndarray:
    """Sample OLS slope c_hat = sum((X - Xbar)(Y - Ybar)) / sum((X - Xbar)^2)."""
    xc = x - np.mean(x, axis=axis, keepdims=True)
    yc = y - np.mean(y, axis=axis, keepdims=True)
    denom = np.sum(xc * xc, axis=axis)
    numer = np.sum(xc * yc, axis=axis)
    return np.where(denom > 1e-15, numer / denom, 0.0)


def build_worked_batch(truth: dict[str, float]) -> dict:
    """
    Reproduce the Dec 2 presentation's exact 64-scenario batch (seed 353092)
    and cross-check the secondary scatter batch (seed 0x9c24d381, Scenario #14).
    Also compute a clean independent 64-path pilot slope c_hat_pilot for
    demonstrating practical (non-oracle) pilot-split adjustment on the same batch.
    """
    disc = truth["discount"]
    c_star = truth["c_star"]

    def js_lcg_normals(seed: int, n: int) -> list[float]:
        s = seed & 0xFFFFFFFF

        def u() -> float:
            nonlocal s
            s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
            return (s + 0.5) / 4294967296.0

        zs = []
        for _ in range(n):
            u1, u2 = u(), u()
            zs.append(math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2))
        return zs

    def make_rows(zs: list[float], slope: float) -> list[dict[str, float]]:
        rows = []
        for idx, z in enumerate(zs, start=1):
            st = S0 * math.exp((R_RATE - 0.5 * SIGMA * SIGMA) * T_BASE + SIGMA * math.sqrt(T_BASE) * z)
            x = disc * st
            y = disc * max(st - K_BASE, 0.0)
            dx = x - S0
            adj = y - slope * dx
            rows.append({
                "id": idx,
                "z": float(z),
                "S_T": float(st),
                "X": float(x),
                "X_minus_S0": float(dx),
                "Y": float(y),
                "adjustment": float(slope * dx),
                "Y_cv": float(adj),
            })
        return rows

    # Independent pilot batch (64 draws) for practical c_hat
    pilot_rng = np.random.default_rng(20261218)
    z_pilot = paired_box_muller(pilot_rng, (64,))
    x_pilot, y_pilot = eval_forward_xy(z_pilot)
    c_hat_pilot = float(sample_ols_slope(x_pilot, y_pilot))

    # Main 64-scenario worked batch (exact match to Dec 2 presentation seed 353092)
    zs_main = js_lcg_normals(353092, 64)
    xs_main = np.array([disc * S0 * math.exp((R_RATE - 0.5 * SIGMA * SIGMA) * T_BASE + SIGMA * z) for z in zs_main])
    ys_main = np.array([disc * max(S0 * math.exp((R_RATE - 0.5 * SIGMA * SIGMA) * T_BASE + SIGMA * z) - K_BASE, 0.0) for z in zs_main])
    c_hat_same_batch = float(sample_ols_slope(xs_main, ys_main))

    rows_pilot_c = make_rows(zs_main, c_hat_pilot)
    rows_oracle_c = make_rows(zs_main, c_star)

    # Pick 5 illustrative rows from seed-353092:
    # highest-X positive scenario, moderate positive scenario, near-strike positive,
    # mild negative-Z zero-exposure, deep negative-Z zero-exposure
    sorted_by_x = sorted(rows_pilot_c, key=lambda r: r["X"])
    pos_rows = [r for r in rows_pilot_c if r["Y"] > 0]
    zero_rows = [r for r in rows_pilot_c if r["Y"] == 0.0]
    pos_sorted = sorted(pos_rows, key=lambda r: r["X"])
    zero_sorted = sorted(zero_rows, key=lambda r: r["X"])

    selected_ids = [
        pos_sorted[-1]["id"],               # highest exposure
        pos_sorted[len(pos_sorted) // 2]["id"],  # mid positive exposure
        pos_sorted[2]["id"],                # near-strike small positive exposure
        zero_sorted[-3]["id"],              # mild negative Z, zero exposure
        zero_sorted[1]["id"],               # deep negative Z, zero exposure
    ]
    selected_rows_pilot = [rows_pilot_c[i - 1] for i in selected_ids]

    # Secondary cross-check batch from Dec 2 slides: seed 0x9c24d381, Scenario #14 (index 13)
    zs_slide_scatter = js_lcg_normals(0x9C24D381, 64)
    rows_slide_scatter = make_rows(zs_slide_scatter, c_star)
    scenario_14 = rows_slide_scatter[13]

    return {
        "seed": 353092,
        "N": 64,
        "c_star": float(c_star),
        "c_hat_pilot": float(c_hat_pilot),
        "c_hat_same_batch": float(c_hat_same_batch),
        "mean_X": float(np.mean(xs_main)),
        "mean_Y": float(np.mean(ys_main)),
        "sd_Y": float(np.std(ys_main, ddof=1)),
        "mean_Y_cv_pilot": float(np.mean([r["Y_cv"] for r in rows_pilot_c])),
        "sd_Y_cv_pilot": float(np.std([r["Y_cv"] for r in rows_pilot_c], ddof=1)),
        "mean_Y_cv_oracle": float(np.mean([r["Y_cv"] for r in rows_oracle_c])),
        "sd_Y_cv_oracle": float(np.std([r["Y_cv"] for r in rows_oracle_c], ddof=1)),
        "mean_Y_cv_same_batch": float(np.mean(ys_main - c_hat_same_batch * (xs_main - S0))),
        "selected_rows_pilot": selected_rows_pilot,
        "all_rows_pilot": rows_pilot_c,
        "presentation_scatter_crosscheck": {
            "seed": "0x9c24d381",
            "scenario_14": scenario_14,
        },
    }


def summarize_estimates(est: np.ndarray, truth_val: float) -> dict[str, float]:
    """Compute mean, bias, SE of bias, variance, SD, RMSE across R independent runs."""
    r_runs = len(est)
    mean_est = float(np.mean(est))
    bias = mean_est - truth_val
    var_est = float(np.var(est, ddof=1))
    sd_est = math.sqrt(var_est)
    rmse = float(np.sqrt(np.mean((est - truth_val) ** 2)))
    se_mean = sd_est / math.sqrt(r_runs)
    return {
        "mean": mean_est,
        "bias": float(bias),
        "se_bias": float(se_mean),
        "var": var_est,
        "sd": sd_est,
        "rmse": rmse,
    }


def run_experiment_1(truth: dict[str, float]) -> dict:
    """
    Experiment 1: Single-Date Comparison (M=1) across N in [64..2048]
    with R = 4,000 independent macro-replications per budget.
    Includes Plain MC, AV, Oracle CV, Pilot-Split CV (equal total budget N),
    Same-Batch OLS CV, AV+CV (Oracle & Pilot-Split), pilot-fraction sensitivity,
    small-N bias test (R=50,000), and wall-clock runtime efficiency.
    """
    ey = truth["E_Y"]
    c_star = truth["c_star"]
    budgets = [64, 128, 256, 512, 1024, 2048]
    r_runs = 4000
    rng = np.random.default_rng(410301)

    by_budget = {}
    for n in budgets:
        # Plain MC: N independent draws (exposure only, no unused control array)
        z_plain = paired_box_muller(rng, (r_runs, n))
        y_plain = eval_forward_y(z_plain)
        est_plain = np.mean(y_plain, axis=1)

        # Antithetic Variates: N/2 independent draws mirrored to N evaluations (exposure only)
        half_n = n // 2
        z_av = paired_box_muller(rng, (r_runs, half_n))
        y_av_pos = eval_forward_y(z_av)
        y_av_neg = eval_forward_y(-z_av)
        est_av = 0.5 * (np.mean(y_av_pos, axis=1) + np.mean(y_av_neg, axis=1))

        # Control Variates (Oracle c*): N independent draws
        z_cv_or = paired_box_muller(rng, (r_runs, n))
        x_or, y_or = eval_forward_xy(z_cv_or)
        est_cv_oracle = np.mean(y_or - c_star * (x_or - S0), axis=1)

        # Control Variates (Pilot-Split, equal total budget N = N0 + N1)
        n0 = pilot_size(n)
        n1 = n - n0
        z_pil = paired_box_muller(rng, (r_runs, n0))
        x_pil, y_pil = eval_forward_xy(z_pil)
        c_hat_pil = sample_ols_slope(x_pil, y_pil, axis=1)
        z_est = paired_box_muller(rng, (r_runs, n1))
        x_est, y_est = eval_forward_xy(z_est)
        est_cv_pilot = np.mean(y_est, axis=1) - c_hat_pil * (np.mean(x_est, axis=1) - S0)

        # Control Variates (Same-Batch OLS): all N draws for both c_hat and mean
        z_ols = paired_box_muller(rng, (r_runs, n))
        x_ols, y_ols = eval_forward_xy(z_ols)
        c_hat_ols = sample_ols_slope(x_ols, y_ols, axis=1)
        est_cv_ols = np.mean(y_ols, axis=1) - c_hat_ols * (np.mean(x_ols, axis=1) - S0)

        # Combined AV + CV (Oracle c*): N/2 mirrored pairs = N evaluations
        z_avcv_or = paired_box_muller(rng, (r_runs, half_n))
        x_p, y_p = eval_forward_xy(z_avcv_or)
        x_m, y_m = eval_forward_xy(-z_avcv_or)
        est_avcv_oracle = 0.5 * (
            np.mean(y_p - c_star * (x_p - S0), axis=1)
            + np.mean(y_m - c_star * (x_m - S0), axis=1)
        )

        # Combined AV + CV (Pilot-Split): N0 pilot + N1/2 mirrored pairs = N evaluations
        half_n1 = n1 // 2
        z_avcv_pil = paired_box_muller(rng, (r_runs, n0))
        xp_av, yp_av = eval_forward_xy(z_avcv_pil)
        c_hat_avcv = sample_ols_slope(xp_av, yp_av, axis=1)
        z_avcv_e = paired_box_muller(rng, (r_runs, half_n1))
        xe_p, ye_p = eval_forward_xy(z_avcv_e)
        xe_m, ye_m = eval_forward_xy(-z_avcv_e)
        mean_y_av = 0.5 * (np.mean(ye_p, axis=1) + np.mean(ye_m, axis=1))
        mean_x_av = 0.5 * (np.mean(xe_p, axis=1) + np.mean(xe_m, axis=1))
        est_avcv_pilot = mean_y_av - c_hat_avcv * (mean_x_av - S0)

        methods = {
            "plain": summarize_estimates(est_plain, ey),
            "av": summarize_estimates(est_av, ey),
            "cv_oracle": summarize_estimates(est_cv_oracle, ey),
            "cv_pilot": summarize_estimates(est_cv_pilot, ey),
            "cv_ols": summarize_estimates(est_cv_ols, ey),
            "av_cv_oracle": summarize_estimates(est_avcv_oracle, ey),
            "av_cv_pilot": summarize_estimates(est_avcv_pilot, ey),
        }
        v_plain = methods["plain"]["var"]
        for m in methods.values():
            m["vrf_vs_plain"] = float(v_plain / m["var"])

        by_budget[str(n)] = {
            "N": n,
            "N0_pilot": n0,
            "N1_est": n1,
            "R": r_runs,
            "methods": methods,
        }

    # Pilot-fraction sensitivity at N = 512 (R = 20,000 independent runs with paired Plain MC baseline)
    n_sens = 512
    r_sens = 20000
    z_sens_plain = paired_box_muller(rng, (r_sens, n_sens))
    y_sens_plain = eval_forward_y(z_sens_plain)
    plain_sens_var = float(np.var(np.mean(y_sens_plain, axis=1), ddof=1))

    pilot_sens = {}
    for frac in [0.05, 0.10, 0.15, 0.20, 0.30]:
        n0 = pilot_size(n_sens, frac)
        n1 = n_sens - n0
        zp = paired_box_muller(rng, (r_sens, n0))
        xp, yp = eval_forward_xy(zp)
        ch = sample_ols_slope(xp, yp, axis=1)
        ze = paired_box_muller(rng, (r_sens, n1))
        xe, ye = eval_forward_xy(ze)
        est = np.mean(ye, axis=1) - ch * (np.mean(xe, axis=1) - S0)
        s = summarize_estimates(est, ey)
        s["N0"] = n0
        s["N1"] = n1
        s["R"] = r_sens
        s["vrf_vs_plain"] = float(plain_sens_var / s["var"])
        pilot_sens[f"{int(frac * 100)}pct"] = s

    # Dedicated high-replication small-N bias test (R = 50,000)
    r_bias = 50000
    small_n_bias = {}
    for n in [16, 32, 64]:
        # Same-batch OLS
        z_o = paired_box_muller(rng, (r_bias, n))
        x_o, y_o = eval_forward_xy(z_o)
        c_o = sample_ols_slope(x_o, y_o, axis=1)
        est_o = np.mean(y_o, axis=1) - c_o * (np.mean(x_o, axis=1) - S0)

        # Pilot-split (equal total N: (N_0, N_1) = (8, 8), (8, 24), (16, 48) for N = 16, 32, 64)
        n0 = max(8, n // 4) if n < 64 else 16
        n1 = n - n0
        z_p = paired_box_muller(rng, (r_bias, n0))
        x_p, y_p = eval_forward_xy(z_p)
        c_p = sample_ols_slope(x_p, y_p, axis=1)
        z_e = paired_box_muller(rng, (r_bias, n1))
        x_e, y_e = eval_forward_xy(z_e)
        est_p = np.mean(y_e, axis=1) - c_p * (np.mean(x_e, axis=1) - S0)

        # Oracle
        z_or = paired_box_muller(rng, (r_bias, n))
        x_or, y_or = eval_forward_xy(z_or)
        est_or = np.mean(y_or - c_star * (x_or - S0), axis=1)

        s_o = summarize_estimates(est_o, ey)
        s_p = summarize_estimates(est_p, ey)
        s_or = summarize_estimates(est_or, ey)
        s_o["bias_z_score"] = float(s_o["bias"] / s_o["se_bias"])
        s_p["bias_z_score"] = float(s_p["bias"] / s_p["se_bias"])
        s_or["bias_z_score"] = float(s_or["bias"] / s_or["se_bias"])

        small_n_bias[str(n)] = {
            "N": n,
            "R": r_bias,
            "N0_pilot": n0,
            "N1_est": n1,
            "cv_ols": s_o,
            "cv_pilot": s_p,
            "cv_oracle": s_or,
        }

    # Wall-clock runtime benchmark (ms per 1,000 runs at N = 512 and N = 2048; 9 interleaved rounds)
    runtime_bench = {}
    for n in [512, 2048]:
        r_time = 2000
        n0 = pilot_size(n)
        n1 = n - n0
        trng = np.random.default_rng(9991 + n)

        def run_plain():
            z = paired_box_muller(trng, (r_time, n))
            y = eval_forward_y(z)
            return np.mean(y, axis=1)

        def run_av():
            z = paired_box_muller(trng, (r_time, n // 2))
            yp = eval_forward_y(z)
            ym = eval_forward_y(-z)
            return 0.5 * (np.mean(yp, axis=1) + np.mean(ym, axis=1))

        def run_cv_pilot():
            zp = paired_box_muller(trng, (r_time, n0))
            xp, yp = eval_forward_xy(zp)
            ch = sample_ols_slope(xp, yp, axis=1)
            ze = paired_box_muller(trng, (r_time, n1))
            xe, ye = eval_forward_xy(ze)
            return np.mean(ye, axis=1) - ch * (np.mean(xe, axis=1) - S0)

        def run_cv_oracle():
            z = paired_box_muller(trng, (r_time, n))
            x, y = eval_forward_xy(z)
            return np.mean(y - c_star * (x - S0), axis=1)

        def run_av_cv_pilot():
            zp = paired_box_muller(trng, (r_time, n0))
            xp, yp = eval_forward_xy(zp)
            ch = sample_ols_slope(xp, yp, axis=1)
            ze = paired_box_muller(trng, (r_time, n1 // 2))
            xep, yep = eval_forward_xy(ze)
            xem, yem = eval_forward_xy(-ze)
            return 0.5 * (np.mean(yep, axis=1) + np.mean(yem, axis=1)) - ch * (
                0.5 * (np.mean(xep, axis=1) + np.mean(xem, axis=1)) - S0
            )

        t_map = benchmark_interleaved(
            {
                "plain": run_plain,
                "av": run_av,
                "cv_pilot": run_cv_pilot,
                "cv_oracle": run_cv_oracle,
                "av_cv_pilot": run_av_cv_pilot,
            },
            r_time=r_time,
            rounds=9,
        )
        t_plain = t_map["plain"]
        t_av = t_map["av"]
        t_cv_pilot = t_map["cv_pilot"]
        t_cv_oracle = t_map["cv_oracle"]
        t_av_cv_pilot = t_map["av_cv_pilot"]

        m_data = by_budget[str(n)]["methods"]
        vp = m_data["plain"]["var"]
        runtime_bench[str(n)] = {
            "plain": {"ms_per_1000_runs": t_plain, "work_norm_eff": 1.0},
            "av": {
                "ms_per_1000_runs": t_av,
                "work_norm_eff": float((vp * t_plain) / (m_data["av"]["var"] * t_av)),
            },
            "cv_pilot": {
                "ms_per_1000_runs": t_cv_pilot,
                "work_norm_eff": float((vp * t_plain) / (m_data["cv_pilot"]["var"] * t_cv_pilot)),
            },
            "cv_oracle": {
                "ms_per_1000_runs": t_cv_oracle,
                "work_norm_eff": float((vp * t_plain) / (m_data["cv_oracle"]["var"] * t_cv_oracle)),
            },
            "av_cv_pilot": {
                "ms_per_1000_runs": t_av_cv_pilot,
                "work_norm_eff": float((vp * t_plain) / (m_data["av_cv_pilot"]["var"] * t_av_cv_pilot)),
            },
        }

    return {
        "by_budget": by_budget,
        "pilot_fraction_sensitivity_N512": pilot_sens,
        "small_N_bias": small_n_bias,
        "runtime_efficiency": runtime_bench,
    }


def run_experiment_2() -> dict:
    """
    Experiment 2: Multi-Date CVA Time Grid (M = 20 quarterly dates over T = 5 years).
    t_k = 0.25 * k, S0 = K = 100, r = 0.03, sigma = 0.20, recovery R = 0.40,
    constant hazard rate lambda = 0.02.
    """
    m_dates = 20
    dt = 0.25
    t_grid = np.arange(1, m_dates + 1, dtype=np.float64) * dt
    t_prev = t_grid - dt
    recovery = 0.40
    lgd = 1.0 - recovery
    lam = 0.02

    delta_pd = np.exp(-lam * t_prev) - np.exp(-lam * t_grid)
    discounts = np.exp(-R_RATE * t_grid)
    weights = lgd * delta_pd  # CVA = sum_k weights[k] * DEE(t_k)

    # Exact ground-truth CVA = sum_k lgd * delta_pd_k * BS_call(S0, K, r, sigma, t_k)
    exact_dee = np.array([bs_call_moments(S0, K_BASE, R_RATE, SIGMA, float(t))["E_Y"] for t in t_grid])
    exact_cva = float(np.sum(weights * exact_dee))

    r_runs = 2000
    rng = np.random.default_rng(410302)
    drift_step = (R_RATE - 0.5 * SIGMA * SIGMA) * dt
    vol_step = SIGMA * math.sqrt(dt)

    def simulate_paths_y(z_steps: np.ndarray) -> np.ndarray:
        """
        z_steps: shape (R, N, M)
        Returns discounted positive exposure Y only (no unused control array).
        """
        log_inc = drift_step + vol_step * z_steps
        log_s = math.log(S0) + np.cumsum(log_inc, axis=-1)
        s_paths = np.exp(log_s)
        return np.maximum(s_paths - K_BASE, 0.0) * discounts

    def simulate_paths_xy(z_steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        z_steps: shape (R, N, M)
        Returns discounted stock X and discounted positive exposure Y of shape (R, N, M).
        """
        log_inc = drift_step + vol_step * z_steps
        log_s = math.log(S0) + np.cumsum(log_inc, axis=-1)
        s_paths = np.exp(log_s)
        x = s_paths * discounts
        y = np.maximum(s_paths - K_BASE, 0.0) * discounts
        return x, y

    results_by_n = {}
    for n in [512, 2048]:
        n0 = pilot_size(n)
        n1 = n - n0
        half_n = n // 2
        half_n1 = n1 // 2

        # Run in chunks of 200 replications to keep memory footprint modest and cache-friendly
        chunk = 200
        est_plain = np.empty(r_runs)
        est_av = np.empty(r_runs)
        est_cv_pilot = np.empty(r_runs)
        est_av_cv_pilot = np.empty(r_runs)

        for start in range(0, r_runs, chunk):
            end = min(start + chunk, r_runs)
            rc = end - start

            # Plain MC (exposure only)
            zp = paired_box_muller(rng, (rc, n, m_dates))
            yp = simulate_paths_y(zp)
            dee_p = np.mean(yp, axis=1)  # (rc, M)
            est_plain[start:end] = dee_p @ weights

            # Antithetic Variates (exposure only)
            za = paired_box_muller(rng, (rc, half_n, m_dates))
            ya_pos = simulate_paths_y(za)
            ya_neg = simulate_paths_y(-za)
            dee_a = 0.5 * (np.mean(ya_pos, axis=1) + np.mean(ya_neg, axis=1))
            est_av[start:end] = dee_a @ weights

            # Pilot-Split CV (per-date slope c_hat_k estimated from N0 pilot paths)
            z_pil = paired_box_muller(rng, (rc, n0, m_dates))
            x_pil, y_pil = simulate_paths_xy(z_pil)
            c_hat = sample_ols_slope(x_pil, y_pil, axis=1)  # (rc, M)
            z_est = paired_box_muller(rng, (rc, n1, m_dates))
            x_est, y_est = simulate_paths_xy(z_est)
            dee_cv = np.mean(y_est, axis=1) - c_hat * (np.mean(x_est, axis=1) - S0)
            est_cv_pilot[start:end] = dee_cv @ weights

            # Pilot-Split AV + CV
            z_pil2 = paired_box_muller(rng, (rc, n0, m_dates))
            x_pil2, y_pil2 = simulate_paths_xy(z_pil2)
            c_hat2 = sample_ols_slope(x_pil2, y_pil2, axis=1)
            z_e2 = paired_box_muller(rng, (rc, half_n1, m_dates))
            xe_pos, ye_pos = simulate_paths_xy(z_e2)
            xe_neg, ye_neg = simulate_paths_xy(-z_e2)
            mean_ye = 0.5 * (np.mean(ye_pos, axis=1) + np.mean(ye_neg, axis=1))
            mean_xe = 0.5 * (np.mean(xe_pos, axis=1) + np.mean(xe_neg, axis=1))
            dee_avcv = mean_ye - c_hat2 * (mean_xe - S0)
            est_av_cv_pilot[start:end] = dee_avcv @ weights

        # Runtime benchmark for M=20 (ms per 1,000 runs, measured over 200 runs x 9 interleaved rounds)
        r_time = 200
        trng = np.random.default_rng(7770 + n)

        def run_p():
            z = paired_box_muller(trng, (r_time, n, m_dates))
            y = simulate_paths_y(z)
            return np.mean(y, axis=1) @ weights

        def run_a():
            z = paired_box_muller(trng, (r_time, half_n, m_dates))
            yp = simulate_paths_y(z)
            ym = simulate_paths_y(-z)
            return (0.5 * (np.mean(yp, axis=1) + np.mean(ym, axis=1))) @ weights

        def run_c():
            zp = paired_box_muller(trng, (r_time, n0, m_dates))
            xp, yp = simulate_paths_xy(zp)
            ch = sample_ols_slope(xp, yp, axis=1)
            ze = paired_box_muller(trng, (r_time, n1, m_dates))
            xe, ye = simulate_paths_xy(ze)
            return (np.mean(ye, axis=1) - ch * (np.mean(xe, axis=1) - S0)) @ weights

        def run_ac():
            zp = paired_box_muller(trng, (r_time, n0, m_dates))
            xp, yp = simulate_paths_xy(zp)
            ch = sample_ols_slope(xp, yp, axis=1)
            ze = paired_box_muller(trng, (r_time, half_n1, m_dates))
            xep, yep = simulate_paths_xy(ze)
            xem, yem = simulate_paths_xy(-ze)
            return (
                0.5 * (np.mean(yep, axis=1) + np.mean(yem, axis=1))
                - ch * (0.5 * (np.mean(xep, axis=1) + np.mean(xem, axis=1)) - S0)
            ) @ weights

        times_map = benchmark_interleaved(
            {
                "plain": run_p,
                "av": run_a,
                "cv_pilot": run_c,
                "av_cv_pilot": run_ac,
            },
            r_time=r_time,
            rounds=9,
        )
        t_p = times_map["plain"]

        methods = {
            "plain": summarize_estimates(est_plain, exact_cva),
            "av": summarize_estimates(est_av, exact_cva),
            "cv_pilot": summarize_estimates(est_cv_pilot, exact_cva),
            "av_cv_pilot": summarize_estimates(est_av_cv_pilot, exact_cva),
        }
        vp = methods["plain"]["var"]
        for name, m in methods.items():
            m["vrf_vs_plain"] = float(vp / m["var"])
            m["ms_per_1000_runs"] = times_map[name]
            m["work_norm_eff"] = float((vp * t_p) / (m["var"] * times_map[name]))

        results_by_n[str(n)] = {
            "N": n,
            "N0_pilot": n0,
            "N1_est": n1,
            "R": r_runs,
            "methods": methods,
        }

    return {
        "M": m_dates,
        "T_max": 5.0,
        "dt": dt,
        "recovery": recovery,
        "hazard_lambda": lam,
        "exact_CVA": exact_cva,
        "exact_DEE_by_date": [float(v) for v in exact_dee],
        "by_budget": results_by_n,
    }


def experiment_3d_importance_sampling(
    strikes: tuple[float, ...] = (150.0, 160.0),
    n_budget: int = 512,
    r_runs: int = 4000,
) -> dict:
    """
    Experiment 3D: Exponential-Tilting Importance Sampling at Deep OTM Strikes.
    Uses a dedicated RNG stream (seed 410304) so existing Experiments 1-3C remain untouched.
    Solves the 1D Glasserman (2003) saddlepoint shift equation without Black-Scholes:
        sigma * sqrt(T) * S_T(theta) / (S_T(theta) - K) = theta,   theta > -d2.
    """
    rng = np.random.default_rng(410304)
    n0 = pilot_size(n_budget)
    n1 = n_budget - n0
    half_n = n_budget // 2
    disc = math.exp(-R_RATE * T_BASE)
    drift = (R_RATE - 0.5 * SIGMA * SIGMA) * T_BASE
    vol = SIGMA * math.sqrt(T_BASE)

    results: dict[str, dict] = {}
    for k_val in strikes:
        m_k = bs_call_moments(S0, k_val, R_RATE, SIGMA, T_BASE)
        ey = m_k["E_Y"]
        var_y = m_k["Var_Y"]
        z_kink = (math.log(k_val / S0) - drift) / vol  # equals -d2

        # Solve 1D saddlepoint shift equation sigma*sqrt(T)*S_T(theta)/(S_T(theta)-K) = theta
        def saddle_fn(theta: float) -> float:
            st = S0 * math.exp(drift + vol * theta)
            return vol * st / (st - k_val) - theta

        lo = z_kink + 1e-9
        hi = max(z_kink, 0.0) + 5.0
        while saddle_fn(hi) > 0.0:
            hi += 5.0
        theta_star = float(brentq(saddle_fn, lo, hi, xtol=1e-12, rtol=1e-12))

        # Exact hit rates under P_0 and tilted P_theta
        p_itm_orig = float(norm.cdf(-z_kink))
        p_itm_tilted = float(norm.cdf(theta_star - z_kink))

        # Exact analytical IS second moment and variance via quadrature:
        # E_0[Y(Z)^2 * exp(-theta*Z + 0.5*theta^2)] - E[Y]^2
        half_theta_sq = 0.5 * theta_star * theta_star

        def is_second_moment_integrand(z: float) -> float:
            st = S0 * math.exp(drift + vol * z)
            y_val = disc * max(st - k_val, 0.0)
            lr = math.exp(-theta_star * z + half_theta_sq)
            return (y_val * y_val) * lr * norm.pdf(z)

        e_is_sq, _ = quad(
            is_second_moment_integrand,
            z_kink,
            max(z_kink + 14.0, 14.0),
            epsabs=1e-13,
            epsrel=1e-12,
            limit=200,
        )
        exact_is_var = float(e_is_sq - ey * ey)
        exact_is_vrf = float(var_y / exact_is_var)
        exact_is_var_ratio = float(exact_is_var / var_y)

        # Macro-replications (R = 4,000, N = 512)
        # 1. Plain MC (exposure only)
        z_plain = paired_box_muller(rng, (r_runs, n_budget))
        est_plain = np.mean(eval_forward_y(z_plain, k=k_val), axis=1)

        # 2. Antithetic Variates (exposure only)
        z_av = paired_box_muller(rng, (r_runs, half_n))
        est_av = 0.5 * (
            np.mean(eval_forward_y(z_av, k=k_val), axis=1)
            + np.mean(eval_forward_y(-z_av, k=k_val), axis=1)
        )

        # 3. Pilot-Split CV (equal total budget N = N0 + N1)
        z_pil = paired_box_muller(rng, (r_runs, n0))
        x_pil, y_pil = eval_forward_xy(z_pil, k=k_val)
        c_hat = sample_ols_slope(x_pil, y_pil, axis=1)
        z_est = paired_box_muller(rng, (r_runs, n1))
        x_est, y_est = eval_forward_xy(z_est, k=k_val)
        est_cv_pilot = np.mean(y_est, axis=1) - c_hat * (np.mean(x_est, axis=1) - S0)

        # 4. Exponential-Tilting Importance Sampling (exposure only)
        z_tilde = paired_box_muller(rng, (r_runs, n_budget))
        z_shift = z_tilde + theta_star
        y_shift = eval_forward_y(z_shift, k=k_val)
        w_lr = np.exp(-theta_star * z_shift + half_theta_sq)
        est_is = np.mean(y_shift * w_lr, axis=1)

        # Fair exposure-only 9-round interleaved GC timing
        r_time = 2000
        trng = np.random.default_rng(8880 + int(k_val))

        def run_plain():
            z = paired_box_muller(trng, (r_time, n_budget))
            return np.mean(eval_forward_y(z, k=k_val), axis=1)

        def run_av():
            z = paired_box_muller(trng, (r_time, half_n))
            return 0.5 * (
                np.mean(eval_forward_y(z, k=k_val), axis=1)
                + np.mean(eval_forward_y(-z, k=k_val), axis=1)
            )

        def run_cv_pilot():
            zp = paired_box_muller(trng, (r_time, n0))
            xp, yp = eval_forward_xy(zp, k=k_val)
            ch = sample_ols_slope(xp, yp, axis=1)
            ze = paired_box_muller(trng, (r_time, n1))
            xe, ye = eval_forward_xy(ze, k=k_val)
            return np.mean(ye, axis=1) - ch * (np.mean(xe, axis=1) - S0)

        def run_is():
            zt = paired_box_muller(trng, (r_time, n_budget))
            zs = zt + theta_star
            ys = eval_forward_y(zs, k=k_val)
            ws = np.exp(-theta_star * zs + half_theta_sq)
            return np.mean(ys * ws, axis=1)

        t_map = benchmark_interleaved(
            {
                "plain": run_plain,
                "av": run_av,
                "cv_pilot": run_cv_pilot,
                "is": run_is,
            },
            r_time=r_time,
            rounds=9,
        )
        t_plain = t_map["plain"]

        methods = {
            "plain": summarize_estimates(est_plain, ey),
            "av": summarize_estimates(est_av, ey),
            "cv_pilot": summarize_estimates(est_cv_pilot, ey),
            "is": summarize_estimates(est_is, ey),
        }
        v_plain = methods["plain"]["var"]
        for name, m in methods.items():
            m["bias_z_score"] = float(m["bias"] / m["se_bias"])
            m["vrf_vs_plain"] = float(v_plain / m["var"])
            m["var_ratio_vs_plain"] = float(m["var"] / v_plain)
            m["ms_per_1000_runs"] = t_map[name]
            m["work_norm_eff"] = float((v_plain * t_plain) / (m["var"] * t_map[name]))

        results[str(int(k_val))] = {
            "K": float(k_val),
            "N": n_budget,
            "N0_pilot": n0,
            "N1_est": n1,
            "R": r_runs,
            "exact_E_Y": float(ey),
            "exact_Var_Y": float(var_y),
            "z_kink": float(z_kink),
            "theta_saddlepoint": theta_star,
            "p_itm_original": p_itm_orig,
            "p_itm_tilted": p_itm_tilted,
            "exact_is_var": exact_is_var,
            "exact_is_vrf": exact_is_vrf,
            "exact_is_var_ratio": exact_is_var_ratio,
            "methods": methods,
        }

    return results


def experiment_3e_deep_av_cv(
    truth: dict[str, float],
    n_budget: int = 512,
    r_m1: int = 4000,
    r_m20: int = 2000,
) -> dict:
    """
    Experiment 3E: Naive (Unpaired-Slope) vs. Deep (Pair-Regressed) AV -> CV Composability.
    Uses a dedicated RNG stream (seed 410305) so existing Experiments 1-3D remain untouched.
    Compares pairing first and regressing even pair averages (X_tilde, Y_tilde) against
    naive unpaired-slope AV+CV at equal evaluation budget N = 512 on M=1 and M=20.
    """
    rng = np.random.default_rng(410305)
    n0 = pilot_size(n_budget)
    n1 = n_budget - n0
    half_n = n_budget // 2
    half_n0 = n0 // 2
    half_n1 = n1 // 2

    # --- Exact analytical moments of antithetic pair averages at M=1 ---
    disc = math.exp(-R_RATE * T_BASE)
    drift = (R_RATE - 0.5 * SIGMA * SIGMA) * T_BASE
    vol = SIGMA * math.sqrt(T_BASE)
    ey = truth["E_Y"]
    var_y = truth["Var_Y"]
    z_kink = (math.log(K_BASE / S0) - drift) / vol
    kink_pts = sorted({z_kink, -z_kink})

    def x_of_z(z: float) -> float:
        return disc * S0 * math.exp(drift + vol * z)

    def y_of_z(z: float) -> float:
        return disc * max(S0 * math.exp(drift + vol * z) - K_BASE, 0.0)

    def xt_of_z(z: float) -> float:
        return 0.5 * (x_of_z(z) + x_of_z(-z))

    def yt_of_z(z: float) -> float:
        return 0.5 * (y_of_z(z) + y_of_z(-z))

    var_xt, _ = quad(
        lambda z: (xt_of_z(z) - S0) ** 2 * norm.pdf(z),
        -10.0, 10.0, points=kink_pts, epsabs=1e-12, epsrel=1e-12, limit=200,
    )
    var_yt, _ = quad(
        lambda z: (yt_of_z(z) - ey) ** 2 * norm.pdf(z),
        -10.0, 10.0, points=kink_pts, epsabs=1e-12, epsrel=1e-12, limit=200,
    )
    cov_xt_yt, _ = quad(
        lambda z: (xt_of_z(z) - S0) * (yt_of_z(z) - ey) * norm.pdf(z),
        -10.0, 10.0, points=kink_pts, epsabs=1e-12, epsrel=1e-12, limit=200,
    )
    c_tilde_star = float(cov_xt_yt / var_xt)
    rho_tilde_sq = float((cov_xt_yt * cov_xt_yt) / (var_xt * var_yt))
    # At equal evaluation budget N, N/2 pairs have estimator variance (2/N) * Var(Yt - c_tilde*(Xt - S0))
    exact_vrf_deep_oracle = float(var_y / (2.0 * var_yt * (1.0 - rho_tilde_sq)))

    # --- Empirical M=1 verification (N=512, R=4,000) ---
    z_p = paired_box_muller(rng, (r_m1, n_budget))
    est_m1_plain = np.mean(eval_forward_y(z_p), axis=1)

    z_cv_p = paired_box_muller(rng, (r_m1, n0))
    x_cv_p, y_cv_p = eval_forward_xy(z_cv_p)
    c_cv = sample_ols_slope(x_cv_p, y_cv_p, axis=1)
    z_cv_e = paired_box_muller(rng, (r_m1, n1))
    x_cv_e, y_cv_e = eval_forward_xy(z_cv_e)
    est_m1_cv = np.mean(y_cv_e, axis=1) - c_cv * (np.mean(x_cv_e, axis=1) - S0)

    z_nv_p = paired_box_muller(rng, (r_m1, n0))
    x_nv_p, y_nv_p = eval_forward_xy(z_nv_p)
    c_nv = sample_ols_slope(x_nv_p, y_nv_p, axis=1)
    z_nv_e = paired_box_muller(rng, (r_m1, half_n1))
    x_nv_a, y_nv_a = eval_forward_xy(z_nv_e)
    x_nv_b, y_nv_b = eval_forward_xy(-z_nv_e)
    est_m1_naive = 0.5 * (np.mean(y_nv_a, axis=1) + np.mean(y_nv_b, axis=1)) - c_nv * (
        0.5 * (np.mean(x_nv_a, axis=1) + np.mean(x_nv_b, axis=1)) - S0
    )

    z_dp_p = paired_box_muller(rng, (r_m1, half_n0))
    x_dp_pa, y_dp_pa = eval_forward_xy(z_dp_p)
    x_dp_pb, y_dp_pb = eval_forward_xy(-z_dp_p)
    c_dp = sample_ols_slope(0.5 * (x_dp_pa + x_dp_pb), 0.5 * (y_dp_pa + y_dp_pb), axis=1)
    z_dp_e = paired_box_muller(rng, (r_m1, half_n1))
    x_dp_ea, y_dp_ea = eval_forward_xy(z_dp_e)
    x_dp_eb, y_dp_eb = eval_forward_xy(-z_dp_e)
    est_m1_deep = 0.5 * (np.mean(y_dp_ea, axis=1) + np.mean(y_dp_eb, axis=1)) - c_dp * (
        0.5 * (np.mean(x_dp_ea, axis=1) + np.mean(x_dp_eb, axis=1)) - S0
    )

    z_do = paired_box_muller(rng, (r_m1, half_n))
    x_do_a, y_do_a = eval_forward_xy(z_do)
    x_do_b, y_do_b = eval_forward_xy(-z_do)
    est_m1_deep_oracle = 0.5 * (np.mean(y_do_a, axis=1) + np.mean(y_do_b, axis=1)) - c_tilde_star * (
        0.5 * (np.mean(x_do_a, axis=1) + np.mean(x_do_b, axis=1)) - S0
    )

    # Fair interleaved timing for M=1
    trng1 = np.random.default_rng(410306)
    r_time_m1 = 2500

    def t_m1_plain():
        return np.mean(eval_forward_y(paired_box_muller(trng1, (r_time_m1, n_budget))), axis=1)

    def t_m1_cv():
        xp, yp = eval_forward_xy(paired_box_muller(trng1, (r_time_m1, n0)))
        ch = sample_ols_slope(xp, yp, axis=1)
        xe, ye = eval_forward_xy(paired_box_muller(trng1, (r_time_m1, n1)))
        return np.mean(ye, axis=1) - ch * (np.mean(xe, axis=1) - S0)

    def t_m1_naive():
        xp, yp = eval_forward_xy(paired_box_muller(trng1, (r_time_m1, n0)))
        ch = sample_ols_slope(xp, yp, axis=1)
        ze = paired_box_muller(trng1, (r_time_m1, half_n1))
        xa, ya = eval_forward_xy(ze)
        xb, yb = eval_forward_xy(-ze)
        return 0.5 * (np.mean(ya, axis=1) + np.mean(yb, axis=1)) - ch * (
            0.5 * (np.mean(xa, axis=1) + np.mean(xb, axis=1)) - S0
        )

    def t_m1_deep():
        zp = paired_box_muller(trng1, (r_time_m1, half_n0))
        xpa, ypa = eval_forward_xy(zp)
        xpb, ypb = eval_forward_xy(-zp)
        ch = sample_ols_slope(0.5 * (xpa + xpb), 0.5 * (ypa + ypb), axis=1)
        ze = paired_box_muller(trng1, (r_time_m1, half_n1))
        xea, yea = eval_forward_xy(ze)
        xeb, yeb = eval_forward_xy(-ze)
        return 0.5 * (np.mean(yea, axis=1) + np.mean(yeb, axis=1)) - ch * (
            0.5 * (np.mean(xea, axis=1) + np.mean(xeb, axis=1)) - S0
        )

    def t_m1_deep_oracle():
        z = paired_box_muller(trng1, (r_time_m1, half_n))
        xa, ya = eval_forward_xy(z)
        xb, yb = eval_forward_xy(-z)
        return 0.5 * (np.mean(ya, axis=1) + np.mean(yb, axis=1)) - c_tilde_star * (
            0.5 * (np.mean(xa, axis=1) + np.mean(xb, axis=1)) - S0
        )

    t_m1 = benchmark_interleaved(
        {
            "plain": t_m1_plain,
            "cv_pilot": t_m1_cv,
            "naive_av_cv_pilot": t_m1_naive,
            "deep_av_cv_pilot": t_m1_deep,
            "deep_av_cv_oracle": t_m1_deep_oracle,
        },
        r_time=r_time_m1,
        rounds=9,
    )

    m1_methods = {
        "plain": summarize_estimates(est_m1_plain, ey),
        "cv_pilot": summarize_estimates(est_m1_cv, ey),
        "naive_av_cv_pilot": summarize_estimates(est_m1_naive, ey),
        "deep_av_cv_pilot": summarize_estimates(est_m1_deep, ey),
        "deep_av_cv_oracle": summarize_estimates(est_m1_deep_oracle, ey),
    }
    vp1 = m1_methods["plain"]["var"]
    tp1 = t_m1["plain"]
    for name, m in m1_methods.items():
        m["bias_z_score"] = float(m["bias"] / m["se_bias"])
        m["vrf_vs_plain"] = float(vp1 / m["var"])
        m["var_ratio_vs_plain"] = float(m["var"] / vp1)
        m["ms_per_1000_runs"] = t_m1[name]
        m["work_norm_eff"] = float((vp1 * tp1) / (m["var"] * t_m1[name]))

    # --- Empirical M=20 CVA grid verification (N=512, R=2,000) ---
    m_steps = 20
    dt = 0.25
    recovery = 0.40
    hazard = 0.02
    times = np.arange(1, m_steps + 1, dtype=np.float64) * dt
    discounts = np.exp(-R_RATE * times)
    weights = (1.0 - recovery) * (np.exp(-hazard * (times - dt)) - np.exp(-hazard * times))
    exact_cva = float(sum(
        weights[k] * bs_call_moments(S0, K_BASE, R_RATE, SIGMA, float(times[k]))["E_Y"]
        for k in range(m_steps)
    ))
    step_drift = (R_RATE - 0.5 * SIGMA * SIGMA) * dt
    step_vol = SIGMA * math.sqrt(dt)

    def sim_m20_y(z: np.ndarray) -> np.ndarray:
        s = S0 * np.exp(np.cumsum(step_drift + step_vol * z, axis=-1))
        return np.maximum(s - K_BASE, 0.0) * discounts

    def sim_m20_xy(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = S0 * np.exp(np.cumsum(step_drift + step_vol * z, axis=-1))
        return s * discounts, np.maximum(s - K_BASE, 0.0) * discounts

    est_m20_plain = np.mean(sim_m20_y(paired_box_muller(rng, (r_m20, n_budget, m_steps))), axis=1) @ weights

    x2p, y2p = sim_m20_xy(paired_box_muller(rng, (r_m20, n0, m_steps)))
    c2_cv = sample_ols_slope(x2p, y2p, axis=1)
    x2e, y2e = sim_m20_xy(paired_box_muller(rng, (r_m20, n1, m_steps)))
    est_m20_cv = (np.mean(y2e, axis=1) - c2_cv * (np.mean(x2e, axis=1) - S0)) @ weights

    x2np, y2np = sim_m20_xy(paired_box_muller(rng, (r_m20, n0, m_steps)))
    c2_nv = sample_ols_slope(x2np, y2np, axis=1)
    z2ne = paired_box_muller(rng, (r_m20, half_n1, m_steps))
    x2na, y2na = sim_m20_xy(z2ne)
    x2nb, y2nb = sim_m20_xy(-z2ne)
    est_m20_naive = (
        0.5 * (np.mean(y2na, axis=1) + np.mean(y2nb, axis=1))
        - c2_nv * (0.5 * (np.mean(x2na, axis=1) + np.mean(x2nb, axis=1)) - S0)
    ) @ weights

    z2dp = paired_box_muller(rng, (r_m20, half_n0, m_steps))
    x2dpa, y2dpa = sim_m20_xy(z2dp)
    x2dpb, y2dpb = sim_m20_xy(-z2dp)
    c2_dp = sample_ols_slope(0.5 * (x2dpa + x2dpb), 0.5 * (y2dpa + y2dpb), axis=1)
    z2de = paired_box_muller(rng, (r_m20, half_n1, m_steps))
    x2dea, y2dea = sim_m20_xy(z2de)
    x2deb, y2deb = sim_m20_xy(-z2de)
    est_m20_deep = (
        0.5 * (np.mean(y2dea, axis=1) + np.mean(y2deb, axis=1))
        - c2_dp * (0.5 * (np.mean(x2dea, axis=1) + np.mean(x2deb, axis=1)) - S0)
    ) @ weights

    trng20 = np.random.default_rng(410307)
    r_time_m20 = 150

    def t_m20_plain():
        return np.mean(sim_m20_y(paired_box_muller(trng20, (r_time_m20, n_budget, m_steps))), axis=1) @ weights

    def t_m20_cv():
        xp, yp = sim_m20_xy(paired_box_muller(trng20, (r_time_m20, n0, m_steps)))
        ch = sample_ols_slope(xp, yp, axis=1)
        xe, ye = sim_m20_xy(paired_box_muller(trng20, (r_time_m20, n1, m_steps)))
        return (np.mean(ye, axis=1) - ch * (np.mean(xe, axis=1) - S0)) @ weights

    def t_m20_naive():
        xp, yp = sim_m20_xy(paired_box_muller(trng20, (r_time_m20, n0, m_steps)))
        ch = sample_ols_slope(xp, yp, axis=1)
        ze = paired_box_muller(trng20, (r_time_m20, half_n1, m_steps))
        xa, ya = sim_m20_xy(ze)
        xb, yb = sim_m20_xy(-ze)
        return (
            0.5 * (np.mean(ya, axis=1) + np.mean(yb, axis=1))
            - ch * (0.5 * (np.mean(xa, axis=1) + np.mean(xb, axis=1)) - S0)
        ) @ weights

    def t_m20_deep():
        zp = paired_box_muller(trng20, (r_time_m20, half_n0, m_steps))
        xpa, ypa = sim_m20_xy(zp)
        xpb, ypb = sim_m20_xy(-zp)
        ch = sample_ols_slope(0.5 * (xpa + xpb), 0.5 * (ypa + ypb), axis=1)
        ze = paired_box_muller(trng20, (r_time_m20, half_n1, m_steps))
        xea, yea = sim_m20_xy(ze)
        xeb, yeb = sim_m20_xy(-ze)
        return (
            0.5 * (np.mean(yea, axis=1) + np.mean(yeb, axis=1))
            - ch * (0.5 * (np.mean(xea, axis=1) + np.mean(xeb, axis=1)) - S0)
        ) @ weights

    t_m20 = benchmark_interleaved(
        {
            "plain": t_m20_plain,
            "cv_pilot": t_m20_cv,
            "naive_av_cv_pilot": t_m20_naive,
            "deep_av_cv_pilot": t_m20_deep,
        },
        r_time=r_time_m20,
        rounds=9,
    )

    m20_methods = {
        "plain": summarize_estimates(est_m20_plain, exact_cva),
        "cv_pilot": summarize_estimates(est_m20_cv, exact_cva),
        "naive_av_cv_pilot": summarize_estimates(est_m20_naive, exact_cva),
        "deep_av_cv_pilot": summarize_estimates(est_m20_deep, exact_cva),
    }
    vp20 = m20_methods["plain"]["var"]
    tp20 = t_m20["plain"]
    for name, m in m20_methods.items():
        m["bias_z_score"] = float(m["bias"] / m["se_bias"])
        m["vrf_vs_plain"] = float(vp20 / m["var"])
        m["var_ratio_vs_plain"] = float(m["var"] / vp20)
        m["ms_per_1000_runs"] = t_m20[name]
        m["work_norm_eff"] = float((vp20 * tp20) / (m["var"] * t_m20[name]))

    return {
        "N": n_budget,
        "N0_pilot": n0,
        "N1_est": n1,
        "exact_m1": {
            "c_tilde_star": c_tilde_star,
            "rho_tilde_sq": rho_tilde_sq,
            "var_X_tilde": float(var_xt),
            "var_Y_tilde": float(var_yt),
            "cov_X_tilde_Y_tilde": float(cov_xt_yt),
            "exact_vrf_deep_oracle": exact_vrf_deep_oracle,
        },
        "m1": {
            "R": r_m1,
            "exact_E_Y": float(ey),
            "mean_c_tilde_pilot": float(np.mean(c_dp)),
            "sd_c_tilde_pilot": float(np.std(c_dp, ddof=1)),
            "methods": m1_methods,
        },
        "m20": {
            "R": r_m20,
            "exact_CVA": exact_cva,
            "methods": m20_methods,
        },
    }


def run_experiment_3(truth: dict[str, float]) -> dict:
    """
    Experiment 3: Failure Modes & Sensitivity Analysis.
    1. Control Overcorrection Sweep (c in [0, 1.6] at N=64, R=4000).
    2. Non-Monotone / Symmetric Payoff Y_sym = exp(-rT)|S_T - K| breaking AV.
    3. Deep Out-of-the-Money Strike Sweep (K in [80, 100, 120, 140, 150, 160]).
    """
    rng = np.random.default_rng(410303)
    var_y = truth["Var_Y"]
    var_x = truth["Var_X"]
    cov_xy = truth["Cov_XY"]
    c_star = truth["c_star"]

    # 3A: Overcorrection sweep
    c_grid = sorted(set([round(0.1 * i, 2) for i in range(17)] + [round(c_star, 5), round(2 * c_star, 5)]))
    r_sweep = 4000
    n_sweep = 64
    z_sw = paired_box_muller(rng, (r_sweep, n_sweep))
    x_sw, y_sw = eval_forward_xy(z_sw)
    mean_y_sw = np.mean(y_sw, axis=1)
    mean_dx_sw = np.mean(x_sw - S0, axis=1)
    var0_emp = float(np.var(mean_y_sw, ddof=1))

    overcorrection = []
    for c in c_grid:
        exact_ratio = 1.0 - 2.0 * c * cov_xy / var_y + (c ** 2) * var_x / var_y
        est_c = mean_y_sw - c * mean_dx_sw
        emp_ratio = float(np.var(est_c, ddof=1) / var0_emp)
        overcorrection.append({
            "c": float(c),
            "exact_var_ratio": float(exact_ratio),
            "emp_var_ratio": float(emp_ratio),
        })

    # 3B: Non-monotone / symmetric bilateral payoff Y_sym = exp(-rT) |S_T - K|
    disc = truth["discount"]
    drift = (R_RATE - 0.5 * SIGMA * SIGMA) * T_BASE
    vol = SIGMA * math.sqrt(T_BASE)

    def y_sym_fn(z: float) -> float:
        st = S0 * math.exp(drift + vol * z)
        return disc * abs(st - K_BASE)

    def x_fn(z: float) -> float:
        return S0 * math.exp(-0.5 * SIGMA * SIGMA * T_BASE + vol * z)

    ey_sym, _ = quad(lambda z: y_sym_fn(z) * norm.pdf(z), -10, 10, epsabs=1e-12, epsrel=1e-12)
    ey2_sym, _ = quad(lambda z: (y_sym_fn(z) ** 2) * norm.pdf(z), -10, 10, epsabs=1e-12, epsrel=1e-12)
    var_y_sym = ey2_sym - ey_sym * ey_sym
    ey_sym_anti, _ = quad(lambda z: y_sym_fn(z) * y_sym_fn(-z) * norm.pdf(z), -10, 10, epsabs=1e-12, epsrel=1e-12)
    cov_sym_anti = ey_sym_anti - ey_sym * ey_sym
    rho_sym_anti = cov_sym_anti / var_y_sym
    exy_sym, _ = quad(lambda z: x_fn(z) * y_sym_fn(z) * norm.pdf(z), -10, 10, epsabs=1e-12, epsrel=1e-12)
    cov_xy_sym = exy_sym - S0 * ey_sym
    rho_xy_sym_sq = (cov_xy_sym ** 2) / (var_x * var_y_sym)

    # Empirical check at N = 512, R = 4,000
    n_sym = 512
    r_sym = 4000
    n0_sym = pilot_size(n_sym)
    n1_sym = n_sym - n0_sym

    def eval_sym_y(z: np.ndarray) -> np.ndarray:
        st = S0 * np.exp(drift + vol * z)
        return disc * np.abs(st - K_BASE)

    def eval_sym_xy(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        st = S0 * np.exp(drift + vol * z)
        return disc * st, disc * np.abs(st - K_BASE)

    zp = paired_box_muller(rng, (r_sym, n_sym))
    yp = eval_sym_y(zp)
    est_sym_plain = np.mean(yp, axis=1)

    za = paired_box_muller(rng, (r_sym, n_sym // 2))
    ya1 = eval_sym_y(za)
    ya2 = eval_sym_y(-za)
    est_sym_av = 0.5 * (np.mean(ya1, axis=1) + np.mean(ya2, axis=1))

    z_pil = paired_box_muller(rng, (r_sym, n0_sym))
    xp_s, yp_s = eval_sym_xy(z_pil)
    ch_s = sample_ols_slope(xp_s, yp_s, axis=1)
    z_e = paired_box_muller(rng, (r_sym, n1_sym))
    xe_s, ye_s = eval_sym_xy(z_e)
    est_sym_cv = np.mean(ye_s, axis=1) - ch_s * (np.mean(xe_s, axis=1) - S0)

    z_pil_ac = paired_box_muller(rng, (r_sym, n0_sym))
    xp_ac, yp_ac = eval_sym_xy(z_pil_ac)
    ch_ac = sample_ols_slope(xp_ac, yp_ac, axis=1)
    z_e_ac = paired_box_muller(rng, (r_sym, n1_sym // 2))
    xe_ac1, ye_ac1 = eval_sym_xy(z_e_ac)
    xe_ac2, ye_ac2 = eval_sym_xy(-z_e_ac)
    est_sym_avcv = 0.5 * (np.mean(ye_ac1, axis=1) + np.mean(ye_ac2, axis=1)) - ch_ac * (
        0.5 * (np.mean(xe_ac1, axis=1) + np.mean(xe_ac2, axis=1)) - S0
    )

    v_sym_plain = float(np.var(est_sym_plain, ddof=1))
    v_sym_av = float(np.var(est_sym_av, ddof=1))
    v_sym_cv = float(np.var(est_sym_cv, ddof=1))
    v_sym_avcv = float(np.var(est_sym_avcv, ddof=1))

    non_monotone = {
        "E_Y_sym": float(ey_sym),
        "Var_Y_sym": float(var_y_sym),
        "exact_rho_anti": float(rho_sym_anti),
        "exact_av_var_ratio": float(1.0 + rho_sym_anti),
        "exact_rho_XY_sq": float(rho_xy_sym_sq),
        "exact_cv_var_ratio": float(1.0 - rho_xy_sym_sq),
        "N": n_sym,
        "R": r_sym,
        "emp_av_var_ratio": float(v_sym_av / v_sym_plain),
        "emp_cv_pilot_var_ratio": float(v_sym_cv / v_sym_plain),
        "emp_av_cv_pilot_var_ratio": float(v_sym_avcv / v_sym_plain),
    }

    # 3C: Deep Out-of-the-Money Strike Sweep
    strikes = [80.0, 100.0, 120.0, 140.0, 150.0, 160.0]
    strike_sweep = []
    n_k = 512
    r_k = 4000
    n0_k = pilot_size(n_k)
    n1_k = n_k - n0_k

    for k_val in strikes:
        m_k = bs_call_moments(S0, k_val, R_RATE, SIGMA, T_BASE)

        z1 = paired_box_muller(rng, (r_k, n_k))
        y1 = eval_forward_y(z1, k=k_val)
        v_p = float(np.var(np.mean(y1, axis=1), ddof=1))

        z2 = paired_box_muller(rng, (r_k, n_k // 2))
        y2a = eval_forward_y(z2, k=k_val)
        y2b = eval_forward_y(-z2, k=k_val)
        v_a = float(np.var(0.5 * (np.mean(y2a, axis=1) + np.mean(y2b, axis=1)), ddof=1))

        z3p = paired_box_muller(rng, (r_k, n0_k))
        x3p, y3p = eval_forward_xy(z3p, k=k_val)
        c3 = sample_ols_slope(x3p, y3p, axis=1)
        z3e = paired_box_muller(rng, (r_k, n1_k))
        x3e, y3e = eval_forward_xy(z3e, k=k_val)
        v_c = float(np.var(np.mean(y3e, axis=1) - c3 * (np.mean(x3e, axis=1) - S0), ddof=1))

        z4p = paired_box_muller(rng, (r_k, n0_k))
        x4p, y4p = eval_forward_xy(z4p, k=k_val)
        c4 = sample_ols_slope(x4p, y4p, axis=1)
        z4e = paired_box_muller(rng, (r_k, n1_k // 2))
        x4a, y4a = eval_forward_xy(z4e, k=k_val)
        x4b, y4b = eval_forward_xy(-z4e, k=k_val)
        est_ac = 0.5 * (np.mean(y4a, axis=1) + np.mean(y4b, axis=1)) - c4 * (
            0.5 * (np.mean(x4a, axis=1) + np.mean(x4b, axis=1)) - S0
        )
        v_ac = float(np.var(est_ac, ddof=1))

        strike_sweep.append({
            "K": k_val,
            "E_Y": m_k["E_Y"],
            "p_itm": m_k["p_itm"],
            "c_star": m_k["c_star"],
            "rho_XY_sq": m_k["rho_XY_sq"],
            "exact_cv_var_ratio": float(1.0 - m_k["rho_XY_sq"]),
            "exact_cv_vrf": m_k["VRF_CV_oracle"],
            "exact_av_var_ratio": float(1.0 + m_k["rho_anti"]),
            "exact_av_vrf": m_k["VRF_AV"],
            "emp_av_var_ratio": float(v_a / v_p),
            "emp_cv_pilot_var_ratio": float(v_c / v_p),
            "emp_cv_pilot_vrf": float(v_p / v_c),
            "emp_av_cv_pilot_var_ratio": float(v_ac / v_p),
            "emp_av_cv_pilot_vrf": float(v_p / v_ac),
        })

    imp_sampling = experiment_3d_importance_sampling()
    deep_av_cv = experiment_3e_deep_av_cv(truth)

    return {
        "overcorrection_sweep": overcorrection,
        "non_monotone_symmetric": non_monotone,
        "strike_sweep": strike_sweep,
        "importance_sampling": imp_sampling,
        "deep_av_cv": deep_av_cv,
    }


def main() -> None:
    out_path = Path(__file__).resolve().parent / "results.json"
    print("Computing exact analytical ground truth...")
    truth = bs_call_moments(S0, K_BASE, R_RATE, SIGMA, T_BASE)

    print("Building concrete worked batch (seed 353092 + cross-check)...")
    worked = build_worked_batch(truth)

    print("Running Experiment 1 (M=1 single-date, small-N bias, runtime efficiency)...")
    exp1 = run_experiment_1(truth)

    print("Running Experiment 2 (M=20 quarterly CVA grid)...")
    exp2 = run_experiment_2()

    print("Running Experiment 3 (Failure modes & sensitivity)...")
    exp3 = run_experiment_3(truth)

    payload = {
        "exact_ground_truth": truth,
        "worked_batch": worked,
        "experiment_1_single_date": exp1,
        "experiment_2_multi_date_cva": exp2,
        "experiment_3_failure_modes": exp3,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote verified metrics to {out_path}")

    # Concise summary printout
    print("\n=== EXACT GROUND TRUTH (M=1, S0=K=100, r=0.03, sigma=0.20, T=1) ===")
    print(f"E[Y] = {truth['E_Y']:.6f}, Var(Y) = {truth['Var_Y']:.6f}, SD(Y) = {truth['SD_Y']:.6f}")
    print(f"Var(X) = {truth['Var_X']:.6f}, Cov(X,Y) = {truth['Cov_XY']:.6f}")
    print(f"c* = {truth['c_star']:.6f}, 2c* = {2*truth['c_star']:.6f}, rho_XY^2 = {truth['rho_XY_sq']:.6f}")
    print(f"Oracle CV VRF = {truth['VRF_CV_oracle']:.4f}x | AV rho_anti = {truth['rho_anti']:.6f}, AV VRF = {truth['VRF_AV']:.4f}x")
    print(f"AV+CV residual rho_h_anti = {truth['rho_h_anti']:.6f} -> AV+CV Oracle VRF = {truth['VRF_AV_CV_oracle']:.4f}x")

    print("\n=== WORKED BATCH (seed 353092, N=64) ===")
    print(f"mean(X) = {worked['mean_X']:.4f}, mean(Y) = {worked['mean_Y']:.4f}")
    print(f"c_hat_pilot = {worked['c_hat_pilot']:.5f} -> mean(Y_cv_pilot) = {worked['mean_Y_cv_pilot']:.4f}")
    print(f"c_star = {worked['c_star']:.5f} -> mean(Y_cv_oracle) = {worked['mean_Y_cv_oracle']:.4f}")
    print(f"Slide cross-check (0x9c24d381, #14): X={worked['presentation_scatter_crosscheck']['scenario_14']['X']:.2f}, "
          f"Y={worked['presentation_scatter_crosscheck']['scenario_14']['Y']:.2f}, "
          f"Y_cv={worked['presentation_scatter_crosscheck']['scenario_14']['Y_cv']:.2f}")

    print("\n=== EXP 1 (N=512, R=4000) ===")
    m512 = exp1["by_budget"]["512"]["methods"]
    rt512 = exp1["runtime_efficiency"]["512"]
    for name in ["plain", "av", "cv_pilot", "cv_ols", "cv_oracle", "av_cv_pilot", "av_cv_oracle"]:
        r_str = f", WNE={rt512[name]['work_norm_eff']:.2f}x" if name in rt512 else ""
        print(f"  {name:14s}: RMSE={m512[name]['rmse']:.4f}, VRF={m512[name]['vrf_vs_plain']:.2f}x{r_str}")

    print("\n=== EXP 1 SMALL-N BIAS (R=50,000) ===")
    for n_str, d in exp1["small_N_bias"].items():
        print(f"  N={n_str:2s} | OLS bias={d['cv_ols']['bias']:+.5f} (z={d['cv_ols']['bias_z_score']:+.2f}, RMSE={d['cv_ols']['rmse']:.4f}) "
              f"| Pilot bias={d['cv_pilot']['bias']:+.5f} (z={d['cv_pilot']['bias_z_score']:+.2f}, RMSE={d['cv_pilot']['rmse']:.4f})")

    print(f"\n=== EXP 2 MULTI-DATE CVA (M=20, Exact CVA = {exp2['exact_CVA']:.6f}) ===")
    for n_str in ["512", "2048"]:
        m_d = exp2["by_budget"][n_str]["methods"]
        print(f"  N={n_str}:")
        for name in ["plain", "av", "cv_pilot", "av_cv_pilot"]:
            print(f"    {name:12s}: RMSE={m_d[name]['rmse']:.5f}, VRF={m_d[name]['vrf_vs_plain']:.2f}x, "
                  f"ms/1k={m_d[name]['ms_per_1000_runs']:.1f}, WNE={m_d[name]['work_norm_eff']:.2f}x")

    print("\n=== EXP 3 FAILURE MODES ===")
    nm = exp3["non_monotone_symmetric"]
    print(f"  Symmetric |S_T-K|: exact rho_anti={nm['exact_rho_anti']:+.4f}, exact AV var ratio={nm['exact_av_var_ratio']:.3f}, "
          f"emp AV var ratio={nm['emp_av_var_ratio']:.3f}, emp CV var ratio={nm['emp_cv_pilot_var_ratio']:.3f}")
    for row in exp3["strike_sweep"]:
        print(f"  K={row['K']:5.1f}: p_itm={row['p_itm']:.3f}, rho^2={row['rho_XY_sq']:.4f}, "
              f"CV_VRF_exact={row['exact_cv_vrf']:.2f}x, CV_pilot_emp={row['emp_cv_pilot_vrf']:.2f}x, AV_ratio_emp={row['emp_av_var_ratio']:.3f}")

    print("\n=== EXP 3D IMPORTANCE SAMPLING (Deep OTM, N=512, R=4000) ===")
    for k_str, d in exp3["importance_sampling"].items():
        print(f"  K={k_str}: E[Y]={d['exact_E_Y']:.6f}, theta*={d['theta_saddlepoint']:.4f}, "
              f"P0={d['p_itm_original']*100:.2f}% -> P_theta={d['p_itm_tilted']*100:.2f}%, "
              f"exact IS VRF={d['exact_is_vrf']:.2f}x")
        for mname in ["plain", "av", "cv_pilot", "is"]:
            m = d["methods"][mname]
            print(f"    {mname:10s}: mean={m['mean']:.6f}, bias_z={m['bias_z_score']:+.2f}, "
                  f"RMSE={m['rmse']:.6f}, VRF={m['vrf_vs_plain']:.2f}x, "
                  f"ms/1k={m['ms_per_1000_runs']:.2f}, WNE={m['work_norm_eff']:.2f}x")

    deep = exp3["deep_av_cv"]
    ex = deep["exact_m1"]
    print(f"\n=== EXP 3E NAIVE vs. DEEP (PAIR-REGRESSED) AV->CV (N={deep['N']}) ===")
    print(f"  Exact M=1: c_tilde*={ex['c_tilde_star']:.4f}, rho_tilde^2={ex['rho_tilde_sq']:.4f}, "
          f"exact VRF={ex['exact_vrf_deep_oracle']:.2f}x")
    for label in ["m1", "m20"]:
        sec = deep[label]
        print(f"  {label.upper()} (R={sec['R']}):")
        for mname, m in sec["methods"].items():
            print(f"    {mname:18s}: RMSE={m['rmse']:.5f}, VRF={m['vrf_vs_plain']:.2f}x, "
                  f"ms/1k={m['ms_per_1000_runs']:.2f}, WNE={m['work_norm_eff']:.2f}x, "
                  f"bias_z={m['bias_z_score']:+.2f}")


if __name__ == "__main__":
    main()

import csv
import json
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.special import erf, i0

from basilar.basis import FourierBasis, LegendreBasis
from basilar.sampler import Sampler
from basilar.utils import mcmc_diagnostics
from tests.plot_utils import (
    apply_paper_style,
    get_plot_path,
    save_fig,
    save_json_summary,
)


DIMS = (2, 4, 8, 16, 32, 64, 128, 256)
DISTRIBUTIONS = ("normal", "coupled_torus", "asymmetric_banana")


def _make_target(dist_name, d):
    """
    Build deterministic target log-likelihood on [0, 1]^d together with its
    analytical log-evidence log Z_true = log(int_{[0,1]^d} exp(L(u)) du).
    """
    if dist_name == "normal":
        sigma = 0.12
        inv_s2 = 1.0 / (sigma**2)
        prec = np.diag(np.full(d, inv_s2))
        if d > 1:
            off = np.full(d - 1, -0.10 * inv_s2)
            prec += np.diag(off, k=1) + np.diag(off, k=-1)
        sign, logdet_p = np.linalg.slogdet(prec)
        assert sign > 0
        # Boundary truncation at |u_i - 0.5| > 4.17*sigma is < 3e-5 per dim (< 0.004 at d=128)
        log_z_true = float(0.5 * (d * np.log(2.0 * np.pi) - logdet_p))

        def target(u):
            diff = u - 0.5
            return float(-0.5 * (diff @ prec @ diff))

        return target, log_z_true

    if dist_name == "coupled_torus":
        # d/2 independent nonlinearly warped periodic pairs on [0, 1)^d;
        # unit-Jacobian phase shift v -> v - eps/(2*pi)*sin(2*pi*u) gives exact I_0(c)^d.
        c = 2.5 / np.sqrt(float(d))
        eps = 1.0 / ((float(d) / 2.0) ** 0.25)
        log_z_true = float(d * np.log(i0(c)))

        def target(u):
            x = u[0::2]
            y = u[1::2]
            return float(
                c
                * np.sum(
                    np.cos(2.0 * np.pi * x)
                    + np.cos(2.0 * np.pi * y - eps * np.sin(2.0 * np.pi * x))
                )
            )

        return target, log_z_true

    if dist_name == "asymmetric_banana":
        # d/2 independent smooth skewed + curved banana pairs on [0, 1]^d
        # Curvature scales as 1/sqrt(d/2) so total cross-term variance stays O(1)
        sigma_x = 0.14
        sigma_y = 0.12
        b_curv = 0.45 / np.sqrt(d / 2.0)
        inv_2sx2 = 0.5 / (sigma_x**2)
        inv_2sy2 = 0.5 / (sigma_y**2)
        norm_y = np.sqrt(2.0 * np.pi) * sigma_y

        def _pair_integrand(x):
            dx = x - 0.35
            lx = -inv_2sx2 * (dx**2) - 1.5 * (dx**3)
            mu_x = 0.30 + b_curv * (x**2)
            y_mass = 0.5 * (
                erf((1.0 - mu_x) / (np.sqrt(2.0) * sigma_y))
                - erf((0.0 - mu_x) / (np.sqrt(2.0) * sigma_y))
            )
            return float(np.exp(lx) * norm_y * y_mass)

        z_pair, _ = quad(_pair_integrand, 0.0, 1.0, epsabs=1e-11, epsrel=1e-11)
        log_z_true = float((d // 2) * np.log(z_pair))

        def target(u):
            x = u[0::2]
            y = u[1::2]
            dx = x - 0.35
            lx = np.sum(-inv_2sx2 * (dx**2) - 1.5 * (dx**3))
            mu_x = 0.30 + b_curv * (x**2)
            ly = np.sum(-inv_2sy2 * ((y - mu_x) ** 2))
            return float(lx + ly)

        return target, log_z_true

    raise ValueError(f"Unknown distribution: {dist_name}")


def _make_basis(dist_name, d):
    if dist_name == "normal":
        return LegendreBasis(dimension=d, max_degree=2, index_type="additive")
    if dist_name == "coupled_torus":
        return FourierBasis(dimension=d, max_degree=3, index_type="additive")
    if dist_name == "asymmetric_banana":
        return LegendreBasis(dimension=d, max_degree=3, index_type="additive")
    raise ValueError(f"Unknown distribution: {dist_name}")


def test_timing_and_scaling_benchmark_2_to_256d():
    """
    Measure runtime, empirical power-law scaling O(d^beta), and absolute evidence bias
    |log Z_hat - log Z_true| of BASILAR across d in {2, 4, 8, 16, 32, 64, 128, 256}
    using adaptive multi-index expansion and both PSIS-RIS and Bridge Sampling
    for three distributions: Normal, Coupled Torus, and Asymmetric Banana.
    """
    records = []

    print(
        "\n=== BASILAR Timing & Scaling Benchmark (d = 2..256, Adaptive Multi-Index) ===\n"
        f"{'Dist':18s} | {'d':>3s} | {'J':>4s} | {'t_basis':>7s} | {'t_fit':>7s} | "
        f"{'t_prod':>7s} | {'t_ev':>7s} | {'t_total':>7s} | {'logZ_PSIS':>10s} | "
        f"{'logZ_Br':>10s} | {'logZ_true':>10s} | {'|dZ_RIS|':>9s} | {'|dZ_Br|':>9s}"
    )
    print("-" * 141)

    for dist_name in DISTRIBUTIONS:
        for d in DIMS:
            target_fn, logz_true = _make_target(dist_name, d)
            step_size_d = 0.05 / (float(d) ** 0.25)
            n_fit_samples = max(128, 4 * d)

            t0 = time.perf_counter()
            basis = _make_basis(dist_name, d)
            t_basis = time.perf_counter() - t0

            sampler = Sampler(target_fn, basis, lmbda=1e-4, seed=42)

            t0 = time.perf_counter()
            history = sampler.fit_surrogate(
                num_samples=n_fit_samples,
                max_iters=14,
                method="hmc",
                hmc_steps=6,
                step_size=step_size_d,
                tau_Z=1e-3,
                tau_alpha=1e-3,
                tau_R2=0.95,
                expansion_strategy="adaptive",
                expansion_patience=3,
                expansion_max_add=min(16, max(4, d // 4)),
                expansion_max_interaction=2,
            )
            t_fit = time.perf_counter() - t0

            prod_step = (
                sampler.tuned_step_size
                if sampler.tuned_step_size is not None
                else step_size_d
            )

            t0 = time.perf_counter()
            chains_u, chains_y = sampler.sample_production(
                num_steps=500,
                method="hmc",
                hmc_steps=6,
                step_size=prod_step,
                n_chains=12,
                burn_in=150,
                tune=True,
                return_chains=True,
            )
            t_prod = time.perf_counter() - t0

            t0 = time.perf_counter()
            logz_psis, logz_err, diags_ris = sampler.estimate_evidence(
                chains_u, chains_y, method="psis_ris", return_diagnostics=True
            )
            t_ev_ris = time.perf_counter() - t0

            t0 = time.perf_counter()
            logz_bridge, logz_bridge_err, diags_br = sampler.estimate_evidence(
                chains_u,
                chains_y,
                method="bridge",
                n_bridge_samples=200,
                seed=42,
                return_diagnostics=True,
            )
            t_ev_bridge = time.perf_counter() - t0

            t_ev = t_ev_ris + t_ev_bridge
            logz_surr, _ = sampler.estimate_evidence(method="surrogate")
            chain_diags = mcmc_diagnostics(chains_u)
            n_adapt_iters = int(history[-1]["iteration"])
            # Initial N + per-iter N MCMC + m_new uniform refreshes
            m_new = max(int(n_fit_samples * 0.05), 1)
            n_target_evals_fit = int(
                n_fit_samples + n_adapt_iters * (n_fit_samples + m_new)
            )
            n_target_evals_prod = int(12 * (150 + 500))

            t_total = t_basis + t_fit + t_prod + t_ev
            dlogz_psis = float(logz_psis - logz_true)
            abs_dlogz_psis = abs(dlogz_psis)
            dlogz_bridge = float(logz_bridge - logz_true)
            abs_dlogz_bridge = abs(dlogz_bridge)
            dlogz_surr = float(logz_surr - logz_true)

            assert t_basis > 0.0 and t_fit > 0.0 and t_prod > 0.0 and t_ev > 0.0
            assert 1 <= len(history) <= 15
            assert chains_u.shape == (12, 500, d)
            assert chains_y.shape == (12, 500)
            assert np.all((chains_u >= 0.0) & (chains_u <= 1.0))
            assert np.isfinite(logz_true) and np.isfinite(logz_psis) and logz_err >= 0.0
            assert np.isfinite(logz_bridge) and logz_bridge_err >= 0.0
            assert np.isfinite(logz_surr)
            if d == 2:
                assert (
                    abs_dlogz_psis < 0.25
                ), f"{dist_name} d=2 unconverged: |logZ_psis - logZ_true|={abs_dlogz_psis:.3f}"
            if d <= 8:
                assert (
                    abs_dlogz_psis < 0.5
                ), f"{dist_name} d={d} unconverged: |logZ_psis - logZ_true|={abs_dlogz_psis:.3f}"
            assert (
                abs_dlogz_psis < 1.5
            ), f"{dist_name} d={d} high bias: |logZ_psis - logZ_true|={abs_dlogz_psis:.3f}"

            rec = {
                "distribution": dist_name,
                "dimension": int(d),
                "initial_num_basis": int(len(basis.multi_indices)),
                "num_basis": int(sampler.surrogate.J),
                "n_adaptation_iters": n_adapt_iters,
                "n_fit_samples": int(n_fit_samples),
                "n_target_evals_fit": n_target_evals_fit,
                "n_target_evals_prod": n_target_evals_prod,
                "final_r2": float(history[-1]["r2"]),
                "final_mse": float(history[-1]["mse"]),
                "final_acceptance_rate": float(history[-1]["acceptance_rate"]),
                "tuned_step_size": float(prod_step),
                "r_hat_max": float(np.max(chain_diags["r_hat"])),
                "ess_min": float(np.min(chain_diags["ess"])),
                "iact_mean": float(np.mean(chain_diags["iact"])),
                "t_basis_s": float(t_basis),
                "t_fit_s": float(t_fit),
                "t_prod_s": float(t_prod),
                "t_ev_s": float(t_ev),
                "t_ev_ris_s": float(t_ev_ris),
                "t_ev_bridge_s": float(t_ev_bridge),
                "t_total_s": float(t_total),
                "log_z_true": float(logz_true),
                "log_z_psis_ris": float(logz_psis),
                "log_z_err": float(logz_err),
                "log_z_mc_err": float(diags_ris.get("log_z_mc_err", logz_err)),
                "log_z_surrogate_err": float(diags_ris.get("log_z_surrogate_err", 0.0)),
                "log_z_bias_psis_ris": dlogz_psis,
                "abs_log_z_bias_psis_ris": abs_dlogz_psis,
                "psis_pareto_k": float(diags_ris["pareto_k"]),
                "psis_ess_weights": float(diags_ris["ess_weights"]),
                "psis_iact_weights": float(diags_ris["iact_weights"]),
                "log_z_bridge": float(logz_bridge),
                "log_z_bridge_err": float(logz_bridge_err),
                "log_z_bias_bridge": dlogz_bridge,
                "abs_log_z_bias_bridge": abs_dlogz_bridge,
                "bridge_ess_weights": float(diags_br["ess_weights"]),
                "bridge_n_extra_evals": int(diags_br["n_extra_evals"]),
                "log_z_surrogate": float(logz_surr),
                "log_z_bias_surrogate": dlogz_surr,
                "abs_log_z_bias_surrogate": abs(dlogz_surr),
            }
            records.append(rec)

            print(
                f"{dist_name:18s} | {d:3d} | {rec['num_basis']:4d} | "
                f"{t_basis:7.4f} | {t_fit:7.3f} | {t_prod:7.3f} | {t_ev:7.3f} | "
                f"{t_total:7.3f} | {logz_psis:10.3f} | {logz_bridge:10.3f} | "
                f"{logz_true:10.3f} | {abs_dlogz_psis:9.4f} | {abs_dlogz_bridge:9.4f}"
            )

    exponents_by_dist = {}
    print("\n--- Empirical Scaling Exponents O(d^beta) for d >= 8 ---")
    for dist_name in DISTRIBUTIONS:
        sub = [r for r in records if r["distribution"] == dist_name]
        sub_hi = [r for r in sub if r["dimension"] >= 8]
        dims_hi = np.array([r["dimension"] for r in sub_hi], dtype=float)
        totals_hi = np.array([r["t_total_s"] for r in sub_hi], dtype=float)
        beta = float(np.polyfit(np.log(dims_hi), np.log(totals_hi), 1)[0])
        exponents_by_dist[dist_name] = beta

        t_d2 = next(r["t_total_s"] for r in sub if r["dimension"] == 2)
        t_d256 = next(r["t_total_s"] for r in sub if r["dimension"] == 256)
        assert t_d256 > t_d2
        assert (
            0.0 < beta < 5.0
        ), f"{dist_name} scaling exponent beta={beta:.2f} out of range"
        print(
            f"  {dist_name:18s}: beta = {beta:.2f} (t_total(2)={t_d2:.3f}s -> t_total(256)={t_d256:.3f}s)"
        )

    stage_exponents = {}
    for stage_key in ("t_basis_s", "t_fit_s", "t_prod_s", "t_ev_s"):
        dims_hi = np.array([d for d in DIMS if d >= 8], dtype=float)
        means_hi = np.array(
            [
                np.mean([r[stage_key] for r in records if r["dimension"] == d])
                for d in DIMS
                if d >= 8
            ],
            dtype=float,
        )
        beta_s = float(np.polyfit(np.log(dims_hi), np.log(means_hi), 1)[0])
        stage_exponents[stage_key] = beta_s
        print(f"  stage {stage_key:10s}: mean beta = {beta_s:.2f}")

    # Persist structured CSV and JSON outputs
    csv_path = get_plot_path("benchmark", "scaling_benchmark_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    save_json_summary(
        "benchmark",
        "scaling_benchmark_results.json",
        {
            "settings": {
                "dims": list(DIMS),
                "distributions": list(DISTRIBUTIONS),
                "basis_init": {
                    "normal": {
                        "class": "LegendreBasis",
                        "max_degree": 2,
                        "index_type": "additive",
                    },
                    "eggbox": {
                        "class": "FourierBasis",
                        "max_degree": 4,
                        "index_type": "additive",
                    },
                    "asymmetric_banana": {
                        "class": "LegendreBasis",
                        "max_degree": 3,
                        "index_type": "additive",
                    },
                },
                "sampler": {"lmbda": 1e-4, "seed": 42},
                "fit_surrogate": {
                    "num_samples": "max(128, 4 * d)",
                    "max_iters": 12,
                    "method": "hmc",
                    "hmc_steps": 4,
                    "step_size": "0.05 / d**0.25",
                    "tau_Z": 1e-3,
                    "tau_alpha": 1e-3,
                    "tau_R2": 0.95,
                    "expansion_strategy": "adaptive",
                    "expansion_patience": 3,
                    "expansion_max_add": "min(16, max(4, d // 4))",
                    "expansion_max_interaction": 2,
                },
                "sample_production": {
                    "num_steps": 300,
                    "method": "hmc",
                    "hmc_steps": 4,
                    "n_chains": 4,
                    "burn_in": 120,
                    "tune": True,
                },
                "evidence": {
                    "psis_ris": {"n_extra_evals": 0},
                    "bridge": {"n_bridge_samples": 200, "seed": 42},
                },
            },
            "exponents_total_d_ge_8": exponents_by_dist,
            "exponents_stage_d_ge_8": stage_exponents,
            "records": records,
        },
    )

    _plot_scaling_benchmark(records, exponents_by_dist, stage_exponents)


def _plot_scaling_benchmark(records, exponents_by_dist, stage_exponents):
    apply_paper_style()

    dist_styles = {
        "normal": ("#0072B2", "o-", "Normal", 0.93),
        "coupled_torus": ("#D55E00", "s--", "Coupled Torus", 1.00),
        "asymmetric_banana": ("#009E73", "^-.", "Asymmetric Banana", 1.07),
    }

    # Figure 1: Normalized Runtime Scaling + Absolute Evidence Bias |log Z_hat - log Z_true| (PSIS-RIS vs Surrogate)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
    for dist_name in DISTRIBUTIONS:
        sub = [r for r in records if r["distribution"] == dist_name]
        ds = [r["dimension"] for r in sub]
        ts = [r["t_total_s"] for r in sub]
        ts_norm = [t / ts[0] for t in ts]
        col, fmt, lbl, _ = dist_styles[dist_name]
        ax1.loglog(ds, ts_norm, fmt, color=col, lw=2.0, ms=5.8, label=lbl)

    ax1.set_xticks(DIMS)
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.set_ylim(0.5, 12.0)
    ax1.set_xlabel(r"Dimension $N$")
    ax1.set_ylabel(r"Normalized Runtime $t(N) / t(2)$")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax1.grid(True, which="both", alpha=0.25)

    for dist_name in DISTRIBUTIONS:
        sub = [r for r in records if r["distribution"] == dist_name]
        ds = np.array([r["dimension"] for r in sub], dtype=float)
        col, fmt, lbl, x_mult = dist_styles[dist_name]
        ds_jit = ds * x_mult

        abs_bias = np.maximum(
            np.array([r["abs_log_z_bias_psis_ris"] for r in sub], dtype=float),
            1e-4,
        )
        errs = np.array([r["log_z_err"] for r in sub], dtype=float)
        yerr_lo = np.minimum(errs, 0.85 * abs_bias)
        ax2.errorbar(
            ds_jit,
            abs_bias,
            yerr=[yerr_lo, errs],
            fmt=fmt,
            color=col,
            lw=2.0,
            ms=5.8,
            capsize=3.5,
            elinewidth=1.4,
            label=lbl,
            zorder=4,
        )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(ax1.get_xlim())
    ax2.set_xticks(DIMS)
    ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.set_xlabel(r"Dimension $N$")
    ax2.set_ylabel(r"$|\log \hat{Z} - \log Z_{\mathrm{true}}|$")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.9)
    ax2.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "benchmark", "scaling_benchmark_2_to_256d.png")

    # Figure 2: Separate Stage-by-Stage Normalized Runtime Breakdown
    fig_stage, ax_stage = plt.subplots(1, 1, figsize=(7.4, 4.8))
    t_total_2 = float(
        np.mean([r["t_total_s"] for r in records if r["dimension"] == DIMS[0]])
    )
    stage_styles = [
        ("t_fit_s", "#0072B2", "o-", "Surrogate adaptation"),
        ("t_prod_s", "#D55E00", "s--", "Production sampling"),
        ("t_ev_s", "#009E73", "^-.", "Evidence estimation (PSIS-RIS)"),
        ("t_basis_s", "#CC79A7", "d:", "Basis initialization"),
    ]
    for key, col, fmt, lbl in stage_styles:
        norm_means = [
            np.mean([r[key] for r in records if r["dimension"] == d]) / t_total_2
            for d in DIMS
        ]
        ax_stage.loglog(
            DIMS,
            norm_means,
            fmt,
            color=col,
            lw=2.0,
            ms=5.8,
            label=lbl,
        )

    ax_stage.set_xticks(DIMS)
    ax_stage.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax_stage.set_xlabel(r"Dimension $N$")
    ax_stage.set_ylabel(
        r"Normalized Stage Runtime $\bar{t}_{\mathrm{stage}}(N) / \bar{t}_{\mathrm{total}}(2)$"
    )
    ax_stage.legend(loc="lower left", frameon=True, framealpha=0.9)
    ax_stage.grid(True, which="both", alpha=0.25)

    fig_stage.tight_layout()
    save_fig(fig_stage, "benchmark", "scaling_benchmark_stage_breakdown.png")

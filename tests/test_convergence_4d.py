"""Convergence metrics verification test for a non-trivial 4D target.

Verifies all three layers of convergence diagnostics in BASILAR on a 4D composite
distribution (coupled 2D curved banana + 2D correlated asymmetric bimodal mixture)
with exact ground-truth log-evidence:
1. Iterative surrogate adaptation convergence (delta_Z_rel, delta_alpha_rel, R2,
   MSE decay, and patience-window early stopping).
2. Production MCMC chain convergence (Gelman-Rubin R-hat, per-dimension ESS, IACT,
   and acceptance rate).
3. Importance/evidence convergence diagnostics (PSIS Pareto k-hat, weight ESS,
   chain-aware SE, and agreement across PSIS-RIS, Truncated RIS, Bridge, and
   exact log Z_true).
"""

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.integrate import dblquad, quad
from scipy.special import erf, logsumexp

from basilar.basis import LegendreBasis
from basilar.sampler import Sampler
from basilar.utils import mcmc_diagnostics
from tests.plot_utils import save_fig, save_json_summary


class Composite4DTarget:
    """Non-trivial 4D target on [0, 1]^4 with exact log-evidence.

    Block 1 (u0, u1): Coupled 2D banana-shaped density.
    Block 2 (u2, u3): Asymmetric correlated 2D bimodal Gaussian mixture.
    """

    def __init__(self):
        # Block 1: Banana parameters
        self.mu0 = 0.45
        self.sig0 = 0.14
        self.mu1_base = 0.35
        self.curvature = 2.0
        self.sig1 = 0.08

        # Block 2: Asymmetric correlated bimodal mixture parameters
        self.w_a = 0.55
        self.w_b = 0.45
        self.mu_a = np.array([0.30, 0.32], dtype=float)
        self.mu_b = np.array([0.70, 0.68], dtype=float)
        self.cov_a = self._make_cov(0.09, 0.09, 0.60)
        self.cov_b = self._make_cov(0.08, 0.09, -0.50)
        self.inv_cov_a = np.linalg.inv(self.cov_a)
        self.inv_cov_b = np.linalg.inv(self.cov_b)
        _, self.logdet_a = np.linalg.slogdet(self.cov_a)
        _, self.logdet_b = np.linalg.slogdet(self.cov_b)

        self.log_z_banana, self.log_z_bimodal, self.log_z_true = (
            self._compute_exact_log_evidence()
        )
        self.true_means, self.true_stds = self._compute_exact_marginals()

    @staticmethod
    def _make_cov(sx, sy, rho):
        return np.array(
            [[sx**2, rho * sx * sy], [rho * sx * sy, sy**2]], dtype=float
        )

    @staticmethod
    def _norm_cdf(x):
        return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))

    def _log_p_banana(self, u0, u1):
        m1 = self.mu1_base + self.curvature * (u0 - self.mu0) ** 2
        return -0.5 * ((u0 - self.mu0) / self.sig0) ** 2 - 0.5 * (
            (u1 - m1) / self.sig1
        ) ** 2

    def _log_p_bimodal(self, u2, u3):
        d_a0 = u2 - self.mu_a[0]
        d_a1 = u3 - self.mu_a[1]
        q_a = (
            self.inv_cov_a[0, 0] * d_a0**2
            + 2.0 * self.inv_cov_a[0, 1] * d_a0 * d_a1
            + self.inv_cov_a[1, 1] * d_a1**2
        )
        lp_a = np.log(self.w_a) - 0.5 * (
            2.0 * np.log(2.0 * np.pi) + self.logdet_a + q_a
        )

        d_b0 = u2 - self.mu_b[0]
        d_b1 = u3 - self.mu_b[1]
        q_b = (
            self.inv_cov_b[0, 0] * d_b0**2
            + 2.0 * self.inv_cov_b[0, 1] * d_b0 * d_b1
            + self.inv_cov_b[1, 1] * d_b1**2
        )
        lp_b = np.log(self.w_b) - 0.5 * (
            2.0 * np.log(2.0 * np.pi) + self.logdet_b + q_b
        )

        return np.logaddexp(lp_a, lp_b)

    def __call__(self, u):
        u_arr = np.asarray(u, dtype=float)
        if u_arr.ndim == 1:
            return float(
                self._log_p_banana(u_arr[0], u_arr[1])
                + self._log_p_bimodal(u_arr[2], u_arr[3])
            )
        return self._log_p_banana(u_arr[:, 0], u_arr[:, 1]) + self._log_p_bimodal(
            u_arr[:, 2], u_arr[:, 3]
        )

    def _compute_exact_log_evidence(self):
        def inner_u1_integral(u0):
            m1 = self.mu1_base + self.curvature * (u0 - self.mu0) ** 2
            mass_u1 = np.sqrt(2.0 * np.pi) * self.sig1 * (
                self._norm_cdf((1.0 - m1) / self.sig1)
                - self._norm_cdf((0.0 - m1) / self.sig1)
            )
            return np.exp(-0.5 * ((u0 - self.mu0) / self.sig0) ** 2) * mass_u1

        z1, _ = quad(inner_u1_integral, 0.0, 1.0, epsabs=1e-12, epsrel=1e-12)
        z2, _ = dblquad(
            lambda u3, u2: float(np.exp(self._log_p_bimodal(u2, u3))),
            0.0,
            1.0,
            0.0,
            1.0,
            epsabs=1e-11,
            epsrel=1e-11,
        )
        return float(np.log(z1)), float(np.log(z2)), float(np.log(z1) + np.log(z2))

    def _compute_exact_marginals(self):
        # High-resolution 2D tensor-product midpoint quadrature per 2D block
        n_grid = 250
        edges = np.linspace(0.0, 1.0, n_grid + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        g0, g1 = np.meshgrid(mids, mids, indexing="ij")

        w_banana = np.exp(self._log_p_banana(g0, g1))
        w_banana /= np.sum(w_banana)
        m0 = float(np.sum(w_banana * g0))
        m1 = float(np.sum(w_banana * g1))
        s0 = float(np.sqrt(np.sum(w_banana * (g0 - m0) ** 2)))
        s1 = float(np.sqrt(np.sum(w_banana * (g1 - m1) ** 2)))

        w_bimodal = np.exp(self._log_p_bimodal(g0, g1))
        w_bimodal /= np.sum(w_bimodal)
        m2 = float(np.sum(w_bimodal * g0))
        m3 = float(np.sum(w_bimodal * g1))
        s2 = float(np.sqrt(np.sum(w_bimodal * (g0 - m2) ** 2)))
        s3 = float(np.sqrt(np.sum(w_bimodal * (g1 - m3) ** 2)))

        return np.array([m0, m1, m2, m3]), np.array([s0, s1, s2, s3])


def _compute_iteration_deltas(history):
    """Extract per-iteration delta_Z_rel and delta_alpha_rel from sampler history."""
    iters = []
    log_zs = []
    r2s = []
    mses = []
    acc_rates = []
    delta_zs = []
    delta_alphas = []

    for idx, entry in enumerate(history):
        iters.append(int(entry["iteration"]))
        log_zs.append(float(entry["log_evidence"]))
        r2s.append(float(entry["r2"]))
        mses.append(float(entry["mse"]))
        acc_rates.append(float(entry["acceptance_rate"]))
        if idx == 0:
            delta_zs.append(np.nan)
            delta_alphas.append(np.nan)
        else:
            prev = history[idx - 1]
            delta_zs.append(abs(float(entry["log_evidence"]) - float(prev["log_evidence"])))
            a_curr = np.asarray(entry["coefficients"], dtype=float)
            a_prev = np.asarray(prev["coefficients"], dtype=float)
            n_max = max(len(a_curr), len(a_prev))
            c_pad = np.zeros(n_max, dtype=float)
            p_pad = np.zeros(n_max, dtype=float)
            c_pad[: len(a_curr)] = a_curr
            p_pad[: len(a_prev)] = a_prev
            p_norm = float(np.linalg.norm(p_pad))
            diff_norm = float(np.linalg.norm(c_pad - p_pad))
            delta_alphas.append(diff_norm if p_norm == 0.0 else diff_norm / p_norm)

    return {
        "iterations": iters,
        "log_evidence": log_zs,
        "r2": r2s,
        "mse": mses,
        "acceptance_rate": acc_rates,
        "delta_Z_rel": delta_zs,
        "delta_alpha_rel": delta_alphas,
    }


def _plot_convergence_diagnostics(
    iter_metrics,
    target,
    mcmc_diags,
    evidence_results,
    samples_u,
):
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.8))
    iters = np.array(iter_metrics["iterations"])

    # Panel (a): Iterative Log-Evidence & R2 Convergence
    ax = axes[0, 0]
    ax.plot(
        iters,
        iter_metrics["log_evidence"],
        "o-",
        color="#1f77b4",
        lw=2.0,
        label=r"$\log Z^{(k)}$ (surrogate)",
    )
    ax.axhline(
        target.log_z_true,
        color="#d62728",
        ls="--",
        lw=1.8,
        label=rf"Exact $\log Z_{{\mathrm{{true}}}} = {target.log_z_true:.3f}$",
    )
    ax_r2 = ax.twinx()
    ax_r2.plot(
        iters,
        iter_metrics["r2"],
        "s--",
        color="#2ca02c",
        lw=1.6,
        alpha=0.85,
        label=r"Surrogate $R^2$",
    )
    ax_r2.set_ylabel(r"Surrogate $R^2$", color="#2ca02c")
    ax_r2.set_ylim(min(0.0, min(iter_metrics["r2"]) - 0.05), 1.03)
    ax.set_xlabel("Adaptation Iteration $k$")
    ax.set_ylabel(r"$\log Z^{(k)}$")
    ax.set_title("(a) Surrogate Evidence & $R^2$ Convergence")
    ax.grid(alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8)

    # Panel (b): Relative Step Convergence (Delta Z, Delta alpha, MSE)
    ax = axes[0, 1]
    mask = iters > 0
    ax.semilogy(
        iters[mask],
        np.maximum(np.array(iter_metrics["delta_Z_rel"])[mask], 1e-12),
        "o-",
        color="#1f77b4",
        lw=1.8,
        label=r"$|\Delta \log Z^{(k)}|$",
    )
    ax.semilogy(
        iters[mask],
        np.maximum(np.array(iter_metrics["delta_alpha_rel"])[mask], 1e-12),
        "s-",
        color="#ff7f0e",
        lw=1.8,
        label=r"$\|\Delta \alpha^{(k)}\| / \|\alpha^{(k-1)}\|$",
    )
    ax.semilogy(
        iters,
        np.maximum(np.array(iter_metrics["mse"]), 1e-12),
        "^-",
        color="#9467bd",
        lw=1.8,
        label="Surrogate MSE",
    )
    ax.set_xlabel("Adaptation Iteration $k$")
    ax.set_ylabel("Metric Value (log scale)")
    ax.set_title("(b) Adaptation Stopping Criteria & MSE Decay")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.25)

    # Panel (c): Per-Dimension MCMC Convergence (R-hat and ESS)
    ax = axes[1, 0]
    dims = np.arange(4)
    dim_labels = [r"$u_0$ (banana)", r"$u_1$ (banana)", r"$u_2$ (bimodal)", r"$u_3$ (bimodal)"]
    bars = ax.bar(dims - 0.18, mcmc_diags["r_hat"], width=0.35, color="#1f77b4", label=r"$\hat{R}$")
    ax.axhline(1.05, color="#d62728", ls="--", lw=1.4, label=r"$\hat{R}=1.05$ threshold")
    ax.set_xticks(dims)
    ax.set_xticklabels(dim_labels, fontsize=8)
    ax.set_ylabel(r"Gelman-Rubin $\hat{R}$")
    ax.set_ylim(0.95, max(1.12, float(np.max(mcmc_diags["r_hat"])) + 0.03))
    ax_ess = ax.twinx()
    ax_ess.bar(dims + 0.18, mcmc_diags["ess"], width=0.35, color="#2ca02c", alpha=0.75, label="ESS")
    ax_ess.set_ylabel("Effective Sample Size (ESS)", color="#2ca02c")
    ax.set_title("(c) Production MCMC Chain Diagnostics (6 Chains)")
    ax.grid(axis="y", alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_ess.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    for bar, val in zip(bars, mcmc_diags["r_hat"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.003,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )

    # Panel (d): Evidence Estimator Comparison & Posterior Moment Recovery
    ax = axes[1, 1]
    est_names = ["PSIS-RIS", "Trunc. RIS", "Bridge", "Surrogate"]
    est_keys = ["psis_ris", "truncated_ris", "bridge", "surrogate"]
    vals = [evidence_results[k]["log_z"] for k in est_keys]
    errs = [evidence_results[k]["se"] for k in est_keys]
    x_pos = np.arange(len(est_names))
    ax.errorbar(
        x_pos,
        vals,
        yerr=errs,
        fmt="o",
        color="#1f77b4",
        ecolor="#1f77b4",
        elinewidth=2.0,
        capsize=5,
        markersize=7,
        label=r"Estimated $\log Z \pm 1\,\mathrm{SE}$",
    )
    ax.axhline(
        target.log_z_true,
        color="#d62728",
        ls="--",
        lw=1.8,
        label=rf"Exact $\log Z_{{\mathrm{{true}}}} = {target.log_z_true:.4f}$",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(est_names, fontsize=9)
    ax.set_ylabel(r"$\log Z$")
    khat = evidence_results["psis_ris"]["pareto_k"]
    w_ess = evidence_results["psis_ris"]["ess_weights"]
    ax.set_title(
        f"(d) Evidence Convergence (PSIS $\\hat{{k}}={khat:.2f}$, $N_{{\\mathrm{{eff}},w}}={w_ess:.0f}$)"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "4D Non-Trivial Target (Banana + Correlated Bimodal): Convergence Metrics",
        fontweight="bold",
        fontsize=12,
    )
    fig.tight_layout()
    save_fig(fig, "convergence_4d", "fig_convergence_4d_diagnostics.png")
    save_fig(fig, "convergence_4d", "fig_convergence_4d_diagnostics.pdf")
    plt.close(fig)


def test_convergence_metrics_4d_nontrivial():
    """Verify iterative adaptation, MCMC chain, and evidence convergence metrics in 4D."""
    seed = 2026
    np.random.seed(seed)

    target = Composite4DTarget()
    basis = LegendreBasis(dimension=4, max_degree=6, index_type="total_degree")
    sampler = Sampler(target, basis, lmbda=1e-5)

    # 1. Iterative surrogate adaptation with convergence criteria
    tau_Z = 0.04
    tau_alpha = 0.05
    tau_R2 = 0.97
    patience_window = 2
    max_iters = 14

    history = sampler.fit_surrogate(
        num_samples=600,
        max_iters=max_iters,
        method="hmc",
        hmc_steps=6,
        step_size=0.04,
        tau_Z=tau_Z,
        tau_alpha=tau_alpha,
        tau_R2=tau_R2,
        patience_window=patience_window,
        resample_uniform=True,
        resample_fraction=0.25,
        seed=seed,
    )

    iter_metrics = _compute_iteration_deltas(history)

    # Adaptation must converge cleanly before max_iters
    assert len(history) >= 3
    assert history[-1]["iteration"] < max_iters, (
        f"Expected early convergence before max_iters={max_iters}, "
        f"got iteration={history[-1]['iteration']}"
    )

    # Surrogate R2 must improve substantially and exceed tau_R2 at convergence
    assert iter_metrics["r2"][-1] > tau_R2
    assert iter_metrics["r2"][-1] > iter_metrics["r2"][0]
    assert iter_metrics["mse"][-1] < iter_metrics["mse"][0]

    # Final patience_window steps must satisfy stopping thresholds
    for offset in range(-patience_window, 0):
        assert iter_metrics["delta_Z_rel"][offset] < tau_Z
        assert iter_metrics["delta_alpha_rel"][offset] < tau_alpha
        assert iter_metrics["r2"][offset] > tau_R2

    # 2. Production MCMC sampling across multiple chains
    chains_u, chains_y = sampler.sample_production(
        num_steps=800,
        method="hmc",
        hmc_steps=6,
        step_size=0.04,
        n_chains=6,
        burn_in=250,
        tune=True,
        return_chains=True,
        seed=seed + 100,
    )
    assert chains_u.shape == (6, 800, 4)

    mcmc_diags = mcmc_diagnostics(chains_u)
    r_hat = np.asarray(mcmc_diags["r_hat"], dtype=float)
    ess = np.asarray(mcmc_diags["ess"], dtype=float)
    iact = np.asarray(mcmc_diags["iact"], dtype=float)

    assert np.all(np.isfinite(r_hat))
    assert np.all(np.isfinite(ess))
    assert np.all(np.isfinite(iact))
    assert np.max(r_hat) < 1.08, f"R-hat too high: {r_hat}"
    assert np.min(ess) > 120.0, f"ESS too low: {ess}"
    assert np.max(iact) < 40.0, f"IACT too high: {iact}"

    # Posterior moment recovery against exact 4D reference
    samples_u = chains_u.reshape(-1, 4)
    est_means = np.mean(samples_u, axis=0)
    est_stds = np.std(samples_u, axis=0)
    mean_abs_err = np.abs(est_means - target.true_means)
    std_abs_err = np.abs(est_stds - target.true_stds)
    assert np.max(mean_abs_err) < 0.035, f"Mean error too large: {mean_abs_err}"
    assert np.max(std_abs_err) < 0.030, f"Std error too large: {std_abs_err}"

    # 3. Evidence & importance-weight convergence diagnostics
    evidence_results = {}
    for idx, est_method in enumerate(["psis_ris", "truncated_ris", "bridge", "surrogate"]):
        lz, se, diags = sampler.estimate_evidence(
            chains_u,
            chains_y,
            method=est_method,
            return_diagnostics=True,
            seed=seed + 200 + idx,
        )
        assert np.isfinite(lz)
        assert np.isfinite(se) and se >= 0.0
        evidence_results[est_method] = {
            "log_z": float(lz),
            "se": float(se),
            "bias": float(lz - target.log_z_true),
            "pareto_k": float(diags.get("pareto_k", np.nan)),
            "ess_weights": float(diags.get("ess_weights", np.nan)),
            "iact_weights": float(diags.get("iact_weights", np.nan)),
        }

    # Importance weights must be well-behaved (PSIS Pareto k < 0.7) and accurate
    assert evidence_results["psis_ris"]["pareto_k"] < 0.7
    assert evidence_results["psis_ris"]["ess_weights"] > 200.0
    for m in ("psis_ris", "truncated_ris", "bridge"):
        assert abs(evidence_results[m]["bias"]) < 0.12, (
            f"Evidence bias too large for {m}: {evidence_results[m]}"
        )

    # Save diagnostic figure and structured JSON summary
    _plot_convergence_diagnostics(
        iter_metrics=iter_metrics,
        target=target,
        mcmc_diags=mcmc_diags,
        evidence_results=evidence_results,
        samples_u=samples_u,
    )

    summary = {
        "configuration": {
            "dimension": 4,
            "seed": seed,
            "basis": "LegendreBasis",
            "max_degree": 6,
            "index_type": "total_degree",
            "num_basis": int(sampler.surrogate.J),
            "fit_num_samples": 600,
            "tau_Z": tau_Z,
            "tau_alpha": tau_alpha,
            "tau_R2": tau_R2,
            "patience_window": patience_window,
            "production_n_chains": 6,
            "production_num_steps": 800,
            "production_burn_in": 250,
        },
        "ground_truth": {
            "log_z_true": target.log_z_true,
            "log_z_banana": target.log_z_banana,
            "log_z_bimodal": target.log_z_bimodal,
            "true_means": target.true_means.tolist(),
            "true_stds": target.true_stds.tolist(),
        },
        "adaptation_convergence": {
            "converged_iteration": int(history[-1]["iteration"]),
            "total_history_entries": len(history),
            "final_r2": float(iter_metrics["r2"][-1]),
            "final_mse": float(iter_metrics["mse"][-1]),
            "final_delta_Z_rel": float(iter_metrics["delta_Z_rel"][-1]),
            "final_delta_alpha_rel": float(iter_metrics["delta_alpha_rel"][-1]),
            "history": iter_metrics,
        },
        "mcmc_convergence": {
            "r_hat": r_hat.tolist(),
            "r_hat_max": float(np.max(r_hat)),
            "ess": ess.tolist(),
            "ess_min": float(np.min(ess)),
            "ess_total": float(np.sum(ess)),
            "iact": iact.tolist(),
            "iact_max": float(np.max(iact)),
            "est_means": est_means.tolist(),
            "est_stds": est_stds.tolist(),
            "max_mean_abs_err": float(np.max(mean_abs_err)),
            "max_std_abs_err": float(np.max(std_abs_err)),
        },
        "evidence_convergence": evidence_results,
    }
    json_path = save_json_summary(
        "convergence_4d", "convergence_4d_results.json", summary
    )
    assert os.path.exists(json_path) and os.path.getsize(json_path) > 0

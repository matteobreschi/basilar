"""
High-dimensional rotated active-subspace benchmark (N in {32, 64, 128, 256}, rank r = 2).

Compares three BASILAR surrogate configurations on a non-axis-aligned nonlinear 2D ridge
plus weak separable background on U^N = [0, 1]^N:
  1. ActiveSubspaceBasis with 'probit' CLT-conditioned coordinate map
  2. ActiveSubspaceBasis with 'affine' zonotope rescaling
  3. Coordinate-aligned additive LegendreBasis (without active subspace)

Outputs:
  - tests/outputs/active_subspace/active_subspace_benchmark_results.json
  - tests/outputs/active_subspace/fig_active_subspace_benchmark.pdf
  - tests/outputs/active_subspace/fig_active_subspace_benchmark.png
"""

import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basilar.basis import LegendreBasis
from basilar.sampler import Sampler
from basilar.subspace import ActiveSubspaceBasis, discover_active_subspace
from basilar.utils import mcmc_diagnostics
from tests.plot_utils import apply_paper_style


OUTPUT_DIR = ROOT / "tests" / "outputs" / "active_subspace"
DIMS = [32, 64, 128, 256]
RANK = 2
BASE_SEED = 2026


class CountingTarget:
    """Wrapper counting exact target log-likelihood evaluations."""

    def __init__(self, fn):
        self.fn = fn
        self.n_evals = 0

    def __call__(self, u):
        self.n_evals += 1
        return float(self.fn(u))

    def reset(self):
        self.n_evals = 0


def haar_orthonormal(dim, rank, rng):
    """Draw a dense Haar-random orthonormal matrix W* in R^{dim x rank}."""
    A = rng.standard_normal((dim, rank))
    Q, R = np.linalg.qr(A, mode="reduced")
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    return Q * signs


def make_target(dim, W_star, s1=0.20, s2=0.16, bend=1.0, sigma_bg=0.60):
    """
    Non-axis-aligned nonlinear 2D ridge along W* plus weak separable background:
        L(u) = -0.5 * [ (z1/s1)^2 + ((z2 - bend*(z1^2 - 1/12))/s2)^2 ]
               - 0.5 / (dim * sigma_bg^2) * sum_d (u_d - 0.5)^2
    where z = W*^T (u - 0.5).
    """
    var_bg = dim * (sigma_bg ** 2)

    def log_like(u):
        d = np.asarray(u, dtype=float) - 0.5
        z = d @ W_star
        r1 = z[0] / s1
        r2 = (z[1] - bend * (z[0] ** 2 - 1.0 / 12.0)) / s2
        l_sub = -0.5 * (r1 * r1 + r2 * r2)
        l_bg = -0.5 * float(np.dot(d, d)) / var_bg
        return float(l_sub + l_bg)

    return log_like


def estimate_log_z_mc(dim, W_star, n_mc=400_000, batch_size=50_000, seed=99999,
                      s1=0.20, s2=0.16, bend=1.0, sigma_bg=0.60):
    """High-precision vectorized Monte Carlo reference for log Z_true and its SE."""
    rng = np.random.default_rng(seed)
    var_bg = dim * (sigma_bg ** 2)
    vals = np.empty(n_mc, dtype=float)
    pos = 0
    while pos < n_mc:
        m = min(batch_size, n_mc - pos)
        U = rng.random((m, dim))
        D = U - 0.5
        Z = D @ W_star
        r1 = Z[:, 0] / s1
        r2 = (Z[:, 1] - bend * (Z[:, 0] ** 2 - 1.0 / 12.0)) / s2
        l_sub = -0.5 * (r1 * r1 + r2 * r2)
        l_bg = -0.5 * np.einsum("ij,ij->i", D, D) / var_bg
        vals[pos:pos + m] = l_sub + l_bg
        pos += m

    log_z = float(logsumexp(vals) - np.log(n_mc))
    # Delta-method standard error: SE(log Z) = SD(w) / (sqrt(M) * mean(w))
    w = np.exp(vals - np.max(vals))
    w_mean = np.mean(w)
    w_std = np.std(w, ddof=1)
    se_log_z = float(w_std / (np.sqrt(n_mc) * w_mean))
    return log_z, se_log_z


def subspace_error(W_est, W_true):
    """Normalized Frobenius projection error ||W W^T - W* W*^T||_F / sqrt(2r)."""
    r = W_true.shape[1]
    # Efficient exact identity using singular values of W^T W*:
    # ||P - P*||_F^2 = 2r - 2 ||W^T W*||_F^2
    cross = W_est.T @ W_true
    frob_sq = max(0.0, 2.0 * r - 2.0 * float(np.sum(cross * cross)))
    return float(np.sqrt(frob_sq) / np.sqrt(2.0 * r))


def run_config(dim, W_star, log_like, log_z_true, method_key, seed):
    """Run one surrogate configuration at dimension N and return metrics dict."""
    rng = np.random.default_rng(seed)
    counter = CountingTarget(log_like)
    t0 = time.perf_counter()

    sub_err = None
    if method_key in ("probit", "affine"):
        # Gradient-free finite-difference active-subspace probing (honestly counted)
        U_probe = rng.uniform(0.05, 0.95, size=(20, dim))
        sub_info = discover_active_subspace(
            U_probe,
            rank=RANK,
            method="fd_grad",
            func=counter,
            n_grad_probes=16,
            fd_eps=1e-5,
        )
        W_est = sub_info["W1"]
        sub_err = subspace_error(W_est, W_star)
        basis = ActiveSubspaceBasis(
            dimension=dim,
            projection_matrix=W_est,
            max_degree=4,
            sub_index_type="total_degree",
            coord_map=method_key,
            additive_residual=False,
        )
        lmbda = 1e-4
        num_samples = 320
        max_iters = 10
        hmc_steps_fit = 5
        step_size_init = 0.06 / (dim ** 0.25)
        expansion_strategy = "degree"
        expansion_patience = 25
    elif method_key == "additive":
        basis = LegendreBasis(dimension=dim, max_degree=2, index_type="additive")
        lmbda = 1e-3
        num_samples = 320
        max_iters = 8
        hmc_steps_fit = 5
        step_size_init = 0.06 / (dim ** 0.25)
        expansion_strategy = "degree"
        expansion_patience = 99
    else:
        raise ValueError(f"Unknown method_key: {method_key}")

    sampler = Sampler(counter, basis, lmbda=lmbda, seed=seed)
    hist = sampler.fit_surrogate(
        num_samples=num_samples,
        max_iters=max_iters,
        method="hmc",
        hmc_steps=hmc_steps_fit,
        step_size=step_size_init,
        adapt_subspace=False,
        expansion_strategy=expansion_strategy,
        expansion_patience=expansion_patience,
        tau_R2=0.97,
    )
    chains, y_chains = sampler.sample_production(
        num_steps=350,
        method="hmc",
        hmc_steps=6,
        step_size=sampler.tuned_step_size,
        n_chains=6,
        burn_in=150,
        tune=True,
        return_chains=True,
    )
    n_evals_total = counter.n_evals

    log_z_psis, err_psis, diag_psis = sampler.estimate_evidence(
        chains, y_chains, method="psis_ris", return_diagnostics=True
    )
    log_z_surr, _, _ = sampler.estimate_evidence(
        chains, y_chains, method="surrogate", return_diagnostics=True
    )
    runtime_s = time.perf_counter() - t0

    cd = mcmc_diagnostics(chains)
    min_ess = float(np.min(cd["ess"])) if "ess" in cd else float("nan")
    max_rhat = float(np.max(cd["r_hat"])) if "r_hat" in cd else float("nan")

    # HMC acceptance rate across production chains
    acc_rate = float(getattr(sampler, "last_acceptance_rate", np.nan))
    if not np.isfinite(acc_rate):
        # Estimate from consecutive unique positions in chains
        diffs = np.linalg.norm(np.diff(chains, axis=1), axis=-1)
        acc_rate = float(np.mean(diffs > 0.0))

    pareto_k = float(diag_psis.get("pareto_k", np.nan)) if isinstance(diag_psis, dict) else float("nan")
    final_r2 = float(hist[-1]["r2"]) if hist else float("nan")

    return {
        "dimension": int(dim),
        "method": method_key,
        "subspace_error": sub_err,
        "final_r2": final_r2,
        "num_basis": int(len(basis.multi_indices)),
        "log_z_surrogate": float(log_z_surr),
        "abs_err_surrogate": float(abs(log_z_surr - log_z_true)),
        "log_z_psis_ris": float(log_z_psis),
        "log_z_psis_err": float(err_psis),
        "log_z_mc_err": float(diag_psis.get("log_z_mc_err", err_psis)) if isinstance(diag_psis, dict) else float("nan"),
        "log_z_surrogate_err": float(diag_psis.get("log_z_surrogate_err", 0.0)) if isinstance(diag_psis, dict) else float("nan"),
        "abs_err_psis_ris": float(abs(log_z_psis - log_z_true)),
        "pareto_k": pareto_k,
        "hmc_acceptance_rate": acc_rate,
        "min_ess": min_ess,
        "max_r_hat": max_rhat,
        "n_evals_total": int(n_evals_total),
        "wall_time_s": float(runtime_s),
    }


def make_figure(records, out_pdf, out_png):
    apply_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4))

    styles = {
        "probit": ("#0072B2", "o-", "Active Subspace (Probit)"),
        "affine": ("#D55E00", "s--", "Active Subspace (Affine)"),
        "additive": ("#009E73", "^-.", "Additive Legendre (No AS)"),
    }

    # Panel 1: Subspace recovery error vs N
    ax = axes[0]
    for mkey in ("probit", "affine"):
        sub = [r for r in records if r["method"] == mkey]
        ds = [r["dimension"] for r in sub]
        es = [r["subspace_error"] for r in sub]
        col, fmt, lbl = styles[mkey]
        ax.plot(ds, es, fmt, color=col, lw=2.0, ms=6.0, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(7e-4, 4e-3)
    ax.set_yticks([1e-3, 2e-3, 3e-3])
    ax.set_yticklabels([r"$10^{-3}$", r"$2\times10^{-3}$", r"$3\times10^{-3}$"])
    ax.set_xticks(DIMS)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel(r"Dimension $N$")
    ax.set_ylabel(r"$\|\mathbf{W}\mathbf{W}^\top - \mathbf{W}^*(\mathbf{W}^*)^\top\|_F / \sqrt{2r}$")
    ax.legend(loc="best", fontsize=8.0, frameon=True, framealpha=0.9)
    ax.grid(True, which="both", alpha=0.25)

    # Panel 2: Absolute log-evidence error (PSIS-RIS) vs N
    ax = axes[1]
    jitter = {"probit": 0.94, "affine": 1.00, "additive": 1.06}
    for mkey in ("probit", "affine", "additive"):
        sub = [r for r in records if r["method"] == mkey]
        ds = np.array([r["dimension"] for r in sub], dtype=float) * jitter[mkey]
        errs_abs = np.maximum(np.array([r["abs_err_psis_ris"] for r in sub], dtype=float), 1e-4)
        ses = np.array([r["log_z_psis_err"] for r in sub], dtype=float)
        yerr_lo = np.minimum(ses, 0.85 * errs_abs)
        col, fmt, lbl = styles[mkey]
        ax.errorbar(
            ds, errs_abs, yerr=[yerr_lo, ses], fmt=fmt, color=col,
            lw=2.0, ms=6.0, capsize=3.5, elinewidth=1.3, label=lbl,
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(DIMS)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel(r"Dimension $N$")
    ax.set_ylabel(r"$|\log \hat{Z}_{\mathrm{PSIS}} - \log Z_{\mathrm{true}}|$")
    ax.legend(loc="best", fontsize=8.0, frameon=True, framealpha=0.9)
    ax.grid(True, which="both", alpha=0.25)

    # Panel 3: Minimum ESS vs N
    ax = axes[2]
    for mkey in ("probit", "affine", "additive"):
        sub = [r for r in records if r["method"] == mkey]
        ds = [r["dimension"] for r in sub]
        ess = [r["min_ess"] for r in sub]
        col, fmt, lbl = styles[mkey]
        ax.plot(ds, ess, fmt, color=col, lw=2.0, ms=6.0, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(DIMS)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel(r"Dimension $N$")
    ax.set_ylabel(r"Minimum ESS")
    ax.legend(loc="best", fontsize=8.0, frameon=True, framealpha=0.9)
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ground_truth = {}
    records = []

    print("Running High-Dimensional Active-Subspace Benchmark (rank r=2)...")
    for dim in DIMS:
        rng_w = np.random.default_rng(BASE_SEED + dim)
        W_star = haar_orthonormal(dim, RANK, rng_w)
        log_like = make_target(dim, W_star)
        log_z_true, log_z_se = estimate_log_z_mc(dim, W_star, seed=99999 + dim)
        ground_truth[str(dim)] = {
            "log_z_true": log_z_true,
            "log_z_se": log_z_se,
            "n_mc": 400_000,
        }
        print(f"\n[N={dim}] Reference log Z_true = {log_z_true:.5f} +/- {log_z_se:.5f}")

        for mkey in ("probit", "affine", "additive"):
            rec = run_config(dim, W_star, log_like, log_z_true, mkey, seed=BASE_SEED + 10 * dim)
            records.append(rec)
            se_str = f"{rec['subspace_error']:.4f}" if rec["subspace_error"] is not None else "N/A"
            print(
                f"  {mkey:8s} | sub_err={se_str:>7s} | R2={rec['final_r2']:.3f} | "
                f"|err_PSIS|={rec['abs_err_psis_ris']:.4f} +/- {rec['log_z_psis_err']:.4f} "
                f"(k={rec['pareto_k']:.2f}) | acc={rec['hmc_acceptance_rate']:.2f} | "
                f"minESS={rec['min_ess']:.1f} | evals={rec['n_evals_total']} | t={rec['wall_time_s']:.2f}s"
            )

    results = {
        "benchmark": "Active-Subspace Rotated Nonlinear 2D Ridge + Weak Additive Background",
        "dimensions": DIMS,
        "rank": RANK,
        "seed": BASE_SEED,
        "target_params": {"s1": 0.20, "s2": 0.16, "bend": 1.0, "sigma_bg": 0.60},
        "ground_truth": ground_truth,
        "records": records,
    }
    json_path = OUTPUT_DIR / "active_subspace_benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    pdf_path = OUTPUT_DIR / "fig_active_subspace_benchmark.pdf"
    png_path = OUTPUT_DIR / "fig_active_subspace_benchmark.png"
    make_figure(records, pdf_path, png_path)
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved PDF:  {pdf_path}")
    print(f"Saved PNG:  {png_path}")


if __name__ == "__main__":
    main()

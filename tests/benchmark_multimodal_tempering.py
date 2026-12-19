"""
Synthetic benchmark validating annealed tempering and Differential-Evolution (DE-MC)
global mode-jumping in `Sampler.fit_surrogate` on a deeply separated 4D 3-mode
asymmetric Gaussian mixture with exact analytical log Z_true.

Outputs:
  - tests/outputs/multimodal_tempering/multimodal_tempering_results.json
  - tests/outputs/multimodal_tempering/fig_multimodal_tempering.pdf
  - tests/outputs/multimodal_tempering/fig_multimodal_tempering.png
"""

import json
import math
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf, logsumexp
from scipy.stats import truncnorm, wasserstein_distance

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basilar.basis import LegendreBasis
from basilar.sampler import Sampler
from basilar.utils import mcmc_diagnostics
from tests.plot_utils import apply_paper_style


OUTPUT_DIR = ROOT / "tests" / "outputs" / "multimodal_tempering"
DIM = 4
SIGMA = 0.085
CENTERS = np.array([
    [0.22, 0.22, 0.22, 0.22],
    [0.78, 0.78, 0.24, 0.76],
    [0.24, 0.76, 0.78, 0.78],
], dtype=float)
RAW_WEIGHTS = np.array([0.50, 0.30, 0.20], dtype=float)
SEED = 42


class CountingTarget:
    def __init__(self, fn):
        self.fn = fn
        self.count = 0

    def __call__(self, u):
        self.count += 1
        return float(self.fn(u))


def _box_normal_logz(center, sigma):
    """Exact log int_{[0,1]^d} exp(-0.5 * sum((u_i - c_i)/sigma)^2) du."""
    a = (0.0 - center) / (sigma * math.sqrt(2.0))
    b = (1.0 - center) / (sigma * math.sqrt(2.0))
    return float(np.sum(np.log(sigma * math.sqrt(0.5 * math.pi) * (erf(b) - erf(a)))))


def compute_ground_truth():
    log_z_modes = np.array([_box_normal_logz(c, SIGMA) for c in CENTERS], dtype=float)
    log_w_raw = np.log(RAW_WEIGHTS)
    log_z_terms = log_w_raw + log_z_modes
    log_z_true = float(logsumexp(log_z_terms))
    true_weights = np.exp(log_z_terms - log_z_true)
    # Pairwise minimum Euclidean distance in units of sigma
    dists = []
    for i in range(len(CENTERS)):
        for j in range(i + 1, len(CENTERS)):
            dists.append(float(np.linalg.norm(CENTERS[i] - CENTERS[j]) / SIGMA))
    return log_z_true, true_weights, min(dists)


def sample_reference(n_draws=20000, seed=99999, true_weights=None):
    rng = np.random.default_rng(seed)
    comp = rng.choice(len(CENTERS), size=n_draws, p=true_weights)
    ref = np.empty((n_draws, DIM), dtype=float)
    for k in range(len(CENTERS)):
        mask = comp == k
        n_k = int(np.sum(mask))
        if n_k == 0:
            continue
        for d in range(DIM):
            a = (0.0 - CENTERS[k, d]) / SIGMA
            b = (1.0 - CENTERS[k, d]) / SIGMA
            ref[mask, d] = truncnorm.rvs(
                a, b, loc=CENTERS[k, d], scale=SIGMA, size=n_k, random_state=rng
            )
    return ref


def make_log_like():
    log_w = np.log(RAW_WEIGHTS)
    inv_2s2 = 0.5 / (SIGMA ** 2)

    def ll(u):
        u = np.asarray(u, dtype=float)
        diff = CENTERS - u[np.newaxis, :]
        lp = log_w - inv_2s2 * np.sum(diff * diff, axis=1)
        return float(logsumexp(lp))

    return ll


def assign_modes(samples):
    """Assign each sample to the nearest mixture center."""
    dists = np.linalg.norm(samples[:, np.newaxis, :] - CENTERS[np.newaxis, :, :], axis=-1)
    return np.argmin(dists, axis=1)


def run_config(label, initial_beta, tempering_iters, de_jump_prob, prod_de_jump_prob, log_like, log_z_true, true_weights, ref_samples):
    counter = CountingTarget(log_like)
    basis = LegendreBasis(dimension=DIM, max_degree=4, index_type="hyperbolic_cross")
    sampler = Sampler(counter, basis, lmbda=1e-2, seed=SEED)

    t0 = time.perf_counter()
    hist = sampler.fit_surrogate(
        num_samples=320,
        max_iters=18,
        method="hmc",
        hmc_steps=6,
        step_size=0.03,
        tau_Z=1e-3,
        tau_alpha=1e-3,
        tau_R2=0.98,
        patience_window=3,
        initial_beta=initial_beta,
        tempering_iters=tempering_iters,
        de_jump_prob=de_jump_prob,
    )
    n_evals_fit = counter.count
    t_fit = time.perf_counter() - t0

    t1 = time.perf_counter()
    chains, y_chains = sampler.sample_production(
        num_steps=80,
        method="hmc",
        hmc_steps=6,
        step_size=sampler.tuned_step_size,
        n_chains=60,
        burn_in=150,
        tune=True,
        return_chains=True,
        de_jump_prob=prod_de_jump_prob,
    )
    n_evals_prod = counter.count - n_evals_fit
    t_prod = time.perf_counter() - t1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        lz_psis, se_psis, d_psis = sampler.estimate_evidence(
            chains, y_chains, method="psis_ris", return_diagnostics=True
        )
        lz_tris, se_tris, d_tris = sampler.estimate_evidence(
            chains, y_chains, method="truncated_ris", hpd_fraction=0.80, return_diagnostics=True
        )
        n_before_br = counter.count
        lz_br, se_br, d_br = sampler.estimate_evidence(
            chains, y_chains, method="bridge", n_bridge_samples=800, seed=SEED, return_diagnostics=True
        )
        n_evals_br = counter.count - n_before_br

    flat = chains.reshape(-1, DIM)
    labels = assign_modes(flat)
    emp_weights = np.array([float(np.mean(labels == k)) for k in range(len(CENTERS))])
    modes_found = int(np.sum(emp_weights >= 0.02))
    weight_l1 = float(np.sum(np.abs(emp_weights - true_weights)))
    w1_dims = [float(wasserstein_distance(flat[:, d], ref_samples[:, d])) for d in range(DIM)]
    cd = mcmc_diagnostics(chains)

    out = {
        "label": label,
        "config": {
            "initial_beta": float(initial_beta),
            "tempering_iters": int(tempering_iters),
            "de_jump_prob": float(de_jump_prob),
            "prod_de_jump_prob": prod_de_jump_prob,
            "effective_prod_de_jump_prob": float(getattr(sampler, "last_prod_de_jump_prob", 0.0)),
        },
        "multimodality_info": getattr(sampler, "last_multimodality_info", None),
        "n_iters": int(len(hist) - 1),
        "n_de_jumps": int(sum(1 for h in hist[1:] if h.get("de_jump", False))),
        "n_evals_fit": int(n_evals_fit),
        "n_evals_prod": int(n_evals_prod),
        "n_evals_bridge": int(n_evals_br),
        "n_evals_total": int(counter.count),
        "t_fit_s": float(t_fit),
        "t_prod_s": float(t_prod),
        "wall_time_s": float(t_fit + t_prod),
        "final_r2": float(hist[-1]["r2"]),
        "max_r_hat": float(np.max(cd["r_hat"])),
        "min_ess": float(np.min(cd["ess"])),
        "modes_discovered": modes_found,
        "empirical_weights": emp_weights.tolist(),
        "weight_l1_error": weight_l1,
        "mean_wasserstein_1d": float(np.mean(w1_dims)),
        "wasserstein_1d_per_dim": w1_dims,
        "psis_ris": {
            "log_z": float(lz_psis),
            "log_z_err": float(se_psis),
            "log_z_mc_err": float(d_psis.get("log_z_mc_err", se_psis)),
            "log_z_surrogate_err": float(d_psis.get("log_z_surrogate_err", 0.0)),
            "abs_bias": float(abs(lz_psis - log_z_true)),
            "pareto_k": float(d_psis.get("pareto_k", np.nan)),
        },
        "truncated_ris": {
            "log_z": float(lz_tris),
            "log_z_err": float(se_tris),
            "abs_bias": float(abs(lz_tris - log_z_true)),
            "pareto_k": float(d_tris.get("pareto_k", np.nan)),
        },
        "bridge": {
            "log_z": float(lz_br),
            "log_z_err": float(se_br),
            "abs_bias": float(abs(lz_br - log_z_true)),
        },
    }
    print(
        f"  {label:22s} | modes={modes_found}/3 | w={np.round(emp_weights, 3)} "
        f"(L1={weight_l1:.3f}) | W1={np.mean(w1_dims):.4f} | "
        f"|dZ_PSIS|={abs(lz_psis - log_z_true):.4f}+/-{se_psis:.4f} | "
        f"evals={counter.count} | t={t_fit + t_prod:.1f}s"
    )
    return out, flat


def make_figure(results, samples_map, log_z_true, true_weights, out_pdf, out_png):
    apply_paper_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.4))

    # Panel 1: 2D marginal projection (u_0, u_1) comparing Baseline vs Tempering+DE-MC
    base_s = samples_map["Baseline"]
    demc_s = samples_map["Tempering + DE-MC"]
    ax1.scatter(base_s[::4, 0], base_s[::4, 1], s=7, alpha=0.22, color="#D55E00", label="Baseline")
    ax1.scatter(demc_s[::4, 0], demc_s[::4, 1], s=7, alpha=0.22, color="#0072B2", label="Tempering + DE-MC")
    theta_c = np.linspace(0.0, 2.0 * np.pi, 100)
    for k, c in enumerate(CENTERS):
        ax1.plot(c[0] + 2.5 * SIGMA * np.cos(theta_c), c[1] + 2.5 * SIGMA * np.sin(theta_c), "k--", lw=1.1)
        ax1.text(c[0], c[1] + 3.2 * SIGMA, f"M{k+1} ({true_weights[k]:.2f})", ha="center", va="bottom", fontsize=7.8, color="#111827")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel(r"$u_1$")
    ax1.set_ylabel(r"$u_2$")
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.92, markerscale=2.0)
    ax1.grid(True, alpha=0.22)

    # Panel 2: Mode-weight recovery bar chart
    x = np.arange(len(CENTERS))
    w = 0.20
    ax2.bar(x - 1.5 * w, true_weights, width=w, color="#111827", alpha=0.85, label="Exact")
    bar_styles = [
        ("Baseline", "#D55E00", -0.5 * w),
        ("Tempering", "#E69F00", 0.5 * w),
        ("Tempering + DE-MC", "#0072B2", 1.5 * w),
    ]
    for lbl, col, offset in bar_styles:
        ax2.bar(x + offset, results[lbl]["empirical_weights"], width=w, color=col, alpha=0.88, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Mode {k+1}" for k in range(len(CENTERS))])
    ax2.set_ylabel("Mode Probability Mass")
    ax2.set_ylim(0.0, max(true_weights) * 1.32)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)
    ax2.grid(True, axis="y", alpha=0.22)

    # Panel 3: Log-evidence accuracy vs exact log Z_true (PSIS-RIS)
    order = ["Baseline", "Tempering", "Tempering + DE-MC"]
    cols = ["#D55E00", "#E69F00", "#0072B2"]
    xc = np.arange(len(order))
    for i, (lbl, col) in enumerate(zip(order, cols)):
        rp = results[lbl]["psis_ris"]
        ax3.errorbar(
            i, rp["log_z"], yerr=rp["log_z_err"], fmt="o", color=col,
            ms=7.8, capsize=4.5, lw=2.0,
            label="PSIS-RIS" if i == 2 else None,
        )
    ax3.axhline(log_z_true, color="#111827", ls="--", lw=1.4, label=rf"Exact $\log Z_{{\mathrm{{true}}}} = {log_z_true:.3f}$")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(["Baseline", "Tempering", "Tempering\n+ DE-MC"], fontsize=8.5)
    ax3.set_xlim(-0.45, 2.45)
    ax3.set_ylabel(r"Estimated $\log \hat{Z}_{\mathrm{PSIS}}$")
    ax3.legend(loc="best", fontsize=8.0, frameon=True, framealpha=0.92)
    ax3.grid(True, axis="y", alpha=0.22)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_z_true, true_weights, min_sep = compute_ground_truth()
    ref_samples = sample_reference(n_draws=20000, seed=99999, true_weights=true_weights)
    log_like = make_log_like()
    print(f"Multimodal 4D 3-mode target: log Z_true = {log_z_true:.5f}, true_weights = {np.round(true_weights, 4)}, min_sep = {min_sep:.1f} sigma")

    configs = [
        ("Baseline", 1.0, 0, 0.0, 0.0),
        ("Tempering", 0.05, 6, 0.0, 0.0),
        ("Tempering + DE-MC", 0.05, 6, 0.35, "auto"),
    ]
    results = {}
    samples_map = {}
    for lbl, b0, t_it, p_de, prod_de in configs:
        res, flat = run_config(lbl, b0, t_it, p_de, prod_de, log_like, log_z_true, true_weights, ref_samples)
        results[lbl] = res
        samples_map[lbl] = flat

    payload = {
        "benchmark": "4D 3-Mode Asymmetric Gaussian Mixture (Annealed Tempering + DE-MC Ablation)",
        "dimension": DIM,
        "sigma": SIGMA,
        "min_mode_separation_sigma": min_sep,
        "centers": CENTERS.tolist(),
        "true_weights": true_weights.tolist(),
        "log_z_true": log_z_true,
        "seed": SEED,
        "results": results,
    }
    json_path = OUTPUT_DIR / "multimodal_tempering_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    pdf_path = OUTPUT_DIR / "fig_multimodal_tempering.pdf"
    png_path = OUTPUT_DIR / "fig_multimodal_tempering.png"
    make_figure(results, samples_map, log_z_true, true_weights, pdf_path, png_path)
    print(f"Saved JSON: {json_path}")
    print(f"Saved PDF:  {pdf_path}")
    print(f"Saved PNG:  {png_path}")


if __name__ == "__main__":
    main()

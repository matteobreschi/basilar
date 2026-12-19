"""
Synthetic micro-benchmark covering:
  Part A: Owen-scrambled Sobol QMC SE calibration across 20 independent seeds
          on a non-factorizable 8D coupled Legendre surrogate (laplace_mc) and
          a 64D probit-mapped ActiveSubspaceBasis (tilted QMC), plus exact
          total-SE propagation inside `Sampler.estimate_evidence`.
  Part B: Wall-clock speedup and bit-for-bit parity of `vectorized=True`
          serial batch evaluation vs. serial scalar and local multiprocessing
          on a fast analytic 16D coupled Gaussian likelihood.

Outputs:
  - tests/outputs/qmc_vectorized/qmc_vectorized_results.json
  - tests/outputs/qmc_vectorized/fig_qmc_and_vectorized.pdf
  - tests/outputs/qmc_vectorized/fig_qmc_and_vectorized.png
"""

import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basilar.basis import LegendreBasis
from basilar.parallel import get_physical_cpu_count
from basilar.sampler import Sampler
from basilar.subspace import ActiveSubspaceBasis
from basilar.surrogate import Surrogate
from tests.plot_utils import apply_paper_style


OUTPUT_DIR = ROOT / "tests" / "outputs" / "qmc_vectorized"

# Module-level picklable fast analytic 16D coupled Gaussian target
_N_VEC = 16
_RHO = 0.45
_SIGMA = 0.22
_COV_16 = (_SIGMA ** 2) * (_RHO ** np.abs(np.subtract.outer(np.arange(_N_VEC), np.arange(_N_VEC))))
_INV_COV_16 = np.linalg.inv(_COV_16)
_LOG_NORM_16 = -0.5 * (_N_VEC * math.log(2.0 * math.pi) + float(np.linalg.slogdet(_COV_16)[1]))


def _fast_coupled_gaussian_scalar(theta):
    d = np.asarray(theta, dtype=float) - 0.5
    return float(_LOG_NORM_16 - 0.5 * float(d @ _INV_COV_16 @ d))


def _fast_coupled_gaussian_vectorized(theta):
    arr = np.asarray(theta, dtype=float)
    d = arr - 0.5
    if d.ndim == 1:
        return float(_LOG_NORM_16 - 0.5 * float(d @ _INV_COV_16 @ d))
    return _LOG_NORM_16 - 0.5 * np.einsum("mi,ij,mj->m", d, _INV_COV_16, d)


def run_part_a_qmc_calibration():
    print("\n[Part A] Owen-scrambled QMC SE calibration (20 seeds)...")
    n_seeds = 20
    n_reps = 8

    # A1: Non-factorizable 8D coupled Legendre surrogate with laplace_mc
    b8 = LegendreBasis(dimension=8, max_degree=2, index_type="total_degree")
    s8 = Surrogate(b8)
    rng8 = np.random.default_rng(1234)
    s8.alpha = rng8.normal(0.0, 0.20, size=len(b8.multi_indices))
    s8.alpha[0] = -3.0

    vals_8, ses_8 = [], []
    for s in range(n_seeds):
        lz, se = s8.compute_log_evidence(
            method="laplace_mc", n_mc=4096, return_err=True,
            n_qmc_replicates=n_reps, qmc_seed=100 + s * 100,
        )
        vals_8.append(lz)
        ses_8.append(se)
    vals_8 = np.asarray(vals_8)
    ses_8 = np.asarray(ses_8)
    emp_8 = float(np.std(vals_8, ddof=1))
    pred_8 = float(np.mean(ses_8))
    ratio_8 = pred_8 / emp_8 if emp_8 > 0 else float("nan")
    print(f"  8D Legendre (laplace_mc): emp_std={emp_8:.5f}, mean_pred_se={pred_8:.5f}, ratio={ratio_8:.2f}")

    # A2: 64D probit-mapped ActiveSubspaceBasis with tilted QMC
    rng64 = np.random.default_rng(5678)
    A = rng64.standard_normal((64, 2))
    Q, _ = np.linalg.qr(A, mode="reduced")
    b64 = ActiveSubspaceBasis(
        dimension=64, projection_matrix=Q, max_degree=3,
        sub_index_type="total_degree", coord_map="probit", additive_residual=False,
    )
    s64 = Surrogate(b64)
    s64.alpha = rng64.normal(0.0, 0.22, size=len(b64.multi_indices))
    s64.alpha[0] = -2.0

    vals_64, ses_64 = [], []
    for s in range(n_seeds):
        lz, se = s64.compute_log_evidence(
            method="auto", n_mc=4096, return_err=True,
            n_qmc_replicates=n_reps, qmc_seed=5000 + s * 100,
        )
        vals_64.append(lz)
        ses_64.append(se)
    vals_64 = np.asarray(vals_64)
    ses_64 = np.asarray(ses_64)
    emp_64 = float(np.std(vals_64, ddof=1))
    pred_64 = float(np.mean(ses_64))
    ratio_64 = pred_64 / emp_64 if emp_64 > 0 else float("nan")
    print(f"  64D ActiveSubspace (tilted QMC): emp_std={emp_64:.5f}, mean_pred_se={pred_64:.5f}, ratio={ratio_64:.2f}")

    # A3: Verify total SE when target == surrogate (se_mc -> 0, so se_total == se_qmc)
    def exact_surr_ll(u):
        return float(s8.evaluate(u))

    sampler_eq = Sampler(exact_surr_ll, b8, seed=42)
    sampler_eq.surrogate = s8
    u_test = rng8.random((4, 80, 8))
    y_test = np.array([[exact_surr_ll(u_test[c, t]) for t in range(80)] for c in range(4)])
    _, total_err, diag_eq = sampler_eq.estimate_evidence(
        u_test, y_test, method="psis_ris", surrogate_method="laplace_mc",
        return_diagnostics=True, n_qmc_replicates=n_reps, qmc_seed=100,
    )
    print(
        f"  Exact-match check (L == L_tilde): mc_err={diag_eq['log_z_mc_err']:.2e}, "
        f"qmc_err={diag_eq['log_z_surrogate_err']:.5f}, total_err={total_err:.5f}"
    )

    return {
        "n_seeds": n_seeds,
        "n_qmc_replicates": n_reps,
        "legendre_8d_laplace_mc": {
            "log_z_values": vals_8.tolist(),
            "pred_ses": ses_8.tolist(),
            "empirical_std": emp_8,
            "mean_pred_se": pred_8,
            "calibration_ratio": ratio_8,
        },
        "active_subspace_64d_tilted_qmc": {
            "log_z_values": vals_64.tolist(),
            "pred_ses": ses_64.tolist(),
            "empirical_std": emp_64,
            "mean_pred_se": pred_64,
            "calibration_ratio": ratio_64,
        },
        "exact_match_propagation": {
            "log_z_mc_err": float(diag_eq["log_z_mc_err"]),
            "log_z_surrogate_err": float(diag_eq["log_z_surrogate_err"]),
            "log_z_total_err": float(total_err),
        },
    }


def run_part_b_vectorized_speedup():
    print("\n[Part B] Fast analytic 16D coupled Gaussian speedup benchmark...")
    # Calibrate single scalar evaluation time
    u_cal = np.full(_N_VEC, 0.5)
    t_c0 = time.perf_counter()
    for _ in range(5000):
        _fast_coupled_gaussian_scalar(u_cal)
    eval_us = (time.perf_counter() - t_c0) / 5000.0 * 1e6
    print(f"  Calibrated scalar eval time: {eval_us:.2f} us/eval")

    phys = get_physical_cpu_count()
    n_mp = min(6, max(2, phys))

    # Direct batch evaluation benchmark (exact isolated vectorization speedup)
    rng_b = np.random.default_rng(42)
    U_batch = rng_b.random((2000, _N_VEC))
    b_sc = LegendreBasis(dimension=_N_VEC, max_degree=2, index_type="additive")
    b_vc = LegendreBasis(dimension=_N_VEC, max_degree=2, index_type="additive")
    s_sc = Sampler(_fast_coupled_gaussian_scalar, b_sc, seed=42, vectorized=False)
    s_vc = Sampler(_fast_coupled_gaussian_vectorized, b_vc, seed=42, vectorized=True)

    t0 = time.perf_counter()
    for _ in range(10):
        y_sc_b = s_sc._evaluate_target_batch(U_batch, n_jobs=1)
    t_batch_scalar = (time.perf_counter() - t0) / 10.0

    t0 = time.perf_counter()
    for _ in range(10):
        y_vc_b = s_vc._evaluate_target_batch(U_batch, n_jobs=1)
    t_batch_vec = (time.perf_counter() - t0) / 10.0
    batch_speedup = t_batch_scalar / t_batch_vec
    max_batch_diff = float(np.max(np.abs(y_sc_b - y_vc_b)))
    print(f"  Isolated batch (M=2000): scalar={t_batch_scalar*1e3:.2f}ms, vec={t_batch_vec*1e3:.2f}ms, speedup={batch_speedup:.1f}x, max_diff={max_batch_diff:.1e}")

    modes = [
        ("Serial Scalar", False, 1),
        (f"Multiprocessing (p={n_mp})", False, n_mp),
        ("Serial Vectorized", True, 1),
    ]
    results = {}
    ref_log_z = None
    for name, is_vec, nj in modes:
        fn = _fast_coupled_gaussian_vectorized if is_vec else _fast_coupled_gaussian_scalar
        basis = LegendreBasis(dimension=_N_VEC, max_degree=2, index_type="additive")
        sampler = Sampler(fn, basis, lmbda=1e-4, seed=42, vectorized=is_vec)

        t0 = time.perf_counter()
        if nj > 1:
            with sampler.parallel_pool(nj) as pool:
                sampler.fit_surrogate(
                    num_samples=256, max_iters=6, method="hmc", hmc_steps=4,
                    step_size=0.05, tau_Z=1e-4, tau_alpha=1e-4, tau_R2=0.99,
                    patience_window=3, pool=pool,
                )
                t_fit = time.perf_counter() - t0
                t1 = time.perf_counter()
                chains, y_ch = sampler.sample_production(
                    num_steps=300, method="hmc", hmc_steps=4,
                    step_size=sampler.tuned_step_size, n_chains=6,
                    burn_in=100, tune=True, return_chains=True, pool=pool,
                )
                t_prod = time.perf_counter() - t1
        else:
            sampler.fit_surrogate(
                num_samples=256, max_iters=6, method="hmc", hmc_steps=4,
                step_size=0.05, tau_Z=1e-4, tau_alpha=1e-4, tau_R2=0.99,
                patience_window=3,
            )
            t_fit = time.perf_counter() - t0
            t1 = time.perf_counter()
            chains, y_ch = sampler.sample_production(
                num_steps=300, method="hmc", hmc_steps=4,
                step_size=sampler.tuned_step_size, n_chains=6,
                burn_in=100, tune=True, return_chains=True,
            )
            t_prod = time.perf_counter() - t1

        t2 = time.perf_counter()
        lz, lze = sampler.estimate_evidence(chains, y_ch, method="psis_ris")
        t_ev = time.perf_counter() - t2
        t_tot = t_fit + t_prod + t_ev
        if ref_log_z is None:
            ref_log_z = lz
        diff_lz = float(abs(lz - ref_log_z))
        results[name] = {
            "vectorized": is_vec,
            "n_jobs": nj,
            "t_fit_s": float(t_fit),
            "t_prod_s": float(t_prod),
            "t_ev_s": float(t_ev),
            "t_total_s": float(t_tot),
            "log_z_psis_ris": float(lz),
            "log_z_err": float(lze),
            "abs_diff_vs_serial_scalar": diff_lz,
        }
        print(f"  {name:24s} | fit={t_fit:.3f}s | prod={t_prod:.3f}s | total={t_tot:.3f}s | |dZ|={diff_lz:.1e}")

    t_ref_fit = results["Serial Scalar"]["t_fit_s"]
    t_ref_tot = results["Serial Scalar"]["t_total_s"]
    for name, r in results.items():
        r["speedup_fit"] = t_ref_fit / r["t_fit_s"]
        r["speedup_total"] = t_ref_tot / r["t_total_s"]

    return {
        "dimension": _N_VEC,
        "calibrated_scalar_eval_us": eval_us,
        "isolated_batch_m2000": {
            "t_scalar_ms": float(t_batch_scalar * 1e3),
            "t_vectorized_ms": float(t_batch_vec * 1e3),
            "speedup": float(batch_speedup),
            "max_abs_diff": max_batch_diff,
        },
        "end_to_end": results,
    }


def make_figure(part_a, part_b, out_pdf, out_png):
    apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Left panel: QMC SE calibration (Empirical SD vs Mean Predicted SE)
    labels = ["8D Legendre\n(laplace_mc)", "64D Active Subspace\n(tilted QMC)"]
    emp = [
        part_a["legendre_8d_laplace_mc"]["empirical_std"],
        part_a["active_subspace_64d_tilted_qmc"]["empirical_std"],
    ]
    pred = [
        part_a["legendre_8d_laplace_mc"]["mean_pred_se"],
        part_a["active_subspace_64d_tilted_qmc"]["mean_pred_se"],
    ]
    x = np.arange(len(labels))
    w = 0.34
    ax1.bar(x - w / 2, emp, width=w, color="#0072B2", alpha=0.88, label=r"Empirical $\mathrm{SD}(\log\tilde{Z})$ (20 seeds)")
    ax1.bar(x + w / 2, pred, width=w, color="#009E73", alpha=0.88, label=r"Mean Predicted $\hat{\sigma}_{\mathrm{QMC}}$")
    for i in range(len(labels)):
        ratio = pred[i] / emp[i] if emp[i] > 0 else float("nan")
        ax1.text(x[i], max(emp[i], pred[i]) * 1.07, f"ratio = {ratio:.2f}", ha="center", va="bottom", fontsize=8.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0.0, max(emp + pred) * 1.28)
    ax1.set_ylabel(r"Log-Evidence Uncertainty [nats]")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)
    ax1.grid(True, axis="y", alpha=0.22)

    # Right panel: End-to-end & adaptation runtime comparison
    e2e = part_b["end_to_end"]
    names = list(e2e.keys())
    short_names = ["Serial\nScalar", f"Multiprocessing\n(p={e2e[names[1]]['n_jobs']})", "Serial\nVectorized"]
    t_fit = [e2e[n]["t_fit_s"] for n in names]
    t_prod = [e2e[n]["t_prod_s"] for n in names]
    t_ev = [e2e[n]["t_ev_s"] for n in names]
    xb = np.arange(len(names))
    ax2.bar(xb, t_fit, width=0.52, color="#0072B2", alpha=0.88, label="Adaptation")
    ax2.bar(xb, t_prod, width=0.52, bottom=t_fit, color="#D55E00", alpha=0.88, label="Production")
    ax2.bar(xb, t_ev, width=0.52, bottom=np.array(t_fit) + np.array(t_prod), color="#009E73", alpha=0.88, label="Evidence")
    for i, n in enumerate(names):
        tot = e2e[n]["t_total_s"]
        sp = e2e[n]["speedup_total"]
        ax2.text(xb[i], tot * 1.03, f"{tot:.2f}s\n({sp:.2f}x)", ha="center", va="bottom", fontsize=8.0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(short_names)
    ax2.set_ylim(0.0, max(e2e[n]["t_total_s"] for n in names) * 1.24)
    ax2.set_ylabel(r"Wall-Clock Runtime $[\mathrm{s}]$")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)
    ax2.grid(True, axis="y", alpha=0.22)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    part_a = run_part_a_qmc_calibration()
    part_b = run_part_b_vectorized_speedup()

    payload = {
        "benchmark": "QMC Error Calibration & Vectorized Batch Evaluation Micro-Benchmark",
        "part_a_qmc_calibration": part_a,
        "part_b_vectorized_speedup": part_b,
    }
    json_path = OUTPUT_DIR / "qmc_vectorized_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    pdf_path = OUTPUT_DIR / "fig_qmc_and_vectorized.pdf"
    png_path = OUTPUT_DIR / "fig_qmc_and_vectorized.png"
    make_figure(part_a, part_b, pdf_path, png_path)
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved PDF:  {pdf_path}")
    print(f"Saved PNG:  {png_path}")


if __name__ == "__main__":
    main()

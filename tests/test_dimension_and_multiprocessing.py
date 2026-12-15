import os
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import curve_fit
from scipy.special import erf, i0

from basilar.basis import FourierBasis, LegendreBasis
from basilar.parallel import get_available_cpus, get_physical_cpu_count
from basilar.sampler import Sampler
from basilar.utils import mcmc_diagnostics
from tests.plot_utils import get_plot_path, save_fig, save_json_summary


OUTPUT_CATEGORY = "scaling_multiprocessing"

# Fixed benchmark configuration used consistently across all runs and exported to JSON
BENCHMARK_CONFIG = {
    "dimensions": [2, 4, 8, 16, 32, 64, 128, 256],
    "distributions": {
        "normal": {
            "label": "Normal (coupled)",
            "description": "Coupled tridiagonal Gaussian on U^N with sigma=0.12 and off-diagonal -0.10/sigma^2",
            "sigma": 0.12,
            "tridiag_coupling": -0.10,
        },
        "highly_multimodal": {
            "label": "Highly Multimodal",
            "description": "2^N-mode eggbox L(u) = (3/sqrt(N)) sum_j cos(4*pi*u_j) on U^N",
            "amplitude_coeff": 3.0,
            "frequency_cycles": 2.0,
        },
        "highly_skewed": {
            "label": "Highly Skewed",
            "description": "N/2 independent cubic-skewed curved banana pairs on U^N",
            "sigma_x": 0.14,
            "sigma_y": 0.12,
            "cubic_skew": -1.5,
            "curvature_scale": 0.45,
        },
    },
    "basis_by_distribution": {
        "normal": {
            "basis_class": "LegendreBasis",
            "max_degree": 2,
            "index_type": "additive",
        },
        "highly_multimodal": {
            "basis_class": "FourierBasis",
            "max_degree": 4,
            "index_type": "additive",
        },
        "highly_skewed": {
            "basis_class": "LegendreBasis",
            "max_degree": 3,
            "index_type": "additive",
        },
    },
    "sampler": {
        "lmbda": 1e-4,
        "seed": 2026,
    },
    "dimension_scaling": {
        "n_jobs": 1,
        "fit_surrogate": {
            "num_samples_formula": "max(128, 4 * N)",
            "max_iters": 12,
            "method": "hmc",
            "hmc_steps": 4,
            "step_size_formula": "0.05 / N**0.25",
            "tau_Z": 1e-3,
            "tau_alpha": 1e-3,
            "tau_R2": 0.95,
            "expansion_strategy": "adaptive",
            "expansion_patience": 3,
            "expansion_max_add_formula": "min(16, max(4, N // 4))",
            "expansion_max_interaction": 2,
        },
        "sample_production": {
            "num_steps": 300,
            "burn_in": 120,
            "n_chains": 4,
            "method": "hmc",
            "hmc_steps": 4,
            "tune": True,
        },
        "evidence": {
            "methods": ["psis_ris", "surrogate"],
            "n_extra_evals": 0,
        },
    },
    "multiprocessing_scaling": {
        "dimension": 16,
        "n_chains": 24,
        "candidate_jobs": [1, 2, 4, 6, 8],
        "target_cpu_eval_ms": 12.0,
        "fit_surrogate": {
            "num_samples": 120,
            "max_iters": 3,
            "method": "hmc",
            "hmc_steps": 4,
            "step_size_formula": "0.05 / N**0.25",
            "tau_Z": 1e-3,
            "tau_alpha": 1e-3,
            "tau_R2": 0.95,
            "expansion_strategy": "adaptive",
            "expansion_patience": 3,
            "expansion_max_add": 4,
            "expansion_max_interaction": 2,
        },
        "sample_production": {
            "num_steps": 100,
            "burn_in": 40,
            "n_chains": 12,
            "method": "hmc",
            "hmc_steps": 4,
            "tune": True,
        },
        "evidence": {
            "method": "psis_ris",
            "n_extra_evals": 0,
        },
    },
}

_BASIS_CLASSES = {
    "LegendreBasis": LegendreBasis,
    "FourierBasis": FourierBasis,
}


class BenchmarkTarget:
    """
    Picklable multi-distribution target log-likelihood on U^N = [0, 1]^N
    supporting 'normal', 'highly_multimodal', and 'highly_skewed' with exact
    analytical/quadrature log Z_true and optional CPU-bound numerical workload.
    """

    def __init__(self, dist_name: str, dim: int, work_iters: int = 0):
        self.dist_name = str(dist_name)
        self.dim = int(dim)
        self.work_iters = int(work_iters)

        if self.dist_name == "normal":
            cfg = BENCHMARK_CONFIG["distributions"]["normal"]
            sigma = cfg["sigma"]
            inv_s2 = 1.0 / (sigma ** 2)
            prec = np.diag(np.full(self.dim, inv_s2))
            if self.dim > 1:
                off = np.full(self.dim - 1, cfg["tridiag_coupling"] * inv_s2)
                prec += np.diag(off, k=1) + np.diag(off, k=-1)
            self.prec = prec
            sign, logdet_p = np.linalg.slogdet(prec)
            assert sign > 0
            self.log_z_true = float(0.5 * (self.dim * np.log(2.0 * np.pi) - logdet_p))

        elif self.dist_name == "highly_multimodal":
            cfg = BENCHMARK_CONFIG["distributions"]["highly_multimodal"]
            self.c = cfg["amplitude_coeff"] / np.sqrt(float(self.dim))
            self.two_pi_freq = 2.0 * np.pi * cfg["frequency_cycles"]
            self.log_z_true = float(self.dim * np.log(i0(self.c)))

        elif self.dist_name == "highly_skewed":
            cfg = BENCHMARK_CONFIG["distributions"]["highly_skewed"]
            sigma_x = cfg["sigma_x"]
            sigma_y = cfg["sigma_y"]
            self.cubic_skew = cfg["cubic_skew"]
            self.b_curv = cfg["curvature_scale"] / np.sqrt(self.dim / 2.0)
            self.inv_2sx2 = 0.5 / (sigma_x ** 2)
            self.inv_2sy2 = 0.5 / (sigma_y ** 2)
            norm_y = np.sqrt(2.0 * np.pi) * sigma_y

            def _pair_integrand(x):
                dx = x - 0.35
                lx = -self.inv_2sx2 * (dx ** 2) + self.cubic_skew * (dx ** 3)
                mu_x = 0.30 + self.b_curv * (x ** 2)
                y_mass = 0.5 * (
                    erf((1.0 - mu_x) / (np.sqrt(2.0) * sigma_y))
                    - erf((0.0 - mu_x) / (np.sqrt(2.0) * sigma_y))
                )
                return float(np.exp(lx) * norm_y * y_mass)

            z_pair, _ = quad(_pair_integrand, 0.0, 1.0, epsabs=1e-11, epsrel=1e-11)
            self.log_z_true = float((self.dim // 2) * np.log(z_pair))

        else:
            raise ValueError(f"Unknown distribution: {self.dist_name}")

    def __call__(self, u: np.ndarray) -> float:
        u = np.asarray(u, dtype=float)
        if self.dist_name == "normal":
            diff = u - 0.5
            log_l = -0.5 * float(diff @ self.prec @ diff)
        elif self.dist_name == "highly_multimodal":
            log_l = float(self.c * np.sum(np.cos(self.two_pi_freq * u)))
        elif self.dist_name == "highly_skewed":
            x = u[0::2]
            y = u[1::2]
            dx = x - 0.35
            lx = np.sum(-self.inv_2sx2 * (dx ** 2) + self.cubic_skew * (dx ** 3))
            mu_x = 0.30 + self.b_curv * (x ** 2)
            ly = np.sum(-self.inv_2sy2 * ((y - mu_x) ** 2))
            log_l = float(lx + ly)
        else:
            raise ValueError(f"Unknown distribution: {self.dist_name}")

        if self.work_iters > 0:
            acc = float(u[0])
            for _ in range(self.work_iters):
                acc = np.sin(acc + 0.37) * np.cos(acc - 0.19) + 0.5 * acc
            log_l += 0.0 * acc
        return float(log_l)


def _make_basis(dist_name: str, dim: int):
    b_cfg = BENCHMARK_CONFIG["basis_by_distribution"][dist_name]
    cls = _BASIS_CLASSES[b_cfg["basis_class"]]
    return cls(
        dimension=dim,
        max_degree=b_cfg["max_degree"],
        index_type=b_cfg["index_type"],
    )


def _calibrate_work_iters(dist_name: str, dim: int, target_ms: float) -> tuple[int, float]:
    probe_iters = 400
    probe_target = BenchmarkTarget(dist_name=dist_name, dim=dim, work_iters=probe_iters)
    u_probe = np.full(dim, 0.52)
    for _ in range(5):
        probe_target(u_probe)

    n_trials = 30
    t0 = time.perf_counter()
    for _ in range(n_trials):
        probe_target(u_probe)
    elapsed_ms = (time.perf_counter() - t0) * 1e3 / n_trials
    ms_per_iter = max(elapsed_ms / probe_iters, 1e-6)
    calibrated_iters = max(50, int(round(target_ms / ms_per_iter)))

    cal_target = BenchmarkTarget(dist_name=dist_name, dim=dim, work_iters=calibrated_iters)
    t0 = time.perf_counter()
    for _ in range(n_trials):
        cal_target(u_probe)
    actual_ms = (time.perf_counter() - t0) * 1e3 / n_trials
    return calibrated_iters, float(actual_ms)


def _fit_power_law_exponent(dims, values) -> float:
    x = np.log(np.asarray(dims, dtype=float))
    y = np.log(np.asarray(values, dtype=float))
    return float(np.polyfit(x, y, 1)[0])


def _fit_amdahl_fraction(n_jobs_list, speedups) -> float:
    p_arr = np.asarray(n_jobs_list, dtype=float)
    s_arr = np.asarray(speedups, dtype=float)
    if len(p_arr) < 2:
        return 0.0

    def _amdahl(p, f_par):
        return 1.0 / ((1.0 - f_par) + f_par / p)

    popt, _ = curve_fit(_amdahl, p_arr, s_arr, p0=[0.85], bounds=(0.0, 1.0))
    return float(popt[0])


def _run_dimension_scaling():
    dims = BENCHMARK_CONFIG["dimensions"]
    dists = list(BENCHMARK_CONFIG["distributions"].keys())
    samp_cfg = BENCHMARK_CONFIG["sampler"]
    ds_cfg = BENCHMARK_CONFIG["dimension_scaling"]
    fit_cfg = ds_cfg["fit_surrogate"]
    prod_cfg = ds_cfg["sample_production"]

    records = []
    print(
        "\n=== Part A: Dimension Scaling Benchmark (N = 2..256, 3 Distributions, n_jobs=1) ===\n"
        f"{'Dist':18s} | {'N':>4s} | {'J':>4s} | {'t_basis':>7s} | {'t_fit':>7s} | "
        f"{'t_prod':>7s} | {'t_ev':>7s} | {'t_total':>7s} | {'logZ_PSIS':>10s} | "
        f"{'logZ_true':>10s} | {'|dZ_PSIS|':>9s} | {'|dZ_Surr|':>9s}"
    )
    print("-" * 130)

    for dist_name in dists:
        b_cfg = BENCHMARK_CONFIG["basis_by_distribution"][dist_name]
        for dim in dims:
            target = BenchmarkTarget(dist_name=dist_name, dim=dim, work_iters=0)
            logz_true = target.log_z_true
            step_size_n = 0.05 / (float(dim) ** 0.25)
            n_fit_samples = max(128, 4 * dim)

            t0 = time.perf_counter()
            basis = _make_basis(dist_name, dim)
            t_basis = time.perf_counter() - t0

            sampler = Sampler(
                target,
                basis,
                lmbda=samp_cfg["lmbda"],
                seed=samp_cfg["seed"],
            )

            t0 = time.perf_counter()
            history = sampler.fit_surrogate(
                num_samples=n_fit_samples,
                max_iters=fit_cfg["max_iters"],
                method=fit_cfg["method"],
                hmc_steps=fit_cfg["hmc_steps"],
                step_size=step_size_n,
                tau_Z=fit_cfg["tau_Z"],
                tau_alpha=fit_cfg["tau_alpha"],
                tau_R2=fit_cfg["tau_R2"],
                n_jobs=ds_cfg["n_jobs"],
                expansion_strategy=fit_cfg["expansion_strategy"],
                expansion_patience=fit_cfg["expansion_patience"],
                expansion_max_add=min(16, max(4, dim // 4)),
                expansion_max_interaction=fit_cfg["expansion_max_interaction"],
            )
            t_fit = time.perf_counter() - t0

            prod_step = (
                sampler.tuned_step_size
                if sampler.tuned_step_size is not None
                else step_size_n
            )

            t0 = time.perf_counter()
            chains_u, chains_y = sampler.sample_production(
                num_steps=prod_cfg["num_steps"],
                method=prod_cfg["method"],
                hmc_steps=prod_cfg["hmc_steps"],
                step_size=prod_step,
                n_chains=prod_cfg["n_chains"],
                n_jobs=ds_cfg["n_jobs"],
                burn_in=prod_cfg["burn_in"],
                tune=prod_cfg["tune"],
                return_chains=True,
            )
            t_prod = time.perf_counter() - t0

            t0 = time.perf_counter()
            logz_psis, logz_err, diags_ris = sampler.estimate_evidence(
                chains_u, chains_y, method="psis_ris", return_diagnostics=True
            )
            logz_surr, _ = sampler.estimate_evidence(method="surrogate")
            t_ev = time.perf_counter() - t0

            t_total = t_basis + t_fit + t_prod + t_ev
            diags = mcmc_diagnostics(chains_u)

            abs_dz_psis = abs(float(logz_psis - logz_true))
            abs_dz_surr = abs(float(logz_surr - logz_true))
            rhat_max = float(np.max(diags["r_hat"]))
            ess_min = float(np.min(diags["ess"]))

            assert chains_u.shape == (prod_cfg["n_chains"], prod_cfg["num_steps"], dim)
            assert chains_y.shape == (prod_cfg["n_chains"], prod_cfg["num_steps"])
            assert np.all((chains_u >= 0.0) & (chains_u <= 1.0))
            assert np.isfinite(logz_psis) and np.isfinite(logz_surr)
            if dim == 2:
                assert abs_dz_psis < 0.25
            if dim <= 8:
                assert abs_dz_psis < 0.5
            assert abs_dz_psis < 1.5

            rec = {
                "distribution": dist_name,
                "basis_class": b_cfg["basis_class"],
                "max_degree": int(b_cfg["max_degree"]),
                "index_type": b_cfg["index_type"],
                "dimension": int(dim),
                "initial_num_basis": int(len(basis.multi_indices)),
                "num_basis": int(sampler.surrogate.J),
                "n_adaptation_iters": int(history[-1]["iteration"]),
                "n_fit_samples": int(n_fit_samples),
                "final_r2": float(history[-1]["r2"]),
                "final_acceptance_rate": float(history[-1]["acceptance_rate"]),
                "r_hat_max": rhat_max,
                "ess_min": ess_min,
                "iact_mean": float(np.mean(diags["iact"])),
                "t_basis_s": float(t_basis),
                "t_fit_s": float(t_fit),
                "t_prod_s": float(t_prod),
                "t_ev_s": float(t_ev),
                "t_total_s": float(t_total),
                "pct_basis": float(100.0 * t_basis / t_total),
                "pct_fit": float(100.0 * t_fit / t_total),
                "pct_prod": float(100.0 * t_prod / t_total),
                "pct_ev": float(100.0 * t_ev / t_total),
                "log_z_true": float(logz_true),
                "log_z_psis_ris": float(logz_psis),
                "log_z_err": float(logz_err),
                "abs_log_z_bias_psis_ris": float(abs_dz_psis),
                "psis_pareto_k": float(diags_ris["pareto_k"]),
                "log_z_surrogate": float(logz_surr),
                "abs_log_z_bias_surrogate": float(abs_dz_surr),
            }
            records.append(rec)
            print(
                f"{dist_name:18s} | {dim:4d} | {rec['num_basis']:4d} | {t_basis:7.4f} | "
                f"{t_fit:7.3f} | {t_prod:7.3f} | {t_ev:7.3f} | {t_total:7.3f} | "
                f"{logz_psis:10.3f} | {logz_true:10.3f} | {abs_dz_psis:9.4f} | {abs_dz_surr:9.4f}"
            )

    exponents_by_dist = {}
    for dist_name in dists:
        sub = [r for r in records if r["distribution"] == dist_name]
        sub_hi = [r for r in sub if r["dimension"] >= 8]
        beta = _fit_power_law_exponent(
            [r["dimension"] for r in sub_hi],
            [r["t_total_s"] for r in sub_hi],
        )
        exponents_by_dist[dist_name] = beta
        assert sub[-1]["t_total_s"] > sub[0]["t_total_s"]
        assert 0.0 < beta < 4.0

    stage_exponents = {}
    dims_hi = [d for d in dims if d >= 8]
    for stage_key in ("t_total_s", "t_fit_s", "t_prod_s", "t_ev_s", "t_basis_s"):
        means_hi = [
            float(np.mean([r[stage_key] for r in records if r["dimension"] == d]))
            for d in dims_hi
        ]
        stage_exponents[stage_key] = _fit_power_law_exponent(dims_hi, means_hi)

    stage_summary_by_dim = []
    for dim in dims:
        sub_d = [r for r in records if r["dimension"] == dim]
        mean_basis = float(np.mean([r["t_basis_s"] for r in sub_d]))
        mean_fit = float(np.mean([r["t_fit_s"] for r in sub_d]))
        mean_prod = float(np.mean([r["t_prod_s"] for r in sub_d]))
        mean_ev = float(np.mean([r["t_ev_s"] for r in sub_d]))
        mean_tot = mean_basis + mean_fit + mean_prod + mean_ev
        stage_summary_by_dim.append({
            "dimension": int(dim),
            "mean_t_basis_s": mean_basis,
            "mean_t_fit_s": mean_fit,
            "mean_t_prod_s": mean_prod,
            "mean_t_ev_s": mean_ev,
            "mean_t_total_s": mean_tot,
            "pct_basis": float(100.0 * mean_basis / mean_tot),
            "pct_fit": float(100.0 * mean_fit / mean_tot),
            "pct_prod": float(100.0 * mean_prod / mean_tot),
            "pct_ev": float(100.0 * mean_ev / mean_tot),
        })

    print("\n--- Empirical Power-Law Exponents O(N^beta) for N >= 8 ---")
    for dist_name, beta in exponents_by_dist.items():
        print(f"  dist {dist_name:18s}: beta = {beta:.3f}")
    for stage_key, beta in stage_exponents.items():
        print(f"  stage {stage_key:17s}: mean beta = {beta:.3f}")

    return {
        "exponents_total_by_dist_n_ge_8": exponents_by_dist,
        "exponents_stage_mean_n_ge_8": stage_exponents,
        "stage_summary_by_dimension": stage_summary_by_dim,
        "records": records,
    }


def _run_multiprocessing_scaling():
    mp_cfg = BENCHMARK_CONFIG["multiprocessing_scaling"]
    samp_cfg = BENCHMARK_CONFIG["sampler"]
    fit_cfg = mp_cfg["fit_surrogate"]
    prod_cfg = mp_cfg["sample_production"]

    mp_dim = mp_cfg["dimension"]
    mp_chains = mp_cfg["n_chains"]
    cpu_avail = os.cpu_count() or 1
    job_counts = [p for p in mp_cfg["candidate_jobs"] if p <= cpu_avail]
    if 1 not in job_counts:
        job_counts = [1] + job_counts

    step_size_mp = 0.05 / (float(mp_dim) ** 0.25)
    dists = list(BENCHMARK_CONFIG["distributions"].keys())

    # Measure fast analytic IPC-bound baseline on normal
    fast_probe = BenchmarkTarget(dist_name="normal", dim=mp_dim, work_iters=0)
    u_probe = np.full(mp_dim, 0.52)
    t0 = time.perf_counter()
    for _ in range(200):
        fast_probe(u_probe)
    fast_ms = (time.perf_counter() - t0) * 1e3 / 200.0

    # Calibrate CPU-bound workload once so all 3 distributions have matching ~12 ms/eval cost
    cal_iters, cal_ms = _calibrate_work_iters(
        dist_name="normal",
        dim=mp_dim,
        target_ms=mp_cfg["target_cpu_eval_ms"],
    )

    runs_to_execute = [("fast_analytic_ipc_baseline", "normal", 0, float(fast_ms))]
    for dist_name in dists:
        runs_to_execute.append((dist_name, dist_name, cal_iters, float(cal_ms)))

    all_mp_results = {}
    for run_key, dist_name, work_iters, single_eval_ms in runs_to_execute:
        b_cfg = BENCHMARK_CONFIG["basis_by_distribution"][dist_name]
        target = BenchmarkTarget(dist_name=dist_name, dim=mp_dim, work_iters=work_iters)
        logz_true = target.log_z_true
        regime_records = []

        print(
            f"\n=== Part B: Multiprocessing Scaling [{run_key}] "
            f"(N={mp_dim}, n_chains={mp_chains}, ~{single_eval_ms:.3f} ms/eval, cpu_count={cpu_avail}) ===\n"
            f"{'n_jobs':>6s} | {'t_fit':>7s} | {'t_prod':>7s} | {'t_ev':>7s} | {'t_total':>7s} | "
            f"{'S_fit':>6s} | {'S_prod':>6s} | {'S_tot':>6s} | {'E_tot':>6s} | {'|dZ_PSIS|':>9s} | {'Rhat':>6s}"
        )
        print("-" * 108)

        t1_fit = t1_prod = t1_total = None
        ref_mean = None
        ref_logz_serial = None

        for p in job_counts:
            basis = _make_basis(dist_name, mp_dim)
            sampler = Sampler(
                target,
                basis,
                lmbda=samp_cfg["lmbda"],
                seed=samp_cfg["seed"],
            )

            t0_pool = time.perf_counter()
            with sampler.parallel_pool(p, warmup=True) as shared_pool:
                t_pool_startup = time.perf_counter() - t0_pool
                t0 = time.perf_counter()
                history = sampler.fit_surrogate(
                    num_samples=fit_cfg["num_samples"],
                    max_iters=fit_cfg["max_iters"],
                    method=fit_cfg["method"],
                    hmc_steps=fit_cfg["hmc_steps"],
                    step_size=step_size_mp,
                    tau_Z=fit_cfg["tau_Z"],
                    tau_alpha=fit_cfg["tau_alpha"],
                    tau_R2=fit_cfg["tau_R2"],
                    n_jobs=p,
                    expansion_strategy=fit_cfg["expansion_strategy"],
                    expansion_patience=fit_cfg["expansion_patience"],
                    expansion_max_add=fit_cfg["expansion_max_add"],
                    expansion_max_interaction=fit_cfg["expansion_max_interaction"],
                    pool=shared_pool,
                )
                t_fit = time.perf_counter() - t0

                prod_step = (
                    sampler.tuned_step_size
                    if sampler.tuned_step_size is not None
                    else step_size_mp
                )

                t0 = time.perf_counter()
                chains_u, chains_y = sampler.sample_production(
                    num_steps=prod_cfg["num_steps"],
                    method=prod_cfg["method"],
                    hmc_steps=prod_cfg["hmc_steps"],
                    step_size=prod_step,
                    n_chains=mp_chains,
                    n_jobs=p,
                    burn_in=prod_cfg["burn_in"],
                    tune=prod_cfg["tune"],
                    return_chains=True,
                    pool=shared_pool,
                )
                t_prod = time.perf_counter() - t0

            t0 = time.perf_counter()
            logz_psis, logz_err, diags_ris = sampler.estimate_evidence(
                chains_u,
                chains_y,
                method=mp_cfg["evidence"]["method"],
                return_diagnostics=True,
            )
            t_ev = time.perf_counter() - t0

            t_total = t_fit + t_prod + t_ev
            if p == 1:
                t1_fit, t1_prod, t1_total = t_fit, t_prod, t_total

            s_fit = t1_fit / t_fit
            s_prod = t1_prod / t_prod
            s_tot = t1_total / t_total
            e_fit = s_fit / p
            e_prod = s_prod / p
            e_tot = s_tot / p

            diags = mcmc_diagnostics(chains_u)
            rhat_max = float(np.max(diags["r_hat"]))
            ess_min = float(np.min(diags["ess"]))
            abs_dz = abs(float(logz_psis - logz_true))
            post_mean = np.mean(chains_u.reshape(-1, mp_dim), axis=0)
            if ref_mean is None:
                ref_mean = post_mean
                ref_logz_serial = float(logz_psis)
            else:
                assert np.linalg.norm(post_mean - ref_mean) < 0.08

            assert chains_u.shape == (mp_chains, prod_cfg["num_steps"], mp_dim)
            assert abs_dz < 1.0

            rec = {
                "n_jobs": int(p),
                "n_chains": int(mp_chains),
                "dimension": int(mp_dim),
                "distribution": dist_name,
                "basis_class": b_cfg["basis_class"],
                "max_degree": int(b_cfg["max_degree"]),
                "index_type": b_cfg["index_type"],
                "n_adaptation_iters": int(history[-1]["iteration"]),
                "num_basis": int(sampler.surrogate.J),
                "final_r2": float(history[-1]["r2"]),
                "r_hat_max": rhat_max,
                "ess_min": ess_min,
                "t_pool_startup_s": float(t_pool_startup),
                "t_fit_s": float(t_fit),
                "t_prod_s": float(t_prod),
                "t_ev_s": float(t_ev),
                "t_total_s": float(t_total),
                "speedup_fit": float(s_fit),
                "speedup_prod": float(s_prod),
                "speedup_total": float(s_tot),
                "efficiency_fit": float(e_fit),
                "efficiency_prod": float(e_prod),
                "efficiency_total": float(e_tot),
                "log_z_true": float(logz_true),
                "log_z_psis_ris": float(logz_psis),
                "log_z_err": float(logz_err),
                "abs_log_z_bias_psis_ris": float(abs_dz),
                "psis_pareto_k": float(diags_ris["pareto_k"]),
            }
            regime_records.append(rec)
            print(
                f"{p:6d} | {t_fit:7.3f} | {t_prod:7.3f} | {t_ev:7.3f} | {t_total:7.3f} | "
                f"{s_fit:5.2f}x | {s_prod:5.2f}x | {s_tot:5.2f}x | {100*e_tot:5.1f}% | "
                f"{abs_dz:9.4f} | {rhat_max:6.4f}"
            )

        amdahl_fit = _fit_amdahl_fraction(
            [r["n_jobs"] for r in regime_records],
            [r["speedup_fit"] for r in regime_records],
        )
        amdahl_prod = _fit_amdahl_fraction(
            [r["n_jobs"] for r in regime_records],
            [r["speedup_prod"] for r in regime_records],
        )
        amdahl_total = _fit_amdahl_fraction(
            [r["n_jobs"] for r in regime_records],
            [r["speedup_total"] for r in regime_records],
        )

        if work_iters > 0 and max(job_counts) >= 4:
            best_prod_speedup = max(r["speedup_prod"] for r in regime_records)
            best_tot_speedup = max(r["speedup_total"] for r in regime_records)
            assert best_prod_speedup > 1.5, f"{run_key}: prod speedup {best_prod_speedup:.2f}x <= 1.5"
            assert best_tot_speedup > 1.3, f"{run_key}: total speedup {best_tot_speedup:.2f}x <= 1.3"

        max_logz_diff_vs_serial = max(
            abs(r["log_z_psis_ris"] - ref_logz_serial) for r in regime_records
        )

        all_mp_results[run_key] = {
            "distribution": dist_name,
            "dimension": int(mp_dim),
            "n_chains": int(mp_chains),
            "work_iters": int(work_iters),
            "calibrated_single_eval_ms": float(single_eval_ms),
            "job_counts": job_counts,
            "max_log_z_diff_vs_serial": float(max_logz_diff_vs_serial),
            "amdahl_parallel_fraction": {
                "fit": amdahl_fit,
                "prod": amdahl_prod,
                "total": amdahl_total,
            },
            "records": regime_records,
        }

    return all_mp_results


def _apply_pub_style():
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _save_dual_fig(fig, stem):
    pdf_path = get_plot_path(OUTPUT_CATEGORY, f"{stem}.pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    png_path = save_fig(fig, OUTPUT_CATEGORY, f"{stem}.png", dpi=300)
    return png_path, pdf_path


def _plot_all_paper_figures(dim_res, mp_res):
    _apply_pub_style()
    dims = BENCHMARK_CONFIG["dimensions"]
    dists = list(BENCHMARK_CONFIG["distributions"].keys())
    dist_styles = {
        "normal": ("#0072B2", "o-", "Normal (coupled)"),
        "highly_multimodal": ("#D55E00", "s--", "Highly Multimodal"),
        "highly_skewed": ("#009E73", "^-.", "Highly Skewed"),
    }

    recs_d = dim_res["records"]
    exps_dist = dim_res["exponents_total_by_dist_n_ge_8"]

    # ------------------------------------------------------------------
    # Figure 1: Panel (a) Total times across N | Panel (b) Evidence error across N (PSIS-RIS & Surrogate; no Bridge)
    # ------------------------------------------------------------------
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    for dist_name in dists:
        sub = [r for r in recs_d if r["distribution"] == dist_name]
        ns = [r["dimension"] for r in sub]
        ts = [r["t_total_s"] for r in sub]
        col, fmt, lbl = dist_styles[dist_name]
        ax1.loglog(
            ns, ts, fmt, color=col, lw=2.0, ms=5.8,
            label=f"{lbl} ($O(N^{{{exps_dist[dist_name]:.2f}}})$)",
        )

    ax1.set_xticks(dims)
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.set_xlabel("Dimension $N$")
    ax1.set_ylabel("Total Wall-Clock Runtime [s]")
    ax1.set_title("(a) Total Runtime Across Dimensions ($N = 2 \\ldots 256$)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax1.grid(True, which="both", alpha=0.25)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    for dist_name in dists:
        sub = [r for r in recs_d if r["distribution"] == dist_name]
        ns = np.array([r["dimension"] for r in sub], dtype=float)
        col, fmt, lbl = dist_styles[dist_name]

        psis_err = np.maximum([r["abs_log_z_bias_psis_ris"] for r in sub], 1e-4)
        psis_se = np.array([r["log_z_err"] for r in sub], dtype=float)
        ax2.errorbar(
            ns, psis_err, yerr=[np.minimum(psis_se, 0.85 * psis_err), psis_se],
            fmt=fmt, color=col, lw=2.0, ms=5.8, capsize=3,
            label=f"{lbl} (PSIS-RIS)",
        )

        surr_err = np.maximum([r["abs_log_z_bias_surrogate"] for r in sub], 1e-4)
        ax2.loglog(
            ns, surr_err, ":", marker="x", color=col, alpha=0.65, lw=1.4, ms=4.8,
            label=f"{lbl} (Surrogate)",
        )

    ax2.set_xlim(ax1.get_xlim())
    ax2.set_xticks(dims)
    ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.set_xlabel("Dimension $N$")
    ax2.set_ylabel(r"$|\log \hat{Z} - \log Z_{\mathrm{true}}|$")
    ax2.set_title("(b) Evidence Error Across Dimensions (PSIS-RIS vs. Surrogate)")
    ax2.legend(loc="upper left", fontsize=7.4, ncol=2, frameon=True, framealpha=0.9)
    ax2.grid(True, which="both", alpha=0.25)

    fig1.tight_layout()
    fig1_png, fig1_pdf = _save_dual_fig(fig1, "fig1_dimension_scaling_and_evidence")

    # ------------------------------------------------------------------
    # Figure 2: Single-panel Multiprocessing Speedup across 3 distributions + Fast IPC baseline
    # ------------------------------------------------------------------
    fig2, ax_mp = plt.subplots(1, 1, figsize=(7.6, 4.9))

    fast_mp = mp_res["fast_analytic_ipc_baseline"]
    ps = np.array(fast_mp["job_counts"], dtype=float)
    mp_dim = BENCHMARK_CONFIG["multiprocessing_scaling"]["dimension"]
    mp_chains = BENCHMARK_CONFIG["multiprocessing_scaling"]["n_chains"]

    ax_mp.plot(ps, ps, "k:", lw=1.3, label="Ideal Linear ($S(p) = p$)")

    for dist_name in dists:
        d_mp = mp_res[dist_name]
        recs = d_mp["records"]
        col, fmt, lbl = dist_styles[dist_name]
        f_tot = d_mp["amdahl_parallel_fraction"]["total"]
        eval_ms = d_mp["calibrated_single_eval_ms"]

        ax_mp.plot(
            ps, [r["speedup_total"] for r in recs], fmt, color=col, lw=2.1, ms=6.2,
            label=f"{lbl} ({eval_ms:.1f} ms/eval, $f_{{\\mathrm{{par}}}}={f_tot:.2f}$)",
        )

    ax_mp.plot(
        ps, [r["speedup_total"] for r in fast_mp["records"]], "x:", color="#6B7280", lw=1.6, ms=5.5,
        label=f"Fast Analytic ({fast_mp['calibrated_single_eval_ms']:.3f} ms/eval, IPC-bound)",
    )
    phys_cores = get_physical_cpu_count()
    if max(ps) >= phys_cores and phys_cores > 1:
        ax_mp.axvline(
            float(phys_cores),
            color="#9CA3AF",
            ls="--",
            lw=1.1,
            label=f"Physical Cores ($p = {phys_cores}$)",
        )

    ax_mp.set_xticks(ps)
    ax_mp.set_xlabel(r"Worker Processes ($n_{\mathrm{jobs}}$)")
    ax_mp.set_ylabel(r"End-to-End Speedup $S(p) = T(1)/T(p)$")
    ax_mp.set_title(f"Multiprocessing Speedup ($N={mp_dim}$, {mp_chains} Chains)")
    ax_mp.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.9)
    ax_mp.grid(True, alpha=0.25)

    fig2.tight_layout()
    fig2_png, fig2_pdf = _save_dual_fig(fig2, "fig2_multiprocessing_speedup")

    # ------------------------------------------------------------------
    # Figure 3: Wall-clock runtime breakdown across N (overall + percentage)
    # ------------------------------------------------------------------
    fig3, (ax_ov, ax_pct) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    summary_n = dim_res["stage_summary_by_dimension"]
    stage_exps = dim_res["exponents_stage_mean_n_ge_8"]
    ns = np.array([r["dimension"] for r in summary_n], dtype=float)

    stage_cfg = [
        ("mean_t_fit_s", "t_fit_s", "#0072B2", "s--", "fit_surrogate"),
        ("mean_t_prod_s", "t_prod_s", "#D55E00", "^-.", "sample_production"),
        ("mean_t_ev_s", "t_ev_s", "#009E73", "d:", "estimate_evidence"),
        ("mean_t_basis_s", "t_basis_s", "#CC79A7", "x:", "basis_init"),
    ]
    ax_ov.loglog(
        ns, [r["mean_t_total_s"] for r in summary_n], "o-", color="#111827", lw=2.2, ms=5.8,
        label=f"Total ($O(N^{{{stage_exps['t_total_s']:.2f}}})$)",
    )
    for mean_key, exp_key, col, fmt, lbl in stage_cfg:
        ax_ov.loglog(
            ns, [r[mean_key] for r in summary_n], fmt, color=col, lw=1.8, ms=5.5,
            label=f"{lbl} ($O(N^{{{stage_exps[exp_key]:.2f}}})$)",
        )
    ax_ov.set_xticks(dims)
    ax_ov.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax_ov.set_xlabel("Dimension $N$")
    ax_ov.set_ylabel("Mean Wall-Clock Runtime [s]")
    ax_ov.set_title("(a) Overall Runtime Breakdown by Stage")
    ax_ov.legend(loc="lower right", frameon=True, framealpha=0.9)
    ax_ov.grid(True, which="both", alpha=0.25)

    x_pos = np.arange(len(dims))
    pct_fit = np.array([r["pct_fit"] for r in summary_n])
    pct_prod = np.array([r["pct_prod"] for r in summary_n])
    pct_ev = np.array([r["pct_ev"] for r in summary_n])
    pct_basis = np.array([r["pct_basis"] for r in summary_n])

    w = 0.62
    ax_pct.bar(x_pos, pct_fit, width=w, color="#0072B2", alpha=0.88, label="fit_surrogate")
    ax_pct.bar(x_pos, pct_prod, width=w, bottom=pct_fit, color="#D55E00", alpha=0.88, label="sample_production")
    ax_pct.bar(x_pos, pct_ev, width=w, bottom=pct_fit + pct_prod, color="#009E73", alpha=0.88, label="estimate_evidence")
    ax_pct.bar(x_pos, pct_basis, width=w, bottom=pct_fit + pct_prod + pct_ev, color="#CC79A7", alpha=0.88, label="basis_init")

    for i in range(len(dims)):
        if pct_fit[i] >= 12.0:
            ax_pct.text(i, pct_fit[i] * 0.5, f"{pct_fit[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        if pct_prod[i] >= 12.0:
            ax_pct.text(i, pct_fit[i] + pct_prod[i] * 0.5, f"{pct_prod[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")

    ax_pct.set_ylim(0.0, 108.0)
    ax_pct.set_xticks(x_pos)
    ax_pct.set_xticklabels([str(d) for d in dims])
    ax_pct.set_xlabel("Dimension $N$")
    ax_pct.set_ylabel("Share of Total Runtime [%]")
    ax_pct.set_title("(b) Stage Runtime Share Across Dimensions [%]")
    ax_pct.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, framealpha=0.9)
    ax_pct.grid(True, axis="y", alpha=0.25)

    fig3.tight_layout()
    fig3_png, fig3_pdf = _save_dual_fig(fig3, "fig3_runtime_breakdown_across_dimensions")

    return {
        "fig1_png": os.path.basename(fig1_png),
        "fig1_pdf": os.path.basename(fig1_pdf),
        "fig2_png": os.path.basename(fig2_png),
        "fig2_pdf": os.path.basename(fig2_pdf),
        "fig3_png": os.path.basename(fig3_png),
        "fig3_pdf": os.path.basename(fig3_pdf),
    }


def test_dimension_scaling_and_multiprocessing_benchmark():
    """
    Comprehensive benchmark verifying:
      1. High-dimensional scaling from N=2 to N=256 across 3 distribution families
         (normal, highly_multimodal, highly_skewed), measuring runtime exponents,
         percentage stage breakdown, and PSIS-RIS vs. Surrogate evidence accuracy.
      2. Multiprocessing scaling across n_jobs in {1, 2, 4, 8} for all 3 distributions
         under a calibrated CPU-bound likelihood workload (~12 ms/eval) plus a fast
         analytic IPC-bound baseline.
    Produces a comprehensive summary JSON (with full configuration) and 3 paper-production figures.
    """
    dim_results = _run_dimension_scaling()
    mp_results = _run_multiprocessing_scaling()
    figure_artifacts = _plot_all_paper_figures(dim_results, mp_results)

    summary_path = save_json_summary(
        OUTPUT_CATEGORY,
        "dimension_and_multiprocessing_results.json",
        {
            "configuration": BENCHMARK_CONFIG,
            "hardware": {
                "available_cpus": int(get_available_cpus()),
                "physical_cpu_count": int(get_physical_cpu_count()),
                "os_cpu_count": int(os.cpu_count() or 1),
            },
            "dimension_scaling": dim_results,
            "multiprocessing_scaling": mp_results,
            "artifacts": {
                "summary_json": "dimension_and_multiprocessing_results.json",
                **figure_artifacts,
            },
        },
    )
    assert os.path.exists(summary_path) and os.path.getsize(summary_path) > 0
    for fname in figure_artifacts.values():
        fpath = get_plot_path(OUTPUT_CATEGORY, fname)
        assert os.path.exists(fpath) and os.path.getsize(fpath) > 0

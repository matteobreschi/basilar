import importlib.util
import logging
import os
import tempfile
import time

import dynesty
import matplotlib.pyplot as plt
import nautilus
from nessai.flowsampler import FlowSampler
from nessai.model import Model as NessaiModel
import numpy as np
from scipy.integrate import quad
from scipy.special import erf, logsumexp, roots_legendre
from scipy.stats import wasserstein_distance

from basilar.basis import LegendreBasis
from basilar.sampler import Sampler
from basilar.utils import mcmc_diagnostics
from tests.plot_utils import get_plot_path, save_fig, save_json_summary


OUTPUT_CATEGORY = "nested_sampling_comparison"

# Fixed benchmark configuration exported verbatim into summary JSON
BENCHMARK_CONFIG = {
    "dimension": 8,
    "seed": 2026,
    "n_reference_draws": 20000,
    "target": {
        "name": "Composite8DTarget",
        "domain": "[0, 1]^8",
        "blocks": {
            "u0_u1": "Cubic-skewed curved banana (sigma_x=0.14, skew=-1.5, mu_y=0.28+0.50*x^2, sigma_y=0.08)",
            "u2_u3": "Asymmetric correlated bimodal Gaussian mixture (0.65*N([0.28,0.32], rho=+0.6) + 0.35*N([0.72,0.68], rho=-0.5), sigma=0.085)",
            "u4_u7": "4D strongly correlated Toeplitz Gaussian (mu=0.5, sigma=0.09, rho=0.65^|i-j|)",
        },
    },
    "basis": {
        "basis_class": "LegendreBasis",
        "max_degree": 6,
        "index_type": "hyperbolic_cross",
        "q_norm": 0.70,
        "max_interaction": 2,
        "sampler_lmbda": 1e-4,
        "fit_surrogate": {
            "num_samples": 500,
            "max_iters": 14,
            "method": "hmc",
            "hmc_steps": 6,
            "step_size": 0.02,
            "tau_Z": 1e-3,
            "tau_alpha": 1e-3,
            "tau_R2": 0.97,
            "expansion_strategy": "adaptive",
            "expansion_patience": 4,
            "expansion_max_add": 16,
            "expansion_max_interaction": 2,
            "n_jobs": 1,
        },
        "sample_production": {
            "num_steps": 500,
            "burn_in": 250,
            "n_chains": 8,
            "method": "hmc",
            "hmc_steps": 8,
            "tune": True,
            "n_jobs": 1,
        },
        "evidence_methods": {
            "psis_ris": {"n_extra_evals": 0},
            "truncated_ris": {"hpd_fraction": 0.80, "n_extra_evals": 0},
            "bridge": {"n_bridge_samples": 300},
            "surrogate": {"n_extra_evals": 0},
        },
    },
    "nested_samplers": {
        "dynesty_rwalk": {
            "library": "dynesty",
            "version": getattr(dynesty, "__version__", "unknown"),
            "nlive": 400,
            "bound": "multi",
            "sample": "rwalk",
            "dlogz": 0.05,
            "note": "MultiNest-style multi-ellipsoidal random-walk nested sampling",
        },
        "dynesty_rslice": {
            "library": "dynesty",
            "version": getattr(dynesty, "__version__", "unknown"),
            "nlive": 400,
            "bound": "multi",
            "sample": "rslice",
            "dlogz": 0.05,
            "note": "PolyChord-style multi-ellipsoidal slice nested sampling",
        },
        "nautilus": {
            "library": "nautilus-sampler",
            "version": getattr(nautilus, "__version__", "unknown"),
            "n_live": 1000,
            "f_live": 0.01,
            "note": "Neural-network-bounded importance nested sampling",
        },
        "nessai": {
            "library": "nessai",
            "nlive": 400,
            "stopping": 0.05,
            "pytorch_threads": 1,
            "note": "Normalizing-flow nested sampling",
        },
    },
}


class Composite8DTarget:
    """
    Non-trivial 8D benchmark target on U^8 = [0, 1]^8 combining curved skewness,
    asymmetric separated multimodality, and 4D Toeplitz correlations with exact
    ground-truth log Z and exact i.i.d. reference posterior draws.
    """

    def __init__(self):
        self.dim = 8
        # Block 1 (u0, u1): Cubic-skewed curved banana
        self.sx, self.sy = 0.14, 0.08
        self.inv_2sx2 = 0.5 / (self.sx ** 2)
        self.inv_2sy2 = 0.5 / (self.sy ** 2)
        norm_y = np.sqrt(2.0 * np.pi) * self.sy

        def _pair_integrand(x):
            dx = x - 0.35
            lx = -self.inv_2sx2 * (dx ** 2) - 1.5 * (dx ** 3)
            mu_x = 0.28 + 0.50 * (x ** 2)
            ym = 0.5 * (
                erf((1.0 - mu_x) / (np.sqrt(2.0) * self.sy))
                - erf((0.0 - mu_x) / (np.sqrt(2.0) * self.sy))
            )
            return float(np.exp(lx) * norm_y * ym)

        z1, _ = quad(_pair_integrand, 0.0, 1.0, epsabs=1e-11, epsrel=1e-11)
        self.log_z1 = float(np.log(z1))

        # Block 2 (u2, u3): Asymmetric correlated bimodal Gaussian mixture
        self.w1, self.w2 = 0.65, 0.35
        self.m1 = np.array([0.28, 0.32])
        self.m2 = np.array([0.72, 0.68])
        s_bm = 0.085
        self.c1 = (s_bm ** 2) * np.array([[1.0, 0.6], [0.6, 1.0]])
        self.c2 = (s_bm ** 2) * np.array([[1.0, -0.5], [-0.5, 1.0]])
        self.inv_c1 = np.linalg.inv(self.c1)
        self.inv_c2 = np.linalg.inv(self.c2)
        self.norm1 = -0.5 * (2.0 * np.log(2.0 * np.pi) + np.linalg.slogdet(self.c1)[1])
        self.norm2 = -0.5 * (2.0 * np.log(2.0 * np.pi) + np.linalg.slogdet(self.c2)[1])

        gl_n, gl_w = roots_legendre(64)
        n1d = 0.5 * (gl_n + 1.0)
        w1d = 0.5 * gl_w
        gx, gy = np.meshgrid(n1d, n1d, indexing="ij")
        wx, wy = np.meshgrid(w1d, w1d, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        wts = (wx * wy).ravel()
        d1 = pts - self.m1
        d2 = pts - self.m2
        lp1 = np.log(self.w1) + self.norm1 - 0.5 * np.einsum("ni,ij,nj->n", d1, self.inv_c1, d1)
        lp2 = np.log(self.w2) + self.norm2 - 0.5 * np.einsum("ni,ij,nj->n", d2, self.inv_c2, d2)
        self.log_z2 = float(logsumexp(np.logaddexp(lp1, lp2) + np.log(wts)))

        # Block 3 (u4..u7): 4D strongly correlated Toeplitz Gaussian
        idx = np.arange(4)
        self.cov3 = (0.09 ** 2) * (0.65 ** np.abs(idx[:, None] - idx[None, :]))
        self.inv_c3 = np.linalg.inv(self.cov3)
        self.log_z3 = float(0.5 * (4.0 * np.log(2.0 * np.pi) + np.linalg.slogdet(self.cov3)[1]))

        self.log_z_true = float(self.log_z1 + self.log_z2 + self.log_z3)

    def __call__(self, u: np.ndarray) -> float:
        u = np.asarray(u, dtype=float)
        dx = u[0] - 0.35
        l1 = (
            -self.inv_2sx2 * (dx ** 2)
            - 1.5 * (dx ** 3)
            - self.inv_2sy2 * ((u[1] - (0.28 + 0.50 * (u[0] ** 2))) ** 2)
        )
        d1 = u[2:4] - self.m1
        d2 = u[2:4] - self.m2
        lp1 = np.log(self.w1) + self.norm1 - 0.5 * float(d1 @ self.inv_c1 @ d1)
        lp2 = np.log(self.w2) + self.norm2 - 0.5 * float(d2 @ self.inv_c2 @ d2)
        l2 = float(np.logaddexp(lp1, lp2))
        d3 = u[4:8] - 0.5
        l3 = -0.5 * float(d3 @ self.inv_c3 @ d3)
        return float(l1 + l2 + l3)

    def sample_exact(self, n_samples: int, seed: int = 2026) -> np.ndarray:
        """Draw exact i.i.d. reference samples inside [0, 1]^8 via rejection sampling per block."""
        rng = np.random.default_rng(seed)

        # Block 1: importance-rejection against N(0.35, 0.16^2) envelope for u0
        u01 = []
        max_log_ratio = 0.6
        while len(u01) < n_samples:
            batch = max(4096, n_samples)
            x = rng.normal(0.35, 0.16, size=batch)
            in_x = (x >= 0.0) & (x <= 1.0)
            x = x[in_x]
            dx = x - 0.35
            log_p = -self.inv_2sx2 * (dx ** 2) - 1.5 * (dx ** 3)
            log_q = -0.5 * ((dx / 0.16) ** 2)
            acc = np.log(rng.uniform(0.0, 1.0, size=len(x))) < (log_p - log_q - max_log_ratio)
            x_acc = x[acc]
            y_acc = rng.normal(0.28 + 0.50 * (x_acc ** 2), self.sy)
            in_y = (y_acc >= 0.0) & (y_acc <= 1.0)
            u01.extend(np.column_stack([x_acc[in_y], y_acc[in_y]]))
        blk1 = np.asarray(u01[:n_samples], dtype=float)

        # Block 2: Gaussian mixture inside [0, 1]^2
        u23 = []
        while len(u23) < n_samples:
            comp = rng.uniform(0.0, 1.0, size=n_samples) < self.w1
            n1 = int(np.sum(comp))
            n2 = n_samples - n1
            pts = np.empty((n_samples, 2), dtype=float)
            if n1 > 0:
                pts[comp] = rng.multivariate_normal(self.m1, self.c1, size=n1)
            if n2 > 0:
                pts[~comp] = rng.multivariate_normal(self.m2, self.c2, size=n2)
            valid = np.all((pts >= 0.0) & (pts <= 1.0), axis=1)
            u23.extend(pts[valid])
        blk2 = np.asarray(u23[:n_samples], dtype=float)

        # Block 3: 4D Gaussian inside [0, 1]^4
        u47 = []
        while len(u47) < n_samples:
            pts = rng.multivariate_normal(np.full(4, 0.5), self.cov3, size=n_samples)
            valid = np.all((pts >= 0.0) & (pts <= 1.0), axis=1)
            u47.extend(pts[valid])
        blk3 = np.asarray(u47[:n_samples], dtype=float)

        return np.hstack([blk1, blk2, blk3])


class EvalCounter:
    """Thread/single-process exact target evaluation counter wrapper."""

    def __init__(self, target):
        self.target = target
        self.n_evals = 0

    def __call__(self, u: np.ndarray) -> float:
        self.n_evals += 1
        return self.target(u)


def _compute_posterior_metrics(samples: np.ndarray, ref_samples: np.ndarray) -> dict:
    means = np.mean(samples, axis=0)
    stds = np.std(samples, axis=0)
    ref_means = np.mean(ref_samples, axis=0)
    ref_stds = np.std(ref_samples, axis=0)
    w1_per_dim = [
        float(wasserstein_distance(samples[:, d], ref_samples[:, d]))
        for d in range(samples.shape[1])
    ]
    return {
        "mean": means.tolist(),
        "std": stds.tolist(),
        "max_mean_err": float(np.max(np.abs(means - ref_means))),
        "max_std_err": float(np.max(np.abs(stds - ref_stds))),
        "mean_wasserstein_1d": float(np.mean(w1_per_dim)),
        "wasserstein_1d_per_dim": w1_per_dim,
        "bimodal_mode1_fraction": float(np.mean(samples[:, 2] < 0.5)),
    }


def _check_optional_packages():
    optional = {}
    for pkg in ("ultranest", "pymultinest", "pypolychord"):
        present = importlib.util.find_spec(pkg) is not None
        optional[pkg] = "available" if present else "not_installed_on_platform"
    return optional


def _run_basis_benchmark(target_obj: Composite8DTarget, ref_samples: np.ndarray):
    cfg = BENCHMARK_CONFIG["basis"]
    fit_cfg = cfg["fit_surrogate"]
    prod_cfg = cfg["sample_production"]
    seed = BENCHMARK_CONFIG["seed"]

    counter = EvalCounter(target_obj)
    basis = LegendreBasis(
        dimension=target_obj.dim,
        max_degree=cfg["max_degree"],
        index_type=cfg["index_type"],
        q_norm=cfg["q_norm"],
        max_interaction=cfg["max_interaction"],
    )
    sampler = Sampler(counter, basis, lmbda=cfg["sampler_lmbda"], seed=seed)

    t0 = time.perf_counter()
    hist = sampler.fit_surrogate(
        num_samples=fit_cfg["num_samples"],
        max_iters=fit_cfg["max_iters"],
        method=fit_cfg["method"],
        hmc_steps=fit_cfg["hmc_steps"],
        step_size=fit_cfg["step_size"],
        tau_Z=fit_cfg["tau_Z"],
        tau_alpha=fit_cfg["tau_alpha"],
        tau_R2=fit_cfg["tau_R2"],
        expansion_strategy=fit_cfg["expansion_strategy"],
        expansion_patience=fit_cfg["expansion_patience"],
        expansion_max_add=fit_cfg["expansion_max_add"],
        expansion_max_interaction=fit_cfg["expansion_max_interaction"],
        n_jobs=fit_cfg["n_jobs"],
    )
    evals_after_fit = counter.n_evals
    t_fit = time.perf_counter() - t0

    prod_step = sampler.tuned_step_size or fit_cfg["step_size"]
    t0 = time.perf_counter()
    chains_u, chains_y = sampler.sample_production(
        num_steps=prod_cfg["num_steps"],
        burn_in=prod_cfg["burn_in"],
        n_chains=prod_cfg["n_chains"],
        method=prod_cfg["method"],
        hmc_steps=prod_cfg["hmc_steps"],
        step_size=prod_step,
        tune=prod_cfg["tune"],
        n_jobs=prod_cfg["n_jobs"],
        return_chains=True,
    )
    t_prod = time.perf_counter() - t0
    evals_after_prod = counter.n_evals

    flat_u = chains_u.reshape(-1, target_obj.dim)
    chain_diags = mcmc_diagnostics(chains_u)
    post_metrics = _compute_posterior_metrics(flat_u, ref_samples)

    ev_results = {}
    for ev_key, ev_label, kw in [
        ("basis_psis_ris", "BASILAR (PSIS-RIS)", dict(method="psis_ris")),
        ("basis_truncated_ris", "BASILAR (Truncated RIS)", dict(method="truncated_ris", hpd_fraction=0.80)),
        ("basis_bridge", "BASILAR (Bridge)", dict(method="bridge", n_bridge_samples=300)),
        ("basis_surrogate", "BASILAR (Surrogate)", dict(method="surrogate")),
    ]:
        evals_before_ev = counter.n_evals
        t_ev0 = time.perf_counter()
        log_z, log_z_err, diags = sampler.estimate_evidence(
            chains_u, chains_y, return_diagnostics=True, **kw
        )
        t_ev = time.perf_counter() - t_ev0
        extra_ev = counter.n_evals - evals_before_ev
        total_evals = evals_after_prod + extra_ev
        total_time = t_fit + t_prod + t_ev
        bias = float(log_z - target_obj.log_z_true)
        ev_results[ev_key] = {
            "label": ev_label,
            "library": "basis",
            "log_z": float(log_z),
            "log_z_err": float(log_z_err),
            "log_z_true": float(target_obj.log_z_true),
            "log_z_bias": bias,
            "abs_log_z_bias": abs(bias),
            "z_score": float(bias / log_z_err) if log_z_err > 0 else None,
            "n_evals": int(total_evals),
            "n_evals_fit": int(evals_after_fit),
            "n_evals_prod": int(evals_after_prod - evals_after_fit),
            "n_evals_ev": int(extra_ev),
            "wall_time_s": float(total_time),
            "t_fit_s": float(t_fit),
            "t_prod_s": float(t_prod),
            "t_ev_s": float(t_ev),
            "final_r2": float(hist[-1]["r2"]),
            "num_basis": int(sampler.surrogate.J),
            "pareto_k": float(diags.get("pareto_k", 0.0)),
            "posterior_ess": float(np.min(chain_diags["ess"])),
            "r_hat_max": float(np.max(chain_diags["r_hat"])),
            **post_metrics,
        }

    return ev_results, flat_u


def _run_dynesty_benchmark(target_obj: Composite8DTarget, ref_samples: np.ndarray, sample_method: str, key: str, label: str):
    cfg = BENCHMARK_CONFIG["nested_samplers"][key]
    counter = EvalCounter(target_obj)
    rstate = np.random.default_rng(BENCHMARK_CONFIG["seed"])

    t0 = time.perf_counter()
    ns = dynesty.NestedSampler(
        counter,
        lambda u: u,
        ndim=target_obj.dim,
        nlive=cfg["nlive"],
        bound=cfg["bound"],
        sample=sample_method,
        rstate=rstate,
    )
    ns.run_nested(dlogz=cfg["dlogz"], print_progress=False)
    wall_time = time.perf_counter() - t0

    res = ns.results
    log_z = float(res.logz[-1])
    log_z_err = float(res.logzerr[-1])
    weights = res.importance_weights()
    ess = float(1.0 / np.sum(weights ** 2))
    eq_samples = res.samples_equal(rstate=np.random.default_rng(BENCHMARK_CONFIG["seed"]))
    post_metrics = _compute_posterior_metrics(eq_samples, ref_samples)
    bias = float(log_z - target_obj.log_z_true)

    return {
        "label": label,
        "library": "dynesty",
        "log_z": log_z,
        "log_z_err": log_z_err,
        "log_z_true": float(target_obj.log_z_true),
        "log_z_bias": bias,
        "abs_log_z_bias": abs(bias),
        "z_score": float(bias / log_z_err) if log_z_err > 0 else None,
        "n_evals": int(counter.n_evals),
        "wall_time_s": float(wall_time),
        "posterior_ess": ess,
        **post_metrics,
    }, eq_samples


def _run_nautilus_benchmark(target_obj: Composite8DTarget, ref_samples: np.ndarray):
    cfg = BENCHMARK_CONFIG["nested_samplers"]["nautilus"]
    counter = EvalCounter(target_obj)

    t0 = time.perf_counter()
    ns = nautilus.Sampler(
        lambda u: u,
        counter,
        n_dim=target_obj.dim,
        n_live=cfg["n_live"],
        seed=BENCHMARK_CONFIG["seed"],
    )
    ns.run(f_live=cfg["f_live"], verbose=False)
    wall_time = time.perf_counter() - t0

    log_z = float(ns.log_z)
    ess = float(ns.effective_sample_size())
    log_z_err = float(1.0 / np.sqrt(max(ess, 1.0)))
    eq_samples, _, _ = ns.posterior(equal_weight=True)
    post_metrics = _compute_posterior_metrics(eq_samples, ref_samples)
    bias = float(log_z - target_obj.log_z_true)

    return {
        "label": "Nautilus (NN-INS)",
        "library": "nautilus-sampler",
        "log_z": log_z,
        "log_z_err": log_z_err,
        "log_z_true": float(target_obj.log_z_true),
        "log_z_bias": bias,
        "abs_log_z_bias": abs(bias),
        "z_score": float(bias / log_z_err) if log_z_err > 0 else None,
        "n_evals": int(counter.n_evals),
        "wall_time_s": float(wall_time),
        "posterior_ess": ess,
        **post_metrics,
    }, eq_samples


def _run_nessai_benchmark(target_obj: Composite8DTarget, ref_samples: np.ndarray):
    cfg = BENCHMARK_CONFIG["nested_samplers"]["nessai"]
    logging.getLogger("nessai").setLevel(logging.WARNING)
    counter = EvalCounter(target_obj)

    class Uniform8DNessaiModel(NessaiModel):
        def __init__(self):
            self.names = [f"u{i}" for i in range(target_obj.dim)]
            self.bounds = {n: [0.0, 1.0] for n in self.names}

        def log_prior(self, x):
            log_p = np.zeros(x.size, dtype=float)
            for n in self.names:
                out = (x[n] < 0.0) | (x[n] > 1.0)
                log_p[out] = -np.inf
            return log_p

        def log_likelihood(self, x):
            arr = np.column_stack([x[n] for n in self.names])
            return np.array([counter(row) for row in arr], dtype=float)

    with tempfile.TemporaryDirectory() as tmpdir:
        t0 = time.perf_counter()
        fs = FlowSampler(
            Uniform8DNessaiModel(),
            output=tmpdir,
            nlive=cfg["nlive"],
            stopping=cfg["stopping"],
            seed=BENCHMARK_CONFIG["seed"],
            plot=False,
            pytorch_threads=cfg["pytorch_threads"],
            close_pool=True,
        )
        fs.run(plot=False, save=False)
        wall_time = time.perf_counter() - t0

        log_z = float(fs.ns.log_evidence)
        log_z_err = float(fs.ns.log_evidence_error)
        post_struct = fs.posterior_samples
        eq_samples = np.column_stack([post_struct[f"u{i}"] for i in range(target_obj.dim)])

    post_metrics = _compute_posterior_metrics(eq_samples, ref_samples)
    bias = float(log_z - target_obj.log_z_true)

    return {
        "label": "nessai (Flow-NS)",
        "library": "nessai",
        "log_z": log_z,
        "log_z_err": log_z_err,
        "log_z_true": float(target_obj.log_z_true),
        "log_z_bias": bias,
        "abs_log_z_bias": abs(bias),
        "z_score": float(bias / log_z_err) if log_z_err > 0 else None,
        "n_evals": int(counter.n_evals),
        "wall_time_s": float(wall_time),
        "posterior_ess": float(len(eq_samples)),
        **post_metrics,
    }, eq_samples


def _plot_comparison_figure(results_dict, samples_dict, ref_samples, log_z_true):
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(13.2, 9.8))
    gs = fig.add_gridspec(2, 2, hspace=0.33, wspace=0.25)

    order_keys = [
        "basis_psis_ris",
        "basis_truncated_ris",
        "basis_bridge",
        "dynesty_rwalk",
        "dynesty_rslice",
        "nautilus",
        "nessai",
    ]
    colors = {
        "basis_psis_ris": "#0072B2",
        "basis_truncated_ris": "#56B4E9",
        "basis_bridge": "#009E73",
        "dynesty_rwalk": "#D55E00",
        "dynesty_rslice": "#E69F00",
        "nautilus": "#CC79A7",
        "nessai": "#7F3C8D",
    }
    markers = {
        "basis_psis_ris": "o",
        "basis_truncated_ris": "D",
        "basis_bridge": "^",
        "dynesty_rwalk": "s",
        "dynesty_rslice": "P",
        "nautilus": "v",
        "nessai": "*",
    }

    # Panel (a): Log-Evidence vs Exact Ground Truth
    ax_a = fig.add_subplot(gs[0, 0])
    xp = np.arange(len(order_keys))
    for i, k in enumerate(order_keys):
        r = results_dict[k]
        ax_a.errorbar(
            xp[i], r["log_z"], yerr=r["log_z_err"],
            fmt=markers[k], color=colors[k], ms=7.5, capsize=4, lw=1.9,
        )
    ax_a.axhline(log_z_true, color="#111827", ls="--", lw=1.6, label=rf"Exact $\log Z_{{\mathrm{{true}}}} = {log_z_true:.4f}$")
    ax_a.axhspan(log_z_true - 0.1, log_z_true + 0.1, color="#111827", alpha=0.07, label=r"$\pm 0.1$ band")
    ax_a.set_xticks(xp)
    ax_a.set_xticklabels([results_dict[k]["label"].replace(" (", "\n(") for k in order_keys], fontsize=7.6)
    ax_a.set_ylabel(r"Estimated $\log \hat{Z}$")
    ax_a.set_title("(a) 8D Evidence Accuracy vs. Exact Ground Truth")
    ax_a.legend(loc="lower left", frameon=True, framealpha=0.9)
    ax_a.grid(True, axis="y", alpha=0.25)

    # Panel (b): Evidence Error vs Target Evaluations (Efficiency Pareto)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    for k in order_keys:
        r = results_dict[k]
        bias = max(r["abs_log_z_bias"], 1e-4)
        se = r["log_z_err"]
        ax_b.errorbar(
            r["n_evals"], bias, yerr=[[min(se, 0.85 * bias)], [se]],
            fmt=markers[k], color=colors[k], ms=8.0, capsize=3.5, lw=1.8,
            label=f"{r['label']} ({r['n_evals']:,})",
        )
    ax_b.axhline(0.1, color="#9CA3AF", ls=":", lw=1.0)
    ax_b.set_xlabel("Target Log-Likelihood Evaluations")
    ax_b.set_ylabel(r"$|\log \hat{Z} - \log Z_{\mathrm{true}}|$")
    ax_b.set_title("(b) Evidence Error vs. Likelihood Evaluation Budget")
    ax_b.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.9)
    ax_b.grid(True, which="both", alpha=0.25)

    # Panel (c): Evaluations & Wall-Clock Runtime Comparison
    ax_c = fig.add_subplot(gs[1, 0])
    comp_keys = ["basis_psis_ris", "basis_bridge", "dynesty_rwalk", "dynesty_rslice", "nautilus", "nessai"]
    xc = np.arange(len(comp_keys))
    evals_k = [results_dict[k]["n_evals"] / 1000.0 for k in comp_keys]
    times_s = [results_dict[k]["wall_time_s"] for k in comp_keys]
    w = 0.36
    b1 = ax_c.bar(xc - w / 2, evals_k, width=w, color="#0072B2", alpha=0.88, label="Target evals (thousands)")
    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    b2 = ax_c2.bar(xc + w / 2, times_s, width=w, color="#D55E00", alpha=0.85, label="Wall-clock runtime [s]")

    for bar, val in zip(b1, evals_k):
        ax_c.text(bar.get_x() + bar.get_width() / 2, val * 1.03, f"{val:.1f}k", ha="center", va="bottom", fontsize=7.3, color="#0072B2")
    for bar, val in zip(b2, times_s):
        ax_c2.text(bar.get_x() + bar.get_width() / 2, val * 1.03, f"{val:.1f}s", ha="center", va="bottom", fontsize=7.3, color="#D55E00")

    ax_c.set_ylim(0.0, max(evals_k) * 1.20)
    ax_c2.set_ylim(0.0, max(times_s) * 1.20)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([results_dict[k]["label"].replace(" (", "\n(") for k in comp_keys], fontsize=7.4)
    ax_c.set_ylabel("Target Evaluations [thousands]", color="#0072B2")
    ax_c2.set_ylabel("Wall-Clock Runtime [s]", color="#D55E00")
    ax_c.set_title("(c) Target Evaluations & Runtime Comparison")
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6, frameon=True, framealpha=0.9)
    ax_c.grid(True, axis="y", alpha=0.22)

    # Panel (d): 1D Marginal Posterior Overlays (u0 banana, u2 bimodal, u4 correlated)
    sub_gs = gs[1, 1].subgridspec(1, 3, wspace=0.22)
    marginals = [
        (0, r"$u_0$ (Skewed Banana)", (0.0, 0.80)),
        (2, r"$u_2$ (Bimodal 65/35)", (0.0, 1.0)),
        (4, r"$u_4$ (4D Correlated)", (0.15, 0.85)),
    ]
    overlay_cfg = [
        ("basis", "#0072B2", "-", 1.8, "BASILAR"),
        ("dynesty_rslice", "#E69F00", "--", 1.4, "dynesty"),
        ("nautilus", "#CC79A7", "-.", 1.4, "Nautilus"),
        ("nessai", "#7F3C8D", ":", 1.6, "nessai"),
    ]
    for idx_m, (dim_idx, m_title, xlim) in enumerate(marginals):
        ax_m = fig.add_subplot(sub_gs[0, idx_m])
        bins = np.linspace(xlim[0], xlim[1], 34)
        ax_m.hist(ref_samples[:, dim_idx], bins=bins, density=True, color="#E5E7EB", edgecolor="#9CA3AF", lw=0.6, label="Exact")
        for skey, col, ls, lw, slbl in overlay_cfg:
            ax_m.hist(
                samples_dict[skey][:, dim_idx], bins=bins, density=True,
                histtype="step", color=col, ls=ls, lw=lw, label=slbl,
            )
        ax_m.set_xlim(xlim)
        ax_m.set_yticks([])
        ax_m.set_xlabel(m_title, fontsize=8.3)
        if idx_m == 1:
            ax_m.set_title("(d) Marginal Posterior Recovery", fontsize=10.5, fontweight="bold", pad=10)
        if idx_m == 0:
            ax_m.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.9)

    fig.suptitle(
        "BASILAR vs. Nested Sampling on Non-Trivial 8D Composite Target",
        fontsize=12.5, fontweight="bold", y=0.97,
    )

    pdf_path = get_plot_path(OUTPUT_CATEGORY, "fig_basis_vs_nested_sampling.pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    png_path = save_fig(fig, OUTPUT_CATEGORY, "fig_basis_vs_nested_sampling.png", dpi=300)
    return png_path, pdf_path


def test_evidence_and_posterior_vs_nested_sampling_8d():
    """
    Compare BASILAR (PSIS-RIS, Truncated RIS, Meng-Wong Bridge, Surrogate) against
    three established Python nested sampling libraries (dynesty [rwalk & rslice],
    nautilus-sampler, and nessai) on a non-trivial 8D target with exact ground-truth
    log Z and 20,000 exact i.i.d. reference posterior draws.
    """
    target_obj = Composite8DTarget()
    ref_samples = target_obj.sample_exact(
        BENCHMARK_CONFIG["n_reference_draws"],
        seed=BENCHMARK_CONFIG["seed"],
    )

    results = {}
    samples_by_lib = {}

    basis_res, basis_samples = _run_basis_benchmark(target_obj, ref_samples)
    results.update(basis_res)
    samples_by_lib["basis"] = basis_samples

    dyn_rw_res, dyn_rw_samp = _run_dynesty_benchmark(
        target_obj, ref_samples, "rwalk", "dynesty_rwalk", "dynesty (rwalk)"
    )
    results["dynesty_rwalk"] = dyn_rw_res
    samples_by_lib["dynesty_rwalk"] = dyn_rw_samp

    dyn_rs_res, dyn_rs_samp = _run_dynesty_benchmark(
        target_obj, ref_samples, "rslice", "dynesty_rslice", "dynesty (rslice)"
    )
    results["dynesty_rslice"] = dyn_rs_res
    samples_by_lib["dynesty_rslice"] = dyn_rs_samp

    naut_res, naut_samp = _run_nautilus_benchmark(target_obj, ref_samples)
    results["nautilus"] = naut_res
    samples_by_lib["nautilus"] = naut_samp

    ness_res, ness_samp = _run_nessai_benchmark(target_obj, ref_samples)
    results["nessai"] = ness_res
    samples_by_lib["nessai"] = ness_samp

    print(
        f"\n=== 8D Composite Target Comparison (log Z_true = {target_obj.log_z_true:.4f}) ===\n"
        f"{'Method':22s} | {'log Z':>9s} | {'SE':>6s} | {'Bias':>8s} | {'Evals':>8s} | {'Time(s)':>7s} | {'ESS':>7s} | {'MaxMeanErr':>10s} | {'W1_mean':>7s}"
    )
    print("-" * 106)
    for k in (
        "basis_psis_ris",
        "basis_truncated_ris",
        "basis_bridge",
        "basis_surrogate",
        "dynesty_rwalk",
        "dynesty_rslice",
        "nautilus",
        "nessai",
    ):
        r = results[k]
        print(
            f"{r['label']:22s} | {r['log_z']:9.4f} | {r['log_z_err']:6.4f} | {r['log_z_bias']:+8.4f} | "
            f"{r['n_evals']:8d} | {r['wall_time_s']:7.2f} | {r['posterior_ess']:7.0f} | "
            f"{r['max_mean_err']:10.4f} | {r['mean_wasserstein_1d']:7.4f}"
        )

    for k in (
        "basis_psis_ris",
        "basis_truncated_ris",
        "basis_bridge",
        "dynesty_rwalk",
        "dynesty_rslice",
        "nautilus",
        "nessai",
    ):
        r = results[k]
        assert r["abs_log_z_bias"] < 0.35, f"{k} bias too large: {r['log_z_bias']:+.4f}"
        assert r["max_mean_err"] < 0.05, f"{k} posterior mean error too large: {r['max_mean_err']:.4f}"

    png_path, pdf_path = _plot_comparison_figure(
        results, samples_by_lib, ref_samples, target_obj.log_z_true
    )

    summary_path = save_json_summary(
        OUTPUT_CATEGORY,
        "nested_sampling_comparison_results.json",
        {
            "configuration": BENCHMARK_CONFIG,
            "optional_unavailable_packages": _check_optional_packages(),
            "ground_truth": {
                "log_z_true": float(target_obj.log_z_true),
                "log_z1_banana": float(target_obj.log_z1),
                "log_z2_bimodal": float(target_obj.log_z2),
                "log_z3_toeplitz": float(target_obj.log_z3),
                "ref_mean": np.mean(ref_samples, axis=0).tolist(),
                "ref_std": np.std(ref_samples, axis=0).tolist(),
            },
            "results": results,
            "artifacts": {
                "summary_json": "nested_sampling_comparison_results.json",
                "figure_png": os.path.basename(png_path),
                "figure_pdf": os.path.basename(pdf_path),
            },
        },
    )
    assert os.path.exists(summary_path) and os.path.getsize(summary_path) > 0
    assert os.path.exists(pdf_path) and os.path.getsize(pdf_path) > 0

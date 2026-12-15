import time
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.special import erf
from scipy.stats import wasserstein_distance

from basilar import FlowSurrogate, LegendreBasis, Sampler
from basilar.utils import mcmc_diagnostics
from tests.plot_utils import save_fig, save_json_summary
from tests.test_nested_sampling_comparison import (
    Composite8DTarget,
    EvalCounter,
    _compute_posterior_metrics,
)


def _make_16d_curved_banana():
    """
    16D coupled non-axis-aligned banana + correlated normal target on [0, 1]^16
    with exact analytical log Z_true.
    """
    d = 16
    sigma_x = 0.14
    sigma_y = 0.09
    b_curv = 0.35
    inv_2sx2 = 0.5 / (sigma_x ** 2)
    inv_2sy2 = 0.5 / (sigma_y ** 2)
    norm_y = np.sqrt(2.0 * np.pi) * sigma_y

    def _pair_integrand(x):
        dx = x - 0.35
        lx = -inv_2sx2 * (dx ** 2) - 1.5 * (dx ** 3)
        mu_x = 0.28 + b_curv * (x ** 2)
        ym = 0.5 * (
            erf((1.0 - mu_x) / (np.sqrt(2.0) * sigma_y))
            - erf((0.0 - mu_x) / (np.sqrt(2.0) * sigma_y))
        )
        return float(np.exp(lx) * norm_y * ym)

    z_pair, _ = quad(_pair_integrand, 0.0, 1.0, epsabs=1e-11, epsrel=1e-11)
    log_z_true = float((d // 2) * np.log(z_pair))

    def target(u):
        x = u[0::2]
        y = u[1::2]
        dx = x - 0.35
        lx = np.sum(-inv_2sx2 * (dx ** 2) - 1.5 * (dx ** 3))
        mu_x = 0.28 + b_curv * (x ** 2)
        ly = np.sum(-inv_2sy2 * ((y - mu_x) ** 2))
        return float(lx + ly)

    return target, log_z_true


def _run_case(name, target_obj, log_z_true, ref_samples, sampler, fit_kw, prod_kw, ev_methods):
    counter = EvalCounter(target_obj)
    sampler.log_likelihood = counter

    t0 = time.perf_counter()
    hist = sampler.fit_surrogate(**fit_kw)
    t_fit = time.perf_counter() - t0
    evals_fit = counter.n_evals

    prod_step = sampler.tuned_step_size or fit_kw.get("step_size", 0.1)
    p_kw = dict(prod_kw)
    p_kw.setdefault("step_size", prod_step)
    t0 = time.perf_counter()
    chains_u, chains_y = sampler.sample_production(**p_kw)
    t_prod = time.perf_counter() - t0
    evals_prod = counter.n_evals - evals_fit

    flat_u = chains_u.reshape(-1, sampler.dimension)
    cd = mcmc_diagnostics(chains_u)
    post = _compute_posterior_metrics(flat_u, ref_samples) if ref_samples is not None else {}

    out = {
        "name": name,
        "dimension": int(sampler.dimension),
        "n_adapt_iters": int(hist[-1]["iteration"]),
        "final_r2": float(hist[-1]["r2"]),
        "t_fit_s": float(t_fit),
        "t_prod_s": float(t_prod),
        "n_evals_fit": int(evals_fit),
        "n_evals_prod": int(evals_prod),
        "r_hat_max": float(np.max(cd["r_hat"])),
        "ess_min": float(np.min(cd["ess"])),
        "posterior": post,
        "evidence": {},
    }

    for ev_key, kw in ev_methods:
        before = counter.n_evals
        t0 = time.perf_counter()
        lz, lerr, diags = sampler.estimate_evidence(
            chains_u, chains_y, return_diagnostics=True, **kw
        )
        t_ev = time.perf_counter() - t0
        extra = counter.n_evals - before
        out["evidence"][ev_key] = {
            "log_z": float(lz),
            "log_z_err": float(lerr),
            "log_z_true": float(log_z_true),
            "abs_bias": float(abs(lz - log_z_true)),
            "pareto_k": float(diags.get("pareto_k", 0.0)),
            "ess_weights": float(diags.get("ess_weights", np.nan)),
            "n_extra_evals": int(extra),
            "t_ev_s": float(t_ev),
            "total_evals": int(evals_fit + evals_prod + extra),
            "total_wall_time_s": float(t_fit + t_prod + t_ev),
        }

    return out


def test_flow_vs_basis_comparison():
    target_8d = Composite8DTarget()
    ref_8d = target_8d.sample_exact(n_samples=15000, seed=2026)

    ev_basis = [
        ("psis_ris", dict(method="psis_ris")),
        ("truncated_ris", dict(method="truncated_ris", hpd_fraction=0.80)),
        ("bridge", dict(method="bridge", n_bridge_samples=300)),
    ]
    ev_flow = ev_basis + [
        ("forward_is", dict(method="forward_is", n_is_samples=300)),
    ]

    results_8d = {}

    # 1. BasisSurrogate (Hyperbolic Cross + Adaptive OMP)
    basis_8d = LegendreBasis(
        dimension=8, max_degree=6, index_type="hyperbolic_cross", q_norm=0.70, max_interaction=2
    )
    results_8d["basis_hc"] = _run_case(
        "Basis (HC + Adaptive)",
        target_8d,
        target_8d.log_z_true,
        ref_8d,
        Sampler(target_8d, basis_8d, lmbda=1e-4, seed=2026),
        dict(
            num_samples=400,
            max_iters=10,
            method="hmc",
            hmc_steps=6,
            step_size=0.02,
            expansion_strategy="adaptive",
            expansion_patience=3,
            expansion_max_add=16,
            expansion_max_interaction=2,
        ),
        dict(num_steps=300, burn_in=150, n_chains=4, method="hmc", hmc_steps=6, tune=True, return_chains=True),
        ev_basis,
    )

    # 2. Pure FlowSurrogate (Option C: hybrid_flow = NeuTra HMC + IMH)
    flow_8d = FlowSurrogate(
        dimension=8,
        n_transforms=4,
        n_neurons=32,
        num_bins=6,
        epochs_init=60,
        epochs_step=25,
        kl_weight=0.10,
        lr=5e-3,
        seed=2026,
    )
    results_8d["flow_hybrid"] = _run_case(
        "FlowSurrogate (Option C: hybrid_flow)",
        target_8d,
        target_8d.log_z_true,
        ref_8d,
        Sampler(target_8d, surrogate=flow_8d, seed=2026),
        dict(num_samples=400, max_iters=8, method="hybrid_flow", hmc_steps=5, step_size=0.25),
        dict(num_steps=300, burn_in=100, n_chains=4, method="hybrid_flow", hmc_steps=5, tune=True, return_chains=True),
        ev_flow,
    )

    # 3. FlowSurrogate + z-space Additive Legendre ResidualBasis
    res_basis_8d = LegendreBasis(dimension=8, max_degree=2, index_type="additive")
    flow_res_8d = FlowSurrogate(
        dimension=8,
        n_transforms=4,
        n_neurons=32,
        num_bins=6,
        epochs_init=60,
        epochs_step=25,
        kl_weight=0.10,
        lr=5e-3,
        residual_basis=res_basis_8d,
        residual_lmbda=1.0,
        seed=2026,
    )
    results_8d["flow_plus_z_basis"] = _run_case(
        "Flow + z-Basis (Option C)",
        target_8d,
        target_8d.log_z_true,
        ref_8d,
        Sampler(target_8d, surrogate=flow_res_8d, seed=2026),
        dict(num_samples=400, max_iters=8, method="hybrid_flow", hmc_steps=5, step_size=0.25),
        dict(num_steps=300, burn_in=100, n_chains=4, method="hybrid_flow", hmc_steps=5, tune=True, return_chains=True),
        ev_flow,
    )

    # 4. Pure FlowSurrogate with Option A (u-space HMC) for speed/accuracy comparison
    flow_8d_optA = FlowSurrogate(
        dimension=8,
        n_transforms=4,
        n_neurons=32,
        num_bins=6,
        epochs_init=60,
        epochs_step=25,
        kl_weight=0.10,
        lr=5e-3,
        seed=2026,
    )
    results_8d["flow_u_hmc"] = _run_case(
        "FlowSurrogate (Option A: u-HMC)",
        target_8d,
        target_8d.log_z_true,
        ref_8d,
        Sampler(target_8d, surrogate=flow_8d_optA, seed=2026),
        dict(num_samples=400, max_iters=8, method="hmc", hmc_steps=4, step_size=0.03),
        dict(num_steps=150, burn_in=60, n_chains=4, method="hmc", hmc_steps=4, tune=True, return_chains=True),
        ev_flow,
    )

    # 5. 16D Curved Banana comparison (Basis Additive vs Flow + z-Basis)
    t16, lz16 = _make_16d_curved_banana()
    results_16d = {}
    results_16d["basis_additive"] = _run_case(
        "Basis (16D Additive)",
        t16,
        lz16,
        None,
        Sampler(t16, LegendreBasis(16, max_degree=3, index_type="additive"), lmbda=1e-4, seed=42),
        dict(num_samples=320, max_iters=8, method="hmc", hmc_steps=4, step_size=0.03),
        dict(num_steps=250, burn_in=100, n_chains=4, method="hmc", hmc_steps=4, tune=True, return_chains=True),
        ev_basis,
    )
    flow_16d = FlowSurrogate(
        dimension=16,
        n_transforms=4,
        n_neurons=32,
        num_bins=6,
        epochs_init=60,
        epochs_step=25,
        kl_weight=0.10,
        lr=5e-3,
        residual_basis=LegendreBasis(16, max_degree=2, index_type="additive"),
        residual_lmbda=1.0,
        seed=42,
    )
    results_16d["flow_plus_z_basis"] = _run_case(
        "Flow + z-Basis (16D)",
        t16,
        lz16,
        None,
        Sampler(t16, surrogate=flow_16d, seed=42),
        dict(num_samples=320, max_iters=8, method="hybrid_flow", hmc_steps=5, step_size=0.25),
        dict(num_steps=250, burn_in=100, n_chains=4, method="hybrid_flow", hmc_steps=5, tune=True, return_chains=True),
        ev_flow,
    )

    # Assertions confirming both accuracy and stability
    for key, rec in results_8d.items():
        assert np.isfinite(rec["evidence"]["bridge"]["log_z"])
        assert rec["evidence"]["bridge"]["abs_bias"] < 0.35, f"{key} bridge bias too high"
    assert results_16d["flow_plus_z_basis"]["evidence"]["bridge"]["abs_bias"] < 0.50

    save_json_summary(
        "flow_comparison",
        "flow_vs_basis_results.json",
        {"composite_8d": results_8d, "banana_16d": results_16d},
    )

    # Plot summary figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=140)
    labels = [results_8d[k]["name"] for k in results_8d]
    x = np.arange(len(labels))
    w1 = [results_8d[k]["posterior"]["mean_wasserstein_1d"] for k in results_8d]
    bm = [results_8d[k]["posterior"]["bimodal_mode1_fraction"] for k in results_8d]
    bias_br = [results_8d[k]["evidence"]["bridge"]["abs_bias"] for k in results_8d]
    bias_ris = [results_8d[k]["evidence"]["psis_ris"]["abs_bias"] for k in results_8d]

    ax1.bar(x - 0.18, bias_ris, width=0.35, label="|logZ_PSIS-RIS - true|")
    ax1.bar(x + 0.18, bias_br, width=0.35, label="|logZ_Bridge - true|")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax1.set_ylabel("Absolute Evidence Bias (nats)")
    ax1.set_title("Composite 8D Evidence Accuracy")
    ax1.legend(fontsize=8)

    ax2.bar(x - 0.18, w1, width=0.35, label="Mean 1D Wasserstein")
    ax2.axhline(0.0, color="gray", lw=0.5)
    ax2_r = ax2.twinx()
    ax2_r.plot(x, bm, "o--", color="#d62728", label="Mode-1 fraction (true=0.65)")
    ax2_r.axhline(0.65, color="#d62728", ls=":", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax2.set_ylabel("Mean 1D Wasserstein")
    ax2_r.set_ylabel("Bimodal Mode-1 Fraction")
    ax2.set_title("Composite 8D Posterior Fidelity")
    save_fig(fig, "flow_comparison", "flow_vs_basis_summary.png")

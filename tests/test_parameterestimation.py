import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaln, logsumexp
from scipy.stats import multivariate_normal

from basilar.basis import LegendreBasis
from basilar.priors import Prior
from basilar.sampler import Sampler
from basilar.utils import mcmc_diagnostics
from tests.plot_utils import corner_plot, save_fig, save_json_summary


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _evaluate_all_evidence_methods(
    sampler,
    samples_u,
    target_y,
    n_bridge_active=300,
    hpd_fraction=0.80,
    seed=42,
):
    """
    Evaluate and time all supported evidence estimators on a fitted Sampler.

    Returns an ordered dict mapping method label -> dict with keys:
        logz, err, diag, elapsed_s
    """
    configs = [
        ("surrogate", dict(method="surrogate")),
        ("ris", dict(method="ris")),
        ("psis_ris", dict(method="psis_ris")),
        ("truncated_ris", dict(method="truncated_ris", hpd_fraction=hpd_fraction)),
        ("bridge (0 eval)", dict(method="bridge", n_bridge_samples=0, seed=seed)),
        (
            f"bridge ({n_bridge_active} eval)",
            dict(method="bridge", n_bridge_samples=n_bridge_active, seed=seed),
        ),
    ]
    results = {}
    for label, kwargs in configs:
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            logz, err, diag = sampler.estimate_evidence(
                samples_u, target_y, return_diagnostics=True, **kwargs
            )
        elapsed = time.perf_counter() - t0
        results[label] = {
            "logz": float(logz),
            "err": float(err),
            "diag": diag,
            "elapsed_s": float(elapsed),
        }
    return results


def _plot_evidence_comparison(ax, results, logz_true, title="Evidence Estimator Comparison", extra_refs=None):
    """Plot log Z estimates (+/- 1 sigma) across methods against exact/reference log Z."""
    labels = list(results.keys())
    vals = [results[k]["logz"] for k in labels]
    errs = [results[k]["err"] for k in labels]
    colors = ["#7f7f7f", "#d62728", "#9467bd", "#2ca02c", "#1f77b4", "#17becf", "#ff7f0e"]

    x = np.arange(len(labels))
    ax.axhline(logz_true, color="black", ls="--", lw=1.6, label=f"Reference ({logz_true:.2f})")
    if extra_refs:
        for ref_label, ref_val, ref_col in extra_refs:
            ax.axhline(ref_val, color=ref_col, ls=":", lw=1.4, label=f"{ref_label} ({ref_val:.2f})")

    for i in range(len(labels)):
        c = colors[i % len(colors)]
        ax.errorbar(
            x[i],
            vals[i],
            yerr=errs[i],
            fmt="o",
            color=c,
            markersize=6.5,
            capsize=4,
            lw=1.7,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lb.replace(" ", "\n") for lb in labels], fontsize=7.5)
    ax.set_ylabel(r"Estimated $\log \hat{Z}$")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7.5, loc="best")
    ax.grid(True, alpha=0.25)


# ---------------------------------------------------------------------------
# 1. 10D Nonlinear Noisy Signal Parameter Estimation (Sinusoids + Pulse)
# ---------------------------------------------------------------------------


def _ten_param_signal(theta, t_arr):
    """Damped sinusoid + persistent sinusoid + Gaussian pulse (10 nonlinear parameters)."""
    a1, tau1, f1, phi1, a2, f2, phi2, b_amp, t0, width = theta
    return (
        a1 * np.exp(-t_arr / tau1) * np.sin(2.0 * np.pi * f1 * t_arr + phi1)
        + a2 * np.sin(2.0 * np.pi * f2 * t_arr + phi2)
        + b_amp * np.exp(-0.5 * ((t_arr - t0) / width) ** 2)
    )


class _GaussianResidualLogLikelihood:
    """Module-level (picklable) Gaussian residual log-likelihood for multiprocessing chains."""

    def __init__(self, t_arr, y_obs, sigma):
        self.t = t_arr
        self.y_obs = y_obs
        self.sigma = sigma
        self.log_norm = -0.5 * len(t_arr) * np.log(2.0 * np.pi * sigma**2)

    def __call__(self, theta):
        r = (self.y_obs - _ten_param_signal(theta, self.t)) / self.sigma
        return self.log_norm - 0.5 * float(r @ r)


def test_real_data_parameter_estimation_noisy_model():
    """
    End-to-end 10-parameter estimation on synthetic noisy observations of a
    strongly nonlinear signal:
        y(t) = A1 exp(-t/tau1) sin(2 pi f1 t + phi1) + A2 sin(2 pi f2 t + phi2)
               + B exp(-(t - t0)^2 / (2 w^2))
    with a Gaussian residual log-likelihood and uniform priors.

    Validates posterior moments, correlations, reduced chi-squared, R-hat/ESS,
    timing, and evidence estimation across all methods (surrogate, RIS, PSIS-RIS,
    Truncated RIS, Bridge Sampling, and high-resolution QMC + RIS).
    """
    rng = np.random.default_rng(2026)
    t = np.linspace(0.0, 4.0, 120)
    names = ["A1", "tau1", "f1", "phi1", "A2", "f2", "phi2", "B", "t0", "w"]
    labels = [
        r"$A_1$", r"$\tau_1$", r"$f_1$", r"$\phi_1$", r"$A_2$",
        r"$f_2$", r"$\phi_2$", r"$B$", r"$t_0$", r"$w$",
    ]
    theta_true = np.array([1.5, 2.0, 1.2, 0.6, 0.7, 2.7, -0.9, 1.1, 2.3, 0.25])
    bounds = np.array([
        [1.10, 1.75], [1.40, 3.00], [1.165, 1.230], [0.40, 0.85], [0.57, 0.79],
        [2.672, 2.726], [-1.20, -0.45], [0.75, 1.40], [2.23, 2.39], [0.14, 0.32],
    ])
    dim = len(theta_true)
    sigma_noise = 0.2

    y_obs = _ten_param_signal(theta_true, t) + rng.normal(0.0, sigma_noise, size=len(t))
    log_lik = _GaussianResidualLogLikelihood(t, y_obs, sigma_noise)

    # Independent reference: least-squares MLE + Laplace (Fisher) covariance at the MLE
    lsq = least_squares(
        lambda th: (y_obs - _ten_param_signal(th, t)) / sigma_noise,
        theta_true,
        bounds=(bounds[:, 0], bounds[:, 1]),
        x_scale="jac",
    )
    theta_mle = lsq.x
    jac = lsq.jac
    laplace_cov = np.linalg.inv(jac.T @ jac)
    laplace_std = np.sqrt(np.diag(laplace_cov))
    laplace_corr = laplace_cov / np.outer(laplace_std, laplace_std)
    _, logdet = np.linalg.slogdet(2.0 * np.pi * laplace_cov)
    logz_laplace = log_lik(theta_mle) + 0.5 * logdet - np.sum(np.log(bounds[:, 1] - bounds[:, 0]))

    prior = Prior.from_distributions(
        [("uniform", lo, hi) for lo, hi in bounds], names=names
    )

    np.random.seed(1234)
    basis = LegendreBasis(dimension=dim, max_degree=2, index_type="total_degree")
    sampler = Sampler(log_lik, basis, prior=prior, lmbda=1e-5)

    t0 = time.perf_counter()
    history = sampler.fit_surrogate(
        num_samples=200,
        max_iters=15,
        method="hmc",
        hmc_steps=10,
        step_size=0.01,
        tau_Z=1e-2,
        tau_alpha=1e-2,
        tau_R2=0.95,
        patience_window=3,
        expansion_patience=100,
    )
    t_adapt = time.perf_counter() - t0

    t1 = time.perf_counter()
    chains_u, chains_y = sampler.sample_production(
        num_steps=1500,
        method="hmc",
        hmc_steps=12,
        step_size=0.03,
        n_chains=4,
        n_jobs=4,
        burn_in=400,
        tune=True,
        return_chains=True,
    )
    t_prod = time.perf_counter() - t1

    # 1. Surrogate, runtime & mixing quality
    assert history[-1]["r2"] > 0.95
    assert t_adapt < 60.0
    assert t_prod < 120.0
    diags = mcmc_diagnostics(chains_u)
    assert np.max(diags["r_hat"]) < 1.2, diags["r_hat"]
    assert np.min(diags["ess"]) > 40.0, diags["ess"]

    prod_u = chains_u.reshape(-1, dim)
    prod_y = chains_y.ravel()
    theta_post = sampler.map_u_to_theta(prod_u)
    post_mean = np.mean(theta_post, axis=0)
    post_std = np.std(theta_post, axis=0)
    post_corr = np.corrcoef(theta_post, rowvar=False)

    # 2. Posterior agrees with the Laplace reference and covers the truth
    assert np.all(np.abs(post_mean - theta_mle) / laplace_std < 0.75), (post_mean - theta_mle) / laplace_std
    assert np.all((post_std > 0.7 * laplace_std) & (post_std < 1.4 * laplace_std)), post_std / laplace_std
    assert np.max(np.abs(post_corr - laplace_corr)) < 0.3
    z_true = np.abs(post_mean - theta_true) / post_std
    assert np.all(z_true < 3.0), z_true

    fit_mean = _ten_param_signal(post_mean, t)
    chi2_red = np.sum(((y_obs - fit_mean) / sigma_noise) ** 2) / (len(t) - dim)
    assert 0.6 < chi2_red < 1.5

    # 3. Ground-truth evidence by importance sampling from an inflated Laplace Gaussian
    log_vol = np.sum(np.log(bounds[:, 1] - bounds[:, 0]))
    q_ref = multivariate_normal(theta_mle, 1.5**2 * laplace_cov)
    x_is = q_ref.rvs(40000, random_state=7)
    in_box = np.all((x_is >= bounds[:, 0]) & (x_is <= bounds[:, 1]), axis=1)
    log_w_is = np.array([log_lik(x) for x in x_is[in_box]]) - q_ref.logpdf(x_is[in_box])
    logz_is = float(logsumexp(log_w_is) - np.log(len(x_is)) - log_vol)
    assert abs(logz_is - logz_laplace) < 0.5

    # 4. Exhaustive evidence estimation across all methods (chain-aware 3D input)
    ev_results = _evaluate_all_evidence_methods(
        sampler, chains_u, chains_y, n_bridge_active=400, hpd_fraction=0.80, seed=42
    )
    for label, res in ev_results.items():
        assert np.isfinite(res["logz"]), f"{label} returned non-finite logZ"
        assert res["err"] >= 0.0

    # With Laplace-QMC auto normalization in 10D, RIS, PSIS-RIS, Truncated RIS, and
    # active Bridge Sampling should all accurately match the IS ground truth.
    for key, tol in [
        ("ris", 0.5),
        ("psis_ris", 0.5),
        ("truncated_ris", 0.5),
        ("bridge (400 eval)", 0.5),
    ]:
        assert abs(ev_results[key]["logz"] - logz_is) < tol, (
            key, ev_results[key]["logz"], logz_is
        )

    # Also compute high-resolution uniform QMC + RIS for comparison
    t_qmc0 = time.perf_counter()
    log_z_surr_hi = sampler.surrogate.compute_log_evidence(method="mc", n_mc=2**18)
    log_ratio = sampler.surrogate.evaluate(prod_u) - prod_y
    logz_qmc_ris = float(log_z_surr_hi - (logsumexp(log_ratio) - np.log(len(log_ratio))))
    norm_w = np.exp(log_ratio - logsumexp(log_ratio) + np.log(len(log_ratio)))
    logz_qmc_err = float(np.std(norm_w, ddof=1) / np.sqrt(len(norm_w)))
    ev_results["RIS (2^18 QMC)"] = {
        "logz": logz_qmc_ris,
        "err": logz_qmc_err,
        "diag": {},
        "elapsed_s": time.perf_counter() - t_qmc0,
    }
    assert np.isfinite(logz_qmc_ris) and logz_qmc_err < 0.2
    assert abs(logz_qmc_ris - logz_is) < 0.5, (logz_qmc_ris, logz_is)

    # Figure 1: data, posterior predictive bands, and residuals
    t_fine = np.linspace(0.0, 4.0, 400)
    sub_idx = rng.choice(len(theta_post), size=min(400, len(theta_post)), replace=False)
    preds = np.array([_ten_param_signal(th, t_fine) for th in theta_post[sub_idx]])
    q025, q16, q50, q84, q975 = np.percentile(preds, [2.5, 16, 50, 84, 97.5], axis=0)

    fig, (ax_data, ax_res) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]}
    )
    ax_data.fill_between(t_fine, q025, q975, color="#1f77b4", alpha=0.18, label="95% CI")
    ax_data.fill_between(t_fine, q16, q84, color="#1f77b4", alpha=0.35, label="68% CI")
    ax_data.plot(t_fine, q50, color="#1f77b4", lw=2.0, label="Posterior median")
    ax_data.plot(t_fine, _ten_param_signal(theta_true, t_fine), "k--", lw=1.4, label="True signal")
    ax_data.errorbar(t, y_obs, yerr=sigma_noise, fmt="o", ms=3, color="#d62728", alpha=0.8, label="Noisy data")
    ax_data.set_ylabel("y(t)")
    ax_data.set_title(
        "10-parameter fit: damped sinusoid + sinusoid + Gaussian pulse\n"
        f"$\\chi^2_\\nu={chi2_red:.2f}$ | adapt={t_adapt:.1f}s, prod={t_prod:.1f}s | "
        f"max $\\hat R$={np.max(diags['r_hat']):.3f}, min ESS={np.min(diags['ess']):.0f}"
    )
    ax_data.legend(loc="upper right", fontsize=8, ncol=3)
    ax_data.grid(alpha=0.25)
    ax_res.errorbar(t, y_obs - fit_mean, yerr=sigma_noise, fmt="o", ms=3, color="#2c3e50")
    ax_res.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax_res.set_xlabel("t")
    ax_res.set_ylabel("Residual")
    ax_res.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "parameter_estimation", "real_data_parameter_estimation.png")

    # Figure 2: Multi-method evidence & timing comparison
    fig, (ax_ev, ax_tm) = plt.subplots(1, 2, figsize=(13, 4.5))
    _plot_evidence_comparison(
        ax_ev,
        ev_results,
        logz_is,
        title="10D Signal: Evidence Across Methods",
        extra_refs=[("Laplace", logz_laplace, "#ff7f0e")],
    )
    ev_labels = list(ev_results.keys())
    ev_times_ms = [ev_results[k]["elapsed_s"] * 1e3 for k in ev_labels]
    xp = np.arange(len(ev_labels))
    ax_tm.bar(xp, ev_times_ms, color="#1f77b4", alpha=0.85)
    ax_tm.set_xticks(xp)
    ax_tm.set_xticklabels([lb.replace(" ", "\n") for lb in ev_labels], fontsize=7.5)
    ax_tm.set_ylabel("Wall-clock time (ms)")
    ax_tm.set_title("10D Evidence Estimator Runtime")
    ax_tm.grid(True, axis="y", alpha=0.25)
    fig.suptitle("10D Parameter Estimation: Evidence Accuracy & Speed", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "parameter_estimation", "real_data_parameter_estimation_evidence.png")

    # Figure 3: 10D corner plot vs. Laplace reference draws
    laplace_draws = rng.multivariate_normal(theta_mle, laplace_cov, size=len(theta_post))
    fig = corner_plot(
        theta_post,
        labels=labels,
        truths=theta_true,
        reference=laplace_draws,
        reference_label="Laplace (MLE + Fisher)",
        title="10-parameter posterior: BASILAR vs. Laplace approximation",
    )
    save_fig(fig, "parameter_estimation", "real_data_parameter_estimation_corner.png", dpi=110)

    save_json_summary(
        "parameter_estimation",
        "parameter_estimation_results.json",
        {
            "settings": {
                "dimension": dim,
                "basis": "LegendreBasis(max_degree=2, total_degree)",
                "num_samples": 350,
                "max_iters": 15,
                "method": "hmc",
                "hmc_steps": 6,
                "num_steps": 1000,
                "n_chains": 4,
                "burn_in": 250,
            },
            "metrics": {
                "t_adapt_s": float(t_adapt),
                "t_prod_s": float(t_prod),
                "final_r2": float(history[-1]["r2"]),
                "final_acceptance_rate": float(history[-1]["acceptance_rate"]),
                "r_hat_max": float(np.max(diags["r_hat"])),
                "ess_min": float(np.min(diags["ess"])),
                "log_z_is_ref": float(logz_is),
                "log_z_laplace_ref": float(logz_laplace),
                "evidence_methods": ev_results,
            },
        },
        merge_key="real_data_10d_signal",
    )


# ---------------------------------------------------------------------------
# 2. 5D Non-Sinusoidal Multimodal & Strongly Correlated Mixture Benchmark
# ---------------------------------------------------------------------------


def _build_correlated_block_cov(dim, sigmas, rhos):
    """Build a block-correlated positive-definite covariance matrix."""
    cov = np.diag(np.asarray(sigmas, dtype=float) ** 2)
    for k, rho in enumerate(rhos):
        i0, i1 = 2 * k, 2 * k + 1
        c = rho * sigmas[i0] * sigmas[i1]
        cov[i0, i1] = c
        cov[i1, i0] = c
    # Add cross-block correlation between (1, 2) and (3, 4) for richer structure
    if dim >= 4:
        c12 = 0.35 * sigmas[1] * sigmas[2]
        cov[1, 2] = cov[2, 1] = c12
    if dim >= 6:
        c34 = -0.35 * sigmas[3] * sigmas[4]
        cov[3, 4] = cov[4, 3] = c34
    return cov


class _MultimodalCorrelatedLogLikelihood:
    """
    Picklable 5D asymmetric trimodal correlated multivariate Gaussian mixture
    (non-sinusoidal) with distinct positive/negative off-diagonal correlations
    per mode.
    """

    def __init__(self, weights, means, covs):
        self.weights = np.asarray(weights, dtype=float)
        self.means = [np.asarray(m, dtype=float) for m in means]
        self.covs = [np.asarray(c, dtype=float) for c in covs]
        self.inv_covs = [np.linalg.inv(c) for c in self.covs]
        dim = len(self.means[0])
        self.log_norms = []
        for w, c in zip(self.weights, self.covs):
            _, logdet = np.linalg.slogdet(c)
            self.log_norms.append(
                float(np.log(w) - 0.5 * (dim * np.log(2.0 * np.pi) + logdet))
            )

    def __call__(self, theta):
        terms = []
        for ln, m, inv_c in zip(self.log_norms, self.means, self.inv_covs):
            d = theta - m
            terms.append(ln - 0.5 * float(d @ inv_c @ d))
        return float(logsumexp(terms))


def test_multimodal_correlated_mixture_5d():
    """
    Non-sinusoidal 5D parameter-estimation benchmark featuring:
    - 3 asymmetric modes (weights 0.45, 0.35, 0.20)
    - Strong positive & negative off-diagonal correlations (|rho| up to 0.75)
    - Exact i.i.d. ground-truth posterior samples & analytical log Z
    - Exhaustive multi-method evidence comparison (surrogate, RIS, PSIS-RIS,
      Truncated RIS, Bridge Sampling) demonstrating tail-safe estimators on
      multimodal degree-4 surrogates, plus timing checks.
    """
    dim = 5
    weights = np.array([0.45, 0.35, 0.20])
    means = [
        np.array([-0.55, -0.50, -0.40, -0.35, 0.30]),
        np.array([0.55, 0.50, 0.40, 0.35, -0.30]),
        np.array([-0.10, 0.60, -0.45, 0.50, 0.45]),
    ]
    covs = [
        _build_correlated_block_cov(dim, [0.45, 0.42, 0.45, 0.42, 0.45], [0.75, -0.70]),
        _build_correlated_block_cov(dim, [0.42, 0.45, 0.42, 0.45, 0.42], [-0.72, 0.68]),
        _build_correlated_block_cov(dim, [0.40, 0.40, 0.42, 0.40, 0.42], [0.65, 0.65]),
    ]

    lo_b, hi_b = -2.2, 2.2
    prior = Prior.from_distributions([("uniform", lo_b, hi_b)] * dim)
    log_lik = _MultimodalCorrelatedLogLikelihood(weights, means, covs)

    # Exact i.i.d. reference draws truncated to [-2.2, 2.2]^5 + exact log Z
    rng = np.random.default_rng(2027)
    n_ref = 35000
    comp_idx = rng.choice(len(weights), size=n_ref, p=weights)
    ref_all = np.empty((n_ref, dim), dtype=float)
    for k in range(len(weights)):
        mask = comp_idx == k
        ref_all[mask] = rng.multivariate_normal(means[k], covs[k], size=int(np.sum(mask)))
    in_box = np.all((ref_all >= lo_b) & (ref_all <= hi_b), axis=1)
    ref_box = ref_all[in_box]
    logz_true = float(np.log(np.mean(in_box)) - dim * np.log(hi_b - lo_b))

    np.random.seed(101)
    basis = LegendreBasis(dimension=dim, max_degree=4, index_type="total_degree")
    sampler = Sampler(log_lik, basis, prior=prior, lmbda=1e-4)

    t0 = time.perf_counter()
    history = sampler.fit_surrogate(
        num_samples=400,
        max_iters=15,
        method="hmc",
        hmc_steps=8,
        step_size=0.025,
        tau_Z=1e-2,
        tau_alpha=1e-2,
        tau_R2=0.92,
        patience_window=3,
        expansion_patience=30,
    )
    t_adapt = time.perf_counter() - t0

    t1 = time.perf_counter()
    chains_u, chains_y = sampler.sample_production(
        num_steps=1000,
        method="hmc",
        hmc_steps=8,
        step_size=0.035,
        n_chains=4,
        n_jobs=1,
        burn_in=250,
        tune=True,
        return_chains=True,
    )
    t_prod = time.perf_counter() - t1

    # 1. Surrogate fit & runtime bounds
    assert history[-1]["r2"] > 0.85
    assert history[-1]["acceptance_rate"] > 0.45
    assert t_adapt < 90.0
    assert t_prod < 90.0

    # 2. Multi-chain mixing & posterior recovery
    diags = mcmc_diagnostics(chains_u)
    assert np.max(diags["r_hat"]) < 1.35, diags["r_hat"]
    assert np.min(diags["ess"]) > 35.0, diags["ess"]

    samples_u = chains_u.reshape(-1, dim)
    samples_th = sampler.map_u_to_theta(samples_u)

    ref_mean = np.mean(ref_box, axis=0)
    ref_std = np.std(ref_box, axis=0)
    ref_corr = np.corrcoef(ref_box, rowvar=False)

    est_mean = np.mean(samples_th, axis=0)
    est_std = np.std(samples_th, axis=0)
    est_corr = np.corrcoef(samples_th, rowvar=False)

    ev_results_5d = _evaluate_all_evidence_methods(
        sampler, chains_u, chains_y, n_bridge_active=300, hpd_fraction=0.80, seed=42
    )
    save_json_summary(
        "parameter_estimation",
        "parameter_estimation_results.json",
        {
            "settings": {
                "dimension": dim,
                "basis": "LegendreBasis(max_degree=4, total_degree)",
                "num_samples": 400,
                "max_iters": 15,
                "method": "hmc",
                "hmc_steps": 8,
                "num_steps": 1000,
                "n_chains": 4,
                "burn_in": 250,
            },
            "metrics": {
                "t_adapt_s": float(t_adapt),
                "t_prod_s": float(t_prod),
                "final_r2": float(history[-1]["r2"]),
                "final_acceptance_rate": float(history[-1]["acceptance_rate"]),
                "r_hat_max": float(np.max(diags["r_hat"])),
                "ess_min": float(np.min(diags["ess"])),
                "max_mean_err": float(np.max(np.abs(est_mean - ref_mean))),
                "max_std_err": float(np.max(np.abs(est_std - ref_std))),
                "max_corr_err": float(np.max(np.abs(est_corr - ref_corr))),
                "log_z_true": float(logz_true),
                "evidence_methods": ev_results_5d,
            },
        },
        merge_key="multimodal_correlated_5d",
    )

    assert np.max(np.abs(est_mean - ref_mean)) < 0.25, est_mean - ref_mean
    assert np.max(np.abs(est_std - ref_std)) < 0.18, est_std - ref_std
    assert np.max(np.abs(est_corr - ref_corr)) < 0.22, np.max(np.abs(est_corr - ref_corr))

    # Mode weight recovery via nearest-mode classification
    def _mode_fractions(pts):
        dists = np.stack([np.sum((pts - m) ** 2, axis=1) for m in means], axis=1)
        assign = np.argmin(dists, axis=1)
        return np.array([np.mean(assign == k) for k in range(len(means))])

    ref_fracs = _mode_fractions(ref_box)
    est_fracs = _mode_fractions(samples_th)
    assert np.max(np.abs(est_fracs - ref_fracs)) < 0.12, (est_fracs, ref_fracs)

    # 3. Exhaustive evidence estimation across all methods
    ev_results = _evaluate_all_evidence_methods(
        sampler, chains_u, chains_y, n_bridge_active=300, hpd_fraction=0.80, seed=42
    )
    save_json_summary(
        "parameter_estimation",
        "parameter_estimation_results.json",
        {
            "settings": {
                "dimension": dim,
                "basis": "LegendreBasis(max_degree=4, total_degree)",
                "num_samples": 300,
                "max_iters": 15,
                "method": "hmc",
                "hmc_steps": 8,
                "num_steps": 1200,
                "n_chains": 4,
                "burn_in": 300,
            },
            "metrics": {
                "t_adapt_s": float(t_adapt),
                "t_prod_s": float(t_prod),
                "final_r2": float(history[-1]["r2"]),
                "final_acceptance_rate": float(history[-1]["acceptance_rate"]),
                "r_hat_max": float(np.max(diags["r_hat"])),
                "ess_min": float(np.min(diags["ess"])),
                "max_mean_err": float(np.max(np.abs(est_mean - ref_mean))),
                "max_std_err": float(np.max(np.abs(est_std - ref_std))),
                "mode1_frac_err": float(abs(est_m1_frac - ref_m1_frac)),
                "log_z_true": float(logz_true),
                "evidence_methods": ev_results,
            },
        },
        merge_key="bimodal_banana_4d",
    )
    for label, res in ev_results.items():
        assert np.isfinite(res["logz"]), f"{label} non-finite"
        assert res["err"] >= 0.0

    # Tail-safe estimators (Truncated RIS and Bridge Sampling) must accurately
    # recover the exact log-evidence even if a high-degree polynomial overshoots in corners.
    for key, tol in [
        ("truncated_ris", 0.45),
        ("bridge (0 eval)", 0.45),
        ("bridge (300 eval)", 0.45),
    ]:
        assert abs(ev_results[key]["logz"] - logz_true) < tol, (
            key, ev_results[key]["logz"], logz_true
        )

    # Figure 1: 2x2 diagnostic summary (correlated multimodal projections, corr error, evidence)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))

    ax = axes[0, 0]
    ax.scatter(ref_box[:2500, 0], ref_box[:2500, 1], s=4, alpha=0.22, color="#1f77b4", label="Exact i.i.d.")
    ax.scatter(samples_th[:2500, 0], samples_th[:2500, 1], s=4, alpha=0.25, color="#d62728", label="BASILAR HMC")
    for k, m in enumerate(means):
        ax.plot(m[0], m[1], "k*", ms=9, label="Mode centers" if k == 0 else None)
    ax.set_title(r"Correlated Multimodal Pair ($\theta_0, \theta_1$)")
    ax.set_xlabel(r"$\theta_0$")
    ax.set_ylabel(r"$\theta_1$")
    ax.set_xlim(lo_b, hi_b)
    ax.set_ylim(lo_b, hi_b)
    ax.legend(fontsize=8, markerscale=1.8)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.scatter(ref_box[:2500, 2], ref_box[:2500, 3], s=4, alpha=0.22, color="#1f77b4", label="Exact i.i.d.")
    ax.scatter(samples_th[:2500, 2], samples_th[:2500, 3], s=4, alpha=0.25, color="#d62728", label="BASILAR HMC")
    ax.set_title(r"Correlated Multimodal Pair ($\theta_2, \theta_3$)")
    ax.set_xlabel(r"$\theta_2$")
    ax.set_ylabel(r"$\theta_3$")
    ax.set_xlim(lo_b, hi_b)
    ax.set_ylim(lo_b, hi_b)
    ax.legend(fontsize=8, markerscale=1.8)
    ax.grid(alpha=0.25)

    im = axes[1, 0].imshow(est_corr - ref_corr, cmap="coolwarm", vmin=-0.25, vmax=0.25)
    axes[1, 0].set_title(
        f"5x5 Correlation Matrix Error (max={np.max(np.abs(est_corr - ref_corr)):.3f})\n"
        f"Mode fracs: est={np.round(est_fracs, 2)} vs ref={np.round(ref_fracs, 2)}"
    )
    axes[1, 0].set_xlabel("Dim j")
    axes[1, 0].set_ylabel("Dim i")
    fig.colorbar(im, ax=axes[1, 0], fraction=0.046)

    # Plot tail-safe estimators clearly alongside reference
    tail_safe = {
        k: ev_results[k]
        for k in ("truncated_ris", "bridge (0 eval)", "bridge (300 eval)")
    }
    _plot_evidence_comparison(
        axes[1, 1],
        tail_safe,
        logz_true,
        title=f"5D Multimodal Tail-Safe Evidence (adapt={t_adapt:.1f}s, prod={t_prod:.1f}s)",
    )

    fig.suptitle("5D Asymmetric Trimodal Strongly Correlated Mixture Benchmark", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "parameter_estimation", "multimodal_correlated_5d_summary.png")

    # Figure 2: 5D corner plot
    fig = corner_plot(
        samples_th,
        labels=[f"$\\theta_{d}$" for d in range(dim)],
        reference=ref_box,
        reference_label="Exact i.i.d.",
        ranges=[(lo_b, hi_b)] * dim,
        title="5D trimodal correlated mixture posterior",
    )
    save_fig(fig, "parameter_estimation", "multimodal_correlated_5d_corner.png", dpi=110)


# ---------------------------------------------------------------------------
# 3. 8D Correlated Gaussian Benchmark
# ---------------------------------------------------------------------------


def test_high_dimensional_correlated_gaussian_8d():
    """
    High-dimensional (D=8) correlated Gaussian benchmark testing:
    - Surrogate reconstruction (R2 on held-out points & adaptation R2)
    - Performance (wall-clock runtime, fast convergence)
    - Sampling quality (mean, std, off-diagonal correlations, R-hat, ESS)
    - Multi-method evidence accuracy (surrogate, RIS, PSIS-RIS, Truncated RIS, Bridge)
    """
    dim = 8
    rho = 0.5
    sigma = 0.08
    idx = np.arange(dim)
    cov_true = (sigma**2) * (rho ** np.abs(idx[:, None] - idx[None, :]))
    inv_cov = np.linalg.inv(cov_true)
    _, logdet = np.linalg.slogdet(cov_true)
    log_norm = -0.5 * (dim * np.log(2.0 * np.pi) + logdet)
    mu_true = np.array([0.45 if i % 2 == 0 else 0.55 for i in range(dim)])

    def target_8d(u):
        d = u - mu_true
        return log_norm - 0.5 * float(d @ inv_cov @ d)

    np.random.seed(1234)
    t0 = time.perf_counter()
    basis = LegendreBasis(dimension=dim, max_degree=2, index_type="total_degree")
    sampler = Sampler(target_8d, basis, lmbda=1e-5)

    history = sampler.fit_surrogate(
        num_samples=200,
        max_iters=25,
        method="hmc",
        hmc_steps=8,
        step_size=0.015,
        tau_Z=1e-2,
        tau_alpha=1e-2,
        tau_R2=0.95,
        patience_window=3,
        expansion_patience=25,
    )
    t_adapt = time.perf_counter() - t0

    t1 = time.perf_counter()
    chains_u, chains_y = sampler.sample_production(
        num_steps=1500,
        method="hmc",
        hmc_steps=8,
        step_size=sampler.tuned_step_size,
        n_chains=2,
        burn_in=300,
        tune=True,
        return_chains=True,
    )
    t_prod = time.perf_counter() - t1

    # 1. Reconstruction quality
    assert history[-1]["r2"] > 0.999
    rng = np.random.default_rng(99)
    u_test = rng.uniform(0.0, 1.0, size=(300, dim))
    y_test = np.array([target_8d(u) for u in u_test])
    y_pred = sampler.surrogate.evaluate(u_test)
    r2_heldout = 1.0 - np.sum((y_test - y_pred) ** 2) / np.sum(
        (y_test - np.mean(y_test)) ** 2
    )
    assert r2_heldout > 0.999

    # 2. Performance bounds
    assert t_adapt < 30.0
    assert t_prod < 60.0

    # 3. Posterior quality
    diags = mcmc_diagnostics(chains_u)
    assert np.max(diags["r_hat"]) < 1.05
    assert np.min(diags["ess"]) > 100.0

    samples = chains_u.reshape(-1, dim)
    mean_est = np.mean(samples, axis=0)
    std_est = np.std(samples, axis=0)
    corr_est = np.corrcoef(samples, rowvar=False)
    corr_true = cov_true / (sigma**2)

    assert np.max(np.abs(mean_est - mu_true)) < 0.02
    assert np.max(np.abs(std_est - sigma)) < 0.015
    assert np.max(np.abs(corr_est - corr_true)) < 0.15

    # 4. Multi-method evidence accuracy (analytical logZ ~ 0.0)
    ev_results = _evaluate_all_evidence_methods(
        sampler, chains_u, chains_y, n_bridge_active=300, hpd_fraction=0.80, seed=42
    )
    save_json_summary(
        "parameter_estimation",
        "parameter_estimation_results.json",
        {
            "settings": {
                "dimension": dim,
                "basis": "LegendreBasis(max_degree=4, total_degree)",
                "num_samples": 300,
                "max_iters": 15,
                "method": "hmc",
                "hmc_steps": 8,
                "num_steps": 1200,
                "n_chains": 4,
                "burn_in": 300,
            },
            "metrics": {
                "t_adapt_s": float(t_adapt),
                "t_prod_s": float(t_prod),
                "final_r2": float(history[-1]["r2"]),
                "final_acceptance_rate": float(history[-1]["acceptance_rate"]),
                "r_hat_max": float(np.max(diags["r_hat"])),
                "ess_min": float(np.min(diags["ess"])),
                "max_mean_err": float(np.max(np.abs(est_mean - ref_mean))),
                "max_std_err": float(np.max(np.abs(est_std - ref_std))),
                "mode1_frac_err": float(abs(est_m1_frac - ref_m1_frac)),
                "log_z_true": float(logz_true),
                "evidence_methods": ev_results,
            },
        },
        merge_key="bimodal_banana_4d",
    )
    for key, tol in [
        ("surrogate", 0.15),
        ("ris", 0.15),
        ("psis_ris", 0.15),
        ("truncated_ris", 0.15),
        ("bridge (300 eval)", 0.15),
    ]:
        assert abs(ev_results[key]["logz"] - 0.0) < tol, (key, ev_results[key]["logz"])
    assert ev_results["ris"]["err"] < 0.05

    # Informative 2x2 figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.0))
    dims = np.arange(dim)
    axes[0, 0].errorbar(dims, mean_est, yerr=std_est, fmt="o", color="#1f77b4", capsize=3, label=r"Estimated $\mu \pm \sigma$")
    axes[0, 0].plot(dims, mu_true, "rx--", ms=7, lw=1.4, label=r"True $\mu$")
    axes[0, 0].set_title(f"8D Marginal Recovery (max |err|={np.max(np.abs(mean_est - mu_true)):.4f})")
    axes[0, 0].set_xlabel("Dimension d")
    axes[0, 0].set_ylabel("u[d]")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.25)

    im = axes[0, 1].imshow(corr_est - corr_true, cmap="coolwarm", vmin=-0.15, vmax=0.15)
    axes[0, 1].set_title(f"Correlation Matrix Error (max={np.max(np.abs(corr_est - corr_true)):.3f})")
    axes[0, 1].set_xlabel("Dim j")
    axes[0, 1].set_ylabel("Dim i")
    fig.colorbar(im, ax=axes[0, 1], fraction=0.046)

    iters = [s["iteration"] for s in history]
    axes[1, 0].plot(iters, [s["r2"] for s in history], "o-", label="Surrogate $R^2$")
    axes[1, 0].plot(iters, [s["acceptance_rate"] for s in history], "s--", label="Acceptance rate")
    axes[1, 0].set_title(
        f"Perf: adapt={t_adapt:.1f}s, prod={t_prod:.1f}s | min ESS={np.min(diags['ess']):.0f}"
    )
    axes[1, 0].set_xlabel("Adaptation Iteration")
    axes[1, 0].set_ylim(0.0, 1.05)
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)

    _plot_evidence_comparison(
        axes[1, 1],
        ev_results,
        0.0,
        title="8D Correlated Gaussian: Evidence Comparison",
    )

    fig.suptitle("8D Correlated Gaussian: Reconstruction, Performance & Evidence", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "parameter_estimation", "high_dim_8d_correlated_gaussian.png")

    ref = np.random.default_rng(0).multivariate_normal(mu_true, cov_true, size=len(samples))
    fig = corner_plot(
        samples,
        labels=[f"$u_{d}$" for d in range(dim)],
        truths=mu_true,
        reference=ref,
        reference_label="Exact Gaussian",
        title="8D correlated Gaussian posterior",
    )
    save_fig(fig, "parameter_estimation", "high_dim_8d_correlated_gaussian_corner.png", dpi=110)

    save_json_summary(
        "parameter_estimation",
        "parameter_estimation_results.json",
        {
            "settings": {
                "dimension": dim,
                "basis": "LegendreBasis(max_degree=2, total_degree)",
                "num_samples": 300,
                "max_iters": 12,
                "method": "hmc",
                "hmc_steps": 6,
                "num_steps": 1200,
                "n_chains": 4,
                "burn_in": 300,
            },
            "metrics": {
                "t_adapt_s": float(t_adapt),
                "t_prod_s": float(t_prod),
                "final_r2": float(history[-1]["r2"]),
                "final_acceptance_rate": float(history[-1]["acceptance_rate"]),
                "r_hat_max": float(np.max(diags["r_hat"])),
                "ess_min": float(np.min(diags["ess"])),
                "max_corr_err": float(np.max(np.abs(corr_est - corr_true))),
                "log_z_true": 0.0,
                "evidence_methods": ev_results,
            },
        },
        merge_key="correlated_gaussian_8d",
    )


# ---------------------------------------------------------------------------
# 4. 4D Bimodal Curved Student-t Banana Benchmark
# ---------------------------------------------------------------------------


def test_high_dim_bimodal_curved_banana_4d():
    """
    Hard 4D non-Gaussian benchmark: Bimodal, elongated, oppositely curved
    Student-t banana mixture on [-2.5, 2.5]^4.
    Tests surrogate reconstruction, runtime performance, mode-weight & shape
    recovery, multi-chain mixing (R-hat/ESS), and multi-method evidence accuracy.
    """
    dim = 4
    w1, w2 = 0.65, 0.35
    mx1, sx1, a1, b1, sy1 = -0.55, 0.55, 0.35, 0.50, 0.22
    mx2, sx2, a2, b2, sy2 = 0.65, 0.45, -0.35, -0.50, 0.22
    df = 5.0

    def t_logpdf_1d(z, scale, nu):
        return (
            gammaln(0.5 * (nu + 1.0))
            - gammaln(0.5 * nu)
            - 0.5 * np.log(nu * np.pi)
            - np.log(scale)
            - 0.5 * (nu + 1.0) * np.log1p((z / scale) ** 2 / nu)
        )

    def mode_logpdf(theta, mx, sx, a, b, sy):
        lp = 0.0
        for k in range(dim // 2):
            xk = theta[2 * k]
            yk = theta[2 * k + 1]
            lp += t_logpdf_1d(xk - mx, sx, df)
            lp += t_logpdf_1d(yk - (a + b * xk**2), sy, df)
        return lp

    def target_4d_banana(theta):
        lp1 = np.log(w1) + mode_logpdf(theta, mx1, sx1, a1, b1, sy1)
        lp2 = np.log(w2) + mode_logpdf(theta, mx2, sx2, a2, b2, sy2)
        return float(logsumexp([lp1, lp2]))

    prior = Prior.from_distributions([("uniform", -2.5, 2.5)] * dim)

    rng = np.random.default_rng(777)
    n_ref = 20000
    ref_theta = np.zeros((n_ref, dim))
    is_m1 = rng.uniform(size=n_ref) < w1
    for k in range(dim // 2):
        tx = rng.standard_t(df, size=n_ref)
        ty = rng.standard_t(df, size=n_ref)
        xk = np.where(is_m1, mx1 + sx1 * tx, mx2 + sx2 * tx)
        yk = np.where(
            is_m1, a1 + b1 * xk**2 + sy1 * ty, a2 + b2 * xk**2 + sy2 * ty
        )
        ref_theta[:, 2 * k] = xk
        ref_theta[:, 2 * k + 1] = yk
    in_box = np.all((ref_theta >= -2.5) & (ref_theta <= 2.5), axis=1)
    ref_box = ref_theta[in_box]
    logz_true = float(np.log(np.mean(in_box)) - dim * np.log(5.0))

    np.random.seed(42)
    basis = LegendreBasis(dimension=dim, max_degree=4, index_type="total_degree")
    sampler = Sampler(target_4d_banana, basis, prior=prior, lmbda=1e-4)

    t0 = time.perf_counter()
    history = sampler.fit_surrogate(
        num_samples=300,
        max_iters=15,
        method="hmc",
        hmc_steps=8,
        step_size=0.025,
        tau_Z=1e-2,
        tau_alpha=1e-2,
        tau_R2=0.92,
        patience_window=3,
        expansion_patience=20,
    )
    t_adapt = time.perf_counter() - t0

    t1 = time.perf_counter()
    chains_u, chains_y = sampler.sample_production(
        num_steps=1200,
        method="hmc",
        hmc_steps=10,
        step_size=0.04,
        n_chains=4,
        burn_in=300,
        tune=True,
        return_chains=True,
    )
    t_prod = time.perf_counter() - t1

    # 1. Reconstruction & performance
    assert history[-1]["r2"] > 0.70
    assert history[-1]["acceptance_rate"] > 0.40
    assert t_adapt < 60.0
    assert t_prod < 90.0

    # 2. Posterior quality vs exact i.i.d. reference
    diags = mcmc_diagnostics(chains_u)
    assert np.max(diags["r_hat"]) < 1.35
    assert np.min(diags["ess"]) > 30.0

    samples_u = chains_u.reshape(-1, dim)
    samples_th = sampler.map_u_to_theta(samples_u)

    ref_mean = np.mean(ref_box, axis=0)
    est_mean = np.mean(samples_th, axis=0)
    ref_std = np.std(ref_box, axis=0)
    est_std = np.std(samples_th, axis=0)
    assert np.max(np.abs(est_mean - ref_mean)) < 0.25
    assert np.max(np.abs(est_std - ref_std)) < 0.25

    ref_m1_frac = float(np.mean(ref_box[:, 0] < 0.0))
    est_m1_frac = float(np.mean(samples_th[:, 0] < 0.0))
    assert abs(est_m1_frac - ref_m1_frac) < 0.12

    # 3. Exhaustive evidence accuracy across methods
    ev_results = _evaluate_all_evidence_methods(
        sampler, chains_u, chains_y, n_bridge_active=300, hpd_fraction=0.80, seed=42
    )
    save_json_summary(
        "parameter_estimation",
        "parameter_estimation_results.json",
        {
            "settings": {
                "dimension": dim,
                "basis": "LegendreBasis(max_degree=4, total_degree)",
                "num_samples": 300,
                "max_iters": 15,
                "method": "hmc",
                "hmc_steps": 8,
                "num_steps": 1200,
                "n_chains": 4,
                "burn_in": 300,
            },
            "metrics": {
                "t_adapt_s": float(t_adapt),
                "t_prod_s": float(t_prod),
                "final_r2": float(history[-1]["r2"]),
                "final_acceptance_rate": float(history[-1]["acceptance_rate"]),
                "r_hat_max": float(np.max(diags["r_hat"])),
                "ess_min": float(np.min(diags["ess"])),
                "max_mean_err": float(np.max(np.abs(est_mean - ref_mean))),
                "max_std_err": float(np.max(np.abs(est_std - ref_std))),
                "mode1_frac_err": float(abs(est_m1_frac - ref_m1_frac)),
                "log_z_true": float(logz_true),
                "evidence_methods": ev_results,
            },
        },
        merge_key="bimodal_banana_4d",
    )
    for key, tol in [
        ("ris", 0.35),
        ("psis_ris", 0.35),
        ("truncated_ris", 0.40),
        ("bridge (300 eval)", 0.35),
    ]:
        assert abs(ev_results[key]["logz"] - logz_true) < tol, (
            key, ev_results[key]["logz"], logz_true
        )
    assert ev_results["ris"]["err"] < 0.20

    # Informative 2x2 diagnostic plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))
    for k, ax in enumerate((axes[0, 0], axes[0, 1])):
        i0, i1 = 2 * k, 2 * k + 1
        ax.scatter(ref_box[:2000, i0], ref_box[:2000, i1], s=4, alpha=0.22, color="#1f77b4", label="True reference")
        ax.scatter(samples_th[:2000, i0], samples_th[:2000, i1], s=4, alpha=0.25, color="#d62728", label="BASILAR HMC")
        ax.set_title(f"Coupled Banana Pair ($\\theta_{i0}, \\theta_{i1}$)")
        ax.set_xlabel(f"$\\theta_{i0}$")
        ax.set_ylabel(f"$\\theta_{i1}$")
        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(-2.5, 2.5)
        ax.legend(loc="upper right", fontsize=8, markerscale=2)
        ax.grid(alpha=0.25)

    axes[1, 0].hist(ref_box[:, 0], bins=40, density=True, histtype="step", lw=2.0, color="#1f77b4", label=f"Reference (m1={ref_m1_frac:.2f})")
    axes[1, 0].hist(samples_th[:, 0], bins=40, density=True, alpha=0.4, color="#d62728", label=f"BASILAR (m1={est_m1_frac:.2f})")
    axes[1, 0].set_title(r"Bimodal Marginal $\theta_0$ Recovery")
    axes[1, 0].set_xlabel(r"$\theta_0$")
    axes[1, 0].set_ylabel("Density")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)

    _plot_evidence_comparison(
        axes[1, 1],
        ev_results,
        logz_true,
        title=f"4D Banana Evidence (adapt={t_adapt:.1f}s, prod={t_prod:.1f}s)",
    )

    fig.suptitle("4D Bimodal Elongated Curved Student-t Banana Benchmark", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "parameter_estimation", "high_dim_4d_bimodal_banana.png")

    fig = corner_plot(
        samples_th,
        labels=[f"$\\theta_{d}$" for d in range(dim)],
        reference=ref_box,
        reference_label="Exact i.i.d.",
        ranges=[(-2.5, 2.5)] * dim,
        title="4D bimodal Student-t banana posterior",
    )
    save_fig(fig, "parameter_estimation", "high_dim_4d_bimodal_banana_corner.png")


# ---------------------------------------------------------------------------
# 5. Timing & Dimensional Scaling Benchmark
# ---------------------------------------------------------------------------


def test_parameter_estimation_timing_and_scaling():
    """
    Timing and dimensional-scaling test across D in {2, 4, 6, 8, 12} on an
    AR(1)-correlated multivariate Gaussian target (rho=0.45, sigma=0.09)
    with a degree-2 total-degree Legendre surrogate:
    - Benchmarks adaptation (fit_surrogate), production sampling (sample_production),
      and all evidence estimators (surrogate, RIS, PSIS-RIS, Truncated RIS, Bridge).
    - Verifies wall-clock time budgets and accuracy across dimensions.
    """
    dims = [2, 4, 6, 8, 12]
    t_adapt_list = []
    t_prod_list = []
    ev_timings = {
        "surrogate": [],
        "ris": [],
        "psis_ris": [],
        "truncated_ris": [],
        "bridge (0 eval)": [],
        "bridge (200 eval)": [],
    }
    ev_errors = {k: [] for k in ev_timings}

    scaling_records = []
    for d in dims:
        sigma = 0.09
        rho = 0.45
        idx = np.arange(d)
        cov = (sigma**2) * (rho ** np.abs(idx[:, None] - idx[None, :]))
        inv_cov = np.linalg.inv(cov)
        _, logdet = np.linalg.slogdet(cov)
        log_norm = -0.5 * (d * np.log(2.0 * np.pi) + logdet)
        mu = np.full(d, 0.5)

        def _make_target(inv_c=inv_cov, ln=log_norm, m=mu):
            def _fn(u):
                diff = u - m
                return ln - 0.5 * float(diff @ inv_c @ diff)
            return _fn

        np.random.seed(200 + d)
        basis = LegendreBasis(dimension=d, max_degree=2, index_type="total_degree")
        sampler = Sampler(_make_target(), basis, lmbda=1e-5)

        t0 = time.perf_counter()
        sampler.fit_surrogate(
            num_samples=max(150, 2 * len(basis.multi_indices)),
            max_iters=12,
            method="hmc",
            hmc_steps=6,
            step_size=0.02,
            tau_Z=1e-2,
            tau_alpha=1e-2,
            tau_R2=0.95,
            patience_window=3,
            expansion_patience=20,
        )
        t_adapt = time.perf_counter() - t0
        t_adapt_list.append(t_adapt)

        t1 = time.perf_counter()
        chains_u, chains_y = sampler.sample_production(
            num_steps=600,
            method="hmc",
            hmc_steps=6,
            step_size=sampler.tuned_step_size,
            n_chains=2,
            burn_in=150,
            tune=True,
            return_chains=True,
        )
        t_prod = time.perf_counter() - t1
        t_prod_list.append(t_prod)

        assert t_adapt < 60.0, f"d={d} adaptation too slow: {t_adapt:.2f}s"
        assert t_prod < 60.0, f"d={d} production too slow: {t_prod:.2f}s"

        res = _evaluate_all_evidence_methods(
            sampler, chains_u, chains_y, n_bridge_active=200, hpd_fraction=0.80, seed=42
        )
        scaling_records.append(
            {
                "dimension": int(d),
                "num_basis": int(len(basis.multi_indices)),
                "t_adapt_s": float(t_adapt),
                "t_prod_s": float(t_prod),
                "evidence_methods": res,
            }
        )
        save_json_summary(
            "parameter_estimation",
            "parameter_estimation_results.json",
            {
                "settings": {"dims": dims, "sigma": 0.09, "rho": 0.45, "basis": "LegendreBasis(max_degree=2, total_degree)"},
                "records": scaling_records,
            },
            merge_key="timing_and_scaling_2_to_12d",
        )
        for k in ev_timings:
            ev_timings[k].append(res[k]["elapsed_s"] * 1e3)
            ev_errors[k].append(abs(res[k]["logz"] - 0.0))
            assert res[k]["elapsed_s"] < 20.0, f"d={d} {k} too slow: {res[k]['elapsed_s']:.2f}s"

        # Surrogate-accelerated RIS/PSIS-RIS stay accurate even at D=12
        for k in ("surrogate", "ris", "psis_ris"):
            assert abs(res[k]["logz"] - 0.0) < 0.25, (d, k, res[k]["logz"])
        assert abs(res["truncated_ris"]["logz"] - 0.0) < (0.25 if d <= 8 else 0.60), (
            d, "truncated_ris", res["truncated_ris"]["logz"]
        )
        if d <= 8:
            assert abs(res["bridge (200 eval)"]["logz"] - 0.0) < 0.25, (
                d, "bridge (200 eval)", res["bridge (200 eval)"]["logz"]
            )
        else:
            assert np.isfinite(res["bridge (200 eval)"]["logz"])

    # Informative 3-panel timing & scaling figure
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    axes[0].plot(dims, t_adapt_list, "o-", lw=2.0, color="#1f77b4", label="Adaptation (fit_surrogate)")
    axes[0].plot(dims, t_prod_list, "s-", lw=2.0, color="#d62728", label="Production (2 chains x 600)")
    axes[0].set_xlabel("Dimension $D$")
    axes[0].set_ylabel("Wall-clock time (s)")
    axes[0].set_title("Sampler Runtime Scaling")
    axes[0].set_xticks(dims)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    styles = [
        ("surrogate", "#7f7f7f", "o"),
        ("ris", "#d62728", "s"),
        ("psis_ris", "#9467bd", "^"),
        ("truncated_ris", "#2ca02c", "D"),
        ("bridge (0 eval)", "#1f77b4", "v"),
        ("bridge (200 eval)", "#17becf", "P"),
    ]
    for k, col, mk in styles:
        axes[1].plot(dims, ev_timings[k], marker=mk, color=col, lw=1.6, label=k)
    axes[1].set_xlabel("Dimension $D$")
    axes[1].set_ylabel("Wall-clock time (ms)")
    axes[1].set_title("Evidence Estimator Runtime")
    axes[1].set_xticks(dims)
    axes[1].legend(fontsize=7.5)
    axes[1].grid(True, alpha=0.25)

    for k, col, mk in styles:
        axes[2].semilogy(dims, np.maximum(ev_errors[k], 1e-6), marker=mk, color=col, lw=1.6, label=k)
    axes[2].set_xlabel("Dimension $D$")
    axes[2].set_ylabel(r"$|\log \hat{Z} - \log Z_{\mathrm{true}}|$")
    axes[2].set_title("Evidence Accuracy vs Dimension")
    axes[2].set_xticks(dims)
    axes[2].legend(fontsize=7.5)
    axes[2].grid(True, which="both", alpha=0.25)

    fig.suptitle(
        "Parameter Estimation & Evidence Scaling Benchmark (D = 2..12)\n"
        r"Target: Correlated Multivariate Gaussian (AR(1), $\rho=0.45$, $\sigma=0.09$, $\mu=0.5$) | "
        "Surrogate: Legendre (deg=2, total_degree)",
        fontweight="bold",
        fontsize=11,
    )
    fig.tight_layout()
    save_fig(fig, "parameter_estimation", "timing_and_scaling_benchmark.png")

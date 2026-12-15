import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erf, logsumexp
from scipy.stats import qmc

from basilar.basis import (
    BSplineLinearBasis,
    HaarBasis,
    LegendreBasis,
    SimplexLinearBasis,
    WalshBasis,
)
from basilar.priors import Prior
from basilar.sampler import Sampler
from basilar.surrogate import Surrogate
from tests.plot_utils import save_fig, save_json_summary


def _correlated_gaussian_logpdf(u, mean, cov):
    """Exact multivariate Gaussian log-PDF (normalized over R^d)."""
    diff = u - mean
    sign, logdet = np.linalg.slogdet(cov)
    assert sign > 0
    inv_cov = np.linalg.inv(cov)
    d = len(mean)
    quad = np.einsum("...i,ij,...j->...", diff, inv_cov, diff)
    return -0.5 * (d * np.log(2.0 * np.pi) + logdet + quad)


def _make_equicorrelated_cov(d, sigma, rho):
    """Build d x d covariance matrix with variance sigma^2 and off-diagonal corr rho."""
    cov = np.full((d, d), rho * (sigma ** 2), dtype=float)
    np.fill_diagonal(cov, sigma ** 2)
    return cov


# ---------------------------------------------------------------------------
# A. Surrogate Evidence API, Edge Cases & Invariants
# ---------------------------------------------------------------------------


def test_surrogate_evidence_api_and_errors():
    surr_leg = Surrogate(LegendreBasis(dimension=1, max_degree=2))
    surr_leg.alpha = np.array([1.0, 0.2, -0.1])

    with pytest.raises(ValueError, match="Unknown evidence method"):
        surr_leg.compute_log_evidence(method="invalid")

    with pytest.raises(NotImplementedError):
        surr_leg.compute_log_evidence(method="exact")

    # Empty / None alpha returns 0.0
    surr_empty = Surrogate(LegendreBasis(dimension=1, max_degree=2))
    surr_empty.alpha = None
    assert surr_empty.compute_log_evidence() == 0.0
    surr_empty.alpha = np.array([], dtype=float)
    assert surr_empty.compute_log_evidence() == 0.0

    # BSplineLinearBasis with max_degree=0 returns alpha[0] for exact and quadrature
    bs0 = BSplineLinearBasis(dimension=1, max_degree=0)
    surr_bs0 = Surrogate(bs0)
    surr_bs0.alpha = np.array([-2.75])
    assert np.isclose(surr_bs0.compute_log_evidence(method="exact"), -2.75)
    assert np.isclose(surr_bs0.compute_log_evidence(method="quadrature"), -2.75)

    # BSplineLinearBasis with both flat (diff < 1e-8) and steep (diff >> 1) segments
    bs4 = BSplineLinearBasis(dimension=1, max_degree=4)
    surr_bs4 = Surrogate(bs4)
    nodal_steep = np.array([-10.0, -10.0 + 1e-10, 2.0, 2.0, -15.0])
    knot_idx = bs4.multi_indices[:, 0]
    surr_bs4.alpha = nodal_steep[knot_idx]

    logz_exact_steep = surr_bs4.compute_log_evidence(method="exact")
    assert np.isfinite(logz_exact_steep)
    # Verify exact closed-form integral against piecewise scipy.integrate.quad
    knots = np.linspace(0.0, 1.0, 5)
    z_quad_ref = sum(
        quad(lambda u: float(np.exp(surr_bs4.evaluate(np.array([[u]]))[0])), a, b)[0]
        for a, b in zip(knots[:-1], knots[1:])
    )
    assert abs(logz_exact_steep - np.log(z_quad_ref)) < 1e-10

    # Moderate slopes: method="exact" and method="quadrature" must closely agree
    nodal_mod = np.array([-1.0, -1.0 + 1e-10, 0.5, 0.5, -1.5])
    surr_bs4.alpha = nodal_mod[knot_idx]
    logz_exact_mod = surr_bs4.compute_log_evidence(method="exact")
    logz_quad_mod = surr_bs4.compute_log_evidence(method="quadrature")
    assert abs(logz_exact_mod - logz_quad_mod) < 1e-5

    # Haar and Walsh exact vs quadrature must match to machine precision
    rng = np.random.default_rng(10)
    for cls in (HaarBasis, WalshBasis):
        basis = cls(dimension=1, max_degree=7)
        surr = Surrogate(basis)
        surr.alpha = rng.normal(0.0, 1.5, size=len(basis.multi_indices))
        assert np.isclose(
            surr.compute_log_evidence(method="exact"),
            surr.compute_log_evidence(method="quadrature"),
            atol=1e-12,
        )


def test_evidence_shift_invariance():
    # Shifting L(u) by a constant C must shift log Z by C without overflow/underflow
    rng = np.random.default_rng(7)
    u_fit = rng.uniform(0.0, 1.0, size=(80, 2))
    y_base = -2.0 * ((u_fit[:, 0] - 0.5) ** 2 + (u_fit[:, 1] - 0.5) ** 2)

    basis = LegendreBasis(dimension=2, max_degree=2)
    surr_base = Surrogate(basis)
    surr_base.fit_ridge(u_fit, y_base, lmbda=1e-8)

    base_auto = surr_base.compute_log_evidence(method="auto")
    base_quad = surr_base.compute_log_evidence(method="quadrature")
    base_mc = surr_base.compute_log_evidence(method="mc", n_mc=4096)

    for shift in (500.0, -500.0):
        surr_shift = Surrogate(basis)
        surr_shift.fit_ridge(u_fit, y_base + shift, lmbda=1e-8)
        assert np.isclose(
            surr_shift.compute_log_evidence(method="auto"), base_auto + shift, atol=1e-6
        )
        assert np.isclose(
            surr_shift.compute_log_evidence(method="quadrature"), base_quad + shift, atol=1e-6
        )
        assert np.isclose(
            surr_shift.compute_log_evidence(method="mc", n_mc=4096),
            base_mc + shift,
            atol=1e-6,
        )

    # Sampler.estimate_evidence shift invariance (both RIS and surrogate)
    def make_target(c):
        return lambda u: -0.5 * np.sum(((u - 0.5) / 0.15) ** 2) + c

    u_samp = np.clip(rng.normal(0.5, 0.15, size=(200, 2)), 0.0, 1.0)
    y_samp_0 = np.array([make_target(0.0)(u) for u in u_samp])

    sampler_0 = Sampler(make_target(0.0), LegendreBasis(2, 2), lmbda=1e-6)
    sampler_0.surrogate.fit_ridge(u_fit, np.array([make_target(0.0)(u) for u in u_fit]), lmbda=1e-8)
    z0_ris, err0 = sampler_0.estimate_evidence(u_samp, y_samp_0, method="ris")
    z0_surr, _ = sampler_0.estimate_evidence(u_samp, y_samp_0, method="surrogate")

    for shift in (500.0, -500.0):
        sampler_c = Sampler(make_target(shift), LegendreBasis(2, 2), lmbda=1e-6)
        sampler_c.surrogate.fit_ridge(
            u_fit, np.array([make_target(shift)(u) for u in u_fit]), lmbda=1e-8
        )
        zc_ris, errc = sampler_c.estimate_evidence(u_samp, y_samp_0 + shift, method="ris")
        zc_surr, _ = sampler_c.estimate_evidence(u_samp, y_samp_0 + shift, method="surrogate")
        assert np.isfinite(zc_ris) and np.isfinite(zc_surr)
        assert np.isclose(zc_ris, z0_ris + shift, atol=1e-6)
        assert np.isclose(errc, err0, rtol=1e-6, atol=1e-8)
        assert np.isclose(zc_surr, z0_surr + shift, atol=1e-6)


def test_sampler_estimate_evidence_api_and_shapes():
    def target(u):
        return -0.5 * np.sum(((u - 0.5) / 0.2) ** 2)

    sampler = Sampler(target, LegendreBasis(dimension=2, max_degree=2), lmbda=1e-6)

    with pytest.raises(ValueError, match="history is empty"):
        sampler.estimate_evidence()

    with pytest.raises(ValueError, match="Unknown evidence estimation method"):
        sampler.estimate_evidence(method="bad")

    rng = np.random.default_rng(123)
    samples_3d = rng.uniform(0.0, 1.0, size=(3, 40, 2))
    targets_2d = np.apply_along_axis(target, -1, samples_3d)

    sampler.surrogate.fit_ridge(
        samples_3d.reshape(-1, 2), targets_2d.ravel(), lmbda=1e-6
    )

    with pytest.raises(ValueError, match="matching lengths"):
        sampler.estimate_evidence(samples_3d.reshape(-1, 2), targets_2d.ravel()[:-1])

    z_surr, err_surr = sampler.estimate_evidence(method="surrogate")
    assert err_surr == 0.0
    assert np.isclose(z_surr, sampler.surrogate.compute_log_evidence())

    z_3d, err_3d = sampler.estimate_evidence(samples_3d, targets_2d, method="ris")
    z_2d, err_2d = sampler.estimate_evidence(
        samples_3d.reshape(-1, 2), targets_2d.ravel(), method="ris"
    )
    assert np.isclose(z_3d, z_2d, rtol=1e-12, atol=1e-12)
    assert np.isclose(err_3d, err_2d, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# B. Non-Trivial Surrogate Evidence (Analytical Ground Truth)
# ---------------------------------------------------------------------------


def test_surrogate_evidence_2d_correlated_gaussian():
    mean = np.array([0.5, 0.5])
    cov = _make_equicorrelated_cov(d=2, sigma=0.08, rho=0.85)

    # Use Sobol points across [0, 1]^2 for accurate ridge fit of quadratic log-pdf
    pts = qmc.Sobol(d=2, scramble=False).random_base2(m=9)  # 512 points
    y = _correlated_gaussian_logpdf(pts, mean, cov)

    surr = Surrogate(LegendreBasis(dimension=2, max_degree=4))
    surr.fit_ridge(pts, y, lmbda=1e-10)

    # Analytical integral over R^2 is 1 -> log Z = 0; boundary truncation at >6 sigma is < 1e-8
    logz_auto = surr.compute_log_evidence(method="auto")
    logz_mc = surr.compute_log_evidence(method="mc", n_mc=32768)
    assert abs(logz_auto - 0.0) < 0.02
    assert abs(logz_mc - 0.0) < 0.08


def test_surrogate_evidence_2d_asymmetric_multimodal():
    weights = np.array([0.25, 0.50, 0.25])
    means = np.array([[0.25, 0.30], [0.55, 0.65], [0.75, 0.30]])
    covs = [
        np.diag([0.05 ** 2, 0.07 ** 2]),
        np.array([[0.06 ** 2, 0.5 * 0.06 * 0.05], [0.5 * 0.06 * 0.05, 0.05 ** 2]]),
        np.diag([0.07 ** 2, 0.05 ** 2]),
    ]

    def mixture_logpdf(pts):
        comps = [
            np.log(w) + _correlated_gaussian_logpdf(pts, m, c)
            for w, m, c in zip(weights, means, covs)
        ]
        return logsumexp(np.stack(comps, axis=0), axis=0)

    pts = qmc.Sobol(d=2, scramble=False).random_base2(m=11)  # 2048 points
    y = mixture_logpdf(pts)

    basis = BSplineLinearBasis(dimension=2, max_degree=12, index_type="tensor_product")
    surr = Surrogate(basis)
    surr.fit_ridge(pts, y, lmbda=1e-6)

    logz = surr.compute_log_evidence(method="auto")
    assert np.isfinite(logz)
    assert abs(logz - 0.0) < 0.05

    # Informative 3-panel comparison plot: true vs surrogate 2D density & logZ methods
    g = np.linspace(0.01, 0.99, 80)
    gx, gy = np.meshgrid(g, g)
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])
    z_true_grid = mixture_logpdf(grid_pts).reshape(gx.shape)
    z_surr_grid = surr.evaluate(grid_pts).reshape(gx.shape)
    vmin = max(float(np.percentile(z_true_grid, 10)), -25.0)
    vmax = float(np.max(z_true_grid))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    cf0 = axes[0].contourf(gx, gy, np.clip(z_true_grid, vmin, vmax), levels=20, cmap="viridis")
    axes[0].set_title("Exact 2D Trimodal Log-Density")
    axes[0].set_xlabel("$u_0$")
    axes[0].set_ylabel("$u_1$")
    fig.colorbar(cf0, ax=axes[0], fraction=0.046)

    cf1 = axes[1].contourf(gx, gy, np.clip(z_surr_grid, vmin, vmax), levels=20, cmap="viridis")
    axes[1].set_title("B-Spline Surrogate Log-Density")
    axes[1].set_xlabel("$u_0$")
    axes[1].set_ylabel("$u_1$")
    fig.colorbar(cf1, ax=axes[1], fraction=0.046)

    logz_quad = surr.compute_log_evidence(method="quadrature")
    logz_mc = surr.compute_log_evidence(method="mc", n_mc=16384)
    m_names = ["Exact\n(analytic)", "Surrogate\nauto", "Surrogate\nquad", "Surrogate\nSobol MC"]
    m_vals = [0.0, logz, logz_quad, logz_mc]
    m_cols = ["#2c3e50", "#1f77b4", "#2ca02c", "#ff7f0e"]
    xp = np.arange(len(m_names))
    axes[2].bar(xp, m_vals, color=m_cols, alpha=0.85, width=0.55)
    axes[2].axhline(0.0, color="k", ls="--", lw=1.2)
    axes[2].set_xticks(xp)
    axes[2].set_xticklabels(m_names, fontsize=8)
    axes[2].set_ylabel(r"$\log Z$")
    axes[2].set_title(f"2D Trimodal Evidence (|auto err|={abs(logz):.4f})")
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.suptitle("2D Asymmetric Multimodal Surrogate & Evidence Comparison", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "evidence", "surrogate_2d_asymmetric_multimodal_comparison.png")


def test_surrogate_evidence_3d_and_4d_correlated_gaussian():
    # d=3 exercises tensor-product quadrature; d=4 exercises Sobol QMC auto-dispatch
    for d, tol in [(3, 0.01), (4, 0.15)]:
        mean = np.full(d, 0.5)
        cov = _make_equicorrelated_cov(d=d, sigma=0.10, rho=0.5)
        pts = qmc.Sobol(d=d, scramble=False).random_base2(m=9)  # 512 points
        y = _correlated_gaussian_logpdf(pts, mean, cov)

        surr = Surrogate(LegendreBasis(dimension=d, max_degree=2))
        surr.fit_ridge(pts, y, lmbda=1e-10)

        logz = surr.compute_log_evidence(method="auto")
        assert np.isfinite(logz)
        assert abs(logz - 0.0) < tol


# ---------------------------------------------------------------------------
# C. Non-Trivial End-to-End Sampler + RIS Evidence
# ---------------------------------------------------------------------------


def test_sampler_evidence_2d_banana_twisted_gaussian():
    # x ~ N(0, sigma_x^2), y | x ~ N(a * x^2, sigma_y^2)
    # Exact density over R^2 integrates to 1.
    # Uniform prior on [-4, 4] x [-2, 6] => log Z = -2 * log(8) (truncation < 1e-4)
    sigma_x = 0.8
    sigma_y = 0.3
    a = 0.5

    def banana_log_lik(theta):
        x, y = theta[0], theta[1]
        lp_x = -0.5 * np.log(2.0 * np.pi) - np.log(sigma_x) - 0.5 * (x / sigma_x) ** 2
        lp_y = -0.5 * np.log(2.0 * np.pi) - np.log(sigma_y) - 0.5 * ((y - a * x ** 2) / sigma_y) ** 2
        return lp_x + lp_y

    np.random.seed(1234)
    prior = Prior.from_distributions([("uniform", -4.0, 4.0), ("uniform", -2.0, 6.0)])
    basis = LegendreBasis(dimension=2, max_degree=4)
    sampler = Sampler(banana_log_lik, basis, prior=prior, lmbda=1e-5)

    sampler.sample(
        num_samples=250,
        max_iters=12,
        method="hmc",
        hmc_steps=10,
        step_size=0.015,
        tau_Z=1e-3,
        tau_alpha=1e-3,
        tau_R2=0.95,
        patience_window=3,
    )
    prod_u, prod_y = sampler.sample_production(
        num_steps=1200,
        method="hmc",
        hmc_steps=10,
        step_size=0.015,
        n_chains=2,
        burn_in=150,
    )

    logz_true = -2.0 * np.log(8.0)
    logz_surr, _ = sampler.estimate_evidence(prod_u, prod_y, method="surrogate")
    logz_ris, logz_err = sampler.estimate_evidence(prod_u, prod_y, method="ris")
    logz_psis, err_psis = sampler.estimate_evidence(prod_u, prod_y, method="psis_ris")
    logz_tris, err_tris = sampler.estimate_evidence(prod_u, prod_y, method="truncated_ris")
    logz_br, err_br = sampler.estimate_evidence(
        prod_u, prod_y, method="bridge", n_bridge_samples=250, seed=42
    )
    assert np.isfinite(logz_ris)
    assert logz_err >= 0.0
    assert abs(logz_ris - logz_true) < 0.15
    assert abs(logz_psis - logz_true) < 0.15
    assert abs(logz_tris - logz_true) < 0.20
    assert abs(logz_br - logz_true) < 0.20

    # Informative 2-panel comparison plot
    theta_post = sampler.map_u_to_theta(prod_u)
    xg = np.linspace(-4.0, 4.0, 90)
    yg = np.linspace(-2.0, 6.0, 90)
    XX, YY = np.meshgrid(xg, yg)
    ZZ = np.array([
        banana_log_lik(np.array([x, y])) for x, y in zip(XX.ravel(), YY.ravel())
    ]).reshape(XX.shape)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.contour(XX, YY, ZZ, levels=np.linspace(ZZ.max() - 12.0, ZZ.max(), 10), cmap="viridis", linewidths=1.1)
    ax1.scatter(theta_post[::2, 0], theta_post[::2, 1], s=4, alpha=0.35, color="#d62728", label="BASILAR HMC samples")
    ax1.set_title("2D Twisted Banana Posterior vs Exact Contours")
    ax1.set_xlabel(r"$\theta_0$")
    ax1.set_ylabel(r"$\theta_1$")
    ax1.legend(fontsize=8, markerscale=2)
    ax1.grid(alpha=0.25)

    m_labels = ["Surrogate", "RIS", "PSIS-RIS", "Truncated\nRIS", "Bridge\n(250 eval)"]
    m_vals = [logz_surr, logz_ris, logz_psis, logz_tris, logz_br]
    m_errs = [0.0, logz_err, err_psis, err_tris, err_br]
    m_cols = ["#7f7f7f", "#d62728", "#9467bd", "#2ca02c", "#1f77b4"]
    xp = np.arange(len(m_labels))
    ax2.axhline(logz_true, color="k", ls="--", lw=1.5, label=f"Exact $\\log Z = {logz_true:.3f}$")
    for i in range(len(m_labels)):
        ax2.errorbar(xp[i], m_vals[i], yerr=m_errs[i], fmt="o", color=m_cols[i], ms=7, capsize=4, lw=1.8)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(m_labels, fontsize=8.5)
    ax2.set_ylabel(r"Estimated $\log \hat{Z}$")
    ax2.set_title("2D Twisted Banana: Evidence Estimator Comparison")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.suptitle("2D Banana Target: Posterior & Multi-Method Evidence", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "evidence", "evidence_2d_banana_comparison.png")

    save_json_summary(
        "evidence",
        "evidence_benchmarks_results.json",
        {
            "settings": {
                "dimension": 2,
                "basis": "LegendreBasis(max_degree=4, total_degree)",
                "num_samples": 250,
                "method": "hmc",
                "hmc_steps": 10,
                "num_steps": 800,
                "n_chains": 2,
            },
            "log_z_true": float(logz_true),
            "estimators": {
                "surrogate": {"log_z": float(logz_surr), "abs_bias": float(abs(logz_surr - logz_true))},
                "ris": {"log_z": float(logz_ris), "err": float(logz_err), "abs_bias": float(abs(logz_ris - logz_true))},
                "psis_ris": {"log_z": float(logz_psis), "err": float(err_psis), "abs_bias": float(abs(logz_psis - logz_true))},
                "truncated_ris": {"log_z": float(logz_tris), "err": float(err_tris), "abs_bias": float(abs(logz_tris - logz_true))},
                "bridge_250": {"log_z": float(logz_br), "err": float(err_br), "abs_bias": float(abs(logz_br - logz_true))},
            },
        },
        merge_key="2d_twisted_banana",
    )


def test_sampler_evidence_2d_bimodal_separated():
    # Two well-separated modes at [-1.5, -1.5] and [1.5, 1.5] with sigma=0.5, weights [0.4, 0.6]
    # Uniform prior on [-4, 4]^2 => log Z = -2 * log(8)
    means = [np.array([-1.5, -1.5]), np.array([1.5, 1.5])]
    weights = [0.4, 0.6]
    sigma = 0.5

    def bimodal_2d_log_lik(theta):
        terms = [
            np.log(w) - np.log(2.0 * np.pi) - 2.0 * np.log(sigma)
            - 0.5 * np.sum(((theta - m) / sigma) ** 2)
            for w, m in zip(weights, means)
        ]
        return float(logsumexp(terms))

    np.random.seed(2025)
    prior = Prior.from_distributions([("uniform", -4.0, 4.0), ("uniform", -4.0, 4.0)])
    basis = BSplineLinearBasis(dimension=2, max_degree=8, index_type="tensor_product")
    sampler = Sampler(bimodal_2d_log_lik, basis, prior=prior, lmbda=1e-5)

    sampler.sample(
        num_samples=200,
        max_iters=8,
        method="hmc",
        hmc_steps=10,
        step_size=0.02,
        tau_Z=1e-3,
        tau_alpha=1e-3,
        tau_R2=0.95,
        patience_window=3,
    )
    prod_u, prod_y = sampler.sample_production(
        num_steps=600,
        method="hmc",
        hmc_steps=10,
        step_size=0.02,
        n_chains=3,
        burn_in=100,
    )

    logz_true = -2.0 * np.log(8.0)
    logz_surr, _ = sampler.estimate_evidence(prod_u, prod_y, method="surrogate")
    logz_ris, logz_err = sampler.estimate_evidence(prod_u, prod_y, method="ris")
    logz_psis, err_psis = sampler.estimate_evidence(prod_u, prod_y, method="psis_ris")
    logz_tris, err_tris = sampler.estimate_evidence(prod_u, prod_y, method="truncated_ris")
    logz_br, err_br = sampler.estimate_evidence(
        prod_u, prod_y, method="bridge", n_bridge_samples=250, seed=42
    )
    assert np.isfinite(logz_ris)
    assert logz_err >= 0.0
    assert abs(logz_ris - logz_true) < 0.15
    assert abs(logz_psis - logz_true) < 0.15
    assert abs(logz_br - logz_true) < 0.25

    # Informative 2-panel comparison plot
    theta_post = sampler.map_u_to_theta(prod_u)
    xg = np.linspace(-4.0, 4.0, 80)
    XX, YY = np.meshgrid(xg, xg)
    ZZ = np.array([
        bimodal_2d_log_lik(np.array([x, y])) for x, y in zip(XX.ravel(), YY.ravel())
    ]).reshape(XX.shape)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.contour(XX, YY, ZZ, levels=np.linspace(ZZ.max() - 12.0, ZZ.max(), 10), cmap="viridis", linewidths=1.1)
    ax1.scatter(theta_post[:, 0], theta_post[:, 1], s=5, alpha=0.35, color="#d62728", label="BASILAR HMC samples")
    for k, m in enumerate(means):
        ax1.plot(m[0], m[1], "k*", ms=10, label="True modes" if k == 0 else None)
    ax1.set_title("2D Separated Bimodal Posterior vs Exact Contours")
    ax1.set_xlabel(r"$\theta_0$")
    ax1.set_ylabel(r"$\theta_1$")
    ax1.legend(fontsize=8, markerscale=1.6)
    ax1.grid(alpha=0.25)

    m_labels = ["Surrogate", "RIS", "PSIS-RIS", "Truncated\nRIS", "Bridge\n(250 eval)"]
    m_vals = [logz_surr, logz_ris, logz_psis, logz_tris, logz_br]
    m_errs = [0.0, logz_err, err_psis, err_tris, err_br]
    m_cols = ["#7f7f7f", "#d62728", "#9467bd", "#2ca02c", "#1f77b4"]
    xp = np.arange(len(m_labels))
    ax2.axhline(logz_true, color="k", ls="--", lw=1.5, label=f"Exact $\\log Z = {logz_true:.3f}$")
    for i in range(len(m_labels)):
        ax2.errorbar(xp[i], m_vals[i], yerr=m_errs[i], fmt="o", color=m_cols[i], ms=7, capsize=4, lw=1.8)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(m_labels, fontsize=8.5)
    ax2.set_ylabel(r"Estimated $\log \hat{Z}$")
    ax2.set_title("2D Bimodal: Evidence Estimator Comparison")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.suptitle("2D Separated Bimodal Target: Posterior & Multi-Method Evidence", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "evidence", "evidence_2d_bimodal_comparison.png")

    save_json_summary(
        "evidence",
        "evidence_benchmarks_results.json",
        {
            "settings": {
                "dimension": 2,
                "basis": "LegendreBasis(max_degree=5, total_degree)",
                "num_samples": 250,
                "method": "hmc",
                "num_steps": 600,
                "n_chains": 2,
            },
            "log_z_true": float(logz_true),
            "estimators": {
                "surrogate": {"log_z": float(logz_surr), "abs_bias": float(abs(logz_surr - logz_true))},
                "ris": {"log_z": float(logz_ris), "err": float(logz_err), "abs_bias": float(abs(logz_ris - logz_true))},
                "psis_ris": {"log_z": float(logz_psis), "err": float(err_psis), "abs_bias": float(abs(logz_psis - logz_true))},
                "truncated_ris": {"log_z": float(logz_tris), "err": float(err_tris), "abs_bias": float(abs(logz_tris - logz_true))},
                "bridge_250": {"log_z": float(logz_br), "err": float(err_br), "abs_bias": float(abs(logz_br - logz_true))},
            },
        },
        merge_key="2d_separated_bimodal",
    )


def test_sampler_evidence_4d_correlated_gaussian_ris():
    d = 4
    mean = np.full(d, 0.5)
    cov = _make_equicorrelated_cov(d=d, sigma=0.12, rho=0.5)
    sign, logdet = np.linalg.slogdet(cov)
    assert sign > 0
    inv_cov = np.linalg.inv(cov)
    norm_const = -0.5 * (d * np.log(2.0 * np.pi) + logdet)

    def target_4d(u):
        diff = u - mean
        return float(norm_const - 0.5 * (diff @ inv_cov @ diff))

    np.random.seed(777)
    basis = LegendreBasis(dimension=d, max_degree=2)
    sampler = Sampler(target_4d, basis, lmbda=1e-6)

    sampler.sample(
        num_samples=250,
        max_iters=10,
        method="hmc",
        hmc_steps=8,
        step_size=0.02,
        tau_Z=1e-3,
        tau_alpha=1e-3,
        tau_R2=0.95,
        patience_window=3,
    )
    prod_u, prod_y = sampler.sample_production(
        num_steps=1000,
        method="hmc",
        hmc_steps=8,
        step_size=0.02,
        n_chains=2,
        burn_in=100,
    )

    logz_ris, logz_err = sampler.estimate_evidence(prod_u, prod_y, method="ris")
    assert np.isfinite(logz_ris)
    assert logz_err >= 0.0
    assert abs(logz_ris - 0.0) < 0.15


def test_ris_corrects_misspecified_surrogate_bias():
    # Deliberately fit a low-degree polynomial (degree=2) to a bimodal 1D target
    # so the pure surrogate has significant approximation bias (> 0.05),
    # and verify RIS corrects it using posterior samples.
    mus = np.array([0.3, 0.7])
    sigmas = np.array([0.07, 0.07])
    weights = np.array([0.35, 0.65])

    def target_1d(u_arr):
        x = u_arr[0]
        return float(
            logsumexp([
                np.log(w) - 0.5 * np.log(2.0 * np.pi) - np.log(s) - 0.5 * ((x - m) / s) ** 2
                for m, s, w in zip(mus, sigmas, weights)
            ])
        )

    # Exact integral on [0, 1] via Gaussian CDFs
    z_true = sum(
        w * 0.5 * (erf((1.0 - m) / (s * np.sqrt(2.0))) - erf((0.0 - m) / (s * np.sqrt(2.0))))
        for m, s, w in zip(mus, sigmas, weights)
    )
    logz_true = float(np.log(z_true))

    rng = np.random.default_rng(42)
    u_fit = rng.uniform(0.0, 1.0, size=(200, 1))
    y_fit = np.array([target_1d(u) for u in u_fit])

    sampler = Sampler(target_1d, LegendreBasis(dimension=1, max_degree=2), lmbda=1e-6)
    sampler.surrogate.fit_ridge(u_fit, y_fit, lmbda=1e-6)

    logz_surr, _ = sampler.estimate_evidence(method="surrogate")
    assert abs(logz_surr - logz_true) > 0.05

    # Draw exact posterior samples (truncated to [0, 1]) via rejection sampling
    draws = []
    while len(draws) < 4000:
        c = rng.choice(2, p=weights)
        val = rng.normal(mus[c], sigmas[c])
        if 0.0 <= val <= 1.0:
            draws.append(val)
    u_post = np.array(draws)[:, None]
    y_post = np.array([target_1d(u) for u in u_post])

    logz_ris, logz_err = sampler.estimate_evidence(u_post, y_post, method="ris")
    logz_psis, err_psis = sampler.estimate_evidence(u_post, y_post, method="psis_ris")
    logz_tris, err_tris = sampler.estimate_evidence(u_post, y_post, method="truncated_ris")
    logz_br, err_br = sampler.estimate_evidence(
        u_post, y_post, method="bridge", n_bridge_samples=250, seed=42
    )
    assert logz_err >= 0.0
    assert abs(logz_ris - logz_true) < abs(logz_surr - logz_true)
    assert abs(logz_ris - logz_true) < 0.05
    assert abs(logz_psis - logz_true) < 0.06
    assert abs(logz_br - logz_true) < 0.10

    # Informative 2-panel bias-correction comparison plot
    u_line = np.linspace(0.01, 0.99, 250)[:, None]
    y_line_true = np.array([target_1d(u) for u in u_line])
    y_line_surr = sampler.surrogate.evaluate(u_line)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))
    ax1.plot(u_line[:, 0], y_line_true, "k-", lw=2.0, label="Exact bimodal $L(u)$")
    ax1.plot(u_line[:, 0], y_line_surr, "--", color="#d62728", lw=1.8, label="Misspecified deg-2 $\\tilde{L}(u)$")
    ax1.set_xlabel("$u$")
    ax1.set_ylabel("Log-density")
    ax1.set_title("Misspecified Surrogate vs Exact 1D Bimodal Target")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    m_labels = ["Surrogate\n(biased)", "RIS", "PSIS-RIS", "Truncated\nRIS", "Bridge\n(250 eval)"]
    m_vals = [logz_surr, logz_ris, logz_psis, logz_tris, logz_br]
    m_errs = [0.0, logz_err, err_psis, err_tris, err_br]
    m_cols = ["#7f7f7f", "#d62728", "#9467bd", "#2ca02c", "#1f77b4"]
    xp = np.arange(len(m_labels))
    ax2.axhline(logz_true, color="k", ls="--", lw=1.5, label=f"Exact $\\log Z = {logz_true:.4f}$")
    for i in range(len(m_labels)):
        ax2.errorbar(xp[i], m_vals[i], yerr=m_errs[i], fmt="o", color=m_cols[i], ms=7, capsize=4, lw=1.8)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(m_labels, fontsize=8.5)
    ax2.set_ylabel(r"Estimated $\log \hat{Z}$")
    ax2.set_title("Surrogate Bias Correction Across Evidence Methods")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.suptitle("Bias Correction on a Misspecified Low-Degree Surrogate", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "evidence", "ris_bias_correction_misspecified_surrogate.png")

    save_json_summary(
        "evidence",
        "evidence_benchmarks_results.json",
        {
            "settings": {"dimension": 1, "basis": "LegendreBasis(max_degree=2)", "expansion_patience": 999},
            "log_z_true": float(logz_true),
            "estimators": {
                "surrogate": {"log_z": float(logz_surr), "abs_bias": float(abs(logz_surr - logz_true))},
                "ris": {"log_z": float(logz_ris), "err": float(logz_err), "abs_bias": float(abs(logz_ris - logz_true))},
                "psis_ris": {"log_z": float(logz_psis), "err": float(err_psis), "abs_bias": float(abs(logz_psis - logz_true))},
                "truncated_ris": {"log_z": float(logz_tris), "err": float(err_tris), "abs_bias": float(abs(logz_tris - logz_true))},
                "bridge_250": {"log_z": float(logz_br), "err": float(err_br), "abs_bias": float(abs(logz_br - logz_true))},
            },
        },
        merge_key="misspecified_surrogate_1d",
    )


def test_evidence_bayes_factor_linear_gaussian_models():
    # Synthetic linear data: y = 2.0 * x + 0.5 + eps, eps ~ N(0, sigma_n^2)
    rng = np.random.default_rng(99)
    n_obs = 25
    sigma_n = 0.5
    x_data = np.linspace(-1.0, 1.0, n_obs)
    y_data = 2.0 * x_data + 0.5 + rng.normal(0.0, sigma_n, size=n_obs)

    def analytical_linear_uniform_logz(X, y):
        # Exact marginal log-likelihood for w ~ Uniform([-5, 5]^k)
        # where posterior std (~0.1-0.17) makes truncation at +-5 negligible (< 1e-50)
        k = X.shape[1]
        w_hat = np.linalg.solve(X.T @ X, X.T @ y)
        resid = y - X @ w_hat
        log_lik_max = (
            -0.5 * len(y) * np.log(2.0 * np.pi * sigma_n ** 2)
            - 0.5 * np.sum(resid ** 2) / (sigma_n ** 2)
        )
        _, logdet_prec = np.linalg.slogdet((X.T @ X) / (sigma_n ** 2))
        return float(
            log_lik_max + 0.5 * k * np.log(2.0 * np.pi) - 0.5 * logdet_prec - k * np.log(10.0)
        )

    # Model 1: intercept only (w0 ~ Uniform(-5, 5))
    X1 = np.ones((n_obs, 1))
    logz1_exact = analytical_linear_uniform_logz(X1, y_data)

    def loglik_m1(theta):
        resid = y_data - theta[0]
        return float(
            -0.5 * n_obs * np.log(2.0 * np.pi * sigma_n ** 2)
            - 0.5 * np.sum(resid ** 2) / (sigma_n ** 2)
        )

    np.random.seed(101)
    prior1 = Prior.from_distributions([("uniform", -5.0, 5.0)])
    sampler1 = Sampler(loglik_m1, LegendreBasis(dimension=1, max_degree=2), prior=prior1, lmbda=1e-6)
    sampler1.sample(
        num_samples=120,
        max_iters=8,
        method="hmc",
        hmc_steps=8,
        step_size=0.02,
        tau_Z=1e-3,
        tau_alpha=1e-3,
        tau_R2=0.95,
        patience_window=3,
    )
    u1, y1 = sampler1.sample_production(
        num_steps=600, method="hmc", hmc_steps=8, step_size=0.02, n_chains=2, burn_in=100
    )
    logz1_ris, _ = sampler1.estimate_evidence(u1, y1, method="ris")

    # Model 2: intercept + slope (w0, w1 ~ Uniform(-5, 5))
    X2 = np.column_stack([np.ones(n_obs), x_data])
    logz2_exact = analytical_linear_uniform_logz(X2, y_data)

    def loglik_m2(theta):
        resid = y_data - (theta[0] + theta[1] * x_data)
        return float(
            -0.5 * n_obs * np.log(2.0 * np.pi * sigma_n ** 2)
            - 0.5 * np.sum(resid ** 2) / (sigma_n ** 2)
        )

    prior2 = Prior.from_distributions([("uniform", -5.0, 5.0), ("uniform", -5.0, 5.0)])
    sampler2 = Sampler(loglik_m2, LegendreBasis(dimension=2, max_degree=2), prior=prior2, lmbda=1e-6)
    sampler2.sample(
        num_samples=120,
        max_iters=8,
        method="hmc",
        hmc_steps=8,
        step_size=0.02,
        tau_Z=1e-3,
        tau_alpha=1e-3,
        tau_R2=0.95,
        patience_window=3,
    )
    u2, y2 = sampler2.sample_production(
        num_steps=600, method="hmc", hmc_steps=8, step_size=0.02, n_chains=2, burn_in=100
    )
    logz2_ris, _ = sampler2.estimate_evidence(u2, y2, method="ris")

    assert abs(logz1_ris - logz1_exact) < 0.15
    assert abs(logz2_ris - logz2_exact) < 0.15

    bf_exact = logz2_exact - logz1_exact
    bf_ris = logz2_ris - logz1_ris
    assert abs(bf_ris - bf_exact) < 0.15
    assert bf_ris > 10.0  # Strongly favors linear model over intercept-only

    # Compare Bayes Factors across all evidence estimators
    bf_methods = {}
    for meth, kw in [
        ("surrogate", {}),
        ("ris", {}),
        ("psis_ris", {}),
        ("truncated_ris", {}),
        ("bridge", {"n_bridge_samples": 200, "seed": 42}),
    ]:
        z1_m, e1_m = sampler1.estimate_evidence(u1, y1, method=meth, **kw)
        z2_m, e2_m = sampler2.estimate_evidence(u2, y2, method=meth, **kw)
        bf_methods[meth] = (z2_m - z1_m, float(np.hypot(e1_m, e2_m)))

    # Informative 2-panel model comparison & Bayes factor plot
    th1_mean = np.mean(sampler1.map_u_to_theta(u1), axis=0)
    th2_mean = np.mean(sampler2.map_u_to_theta(u2), axis=0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))

    ax1.errorbar(x_data, y_data, yerr=sigma_n, fmt="o", ms=4, color="#2c3e50", alpha=0.8, label="Noisy data")
    ax1.plot(x_data, np.full_like(x_data, th1_mean[0]), "--", color="#d62728", lw=2.0,
             label=f"M1: intercept ({th1_mean[0]:.2f})")
    ax1.plot(x_data, th2_mean[0] + th2_mean[1] * x_data, "-", color="#1f77b4", lw=2.2,
             label=f"M2: linear ({th2_mean[0]:.2f} + {th2_mean[1]:.2f}x)")
    ax1.set_xlabel("$x$")
    ax1.set_ylabel("$y$")
    ax1.set_title("Competing Linear-Gaussian Models")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25)

    m_labels = list(bf_methods.keys())
    bf_vals = [bf_methods[k][0] for k in m_labels]
    bf_errs = [bf_methods[k][1] for k in m_labels]
    m_cols = ["#7f7f7f", "#d62728", "#9467bd", "#2ca02c", "#1f77b4"]
    xp = np.arange(len(m_labels))
    ax2.axhline(bf_exact, color="k", ls="--", lw=1.6, label=f"Exact $\\log B_{{21}} = {bf_exact:.2f}$")
    for i in range(len(m_labels)):
        ax2.errorbar(xp[i], bf_vals[i], yerr=bf_errs[i], fmt="o", color=m_cols[i], ms=7, capsize=4, lw=1.8)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(m_labels, fontsize=8.5)
    ax2.set_ylabel(r"Log Bayes Factor $\log B_{21} = \log Z_2 - \log Z_1$")
    ax2.set_title("Model Selection: Multi-Method Bayes Factor Comparison")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.suptitle("Bayesian Model Selection via Evidence Estimation", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "evidence", "bayes_factor_linear_models_comparison.png")

    save_json_summary(
        "evidence",
        "evidence_benchmarks_results.json",
        {
            "settings": {"n_obs": n_obs, "sigma_n": sigma_n, "models": ["M1_intercept", "M2_linear"]},
            "log_bf_exact": float(bf_exact),
            "bayes_factors": {
                k: {"log_bf": float(v[0]), "err": float(v[1]), "abs_bias": float(abs(v[0] - bf_exact))}
                for k, v in bf_methods.items()
            },
        },
        merge_key="bayes_factor_linear_models",
    )


# ---------------------------------------------------------------------------
# D. Methodological Improvements: Simplex Exact, Sparse Grid, Laplace QMC,
#    PSIS-RIS, Truncated RIS, Meng-Wong Bridge Sampling & IACT Diagnostics
# ---------------------------------------------------------------------------


def test_simplex_linear_basis_exact_log_evidence():
    from scipy.integrate import dblquad

    # 2D SimplexLinearBasis with interior nodes, including flat and steep nodal jumps
    basis_2d = SimplexLinearBasis(dimension=2)
    basis_2d.add_nodes(np.array([[0.35, 0.45], [0.70, 0.25]]))
    surr_2d = Surrogate(basis_2d)

    rng = np.random.default_rng(314)
    alpha_vals = rng.normal(0.0, 4.0, size=len(basis_2d.nodes))
    # Force two nearly identical nodal values to exercise coalescent Taylor branch
    alpha_vals[1] = alpha_vals[0] + 1e-12
    surr_2d.alpha = alpha_vals

    logz_exact = surr_2d.compute_log_evidence(method="exact")
    logz_auto = surr_2d.compute_log_evidence(method="auto")
    assert np.isclose(logz_exact, logz_auto, rtol=1e-12, atol=1e-12)

    # Compare against per-simplex numerical integration (smooth affine exponent per triangle)
    shift = float(np.max(alpha_vals))
    val_num = 0.0
    for s_idx in range(len(basis_2d.triangulation.simplices)):
        verts = basis_2d.triangulation.simplices[s_idx]
        p0, p1, p2 = basis_2d.nodes[verts]
        y0, y1, y2 = alpha_vals[verts]
        jac = abs(float(np.linalg.det(np.column_stack([p1 - p0, p2 - p0]))))
        tri_int, _ = dblquad(
            lambda b2, b1: float(
                np.exp((y0 * (1.0 - b1 - b2) + y1 * b1 + y2 * b2) - shift)
            ),
            0.0,
            1.0,
            0.0,
            lambda b1: 1.0 - b1,
            epsabs=1e-12,
            epsrel=1e-12,
        )
        val_num += jac * tri_int
    logz_ref = shift + float(np.log(val_num))
    assert abs(logz_exact - logz_ref) < 1e-11

    # 3D SimplexLinearBasis with extreme shift invariance
    basis_3d = SimplexLinearBasis(dimension=3)
    basis_3d.add_node([0.5, 0.5, 0.5])
    surr_3d = Surrogate(basis_3d)
    base_alpha = rng.uniform(-8.0, 8.0, size=len(basis_3d.nodes))
    surr_3d.alpha = base_alpha
    z_base = surr_3d.compute_log_evidence(method="exact")

    surr_3d.alpha = base_alpha + 450.0
    assert np.isclose(
        surr_3d.compute_log_evidence(method="exact"), z_base + 450.0, atol=1e-9
    )

    # Informative 2-panel comparison plot for 2D SimplexLinearBasis exact evidence
    logz_quad = surr_2d.compute_log_evidence(method="quadrature")
    logz_mc_4k = surr_2d.compute_log_evidence(method="mc", n_mc=4096)
    logz_mc_16k = surr_2d.compute_log_evidence(method="mc", n_mc=16384)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    nodes_2d = basis_2d.nodes
    tris = basis_2d.triangulation.simplices
    tpc = ax1.tripcolor(nodes_2d[:, 0], nodes_2d[:, 1], tris, alpha_vals, shading="gouraud", cmap="viridis")
    ax1.triplot(nodes_2d[:, 0], nodes_2d[:, 1], tris, color="white", lw=0.9, alpha=0.8)
    ax1.scatter(nodes_2d[:, 0], nodes_2d[:, 1], c="red", s=28, zorder=4, label="Simplex nodes")
    ax1.set_xlabel("$u_0$")
    ax1.set_ylabel("$u_1$")
    ax1.set_title("2D Delaunay Simplex Surrogate Log-Density")
    ax1.legend(fontsize=8)
    fig.colorbar(tpc, ax=ax1, fraction=0.046)

    err_labels = ["Exact\n(closed-form)", "Auto", "Quadrature", "Sobol MC\n(4,096)", "Sobol MC\n(16,384)"]
    err_vals = [
        max(abs(logz_exact - logz_ref), 1e-16),
        max(abs(logz_auto - logz_ref), 1e-16),
        max(abs(logz_quad - logz_ref), 1e-16),
        max(abs(logz_mc_4k - logz_ref), 1e-16),
        max(abs(logz_mc_16k - logz_ref), 1e-16),
    ]
    err_cols = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728", "#9467bd"]
    xp = np.arange(len(err_labels))
    ax2.bar(xp, err_vals, color=err_cols, alpha=0.88, width=0.55)
    ax2.set_yscale("log")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(err_labels, fontsize=8)
    ax2.set_ylabel(r"$|\log \hat{Z} - \log Z_{\mathrm{ref}}|$ (log scale)")
    ax2.set_title("2D Simplex Evidence Error vs dblquad Reference")
    ax2.grid(True, which="both", axis="y", alpha=0.25)

    fig.suptitle("SimplexLinearBasis Exact Analytical Integration vs Numerical Methods", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "evidence", "simplex_linear_exact_evidence_comparison.png")


def test_surrogate_sparse_grid_and_high_dim_laplace_mc():
    # 1. Smolyak sparse grid vs exact separable integral in 3D & 4D
    for d in (3, 4):
        i1, _ = quad(lambda x: np.exp(-3.0 * (x - 0.45) ** 2), 0.0, 1.0)
        logz_true_sep = d * float(np.log(i1))

        pts = qmc.Sobol(d=d, scramble=False).random_base2(m=9)
        y = -3.0 * np.sum((pts - 0.45) ** 2, axis=1)
        surr = Surrogate(LegendreBasis(dimension=d, max_degree=2))
        surr.fit_ridge(pts, y, lmbda=1e-12)

        logz_sg = surr.compute_log_evidence(method="sparse_grid", sparse_level=6)
        assert abs(logz_sg - logz_true_sep) < 5e-3

    # 2. Concentrated 6D correlated Gaussian (sigma = 0.05):
    #    Uniform Sobol QMC (16,384 pts) misses the peak by > 1.0 log-unit,
    #    whereas mode-aware laplace_mc (and method='auto') recovers log Z = 0.0 within 0.03!
    d = 6
    mean = np.full(d, 0.45)
    cov = _make_equicorrelated_cov(d=d, sigma=0.05, rho=0.5)
    pts_fit = qmc.Sobol(d=d, scramble=False).random_base2(m=10)
    y_fit = _correlated_gaussian_logpdf(pts_fit, mean, cov)

    surr_6d = Surrogate(LegendreBasis(dimension=d, max_degree=2))
    surr_6d.fit_ridge(pts_fit, y_fit, lmbda=1e-12)

    logz_unif_mc = surr_6d.compute_log_evidence(method="mc", n_mc=16384)
    logz_laplace = surr_6d.compute_log_evidence(method="laplace_mc", n_mc=4096)
    logz_auto = surr_6d.compute_log_evidence(method="auto", n_mc=4096)

    assert abs(logz_unif_mc - 0.0) > 0.5  # Demonstrates uniform QMC failure on sharp peak
    assert abs(logz_laplace - 0.0) < 0.03
    assert np.isclose(logz_auto, logz_laplace, atol=1e-12)

    # Comparison plot: Uniform Sobol QMC vs Laplace-QMC across d = 2, 4, 6 (and Sparse Grid)
    dims_cmp = [2, 4, 6]
    err_unif = []
    err_lap = []
    err_sg = []
    for d_cmp in dims_cmp:
        m_cmp = np.full(d_cmp, 0.45)
        c_cmp = _make_equicorrelated_cov(d=d_cmp, sigma=0.05, rho=0.5)
        p_cmp = qmc.Sobol(d=d_cmp, scramble=False).random_base2(m=10)
        s_cmp = Surrogate(LegendreBasis(dimension=d_cmp, max_degree=2))
        s_cmp.fit_ridge(p_cmp, _correlated_gaussian_logpdf(p_cmp, m_cmp, c_cmp), lmbda=1e-12)
        err_unif.append(abs(s_cmp.compute_log_evidence(method="mc", n_mc=16384)))
        err_lap.append(abs(s_cmp.compute_log_evidence(method="laplace_mc", n_mc=4096)))
        err_sg.append(abs(s_cmp.compute_log_evidence(method="sparse_grid", sparse_level=5)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    x_pos = np.arange(len(dims_cmp))
    w = 0.26
    ax1.bar(x_pos - w, err_unif, width=w, color="#d62728", alpha=0.85, label="Uniform Sobol MC (16,384)")
    ax1.bar(x_pos, err_sg, width=w, color="#ff7f0e", alpha=0.85, label="Sparse Grid (with Laplace fallback)")
    ax1.bar(x_pos + w, err_lap, width=w, color="#1f77b4", alpha=0.90, label="Laplace-QMC (4,096)")
    ax1.set_yscale("log")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"d = {d_cmp}" for d_cmp in dims_cmp])
    ax1.set_ylabel(r"$|\log \tilde{Z} - \log Z_{\mathrm{true}}|$ (log scale)")
    ax1.set_title(r"Concentrated Gaussian ($\sigma = 0.05, \rho = 0.5$)")
    ax1.legend(fontsize=8)
    ax1.grid(True, which="both", alpha=0.25)

    # Panel 2: Smolyak sparse-grid convergence on 4D separable Gaussian
    i1_sep, _ = quad(lambda x: np.exp(-3.0 * (x - 0.45) ** 2), 0.0, 1.0)
    logz_true_4d = 4.0 * float(np.log(i1_sep))
    pts_4d = qmc.Sobol(d=4, scramble=False).random_base2(m=9)
    surr_4d = Surrogate(LegendreBasis(dimension=4, max_degree=2))
    surr_4d.fit_ridge(pts_4d, -3.0 * np.sum((pts_4d - 0.45) ** 2, axis=1), lmbda=1e-12)
    levels = [2, 3, 4, 5, 6]
    sg_errs = [
        abs(surr_4d.compute_log_evidence(method="sparse_grid", sparse_level=lv) - logz_true_4d)
        for lv in levels
    ]
    ax2.semilogy(levels, sg_errs, "o-", color="#2ca02c", lw=2, label="Smolyak Clenshaw-Curtis")
    ax2.axhline(abs(surr_4d.compute_log_evidence(method="mc", n_mc=16384) - logz_true_4d),
                color="#d62728", ls="--", lw=1.4, label="Uniform Sobol MC (16,384)")
    ax2.set_xlabel("Smolyak Sparse Grid Level")
    ax2.set_ylabel(r"$|\log \tilde{Z} - \log Z_{\mathrm{true}}|$")
    ax2.set_title("4D Smooth Surrogate Integration Convergence")
    ax2.set_xticks(levels)
    ax2.legend(fontsize=8)
    ax2.grid(True, which="both", alpha=0.25)

    fig.suptitle("High-Dimensional Surrogate Log-Evidence Integration Comparison", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "evidence", "high_dim_surrogate_integration_comparison.png")


def test_heavy_tailed_surrogate_pathology_ris_alternatives():
    # Exact posterior on [0, 1]: concentrated Gaussian N(0.5, 0.06^2), true log Z = 0.0.
    # Corrupt the surrogate in the right tail (u > 0.65) with polynomial overshoot so
    # exp(L_tilde(u)) >> exp(L(u)), triggering infinite-variance RIS failure.
    sigma = 0.06

    def true_loglik(u):
        x = float(u[0]) if np.ndim(u) > 0 else float(u)
        return -0.5 * np.log(2.0 * np.pi * sigma ** 2) - 0.5 * ((x - 0.5) / sigma) ** 2

    sampler = Sampler(true_loglik, LegendreBasis(dimension=1, max_degree=4), lmbda=1e-8)
    u_grid = np.linspace(0.01, 0.99, 120)[:, None]
    y_corrupt = np.array([true_loglik(u) for u in u_grid])
    tail_mask = u_grid[:, 0] > 0.65
    y_corrupt[tail_mask] += 250.0 * ((u_grid[tail_mask, 0] - 0.65) ** 1.5)
    sampler.surrogate.fit_ridge(u_grid, y_corrupt, lmbda=1e-8)

    # Record initial i.i.d. uniform pool in history[0] so zero-extra-eval bridge works too
    rng = np.random.default_rng(2026)
    u_unif0 = rng.uniform(0.0, 1.0, size=(400, 1))
    y_unif0 = np.array([true_loglik(u) for u in u_unif0])
    sampler.history = [{"iteration": 0, "samples": u_unif0, "target_values": y_unif0}]

    u_post = np.clip(rng.normal(0.5, sigma, size=(2500, 1)), 0.0, 1.0)
    y_post = np.array([true_loglik(u) for u in u_post])

    # 1. Plain RIS warns about Pareto k >= 0.7 and fails catastrophically
    with pytest.warns(UserWarning, match="Pareto k"):
        logz_ris, _, diag_ris = sampler.estimate_evidence(
            u_post, y_post, method="ris", return_diagnostics=True
        )
    assert diag_ris["pareto_k"] >= 0.7
    assert abs(logz_ris - 0.0) > 5.0

    # 2. Truncated RIS (0 extra target evals) completely excises the corrupted tail!
    logz_tris, err_tris, diag_tris = sampler.estimate_evidence(
        u_post, y_post, method="truncated_ris", hpd_fraction=0.75, return_diagnostics=True
    )
    assert diag_tris["n_extra_evals"] == 0
    assert abs(logz_tris - 0.0) < 0.05
    assert 0.0 < err_tris < 0.05

    # 3. Bridge sampling with 0 extra target evals (reusing history[0]) & active mixture
    logz_br0, err_br0, diag_br0 = sampler.estimate_evidence(
        u_post, y_post, method="bridge", n_bridge_samples=0, return_diagnostics=True
    )
    assert diag_br0["n_extra_evals"] == 0
    assert abs(logz_br0 - 0.0) < 0.12
    assert err_br0 > 0.0

    logz_br, err_br, diag_br = sampler.estimate_evidence(
        u_post,
        y_post,
        method="bridge",
        n_bridge_samples=300,
        seed=42,
        return_diagnostics=True,
    )
    assert diag_br["n_extra_evals"] == 300
    assert abs(logz_br - 0.0) < 0.04
    assert 0.0 < err_br < 0.04

    # 4. PSIS-RIS stabilizes moderate heavy-tailed weights (0.4 < k < 0.75) vs raw RIS
    y_mod = np.array([true_loglik(u) for u in u_grid])
    y_mod[u_grid[:, 0] > 0.62] += 18.0 * ((u_grid[u_grid[:, 0] > 0.62, 0] - 0.62) ** 1.2)
    sampler.surrogate.fit_ridge(u_grid, y_mod, lmbda=1e-8)

    logz_raw_mod, err_raw_mod, diag_raw_mod = sampler.estimate_evidence(
        u_post, y_post, method="ris", return_diagnostics=True
    )
    logz_psis, err_psis, diag_psis = sampler.estimate_evidence(
        u_post, y_post, method="psis_ris", return_diagnostics=True
    )
    assert diag_psis["n_extra_evals"] == 0
    assert diag_psis["ess_weights"] >= diag_raw_mod["ess_weights"]
    assert err_psis <= err_raw_mod
    assert abs(logz_psis - 0.0) < 0.10

    # Comparison plot: Heavy-tailed surrogate pathology & estimator comparison
    sampler_corrupt = Sampler(true_loglik, LegendreBasis(dimension=1, max_degree=4), lmbda=1e-8)
    sampler_corrupt.surrogate.fit_ridge(u_grid, y_corrupt, lmbda=1e-8)
    u_plot = np.linspace(0.01, 0.99, 300)[:, None]
    y_true_plot = np.array([true_loglik(u) for u in u_plot])
    y_corr_plot = sampler_corrupt.surrogate.evaluate(u_plot)
    y_mod_plot = sampler.surrogate.evaluate(u_plot)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel 1: Target vs corrupted surrogates + HPD ellipsoid support
    ax = axes[0]
    ax.plot(u_plot[:, 0], y_true_plot, "k-", lw=2.0, label="Exact $L(u)$")
    ax.plot(u_plot[:, 0], y_corr_plot, "--", color="#d62728", lw=1.6, label=r"Severe overshoot $\tilde{L}(u)$")
    ax.plot(u_plot[:, 0], y_mod_plot, "-.", color="#ff7f0e", lw=1.6, label=r"Moderate overshoot $\tilde{L}(u)$")
    mu_p = float(np.mean(u_post))
    std_p = float(np.std(u_post))
    # 75% HPD interval in 1D Gaussian ~ +-1.15 sigma
    ax.axvspan(mu_p - 1.15 * std_p, mu_p + 1.15 * std_p, color="#2ca02c", alpha=0.16,
               label=r"Truncated RIS HPD $A_{0.75}$")
    ax.set_ylim(-45, 25)
    ax.set_xlabel("$u$")
    ax.set_ylabel("Log-density")
    ax.set_title("Surrogate Tail Overshoot vs HPD Support")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(True, alpha=0.25)

    # Panel 2: Severe overshoot estimator comparison
    ax = axes[1]
    labels_sev = ["Surrogate\nonly", "Plain RIS\n(k>=0.7)", "Truncated\nRIS (0 eval)", "Bridge\n(0 eval)", "Bridge\n(300 eval)"]
    vals_sev = [
        diag_ris["log_z_surrogate"],
        logz_ris,
        logz_tris,
        logz_br0,
        logz_br,
    ]
    errs_sev = [0.0, 0.0, err_tris, err_br0, err_br]
    colors_sev = ["#7f7f7f", "#d62728", "#2ca02c", "#1f77b4", "#17becf"]
    xp = np.arange(len(labels_sev))
    ax.axhline(0.0, color="k", ls=":", lw=1.4, label="Exact $\\log Z = 0$")
    for idx_b in range(len(labels_sev)):
        ax.errorbar(
            xp[idx_b], vals_sev[idx_b], yerr=errs_sev[idx_b],
            fmt="o", color=colors_sev[idx_b], markersize=7, capsize=4, lw=1.8
        )
    ax.set_xticks(xp)
    ax.set_xticklabels(labels_sev, fontsize=8)
    ax.set_ylabel(r"Estimated $\log \hat{Z}$")
    ax.set_title("Severe Overshoot: Plain RIS Failure vs Fixes")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel 3: Moderate overshoot zoom (RIS vs PSIS-RIS)
    ax = axes[2]
    labels_mod = ["Surrogate\nonly", "Plain RIS", "PSIS-RIS\n(0 eval)"]
    vals_mod = [diag_raw_mod["log_z_surrogate"], logz_raw_mod, logz_psis]
    errs_mod = [0.0, err_raw_mod, err_psis]
    colors_mod = ["#7f7f7f", "#ff7f0e", "#9467bd"]
    xp_m = np.arange(len(labels_mod))
    ax.axhline(0.0, color="k", ls=":", lw=1.4, label="Exact $\\log Z = 0$")
    for idx_b in range(len(labels_mod)):
        ax.errorbar(
            xp_m[idx_b], vals_mod[idx_b], yerr=errs_mod[idx_b],
            fmt="s", color=colors_mod[idx_b], markersize=7, capsize=4, lw=1.8
        )
    ax.set_xticks(xp_m)
    ax.set_xticklabels(labels_mod, fontsize=8.5)
    ax.set_ylabel(r"Estimated $\log \hat{Z}$")
    ax.set_title(
        f"Moderate Tail: ESS {diag_raw_mod['ess_weights']:.0f} -> {diag_psis['ess_weights']:.0f}"
    )
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    fig.suptitle("Reverse Importance Sampling Pathology & Tail-Safe Alternatives", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "evidence", "ris_pathology_and_alternatives_comparison.png")


def test_new_estimators_shift_invariance_and_correlated_chain_iact():
    rng = np.random.default_rng(555)
    sigma = 0.12

    def make_target(c):
        return lambda u: float(
            c - np.log(2.0 * np.pi * sigma ** 2) - 0.5 * np.sum(((u - 0.5) / sigma) ** 2)
        )

    # Generate strongly autocorrelated AR(1)-like Markov chains in [0, 1]^2
    n_chains, n_steps, d = 3, 400, 2
    chains = np.empty((n_chains, n_steps, d), dtype=float)
    rho_ar = 0.92
    for c_idx in range(n_chains):
        x = rng.normal(0.0, sigma, size=d)
        for t in range(n_steps):
            x = rho_ar * x + np.sqrt(1.0 - rho_ar ** 2) * rng.normal(0.0, sigma, size=d)
            chains[c_idx, t] = np.clip(0.5 + x, 1e-4, 1.0 - 1e-4)

    y_chains_0 = np.apply_along_axis(make_target(0.0), -1, chains)
    u_fit = rng.uniform(0.0, 1.0, size=(150, d))

    sampler_0 = Sampler(make_target(0.0), LegendreBasis(d, 2), lmbda=1e-6)
    sampler_0.surrogate.fit_ridge(
        u_fit, np.array([make_target(0.0)(u) for u in u_fit]) + rng.normal(0, 0.3, 150), lmbda=1e-6
    )

    # Compare 3D correlated chains SE vs shuffled i.i.d. flat array SE
    _, se_corr, diag_corr = sampler_0.estimate_evidence(
        chains, y_chains_0, method="ris", return_diagnostics=True
    )
    perm = rng.permutation(n_chains * n_steps)
    u_flat_shuf = chains.reshape(-1, d)[perm]
    y_flat_shuf = y_chains_0.ravel()[perm]
    _, se_iid, diag_iid = sampler_0.estimate_evidence(
        u_flat_shuf, y_flat_shuf, method="ris", return_diagnostics=True
    )

    assert diag_corr["iact_weights"] > 2.5
    assert diag_iid["iact_weights"] == 1.0
    assert se_corr > 1.5 * se_iid

    # Verify exact shift invariance (+500 / -500) for psis_ris, truncated_ris, and bridge
    u_prop = rng.uniform(0.0, 1.0, size=(200, d))
    y_prop_0 = np.array([make_target(0.0)(u) for u in u_prop])

    res_0 = {}
    for meth in ("psis_ris", "truncated_ris", "bridge"):
        kw = (
            {"proposal_samples": u_prop, "proposal_target_values": y_prop_0}
            if meth == "bridge"
            else {}
        )
        res_0[meth] = sampler_0.estimate_evidence(chains, y_chains_0, method=meth, **kw)

    fit_noise = rng.normal(0, 0.3, 150)
    sampler_0.surrogate.fit_ridge(
        u_fit, np.array([make_target(0.0)(u) for u in u_fit]) + fit_noise, lmbda=1e-6
    )
    for meth in ("psis_ris", "truncated_ris", "bridge"):
        kw = (
            {"proposal_samples": u_prop, "proposal_target_values": y_prop_0}
            if meth == "bridge"
            else {}
        )
        res_0[meth] = sampler_0.estimate_evidence(chains, y_chains_0, method=meth, **kw)

    for shift in (500.0, -500.0):
        sampler_c = Sampler(make_target(shift), LegendreBasis(d, 2), lmbda=1e-6)
        sampler_c.surrogate.fit_ridge(
            u_fit,
            np.array([make_target(shift)(u) for u in u_fit]) + fit_noise,
            lmbda=1e-6,
        )
        for meth in ("psis_ris", "truncated_ris", "bridge"):
            kw = (
                {"proposal_samples": u_prop, "proposal_target_values": y_prop_0 + shift}
                if meth == "bridge"
                else {}
            )
            zc, sec = sampler_c.estimate_evidence(
                chains, y_chains_0 + shift, method=meth, **kw
            )
            z0, se0 = res_0[meth]
            assert np.isclose(zc, z0 + shift, atol=1e-6)
            assert np.isclose(sec, se0, rtol=1e-5, atol=1e-8)

    # Comparison plot: IACT-corrected SE vs i.i.d. SE, and shift invariance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0))
    ax1.bar(
        ["Shuffled i.i.d.\n(IACT = 1.0)", f"Correlated MCMC\n(IACT = {diag_corr['iact_weights']:.1f})"],
        [se_iid, se_corr],
        color=["#7f7f7f", "#1f77b4"],
        width=0.5,
        alpha=0.88,
    )
    ax1.set_ylabel(r"Reported $\hat{\sigma}_{\log Z}$")
    ax1.set_title("Autocorrelation-Aware Uncertainty Scaling")
    ax1.grid(True, axis="y", alpha=0.25)

    shifts = [-500.0, 0.0, 500.0]
    for meth, col, mk in [("psis_ris", "#9467bd", "o"), ("truncated_ris", "#2ca02c", "s"), ("bridge", "#1f77b4", "^")]:
        residuals = []
        for sh in shifts:
            sc = Sampler(make_target(sh), LegendreBasis(d, 2), lmbda=1e-6)
            sc.surrogate.fit_ridge(
                u_fit, np.array([make_target(sh)(u) for u in u_fit]) + fit_noise, lmbda=1e-6
            )
            kw = {"proposal_samples": u_prop, "proposal_target_values": y_prop_0 + sh} if meth == "bridge" else {}
            zc, _ = sc.estimate_evidence(chains, y_chains_0 + sh, method=meth, **kw)
            residuals.append(abs((zc - sh) - res_0[meth][0]))
        ax2.plot(shifts, residuals, marker=mk, color=col, lw=1.6, label=meth)
    ax2.set_xlabel("Log-Likelihood Constant Shift $C$")
    ax2.set_ylabel(r"$|(\hat{Z}_C - C) - \hat{Z}_0|$")
    ax2.set_title("Exact Shift Invariance ($C \\in \\{-500, 0, +500\\}$)")
    ax2.set_xticks(shifts)
    ax2.legend(fontsize=8.5)
    ax2.grid(True, alpha=0.25)

    fig.suptitle("Correlated Chain Uncertainty & Numerical Shift Invariance", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "evidence", "correlated_iact_and_shift_invariance.png")


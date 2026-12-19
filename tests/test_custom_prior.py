"""Unit and integration tests for grid-interpolated custom priors."""
import pickle

import numpy as np
import pytest
from scipy.stats import norm, wasserstein_distance

import basilar as bs


def _gaussian_1d_ll(theta, likelihood_mu=1.0, likelihood_sigma=0.8):
    return -0.5 * ((theta[0] - likelihood_mu) / likelihood_sigma) ** 2


def test_custom_1d_matches_normal_and_roundtrip():
    mu, sigma = 1.5, 0.75
    for interp in ("linear", "pchip"):
        prior = bs.Prior.from_log_prior(
            lambda x: -0.5 * ((x - mu) / sigma) ** 2,
            bounds=(mu - 6.0 * sigma, mu + 6.0 * sigma),
            n_grid=2048,
            interp=interp,
            names=["x"],
        )
        u = np.linspace(0.002, 0.998, 500)
        th = prior.map_u_to_theta(u[:, None])[:, 0]
        th_exact = norm.ppf(u, loc=mu, scale=sigma)
        assert np.max(np.abs(th - th_exact)) < 5e-3

        u_rt = prior.map_theta_to_u(th[:, None])[:, 0]
        assert np.max(np.abs(u_rt - u)) < 5e-4

        samples = prior.sample(4000, seed=7)[:, 0]
        w1 = wasserstein_distance(samples, norm.rvs(loc=mu, scale=sigma, size=4000, random_state=7))
        assert w1 < 0.05


def test_custom_1d_bimodal_and_hard_support_cutoff():
    def bimodal_with_gap(x):
        x = np.asarray(x, dtype=float)
        # Hard cutoff outside [-3, -0.5] U [0.5, 3]
        in_supp = ((x >= -3.0) & (x <= -0.5)) | ((x >= 0.5) & (x <= 3.0))
        val = np.logaddexp(
            np.log(0.7) - 0.5 * ((x + 1.5) / 0.3) ** 2,
            np.log(0.3) - 0.5 * ((x - 1.5) / 0.3) ** 2,
        )
        return np.where(in_supp, val, -np.inf)

    prior = bs.Prior.from_log_prior(bimodal_with_gap, bounds=(-4.0, 4.0), n_grid=2048)
    s = prior.sample(8000, seed=11)[:, 0]
    frac_neg = np.mean(s < 0.0)
    assert abs(frac_neg - 0.70) < 0.03
    # Samples should avoid the zero-density gap (-0.45, 0.45)
    assert np.mean((s > -0.45) & (s < 0.45)) < 0.002


def test_custom_prior_errors_and_mixed_from_distributions():
    with pytest.raises(ValueError, match="no finite values"):
        bs.Prior.from_log_prior(lambda x: -np.inf, bounds=(0.0, 1.0))

    prior = bs.Prior.from_distributions(
        [
            {"type": "custom", "log_prior": lambda x: -0.5 * (x / 1.5) ** 2, "a": -8.0, "b": 8.0, "n_grid": 1024},
            {"type": "uniform", "a": 0.0, "b": 2.0 * np.pi, "boundary": "periodic"},
            ("normal", 2.0, 0.5),
        ],
        names=["c", "phi", "z"],
    )
    assert prior.dim == 3
    assert prior.boundaries == ["reflective", "periodic", "reflective"]
    # Verify picklability even when built from a lambda
    restored = pickle.loads(pickle.dumps(prior))
    u = np.array([[0.5, 0.25, 0.5], [0.8413, 0.5, 0.1587]])
    np.testing.assert_allclose(restored.map_u_to_theta(u), prior.map_u_to_theta(u))


def test_joint_2d_correlated_custom_prior():
    rho = 0.8

    def corr_gauss(pts):
        x, y = pts[:, 0], pts[:, 1]
        return -0.5 / (1.0 - rho ** 2) * (x ** 2 - 2.0 * rho * x * y + y ** 2)

    prior = bs.Prior.from_log_prior(
        corr_gauss,
        bounds=[(-5.0, 5.0), (-5.0, 5.0)],
        n_grid=128,
        interp="linear",
        joint=True,
        names=["x", "y"],
    )
    samples = prior.sample(8000, seed=42)
    emp_cov = np.cov(samples.T)
    assert abs(emp_cov[0, 0] - 1.0) < 0.06
    assert abs(emp_cov[1, 1] - 1.0) < 0.06
    assert abs(emp_cov[0, 1] - rho) < 0.06

    # Round-trip invertibility
    u = np.random.default_rng(123).uniform(0.02, 0.98, size=(200, 2))
    th = prior.map_u_to_theta(u)
    u_rt = prior.map_theta_to_u(th)
    np.testing.assert_allclose(u_rt, u, atol=2e-3)


def test_custom_prior_end_to_end_sampler_and_multiprocessing():
    # Analytical Gaussian prior N(0, 1) * Gaussian likelihood N(2, 1)
    # Posterior: N(1, 0.5), log Z = -0.5 * log(2*pi*(1+1)) - 0.5 * (2-0)^2 / (1+1) = -0.5*log(4*pi) - 1
    prior = bs.Prior.from_log_prior(
        lambda x: -0.5 * x ** 2,
        bounds=(-6.0, 6.0),
        n_grid=2048,
        names=["theta"],
    )
    basis = bs.LegendreBasis(dimension=1, max_degree=4)
    sampler = bs.Sampler(_gaussian_1d_ll, basis, prior=prior, seed=42)
    sampler.fit_surrogate(num_samples=64, max_iters=6, method="hmc", hmc_steps=4, step_size=0.05)
    cu, cy = sampler.sample_production(
        num_steps=300, method="hmc", hmc_steps=4, n_chains=2, n_jobs=2, burn_in=100, return_chains=True
    )
    lz, se = sampler.estimate_evidence(cu, cy, method="psis_ris")
    # Note: _gaussian_1d_ll omits -0.5*log(2*pi*0.8^2), so exact log Z for _gaussian_1d_ll(mu=1, sigma=0.8) under N(0,1):
    # E_{N(0,1)}[exp(-0.5*(x-1)^2/0.64)] = sqrt(0.64 / 1.64) * exp(-0.5 * 1^2 / 1.64)
    log_z_true = 0.5 * np.log(0.64 / 1.64) - 0.5 / 1.64
    assert abs(lz - log_z_true) < max(4.0 * se, 0.03)

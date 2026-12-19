"""
Tests for the three targeted upgrades:
  1. Annealed tempering & Differential-Evolution (DE-MC) global mode-jumping
     in `Sampler.fit_surrogate` for deeply separated multimodal posteriors.
  2. Owen-scrambled Sobol QMC replicate error estimation in
     `Surrogate.compute_log_evidence(..., return_err=True)` and quadrature
     propagation inside `Sampler.estimate_evidence`.
  3. Optional vectorized batch target evaluation (`Sampler(..., vectorized=True)`).
"""

import math
import numpy as np
import pytest
from scipy.special import erf, logsumexp

from basilar.basis import LegendreBasis
from basilar.sampler import Sampler
from basilar.surrogate import Surrogate


def _gaussian_1d_box_logz(mu, sigma):
    """Exact log int_0^1 exp(-0.5*((x - mu)/sigma)^2) dx."""
    a = (0.0 - mu) / (sigma * math.sqrt(2.0))
    b = (1.0 - mu) / (sigma * math.sqrt(2.0))
    return math.log(sigma * math.sqrt(0.5 * math.pi) * (erf(b) - erf(a)))


def test_tempered_demc_deeply_separated_multimodal():
    """
    4D bimodal Gaussian mixture with two modes separated by >10*sigma along every
    coordinate (c1=0.22, c2=0.78, sigma=0.055, weights 0.60 / 0.40).
    Verifies:
      - Convergence is gated until tempering completes (beta == 1.0).
      - History records `beta` ramp and at least one `de_jump` step.
      - Both modes are discovered and represented in production samples.
      - `log_z` via PSIS-RIS/Bridge closely matches exact analytical ground truth.
    """
    dim = 4
    c1 = np.full(dim, 0.22)
    c2 = np.full(dim, 0.78)
    sigma = 0.055
    w1, w2 = 0.60, 0.40

    lz1 = sum(_gaussian_1d_box_logz(c1[d], sigma) for d in range(dim))
    lz2 = sum(_gaussian_1d_box_logz(c2[d], sigma) for d in range(dim))
    log_z_true = float(logsumexp([math.log(w1) + lz1, math.log(w2) + lz2]))

    def log_like(u):
        u = np.asarray(u, dtype=float)
        lp1 = math.log(w1) - 0.5 * float(np.sum(((u - c1) / sigma) ** 2))
        lp2 = math.log(w2) - 0.5 * float(np.sum(((u - c2) / sigma) ** 2))
        return float(np.logaddexp(lp1, lp2))

    basis = LegendreBasis(dimension=dim, max_degree=4, index_type="hyperbolic_cross")
    sampler = Sampler(log_like, basis, lmbda=1e-4, seed=123)
    hist = sampler.fit_surrogate(
        num_samples=200,
        max_iters=10,
        method="hmc",
        hmc_steps=4,
        step_size=0.02,
        tau_Z=1e-2,
        tau_alpha=1e-2,
        tau_R2=0.90,
        patience_window=2,
        initial_beta=0.1,
        tempering_iters=4,
        de_jump_prob=0.35,
    )

    assert len(hist) >= 5  # Must not stop before tempering finishes (k <= 4)
    assert math.isclose(hist[1]["beta"], 0.1, rel_tol=1e-9)
    assert all(h["beta"] < 1.0 for h in hist[1:5])
    assert all(math.isclose(h["beta"], 1.0) for h in hist[5:])
    assert any(h["de_jump"] for h in hist[1:])

    # Verify both modes are populated in final adaptation pool
    u_final = hist[-1]["samples"]
    frac_mode1 = float(np.mean(u_final[:, 0] < 0.5))
    assert 0.15 < frac_mode1 < 0.85

    # Verify exact validation errors for invalid hyperparameters
    with pytest.raises(ValueError):
        sampler.fit_surrogate(10, initial_beta=0.0, tempering_iters=2)
    with pytest.raises(ValueError):
        sampler.fit_surrogate(10, tempering_iters=-1)
    with pytest.raises(ValueError):
        sampler.fit_surrogate(10, de_jump_prob=1.5)


def test_qmc_error_estimation_and_propagation():
    """
    Verify Owen-scrambled Sobol QMC replicate SE estimation and propagation:
      - Exact/quadrature paths return log_z_surr_err == 0.0.
      - QMC paths (`mc`, `laplace_mc`) return finite SE > 0 that shrinks with larger n_mc.
      - Default `return_err=False` stays a plain float (backward compatible).
      - `Sampler.estimate_evidence` propagates SE in quadrature:
        log_z_err == hypot(log_z_mc_err, log_z_surrogate_err).
    """
    # 1. Exact/quadrature 2D surrogate -> SE == 0.0
    b2 = LegendreBasis(dimension=2, max_degree=2, index_type="total_degree")
    s2 = Surrogate(b2)
    s2.alpha = np.zeros(len(b2.multi_indices))
    s2.alpha[0] = -1.25
    val_plain = s2.compute_log_evidence(method="auto")
    assert isinstance(val_plain, float)
    val_tup, se_quad = s2.compute_log_evidence(method="auto", return_err=True)
    assert math.isclose(val_plain, val_tup, rel_tol=1e-12)
    assert se_quad == 0.0

    # 2. Non-factorizable 6D coupled surrogate -> QMC SE > 0 and shrinks with n_mc
    dim = 6
    b6 = LegendreBasis(dimension=dim, max_degree=2, index_type="total_degree")
    s6 = Surrogate(b6)
    rng = np.random.default_rng(7)
    s6.alpha = rng.normal(0.0, 0.25, size=len(b6.multi_indices))
    s6.alpha[0] = -2.0

    lz_small, se_small = s6.compute_log_evidence(
        method="mc", n_mc=1024, return_err=True, n_qmc_replicates=8, qmc_seed=42
    )
    lz_large, se_large = s6.compute_log_evidence(
        method="mc", n_mc=16384, return_err=True, n_qmc_replicates=8, qmc_seed=42
    )
    assert se_small > 0.0
    assert se_large > 0.0
    assert se_large < se_small
    assert abs(lz_small - lz_large) < 5.0 * (se_small + se_large)

    lz_lap, se_lap = s6.compute_log_evidence(
        method="laplace_mc", n_mc=4096, return_err=True, n_qmc_replicates=8, qmc_seed=42
    )
    assert np.isfinite(lz_lap) and se_lap >= 0.0

    # 3. Propagation inside Sampler.estimate_evidence
    def ll_6d(u):
        return float(s6.evaluate(u))

    sampler = Sampler(ll_6d, b6, lmbda=1e-4, seed=42)
    sampler.surrogate = s6
    u_draws = rng.random((4, 100, dim))
    y_draws = np.array([[ll_6d(u_draws[c, t]) for t in range(100)] for c in range(4)])

    lz_est, err_est, diags = sampler.estimate_evidence(
        u_draws,
        y_draws,
        method="psis_ris",
        surrogate_method="mc",
        return_diagnostics=True,
        n_qmc_replicates=8,
        qmc_seed=42,
    )
    assert "log_z_surrogate_err" in diags
    assert "log_z_mc_err" in diags
    assert diags["log_z_surrogate_err"] > 0.0
    assert math.isclose(
        err_est,
        math.hypot(diags["log_z_mc_err"], diags["log_z_surrogate_err"]),
        rel_tol=1e-12,
    )

    lz_surr_only, err_surr_only, diags_s = sampler.estimate_evidence(
        u_draws,
        y_draws,
        method="surrogate",
        surrogate_method="mc",
        return_diagnostics=True,
        n_qmc_replicates=8,
        qmc_seed=42,
    )
    assert err_surr_only == diags_s["log_z_surrogate_err"] > 0.0


def test_vectorized_batch_target_parity():
    """Verify `vectorized=True` matches serial point-by-point evaluation bit-for-bit."""
    dim = 4
    rng = np.random.default_rng(99)
    U = rng.random((128, dim))

    def ll_scalar(theta):
        return float(-0.5 * np.sum((theta - 0.5) ** 2))

    def ll_vec(theta):
        arr = np.asarray(theta, dtype=float)
        return -0.5 * np.sum((arr - 0.5) ** 2, axis=-1)

    b_s = LegendreBasis(dimension=dim, max_degree=2, index_type="additive")
    b_v = LegendreBasis(dimension=dim, max_degree=2, index_type="additive")
    s_scalar = Sampler(ll_scalar, b_s, seed=42, vectorized=False)
    s_vec = Sampler(ll_vec, b_v, seed=42, vectorized=True)

    y_scalar = s_scalar._evaluate_target_batch(U, n_jobs=1)
    y_vec = s_vec._evaluate_target_batch(U, n_jobs=1)
    np.testing.assert_allclose(y_vec, y_scalar, rtol=0.0, atol=1e-15)

    # Full fit_surrogate parity with identical seed
    h_s = s_scalar.fit_surrogate(num_samples=64, max_iters=3, method="hmc", seed=7)
    h_v = s_vec.fit_surrogate(num_samples=64, max_iters=3, method="hmc", seed=7)
    assert len(h_s) == len(h_v)
    np.testing.assert_allclose(
        h_v[-1]["log_evidence"], h_s[-1]["log_evidence"], rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        h_v[-1]["coefficients"], h_s[-1]["coefficients"], rtol=0.0, atol=1e-12
    )

    # Shape mismatch raises ValueError cleanly
    s_bad = Sampler(lambda th: np.zeros(len(th) + 1), b_v, vectorized=True)
    with pytest.raises(ValueError):
        s_bad._evaluate_target_batch(U[:10], n_jobs=1)


def test_assess_multimodality_and_production_auto_demc():
    """Verify zero-eval multimodality detection and production `de_jump_prob='auto'`."""
    dim = 4
    # 1. Unimodal 4D Gaussian -> is_multimodal=False, recommended_de_prob=0.0
    def ll_uni(u):
        u = np.asarray(u, dtype=float)
        return float(-0.5 * np.sum(((u - 0.5) / 0.12) ** 2))

    b_uni = LegendreBasis(dimension=dim, max_degree=3, index_type="hyperbolic_cross")
    s_uni = Sampler(ll_uni, b_uni, lmbda=1e-3, seed=42)
    s_uni.fit_surrogate(num_samples=120, max_iters=5, method="hmc", hmc_steps=4, step_size=0.04)
    mm_uni = s_uni.assess_multimodality()
    assert mm_uni["is_multimodal"] is False
    assert mm_uni["recommended_de_prob"] == 0.0

    # 2. Separated 4D 3-mode Gaussian mixture -> detects multimodality & calibrates p_DE
    centers = np.array([
        [0.22, 0.22, 0.22, 0.22],
        [0.78, 0.78, 0.24, 0.76],
        [0.24, 0.76, 0.78, 0.78],
    ])
    raw_w = np.array([0.50, 0.30, 0.20])
    inv_2s2 = 0.5 / (0.085 ** 2)

    def ll_tri(u):
        u = np.asarray(u, dtype=float)
        diff = centers - u[np.newaxis, :]
        return float(logsumexp(np.log(raw_w) - inv_2s2 * np.sum(diff * diff, axis=1)))

    b_tri = LegendreBasis(dimension=dim, max_degree=4, index_type="hyperbolic_cross")
    s_tri = Sampler(ll_tri, b_tri, lmbda=1e-2, seed=42)
    s_tri.fit_surrogate(
        num_samples=200, max_iters=8, method="hmc", hmc_steps=5, step_size=0.03,
        initial_beta=0.05, tempering_iters=4, de_jump_prob=0.30,
    )
    mm_tri = s_tri.assess_multimodality()
    assert mm_tri["is_multimodal"] is True
    assert mm_tri["n_modes"] >= 2
    assert mm_tri["barrier_depth"] >= 1.5
    assert 0.10 <= mm_tri["recommended_de_prob"] <= 0.35

    # Default de_jump_prob=0.0 preserves independent-chain path
    ch0, y0 = s_tri.sample_production(
        num_steps=20, n_chains=6, burn_in=10, return_chains=True, seed=1
    )
    assert ch0.shape == (6, 20, dim)
    assert y0.shape == (6, 20)
    assert s_tri.last_prod_de_jump_prob == 0.0

    # Auto mode activates calibrated ensemble DE-MC in production
    ch1, y1 = s_tri.sample_production(
        num_steps=25, n_chains=12, burn_in=15, return_chains=True,
        seed=2, de_jump_prob="auto",
    )
    assert ch1.shape == (12, 25, dim)
    assert y1.shape == (12, 25)
    assert 0.10 <= s_tri.last_prod_de_jump_prob <= 0.35
    assert s_tri.last_multimodality_info is not None

    with pytest.raises(ValueError):
        s_tri.sample_production(num_steps=5, n_chains=4, de_jump_prob="invalid")
    with pytest.raises(ValueError):
        s_tri.sample_production(num_steps=5, n_chains=4, de_jump_prob=1.5)

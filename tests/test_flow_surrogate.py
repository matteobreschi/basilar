import pickle
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erf, logsumexp, roots_legendre

from basilar import BasisSurrogate, FlowSurrogate, LegendreBasis, Prior, Sampler


def _picklable_2d_gaussian(theta):
    """Module-level picklable 2D correlated Gaussian on [0, 1]^2."""
    diff = theta - np.array([0.42, 0.58])
    cov = np.array([[0.015, 0.008], [0.008, 0.015]])
    inv_cov = np.linalg.inv(cov)
    return float(-0.5 * (diff @ inv_cov @ diff))


def _twisted_banana_2d(u):
    """2D curved banana on [0, 1]^2 with known log Z = -4.1588830833596715."""
    x = 4.0 * u[0] - 2.0
    y = 4.0 * u[1] - 2.0
    return float(-0.5 * (x ** 2) - 5.0 * ((y - (x ** 2 - 1.0)) ** 2))


def _bimodal_2d(u):
    """2D asymmetric separated Gaussian mixture on [0, 1]^2."""
    m1 = np.array([0.28, 0.30])
    m2 = np.array([0.74, 0.70])
    s = 0.075
    inv_2s2 = 0.5 / (s ** 2)
    lp1 = np.log(0.65) - np.log(2.0 * np.pi * s * s) - inv_2s2 * np.sum((u - m1) ** 2)
    lp2 = np.log(0.35) - np.log(2.0 * np.pi * s * s) - inv_2s2 * np.sum((u - m2) ** 2)
    return float(np.logaddexp(lp1, lp2))


def test_flow_surrogate_api_normalization_gradients_and_snapshot():
    rng = np.random.default_rng(12)

    # 1D FlowSurrogate (tests PiecewiseRationalQuadraticCDF path)
    u1 = rng.uniform(0.0, 1.0, size=(120, 1))
    y1 = -0.5 * ((u1[:, 0] - 0.35) / 0.12) ** 2
    flow1 = FlowSurrogate(
        dimension=1, n_transforms=3, num_bins=6, epochs_init=60, epochs_step=20, seed=7
    )
    flow1.fit_initial(u1, y1)

    gl_x, gl_w = roots_legendre(256)
    nodes_1d = 0.5 * (gl_x + 1.0)
    wts_1d = 0.5 * gl_w
    z_int_1d = float(np.sum(wts_1d * np.exp(flow1.log_prob(nodes_1d[:, np.newaxis]))))
    assert np.isclose(z_int_1d, 1.0, rtol=1e-4, atol=1e-4)

    # Check 1D finite-difference gradient
    pt1 = np.array([0.41])
    g_anal_1 = flow1.gradient(pt1)
    eps = 1e-6
    g_num_1 = (flow1.evaluate(pt1 + eps) - flow1.evaluate(pt1 - eps)) / (2.0 * eps)
    assert np.allclose(g_anal_1, g_num_1, rtol=1e-4, atol=1e-4)

    # 2D pure FlowSurrogate AND 2D FlowSurrogate + z-space residual_basis
    u2 = rng.uniform(0.0, 1.0, size=(200, 2))
    y2 = np.array([_twisted_banana_2d(pt) for pt in u2])

    for res_basis in (None, LegendreBasis(dimension=2, max_degree=2, index_type="additive")):
        flow2 = FlowSurrogate(
            dimension=2,
            n_transforms=4,
            n_neurons=32,
            num_bins=6,
            epochs_init=80,
            epochs_step=30,
            residual_basis=res_basis,
            seed=11,
        )
        flow2.fit_initial(u2, y2)

        # Normalized integral on [0, 1]^2 via 2D Gauss-Legendre across conditional spline creases
        gl2_x, gl2_w = roots_legendre(96)
        n2 = 0.5 * (gl2_x + 1.0)
        w2 = 0.5 * gl2_w
        gx, gy = np.meshgrid(n2, n2, indexing="ij")
        wx, wy = np.meshgrid(w2, w2, indexing="ij")
        pts2 = np.column_stack([gx.ravel(), gy.ravel()])
        wts2 = (wx * wy).ravel()
        z_int_2d = float(np.sum(wts2 * np.exp(flow2.log_prob(pts2))))
        assert np.isclose(z_int_2d, 1.0, rtol=5e-3, atol=5e-3)

        # Samples strictly inside (0, 1)^2
        samp, lq_samp = flow2.sample_and_log_prob(64, seed=99)
        assert samp.shape == (64, 2)
        assert np.all((samp > 0.0) & (samp < 1.0))
        assert np.allclose(lq_samp, flow2.log_prob(samp), atol=1e-6)

        # Gradient check against central finite differences
        pt2 = np.array([0.46, 0.53])
        g_anal = flow2.gradient(pt2)
        g_num = np.zeros(2, dtype=float)
        for d in range(2):
            p_p = pt2.copy()
            p_m = pt2.copy()
            p_p[d] += eps
            p_m[d] -= eps
            g_num[d] = (flow2.evaluate(p_p) - flow2.evaluate(p_m)) / (2.0 * eps)
        assert np.allclose(g_anal, g_num, rtol=1e-4, atol=1e-4)

        # Latent u <-> z_unc roundtrip & snapshot pickling
        snap = pickle.loads(pickle.dumps(flow2.get_snapshot()))
        z_unc, lq_u = snap.u_to_latent_and_log_prob(samp[:10])
        u_rt, lq_rt = snap.latent_to_u_and_log_prob(z_unc)
        assert np.allclose(u_rt, samp[:10], atol=1e-5)
        assert np.allclose(lq_rt, lq_u, atol=1e-5)
        assert np.allclose(snap.evaluate(samp[:10]), flow2.evaluate(samp[:10]), atol=1e-7)
        assert np.allclose(snap.gradient(pt2), g_anal, atol=1e-7)


def test_flow_surrogate_shift_invariance():
    rng = np.random.default_rng(101)
    u_fit = rng.uniform(0.0, 1.0, size=(160, 2))
    y_base = np.array([_picklable_2d_gaussian(u) for u in u_fit])

    flow_0 = FlowSurrogate(2, n_transforms=3, n_neurons=32, num_bins=6, epochs_init=60, seed=5)
    flow_0.fit_initial(u_fit, y_base)
    lq_0 = flow_0.log_prob(u_fit[:20])
    c_0 = flow_0.c

    for shift in (500.0, -500.0):
        flow_s = FlowSurrogate(2, n_transforms=3, n_neurons=32, num_bins=6, epochs_init=60, seed=5)
        flow_s.fit_initial(u_fit, y_base + shift)
        assert np.allclose(flow_s.log_prob(u_fit[:20]), lq_0, atol=1e-6)
        assert np.isclose(flow_s.c, c_0 + shift, atol=1e-5)

        sampler_0 = Sampler(_picklable_2d_gaussian, surrogate=flow_0, seed=12)
        sampler_s = Sampler(lambda u: _picklable_2d_gaussian(u) + shift, surrogate=flow_s, seed=12)
        u_post = np.clip(rng.normal(0.42, 0.12, size=(120, 2)), 0.05, 0.95)
        y_post_0 = np.array([_picklable_2d_gaussian(u) for u in u_post])

        z0_ris, e0_ris = sampler_0.estimate_evidence(u_post, y_post_0, method="psis_ris")
        zs_ris, es_ris = sampler_s.estimate_evidence(u_post, y_post_0 + shift, method="psis_ris")
        assert np.isclose(zs_ris, z0_ris + shift, atol=1e-5)
        assert np.isclose(es_ris, e0_ris, atol=1e-6)


@pytest.mark.parametrize("use_residual_basis", [False, True])
def test_flow_sampler_2d_banana_and_evidence(use_residual_basis):
    # Exact log Z = log(int_{-2}^2 int_{-2}^2 exp(-0.5*x^2 - 5*(y - (x^2-1))^2) dx dy / 16)
    def integrand_x(x):
        mu = x ** 2 - 1.0
        sig = 1.0 / np.sqrt(10.0)
        ym = 0.5 * (erf((2.0 - mu) / (np.sqrt(2.0) * sig)) - erf((-2.0 - mu) / (np.sqrt(2.0) * sig)))
        return float(np.exp(-0.5 * (x ** 2)) * np.sqrt(2.0 * np.pi) * sig * ym)

    z_raw, _ = quad(integrand_x, -2.0, 2.0, epsabs=1e-10, epsrel=1e-10)
    log_z_true = float(np.log(z_raw / 16.0))

    res_basis = (
        LegendreBasis(dimension=2, max_degree=2, index_type="additive")
        if use_residual_basis
        else None
    )
    flow = FlowSurrogate(
        dimension=2,
        n_transforms=4,
        n_neurons=48,
        num_bins=8,
        epochs_init=80,
        epochs_step=30,
        residual_basis=res_basis,
        seed=2026,
    )
    sampler = Sampler(_twisted_banana_2d, surrogate=flow, seed=2026)

    history = sampler.fit_surrogate(
        num_samples=160,
        max_iters=6,
        method="auto",  # hybrid_flow (NeuTra HMC + IMH)
        hmc_steps=5,
        step_size=0.2,
    )
    assert len(history) >= 2

    chains_u, chains_y = sampler.sample_production(
        num_steps=300,
        burn_in=100,
        n_chains=4,
        method="auto",
        hmc_steps=5,
        step_size=sampler.tuned_step_size or 0.2,
        tune=True,
        return_chains=True,
    )
    assert chains_u.shape == (4, 300, 2)

    for ev_method, kw in [
        ("psis_ris", {}),
        ("truncated_ris", {"hpd_fraction": 0.80}),
        ("bridge", {"n_bridge_samples": 300}),
        ("forward_is", {"n_is_samples": 300}),
    ]:
        log_z, log_z_err, diags = sampler.estimate_evidence(
            chains_u, chains_y, method=ev_method, return_diagnostics=True, **kw
        )
        assert np.isfinite(log_z) and np.isfinite(log_z_err)
        assert abs(log_z - log_z_true) < 0.15, (
            f"method={ev_method} (res={use_residual_basis}) got {log_z:.4f} vs {log_z_true:.4f}"
        )

    # Also test Option A (batched u-space HMC) explicitly
    u_hmc, _ = sampler.sample_production(
        num_steps=120,
        burn_in=40,
        n_chains=2,
        method="hmc",
        hmc_steps=4,
        step_size=0.04,
        tune=True,
    )
    assert u_hmc.shape == (240, 2)
    assert np.all((u_hmc >= 0.0) & (u_hmc <= 1.0))


def test_flow_sampler_bimodal_and_periodic_guards():
    # Separated bimodal 2D target (checks mode-switching via IMH/hybrid_flow)
    flow_bm = FlowSurrogate(
        dimension=2,
        n_transforms=4,
        n_neurons=48,
        num_bins=8,
        epochs_init=80,
        epochs_step=35,
        seed=77,
    )
    sampler_bm = Sampler(_bimodal_2d, surrogate=flow_bm, seed=77)
    sampler_bm.fit_surrogate(num_samples=180, max_iters=6, method="hybrid_flow", hmc_steps=4, step_size=0.25)
    samples_bm, y_bm = sampler_bm.sample_production(
        num_steps=300, burn_in=100, n_chains=2, method="hybrid_flow", hmc_steps=4, step_size=0.25
    )
    # True integral on [0, 1]^2 is ~ 1.0 (log Z ~ 0.0)
    log_z_br, _ = sampler_bm.estimate_evidence(samples_bm, y_bm, method="bridge", n_bridge_samples=300)
    assert abs(log_z_br - 0.0) < 0.12
    # Must visit both modes (mode 1 fraction ~ 0.65)
    mode1_frac = float(np.mean(samples_bm[:, 0] < 0.5))
    assert 0.45 < mode1_frac < 0.85

    # Periodic boundary guard: 'auto' must choose 'hmc', and 'neutra_hmc' must raise
    prior_per = Prior(dim=2, boundaries=["periodic", "reflective"])
    flow_p = FlowSurrogate(2, n_transforms=2, n_neurons=16, num_bins=4, epochs_init=20, epochs_step=10, seed=5)
    sampler_p = Sampler(_bimodal_2d, surrogate=flow_p, prior=prior_per, seed=5)
    assert sampler_p._resolve_sampling_method("auto") == "hmc"
    with pytest.raises(ValueError, match="periodic boundaries"):
        sampler_p.fit_surrogate(num_samples=40, max_iters=1, method="neutra_hmc")

    # BasisSurrogate must reject flow-only methods
    sampler_b = Sampler(_bimodal_2d, LegendreBasis(2, 2), seed=5)
    with pytest.raises(ValueError, match="FlowSurrogate"):
        sampler_b.fit_surrogate(num_samples=40, max_iters=1, method="imh")


def test_flow_sampler_multiprocessing_spawn():
    flow = FlowSurrogate(
        dimension=2,
        n_transforms=3,
        n_neurons=32,
        num_bins=6,
        epochs_init=40,
        epochs_step=15,
        seed=9,
    )
    sampler = Sampler(_picklable_2d_gaussian, surrogate=flow, seed=9)
    samples, y_vals = sampler.sample(
        num_samples=80,
        max_iters=3,
        num_steps=80,
        burn_in=30,
        n_chains=2,
        n_jobs=2,
        method="hybrid_flow",
        hmc_steps=4,
        step_size=0.25,
    )
    assert samples.shape == (160, 2)
    log_z, err = sampler.estimate_evidence(
        samples, y_vals, method="bridge", n_bridge_samples=100, n_jobs=2
    )
    assert np.isfinite(log_z) and np.isfinite(err)

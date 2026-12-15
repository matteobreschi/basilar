import numpy as np

from basilar.basis import LegendreBasis
from basilar.priors import Prior
from basilar.sampler import Sampler


def _picklable_2d_gaussian(theta):
    """Module-level picklable target log-likelihood for serial vs. parallel tests."""
    diff = theta - np.array([0.4, 0.7])
    return float(-0.5 * np.sum((diff / 0.15) ** 2))


def _run_full_pipeline(seed_val):
    prior = Prior.from_distributions([("uniform", 0.0, 1.0), ("uniform", 0.0, 1.0)])
    basis = LegendreBasis(dimension=2, max_degree=2)
    sampler = Sampler(_picklable_2d_gaussian, basis, prior=prior, lmbda=1e-5, seed=seed_val)

    history = sampler.fit_surrogate(
        num_samples=40,
        max_iters=3,
        method="hmc",
        hmc_steps=4,
        step_size=0.02,
        tau_Z=1e-4,
        tau_alpha=1e-4,
        tau_R2=0.99,
        patience_window=3,
    )
    chains_u, chains_y = sampler.sample_production(
        num_steps=60,
        method="hmc",
        hmc_steps=4,
        step_size=0.02,
        n_chains=2,
        burn_in=15,
        tune=True,
        return_chains=True,
    )

    ev_results = {}
    for m, kw in [
        ("surrogate", {}),
        ("ris", {}),
        ("psis_ris", {}),
        ("truncated_ris", {"hpd_fraction": 0.80}),
        ("bridge", {"n_bridge_samples": 120}),
    ]:
        # Intentionally omit per-call seed so Sampler.seed drives Bridge RNG
        ev_results[m] = sampler.estimate_evidence(chains_u, chains_y, method=m, **kw)

    return history, chains_u, chains_y, ev_results


def test_sampler_end_to_end_reproducibility():
    np.random.seed(11111)
    h1, cu1, cy1, ev1 = _run_full_pipeline(seed_val=42)

    # Scramble global numpy RNG state before repeating with the same Sampler seed
    np.random.seed(99999)
    _ = np.random.uniform(size=500)
    h2, cu2, cy2, ev2 = _run_full_pipeline(seed_val=42)

    assert len(h1) == len(h2)
    for step1, step2 in zip(h1, h2):
        assert np.array_equal(step1["samples"], step2["samples"])
        assert np.array_equal(step1["target_values"], step2["target_values"])
        assert np.array_equal(step1["coefficients"], step2["coefficients"])
        assert step1["log_evidence"] == step2["log_evidence"]

    assert np.array_equal(cu1, cu2)
    assert np.array_equal(cy1, cy2)

    for m in ev1:
        assert ev1[m][0] == ev2[m][0]
        assert ev1[m][1] == ev2[m][1]

    # A different seed must yield distinct draws and trajectories
    _, cu_diff, _, _ = _run_full_pipeline(seed_val=43)
    assert not np.array_equal(cu1, cu_diff)


def test_sampler_reproducibility_mala_and_unified_sample():
    def run_mala(sampler_seed, call_seed=None):
        basis = LegendreBasis(dimension=2, max_degree=2)
        sampler = Sampler(_picklable_2d_gaussian, basis, lmbda=1e-5, seed=sampler_seed)
        return sampler.sample(
            num_samples=30,
            max_iters=2,
            method="mala",
            proposal_std=0.015,
            num_steps=40,
            burn_in=10,
            n_chains=2,
            tune=True,
            seed=call_seed,
        )

    s1, y1 = run_mala(123)
    np.random.seed(54321)
    s2, y2 = run_mala(123)
    assert np.array_equal(s1, s2)
    assert np.array_equal(y1, y2)

    # Call-level seed overrides Sampler.seed cleanly
    s_ov1, y_ov1 = run_mala(sampler_seed=123, call_seed=321)
    s_ov2, y_ov2 = run_mala(sampler_seed=999, call_seed=321)
    assert np.array_equal(s_ov1, s_ov2)
    assert np.array_equal(y_ov1, y_ov2)
    assert not np.array_equal(s1, s_ov1)


def test_method_level_seed_overrides():
    basis = LegendreBasis(dimension=2, max_degree=2)
    sampler = Sampler(_picklable_2d_gaussian, basis, lmbda=1e-5, seed=42)

    h1 = sampler.fit_surrogate(num_samples=30, max_iters=2, method="hmc", hmc_steps=3, step_size=0.02, seed=77)
    _ = np.random.uniform(size=100)
    h2 = sampler.fit_surrogate(num_samples=30, max_iters=2, method="hmc", hmc_steps=3, step_size=0.02, seed=77)
    assert np.array_equal(h1[-1]["samples"], h2[-1]["samples"])

    p1, py1 = sampler.sample_production(num_steps=40, method="hmc", hmc_steps=3, step_size=0.02, n_chains=2, seed=88)
    p2, py2 = sampler.sample_production(num_steps=40, method="hmc", hmc_steps=3, step_size=0.02, n_chains=2, seed=88)
    assert np.array_equal(p1, p2)
    assert np.array_equal(py1, py2)

    b1 = sampler.estimate_evidence(p1, py1, method="bridge", n_bridge_samples=120, seed=99)
    b2 = sampler.estimate_evidence(p1, py1, method="bridge", n_bridge_samples=120, seed=99)
    assert b1 == b2


def test_serial_vs_parallel_reproducibility():
    def run_with_jobs(n_jobs):
        basis = LegendreBasis(dimension=2, max_degree=2)
        sampler = Sampler(_picklable_2d_gaussian, basis, lmbda=1e-5, seed=2026)
        hist = sampler.fit_surrogate(
            num_samples=24,
            max_iters=2,
            method="hmc",
            hmc_steps=3,
            step_size=0.02,
            n_jobs=n_jobs,
        )
        prod_u, prod_y = sampler.sample_production(
            num_steps=30,
            method="hmc",
            hmc_steps=3,
            step_size=0.02,
            n_chains=2,
            n_jobs=n_jobs,
        )
        return hist, prod_u, prod_y

    h_ser, u_ser, y_ser = run_with_jobs(n_jobs=1)
    h_par, u_par, y_par = run_with_jobs(n_jobs=2)

    assert np.array_equal(h_ser[-1]["samples"], h_par[-1]["samples"])
    assert np.array_equal(u_ser, u_par)
    assert np.array_equal(y_ser, y_par)


def test_prior_sample_reproducibility():
    prior = Prior.from_distributions([("normal", 1.0, 2.0), ("uniform", -3.0, 5.0)])
    s1 = prior.sample(num_samples=25, seed=42)
    np.random.seed(88888)
    s2 = prior.sample(num_samples=25, seed=42)
    s3 = prior.sample(num_samples=25, seed=43)

    assert np.array_equal(s1, s2)
    assert not np.array_equal(s1, s3)

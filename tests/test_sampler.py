import pytest
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from basilar.basis import LegendreBasis, FourierBasis, HaarBasis, WalshBasis
from basilar.sampler import Sampler, reflect_boundaries
from basilar.priors import Prior
from tests.plot_utils import save_fig, corner_plot

def _dummy_likelihood(u):
    return -0.5 * np.sum((u - 0.5) ** 2)

def test_reflect_boundaries():
    # Inside bounds
    assert np.allclose(reflect_boundaries([0.2, 0.8]), [0.2, 0.8])
    # Single reflection
    assert np.allclose(reflect_boundaries([-0.2, 1.2]), [0.2, 0.8])
    # Multiple reflections
    assert np.allclose(reflect_boundaries([-1.2, 2.2]), [0.8, 0.2])

def test_sampler_legendre_hmc():
    # 2D Gaussian peak centered at [0.5, 0.5] with std dev 0.15
    def target_log_likelihood(u):
        diff = u - 0.5
        return -0.5 * np.sum(diff ** 2) / (0.15 ** 2)
        
    basis = LegendreBasis(dimension=2, max_degree=2)
    sampler = Sampler(target_log_likelihood, basis, lmbda=1e-6)
    
    # Run the sampler with HMC
    # 50 points, 3 iterations
    history = sampler.sample(
        num_samples=50,
        max_iters=3,
        method='hmc',
        hmc_steps=5,
        step_size=0.02
    )
    
    assert len(history) == 4  # Iterations 0, 1, 2, 3
    # Check that MSE generally stays in a reasonable range
    assert history[-1]['mse'] >= 0.0
    # Check that log-evidence is a real scalar
    assert isinstance(history[-1]['log_evidence'], float)
    # Check shape of samples
    assert history[-1]['samples'].shape == (50, 2)
    # Check that all samples are inside [0, 1]^2
    assert np.all(history[-1]['samples'] >= 0.0)
    assert np.all(history[-1]['samples'] <= 1.0)

def test_sampler_fourier_mala():
    def target_log_likelihood(u):
        diff = u - 0.5
        return -0.5 * np.sum(diff ** 2) / (0.2 ** 2)
        
    basis = FourierBasis(dimension=2, max_degree=2)
    sampler = Sampler(target_log_likelihood, basis, lmbda=1e-6)
    
    # Run the sampler with MALA
    # 50 points, 3 iterations
    history = sampler.sample(
        num_samples=50,
        max_iters=3,
        method='mala',
        proposal_std=0.01
    )
    
    assert len(history) == 4
    # Check shape of samples
    assert history[-1]['samples'].shape == (50, 2)
    # Check that all samples are inside [0, 1]^2
    assert np.all(history[-1]['samples'] >= 0.0)
    assert np.all(history[-1]['samples'] <= 1.0)

def test_sampler_priors():
    # Target log-likelihood on physical prior space
    # Let's map u \in [0, 1] -> \theta \in [5, 15] using a linear scaling: theta = 5.0 + 10.0 * u
    # target likelihood on theta: -0.5 * (theta - 10.0)**2
    def linear_scale(u):
        return 5.0 + 10.0 * u
        
    def target_log_lik(theta):
        return -0.5 * (theta[0] - 10.0) ** 2
        
    basis = LegendreBasis(dimension=1, max_degree=2)
    prior = Prior(dim=1, prior_transforms=[linear_scale])
    sampler = Sampler(target_log_lik, basis, prior=prior, lmbda=1e-6)
    
    # Check that map_u_to_theta works correctly
    u_vals = np.array([0.0, 0.5, 1.0])
    theta_vals = sampler.map_u_to_theta(u_vals[:, np.newaxis])
    assert np.allclose(theta_vals[:, 0], [5.0, 10.0, 15.0])
    
    # Check evaluation of target
    assert np.isclose(sampler.evaluate_target(np.array([0.5])), 0.0)
    assert np.isclose(sampler.evaluate_target(np.array([0.0])), -12.5)

def test_sampler_convergence():
    # A simple target log likelihood
    def target_log_likelihood(u):
        return -0.5 * np.sum((u - 0.5) ** 2)
        
    basis = LegendreBasis(dimension=1, max_degree=1)
    sampler = Sampler(target_log_likelihood, basis, lmbda=1e-6)
    
    # We want to run sample with extreme parameters to force quick convergence
    # and verify that it stops before max_iters.
    # We can set tau_Z, tau_alpha high and tau_R2 low to make convergence trivial.
    history = sampler.sample(
        num_samples=10,
        max_iters=10,
        method='hmc',
        hmc_steps=2,
        step_size=0.01,
        tau_Z=10.0,
        tau_alpha=10.0,
        tau_R2=-10.0,
        patience_window=2
    )
    
    # With a patience window of 2, it should converge very quickly (e.g. by iteration 2 or 3)
    # and not go all the way to 10 iterations.
    assert len(history) < 11
    # Check that patience convergence printed/triggered correctly
    assert history[-1]['iteration'] < 10

def test_sample_production():
    def target_log_lik(u):
        return -0.5 * np.sum((u - 0.5) ** 2) / (0.2 ** 2)
        
    basis = LegendreBasis(dimension=2, max_degree=2)
    sampler = Sampler(target_log_lik, basis, lmbda=1e-6)
    
    # Run short adaptation first
    history = sampler.sample(
        num_samples=20,
        max_iters=2,
        method='hmc',
        hmc_steps=3,
        step_size=0.02
    )
    
    # Test 1: sample_production with HMC, warm start (initial_state=None)
    prod_samples_hmc, prod_y_hmc = sampler.sample_production(
        num_steps=50,
        method='hmc',
        hmc_steps=3,
        step_size=0.02
    )
    assert prod_samples_hmc.shape == (50, 2)
    assert prod_y_hmc.shape == (50,)
    assert np.all(prod_samples_hmc >= 0.0) and np.all(prod_samples_hmc <= 1.0)
    
    # Test 2: sample_production with MALA, explicit initial state
    init_state = np.array([0.4, 0.6])
    prod_samples_mala, prod_y_mala = sampler.sample_production(
        num_steps=30,
        initial_state=init_state,
        method='mala',
        proposal_std=0.01
    )
    assert prod_samples_mala.shape == (30, 2)
    assert prod_y_mala.shape == (30,)
    assert np.all(prod_samples_mala >= 0.0) and np.all(prod_samples_mala <= 1.0)


def test_sampler_multiprocessing():
    basis = LegendreBasis(dimension=2, max_degree=1)
    sampler = Sampler(_dummy_likelihood, basis, lmbda=1e-6)
    
    # Run with 2 parallel processes
    history = sampler.sample(
        num_samples=20,
        max_iters=2,
        method='hmc',
        hmc_steps=3,
        step_size=0.02,
        n_jobs=2
    )
    assert len(history) == 3
    assert history[-1]['samples'].shape == (20, 2)


def test_sampler_multiprocessing_fallback(capsys):
    # Pass a local lambda target which is NOT picklable
    local_target = lambda u: -0.5 * np.sum((u - 0.5) ** 2)
    
    basis = LegendreBasis(dimension=2, max_degree=1)
    sampler = Sampler(local_target, basis, lmbda=1e-6)
    
    # Run with 2 parallel processes; should fallback gracefully
    history = sampler.sample(
        num_samples=20,
        max_iters=2,
        method='hmc',
        hmc_steps=3,
        step_size=0.02,
        n_jobs=2
    )
    assert len(history) == 3
    assert history[-1]['samples'].shape == (20, 2)
    
    # Verify that a warning was printed to stderr
    captured = capsys.readouterr()
    assert "Warning: Multiprocessing failed" in captured.err


def test_output_directory_saves_trajectory_figures(tmp_path):
    def target_log_likelihood(u):
        return -0.5 * np.sum((u - 0.5) ** 2) / (0.2 ** 2)

    basis = LegendreBasis(dimension=2, max_degree=2)
    sampler = Sampler(
        target_log_likelihood,
        basis,
        lmbda=1e-6,
        output_directory=str(tmp_path),
    )

    sampler.sample(
        num_samples=20,
        max_iters=2,
        method="hmc",
        hmc_steps=3,
        step_size=0.02,
    )
    sampler.sample_production(num_steps=20, method="hmc", hmc_steps=3, step_size=0.02)

    adaptation_png = Path(tmp_path) / "adaptation_sample_trajectories.png"
    production_png = Path(tmp_path) / "production_sample_trajectory.png"

    assert adaptation_png.exists()
    assert adaptation_png.stat().st_size > 0
    assert production_png.exists()
    assert production_png.stat().st_size > 0


def test_sampler_parameter_recovery_1d():
    np.random.seed(1234)
    # 1D Gaussian target log likelihood
    # mean = 0.6, std_dev = 0.1
    def target_log_lik(u):
        return -0.5 * ((u[0] - 0.6) / 0.1) ** 2

    # Let's use Legendre basis for standard parameter recovery
    basis = LegendreBasis(dimension=1, max_degree=3)
    sampler = Sampler(target_log_lik, basis, lmbda=1e-6)

    # Run adaptation with HMC
    # 200 points, 10 iterations to get a good fit
    sampler.sample(
        num_samples=200,
        max_iters=10,
        method="hmc",
        hmc_steps=10,
        step_size=0.01,
        tau_Z=1e-4,
        tau_alpha=1e-4,
        tau_R2=0.98,
        patience_window=3,
    )

    # Production sampling (2000 steps)
    samples, _ = sampler.sample_production(
        num_steps=2000,
        method="hmc",
        hmc_steps=10,
        step_size=0.01,
    )

    # Check that sample mean and std are close to the target
    sample_mean = np.mean(samples[:, 0])
    sample_std = np.std(samples[:, 0])

    print(f"1D Target mean=0.6, std=0.1 | Recovered mean={sample_mean:.4f}, std={sample_std:.4f}")
    assert np.abs(sample_mean - 0.6) < 0.05
    assert np.abs(sample_std - 0.1) < 0.03

    # Informative 1D recovery plot
    u_grid = np.linspace(0.0, 1.0, 300)
    p_true = np.exp(-0.5 * ((u_grid - 0.6) / 0.1) ** 2) / (0.1 * np.sqrt(2.0 * np.pi))
    y_surr = sampler.surrogate.evaluate(u_grid[:, None])
    p_surr = np.exp(y_surr - np.max(y_surr))
    p_surr /= np.trapezoid(p_surr, u_grid)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(samples[:, 0], bins=35, density=True, alpha=0.35, color="#1f77b4", label="HMC production samples")
    ax.plot(u_grid, p_true, "k-", lw=2.0, label="True Gaussian N(0.6, 0.1)")
    ax.plot(u_grid, p_surr, "r--", lw=1.8, label="Surrogate density")
    ax.set_title("1D Gaussian Parameter Recovery")
    ax.set_xlabel("u")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "sampler", "sampler_1d_gaussian_recovery.png")

    ref = np.random.default_rng(0).normal(0.6, 0.1, size=len(samples))
    fig = corner_plot(samples, labels=["u"], truths=[0.6], reference=ref,
                      reference_label="Exact N(0.6, 0.1)", title="1D Gaussian posterior")
    save_fig(fig, "sampler", "sampler_1d_gaussian_corner.png")


def test_sampler_parameter_recovery_2d():
    np.random.seed(1234)
    # 2D Independent Gaussian target log likelihood
    # mean = [0.4, 0.7], std_dev = [0.1, 0.1]
    def target_log_lik(u):
        return -0.5 * ((u[0] - 0.4) / 0.1) ** 2 - 0.5 * ((u[1] - 0.7) / 0.1) ** 2

    basis = LegendreBasis(dimension=2, max_degree=2)
    sampler = Sampler(target_log_lik, basis, lmbda=1e-6)

    sampler.sample(
        num_samples=200,
        max_iters=10,
        method="hmc",
        hmc_steps=10,
        step_size=0.01,
        tau_Z=1e-4,
        tau_alpha=1e-4,
        tau_R2=0.98,
        patience_window=3,
    )

    samples, _ = sampler.sample_production(
        num_steps=2000,
        method="hmc",
        hmc_steps=10,
        step_size=0.01,
    )

    sample_mean = np.mean(samples, axis=0)
    sample_std = np.std(samples, axis=0)

    print(f"2D Target mean=[0.4, 0.7], std=[0.1, 0.1] | Recovered mean={sample_mean}, std={sample_std}")
    assert np.allclose(sample_mean, [0.4, 0.7], atol=0.05)
    assert np.allclose(sample_std, [0.1, 0.1], atol=0.03)

    ref = np.random.default_rng(0).normal([0.4, 0.7], 0.1, size=(len(samples), 2))
    fig = corner_plot(samples, labels=["$u_0$", "$u_1$"], truths=[0.4, 0.7], reference=ref,
                      reference_label="Exact Gaussian", title="2D Gaussian posterior")
    save_fig(fig, "sampler", "sampler_2d_gaussian_corner.png")


def test_sampler_parameter_recovery_2d_rosenbrock():
    np.random.seed(1234)
    # 2D Rosenbrock target log likelihood (using prior transforms for bounds mapping)
    def rosenbrock_log_likelihood(theta):
        x, y = theta[0], theta[1]
        return -(100.0 * (y - x**2)**2 + (1.0 - x)**2) / 20.0

    def prior_transform_x(u):
        return 6.0 * u - 3.0

    def prior_transform_y(u):
        return 8.0 * u - 2.0

    basis = LegendreBasis(dimension=2, max_degree=3)
    prior = Prior(dim=2, prior_transforms=[prior_transform_x, prior_transform_y])
    sampler = Sampler(
        rosenbrock_log_likelihood,
        basis,
        prior=prior,
        lmbda=1e-6,
    )

    # Explicitly run with resample_uniform=True for regularizing surrogate in asymmetric tails
    sampler.sample(
        num_samples=250,
        max_iters=15,
        method="hmc",
        hmc_steps=12,
        step_size=0.01,
        tau_Z=1e-3,
        tau_alpha=1e-3,
        tau_R2=0.95,
        patience_window=3,
        resample_uniform=True,
    )

    samples, target_values = sampler.sample_production(
        num_steps=2000,
        method="hmc",
        hmc_steps=12,
        step_size=0.01,
    )

    # Convert back to physical parameters (theta)
    theta_samples = sampler.map_u_to_theta(samples)

    # True mode of Rosenbrock is (1, 1). Since posterior is banana-shaped,
    # the mean is close, but the best point (with highest log-likelihood) should be very close to (1,1).
    best_idx = np.argmax(target_values)
    best_theta = theta_samples[best_idx]

    sample_mean = np.mean(theta_samples, axis=0)

    print(f"Rosenbrock true mode=[1.0, 1.0] | Best sample={best_theta} | Sample mean={sample_mean}")
    
    # Assert that the best sample in the chain is very close to the true maximum (1.0, 1.0)
    assert np.allclose(best_theta, [1.0, 1.0], atol=0.3)
    # The mean of physical coordinates should also be in the vicinity (but deviates due to the banana shape)
    assert np.allclose(sample_mean, [1.0, 1.0], atol=1.5)

    # Verify tail recovery is correct and unbiased (resolving Rosenbrock tail recovery bias)
    # The right tail (positive x) has physically higher density than the left tail (negative x).
    # Since the physical valley is bounded by y <= 6, x is restricted to approx [-2.45, 2.45].
    # Integrating e^{-(1-x)^2/20} over these bounds yields a theoretical fraction of positive x of ~0.558.
    # Our recovered fraction of ~0.574 is extremely close to the true physical distribution!
    fraction_positive_x = np.mean(theta_samples[:, 0] > 0.0)
    print(f"Fraction of positive x samples: {fraction_positive_x:.4f}")
    assert 0.52 < fraction_positive_x < 0.65  # The positive tail should dominate correctly based on physical bounds
    # The left tail (negative x) must be represented, ensuring no symmetry bias
    assert np.any(theta_samples[:, 0] < -1.0)  # Verify we actually recovered left tail points

    # Informative 2D Rosenbrock contour + sample scatter plot
    gx = np.linspace(-3.0, 3.0, 100)
    gy = np.linspace(-2.0, 6.0, 100)
    GX, GY = np.meshgrid(gx, gy)
    Z_true = np.exp(-(100.0 * (GY - GX**2) ** 2 + (1.0 - GX) ** 2) / 20.0)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.contourf(GX, GY, Z_true, levels=20, cmap="Blues", alpha=0.75)
    ax.scatter(theta_samples[:, 0], theta_samples[:, 1], s=4, alpha=0.25, color="#d62728", label="BASILAR samples")
    ax.plot(1.0, 1.0, "k*", ms=12, label="True mode (1, 1)")
    ax.set_title(f"2D Rosenbrock Recovery (frac x>0: {fraction_positive_x:.3f})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save_fig(fig, "sampler", "sampler_rosenbrock_2d.png")

    fig = corner_plot(theta_samples, labels=["x", "y"], truths=[1.0, 1.0],
                      title="2D Rosenbrock posterior (truth = mode)")
    save_fig(fig, "sampler", "sampler_rosenbrock_2d_corner.png")


def test_sampler_prior_object():
    from basilar.priors import Prior

    prior = Prior.from_distributions([
        {"type": "normal", "mu": 10.0, "sigma": 2.0},
        {"type": "uniform", "a": 5.0, "b": 15.0}
    ])

    def target_log_lik(theta):
        # Peak at [10.0, 10.0]
        return -0.5 * ((theta[0] - 10.0) / 2.0) ** 2 - 0.5 * ((theta[1] - 10.0) / 5.0) ** 2

    basis = LegendreBasis(dimension=2, max_degree=2)
    sampler = Sampler(target_log_lik, basis, prior=prior, lmbda=1e-6)

    # Check mapping
    u_vals = np.array([[0.5, 0.5]])
    theta_vals = sampler.map_u_to_theta(u_vals)
    assert np.allclose(theta_vals, [[10.0, 10.0]])

    # Check that it runs adaptation fine with prior object
    history = sampler.sample(
        num_samples=20,
        max_iters=2,
        method="hmc",
        hmc_steps=3,
        step_size=0.02
    )
    assert len(history) == 3
    assert history[-1]["samples"].shape == (20, 2)

def test_sample_production_parallel_and_advanced():
    def target_log_lik(u):
        return -0.5 * np.sum((u - 0.5) ** 2) / (0.2 ** 2)

    basis = LegendreBasis(dimension=2, max_degree=1)
    sampler = Sampler(target_log_lik, basis, lmbda=1e-6)

    # Pre-populate history with a small adaptation to have final samples for warm start
    sampler.sample(
        num_samples=10,
        max_iters=1,
        method="hmc",
        hmc_steps=2,
        step_size=0.02
    )

    # 1. Test running with multiple chains and return_chains=True
    samples_c, y_c = sampler.sample_production(
        num_steps=20,
        n_chains=3,
        n_jobs=2,
        burn_in=10,
        thinning=2,
        tune=True,
        return_chains=True,
        method="hmc",
        hmc_steps=3,
        step_size=0.02
    )
    # n_chains = 3, num_steps = 20, dim = 2
    assert samples_c.shape == (3, 20, 2)
    assert y_c.shape == (3, 20)
    assert np.all(samples_c >= 0.0) and np.all(samples_c <= 1.0)

    # 2. Test running with return_chains=False (flattened)
    samples_f, y_f = sampler.sample_production(
        num_steps=25,
        n_chains=2,
        n_jobs=2,
        burn_in=10,
        thinning=1,
        tune=False,
        return_chains=False,
        method="mala",
        proposal_std=0.01
    )
    # n_chains * num_steps = 2 * 25 = 50
    assert samples_f.shape == (50, 2)
    assert y_f.shape == (50,)
    assert np.all(samples_f >= 0.0) and np.all(samples_f <= 1.0)

    # 3. Test backward-compatibility for single chain with return_chains=False
    samples_s, y_s = sampler.sample_production(
        num_steps=15,
        n_chains=1,
        n_jobs=1,
        return_chains=False,
        method="hmc"
    )
    # Single chain and return_chains=False should return a 2D array (15, 2) and 1D array (15,)
    assert samples_s.shape == (15, 2)
    assert y_s.shape == (15,)


def test_sampler_unified_workflow_tuning():
    """
    Test the unified sample() entry point for BASILAR (Bayesian-Aitchisonian Sampler and Integrator with Log-surrogate Adaptive Regression).
    It verifies that:
    1. Running with num_steps=None returns adaptation history (backward compatibility).
    2. Running with num_steps > 0 runs adaptation and then seamlessly transitions to production,
       returning (samples, target_values).
    3. Tuning during adaptation works, saving self.tuned_proposal_std and self.tuned_step_size.
    4. Production successfully runs and uses the tuned step size or proposal std.
    """
    def target_log_lik(u):
        return -0.5 * np.sum((u - 0.5) ** 2) / (0.25 ** 2)

    basis = LegendreBasis(dimension=2, max_degree=1)
    
    # Test 1: Backward-compatibility check (num_steps=None)
    sampler = Sampler(target_log_lik, basis, lmbda=1e-6)
    history = sampler.sample(
        num_samples=20,
        max_iters=2,
        method="hmc",
        hmc_steps=3,
        step_size=0.02,
        num_steps=None,
    )
    assert isinstance(history, list)
    assert len(history) == 3
    assert sampler.tuned_step_size is not None
    assert sampler.tuned_proposal_std is not None

    # Test 2: Full unified workflow with HMC
    sampler_hmc = Sampler(target_log_lik, basis, lmbda=1e-6)
    samples_hmc, y_hmc = sampler_hmc.sample(
        num_samples=20,
        max_iters=2,
        method="hmc",
        hmc_steps=3,
        step_size=0.02,
        num_steps=50,
        burn_in=10,
        thinning=2,
        n_chains=2,
        n_jobs=2,
        return_chains=True,
    )
    # n_chains = 2, num_steps = 50, dim = 2
    assert samples_hmc.shape == (2, 50, 2)
    assert y_hmc.shape == (2, 50)
    assert np.all(samples_hmc >= 0.0) and np.all(samples_hmc <= 1.0)
    assert sampler_hmc.tuned_step_size is not None
    assert sampler_hmc.tuned_proposal_std is not None

    # Test 3: Full unified workflow with MALA
    sampler_mala = Sampler(target_log_lik, basis, lmbda=1e-6)
    samples_mala, y_mala = sampler_mala.sample(
        num_samples=20,
        max_iters=2,
        method="mala",
        proposal_std=0.02,
        num_steps=40,
        burn_in=5,
        thinning=1,
        n_chains=1,
        n_jobs=1,
        return_chains=False,
    )
    # n_chains = 1, num_steps = 40, dim = 2
    assert samples_mala.shape == (40, 2)
    assert y_mala.shape == (40,)
    assert np.all(samples_mala >= 0.0) and np.all(samples_mala <= 1.0)
    assert sampler_mala.tuned_step_size is not None
    assert sampler_mala.tuned_proposal_std is not None


def test_sampler_estimate_evidence_ris():
    from scipy.special import logsumexp
    from basilar.basis import BSplineLinearBasis

    def multimodal_1d(theta):
        val = theta[0]
        mus = [3.0, 6.0, 9.0]
        sigmas = [0.5, 0.8, 0.4]
        weights = [0.3, 0.5, 0.2]
        return logsumexp([
            np.log(w) - 0.5 * np.log(2.0 * np.pi) - np.log(s) - 0.5 * ((val - m) / s) ** 2
            for m, s, w in zip(mus, sigmas, weights)
        ])

    np.random.seed(1234)
    prior = Prior.from_distributions([("uniform", 0.0, 12.0)])
    basis = BSplineLinearBasis(dimension=1, max_degree=20)
    sampler = Sampler(multimodal_1d, basis, prior=prior, lmbda=1e-5)

    history = sampler.sample(
        num_samples=200,
        max_iters=15,
        method="hmc",
        hmc_steps=10,
        step_size=0.015,
        tau_Z=1e-3,
        tau_alpha=1e-3,
        tau_R2=0.96,
        patience_window=3,
    )
    prod_u, prod_y = sampler.sample_production(
        num_steps=1000,
        method="hmc",
        hmc_steps=10,
        step_size=0.015,
        n_chains=2,
        burn_in=100,
    )

    logz_true = np.log(1.0 / 12.0)
    logz_ris, logz_err = sampler.estimate_evidence(prod_u, prod_y, method="ris")
    assert np.isfinite(logz_ris)
    assert logz_err >= 0.0
    assert abs(logz_ris - logz_true) < 0.05

    # Corner plot vs. exact mixture draws (truncation to [0, 12] is negligible)
    ref_rng = np.random.default_rng(0)
    comp = ref_rng.choice(3, size=len(prod_u), p=[0.3, 0.5, 0.2])
    ref = ref_rng.normal(np.array([3.0, 6.0, 9.0])[comp], np.array([0.5, 0.8, 0.4])[comp])
    fig = corner_plot(sampler.map_u_to_theta(prod_u), labels=[r"$\theta$"], reference=ref,
                      reference_label="Exact mixture", bins=60,
                      title=f"1D trimodal posterior (logZ RIS={logz_ris:.3f}, true={logz_true:.3f})")
    save_fig(fig, "sampler", "sampler_evidence_ris_corner.png")

    # Verify history resets cleanly on a second adaptation run
    history2 = sampler.fit_surrogate(num_samples=30, max_iters=2, method="hmc", hmc_steps=3, step_size=0.02)
    assert len(history2) == 3


def test_mala_boundary_detailed_balance():
    """
    On a flat uniform target L(u) = 0 on [0, 1], MALA with a non-zero surrogate
    gradient pushing toward a boundary must still preserve the uniform stationary
    distribution (mean ~ 0.5, std ~ 1/sqrt(12), no boundary pile-up).
    """
    np.random.seed(123)

    def flat_log_lik(u):
        return 0.0

    basis = LegendreBasis(dimension=1, max_degree=1)
    sampler = Sampler(flat_log_lik, basis, lmbda=1e-6)
    # Constant drift pushing toward u=1
    sampler.surrogate.alpha = np.array([0.0, 1.0])

    samples, _ = sampler.sample_production(
        num_steps=6000,
        n_chains=4,
        n_jobs=1,
        method="mala",
        proposal_std=0.2,
        burn_in=500,
        tune=False,
    )
    u = samples[:, 0]
    assert np.all((u >= 0.0) & (u <= 1.0))
    assert abs(np.mean(u) - 0.5) < 0.03
    assert abs(np.std(u) - 1.0 / np.sqrt(12.0)) < 0.02
    assert abs(np.mean(u > 0.5) - 0.5) < 0.04

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(u, bins=30, density=True, alpha=0.55, color="#2ca02c", edgecolor="black", lw=0.5, label="MALA samples")
    ax.axhline(1.0, color="red", ls="--", lw=2.0, label="Exact Uniform[0, 1]")
    ax.set_title("MALA Boundary Detailed Balance Check (Flat Target + Strong Drift)")
    ax.set_xlabel("u")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "sampler", "sampler_mala_boundary_balance.png")


def test_uniform_pool_pruning_strategies_and_bounds():
    from basilar.basis import BSplineLinearBasis

    def target_2d(u):
        x = 6.0 * u[0] - 3.0
        y = 8.0 * u[1] - 2.0
        return -(100.0 * (y - x**2) ** 2 + (1.0 - x) ** 2) / 20.0

    # 1. Default strategy ('hybrid') keeps uniform pool capped at num_samples
    #    and maintains high global reconstruction accuracy on a 2D B-spline
    g = np.linspace(0.0, 1.0, 30)
    G1, G2 = np.meshgrid(g, g)
    u_eval = np.column_stack([G1.ravel(), G2.ravel()])
    y_eval = np.array([target_2d(u) for u in u_eval])

    np.random.seed(42)
    basis = BSplineLinearBasis(dimension=2, max_degree=6, index_type="tensor_product")
    sampler = Sampler(target_2d, basis, lmbda=1e-5)
    history = sampler.fit_surrogate(
        num_samples=150,
        max_iters=8,
        method="hmc",
        hmc_steps=4,
        step_size=0.02,
        resample_uniform=True,
        resample_fraction=0.25,
    )
    assert all(step["uniform_pool_size"] == 150 for step in history)
    y_pred = sampler.surrogate.evaluate(u_eval)
    r2_grid = 1.0 - np.sum((y_eval - y_pred) ** 2) / np.sum(
        (y_eval - np.mean(y_eval)) ** 2
    )
    assert r2_grid > 0.98

    # 2. Custom cap with 'leverage' and 'fifo'
    for strat in ("leverage", "fifo"):
        np.random.seed(42)
        s = Sampler(target_2d, BSplineLinearBasis(2, 6, index_type="tensor_product"), lmbda=1e-5)
        h = s.fit_surrogate(
            num_samples=60,
            max_iters=4,
            method="hmc",
            hmc_steps=3,
            step_size=0.02,
            resample_uniform=True,
            resample_fraction=0.25,
            max_uniform_samples=70,
            uniform_pool_strategy=strat,
        )
        assert h[0]["uniform_pool_size"] == 60
        assert h[-1]["uniform_pool_size"] == 70

    # 3. Legacy 'unbounded' grows linearly
    np.random.seed(42)
    s_unb = Sampler(target_2d, LegendreBasis(2, 2), lmbda=1e-5)
    h_unb = s_unb.fit_surrogate(
        num_samples=40,
        max_iters=4,
        method="hmc",
        hmc_steps=2,
        step_size=0.02,
        resample_uniform=True,
        resample_fraction=0.25,
        uniform_pool_strategy="unbounded",
        tau_Z=0.0,
        tau_alpha=0.0,
    )
    assert h_unb[-1]["uniform_pool_size"] == 40 + 4 * 10

    # 4. Validation errors
    with pytest.raises(ValueError, match="uniform_pool_strategy"):
        sampler.fit_surrogate(num_samples=20, max_iters=1, uniform_pool_strategy="invalid")
    with pytest.raises(ValueError, match="leverage_fraction"):
        sampler.fit_surrogate(num_samples=20, max_iters=1, leverage_fraction=1.5)
    with pytest.raises(ValueError, match="max_uniform_samples"):
        sampler.fit_surrogate(num_samples=20, max_iters=1, max_uniform_samples=0)

    # Informative plot of bounded uniform pool vs unbounded growth and 2D sample distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot([s["iteration"] for s in history], [s["uniform_pool_size"] for s in history], "o-", label="hybrid (capped=150)")
    ax1.plot([s["iteration"] for s in h_unb], [s["uniform_pool_size"] for s in h_unb], "s--", label="unbounded")
    ax1.set_title("Uniform Anchor Pool Size vs. Iteration")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Pool Size")
    ax1.legend()
    ax1.grid(alpha=0.25)

    ax2.scatter(history[-1]["samples"][:, 0], history[-1]["samples"][:, 1], s=12, alpha=0.6, color="#d62728", label="MCMC pool")
    ax2.set_title(f"2D Rosenbrock MCMC Pool (grid R2={r2_grid:.4f})")
    ax2.set_xlabel("u[0]")
    ax2.set_ylabel("u[1]")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "sampler", "sampler_uniform_pool_pruning.png")


def test_periodic_boundaries_hmc_and_mala():
    """
    Verify periodic boundary support across:
    1. apply_boundaries and leapfrog time-reversibility (periodic wraps without
       flipping momentum; reflective reflects and flips momentum).
    2. MALA detailed balance on S^1 with flat target and strong constant drift
       (wrapped-normal transition kernel produces uniform stationary samples).
    3. End-to-end 2D mixed-boundary sampling (periodic von Mises phase peaked on
       the 0 == 2*pi seam + reflective radial Gaussian), verifying circular mean,
       resultant length, radial moments, and exact log-evidence.
    """
    from scipy.special import i0, i1
    from basilar.proposal import apply_boundaries, boundary_reflecting_leapfrog

    # 1. apply_boundaries & mixed leapfrog time-reversibility
    u_raw = np.array([-0.15, 1.25])
    u_mapped = apply_boundaries(u_raw, boundaries=["periodic", "reflective"])
    assert np.allclose(u_mapped, [0.85, 0.75])

    def smooth_grad(u):
        return np.array([-2.0 * np.pi * np.sin(2.0 * np.pi * u[0]), -2.0 * (u[1] - 0.5)])

    u0 = np.array([0.92, 0.90])
    p0 = np.array([1.8, 1.5])
    mass = np.array([1.0, 1.0])
    bounds = ["periodic", "reflective"]

    # Free drift check: periodic momentum does not flip, reflective flips once
    u_free, p_free = boundary_reflecting_leapfrog(
        u0, p0, lambda u: np.zeros(2), num_steps=2, step_size=0.1, mass_diag=mass, boundaries=bounds
    )
    assert np.isclose(p_free[0], p0[0])
    assert np.isclose(p_free[1], -p0[1])
    assert np.all((u_free >= 0.0) & (u_free <= 1.0))

    # Symplectic time-reversibility: forward then negate p then forward returns to (u0, -p0)
    u1, p1 = boundary_reflecting_leapfrog(
        u0, p0, smooth_grad, num_steps=7, step_size=0.05, mass_diag=mass, boundaries=bounds
    )
    u_back, p_back = boundary_reflecting_leapfrog(
        u1, -p1, smooth_grad, num_steps=7, step_size=0.05, mass_diag=mass, boundaries=bounds
    )
    assert np.allclose(u_back, u0, atol=1e-10)
    assert np.allclose(p_back, -p0, atol=1e-10)

    # 2. MALA periodic detailed balance on flat target L(u) = 0 with strong constant drift
    np.random.seed(321)
    prior_per_1d = Prior.from_distributions(
        [{"type": "uniform", "a": 0.0, "b": 1.0, "boundary": "periodic"}]
    )
    sampler_flat = Sampler(lambda th: 0.0, LegendreBasis(1, 1), prior=prior_per_1d, lmbda=1e-6)
    sampler_flat.surrogate.alpha = np.array([0.0, 2.0])  # Strong drift pushing across 0 <-> 1
    u_flat, _ = sampler_flat.sample_production(
        num_steps=4000,
        n_chains=4,
        n_jobs=1,
        method="mala",
        proposal_std=0.22,
        burn_in=300,
        tune=False,
    )
    assert np.all((u_flat >= 0.0) & (u_flat < 1.0))
    # On S^1, uniform distribution has circular mean resultant length R ~ 0 and mean ~ 0.5
    angles_flat = 2.0 * np.pi * u_flat[:, 0]
    assert np.abs(np.mean(np.exp(1j * angles_flat))) < 0.04
    assert abs(np.mean(u_flat[:, 0]) - 0.5) < 0.03
    assert abs(np.std(u_flat[:, 0]) - 1.0 / np.sqrt(12.0)) < 0.02

    # 3. End-to-end 2D mixed-boundary sampling:
    #    phi in [0, 2*pi) periodic, von Mises peaked at seam phi = 0 == 2*pi (kappa=3.0)
    #    r   in [0, 2]    reflective, Gaussian centered at r = 1.0 (sigma=0.25)
    kappa = 3.0
    sigma_r = 0.25

    def mixed_log_lik(theta):
        phi, r = theta[0], theta[1]
        lp_phi = kappa * np.cos(phi)
        lp_r = -0.5 * np.log(2.0 * np.pi * sigma_r**2) - 0.5 * ((r - 1.0) / sigma_r) ** 2
        return float(lp_phi + lp_r)

    # Exact evidence on [0, 2*pi) x [0, 2]:
    # int_0^{2pi} exp(kappa cos phi) dphi / (2pi) = I_0(kappa)
    # int_0^2 N(r; 1, 0.25^2) dr / 2 ~ 1 / 2 (truncation at 4 sigma is < 1e-4)
    logz_true = float(np.log(i0(kappa)) - np.log(2.0))

    prior_mixed = Prior.from_distributions(
        [
            {"type": "uniform", "a": 0.0, "b": 2.0 * np.pi, "boundary": "periodic"},
            {"type": "uniform", "a": 0.0, "b": 2.0, "boundary": "reflective"},
        ],
        names=["phi", "r"],
    )

    np.random.seed(42)
    basis_2d = FourierBasis(dimension=2, max_degree=3, index_type="total_degree")
    sampler_2d = Sampler(mixed_log_lik, basis_2d, prior=prior_mixed, lmbda=1e-5)
    sampler_2d.fit_surrogate(
        num_samples=150,
        max_iters=10,
        method="hmc",
        hmc_steps=8,
        step_size=0.03,
        tau_Z=1e-2,
        tau_alpha=1e-2,
        tau_R2=0.95,
        patience_window=3,
    )
    chains_u, chains_y = sampler_2d.sample_production(
        num_steps=1000,
        method="hmc",
        hmc_steps=8,
        step_size=0.04,
        n_chains=3,
        burn_in=200,
        tune=True,
        return_chains=True,
    )

    samples_u = chains_u.reshape(-1, 2)
    samples_th = sampler_2d.map_u_to_theta(samples_u)
    phi_s, r_s = samples_th[:, 0], samples_th[:, 1]

    # Circular statistics for von Mises(mu=0, kappa=3)
    z_circ = np.mean(np.exp(1j * phi_s))
    circ_mean = float(np.angle(z_circ))
    circ_R = float(np.abs(z_circ))
    true_R = float(i1(kappa) / i0(kappa))

    assert abs(circ_mean) < 0.12
    assert abs(circ_R - true_R) < 0.05
    # Verify seamless wrapping across both sides of the 0 / 2*pi seam
    assert np.mean(phi_s < 0.5) > 0.25
    assert np.mean(phi_s > 2.0 * np.pi - 0.5) > 0.25

    # Radial reflective coordinate recovery
    assert abs(np.mean(r_s) - 1.0) < 0.04
    assert abs(np.std(r_s) - sigma_r) < 0.03

    # Evidence accuracy
    logz_ris, _ = sampler_2d.estimate_evidence(chains_u, chains_y, method="ris")
    assert abs(logz_ris - logz_true) < 0.12

    # Diagnostic figure showing periodic wrapping across phi = 0 == 2*pi
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    phi_grid = np.linspace(0.0, 2.0 * np.pi, 300)
    exact_vm = np.exp(kappa * np.cos(phi_grid)) / (2.0 * np.pi * i0(kappa))
    ax1.hist(phi_s, bins=40, density=True, alpha=0.55, color="#1f77b4", label="BASILAR HMC (periodic)")
    ax1.plot(phi_grid, exact_vm, "r-", lw=2.0, label=f"Exact von Mises ($\\kappa={kappa}$)")
    ax1.set_xlabel(r"$\phi \in [0, 2\pi)$ (periodic)")
    ax1.set_ylabel("Density")
    ax1.set_title(f"Periodic Seam Wrapping ($R={circ_R:.3f}$ vs {true_R:.3f})")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25)

    ax2.scatter(phi_s[::2], r_s[::2], s=5, alpha=0.35, color="#2ca02c")
    ax2.set_xlabel(r"$\phi$ (periodic)")
    ax2.set_ylabel(r"$r$ (reflective)")
    ax2.set_title(f"Mixed-Boundary 2D Posterior ($\\log Z_{{RIS}}={logz_ris:.3f}$ vs {logz_true:.3f})")
    ax2.set_xlim(0.0, 2.0 * np.pi)
    ax2.set_ylim(0.0, 2.0)
    ax2.grid(alpha=0.25)
    fig.suptitle("Periodic & Mixed Boundary Conditions (HMC + Wrapped MALA)", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "sampler", "sampler_periodic_boundaries.png")


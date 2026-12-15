import pytest
import numpy as np
import matplotlib.pyplot as plt
from tests.plot_utils import save_fig
from basilar.priors import (
    uniform_inv,
    normal_inv,
    beta_inv,
    gamma_inv,
    lognormal_inv,
    exponential_inv,
)

def test_uniform_inv():
    u = [0.0, 0.5, 1.0]
    res = uniform_inv(u, a=2.0, b=5.0)
    assert np.allclose(res, [2.0, 3.5, 5.0])
    
    # Boundary error
    with pytest.raises(ValueError):
        uniform_inv([-0.1])
    with pytest.raises(ValueError):
        uniform_inv([1.1])

def test_normal_inv():
    u = [0.5]
    assert np.allclose(normal_inv(u, mu=0.0, sigma=1.0), [0.0])
    
    res = normal_inv([0.15865525, 0.84134475], mu=5.0, sigma=2.0)
    assert np.allclose(res, [3.0, 7.0], atol=1e-5)
    
    with pytest.raises(ValueError):
        normal_inv([0.5], sigma=-1.0)

def test_beta_inv():
    # Symmetric Beta(1,1) is Uniform(0,1)
    u = [0.0, 0.5, 1.0]
    assert np.allclose(beta_inv(u, 1.0, 1.0), [0.0, 0.5, 1.0])
    
    # Beta(2,2) median is 0.5
    assert np.allclose(beta_inv([0.5], 2.0, 2.0), [0.5])
    
    with pytest.raises(ValueError):
        beta_inv([0.5], alpha=-1.0)

def test_gamma_inv():
    # Gamma quantile test
    res = gamma_inv([0.5], shape=1.0, scale=1.0)
    # Exponential(1) median is ln(2)
    assert np.allclose(res, [np.log(2.0)])
    
    with pytest.raises(ValueError):
        gamma_inv([0.5], shape=0.0)

def test_lognormal_inv():
    # Lognormal median is exp(mu)
    assert np.allclose(lognormal_inv([0.5], mu=2.0, sigma=0.5), [np.exp(2.0)])
    
    with pytest.raises(ValueError):
        lognormal_inv([0.5], sigma=-0.1)

def test_exponential_inv():
    # Exponential median is ln(2)/lambd
    assert np.allclose(exponential_inv([0.5], lambd=2.0), [np.log(2.0) / 2.0])
    
    with pytest.raises(ValueError):
        exponential_inv([0.5], lambd=-1.0)


# --- New Tests for Refactored Priors ---

from basilar.priors import (
    uniform_cdf,
    normal_cdf,
    beta_cdf,
    gamma_cdf,
    lognormal_cdf,
    exponential_cdf,
    Prior,
)


def test_uniform_cdf():
    res = uniform_cdf([2.0, 3.5, 5.0], a=2.0, b=5.0)
    assert np.allclose(res, [0.0, 0.5, 1.0])
    # Bounds clamping
    assert np.allclose(uniform_cdf([1.0, 6.0], a=2.0, b=5.0), [0.0, 1.0])
    
    with pytest.raises(ValueError):
        uniform_cdf([3.0], a=5.0, b=2.0)


def test_normal_cdf():
    assert np.allclose(normal_cdf([0.0], mu=0.0, sigma=1.0), [0.5])
    res = normal_cdf([3.0, 7.0], mu=5.0, sigma=2.0)
    assert np.allclose(res, [0.15865525, 0.84134475], atol=1e-5)
    
    with pytest.raises(ValueError):
        normal_cdf([5.0], sigma=-1.0)


def test_beta_cdf():
    assert np.allclose(beta_cdf([0.0, 0.5, 1.0], 1.0, 1.0), [0.0, 0.5, 1.0])
    assert np.allclose(beta_cdf([0.5], 2.0, 2.0), [0.5])
    
    with pytest.raises(ValueError):
        beta_cdf([0.5], alpha=-1.0)


def test_gamma_cdf():
    res = gamma_cdf([np.log(2.0)], shape=1.0, scale=1.0)
    assert np.allclose(res, [0.5])
    
    with pytest.raises(ValueError):
        gamma_cdf([0.5], shape=0.0)


def test_lognormal_cdf():
    assert np.allclose(lognormal_cdf([np.exp(2.0)], mu=2.0, sigma=0.5), [0.5])
    
    with pytest.raises(ValueError):
        lognormal_cdf([0.5], sigma=-0.1)


def test_exponential_cdf():
    assert np.allclose(exponential_cdf([np.log(2.0) / 2.0], lambd=2.0), [0.5])
    
    with pytest.raises(ValueError):
        exponential_cdf([0.5], lambd=-1.0)


def test_prior_map_theta_to_u():
    # Test linear mapping in Prior
    def linear_scale(u):
        return 5.0 + 10.0 * u
    def linear_scale_inv(theta):
        return (theta - 5.0) / 10.0
        
    prior = Prior(dim=1, prior_transforms=[linear_scale], cdf_transforms=[linear_scale_inv])
    
    u_vals = np.array([[0.0], [0.5], [1.0]])
    theta_vals = prior.map_u_to_theta(u_vals)
    assert np.allclose(theta_vals, [[5.0], [10.0], [15.0]])
    
    u_recovered = prior.map_theta_to_u(theta_vals)
    assert np.allclose(u_recovered, u_vals)
    
    # Test single point
    assert np.allclose(prior.map_u_to_theta(np.array([0.5])), [10.0])
    assert np.allclose(prior.map_theta_to_u(np.array([10.0])), [0.5])


def test_prior_sample():
    prior = Prior(dim=3)  # default flat uniform prior
    samples = prior.sample(50)
    assert samples.shape == (50, 3)
    assert np.all(samples >= 0.0) and np.all(samples <= 1.0)


def test_prior_from_distributions():
    # 1. Using dictionaries
    prior_dict = Prior.from_distributions([
        {"type": "normal", "mu": 5.0, "sigma": 2.0},
        {"type": "uniform", "a": 2.0, "b": 5.0}
    ])
    assert prior_dict.dim == 2
    assert len(prior_dict.prior_transforms) == 2
    assert len(prior_dict.cdf_transforms) == 2
    
    # Test mapping back and forth
    u = np.array([0.5, 0.5])
    theta = prior_dict.map_u_to_theta(u)
    assert np.allclose(theta, [5.0, 3.5])
    
    u_rec = prior_dict.map_theta_to_u(theta)
    assert np.allclose(u_rec, u)
    
    # 2. Using tuples/lists
    prior_tuple = Prior.from_distributions([
        ("exponential", 2.0),
        ("normal", 0.0, 1.0)
    ])
    assert prior_tuple.dim == 2
    
    u2 = np.array([0.5, 0.5])
    theta2 = prior_tuple.map_u_to_theta(u2)
    assert np.allclose(theta2, [np.log(2.0) / 2.0, 0.0])
    
    u2_rec = prior_tuple.map_theta_to_u(theta2)
    assert np.allclose(u2_rec, u2)

    # 3. Mismatched names error
    with pytest.raises(ValueError):
        Prior.from_distributions([{"type": "normal"}], names=["x", "y"])

    # Informative plot of all 6 prior transforms (inverse CDF & sampled histograms)
    np.random.seed(42)
    configs = [
        ("Uniform(2, 5)", ("uniform", 2.0, 5.0)),
        ("Normal(5, 2)", ("normal", 5.0, 2.0)),
        ("Beta(2, 2)", ("beta", 2.0, 2.0)),
        ("Gamma(2, 1.5)", ("gamma", 2.0, 1.5)),
        ("LogNormal(0, 0.5)", ("lognormal", 0.0, 0.5)),
        ("Exponential(2)", ("exponential", 2.0)),
    ]
    prior_all = Prior.from_distributions([c[1] for c in configs])
    samples = prior_all.sample(2000)
    u_grid = np.linspace(0.01, 0.99, 200)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for idx, (ax, (label, _)) in enumerate(zip(axes.ravel(), configs)):
        theta_vals = prior_all.prior_transforms[idx](u_grid)
        ax_hist = ax.twinx()
        ax_hist.hist(samples[:, idx], bins=30, density=True, alpha=0.25, color="#1f77b4")
        ax_hist.set_yticks([])
        ax.plot(theta_vals, u_grid, color="#d62728", lw=2.0, label="CDF / inv-CDF")
        ax.set_title(label)
        ax.set_xlabel(r"$\theta$")
        ax.set_ylabel("u = CDF($\\theta$)")
        ax.grid(alpha=0.25)
    fig.suptitle("Prior Transforms: Inverse-CDF Mapping & Sampled Marginals", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "priors", "prior_transforms_roundtrip.png")


def test_prior_boundaries_specification():
    # Default boundaries are all reflective
    p_def = Prior(dim=3)
    assert p_def.boundaries == ["reflective", "reflective", "reflective"]
    assert np.array_equal(p_def.is_periodic, [False, False, False])

    # Single string broadcast to all dimensions
    p_all_per = Prior(dim=2, boundaries="periodic")
    assert p_all_per.boundaries == ["periodic", "periodic"]
    assert np.array_equal(p_all_per.is_periodic, [True, True])

    # Dictionary-based per-parameter boundary specifications
    p_dict = Prior.from_distributions(
        [
            {"type": "uniform", "a": 0.0, "b": 2.0 * np.pi, "boundary": "periodic"},
            {"type": "uniform", "a": -1.0, "b": 1.0, "boundary": "reflective"},
            {"type": "uniform", "a": 0.0, "b": 1.0, "periodic": True},
            ("normal", 0.0, 1.0),
        ],
        names=["phi", "x", "psi", "z"],
    )
    assert p_dict.boundaries == ["periodic", "reflective", "periodic", "reflective"]
    assert np.array_equal(p_dict.is_periodic, [True, False, True, False])

    # Tuple configs with explicit boundaries argument
    p_tup = Prior.from_distributions(
        [("uniform", 0.0, 2.0 * np.pi), ("uniform", 0.0, 5.0)],
        boundaries=["periodic", "reflective"],
    )
    assert p_tup.boundaries == ["periodic", "reflective"]

    # Validation errors
    with pytest.raises(ValueError, match="Invalid boundary"):
        Prior(dim=2, boundaries=["periodic", "absorbing"])
    with pytest.raises(ValueError, match="Length of boundaries"):
        Prior(dim=2, boundaries=["periodic"])
    with pytest.raises(ValueError, match="Conflicting"):
        Prior.from_distributions(
            [{"type": "uniform", "a": 0.0, "b": 1.0, "boundary": "periodic", "periodic": False}]
        )



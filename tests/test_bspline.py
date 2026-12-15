import pytest
import numpy as np
import matplotlib.pyplot as plt
from basilar.basis import BSplineLinearBasis
from basilar.surrogate import Surrogate
from basilar.priors import Prior
from scipy.special import logsumexp
from tests.plot_utils import save_fig


def target_log_likelihood(theta):
    val = theta[0]
    mus = [3.0, 7.0]
    sigmas = [0.5, 0.6]
    weights = [0.4, 0.6]
    
    log_terms = []
    for mu, sigma, w in zip(mus, sigmas, weights):
        log_pdf = (
            np.log(w)
            - 0.5 * np.log(2.0 * np.pi)
            - np.log(sigma)
            - 0.5 * ((val - mu) / sigma) ** 2
        )
        log_terms.append(log_pdf)
    return logsumexp(log_terms)


def test_bspline_surrogate_multimodal_gaussian():
    # Set up 1D uniform prior on [0, 10]
    prior = Prior.from_distributions([("uniform", 0.0, 10.0)])
    
    # B-spline linear basis with max_degree=15 (16 basis functions)
    basis = BSplineLinearBasis(dimension=1, max_degree=15)
    surrogate = Surrogate(basis)
    
    # Evaluate target log-likelihood on a uniform grid
    u_grid = np.linspace(0.0, 1.0, 200)
    theta_grid = prior.map_u_to_theta(u_grid[:, np.newaxis])
    
    target_vals = np.array([target_log_likelihood(theta) for theta in theta_grid])
    
    # Fit coefficients using fit_ridge
    surrogate.fit_ridge(u_grid[:, np.newaxis], target_vals, lmbda=1e-8)
    
    # Evaluate surrogate on a test grid and check match
    u_test = np.linspace(0.05, 0.95, 50)
    theta_test = prior.map_u_to_theta(u_test[:, np.newaxis])
    
    pred_vals = surrogate.evaluate(u_test[:, np.newaxis])
    exact_vals = np.array([target_log_likelihood(theta) for theta in theta_test])
    
    # Ensure mean absolute error is very small (reconstruction matches target)
    mae = np.mean(np.abs(pred_vals - exact_vals))
    assert mae < 0.1
    # Ensure correlation is very high
    corr = np.corrcoef(pred_vals, exact_vals)[0, 1]
    assert corr > 0.99

    # Informative reconstruction & residual plot
    pred_full = surrogate.evaluate(u_grid[:, np.newaxis])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax1.plot(theta_grid[:, 0], target_vals, "k-", lw=2.0, label="True log-likelihood")
    ax1.plot(theta_grid[:, 0], pred_full, "r--", lw=1.8, label="B-Spline surrogate (p=15)")
    ax1.scatter(np.linspace(0, 10, 16), surrogate.alpha, color="#1f77b4", s=28, zorder=5, label=r"Nodal $\alpha_i$")
    ax1.set_ylabel("Log-Likelihood")
    ax1.set_title("1D B-Spline Surrogate Reconstruction on Multimodal Gaussian")
    ax1.legend(loc="lower center", frameon=True)
    ax1.grid(alpha=0.25)

    ax2.plot(theta_grid[:, 0], pred_full - target_vals, color="#d62728", lw=1.3)
    ax2.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax2.set_xlabel(r"Physical parameter $\theta$")
    ax2.set_ylabel("Surrogate Error")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "bspline", "bspline_multimodal_reconstruction.png")

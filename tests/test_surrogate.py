import pytest
import numpy as np
import matplotlib.pyplot as plt
from basilar.basis import LegendreBasis
from basilar.surrogate import Surrogate
from tests.plot_utils import save_fig

def test_surrogate_fit_and_evaluate():
    # 2D Legendre basis
    basis = LegendreBasis(dimension=2, max_degree=2)
    surr = Surrogate(basis)
    
    # Generate mock target function
    def target(u):
        return 2.5 + 3.0 * (2.0 * u[:, 0] - 1.0) - 1.5 * (6.0 * u[:, 1]**2 - 6.0 * u[:, 1] + 1.0)
        
    # Generate points in [0, 1]^2
    np.random.seed(42)
    u_points = np.random.uniform(0.0, 1.0, size=(100, 2))
    target_vals = target(u_points)
    
    # Fit coefficients
    alpha = surr.fit_ridge(u_points, target_vals, lmbda=1e-8)
    
    # Evaluate at new points and check close match
    u_test = np.random.uniform(0.0, 1.0, size=(20, 2))
    pred = surr.evaluate(u_test)
    exact = target(u_test)
    
    assert np.allclose(pred, exact, atol=1e-4)

def test_surrogate_gradients():
    basis = LegendreBasis(dimension=2, max_degree=2)
    surr = Surrogate(basis)
    
    # Set arbitrary coefficients
    surr.alpha = np.array([1.5, -0.8, 1.2, 0.4, -0.6, 0.1])
    
    # Check analytical vs numerical gradients of surrogate
    u = np.array([0.4, 0.6])
    grad_anal = surr.gradient(u)
    
    delta = 1e-6
    grad_num = np.zeros_like(grad_anal)
    
    for d in range(2):
        u_plus = u.copy()
        u_plus[d] += delta
        u_minus = u.copy()
        u_minus[d] -= delta
        
        val_plus = surr.evaluate(u_plus)
        val_minus = surr.evaluate(u_minus)
        
        grad_num[d] = (val_plus - val_minus) / (2.0 * delta)
        
    assert np.allclose(grad_anal, grad_num, atol=1e-5)

def test_surrogate_evidence():
    basis = LegendreBasis(dimension=2, max_degree=2)
    surr = Surrogate(basis)
    
    # alpha_0 = 1.0, other coefficients zero
    surr.alpha = np.zeros(len(basis.multi_indices))
    surr.alpha[0] = 1.5
    
    # r = 0, Z = e^1.5 (exact for both auto and geometric)
    assert np.allclose(surr.compute_evidence(method="auto"), np.exp(1.5))
    assert np.allclose(surr.compute_evidence(method="geometric"), np.exp(1.5))
    
    # alpha_0 = 1.0, alpha_1 = 1.0, other coefficients zero
    # Geometric: Z = e^1.0 * cosh(1.0)
    # Exact integral: int_0^1 exp(1 + sqrt(3)*(2u-1)) du = e * sinh(sqrt(3)) / sqrt(3)
    surr.alpha[0] = 1.0
    surr.alpha[1] = 1.0
    expected_z_geom = np.exp(1.0) * np.cosh(1.0)
    expected_z_exact = np.exp(1.0) * np.sinh(np.sqrt(3.0)) / np.sqrt(3.0)
    assert np.allclose(surr.compute_evidence(method="geometric"), expected_z_geom)
    assert np.allclose(surr.compute_evidence(method="auto"), expected_z_exact, rtol=1e-6)


def test_surrogate_evidence_analytical_all_bases():
    from scipy.special import logsumexp, erf
    from basilar.basis import (
        FourierBasis,
        HaarBasis,
        WalshBasis,
        BSplineLinearBasis,
    )

    def multimodal_1d(u):
        val = 12.0 * u[0]
        mus = [3.0, 6.0, 9.0]
        sigmas = [0.5, 0.8, 0.4]
        weights = [0.3, 0.5, 0.2]
        return logsumexp([
            np.log(w) - 0.5 * np.log(2.0 * np.pi) - np.log(s) - 0.5 * ((val - m) / s) ** 2
            for m, s, w in zip(mus, sigmas, weights)
        ])

    logz_analytical = np.log(1.0 / 12.0)
    rng = np.random.default_rng(42)
    u_fit = rng.uniform(0.0, 1.0, size=(500, 1))
    y_fit = np.array([multimodal_1d(u) for u in u_fit])

    basis_specs = [
        (BSplineLinearBasis(1, 20), 0.02),
        (LegendreBasis(1, 12), 0.05),
        (FourierBasis(1, 12), 0.12),
        (HaarBasis(1, 15), 0.12),
        (WalshBasis(1, 15), 0.12),
    ]
    names_plot, auto_vals, geom_vals = [], [], []
    for basis, tol in basis_specs:
        surr = Surrogate(basis)
        surr.fit_ridge(u_fit, y_fit, lmbda=1e-6)
        logz = surr.compute_log_evidence()
        logz_geom = surr.compute_log_evidence(method="geometric")
        assert np.isfinite(logz)
        assert abs(logz - logz_analytical) < tol, (
            f"{basis.__class__.__name__}: logz={logz:.6f} vs analytical={logz_analytical:.6f}"
        )
        names_plot.append(basis.__class__.__name__.replace("Basis", ""))
        auto_vals.append(logz)
        geom_vals.append(logz_geom)

    # Sharp 1D Gaussian (sigma=0.05) where Legendre(p=6) is exact
    sigma = 0.05
    logz_gauss_exact = np.log(erf(0.5 / (sigma * np.sqrt(2.0))))
    y_g = -0.5 * ((u_fit[:, 0] - 0.5) / sigma) ** 2 - 0.5 * np.log(2.0 * np.pi) - np.log(sigma)
    surr_g = Surrogate(LegendreBasis(1, 6))
    surr_g.fit_ridge(u_fit, y_g, lmbda=1e-10)
    assert abs(surr_g.compute_log_evidence() - logz_gauss_exact) < 1e-4

    # Informative plot comparing analytical vs auto vs geometric evidence
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(names_plot))
    ax.bar(x - 0.18, auto_vals, width=0.35, color="#1f77b4", label="BASILAR auto (log-space)")
    ax.bar(x + 0.18, np.clip(geom_vals, -5, 5), width=0.35, color="#ff7f0e", alpha=0.85, label="BASILAR geometric (clipped at +5)")
    ax.axhline(logz_analytical, color="#2ca02c", ls="--", lw=2.0, label=f"Analytical log Z = {logz_analytical:.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels(names_plot)
    ax.set_ylabel(r"$\log Z$")
    ax.set_title("1D Multimodal Evidence: Analytical vs. BASILAR 'auto' vs. 'geometric'")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "surrogate", "surrogate_evidence_comparison.png")


def test_surrogate_evidence_overflow_safe():
    from basilar.basis import BSplineLinearBasis

    # Large r > 1000 must not overflow in either auto or geometric mode
    surr = Surrogate(LegendreBasis(1, 2))
    surr.alpha = np.array([-1000.0, 1000.0, -500.0])
    assert np.isfinite(surr.compute_log_evidence(method="auto"))
    assert np.isfinite(surr.compute_log_evidence(method="geometric"))

    # 2D B-spline with Rosenbrock-scale negative nodal values must stay finite
    bspline_2d = BSplineLinearBasis(dimension=2, max_degree=10, index_type="tensor_product")
    surr_2d = Surrogate(bspline_2d)
    surr_2d.alpha = np.linspace(-5000.0, 0.0, len(bspline_2d.multi_indices))
    logz_2d = surr_2d.compute_log_evidence()
    assert np.isfinite(logz_2d)
    assert logz_2d <= 0.0


def test_surrogate_expand_basis_simplex_guard():
    from basilar.basis import SimplexLinearBasis

    surr = Surrogate(SimplexLinearBasis(dimension=2))
    with pytest.raises(TypeError, match="SimplexLinearBasis"):
        surr.expand_basis()

def test_surrogate_fit_mcmc():
    basis = LegendreBasis(dimension=1, max_degree=1)
    surr = Surrogate(basis)
    
    # samples on [0, 1]
    u = np.array([[0.25], [0.75]])
    # Target function y = 2.0
    # Phi_0 = 1.0, Phi_1 = sqrt(3) * (2*x - 1)
    # y = 2.0 * Phi_0 + 0.0 * Phi_1
    # fit_mcmc computes mean(y * Phi)
    target_vals = np.array([2.0, 2.0])
    
    alpha = surr.fit_mcmc(u, target_vals)
    # alpha_0 should be mean(2.0 * [1.0, 1.0]) = 2.0
    # alpha_1 should be mean(2.0 * [sqrt(3)*(2*0.25 - 1), sqrt(3)*(2*0.75 - 1)])
    # which is mean(2.0 * [sqrt(3)*(-0.5), sqrt(3)*(0.5)]) = 0.0
    assert np.allclose(alpha, [2.0, 0.0])

def test_surrogate_update_basis():
    basis_1 = LegendreBasis(dimension=2, max_degree=1)
    surr = Surrogate(basis_1)
    # basis_1 has multi_indices: [ [0,0], [1,0], [0,1] ]
    # let's set some alpha
    surr.alpha = np.array([1.5, 2.0, -1.0])
    
    # Update to max_degree=2
    basis_2 = LegendreBasis(dimension=2, max_degree=2)
    # basis_2 has more multi_indices, including [0,0], [1,0], [0,1], [2,0], [1,1], [0,2] etc.
    surr.update_basis(basis_2)
    
    # Check that J and basis are updated
    assert surr.J == len(basis_2.multi_indices)
    assert len(surr.alpha) == surr.J
    
    # Check that existing coefficients are mapped correctly
    for i, idx in enumerate(basis_2.multi_indices):
        idx_tuple = tuple(idx)
        if idx_tuple == (0, 0):
            assert np.isclose(surr.alpha[i], 1.5)
        elif idx_tuple == (1, 0):
            assert np.isclose(surr.alpha[i], -1.0)
        elif idx_tuple == (0, 1):
            assert np.isclose(surr.alpha[i], 2.0)
        else:
            assert np.isclose(surr.alpha[i], 0.0)

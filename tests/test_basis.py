import pytest
import numpy as np
import matplotlib.pyplot as plt
from tests.plot_utils import save_fig
from basilar.basis import (
    generate_multi_indices,
    FourierBasis,
    LegendreBasis,
    HaarBasis,
    WalshBasis,
    BSplineLinearBasis,
)

def test_multi_indices():
    # Total degree in 2D up to degree 2
    mi = generate_multi_indices(2, 2, 'total_degree')
    # Expected: (0,0), (0,1), (1,0), (0,2), (1,1), (2,0) -> 6 elements
    assert len(mi) == 6
    assert np.all(mi[0] == [0, 0])
    assert np.all(np.sum(mi, axis=1) <= 2)
    
    # Tensor product in 2D up to degree 2
    mi_tp = generate_multi_indices(2, 2, 'tensor_product')
    # Expected: 3*3 = 9 elements
    assert len(mi_tp) == 9
    assert np.all(mi_tp[0] == [0, 0])

def check_gradients(basis_class):
    # Instantiate basis in 2D with total degree 2
    basis = basis_class(dimension=2, max_degree=2)
    u = np.array([0.3, 0.7])
    
    # Analytical gradients
    grad_anal = basis.gradient(u)  # Shape (J, N) since u is 1D
    
    # Numerical gradients via finite differences
    delta = 1e-6
    grad_num = np.zeros_like(grad_anal)
    
    for d in range(2):
        u_plus = u.copy()
        u_plus[d] += delta
        u_minus = u.copy()
        u_minus[d] -= delta
        
        phi_plus = basis.evaluate(u_plus)
        phi_minus = basis.evaluate(u_minus)
        
        grad_num[:, d] = (phi_plus - phi_minus) / (2.0 * delta)
        
    # Check close match
    assert np.allclose(grad_anal, grad_num, atol=1e-5)

def test_fourier_basis():
    basis = FourierBasis(dimension=2, max_degree=2)
    u = np.array([[0.0, 0.0], [0.5, 0.5]])
    
    # First term always 1
    phi = basis.evaluate(u)
    assert np.allclose(phi[:, 0], 1.0)
    
    # Gradient check
    check_gradients(FourierBasis)

def test_legendre_basis():
    basis = LegendreBasis(dimension=2, max_degree=2)
    u = np.array([[0.0, 0.0], [0.5, 0.5]])
    
    # First term always 1
    phi = basis.evaluate(u)
    assert np.allclose(phi[:, 0], 1.0)
    
    # Gradient check
    check_gradients(LegendreBasis)

def test_haar_basis():
    basis = HaarBasis(dimension=2, max_degree=2)
    u = np.array([[0.1, 0.9], [0.4, 0.6]])
    
    phi = basis.evaluate(u)
    assert np.allclose(phi[:, 0], 1.0)
    
    # Haar gradient is 0 everywhere
    grad = basis.gradient(u)
    assert np.allclose(grad, 0.0)


def test_walsh_basis():
    basis = WalshBasis(dimension=2, max_degree=2)
    u = np.array([[0.1, 0.9], [0.4, 0.6], [1.0, 1.0]])
    
    phi = basis.evaluate(u)
    assert np.allclose(phi[:, 0], 1.0)
    
    # Walsh gradient is 0 everywhere
    grad = basis.gradient(u)
    assert np.allclose(grad, 0.0)

    # Check 1D quadrature
    nodes, weights = basis._get_exact_1d_quadrature()
    assert len(nodes) == 4  # degree 2 -> bit_length 2 -> 4 intervals
    assert np.isclose(np.sum(weights), 1.0)


def test_bspline_basis():
    # 1D check
    basis_1d = BSplineLinearBasis(dimension=1, max_degree=4)
    x = np.linspace(0.0, 1.0, 100)
    
    # Check partition of unity: sum of all basis functions at any point is 1.0
    phi_sum = np.zeros_like(x)
    for deg in range(5):
        val, _ = basis_1d.eval_1d(x, deg)
        phi_sum += val
    assert np.allclose(phi_sum, 1.0)

    # Check 1D quadrature
    nodes, weights = basis_1d._get_exact_1d_quadrature()
    assert len(nodes) == 8  # 4 intervals * 2 nodes/interval
    assert np.isclose(np.sum(weights), 1.0)
    
    # Verify Gram matrix of 1D B-spline basis matches numerical integration
    G_anal = basis_1d.get_gram_matrix()
    x_fine = np.linspace(0.0, 1.0, 10000)
    dx = x_fine[1] - x_fine[0]
    G_num = np.zeros_like(G_anal)
    for i in range(5):
        phi_i, _ = basis_1d.eval_1d(x_fine, i)
        for j in range(5):
            phi_j, _ = basis_1d.eval_1d(x_fine, j)
            G_num[i, j] = np.sum(phi_i * phi_j) * dx
            
    assert np.allclose(G_anal, G_num, atol=1e-4)

    # Check gradients match finite differences in 2D
    check_gradients(BSplineLinearBasis)

    # Informative plot of all 1D basis families and multi-index scaling
    x_plot = np.linspace(0.0, 1.0, 300)
    families = [
        ("FourierBasis", FourierBasis(1, 4)),
        ("LegendreBasis", LegendreBasis(1, 4)),
        ("HaarBasis", HaarBasis(1, 4)),
        ("WalshBasis", WalshBasis(1, 4)),
        ("BSplineLinearBasis", BSplineLinearBasis(1, 4)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (name, b) in zip(axes.ravel()[:5], families):
        for deg in range(5):
            val, _ = b.eval_1d(x_plot, deg)
            ax.plot(x_plot, val, linewidth=1.6, label=f"deg {deg}")
        ax.set_title(name)
        ax.set_xlabel("u")
        ax.set_ylabel(r"$\phi_k(u)$")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, ncol=2, loc="best")

    ax_idx = axes.ravel()[5]
    dims = np.arange(1, 6)
    for p in (2, 3, 4):
        td = [len(generate_multi_indices(int(d), p, "total_degree")) for d in dims]
        tp = [len(generate_multi_indices(int(d), p, "tensor_product")) for d in dims]
        ax_idx.semilogy(dims, td, marker="o", label=f"total_degree p={p}")
        ax_idx.semilogy(dims, tp, marker="s", linestyle="--", label=f"tensor_prod p={p}")
    ax_idx.set_title("Basis Size J vs. Dimension")
    ax_idx.set_xlabel("Dimension N")
    ax_idx.set_ylabel("Number of Basis Functions J")
    ax_idx.grid(alpha=0.25)
    ax_idx.legend(fontsize=7, ncol=2)
    fig.suptitle("BASILAR 1D Basis Families & Multi-Index Scaling", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "basis", "basis_families_and_scaling.png")



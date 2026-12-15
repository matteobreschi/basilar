import pytest
import numpy as np
import matplotlib.pyplot as plt
from tests.plot_utils import save_fig
from basilar.utils import (
    closure,
    alr,
    alr_inv,
    clr,
    clr_inv,
    default_ilr_basis,
    ilr,
    ilr_inv,
    autocovariance,
    integrated_autocorrelation_time,
    gelman_rubin,
    effective_sample_size,
    mcmc_diagnostics,
)

def test_closure():
    # 1D composition
    x = [0.1, 0.2, 0.7]
    assert np.allclose(closure(x), x)
    
    # 1D unnormalized
    x = [1, 2, 7]
    assert np.allclose(closure(x), [0.1, 0.2, 0.7])
    
    # 2D unnormalized
    x = [[1, 1], [3, 1]]
    expected = [[0.5, 0.5], [0.75, 0.25]]
    assert np.allclose(closure(x), expected)
    
    # Errors
    with pytest.raises(ValueError):
        closure([-1, 2])
    with pytest.raises(ValueError):
        closure([0, 0])

def test_alr():
    x = np.array([[0.1, 0.2, 0.7], [0.3, 0.3, 0.4]])
    
    # ALR roundtrip last index
    y = alr(x)
    assert y.shape == (2, 2)
    x_rec = alr_inv(y)
    assert np.allclose(x, x_rec)
    
    # ALR roundtrip first index
    y0 = alr(x, ref_idx=0)
    assert y0.shape == (2, 2)
    x_rec0 = alr_inv(y0, ref_idx=0)
    assert np.allclose(x, x_rec0)
    
    # Error on non-positive
    with pytest.raises(ValueError):
        alr([0.0, 0.5, 0.5])

def test_clr():
    x = np.array([[0.1, 0.2, 0.7], [0.3, 0.3, 0.4]])
    
    # CLR roundtrip
    y = clr(x)
    assert y.shape == (2, 3)
    # CLR coordinates must sum to 0
    assert np.allclose(np.sum(y, axis=-1), 0.0)
    
    x_rec = clr_inv(y)
    assert np.allclose(x, x_rec)
    
    # Error on non-positive
    with pytest.raises(ValueError):
        clr([0.0, 0.5, 0.5])

def test_ilr():
    x = np.array([[0.1, 0.2, 0.7], [0.3, 0.3, 0.4]])
    
    # Orthonormal basis
    V = default_ilr_basis(3)
    assert V.shape == (3, 2)
    # Check V^T V = I
    assert np.allclose(np.dot(V.T, V), np.eye(2))
    # Check sum of columns is 0
    assert np.allclose(np.sum(V, axis=0), 0.0)
    
    # ILR roundtrip
    y = ilr(x)
    assert y.shape == (2, 2)
    x_rec = ilr_inv(y)
    assert np.allclose(x, x_rec)
    
    # custom basis
    y_cust = ilr(x, V=V)
    x_rec_cust = ilr_inv(y_cust, V=V)
    assert np.allclose(x, x_rec_cust)

def test_autocovariance():
    # Constant or small values
    x = np.ones(10)
    cov = autocovariance(x)
    assert np.allclose(cov, 0.0)

    # Simple known sequence
    # Let's generate a sequence and check lag 0 is biased variance
    np.random.seed(42)
    x = np.random.normal(size=100)
    cov = autocovariance(x)
    assert np.isclose(cov[0], np.mean((x - np.mean(x))**2))

def test_integrated_autocorrelation_time():
    np.random.seed(42)
    # Independent noise: IACT should be close to 1.0
    x_ind = np.random.normal(size=500)
    iact_ind = integrated_autocorrelation_time(x_ind)
    assert 1.0 <= iact_ind < 2.0

    # Highly correlated sequence (AR1 process with phi=0.9)
    x_corr = [0.0]
    for _ in range(500):
        x_corr.append(0.9 * x_corr[-1] + np.random.normal())
    x_corr = np.array(x_corr)
    iact_corr = integrated_autocorrelation_time(x_corr)
    # IACT for AR1 with phi is (1+phi)/(1-phi) = 1.9/0.1 = 19
    assert iact_corr > 5.0

def test_gelman_rubin():
    # gelman_rubin requires at least 2 chains, length >= 2
    # Converged chains (same distribution)
    np.random.seed(42)
    chains_conv = np.random.normal(size=(3, 500, 2))
    r_hat_conv = gelman_rubin(chains_conv)
    assert r_hat_conv.shape == (2,)
    assert np.all(r_hat_conv < 1.1)

    # Dispersed chains (different means)
    chain1 = np.random.normal(loc=0.0, size=(100, 1))
    chain2 = np.random.normal(loc=10.0, size=(100, 1))
    chains_disp = np.stack([chain1, chain2], axis=0) # Shape (2, 100, 1)
    r_hat_disp = gelman_rubin(chains_disp)
    assert r_hat_disp > 2.0

    # Test error cases
    with pytest.raises(ValueError):
        gelman_rubin(np.random.normal(size=(1, 100, 2))) # Less than 2 chains
    with pytest.raises(ValueError):
        gelman_rubin(np.random.normal(size=(2, 1, 2))) # Chain length less than 2

def test_effective_sample_size():
    # ESS for independent noise should be close to total number of samples M * N
    np.random.seed(42)
    chains = np.random.normal(size=(2, 300, 1))
    ess = effective_sample_size(chains)
    # Total samples = 600, IACT should be close to 1.0, so ESS close to 600
    assert 300 < ess <= 600

def test_mcmc_diagnostics():
    np.random.seed(42)
    chains = np.random.normal(size=(2, 200, 2))
    diags = mcmc_diagnostics(chains)
    assert "r_hat" in diags
    assert "ess" in diags
    assert "iact" in diags
    assert diags["r_hat"].shape == (2,)
    assert diags["ess"].shape == (2,)
    assert diags["iact"].shape == (2,)

    # Informative plot: CoDa ILR simplex roundtrip & ACF comparison (white noise vs AR1)
    np.random.seed(42)
    x_white = np.random.normal(size=400)
    x_ar1 = [0.0]
    for _ in range(399):
        x_ar1.append(0.85 * x_ar1[-1] + np.random.normal())
    x_ar1 = np.array(x_ar1)

    acf_white = autocovariance(x_white) / autocovariance(x_white)[0]
    acf_ar1 = autocovariance(x_ar1) / autocovariance(x_ar1)[0]

    comp = np.array([[0.15, 0.35, 0.50], [0.60, 0.25, 0.15], [0.20, 0.20, 0.60]])
    comp_rec = ilr_inv(ilr(comp))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    lags = np.arange(40)
    ax1.plot(lags, acf_white[:40], "o-", ms=3, label=f"White noise (IACT={integrated_autocorrelation_time(x_white):.2f})")
    ax1.plot(lags, acf_ar1[:40], "s-", ms=3, label=f"AR(1) phi=0.85 (IACT={integrated_autocorrelation_time(x_ar1):.2f})")
    ax1.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax1.set_title("Autocorrelation Function & IACT")
    ax1.set_xlabel("Lag")
    ax1.set_ylabel("ACF")
    ax1.legend()
    ax1.grid(alpha=0.25)

    idx_c = np.arange(len(comp))
    width = 0.25
    for c in range(3):
        ax2.bar(idx_c + c * width, comp[:, c], width=width, alpha=0.7, label=f"Comp {c+1} orig")
        ax2.plot(idx_c + c * width, comp_rec[:, c], "kx", ms=7, mew=1.5)
    ax2.set_title("Simplex ILR Roundtrip (bars=orig, x=ILR$^{-1}$(ILR))")
    ax2.set_xticks(idx_c + width)
    ax2.set_xticklabels(["Sample 0", "Sample 1", "Sample 2"])
    ax2.set_ylabel("Proportion")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "utils", "coda_and_mcmc_diagnostics.png")

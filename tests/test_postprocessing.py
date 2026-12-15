import pytest
import numpy as np
import os
from basilar.basis import LegendreBasis
from basilar.sampler import Sampler
from basilar.postprocessing import save_results, load_results, plot_results_1d
from tests.plot_utils import get_plot_path

def test_serialization_and_plotting(tmp_path):
    # Set up simple 1D Gaussian peak
    def target_log_lik(u):
        return -0.5 * (u[0] - 0.5) ** 2 / (0.25 ** 2)
        
    basis = LegendreBasis(dimension=1, max_degree=2)
    sampler = Sampler(target_log_lik, basis, lmbda=1e-6)
    
    # Run a tiny sampler simulation (2 iterations, 10 samples)
    history = sampler.sample(
        num_samples=10,
        max_iters=2,
        method='hmc',
        hmc_steps=3,
        step_size=0.02
    )
    
    # Test 1: Save and Load Results roundtrip
    pkl_file = tmp_path / "test_history.pkl"
    save_results(history, str(pkl_file))
    
    assert os.path.exists(pkl_file)
    
    loaded_history = load_results(str(pkl_file))
    assert len(loaded_history) == len(history)
    assert loaded_history[-1]['iteration'] == history[-1]['iteration']
    assert np.allclose(loaded_history[-1]['coefficients'], history[-1]['coefficients'])
    assert np.allclose(loaded_history[-1]['samples'], history[-1]['samples'])
    
    # Test 2: Run plotting without raising errors (without production_samples)
    png_file = tmp_path / "test_plot.png"
    plot_results_1d(
        history=history,
        sampler=sampler,
        target_func=target_log_lik,
        filepath=str(png_file)
    )
    
    assert os.path.exists(png_file)
    assert os.path.getsize(png_file) > 0

    # Test 3: Run plotting with production_samples
    png_file_prod = tmp_path / "test_plot_prod.png"
    prod_samples = np.random.uniform(0.0, 1.0, size=(100, 1))
    plot_results_1d(
        history=history,
        sampler=sampler,
        target_func=target_log_lik,
        filepath=str(png_file_prod),
        production_samples=prod_samples
    )
    
    assert os.path.exists(png_file_prod)
    assert os.path.getsize(png_file_prod) > 0

    # Also save an inspectable copy in tests/outputs/postprocessing/
    out_png = get_plot_path("postprocessing", "postprocessing_1d_diagnostics.png")
    plot_results_1d(
        history=history,
        sampler=sampler,
        target_func=target_log_lik,
        filepath=out_png,
        production_samples=prod_samples,
    )
    assert os.path.exists(out_png) and os.path.getsize(out_png) > 0

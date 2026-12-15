import numpy as np
import pickle

def save_results(history, filepath):
    """
    Serialize the MCMC history list of dictionaries to a file.
    
    Parameters:
        history (list): MCMC history list of dictionaries.
        filepath (str): File path to save the serialized data.
    """
    with open(filepath, 'wb') as f:
        pickle.dump(history, f)

def load_results(filepath):
    """
    Load and deserialize the MCMC history from a file.
    
    Parameters:
        filepath (str): File path of the saved data.
        
    Returns:
        list: Deserialized history list of dictionaries.
    """
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def plot_results_1d(history, sampler, target_func=None, filepath=None, production_samples=None):
    """
    Generate premium diagnostic and reconstruction plots for a 1D target.
    
    Parameters:
        history (list): History list returned by Sampler.sample.
        sampler (Sampler): The Sampler object used.
        target_func (callable, optional): The true target log-likelihood function in physical space.
        filepath (str, optional): If provided, save the plot to this file path.
        production_samples (numpy.ndarray, optional): Production phase MCMC samples in [0, 1]^N.
    """
    # Set up a premium aesthetic layout
    import matplotlib.pyplot as plt

    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(4, 1, figsize=(10, 15), dpi=150)
    
    # Coordinated HSL-tailored colors
    primary_color = '#1f77b4'  # Deep sky blue
    secondary_color = '#ff7f0e'  # Warm amber
    neutral_dark = '#2c3e50'
    accent_color = '#2ca02c'  # Emerald green
    
    final_step = history[-1]
    final_samples = final_step['samples']
    
    # Prepare evaluation grid in u space (avoid exact 0/1 endpoints for unbounded priors)
    has_priors = sampler.prior_transforms is not None and len(sampler.prior_transforms) > 0
    if has_priors:
        u_grid = np.linspace(1e-6, 1.0 - 1e-6, 500)
        transform = sampler.prior_transforms[0]
        theta_grid = transform(u_grid)
        x_label = "Physical Parameter Space ($\\theta$)"
        x_grid = theta_grid
        if production_samples is not None:
            prod_s = np.asarray(production_samples, dtype=float)
            if prod_s.ndim == 1:
                prod_s = prod_s[:, np.newaxis]
            samples_plot = sampler.map_u_to_theta(prod_s)[:, 0]
        else:
            samples_plot = sampler.map_u_to_theta(final_samples)[:, 0]
    else:
        u_grid = np.linspace(0.0, 1.0, 500)
        x_label = "Uniform Hypercube Space ($u$)"
        x_grid = u_grid
        if production_samples is not None:
            prod_s = np.asarray(production_samples, dtype=float)
            if prod_s.ndim == 1:
                prod_s = prod_s[:, np.newaxis]
            samples_plot = prod_s[:, 0]
        else:
            samples_plot = final_samples[:, 0]
        
    # Reconstruct surrogate on grid using final coefficients
    original_alpha = sampler.surrogate.alpha
    sampler.surrogate.alpha = final_step['coefficients']
    
    # Evaluate surrogate on u_grid
    y_surr = sampler.surrogate.evaluate(u_grid[:, np.newaxis])
    
    # Restore original alpha
    sampler.surrogate.alpha = original_alpha
    
    # --- Panel 1: Log-Density Space Reconstruction ---
    ax1 = axes[0]
    ax1.plot(x_grid, y_surr, label="Surrogate log-density $\\tilde{L}$", color=primary_color, linewidth=2.5)
    
    if target_func is not None:
        if has_priors:
            y_true = np.array([target_func(np.array([t])) for t in theta_grid])
        else:
            y_true = np.array([target_func(np.array([u])) for u in u_grid])
        ax1.plot(x_grid, y_true, label="True Target log-likelihood $L$", color=secondary_color, linestyle='--', linewidth=2.0)
    
    ax1.set_title("Reconstructed Log-Density Space", fontsize=13, fontweight='bold', color=neutral_dark)
    ax1.set_xlabel(x_label, fontsize=10)
    ax1.set_ylabel("Log-Likelihood / Log-Density", fontsize=10)
    ax1.legend(loc='upper right', frameon=True)
    
    # --- Panel 2: Normalized Probability Density Space (e^L) ---
    ax2 = axes[1]
    
    # Normalize directly on the uniform unit hypercube [0, 1] (implicit prior: du = pi(theta) dtheta).
    # When plotting in physical space theta = T(u), transform via p(theta) = p(u) / |dtheta/du|.
    y_surr_shifted = y_surr - np.max(y_surr)
    p_surr_unnorm = np.exp(y_surr_shifted)
    integral_surr_u = np.trapezoid(p_surr_unnorm, u_grid)
    p_surr_u = p_surr_unnorm / (integral_surr_u if integral_surr_u > 0 else 1.0)
    if has_priors:
        dtheta_du = np.abs(np.gradient(x_grid, u_grid))
        p_surr = np.where(dtheta_du > 0, p_surr_u / dtheta_du, 0.0)
    else:
        p_surr = p_surr_u
    
    ax2.plot(x_grid, p_surr, label="Surrogate Density $p_{\\text{surr}}$", color=primary_color, linewidth=2.5)
    
    if target_func is not None:
        y_true_shifted = y_true - np.max(y_true)
        p_true_unnorm = np.exp(y_true_shifted)
        integral_true_u = np.trapezoid(p_true_unnorm, u_grid)
        p_true_u = p_true_unnorm / (integral_true_u if integral_true_u > 0 else 1.0)
        if has_priors:
            p_true = np.where(dtheta_du > 0, p_true_u / dtheta_du, 0.0)
        else:
            p_true = p_true_u
        ax2.plot(x_grid, p_true, label="True Target Density $p$", color=secondary_color, linestyle='--', linewidth=2.0)
        
    # Plot final MCMC sample distribution histogram directly on the same probability density y-axis
    hist_label = "Production Sample Density" if production_samples is not None else "MCMC Sample Density"
    ax2.hist(samples_plot, bins=30, alpha=0.2, color=neutral_dark, density=True, label=hist_label)
    
    ax2.set_title("Reconstructed Probability Density Space", fontsize=13, fontweight='bold', color=neutral_dark)
    ax2.set_xlabel(x_label, fontsize=10)
    ax2.set_ylabel("Normalized Probability Density", fontsize=10)
    ax2.legend(loc='upper right', frameon=True)
    
    # --- Panel 3: Evidence Convergence ---
    ax3 = axes[2]
    iterations = [step['iteration'] for step in history]
    log_evidences = [step['log_evidence'] for step in history]
    
    ax3.plot(iterations, log_evidences, marker='o', color=accent_color, linewidth=2.0, label="Log-Evidence $\\log Z^{(k)}$")
    ax3.set_title("Thermodynamic Log-Evidence $\\log Z^{(k)}$ Progression", fontsize=12, fontweight='bold', color=neutral_dark)
    ax3.set_xlabel("Adaptation Iteration $k$", fontsize=10)
    ax3.set_ylabel("$\\log Z$", fontsize=10)
    ax3.legend(loc='lower right', frameon=True)
    
    # --- Panel 4: Diagnostics ---
    ax4 = axes[3]
    r2_scores = [step['r2'] for step in history]
    acc_rates = [step['acceptance_rate'] for step in history]
    
    ax4.plot(iterations, r2_scores, marker='s', color='#9467bd', linewidth=1.8, label="$R^2$ Score")
    ax4.plot(iterations, acc_rates, marker='^', color='#e377c2', linewidth=1.8, label="Acceptance Rate")
    
    ax4.set_title("Surrogate Performance & Sampler Diagnostics", fontsize=12, fontweight='bold', color=neutral_dark)
    ax4.set_xlabel("Adaptation Iteration $k$", fontsize=10)
    ax4.set_ylabel("Metric Value", fontsize=10)
    ax4.set_ylim(-0.05, 1.05)
    ax4.legend(loc='lower left', frameon=True)
    
    plt.tight_layout()
    if filepath is not None:
        plt.savefig(filepath, bbox_inches='tight')
        print(f"Plot saved successfully to: {filepath}")
    else:
        plt.show()
    plt.close()

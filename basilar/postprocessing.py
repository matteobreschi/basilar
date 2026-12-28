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


# =====================================================================
# Sampler artifact-saving & diagnostic plotting helpers
# =====================================================================
import json
import math
import os
from datetime import datetime, timezone


def _maybe_save_history_artifacts(self):
    """
    Persist adaptation artifacts when output_directory is configured.
    """
    if self.output_directory is None or len(self.history) == 0:
        return

    try:
        os.makedirs(self.output_directory, exist_ok=True)

        history_path = os.path.join(self.output_directory, "history.pkl")
        with open(history_path, "wb") as f:
            pickle.dump(self.history, f)

        evidence_path = os.path.join(
            self.output_directory, "evidence_trajectory.dat"
        )
        with open(evidence_path, "w", encoding="utf-8") as f:
            f.write("iteration log_evidence\n")
            for step in self.history:
                f.write(f"{step['iteration']} {step['log_evidence']:.16e}\n")

        summary = {
            "timestamp_utc": datetime.now(timezone.utc)
            .replace(tzinfo=None)
            .isoformat()
            + "Z",
            "iterations": int(self.history[-1]["iteration"]),
            "final_log_evidence": float(self.history[-1]["log_evidence"]),
            "final_r2": float(self.history[-1]["r2"]),
            "final_r2_bulk": float(
                self.history[-1].get("r2_bulk", self.history[-1]["r2"])
            ),
            "final_sigma_r": float(
                self.history[-1].get("sigma_r", math.sqrt(max(0.0, self.history[-1]["mse"])))
            ),
            "final_mse": float(self.history[-1]["mse"]),
            "final_acceptance_rate": float(self.history[-1]["acceptance_rate"]),
            "basis_type": (
                self.basis.__class__.__name__
                if self.basis is not None
                else self.surrogate.__class__.__name__
            ),
            "dimension": int(self.dimension),
            "basis_size": int(len(self.history[-1]["coefficients"])),
        }
        summary_path = os.path.join(self.output_directory, "run_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        self._save_diagnostics_figure(
            os.path.join(self.output_directory, "adaptation_diagnostics.png")
        )
        self._save_adaptation_trajectories_figure(
            os.path.join(
                self.output_directory, "adaptation_sample_trajectories.png"
            )
        )

        self._logger.info("Saved adaptation artifacts in %s", self.output_directory)
    except Exception as e:
        self._logger.exception("Failed saving adaptation artifacts: %s", e)

def _save_diagnostics_figure(self, filepath):
    """
    Save adaptation diagnostics figure (evidence, R2, acceptance, MSE).
    """
    if len(self.history) == 0:
        return

    import matplotlib.pyplot as plt

    iterations = [step["iteration"] for step in self.history]
    log_evidences = [step["log_evidence"] for step in self.history]
    r2_scores = [step["r2"] for step in self.history]
    acc_rates = [step["acceptance_rate"] for step in self.history]
    mses = [step["mse"] for step in self.history]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), dpi=140)
    ax1, ax2, ax3, ax4 = axes.flatten()

    ax1.plot(iterations, log_evidences, marker="o")
    ax1.set_title("Log-evidence trajectory")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("log Z")

    ax2.plot(iterations, r2_scores, marker="s", color="#2ca02c")
    ax2.set_title("R2 trajectory")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("R2")

    ax3.plot(iterations, acc_rates, marker="^")
    ax3.set_title("Acceptance rate")
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel("Rate")

    ax4.plot(iterations, mses, marker="d", color="#d62728")
    ax4.set_title("MSE trajectory")
    ax4.set_xlabel("Iteration")
    ax4.set_ylabel("MSE")

    plt.tight_layout()
    plt.savefig(filepath, bbox_inches="tight")
    plt.close(fig)

def _save_adaptation_trajectories_figure(self, filepath):
    """
    Save adaptation sample trajectories across iterations.
    """
    if len(self.history) == 0:
        return

    import matplotlib.pyplot as plt

    sample_tensors = [
        np.asarray(step["samples"], dtype=float)
        for step in self.history
        if "samples" in step
    ]
    if len(sample_tensors) == 0:
        return

    min_samples = min(arr.shape[0] for arr in sample_tensors)
    dim = sample_tensors[0].shape[1]
    trajectories = np.stack([arr[:min_samples] for arr in sample_tensors], axis=0)
    n_iters = trajectories.shape[0]
    x = np.arange(n_iters)

    max_paths = min(30, min_samples)
    path_indices = np.linspace(0, min_samples - 1, num=max_paths, dtype=int)

    if dim > 12:
        variances = np.var(trajectories[-1], axis=0)
        plot_dims = np.sort(np.argsort(variances)[::-1][:10])
        self._logger.info(
            "High-dimensional trajectory plot (%d dims): displaying top 10 variance coordinates.",
            dim,
        )
    else:
        plot_dims = np.arange(dim)

    if len(plot_dims) == 1:
        d0 = int(plot_dims[0])
        fig, ax = plt.subplots(1, 1, figsize=(8, 4), dpi=140)
        for idx in path_indices:
            ax.plot(x, trajectories[:, idx, d0], alpha=0.25, linewidth=1.0)
        ax.plot(
            x,
            np.median(trajectories[:, :, d0], axis=1),
            color="black",
            linewidth=2.0,
            label="Median trajectory",
        )
        ax.set_title("Adaptation sample trajectories")
        ax.set_xlabel("Adaptation iteration")
        ax.set_ylabel(f"u[{d0}]")
        ax.set_ylim(0.0, 1.0)
        ax.legend(loc="best")
        plt.tight_layout()
        plt.savefig(filepath, bbox_inches="tight")
        plt.close(fig)
        return

    n_plot = len(plot_dims)
    fig, axes = plt.subplots(
        n_plot, 1, figsize=(9, 2.3 * n_plot), dpi=130, sharex=True
    )

    for ax, d in zip(axes, plot_dims):
        for idx in path_indices:
            ax.plot(x, trajectories[:, idx, d], alpha=0.22, linewidth=0.9)
        ax.plot(
            x,
            np.median(trajectories[:, :, d], axis=1),
            color="black",
            linewidth=1.8,
        )
        ax.set_ylabel(f"u[{d}]")
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Adaptation iteration")
    fig.suptitle("Adaptation sample trajectories", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.savefig(filepath, bbox_inches="tight")
    plt.close(fig)

def _maybe_save_production_artifacts(self, samples, target_values):
    """
    Persist production artifacts when output_directory is configured.
    """
    if self.output_directory is None:
        return

    try:
        os.makedirs(self.output_directory, exist_ok=True)

        samples_path = os.path.join(self.output_directory, "posterior_samples.dat")
        np.savetxt(samples_path, samples, fmt="%.16e")

        target_path = os.path.join(
            self.output_directory, "posterior_target_values.dat"
        )
        np.savetxt(target_path, target_values, fmt="%.16e")

        self._save_corner_plot(
            samples, os.path.join(self.output_directory, "corner_plot.png")
        )
        self._save_production_trajectory_figure(
            samples,
            os.path.join(self.output_directory, "production_sample_trajectory.png"),
        )

        self._logger.info("Saved production artifacts in %s", self.output_directory)
    except Exception as e:
        self._logger.exception("Failed saving production artifacts: %s", e)

def _save_production_trajectory_figure(self, samples, filepath):
    """
    Save production chain trajectory as coordinate traces over MCMC steps.
    """
    samples = np.asarray(samples, dtype=float)
    if samples.size == 0:
        return
    if samples.ndim == 1:
        samples = samples[:, np.newaxis]

    import matplotlib.pyplot as plt

    n_steps, dim = samples.shape
    x = np.arange(n_steps)

    if dim > 12:
        variances = np.var(samples, axis=0)
        plot_dims = np.sort(np.argsort(variances)[::-1][:10])
    else:
        plot_dims = np.arange(dim)

    if len(plot_dims) == 1:
        d0 = int(plot_dims[0])
        fig, ax = plt.subplots(1, 1, figsize=(8, 4), dpi=140)
        ax.plot(x, samples[:, d0], linewidth=1.2, color="#1f77b4")
        ax.set_title("Production sample trajectory")
        ax.set_xlabel("MCMC step")
        ax.set_ylabel(f"u[{d0}]")
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(filepath, bbox_inches="tight")
        plt.close(fig)
        return

    n_plot = len(plot_dims)
    fig, axes = plt.subplots(
        n_plot, 1, figsize=(9, 2.2 * n_plot), dpi=130, sharex=True
    )

    for ax, d in zip(axes, plot_dims):
        ax.plot(x, samples[:, d], linewidth=1.0)
        ax.set_ylabel(f"u[{d}]")
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("MCMC step")
    fig.suptitle("Production sample trajectory", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.savefig(filepath, bbox_inches="tight")
    plt.close(fig)

def _save_corner_plot(self, samples, filepath):
    """
    Save a corner-like plot from samples.
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim == 1:
        samples = samples[:, np.newaxis]

    import matplotlib.pyplot as plt

    dim = samples.shape[1]
    if dim > 12:
        variances = np.var(samples, axis=0)
        plot_dims = np.sort(np.argsort(variances)[::-1][:10])
        samples_plot = samples[:, plot_dims]
        labels = [f"u[{d}]" for d in plot_dims]
        self._logger.info(
            "High-dimensional corner plot (%d dims): displaying top 10 variance coordinates.",
            dim,
        )
    else:
        samples_plot = samples
        labels = [f"u[{d}]" for d in range(dim)]

    pdim = samples_plot.shape[1]
    if pdim == 1:
        fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=140)
        ax.hist(samples_plot[:, 0], bins=40, density=True, alpha=0.6)
        ax.set_title("Posterior marginal")
        ax.set_xlabel(labels[0])
        ax.set_ylabel("Density")
        plt.tight_layout()
        plt.savefig(filepath, bbox_inches="tight")
        plt.close(fig)
        return

    fig, axes = plt.subplots(pdim, pdim, figsize=(2.8 * pdim, 2.8 * pdim), dpi=120)
    for i in range(pdim):
        for j in range(pdim):
            ax = axes[i, j]
            if i == j:
                ax.hist(samples_plot[:, i], bins=30, density=True, alpha=0.6)
            elif i > j:
                ax.scatter(samples_plot[:, j], samples_plot[:, i], s=4, alpha=0.25)
            else:
                ax.axis("off")

            if i == pdim - 1 and j <= i:
                ax.set_xlabel(labels[j])
            if j == 0 and i >= j:
                ax.set_ylabel(labels[i])

    plt.tight_layout()
    plt.savefig(filepath, bbox_inches="tight")
    plt.close(fig)

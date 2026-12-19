import math
import warnings
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp
import multiprocessing
import os
import json
import logging
import pickle
from datetime import datetime, timezone
from contextlib import contextmanager, nullcontext
from .surrogate import BaseSurrogate, Surrogate
from .basis import FourierBasis, LegendreBasis, HaarBasis, WalshBasis
from .priors import Prior
from .proposal import Proposal, reflect_boundaries

from .parallel import (
    MPICommPool,
    _WORKER_STATE,
    _init_pool_worker,
    create_mp_pool,
    get_available_cpus,
    pool_map,
    resolve_pool_size,
)


def _target_evaluator_worker(args):
    """
    Worker function for parallel target evaluation.

    Parameters:
        args (tuple): (log_likelihood, prior, u)

    Returns:
        float: Mapped log-likelihood value.
    """
    log_likelihood, prior, u = args
    theta = prior.map_u_to_theta(u)
    return log_likelihood(theta)


def _target_batch_chunk_worker(args):
    """
    Chunked worker function for parallel batch target evaluation.
    Accepts either `u_chunk` (reading cached log_likelihood/prior from _WORKER_STATE)
    or `(log_likelihood, prior, u_chunk)`.
    """
    if isinstance(args, tuple) and len(args) == 3:
        log_likelihood, prior, u_chunk = args
    else:
        log_likelihood = _WORKER_STATE["log_likelihood"]
        prior = _WORKER_STATE["prior"]
        u_chunk = args
    theta_chunk = prior.map_u_to_theta(u_chunk)
    return [log_likelihood(theta) for theta in theta_chunk]


def _mcmc_adaptation_chunk_worker(args):
    """
    Chunked worker for adaptation MCMC steps: sends `(basis, alpha)` or a
    `surrogate_snapshot` once per worker chunk rather than once per chain,
    preserving exact per-chain seeds and serial-equivalent execution.
    """
    prior_arg, basis_arg, alpha_arg, log_likelihood_arg, chain_specs = args
    prior = prior_arg if prior_arg is not None else _WORKER_STATE["prior"]
    if basis_arg is not None:
        basis = basis_arg
        alpha = alpha_arg
    elif alpha_arg is None and _WORKER_STATE.get("surrogate_snapshot") is not None:
        basis = _WORKER_STATE["surrogate_snapshot"]
        alpha = None
    else:
        basis = _WORKER_STATE["basis"]
        alpha = alpha_arg if alpha_arg is not None else _WORKER_STATE["alpha"]
    log_likelihood = (
        log_likelihood_arg
        if log_likelihood_arg is not None
        else _WORKER_STATE["log_likelihood"]
    )
    results = []
    for spec in chain_specs:
        if len(spec) == 14:
            (
                chain_id,
                num_steps,
                burn_in,
                thinning,
                initial_state,
                method,
                proposal_std,
                hmc_steps,
                step_size,
                mass_diag,
                tune,
                seed,
                initial_target_value,
                beta,
            ) = spec
        else:
            (
                chain_id,
                num_steps,
                burn_in,
                thinning,
                initial_state,
                method,
                proposal_std,
                hmc_steps,
                step_size,
                mass_diag,
                tune,
                seed,
                initial_target_value,
            ) = spec
            beta = 1.0
        results.append(
            _mcmc_chain_worker(
                (
                    prior,
                    basis,
                    alpha,
                    log_likelihood,
                    chain_id,
                    num_steps,
                    burn_in,
                    thinning,
                    initial_state,
                    method,
                    proposal_std,
                    hmc_steps,
                    step_size,
                    mass_diag,
                    tune,
                    seed,
                    initial_target_value,
                    beta,
                )
            )
        )
    return results


def _indexed_mcmc_chain_worker(args):
    """Run an MCMC chain and return `(chain_id, result)` for unordered dispatch."""
    return args[4], _mcmc_chain_worker(args)


def _mcmc_chain_worker(args):
    """
    Worker function to run a single independent MCMC chain.
    """
    initial_target_value = None
    beta = 1.0
    if len(args) >= 18:
        (
            prior,
            basis,
            alpha,
            log_likelihood,
            chain_id,
            num_steps,
            burn_in,
            thinning,
            initial_state,
            method,
            proposal_std,
            hmc_steps,
            step_size,
            mass_diag,
            tune,
            seed,
            initial_target_value,
            beta,
        ) = args[:18]
        beta = float(beta)
    elif len(args) == 17:
        (
            prior,
            basis,
            alpha,
            log_likelihood,
            chain_id,
            num_steps,
            burn_in,
            thinning,
            initial_state,
            method,
            proposal_std,
            hmc_steps,
            step_size,
            mass_diag,
            tune,
            seed,
            initial_target_value,
        ) = args
    else:
        (
            prior,
            basis,
            alpha,
            log_likelihood,
            chain_id,
            num_steps,
            burn_in,
            thinning,
            initial_state,
            method,
            proposal_std,
            hmc_steps,
            step_size,
            mass_diag,
            tune,
            seed,
        ) = args

    # Resolve cached worker-state references when initialized by Sampler.parallel_pool
    if prior is None:
        prior = _WORKER_STATE["prior"]
    if log_likelihood is None:
        log_likelihood = _WORKER_STATE["log_likelihood"]
    if basis is None:
        if alpha is None and _WORKER_STATE.get("surrogate_snapshot") is not None:
            basis = _WORKER_STATE["surrogate_snapshot"]
        else:
            basis = _WORKER_STATE["basis"]
            if alpha is None:
                alpha = _WORKER_STATE["alpha"]

    # Ensure worker process flow snapshots run single-threaded
    if hasattr(basis, "_get_eval_flow"):
        basis._get_eval_flow(single_thread=True)

    # Use an isolated local RNG for each chain so global np.random state is untouched
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

    dim = len(mass_diag)
    u_curr = initial_state.copy()

    # Map u to physical space and evaluate target
    if initial_target_value is not None:
        y_curr = initial_target_value
    else:
        theta_curr = prior.map_u_to_theta(u_curr)
        y_curr = log_likelihood(theta_curr)

    # Freeze surrogate gradient function using snapshot basis/alpha or snapshot object
    if alpha is None and hasattr(basis, "gradient"):

        def _raw_surrogate_grad(u):
            return basis.gradient(u)

    elif hasattr(basis, "contract_gradient"):

        def _raw_surrogate_grad(u):
            return basis.contract_gradient(u, alpha)

    else:

        def _raw_surrogate_grad(u):
            grad_phi = basis.gradient(u)
            return np.dot(alpha, grad_phi)

    if beta != 1.0:

        def surrogate_grad(u):
            return beta * _raw_surrogate_grad(u)

    else:
        surrogate_grad = _raw_surrogate_grad

    method_lower = method.lower()
    target_accept = 0.50 if method_lower == "mala" else 0.65
    boundaries = getattr(prior, "boundaries", None)

    # Storage
    total_samples = num_steps
    samples = []
    target_values = []

    # We will run burn_in + total_samples * thinning total steps
    warmup_steps = burn_in
    production_steps = total_samples * thinning
    total_steps = warmup_steps + production_steps

    acceptances = 0
    window_acceptances = 0
    window_size = min(50, warmup_steps // 2) if warmup_steps >= 10 else 10

    for step in range(total_steps):
        is_warmup = step < warmup_steps
        step_mode = method_lower
        if method_lower == "hybrid_flow":
            step_mode = "imh" if float(rng.uniform(0.0, 1.0)) < 0.20 else "neutra_hmc"

        # Proposal
        if step_mode == "hmc":
            u_prop, K_curr, K_prop = Proposal.propose_hmc(
                u_curr,
                surrogate_grad,
                dim,
                mass_diag,
                hmc_steps,
                step_size,
                boundaries=boundaries,
                rng=rng,
            )
            theta_prop = prior.map_u_to_theta(u_prop)
            y_prop = log_likelihood(theta_prop)
            log_alpha_mh = beta * (y_prop - y_curr) - (K_prop - K_curr)

        elif step_mode == "mala":
            u_prop, log_q_prop_curr, log_q_curr_prop = Proposal.propose_mala(
                u_curr,
                surrogate_grad,
                dim,
                proposal_std,
                boundaries=boundaries,
                rng=rng,
            )
            if np.isneginf(log_q_curr_prop):
                y_prop = y_curr
                log_alpha_mh = -np.inf
            else:
                theta_prop = prior.map_u_to_theta(u_prop)
                y_prop = log_likelihood(theta_prop)
                log_alpha_mh = (
                    beta * (y_prop - y_curr) + log_q_curr_prop - log_q_prop_curr
                )

        elif step_mode == "imh":
            u_prop, lq_curr, lq_prop = Proposal.propose_imh(u_curr, basis, rng=rng)
            theta_prop = prior.map_u_to_theta(u_prop)
            y_prop = log_likelihood(theta_prop)
            log_alpha_mh = beta * (y_prop - y_curr) - (lq_prop - lq_curr)

        elif step_mode == "neutra_hmc":
            (
                u_prop,
                lq_curr,
                lq_prop,
                lp_base_curr,
                lp_base_prop,
                K_curr,
                K_prop,
                valid,
            ) = Proposal.propose_neutra_hmc(
                u_curr,
                basis,
                dim,
                mass_diag,
                hmc_steps,
                step_size,
                rng=rng,
            )
            if not valid:
                y_prop = y_curr
                log_alpha_mh = -np.inf
            else:
                theta_prop = prior.map_u_to_theta(u_prop)
                y_prop = log_likelihood(theta_prop)
                log_alpha_mh = (
                    beta * (y_prop - y_curr)
                    - (lq_prop - lq_curr)
                    + (lp_base_prop - lp_base_curr)
                    - (K_prop - K_curr)
                )
        else:
            raise ValueError(f"Unknown sampling method: {method}")

        # MH Correction
        accepted = False
        if np.log(rng.uniform(0.0, 1.0)) < log_alpha_mh:
            u_curr = u_prop
            y_curr = y_prop
            accepted = True
            if is_warmup:
                window_acceptances += 1
            else:
                acceptances += 1

        # Adaptive tuning during warmup (skip step size updates for pure IMH)
        if (
            is_warmup
            and tune
            and method_lower != "imh"
            and (step + 1) % window_size == 0
        ):
            window_accept = window_acceptances / window_size
            adjustment = np.exp(window_accept - target_accept)
            adjustment = np.clip(adjustment, 0.5, 2.0)
            if method_lower in ("hmc", "neutra_hmc", "hybrid_flow"):
                step_size = np.clip(step_size * adjustment, 1e-5, 0.5)
            elif method_lower == "mala":
                proposal_std = np.clip(proposal_std * adjustment, 1e-5, 0.5)
            window_acceptances = 0

        # Save production samples
        if not is_warmup:
            prod_step = step - warmup_steps
            if prod_step % thinning == 0:
                samples.append(u_curr.copy())
                target_values.append(y_curr)

    samples = np.array(samples)
    target_values = np.array(target_values)
    final_accept_rate = acceptances / production_steps if production_steps > 0 else 1.0

    return samples, target_values, final_accept_rate


class Sampler:
    """
    BASILAR (Bayesian-Aitchisonian Sampler and Integrator with Log-surrogate Adaptive Regression) for exact sampling from target log-likelihoods
    on [0, 1]^N using adaptive orthogonal basis surrogates.
    """

    def __init__(
        self,
        log_likelihood,
        basis=None,
        prior=None,
        lmbda=1e-6,
        output_directory=None,
        seed=None,
        surrogate=None,
        vectorized=False,
    ):
        """
        Initialize the Sampler.

        Parameters:
            log_likelihood (callable): The target log-likelihood function (evaluated in prior space).
            basis (OrthonormalBasis or BaseSurrogate, optional): Basis object (or a BaseSurrogate instance).
            prior (Prior, optional): A Prior object representing the joint prior.
            lmbda (float): Ridge regularization parameter for basis surrogate fitting.
            output_directory (str, optional): If provided, sampler artifacts and
                                              logs are saved in this folder.
            seed (int, optional): Random seed for reproducible adaptation, production
                                  sampling, and stochastic evidence estimation.
            surrogate (BaseSurrogate, optional): Pre-built surrogate (e.g. `FlowSurrogate`).
            vectorized (bool): If True, serial batch evaluations pass the full (M, N) array
                               `theta_batch` directly to `log_likelihood(theta_batch)` instead
                               of looping point-by-point. Single-point calls (e.g., MCMC workers)
                               still pass shape (N,), so vectorized callables should accept both.
        """
        if surrogate is None and isinstance(basis, BaseSurrogate):
            surrogate = basis
            basis = getattr(surrogate, "basis", None)

        if surrogate is None and basis is None:
            raise ValueError("Either `basis` or `surrogate` must be provided.")

        self.log_likelihood = log_likelihood
        self.lmbda = lmbda
        self.output_directory = output_directory
        self.seed = seed
        self.vectorized = bool(vectorized)
        self._rng = np.random.default_rng(seed) if seed is not None else None

        if surrogate is not None:
            if not isinstance(surrogate, BaseSurrogate):
                raise TypeError("surrogate must be an instance of BaseSurrogate.")
            self.surrogate = surrogate
            self.basis = getattr(surrogate, "basis", None)
            self.dimension = int(surrogate.dimension)
            if (
                seed is not None
                and hasattr(self.surrogate, "set_seed")
                and getattr(self.surrogate, "seed", None) is None
            ):
                self.surrogate.set_seed(seed)
        else:
            self.basis = basis
            self.surrogate = Surrogate(basis)
            self.dimension = int(basis.dimension)

        self.history = []
        self._logger = self._setup_logger()
        self.tuned_proposal_std = None
        self.tuned_step_size = None

        if prior is not None:
            if not isinstance(prior, Prior):
                raise TypeError("prior must be an instance of Prior")
            self.prior = prior
        else:
            self.prior = Prior(dim=self.dimension)

    def _resolve_sampling_method(self, method):
        """Resolve 'auto' sampling method and validate surrogate/boundary compatibility."""
        is_flow = bool(getattr(self.surrogate, "is_normalized_density", False))
        is_per = getattr(self.prior, "is_periodic", None)
        has_periodic = bool(is_per is not None and np.any(is_per))

        if method is None or str(method).lower() == "auto":
            if is_flow:
                return "hmc" if has_periodic else "hybrid_flow"
            return "hmc"

        method_lower = str(method).lower()
        if method_lower in ("imh", "neutra_hmc", "hybrid_flow") and not is_flow:
            raise ValueError(
                f"Sampling method '{method}' requires a normalized density surrogate (FlowSurrogate)."
            )
        if method_lower in ("neutra_hmc", "hybrid_flow") and has_periodic:
            raise ValueError(
                f"Sampling method '{method}' does not preserve periodic boundaries; "
                "use method='hmc', 'mala', or 'imh'."
            )
        if method_lower not in ("hmc", "mala", "imh", "neutra_hmc", "hybrid_flow"):
            raise ValueError(f"Unknown sampling method: {method}")
        return method_lower

    def _resolve_rng(self, seed=None):
        """Resolve an isolated NumPy Generator from explicit seed, Sampler.seed, or global np.random."""
        if seed is not None:
            return np.random.default_rng(seed)
        if self._rng is not None:
            return self._rng
        return np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))

    def _resolve_seed(self, seed=None):
        """Resolve an integer seed from explicit seed, Sampler.seed, or global np.random."""
        if seed is not None:
            return int(seed)
        if self._rng is not None:
            return int(self._rng.integers(0, 2**31 - 1))
        return int(np.random.randint(0, 2**31 - 1))

    @property
    def prior_transforms(self):
        """
        Backward-compatible getter for the list of prior transforms.
        """
        return self.prior.prior_transforms

    def _setup_logger(self):
        """
        Create a sampler-specific logger. File logging is enabled only if
        output_directory is provided.
        """
        logger_name = f"basis.sampler.{id(self)}"
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.INFO)
        logger.propagate = False

        if logger.handlers:
            return logger

        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(logging.WARNING)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S"
        )
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        if self.output_directory is not None:
            os.makedirs(self.output_directory, exist_ok=True)
            log_path = os.path.join(self.output_directory, "logger.log")
            file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

        return logger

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

    @contextmanager
    def parallel_pool(
        self, n_jobs=1, warmup=True, backend="multiprocessing", comm=None
    ):
        """
        Context manager creating a reusable parallel worker pool across
        `fit_surrogate`, `sample_production`, and `estimate_evidence`.

        Supports local `multiprocessing` (`forkserver` on Linux/Unix, `spawn` on
        Windows/macOS, with eager worker warmup and single-threaded BLAS) as
        well as optional SPMD `mpi4py` (`backend='mpi'`). Falls back gracefully
        to yielding `None` (serial execution) if `n_jobs <= 1` or if
        `log_likelihood` / `prior` cannot be pickled.
        """
        backend_lower = str(backend).lower()
        if backend_lower == "mpi":
            mpi_pool = MPICommPool(comm=comm)
            if mpi_pool.is_master():
                mpi_pool.bcast_state(
                    log_likelihood=self.log_likelihood,
                    prior=self.prior,
                )
            try:
                yield mpi_pool
            finally:
                if mpi_pool.is_master():
                    mpi_pool.close()
            return

        if backend_lower != "multiprocessing":
            raise ValueError(
                f"Unknown parallel backend '{backend}'. Choose 'multiprocessing' or 'mpi'."
            )

        if n_jobs == -1:
            n_jobs = get_available_cpus()
        if n_jobs is None or int(n_jobs) <= 1:
            yield None
            return

        n_procs = int(n_jobs)
        try:
            pool = create_mp_pool(
                n_procs,
                self.log_likelihood,
                self.prior,
                warmup=warmup,
            )
        except Exception as e:
            import sys

            print(
                f"Warning: Multiprocessing failed with error: {e}. "
                f"Falling back to serial evaluation.",
                file=sys.stderr,
            )
            self._logger.warning(
                "Multiprocessing failed while initializing pool (%s). Falling back to serial evaluation.",
                e,
            )
            yield None
            return

        try:
            yield pool
        finally:
            pool.close()
            pool.join()

    def _evaluate_target_batch(self, U_batch, n_jobs=1, pool=None):
        """
        Evaluate target log-likelihood for a batch of points in [0, 1]^N,
        parallelizing both prior inversion and likelihood evaluation.

        Parameters:
            U_batch (numpy.ndarray): Batch of points, shape (M, N).
            n_jobs (int): Number of parallel processes to use.
            pool (multiprocessing.Pool, optional): Pre-existing pool to use.

        Returns:
            numpy.ndarray: Target log-likelihood values of shape (M,).
        """
        U_batch = np.asarray(U_batch, dtype=float)
        M = len(U_batch)
        if M == 0:
            return np.empty(0, dtype=float)

        try:
            if pool is not None and M > 1:
                n_procs = resolve_pool_size(pool, n_jobs)
                n_chunks = min(M, max(1, int(n_procs)))
                chunks = np.array_split(U_batch, n_chunks, axis=0)
                if getattr(pool, "_basis_initialized", False):
                    chunk_args = chunks
                else:
                    chunk_args = [
                        (self.log_likelihood, self.prior, chunk) for chunk in chunks
                    ]
                chunk_results = pool_map(pool, _target_batch_chunk_worker, chunk_args)
                results = [val for sub in chunk_results for val in sub]
                return np.array(results, dtype=float)
            else:
                theta_batch = self.map_u_to_theta(U_batch)
                if self.vectorized:
                    vals = np.asarray(self.log_likelihood(theta_batch), dtype=float).ravel()
                    if len(vals) != M:
                        raise ValueError(
                            f"Vectorized log_likelihood returned {len(vals)} values for batch size {M}."
                        )
                    return vals
                return np.array(
                    [self.log_likelihood(theta) for theta in theta_batch],
                    dtype=float,
                )
        except Exception as e:
            import sys

            print(
                f"Warning: Multiprocessing failed with error: {e}. "
                f"Falling back to serial evaluation.",
                file=sys.stderr,
            )
            self._logger.warning(
                "Multiprocessing failed during target evaluation (%s). Falling back to serial evaluation.",
                e,
            )
            theta_batch = self.map_u_to_theta(U_batch)
            if self.vectorized:
                vals = np.asarray(self.log_likelihood(theta_batch), dtype=float).ravel()
                if len(vals) != M:
                    raise ValueError(
                        f"Vectorized log_likelihood returned {len(vals)} values for batch size {M}."
                    )
                return vals
            return np.array(
                [self.log_likelihood(theta) for theta in theta_batch], dtype=float
            )

    def _de_mc_step(self, U, y, beta, rng, n_jobs=1, pool=None):
        """
        Perform one Differential-Evolution MCMC (DE-MC) global mode-jumping step
        on the walker ensemble U in [0, 1]^N (Ter Braak, 2006).

        Uses symmetric cross-walker proposals alternating between stretch jumps
        (gamma = 2.38 / sqrt(2N)) and full mode swaps (gamma = 1.0), respecting
        reflective/periodic boundaries and exact (tempered) MH acceptance.
        """
        N, dim = U.shape
        if N < 3:
            return U.copy(), y.copy(), 1.0

        boundaries = getattr(self.prior, "boundaries", None)
        gamma_stretch = 2.38 / math.sqrt(2.0 * dim)
        U_prop = np.empty_like(U)
        for m in range(N):
            # Sample two distinct partner indices != m
            r1 = int(rng.integers(0, N - 1))
            if r1 >= m:
                r1 += 1
            r2 = int(rng.integers(0, N - 2))
            skip_a, skip_b = (m, r1) if m < r1 else (r1, m)
            if r2 >= skip_a:
                r2 += 1
            if r2 >= skip_b:
                r2 += 1
            gamma = 1.0 if float(rng.uniform(0.0, 1.0)) < 0.2 else gamma_stretch
            eps = rng.normal(0.0, 1e-4, size=dim)
            u_cand = U[m] + gamma * (U[r1] - U[r2]) + eps
            U_prop[m] = Proposal.apply_boundaries(u_cand, boundaries=boundaries)

        y_prop = self._evaluate_target_batch(U_prop, n_jobs=n_jobs, pool=pool)
        log_alpha = beta * (y_prop - y)
        acc_mask = np.log(rng.uniform(0.0, 1.0, size=N)) < log_alpha
        U_next = U.copy()
        y_next = y.copy()
        U_next[acc_mask] = U_prop[acc_mask]
        y_next[acc_mask] = y_prop[acc_mask]
        return U_next, y_next, float(np.mean(acc_mask))

    def assess_multimodality(self, samples=None, n_probe=512, barrier_points=17):
        """
        Estimate the level of multimodality of the frozen surrogate (with zero
        extra target evaluations) and calibrate a recommended DE-MC jump
        probability `recommended_de_prob` in [0.0, 0.35] for production sampling.

        Combines three scale-invariant signals:
          - Effective mode count K_eff = exp(-sum_k w_k log w_k)
          - Minimum inter-mode separation s_sep (Mahalanobis or normalized Euclidean)
          - Maximum surrogate barrier depth Delta L along straight segments between modes

        Returns:
            dict with keys: `is_multimodal`, `n_modes`, `k_eff`, `min_separation`,
            `barrier_depth`, `score`, `recommended_de_prob`, `modes`.
        """
        dim = self.dimension
        modes_u = []
        mode_log_w = []
        mode_scales = []

        # 1. Preferred: smooth surrogate multi-start Laplace modes (0 target evals)
        if hasattr(self.surrogate, "_build_laplace_mixture"):
            try:
                comps, _ = self.surrogate._build_laplace_mixture(n_probe=n_probe)
                for um, l_chol, _, _, log_zw in comps:
                    modes_u.append(np.asarray(um, dtype=float))
                    mode_log_w.append(float(log_zw))
                    cov_diag_sum = float(np.sum(l_chol * l_chol))
                    mode_scales.append(max(math.sqrt(max(cov_diag_sum, 1e-12)), 1e-3))
            except Exception:
                modes_u = []

        # 2. Fallback: greedy peak clustering on supplied or adaptation-pool samples
        if len(modes_u) == 0:
            if samples is None and len(self.history) > 0:
                samples = self.history[-1]["samples"]
            if samples is not None:
                u_arr = np.asarray(samples, dtype=float).reshape(-1, dim)
                if len(u_arr) > 0:
                    y_arr = np.asarray(self.surrogate.evaluate(u_arr), dtype=float).ravel()
                    order = np.argsort(y_arr)[::-1]
                    merge_r = 0.12 * math.sqrt(dim)
                    counts = []
                    for idx in order:
                        cand = u_arr[idx]
                        matched = False
                        for k_i, um in enumerate(modes_u):
                            if float(np.linalg.norm(cand - um)) <= merge_r:
                                counts[k_i] += 1
                                matched = True
                                break
                        if not matched:
                            modes_u.append(cand.copy())
                            counts.append(1)
                        if len(modes_u) >= 6:
                            break
                    total_c = float(sum(counts))
                    mode_log_w = [math.log(max(c, 1) / total_c) for c in counts]
                    mode_scales = [0.05 * math.sqrt(dim)] * len(modes_u)

        n_modes = len(modes_u)
        if n_modes <= 1:
            return {
                "is_multimodal": False,
                "n_modes": int(n_modes),
                "k_eff": 1.0,
                "min_separation": 0.0,
                "barrier_depth": 0.0,
                "score": 0.0,
                "recommended_de_prob": 0.0,
                "modes": [u.tolist() for u in modes_u],
            }

        # Effective mode count K_eff from normalized mode masses
        lw = np.asarray(mode_log_w, dtype=float)
        lw_norm = lw - float(np.max(lw))
        w = np.exp(lw_norm)
        w /= np.sum(w)
        entropy = -float(np.sum(w * np.log(np.maximum(w, 1e-15))))
        k_eff = float(math.exp(entropy))

        # Pairwise separation & surrogate barrier depth (zero target evaluations)
        ts = np.linspace(0.0, 1.0, max(5, int(barrier_points)))[1:-1]
        mode_vals = np.asarray(
            [float(self.surrogate.evaluate(u)) for u in modes_u], dtype=float
        )
        min_sep = float("inf")
        max_barrier = 0.0
        for i in range(n_modes):
            for j in range(i + 1, n_modes):
                dist = float(np.linalg.norm(modes_u[i] - modes_u[j]))
                scale_ij = math.sqrt(
                    0.5 * (mode_scales[i] ** 2 + mode_scales[j] ** 2)
                )
                min_sep = min(min_sep, dist / max(scale_ij, 1e-6))
                seg = (
                    (1.0 - ts[:, np.newaxis]) * modes_u[i][np.newaxis, :]
                    + ts[:, np.newaxis] * modes_u[j][np.newaxis, :]
                )
                seg_vals = np.asarray(self.surrogate.evaluate(seg), dtype=float).ravel()
                valley = float(np.min(seg_vals))
                barrier_ij = max(0.0, min(mode_vals[i], mode_vals[j]) - valley)
                max_barrier = max(max_barrier, barrier_ij)

        if not math.isfinite(min_sep):
            min_sep = 0.0

        f_k = max(0.0, 1.0 - 1.0 / max(k_eff, 1.0))
        f_b = max_barrier / (max_barrier + 6.0) if max_barrier > 0.0 else 0.0
        score = float(np.clip(f_k * f_b, 0.0, 1.0))
        is_multi = bool(n_modes >= 2 and max_barrier >= 1.5)
        rec_p_de = (
            float(np.clip(0.10 + 0.30 * score, 0.10, 0.35)) if is_multi else 0.0
        )

        return {
            "is_multimodal": is_multi,
            "n_modes": int(n_modes),
            "k_eff": k_eff,
            "min_separation": float(min_sep),
            "barrier_depth": float(max_barrier),
            "score": score,
            "recommended_de_prob": rec_p_de,
            "modes": [u.tolist() for u in modes_u],
        }

    def _run_production_ensemble_demc(
        self,
        initial_states,
        method,
        proposal_std,
        hmc_steps,
        step_size,
        mass_diag,
        num_steps,
        burn_in,
        thinning,
        tune,
        de_jump_prob,
        n_jobs,
        rng,
        pool=None,
    ):
        """
        Lock-step production ensemble mixing local exact MH steps with
        cross-chain DE-MC global mode jumps at fixed probability `de_jump_prob`.
        Preserves the exact target posterior strictly because the surrogate and
        `de_jump_prob` are frozen before step 0.
        """
        n_chains = len(initial_states)
        dim = self.dimension
        is_flow = bool(getattr(self.surrogate, "is_normalized_density", False))
        snap_arg = self.surrogate.get_snapshot() if is_flow else self.surrogate.basis
        alpha_arg = None if is_flow else self.surrogate.alpha
        boundaries = getattr(self.prior, "boundaries", None)

        U_ens = np.asarray(initial_states, dtype=float).copy()
        y_ens = self._evaluate_target_batch(U_ens, n_jobs=n_jobs, pool=pool)

        target_accept = 0.50 if method == "mala" else 0.65
        step_sizes = np.full(n_chains, float(step_size), dtype=float)
        prop_stds = np.full(n_chains, float(proposal_std), dtype=float)
        win_accs = np.zeros(n_chains, dtype=float)
        win_counts = np.zeros(n_chains, dtype=int)
        window_size = min(50, burn_in // 2) if burn_in >= 10 else 10

        total_steps = burn_in + num_steps * thinning
        all_samples = np.empty((n_chains, num_steps, dim), dtype=float)
        all_y = np.empty((n_chains, num_steps), dtype=float)
        prod_accepts = 0.0
        prod_steps = num_steps * thinning
        n_de_steps = 0

        for step in range(total_steps):
            is_warmup = step < burn_in
            do_de = float(rng.uniform(0.0, 1.0)) < de_jump_prob

            if do_de:
                U_ens, y_ens, acc_rate = self._de_mc_step(
                    U_ens, y_ens, beta=1.0, rng=rng, n_jobs=n_jobs, pool=pool
                )
                n_de_steps += 1
                if not is_warmup:
                    prod_accepts += acc_rate * n_chains
            else:
                seeds = rng.integers(0, 2**31 - 1, size=n_chains).tolist()
                acc_vec = np.zeros(n_chains, dtype=float)
                if pool is not None and n_chains > 1:
                    n_procs = resolve_pool_size(pool, n_jobs)
                    n_chunks = min(n_chains, max(1, int(n_procs)))
                    is_init = getattr(pool, "_basis_initialized", False)
                    p_arg = None if is_init else self.prior
                    l_arg = None if is_init else self.log_likelihood
                    b_arg, a_arg = (
                        (None, None)
                        if isinstance(pool, MPICommPool)
                        else (snap_arg, alpha_arg)
                    )
                    if isinstance(pool, MPICommPool):
                        if is_flow:
                            pool.bcast_state(surrogate_snapshot=snap_arg)
                        else:
                            pool.bcast_state(
                                basis=self.surrogate.basis,
                                alpha=self.surrogate.alpha,
                            )
                    specs = [
                        (
                            c,
                            1,
                            0,
                            1,
                            U_ens[c],
                            method,
                            float(prop_stds[c]),
                            hmc_steps,
                            float(step_sizes[c]),
                            mass_diag,
                            False,
                            seeds[c],
                            float(y_ens[c]),
                            1.0,
                        )
                        for c in range(n_chains)
                    ]
                    chunk_bounds = np.array_split(np.arange(n_chains), n_chunks)
                    chunk_args = [
                        (p_arg, b_arg, a_arg, l_arg, [specs[i] for i in cb])
                        for cb in chunk_bounds
                    ]
                    chunk_results = pool_map(
                        pool, _mcmc_adaptation_chunk_worker, chunk_args
                    )
                    worker_results = [it for sub in chunk_results for it in sub]
                    for c, (s_c, y_c, r_c) in enumerate(worker_results):
                        U_ens[c] = s_c[-1]
                        y_ens[c] = y_c[-1]
                        acc_vec[c] = float(r_c)
                else:
                    for c in range(n_chains):
                        s_c, y_c, r_c = _mcmc_chain_worker(
                            (
                                self.prior,
                                snap_arg,
                                alpha_arg,
                                self.log_likelihood,
                                c,
                                1,
                                0,
                                1,
                                U_ens[c],
                                method,
                                float(prop_stds[c]),
                                hmc_steps,
                                float(step_sizes[c]),
                                mass_diag,
                                False,
                                seeds[c],
                                float(y_ens[c]),
                                1.0,
                            )
                        )
                        U_ens[c] = s_c[-1]
                        y_ens[c] = y_c[-1]
                        acc_vec[c] = float(r_c)

                if is_warmup and tune and method != "imh":
                    win_accs += acc_vec
                    win_counts += 1
                    for c in range(n_chains):
                        if win_counts[c] >= window_size:
                            w_acc = win_accs[c] / win_counts[c]
                            adj = float(np.clip(math.exp(w_acc - target_accept), 0.5, 2.0))
                            if method in ("hmc", "neutra_hmc", "hybrid_flow"):
                                step_sizes[c] = float(np.clip(step_sizes[c] * adj, 1e-5, 0.5))
                            elif method == "mala":
                                prop_stds[c] = float(np.clip(prop_stds[c] * adj, 1e-5, 0.5))
                            win_accs[c] = 0.0
                            win_counts[c] = 0
                if not is_warmup:
                    prod_accepts += float(np.sum(acc_vec))

            if not is_warmup:
                p_step = step - burn_in
                if p_step % thinning == 0:
                    idx_out = p_step // thinning
                    all_samples[:, idx_out, :] = U_ens
                    all_y[:, idx_out] = y_ens

        mean_rate = (
            prod_accepts / float(n_chains * prod_steps) if prod_steps > 0 else 1.0
        )
        self._logger.info(
            "Production ensemble DE-MC completed (%d/%d DE-MC steps). Mean acceptance: %.4f",
            n_de_steps,
            total_steps,
            mean_rate,
        )
        return all_samples, all_y, mean_rate

    def map_u_to_theta(self, u):
        """
        Map uniform coordinates u in [0, 1]^N to real/prior space theta.

        Parameters:
            u (numpy.ndarray): Array of shape (M, N) or (N,).

        Returns:
            numpy.ndarray: Mapped coordinates in prior space.
        """
        return self.prior.map_u_to_theta(u)

    def evaluate_target(self, u):
        """
        Map u to prior space and evaluate the target log-likelihood.

        Parameters:
            u (numpy.ndarray): Uniform coordinate of shape (N,).

        Returns:
            float: Log-likelihood value in the physical prior space.
        """
        theta = self.map_u_to_theta(u)
        return self.log_likelihood(theta)

    def _prune_uniform_pool(
        self,
        U_init,
        y_init,
        U_mcmc,
        max_size,
        strategy="hybrid",
        leverage_fraction=0.75,
        pool=None,
    ):
        """
        Bound the uniform anchor pool (U_init, y_init) to at most `max_size` points.

        Strategies:
            - 'unbounded': Keep all points without pruning.
            - 'fifo': Sliding window retaining the most recent `max_size` uniform points.
            - 'leverage': D-optimal combined-pool ridge leverage selection, keeping the
              `max_size` points with highest h_m = Phi_m^T (Phi_comb^T Phi_comb + lambda G)^{-1} Phi_m.
            - 'hybrid': Stratified informative selection reserving `leverage_fraction` of
              `max_size` for top combined-pool leverage points (global Gram conditioning)
              and the remaining slots for highest surrogate residuals |y_m - L_tilde(u_m)|.
        """
        M = len(U_init)
        if strategy == "unbounded" or M <= max_size:
            return U_init, y_init

        if strategy == "fifo":
            return U_init[-max_size:], y_init[-max_size:]

        use_basis_leverage = (
            hasattr(self.surrogate, "basis")
            and self.surrogate.basis is not None
            and not getattr(self.surrogate, "is_normalized_density", False)
        )

        if use_basis_leverage:
            Phi_u = self.surrogate.basis.evaluate(U_init, pool=pool)
            Phi_m = self.surrogate.basis.evaluate(U_mcmc, pool=pool)
            G = self.surrogate.basis.get_gram_matrix()

            A = np.matmul(Phi_u.T, Phi_u) + np.matmul(Phi_m.T, Phi_m) + self.lmbda * G
            try:
                c, lower = cho_factor(A, lower=True, check_finite=False)
                X = cho_solve((c, lower), Phi_u.T, check_finite=False)
            except np.linalg.LinAlgError:
                try:
                    X = np.linalg.solve(A, Phi_u.T)
                except np.linalg.LinAlgError:
                    X = np.matmul(np.linalg.pinv(A), Phi_u.T)

            h = np.sum(Phi_u * X.T, axis=1)
        else:
            # Maximin squared distance to MCMC walkers keeps uniform coverage outside modes
            h = np.empty(M, dtype=float)
            chunk_sz = max(1, min(M, 2_000_000 // max(1, len(U_mcmc))))
            for start in range(0, M, chunk_sz):
                end = min(M, start + chunk_sz)
                diff = U_init[start:end, np.newaxis, :] - U_mcmc[np.newaxis, :, :]
                h[start:end] = np.min(np.sum(diff * diff, axis=2), axis=1)

        if strategy == "leverage":
            idx = np.argpartition(h, -max_size)[-max_size:]
            return U_init[idx], y_init[idx]

        # strategy == "hybrid"
        n_lev = int(round(leverage_fraction * max_size))
        n_lev = min(max(n_lev, 0), max_size)
        n_res = max_size - n_lev

        if n_lev == max_size:
            idx = np.argpartition(h, -max_size)[-max_size:]
            return U_init[idx], y_init[idx]

        if n_lev == 0:
            pred_u = (
                np.matmul(Phi_u, self.surrogate.alpha)
                if use_basis_leverage
                else self.surrogate.evaluate(U_init, pool=pool)
            )
            res = np.abs(y_init - pred_u)
            idx = np.argpartition(res, -max_size)[-max_size:]
            return U_init[idx], y_init[idx]

        lev_idx = np.argpartition(h, -n_lev)[-n_lev:]
        mask = np.ones(M, dtype=bool)
        mask[lev_idx] = False
        rem_idx = np.where(mask)[0]

        pred_rem = (
            np.matmul(Phi_u[rem_idx], self.surrogate.alpha)
            if use_basis_leverage
            else self.surrogate.evaluate(U_init[rem_idx], pool=pool)
        )
        res_rem = np.abs(y_init[rem_idx] - pred_rem)
        top_res_local = np.argpartition(res_rem, -n_res)[-n_res:]
        idx = np.concatenate([lev_idx, rem_idx[top_res_local]])
        return U_init[idx], y_init[idx]

    def fit_surrogate(
        self,
        num_samples,
        max_iters=100,
        method="auto",
        proposal_std=0.02,
        hmc_steps=10,
        step_size=0.01,
        mass_diag=None,
        tau_Z=1e-3,
        tau_alpha=1e-3,
        tau_R2=0.95,
        patience_window=5,
        expansion_patience=5,
        n_jobs=1,
        resample_uniform=True,
        resample_fraction=0.05,
        max_uniform_samples=None,
        uniform_pool_strategy="hybrid",
        leverage_fraction=0.75,
        seed=None,
        fit_method="ridge",
        lmbda_l1=None,
        lasso_selection="loo",
        prune_basis=False,
        prune_tol=1e-8,
        expansion_strategy="auto",
        expansion_max_add=20,
        expansion_max_interaction=2,
        max_basis_degree=None,
        adapt_subspace=False,
        subspace_method="auto",
        subspace_update_interval=5,
        adapt_mcmc_steps=None,
        initial_beta=1.0,
        tempering_iters=0,
        de_jump_prob=0.0,
        pool=None,
    ):
        """
        Run the BASILAR (Bayesian-Aitchisonian Sampler and Integrator with Log-surrogate Adaptive Regression) algorithm with dynamic adaptation.

        Parameters:
            num_samples (int): Number of points in the sample pool (N).
            max_iters (int): Maximum number of adaptation iterations.
            method (str): 'hmc' or 'mala'.
            proposal_std (float): Standard deviation of proposal noise / MALA step size.
            hmc_steps (int): Number of leapfrog steps for HMC.
            step_size (float): Leapfrog step size for HMC.
            mass_diag (numpy.ndarray, optional): Mass matrix diagonal elements for preconditioned HMC.
            tau_Z (float): Relative log-evidence convergence tolerance.
            tau_alpha (float): Relative coefficients convergence tolerance.
            tau_R2 (float): Minimum R2 score tolerance for surrogate fit.
            patience_window (int): Patience window size W for convergence.
            expansion_patience (int): Number of low R2 steps before expanding the basis.
            n_jobs (int): Number of parallel processes to use.
            resample_uniform (bool): Whether to draw fresh uniform samples at each iteration to regularize the surrogate.
            resample_fraction (float): Fraction of the sample pool to resample uniformly at each iteration.
            max_uniform_samples (int, optional): Maximum size of the retained uniform anchor pool.
                                                 Defaults to `num_samples` when None. Ignored when
                                                 `uniform_pool_strategy='unbounded'`.
            uniform_pool_strategy (str): Strategy to bound the uniform pool when `resample_uniform=True`:
                                         'hybrid' (default, combined-pool leverage + residual),
                                         'leverage' (pure D-optimal ridge leverage),
                                         'fifo' (sliding window of most recent draws), or
                                         'unbounded' (legacy unbounded accumulation).
            leverage_fraction (float): Fraction of `max_uniform_samples` allocated to top leverage
                                       points when `uniform_pool_strategy='hybrid'` (in [0, 1]).
        Returns:
            list: List of histories for each iteration.
        """
        N = num_samples
        dim = self.dimension
        method = self._resolve_sampling_method(method)
        is_flow = bool(getattr(self.surrogate, "is_normalized_density", False))
        if adapt_mcmc_steps is None:
            n_adapt_steps = 3 if (is_flow and dim >= 8) else 1
        else:
            n_adapt_steps = max(1, int(adapt_mcmc_steps))

        valid_strategies = ("hybrid", "leverage", "fifo", "unbounded")
        strategy_lower = str(uniform_pool_strategy).lower()
        if strategy_lower not in valid_strategies:
            raise ValueError(
                f"Unknown uniform_pool_strategy '{uniform_pool_strategy}'. "
                f"Choose from {valid_strategies}."
            )
        if not (0.0 <= float(leverage_fraction) <= 1.0):
            raise ValueError("leverage_fraction must be between 0.0 and 1.0.")
        if max_uniform_samples is None:
            max_uniform_cap = N
        else:
            max_uniform_cap = int(max_uniform_samples)
            if max_uniform_cap < 1:
                raise ValueError("max_uniform_samples must be at least 1.")

        valid_fit_methods = ("ridge", "lasso", "elastic_net")
        fit_method_lower = str(fit_method).lower()
        if fit_method_lower not in valid_fit_methods:
            raise ValueError(
                f"Unknown fit_method '{fit_method}'. Choose from {valid_fit_methods}."
            )

        valid_exp_strategies = ("auto", "degree", "adaptive", "anisotropic_hc")
        exp_strategy_lower = str(expansion_strategy).lower()
        if exp_strategy_lower not in valid_exp_strategies:
            raise ValueError(
                f"Unknown expansion_strategy '{expansion_strategy}'. Choose from {valid_exp_strategies}."
            )

        initial_beta = float(initial_beta)
        if not (0.0 < initial_beta <= 1.0):
            raise ValueError("initial_beta must be in (0.0, 1.0].")
        tempering_iters = int(tempering_iters)
        if tempering_iters < 0:
            raise ValueError("tempering_iters must be >= 0.")
        de_jump_prob = float(de_jump_prob)
        if not (0.0 <= de_jump_prob <= 1.0):
            raise ValueError("de_jump_prob must be in [0.0, 1.0].")

        # Reset history for a fresh adaptation run
        self.history = []

        # Initialize proposal tuning trackers with user input
        self.tuned_proposal_std = proposal_std
        self.tuned_step_size = step_size

        if mass_diag is None:
            mass_diag = np.ones(dim)
        else:
            mass_diag = np.asarray(mass_diag, dtype=float)

        rng = self._resolve_rng(seed)

        if n_jobs == -1:
            n_jobs = get_available_cpus()

        if pool is not None:
            pool_context = nullcontext(pool)
        elif n_jobs > 1:
            pool_context = self.parallel_pool(n_jobs)
        else:
            pool_context = nullcontext(None)

        with pool_context as pool:
            # --- Phase 1: Initialization (k=0) ---
            # Generate N points uniformly distributed in [0, 1]^dim
            U = rng.uniform(0.0, 1.0, size=(N, dim))

            # Evaluate target log-likelihood mapped to prior space (potentially in parallel)
            y = self._evaluate_target_batch(U, n_jobs=n_jobs, pool=pool)

            # Keep the initial uniform pool fixed for coefficient estimation if resampling is disabled.
            # These N uniform points provide unbiased coverage of [0,1]^N,
            # ensuring the Gram matrix stays well-conditioned regardless of
            # how the MCMC samples evolve.
            U_init = U.copy()
            y_init = y.copy()

            # Compute initial surrogate fit on uniform points
            self.surrogate.fit_initial(U, y, pool=pool)
            alpha = np.asarray(self.surrogate.alpha, dtype=float)

            # Save initial history
            y_pred_0 = self.surrogate.evaluate(U, pool=pool)
            mse = float(np.mean((y - y_pred_0) ** 2))
            denom_0 = float(np.sum((y - np.mean(y)) ** 2))
            if denom_0 == 0.0:
                r2_0 = 1.0 if mse == 0.0 else 0.0
            else:
                r2_0 = float(1.0 - np.sum((y - y_pred_0) ** 2) / denom_0)
            log_Z = self.surrogate.compute_log_evidence()

            self.history.append(
                {
                    "iteration": 0,
                    "samples": U.copy(),
                    "target_values": y.copy(),
                    "coefficients": alpha.copy(),
                    "log_evidence": log_Z,
                    "mse": mse,
                    "r2": r2_0,
                    "acceptance_rate": 1.0,
                    "uniform_pool_size": int(len(U_init)),
                    "basis_size": int(self.surrogate.J),
                    "nnz_coefficients": int(np.sum(np.abs(alpha) > 1e-10)),
                    "beta": float(initial_beta if (tempering_iters > 0 and initial_beta < 1.0) else 1.0),
                }
            )
            prev_multi_indices = (
                self.surrogate.basis.multi_indices.copy()
                if getattr(self.surrogate, "basis", None) is not None
                and hasattr(self.surrogate.basis, "multi_indices")
                else None
            )

            patience_counter = 0
            iterations_since_expansion = 0
            self._logger.info(
                "Starting adaptation: num_samples=%d, max_iters=%d, method=%s, n_jobs=%d",
                N,
                max_iters,
                method,
                n_jobs,
            )

            # --- Phase 2: Dynamic Adaptation Loop ---
            k = 1
            while True:
                if k > max_iters:
                    print(f"Max iterations {max_iters} reached without convergence.")
                    break

                # Generate independent reproducible seeds for each chain regardless of n_jobs
                seeds = rng.integers(0, 2**31 - 1, size=N).tolist()

                # Geometric inverse-temperature ramp for optional annealed exploration
                is_tempered = (
                    tempering_iters > 0
                    and k <= tempering_iters
                    and initial_beta < 1.0
                )
                if is_tempered:
                    beta_k = float(
                        initial_beta ** (1.0 - float(k - 1) / float(tempering_iters))
                    )
                else:
                    beta_k = 1.0

                did_de_jump = (
                    de_jump_prob > 0.0
                    and N >= 3
                    and float(rng.uniform(0.0, 1.0)) < de_jump_prob
                )

                # Evolve chains by 1 step (DE-MC global jump or chunked HMC/MALA/Flow step)
                use_pool = (not did_de_jump) and (pool is not None and N > 1)
                if did_de_jump:
                    U, y, de_acc = self._de_mc_step(
                        U, y, beta_k, rng, n_jobs=n_jobs, pool=pool
                    )
                    acceptances = de_acc * float(N)
                elif use_pool:
                    try:
                        n_procs = resolve_pool_size(pool, n_jobs)
                        n_chunks = min(N, max(1, int(n_procs)))
                        is_init = getattr(pool, "_basis_initialized", False)
                        p_arg = None if is_init else self.prior
                        l_arg = None if is_init else self.log_likelihood
                        if is_flow:
                            snap = self.surrogate.get_snapshot()
                            if isinstance(pool, MPICommPool):
                                pool.bcast_state(surrogate_snapshot=snap)
                                b_arg = None
                                a_arg = None
                            else:
                                b_arg = snap
                                a_arg = None
                        elif isinstance(pool, MPICommPool):
                            pool.bcast_state(
                                basis=self.surrogate.basis,
                                alpha=self.surrogate.alpha,
                            )
                            b_arg = None
                            a_arg = None
                        else:
                            b_arg = self.surrogate.basis
                            a_arg = self.surrogate.alpha
                        specs = [
                            (
                                m,
                                n_adapt_steps,
                                0,
                                1,
                                U[m],
                                method,
                                proposal_std,
                                hmc_steps,
                                step_size,
                                mass_diag,
                                False,
                                seeds[m],
                                y[m],
                                beta_k,
                            )
                            for m in range(N)
                        ]
                        chunk_bounds = np.array_split(np.arange(N), n_chunks)
                        chunk_args = [
                            (
                                p_arg,
                                b_arg,
                                a_arg,
                                l_arg,
                                [specs[idx] for idx in cb],
                            )
                            for cb in chunk_bounds
                        ]
                        chunk_results = pool_map(
                            pool, _mcmc_adaptation_chunk_worker, chunk_args
                        )
                        worker_results = [item for sub in chunk_results for item in sub]
                    except Exception as e:
                        self._logger.warning(
                            "Multiprocessing failed during adaptation step (%s). Falling back to serial.",
                            e,
                        )
                        use_pool = False

                if did_de_jump:
                    pass
                elif use_pool:
                    U_next = np.zeros_like(U)
                    y_next = np.zeros_like(y)
                    acceptances = 0

                    for m in range(N):
                        samples_m, y_vals_m, accept_rate_m = worker_results[m]
                        U_next[m] = samples_m[-1]
                        y_next[m] = y_vals_m[-1]
                        acceptances += float(accept_rate_m)

                    U = U_next
                    y = y_next
                elif is_flow and method in ("hmc", "neutra_hmc", "imh", "hybrid_flow"):
                    # Batched serial walker evolution eliminates per-walker PyTorch call overhead
                    snap = self.surrogate.get_snapshot()
                    batch_seed = int(rng.integers(0, 2**31 - 1))
                    batch_rng = np.random.default_rng(batch_seed)
                    boundaries = getattr(self.prior, "boundaries", None)

                    total_acceptances = 0
                    for _adapt_step in range(n_adapt_steps):
                        U_next = U.copy()
                        y_next = y.copy()
                        step_acc = 0

                        if method == "hmc":
                            _flow_grad = (
                                (lambda u_in: beta_k * snap.gradient(u_in))
                                if beta_k != 1.0
                                else snap.gradient
                            )
                            U_prop, K_curr, K_prop = Proposal.propose_hmc_batched(
                                U,
                                _flow_grad,
                                dim,
                                mass_diag,
                                hmc_steps,
                                step_size,
                                boundaries=boundaries,
                                rng=batch_rng,
                            )
                            y_prop = self._evaluate_target_batch(
                                U_prop, n_jobs=1, pool=None
                            )
                            log_alpha_mh = beta_k * (y_prop - y) - (K_prop - K_curr)
                            acc_mask = (
                                np.log(batch_rng.uniform(0.0, 1.0, size=N))
                                < log_alpha_mh
                            )
                        elif method == "imh":
                            U_prop, Lq_curr, Lq_prop = Proposal.propose_imh_batched(
                                U, snap, rng=batch_rng
                            )
                            y_prop = self._evaluate_target_batch(
                                U_prop, n_jobs=1, pool=None
                            )
                            log_alpha_mh = beta_k * (y_prop - y) - (Lq_prop - Lq_curr)
                            acc_mask = (
                                np.log(batch_rng.uniform(0.0, 1.0, size=N))
                                < log_alpha_mh
                            )
                        elif method == "neutra_hmc":
                            (
                                U_prop,
                                Lq_curr,
                                Lq_prop,
                                Lp_base_curr,
                                Lp_base_prop,
                                K_curr,
                                K_prop,
                                valid,
                            ) = Proposal.propose_neutra_hmc_batched(
                                U,
                                snap,
                                dim,
                                mass_diag,
                                hmc_steps,
                                step_size,
                                rng=batch_rng,
                            )
                            y_prop = y.copy()
                            if np.any(valid):
                                y_prop[valid] = self._evaluate_target_batch(
                                    U_prop[valid], n_jobs=1, pool=None
                                )
                            log_alpha_mh = np.full(N, -np.inf, dtype=float)
                            log_alpha_mh[valid] = (
                                beta_k * (y_prop[valid] - y[valid])
                                - (Lq_prop[valid] - Lq_curr[valid])
                                + (Lp_base_prop[valid] - Lp_base_curr[valid])
                                - (K_prop[valid] - K_curr[valid])
                            )
                            acc_mask = (
                                np.log(batch_rng.uniform(0.0, 1.0, size=N))
                                < log_alpha_mh
                            )
                        else:
                            # hybrid_flow: 20% batched IMH + 80% batched NeuTra HMC
                            do_imh = batch_rng.uniform(0.0, 1.0, size=N) < 0.20
                            U_prop = U.copy()
                            y_prop = y.copy()
                            log_alpha_mh = np.full(N, -np.inf, dtype=float)
                            if np.any(do_imh):
                                u_i, lqc_i, lqp_i = Proposal.propose_imh_batched(
                                    U[do_imh], snap, rng=batch_rng
                                )
                                y_i = self._evaluate_target_batch(
                                    u_i, n_jobs=1, pool=None
                                )
                                U_prop[do_imh] = u_i
                                y_prop[do_imh] = y_i
                                log_alpha_mh[do_imh] = beta_k * (y_i - y[do_imh]) - (
                                    lqp_i - lqc_i
                                )
                            do_hmc = ~do_imh
                            if np.any(do_hmc):
                                (
                                    u_h,
                                    lqc_h,
                                    lqp_h,
                                    lbc_h,
                                    lbp_h,
                                    kc_h,
                                    kp_h,
                                    val_h,
                                ) = Proposal.propose_neutra_hmc_batched(
                                    U[do_hmc],
                                    snap,
                                    dim,
                                    mass_diag,
                                    hmc_steps,
                                    step_size,
                                    rng=batch_rng,
                                )
                                hmc_idx = np.flatnonzero(do_hmc)
                                val_idx = hmc_idx[val_h]
                                if len(val_idx) > 0:
                                    y_h = self._evaluate_target_batch(
                                        u_h[val_h], n_jobs=1, pool=None
                                    )
                                    U_prop[val_idx] = u_h[val_h]
                                    y_prop[val_idx] = y_h
                                    log_alpha_mh[val_idx] = (
                                        beta_k * (y_h - y[val_idx])
                                        - (lqp_h[val_h] - lqc_h[val_h])
                                        + (lbp_h[val_h] - lbc_h[val_h])
                                        - (kp_h[val_h] - kc_h[val_h])
                                    )
                            acc_mask = (
                                np.log(batch_rng.uniform(0.0, 1.0, size=N))
                                < log_alpha_mh
                            )

                        U_next[acc_mask] = U_prop[acc_mask]
                        y_next[acc_mask] = y_prop[acc_mask]
                        step_acc = int(np.sum(acc_mask))
                        total_acceptances += step_acc
                        U = U_next
                        y = y_next

                    acceptances = total_acceptances / float(n_adapt_steps)
                else:
                    # Prepare arguments for serial MCMC execution
                    snap_arg = (
                        self.surrogate.get_snapshot()
                        if is_flow
                        else self.surrogate.basis
                    )
                    alpha_arg = None if is_flow else self.surrogate.alpha
                    args_list = [
                        (
                            self.prior,
                            snap_arg,
                            alpha_arg,
                            self.log_likelihood,
                            m,
                            n_adapt_steps,
                            0,
                            1,
                            U[m],
                            method,
                            proposal_std,
                            hmc_steps,
                            step_size,
                            mass_diag,
                            False,
                            seeds[m],
                            y[m],
                            beta_k,
                        )
                        for m in range(N)
                    ]
                    worker_results = [_mcmc_chain_worker(args) for args in args_list]

                    U_next = np.zeros_like(U)
                    y_next = np.zeros_like(y)
                    acceptances = 0

                    for m in range(N):
                        samples_m, y_vals_m, accept_rate_m = worker_results[m]
                        U_next[m] = samples_m[-1]
                        y_next[m] = y_vals_m[-1]
                        acceptances += float(accept_rate_m)

                    U = U_next
                    y = y_next

                # Snapshot previous surrogate predictions if subspace rotates or non-basis surrogate updates
                from .subspace import ActiveSubspaceBasis, discover_active_subspace

                subspace_rotated = False
                prev_pred_U = None
                use_pred_convergence = not getattr(
                    self.surrogate, "supports_basis_expansion", True
                )
                if use_pred_convergence or (
                    adapt_subspace
                    and isinstance(self.surrogate.basis, ActiveSubspaceBasis)
                ):
                    prev_pred_U = self.surrogate.evaluate(U, pool=pool)

                # Step 2.3: Update coefficients via Ridge or LASSO/Elastic-Net on the
                # combined pool of initial uniform samples + current MCMC samples.
                if resample_uniform:
                    U_unif = rng.uniform(
                        0.0, 1.0, size=(max(int(N * resample_fraction), 1), dim)
                    )
                    y_unif = self._evaluate_target_batch(
                        U_unif, n_jobs=n_jobs, pool=pool
                    )
                    U_init = np.vstack([U_init, U_unif])
                    y_init = np.concatenate([y_init, y_unif])

                    U_init, y_init = self._prune_uniform_pool(
                        U_init,
                        y_init,
                        U,
                        max_size=max_uniform_cap,
                        strategy=strategy_lower,
                        leverage_fraction=leverage_fraction,
                        pool=pool,
                    )

                U_combined = np.vstack([U_init, U])
                y_combined = np.concatenate([y_init, y])

                # Optional active subspace adaptation before refitting
                if (
                    adapt_subspace
                    and self.surrogate.basis is not None
                    and isinstance(self.surrogate.basis, ActiveSubspaceBasis)
                    and k % max(1, int(subspace_update_interval)) == 0
                    and patience_counter == 0
                ):
                    sub_res = discover_active_subspace(
                        U_combined,
                        y_combined,
                        rank=self.surrogate.basis.rank,
                        method=subspace_method,
                        func=(
                            self.evaluate_target
                            if subspace_method == "fd_grad"
                            else None
                        ),
                        surrogate=(
                            self.surrogate
                            if subspace_method == "surrogate_grad"
                            else None
                        ),
                    )
                    self.surrogate.basis.update_subspace(sub_res["W1"])
                    self.basis = self.surrogate.basis
                    subspace_rotated = True

                if is_flow or not hasattr(self.surrogate, "fit_ridge"):
                    self.surrogate.fit_step(
                        U_combined,
                        y_combined,
                        lmbda=self.lmbda,
                        mcmc_samples=U,
                        mcmc_target_values=y,
                        pool=pool,
                    )
                    alpha = np.asarray(self.surrogate.alpha, dtype=float)
                elif fit_method_lower == "ridge":
                    alpha = self.surrogate.fit_ridge(
                        U_combined, y_combined, lmbda=self.lmbda, pool=pool
                    )
                else:
                    alpha = self.surrogate.fit_lasso(
                        U_combined,
                        y_combined,
                        lmbda_l1=lmbda_l1,
                        lmbda_l2=self.lmbda,
                        selection=lasso_selection,
                        refit_ridge=True,
                        prune=prune_basis,
                        prune_tol=prune_tol,
                        pool=pool,
                    )
                    self.basis = self.surrogate.basis

                # Step 2.4: Calculate Z^(k)
                log_Z = self.surrogate.compute_log_evidence()

                # Compute metrics for Convergence Check
                # 1. Delta Z_rel (guard against non-finite values)
                prev_log_Z = self.history[-1]["log_evidence"]
                if np.isfinite(log_Z) and np.isfinite(prev_log_Z):
                    delta_Z_rel = float(np.abs(log_Z - prev_log_Z))
                else:
                    delta_Z_rel = np.inf

                # 2. Delta alpha_rel (index-matched across expansions/pruning, or prediction diff for flows)
                alpha_prev = self.history[-1]["coefficients"]
                curr_multi_indices = (
                    self.surrogate.basis.multi_indices
                    if getattr(self.surrogate, "basis", None) is not None
                    and hasattr(self.surrogate.basis, "multi_indices")
                    else None
                )
                if (
                    use_pred_convergence or subspace_rotated
                ) and prev_pred_U is not None:
                    curr_pred_U = self.surrogate.evaluate(U, pool=pool)
                    denom_p = float(np.linalg.norm(prev_pred_U))
                    delta_alpha_rel = float(
                        np.linalg.norm(curr_pred_U - prev_pred_U)
                    ) / max(denom_p, 1e-12)
                elif (
                    curr_multi_indices is not None
                    and prev_multi_indices is not None
                    and curr_multi_indices.ndim == 2
                    and prev_multi_indices.ndim == 2
                    and curr_multi_indices.shape[1] == prev_multi_indices.shape[1]
                    and curr_multi_indices.shape[1] > 1
                ):
                    if np.array_equal(curr_multi_indices, prev_multi_indices):
                        diff_norm = float(np.linalg.norm(alpha - alpha_prev))
                        prev_norm = float(np.linalg.norm(alpha_prev))
                    else:
                        prev_map = {
                            tuple(int(v) for v in row): float(c)
                            for row, c in zip(prev_multi_indices, alpha_prev)
                        }
                        curr_map = {
                            tuple(int(v) for v in row): float(c)
                            for row, c in zip(curr_multi_indices, alpha)
                        }
                        all_keys = set(prev_map.keys()) | set(curr_map.keys())
                        diff_sq = sum(
                            (curr_map.get(key, 0.0) - prev_map.get(key, 0.0)) ** 2
                            for key in all_keys
                        )
                        diff_norm = math.sqrt(diff_sq)
                        prev_norm = float(np.linalg.norm(alpha_prev))
                    delta_alpha_rel = (
                        diff_norm if prev_norm == 0.0 else diff_norm / prev_norm
                    )
                else:
                    len_curr = len(alpha)
                    len_prev = len(alpha_prev)
                    if len_curr > len_prev:
                        alpha_prev_padded = np.zeros(len_curr)
                        alpha_prev_padded[:len_prev] = alpha_prev
                        alpha_curr_padded = alpha
                    elif len_prev > len_curr:
                        alpha_curr_padded = np.zeros(len_prev)
                        alpha_curr_padded[:len_curr] = alpha
                        alpha_prev_padded = alpha_prev
                    else:
                        alpha_curr_padded = alpha
                        alpha_prev_padded = alpha_prev

                    norm_prev = np.linalg.norm(alpha_prev_padded)
                    if norm_prev == 0.0:
                        delta_alpha_rel = np.linalg.norm(
                            alpha_curr_padded - alpha_prev_padded
                        )
                    else:
                        delta_alpha_rel = (
                            np.linalg.norm(alpha_curr_padded - alpha_prev_padded)
                            / norm_prev
                        )

                prev_multi_indices = (
                    curr_multi_indices.copy()
                    if curr_multi_indices is not None
                    else None
                )

                # 3. R2 score of the surrogate compared to target y
                # Evaluated once on current MCMC samples (the points we care about)
                y_pred = self.surrogate.evaluate(U, pool=pool)
                residuals = y - y_pred
                ss_res = float(np.sum(residuals**2))
                mse = ss_res / len(y)
                y_mean = float(np.mean(y))
                denom = float(np.sum((y - y_mean) ** 2))
                if denom == 0.0:
                    r2 = 1.0 if mse == 0.0 else 0.0
                else:
                    r2 = 1.0 - ss_res / denom

                acc_rate = acceptances / N

                # Dynamic global proposal parameter tuning during adaptation
                # (skip on DE-MC iterations so HMC/MALA step size is never distorted)
                target_accept = 0.50 if method == "mala" else 0.65
                if method != "imh" and not did_de_jump:
                    adjustment = np.exp(acc_rate - target_accept)
                    adjustment = np.clip(adjustment, 0.8, 1.25)
                    if method in ("hmc", "neutra_hmc", "hybrid_flow"):
                        step_size = np.clip(step_size * adjustment, 1e-5, 0.5)
                    elif method == "mala":
                        proposal_std = np.clip(proposal_std * adjustment, 1e-5, 0.5)

                self.history.append(
                    {
                        "iteration": k,
                        "samples": U.copy(),
                        "target_values": y.copy(),
                        "coefficients": alpha.copy(),
                        "log_evidence": log_Z,
                        "mse": mse,
                        "r2": r2,
                        "acceptance_rate": acc_rate,
                        "uniform_pool_size": int(len(U_init)),
                        "basis_size": int(self.surrogate.J),
                        "nnz_coefficients": int(np.sum(np.abs(alpha) > 1e-10)),
                        "beta": float(beta_k),
                        "de_jump": bool(did_de_jump),
                    }
                )

                self._logger.info(
                    "Iter %d | beta=%.3f | logZ=%.6e | dZ=%.6e | dAlpha=%.6e | R2=%.6f | acc=%.4f | mse=%.6e | J=%d",
                    k,
                    beta_k,
                    log_Z,
                    delta_Z_rel,
                    delta_alpha_rel,
                    r2,
                    acc_rate,
                    mse,
                    int(self.surrogate.J),
                )

                # --- CHECK DI CONVERGENZA (gated until tempering completes: beta == 1.0) ---
                if (
                    not is_tempered
                    and delta_Z_rel < tau_Z
                    and delta_alpha_rel < tau_alpha
                    and r2 > tau_R2
                ):
                    patience_counter += 1
                else:
                    patience_counter = 0

                if patience_counter >= patience_window:
                    print(f"Convergenza raggiunta all'iterazione {k}.")
                    self._logger.info("Convergence reached at iteration %d", k)
                    break

                # --- CRITERIO DI ESPANSIONE BASE ---
                if getattr(self.surrogate, "supports_basis_expansion", True):
                    if r2 < tau_R2 and patience_counter == 0:
                        iterations_since_expansion += 1
                    else:
                        iterations_since_expansion = 0
                else:
                    iterations_since_expansion = 0

                if (
                    getattr(self.surrogate, "supports_basis_expansion", True)
                    and iterations_since_expansion >= expansion_patience
                ):
                    eff_strategy = exp_strategy_lower
                    if eff_strategy == "auto":
                        eff_strategy = (
                            "adaptive"
                            if getattr(self.basis, "index_type", None)
                            in ("hyperbolic_cross", "custom")
                            else "degree"
                        )

                    try:
                        if eff_strategy == "adaptive":
                            res_comb = y_combined - self.surrogate.evaluate(
                                U_combined, pool=pool
                            )
                            added = self.surrogate.expand_basis_adaptive(
                                U_combined,
                                res_comb,
                                max_add=expansion_max_add,
                                max_degree=max_basis_degree,
                                max_interaction=expansion_max_interaction,
                                pool=pool,
                            )
                            self.basis = self.surrogate.basis
                            self._logger.info(
                                "Adaptive basis expansion: R2=%.4f, added %d terms -> J=%d",
                                r2,
                                len(added),
                                int(self.surrogate.J),
                            )
                        elif eff_strategy == "anisotropic_hc":
                            from .sparse import estimate_anisotropy_weights

                            new_w = estimate_anisotropy_weights(
                                self.basis, self.surrogate.alpha
                            )
                            new_deg = self.basis.max_degree + 1
                            if max_basis_degree is not None:
                                new_deg = min(new_deg, int(max_basis_degree))
                            new_basis = self.basis.__class__(
                                dimension=self.dimension,
                                max_degree=new_deg,
                                index_type="hyperbolic_cross",
                                q_norm=getattr(self.basis, "q_norm", 0.5),
                                anisotropy_weights=new_w,
                                max_interaction=getattr(
                                    self.basis,
                                    "max_interaction",
                                    expansion_max_interaction,
                                ),
                                max_terms=getattr(self.basis, "max_terms", None),
                            )
                            self.surrogate.update_basis(new_basis)
                            self.basis = self.surrogate.basis
                            self._logger.info(
                                "Anisotropic hyperbolic-cross expansion: R2=%.4f, deg=%d -> J=%d",
                                r2,
                                new_deg,
                                int(self.surrogate.J),
                            )
                        else:
                            if max_basis_degree is None or self.basis.max_degree < int(
                                max_basis_degree
                            ):
                                self._logger.info(
                                    "Basis expansion triggered: R2=%.4f, degree %d -> %d",
                                    r2,
                                    self.basis.max_degree,
                                    self.basis.max_degree + 1,
                                )
                                self.surrogate.expand_basis()
                                self.basis = self.surrogate.basis
                    except TypeError as exp_err:
                        self._logger.info(
                            "Skipping automatic basis expansion: %s", exp_err
                        )

                    iterations_since_expansion = 0

                k += 1

            self._maybe_save_history_artifacts()

        self.tuned_proposal_std = proposal_std
        self.tuned_step_size = step_size

        return self.history

    def sample_production(
        self,
        num_steps,
        initial_state=None,
        method="auto",
        proposal_std=0.02,
        hmc_steps=10,
        step_size=0.01,
        mass_diag=None,
        n_chains=None,
        burn_in=0,
        thinning=1,
        tune=False,
        n_jobs=1,
        return_chains=False,
        seed=None,
        pool=None,
        de_jump_prob=0.0,
    ):
        """
        Run a production MCMC phase using the frozen, fully adapted surrogate.
        This generates exact, uncoupled samples from the target distribution
        by running one or more independent chains in parallel or serially.

        Parameters:
            num_steps (int): Number of MCMC steps to save per chain.
            initial_state (numpy.ndarray, optional): Starting position in [0, 1]^N.
                                                     If None, starts from a random sample in
                                                     the final adaptation pool. If shape is (n_chains, N),
                                                     each chain starts at the specified coordinate.
            method (str): 'hmc' or 'mala'.
            proposal_std (float): Standard deviation of proposal noise / MALA step size.
            hmc_steps (int): Number of leapfrog steps for HMC.
            step_size (float): Leapfrog step size for HMC.
            mass_diag (numpy.ndarray, optional): Mass matrix diagonal elements for HMC.
            n_chains (int, optional): Number of parallel chains to run. Defaults to n_jobs.
            burn_in (int): Number of warmup steps to discard from the beginning of each chain.
            thinning (int): Thinning factor. Keep every k-th sample.
            tune (bool): Adaptively tune step_size/proposal_std during burn-in.
            n_jobs (int): Number of parallel processes to use.
            return_chains (bool): If True, returns samples in shape (n_chains, num_steps, N)
                                  and target values in shape (n_chains, num_steps).
                                  Otherwise, returns flattened arrays of shape (n_chains * num_steps, N)
                                  and (n_chains * num_steps,).

        Returns:
            tuple: (samples, target_values)
        """
        dim = self.dimension
        method = self._resolve_sampling_method(method)
        is_flow = bool(getattr(self.surrogate, "is_normalized_density", False))
        if mass_diag is None:
            mass_diag = np.ones(dim)
        else:
            mass_diag = np.asarray(mass_diag, dtype=float)

        if n_jobs == -1:
            n_jobs = get_available_cpus()

        if n_chains is None:
            n_chains = max(1, n_jobs)

        rng = self._resolve_rng(seed)

        # Set up initial states for each chain
        initial_states = []
        if initial_state is not None:
            initial_state = np.asarray(initial_state, dtype=float)
            if initial_state.ndim == 1:
                # Same starting point for all chains
                initial_states = [initial_state.copy() for _ in range(n_chains)]
            elif initial_state.ndim == 2:
                if len(initial_state) < n_chains:
                    raise ValueError(
                        f"initial_state has only {len(initial_state)} starting points for {n_chains} chains."
                    )
                initial_states = [initial_state[c].copy() for c in range(n_chains)]
            else:
                raise ValueError("initial_state must be 1D or 2D.")
        else:
            # Dispersed warm start from final adaptation history pool if available
            if len(self.history) > 0:
                last_samples = self.history[-1]["samples"]
                n_available = len(last_samples)
                # Sample with replacement if n_chains > n_available, else without replacement
                replace = n_chains > n_available
                indices = rng.choice(n_available, size=n_chains, replace=replace)
                initial_states = [last_samples[idx].copy() for idx in indices]
            else:
                # Random uniform starts
                initial_states = [
                    rng.uniform(0.0, 1.0, size=dim) for _ in range(n_chains)
                ]

        # Generate independent reproducible seeds for each chain
        seeds = rng.integers(0, 2**31 - 1, size=n_chains).tolist()

        # Resolve optional production DE-MC probability (default 0.0 for backward compatibility)
        if isinstance(de_jump_prob, str):
            if de_jump_prob.strip().lower() != "auto":
                raise ValueError(
                    f"Invalid de_jump_prob '{de_jump_prob}'. Use 'auto' or a float in [0.0, 1.0]."
                )
            mm_info = self.assess_multimodality()
            self.last_multimodality_info = mm_info
            eff_de_prob = float(mm_info["recommended_de_prob"])
            self._logger.info(
                "Auto multimodality check: n_modes=%d, k_eff=%.2f, barrier=%.2f, score=%.3f -> de_jump_prob=%.3f",
                mm_info["n_modes"],
                mm_info["k_eff"],
                mm_info["barrier_depth"],
                mm_info["score"],
                eff_de_prob,
            )
        else:
            eff_de_prob = float(de_jump_prob)
            if not (0.0 <= eff_de_prob <= 1.0):
                raise ValueError("de_jump_prob must be 'auto' or in [0.0, 1.0].")
            self.last_multimodality_info = None

        if eff_de_prob > 0.0 and n_chains < 3:
            self._logger.warning(
                "Production DE-MC requires n_chains >= 3 (got %d); disabling DE-MC.",
                n_chains,
            )
            eff_de_prob = 0.0
        self.last_prod_de_jump_prob = eff_de_prob

        if eff_de_prob > 0.0:
            want_pool_de = pool is not None or n_jobs > 1
            de_pool_ctx = (
                nullcontext(pool)
                if pool is not None
                else (self.parallel_pool(n_jobs) if want_pool_de else nullcontext(None))
            )
            with de_pool_ctx as active_de_pool:
                all_samples, all_y, mean_rate = self._run_production_ensemble_demc(
                    initial_states=initial_states,
                    method=method,
                    proposal_std=proposal_std,
                    hmc_steps=hmc_steps,
                    step_size=step_size,
                    mass_diag=mass_diag,
                    num_steps=num_steps,
                    burn_in=burn_in,
                    thinning=thinning,
                    tune=tune,
                    de_jump_prob=eff_de_prob,
                    n_jobs=n_jobs,
                    rng=rng,
                    pool=active_de_pool,
                )
            rates = [mean_rate]
            chains_results = None
        else:
            # Prepare arguments for independent MCMC workers
            snap_arg = (
                self.surrogate.get_snapshot() if is_flow else self.surrogate.basis
            )
            alpha_arg = None if is_flow else self.surrogate.alpha
            args_list = []
            for c in range(n_chains):
                args_list.append(
                    (
                        self.prior,
                        snap_arg,
                        alpha_arg,
                        self.log_likelihood,
                        c,
                        num_steps,
                        burn_in,
                        thinning,
                        initial_states[c],
                        method,
                        proposal_std,
                        hmc_steps,
                        step_size,
                        mass_diag,
                        tune,
                        seeds[c],
                        None,
                    )
                )

            chains_results = []
            want_pool = n_chains > 1 and (pool is not None or n_jobs > 1)
            did_pool = False

            if want_pool:
                prod_pool_ctx = (
                    nullcontext(pool) if pool is not None else self.parallel_pool(n_jobs)
                )
                try:
                    with prod_pool_ctx as active_pool:
                        if active_pool is not None:
                            if isinstance(active_pool, MPICommPool):
                                if is_flow:
                                    active_pool.bcast_state(surrogate_snapshot=snap_arg)
                                else:
                                    active_pool.bcast_state(
                                        basis=self.surrogate.basis,
                                        alpha=self.surrogate.alpha,
                                    )
                                pool_args = [
                                    (None, None, None, None, *a[4:]) for a in args_list
                                ]
                                chains_results = pool_map(
                                    active_pool, _mcmc_chain_worker, pool_args
                                )
                            else:
                                if getattr(active_pool, "_basis_initialized", False):
                                    pool_args = [
                                        (None, a[1], a[2], None, *a[4:]) for a in args_list
                                    ]
                                else:
                                    pool_args = args_list
                                if hasattr(active_pool, "imap_unordered"):
                                    indexed = dict(
                                        active_pool.imap_unordered(
                                            _indexed_mcmc_chain_worker,
                                            pool_args,
                                            chunksize=1,
                                        )
                                    )
                                    chains_results = [indexed[c] for c in range(n_chains)]
                                else:
                                    chains_results = pool_map(
                                        active_pool, _mcmc_chain_worker, pool_args
                                    )
                            did_pool = True
                except Exception as e:
                    import sys

                    print(
                        f"Warning: Multiprocessing failed with error: {e}. "
                        f"Falling back to serial evaluation.",
                        file=sys.stderr,
                    )
                    self._logger.warning(
                        "Multiprocessing failed during production sampling (%s). Falling back to serial evaluation.",
                        e,
                    )

            if not did_pool:
                # Serial execution
                chains_results = []
                for args in args_list:
                    chains_results.append(_mcmc_chain_worker(args))

            # Unpack results
            all_samples = []
            all_y = []
            rates = []
            for samples, y_vals, rate in chains_results:
                all_samples.append(samples)
                all_y.append(y_vals)
                rates.append(rate)

            all_samples = np.array(all_samples)  # Shape (n_chains, num_steps, dim)
            all_y = np.array(all_y)  # Shape (n_chains, num_steps)

        # Print diagnostics and stats
        from .utils import mcmc_diagnostics

        self._logger.info(
            "Production MCMC chains completed. Mean acceptance rate: %.4f",
            np.mean(rates),
        )

        if n_chains > 1:
            try:
                diags = mcmc_diagnostics(all_samples)
                r_hat = diags["r_hat"]
                ess = diags["ess"]
                iact = diags["iact"]

                # Format strings for pretty logs
                if dim == 1:
                    self._logger.info(
                        "MCMC Diagnostics: R-hat = %.4f | ESS = %.1f | IACT = %.2f",
                        r_hat,
                        ess,
                        iact,
                    )
                else:
                    self._logger.info(
                        "MCMC Diagnostics:\n"
                        "  R-hat range: [%.4f, %.4f] (mean: %.4f)\n"
                        "  ESS range:   [%.1f, %.1f] (total: %.1f)\n"
                        "  IACT range:  [%.2f, %.2f] (mean: %.2f)",
                        np.min(r_hat),
                        np.max(r_hat),
                        np.mean(r_hat),
                        np.min(ess),
                        np.max(ess),
                        np.sum(ess),
                        np.min(iact),
                        np.max(iact),
                        np.mean(iact),
                    )
            except Exception as diag_err:
                self._logger.warning(
                    "Could not calculate MCMC diagnostics: %s", diag_err
                )

        # Preserve chain metadata for autocorrelation-aware evidence uncertainty
        self._last_production_n_chains = int(n_chains)
        self._last_production_steps = int(num_steps)

        # Reshape or return chains as requested
        if return_chains:
            samples_out = all_samples
            y_out = all_y
        else:
            if n_chains == 1:
                samples_out = all_samples[0]
                y_out = all_y[0]
            else:
                samples_out = all_samples.reshape(-1, dim)
                y_out = all_y.flatten()

        self._maybe_save_production_artifacts(samples_out, y_out)
        return samples_out, y_out

    def _estimate_evidence_truncated_ris(
        self, u_arr, y_arr, n_chains, hpd_fraction=0.80, n_mc=8192, seed=None
    ):
        """
        Bounded Truncated Reverse Importance Sampling (Robert & Wraith, 2009)
        on an empirical posterior HPD Mahalanobis ellipsoid A_alpha intersect [0, 1]^N.

        Because A_alpha lies inside the sampled posterior bulk where exp(-L(u)) is
        bounded above, importance weights are deterministically bounded and finite
        variance is guaranteed even when the surrogate extrapolates poorly in tails.
        """
        from .utils import chain_aware_iact, psis_smooth_log_weights, weight_ess

        m, d = u_arr.shape
        alpha_cov = float(np.clip(hpd_fraction, 0.2, 0.98))

        mu_hat = np.mean(u_arr, axis=0)
        if m <= d + 1:
            var_diag = np.var(u_arr, axis=0) + 1e-4
            cov_hat = np.diag(var_diag)
        elif d == 1:
            cov_hat = np.array([[float(np.var(u_arr[:, 0], ddof=1)) + 1e-10]])
        else:
            cov_hat = np.cov(u_arr, rowvar=False) + 1e-8 * np.eye(d)

        l_chol = np.linalg.cholesky(cov_hat)
        inv_cov = np.linalg.inv(cov_hat)
        logdet_cov = float(2.0 * np.sum(np.log(np.diag(l_chol))))

        diff = u_arr - mu_hat
        d2 = np.einsum("...i,ij,...j->...", diff, inv_cov, diff)
        r2_thr = float(np.quantile(d2, alpha_cov))
        r_thr = math.sqrt(max(r2_thr, 1e-12))

        in_ell = d2 <= r2_thr
        if not np.any(in_ell):
            in_ell[np.argmin(d2)] = True

        is_flow = bool(getattr(self.surrogate, "is_normalized_density", False))
        has_res_basis = getattr(self.surrogate, "residual_surrogate", None) is not None

        used_flow_mc = False
        if is_flow:
            u_mc = self.surrogate.sample(n_mc, seed=seed)
            diff_mc = u_mc - mu_hat
            d2_mc = np.einsum("...i,ij,...j->...", diff_mc, inv_cov, diff_mc)
            in_ell_mc = d2_mc <= r2_thr
            if np.any(in_ell_mc):
                used_flow_mc = True
                if has_res_basis:
                    res_mc = self.surrogate.evaluate_residual(u_mc[in_ell_mc])
                    log_z_surr_trunc = float(logsumexp(res_mc) - math.log(len(u_mc)))
                    y_surr_in = self.surrogate.evaluate(u_arr[in_ell])
                else:
                    log_z_surr_trunc = float(
                        math.log(float(np.sum(in_ell_mc)) / float(len(u_mc)))
                    )
                    y_surr_in = self.surrogate.log_prob(u_arr[in_ell])

        if not used_flow_mc:
            log_vol_ell = (
                0.5 * d * math.log(math.pi)
                - math.lgamma(0.5 * d + 1.0)
                + 0.5 * logdet_cov
                + d * math.log(r_thr)
            )

            # Deterministic Sobol QMC integration of exp(L_tilde(u)) * 1_{[0,1]^d}(u) over ellipsoid
            from scipy.stats import norm, qmc

            m_qmc = max(9, int(np.ceil(np.log2(max(512, n_mc)))))
            if d == 1:
                u_sob = qmc.Sobol(d=1, scramble=False).random_base2(m=m_qmc)
                ball_pts = 2.0 * u_sob - 1.0
            else:
                u_sob_ext = qmc.Sobol(d=d + 1, scramble=False).random_base2(m=m_qmc)
                z_dir = norm.ppf(np.clip(u_sob_ext[:, :d], 1e-7, 1.0 - 1e-7))
                norms = np.maximum(np.linalg.norm(z_dir, axis=1, keepdims=True), 1e-12)
                radii = np.power(u_sob_ext[:, d : d + 1], 1.0 / d)
                ball_pts = (z_dir / norms) * radii

            ell_pts = mu_hat + r_thr * (ball_pts @ l_chol.T)
            in_box = np.all((ell_pts >= 0.0) & (ell_pts <= 1.0), axis=1)
            if not np.any(in_box):
                raise RuntimeError(
                    "Truncated RIS ellipsoid has zero intersection with [0, 1]^N."
                )

            if is_flow and not has_res_basis:
                y_surr_ell = self.surrogate.log_prob(ell_pts[in_box])
                y_surr_in = self.surrogate.log_prob(u_arr[in_ell])
            else:
                y_surr_ell = self.surrogate.evaluate(ell_pts[in_box])
                y_surr_in = self.surrogate.evaluate(u_arr[in_ell])
            log_z_surr_trunc = float(
                log_vol_ell + logsumexp(y_surr_ell) - math.log(len(ell_pts))
            )

        lw_in = y_surr_in - y_arr[in_ell]
        log_mean_w = float(logsumexp(lw_in) - math.log(m))
        log_z = float(log_z_surr_trunc - log_mean_w)

        # Normalized indicator-weighted sequence (0 outside A_alpha) has mean 1.0
        norm_w_full = np.zeros(m, dtype=float)
        norm_w_full[in_ell] = np.exp(lw_in - log_mean_w)

        iact_w = chain_aware_iact(norm_w_full, n_chains=n_chains)
        if m > 1:
            rel_std = float(np.std(norm_w_full, ddof=1))
            log_z_err = float(rel_std * math.sqrt(iact_w / m))
        else:
            log_z_err = 0.0

        _, pareto_k = psis_smooth_log_weights(lw_in)
        ess_w = weight_ess(lw_in)

        diags = {
            "method": "truncated_ris",
            "log_z_surrogate": log_z_surr_trunc,
            "pareto_k": float(pareto_k) if np.isfinite(pareto_k) else 0.0,
            "ess_weights": float(ess_w),
            "iact_weights": float(iact_w),
            "hpd_fraction": alpha_cov,
            "n_extra_evals": 0,
        }
        return log_z, log_z_err, diags

    def _estimate_evidence_bridge(
        self,
        u_arr,
        y_arr,
        n_chains,
        log_z_surr,
        n_bridge_samples=None,
        proposal_samples=None,
        proposal_target_values=None,
        proposal_log_prob=None,
        n_jobs=1,
        seed=None,
        pool=None,
    ):
        """
        Optimal Meng & Wong (1996) Bridge Sampling estimator on [0, 1]^N with
        Frühwirth-Schnatter (2004) autocorrelation-adjusted standard error.

        Supports two modes:
          1. Custom / zero-extra-eval proposal (`proposal_samples` + `proposal_target_values`,
             or `n_bridge_samples == 0` reusing `history[0]` i.i.d. uniform draws).
          2. Calibrated logit-normal + defensive Uniform([0,1]^N) mixture proposal
             (`n_bridge_samples > 0`), whose PDF integrates to 1.0 analytically on (0, 1)^N.
        """
        from .utils import chain_aware_iact, weight_ess

        m1, d = u_arr.shape
        n_extra_evals = 0

        if proposal_samples is not None and proposal_target_values is not None:
            u2 = np.asarray(proposal_samples, dtype=float)
            if u2.ndim == 1:
                u2 = u2[:, np.newaxis]
            elif u2.ndim == 3:
                u2 = u2.reshape(-1, d)
            y2 = np.asarray(proposal_target_values, dtype=float).ravel()
            if len(u2) != len(y2) or len(y2) == 0:
                raise ValueError(
                    "proposal_samples and proposal_target_values must be non-empty and match in length."
                )
            if proposal_log_prob is None:
                # Default to Uniform([0, 1]^N): log q(u) == 0.0
                lq1 = np.zeros(m1, dtype=float)
                lq2 = np.zeros(len(u2), dtype=float)
            elif callable(proposal_log_prob):
                lq1 = np.asarray(proposal_log_prob(u_arr), dtype=float).ravel()
                lq2 = np.asarray(proposal_log_prob(u2), dtype=float).ravel()
            else:
                raise TypeError(
                    "proposal_log_prob must be None (Uniform) or a callable log_q(u)."
                )
        elif n_bridge_samples is not None and int(n_bridge_samples) == 0:
            # Strictly zero extra target evaluations: reuse iteration-0 i.i.d. Uniform([0,1]^N) draws
            if len(self.history) == 0:
                raise ValueError(
                    "n_bridge_samples=0 requires non-empty sampler.history (i.i.d. uniform draws) "
                    "or explicit (proposal_samples, proposal_target_values)."
                )
            u2 = np.asarray(self.history[0]["samples"], dtype=float)
            if u2.ndim == 1:
                u2 = u2[:, np.newaxis]
            y2 = np.asarray(self.history[0]["target_values"], dtype=float).ravel()
            lq1 = np.zeros(m1, dtype=float)
            lq2 = np.zeros(len(u2), dtype=float)
        else:
            m2 = (
                min(max(256, m1 // 2), 1024)
                if n_bridge_samples is None
                else max(16, int(n_bridge_samples))
            )
            beta_unif = 0.10
            rng = np.random.default_rng(seed)

            if getattr(self.surrogate, "is_normalized_density", False):
                # Flow-preconditioned defensive proposal mixture on [0, 1]^N
                n_unif = max(2, int(round(beta_unif * m2)))
                n_flow = m2 - n_unif
                flow_seed = int(rng.integers(0, 2**31 - 1))
                u2_flow = self.surrogate.sample(n_flow, seed=flow_seed)
                u2_unif = rng.uniform(1e-8, 1.0 - 1e-8, size=(n_unif, d))
                u2 = np.vstack([u2_flow, u2_unif])

                def _eval_log_q(u_pts):
                    return np.logaddexp(
                        math.log(1.0 - beta_unif) + self.surrogate.log_prob(u_pts),
                        math.log(beta_unif),
                    )

            else:
                # Active calibrated logit-normal + defensive Uniform([0,1]^N) mixture
                u_clip = np.clip(u_arr, 1e-9, 1.0 - 1e-9)
                z1 = np.log(u_clip) - np.log1p(-u_clip)
                mu_z = np.mean(z1, axis=0)
                if m1 <= d + 1:
                    cov_z = np.diag(np.var(z1, axis=0) + 0.1)
                elif d == 1:
                    cov_z = np.array([[float(np.var(z1[:, 0], ddof=1)) + 1e-4]])
                else:
                    cov_z = np.cov(z1, rowvar=False) + 1e-4 * np.eye(d)
                # Slightly inflate proposal covariance (1.2x) for robust tail coverage
                cov_z = 1.2 * cov_z
                l_z = np.linalg.cholesky(cov_z)
                inv_cov_z = np.linalg.inv(cov_z)
                logdet_z = float(2.0 * np.sum(np.log(np.diag(l_z))))

                def _eval_log_q(u_pts):
                    uc = np.clip(u_pts, 1e-12, 1.0 - 1e-12)
                    z = np.log(uc) - np.log1p(-uc)
                    diff_z = z - mu_z
                    quad_z = np.einsum("...i,ij,...j->...", diff_z, inv_cov_z, diff_z)
                    lp_z = -0.5 * (d * math.log(2.0 * math.pi) + logdet_z + quad_z)
                    ljac = -np.sum(np.log(uc) + np.log1p(-uc), axis=-1)
                    return np.logaddexp(
                        math.log(1.0 - beta_unif) + lp_z + ljac, math.log(beta_unif)
                    )

                n_unif = max(2, int(round(beta_unif * m2)))
                n_logit = m2 - n_unif
                z_draws = mu_z + rng.normal(size=(n_logit, d)) @ l_z.T
                u2_logit = 1.0 / (1.0 + np.exp(-np.clip(z_draws, -30.0, 30.0)))
                u2_unif = rng.uniform(1e-9, 1.0 - 1e-9, size=(n_unif, d))
                u2 = np.vstack([u2_logit, u2_unif])

            if pool is not None:
                y2 = self._evaluate_target_batch(u2, n_jobs=n_jobs, pool=pool)
            elif n_jobs > 1:
                with self.parallel_pool(n_jobs) as bridge_pool:
                    y2 = self._evaluate_target_batch(
                        u2, n_jobs=n_jobs, pool=bridge_pool
                    )
            else:
                y2 = self._evaluate_target_batch(u2, n_jobs=1, pool=None)
            n_extra_evals = int(len(u2))
            lq1 = _eval_log_q(u_arr)
            lq2 = _eval_log_q(u2)

        m2_len = len(u2)
        l1 = y_arr - lq1
        l2 = y2 - lq2

        log_s1 = math.log(m1 / float(m1 + m2_len))
        log_s2 = math.log(m2_len / float(m1 + m2_len))

        r = float(log_z_surr) if np.isfinite(log_z_surr) else float(np.median(l1))
        for _ in range(300):
            log_num_terms = l2 - np.logaddexp(log_s1 + l2, log_s2 + r)
            log_den_terms = -np.logaddexp(log_s1 + l1, log_s2 + r)
            r_next = float(
                (logsumexp(log_num_terms) - math.log(m2_len))
                - (logsumexp(log_den_terms) - math.log(m1))
            )
            if abs(r_next - r) < 1e-12:
                r = r_next
                break
            r = r_next

        # Frühwirth-Schnatter (2004) relative MSE of optimal bridge estimator
        f1 = np.exp(-np.logaddexp(log_s1 + (l1 - r), log_s2))
        f2 = np.exp((l2 - r) - np.logaddexp(log_s1 + (l2 - r), log_s2))

        iact_f1 = chain_aware_iact(f1, n_chains=n_chains)
        mean_f1 = max(float(np.mean(f1)), 1e-300)
        mean_f2 = max(float(np.mean(f2)), 1e-300)
        var_term_1 = (
            (iact_f1 / m1) * (float(np.var(f1, ddof=1)) / (mean_f1 * mean_f1))
            if m1 > 1
            else 0.0
        )
        var_term_2 = (
            (1.0 / m2_len) * (float(np.var(f2, ddof=1)) / (mean_f2 * mean_f2))
            if m2_len > 1
            else 0.0
        )
        log_z_err = float(math.sqrt(max(0.0, var_term_1 + var_term_2)))

        diags = {
            "method": "bridge",
            "log_z_surrogate": log_z_surr,
            "pareto_k": 0.0,  # Bridge scores f1, f2 are deterministically bounded in [0, 1/s_k]
            "ess_weights": float(weight_ess(np.log(np.maximum(f2, 1e-300)))),
            "iact_weights": float(iact_f1),
            "n_extra_evals": n_extra_evals,
        }
        return float(r), log_z_err, diags

    def _estimate_evidence_forward_is(
        self,
        log_z_surr,
        n_is_samples=None,
        proposal_samples=None,
        proposal_target_values=None,
        proposal_log_prob=None,
        n_jobs=1,
        seed=None,
        pool=None,
    ):
        """
        Forward Importance Sampling estimator Z = E_{u ~ q}[exp(L(u) - log q(u))]
        using either a normalized FlowSurrogate defensive mixture or custom
        proposal evaluations.
        """
        from .utils import psis_smooth_log_weights, weight_ess

        d = self.dimension
        n_extra_evals = 0

        if proposal_samples is not None and proposal_target_values is not None:
            u2 = np.asarray(proposal_samples, dtype=float)
            if u2.ndim == 1:
                u2 = u2[:, np.newaxis]
            elif u2.ndim == 3:
                u2 = u2.reshape(-1, d)
            y2 = np.asarray(proposal_target_values, dtype=float).ravel()
            if len(u2) != len(y2) or len(y2) == 0:
                raise ValueError(
                    "proposal_samples and proposal_target_values must be non-empty and match in length."
                )
            if proposal_log_prob is None:
                lq2 = np.zeros(len(u2), dtype=float)
            elif callable(proposal_log_prob):
                lq2 = np.asarray(proposal_log_prob(u2), dtype=float).ravel()
            else:
                raise TypeError(
                    "proposal_log_prob must be None (Uniform) or a callable log_q(u)."
                )
        else:
            if not getattr(self.surrogate, "is_normalized_density", False):
                raise ValueError(
                    "method='forward_is' without custom proposal arrays requires a normalized "
                    "density surrogate (FlowSurrogate)."
                )
            m2 = 512 if n_is_samples is None else max(16, int(n_is_samples))
            beta_unif = 0.10
            rng = np.random.default_rng(seed)
            n_unif = max(2, int(round(beta_unif * m2)))
            n_flow = m2 - n_unif
            flow_seed = int(rng.integers(0, 2**31 - 1))
            u2_flow = self.surrogate.sample(n_flow, seed=flow_seed)
            u2_unif = rng.uniform(1e-8, 1.0 - 1e-8, size=(n_unif, d))
            u2 = np.vstack([u2_flow, u2_unif])

            if pool is not None:
                y2 = self._evaluate_target_batch(u2, n_jobs=n_jobs, pool=pool)
            elif n_jobs > 1:
                with self.parallel_pool(n_jobs) as is_pool:
                    y2 = self._evaluate_target_batch(u2, n_jobs=n_jobs, pool=is_pool)
            else:
                y2 = self._evaluate_target_batch(u2, n_jobs=1, pool=None)
            n_extra_evals = int(len(u2))
            lq2 = np.logaddexp(
                math.log(1.0 - beta_unif) + self.surrogate.log_prob(u2),
                math.log(beta_unif),
            )

        raw_log_w = y2 - lq2
        m2_len = len(raw_log_w)
        log_z = float(logsumexp(raw_log_w) - math.log(m2_len))

        _, pareto_k = psis_smooth_log_weights(raw_log_w)
        pareto_k_val = float(pareto_k) if np.isfinite(pareto_k) else 0.0
        if np.isfinite(pareto_k) and pareto_k >= 0.7:
            msg = (
                f"Forward IS weights exhibit heavy upper tail (Pareto k = {pareto_k:.2f} >= 0.7). "
                "Consider method='bridge' for bounded variance."
            )
            self._logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

        norm_w = np.exp(raw_log_w - log_z)
        if m2_len > 1:
            log_z_err = float(np.std(norm_w, ddof=1) / math.sqrt(m2_len))
        else:
            log_z_err = 0.0

        diags = {
            "method": "forward_is",
            "log_z_surrogate": log_z_surr,
            "pareto_k": pareto_k_val,
            "ess_weights": float(weight_ess(raw_log_w)),
            "iact_weights": 1.0,
            "n_extra_evals": n_extra_evals,
        }
        return log_z, log_z_err, diags

    def estimate_evidence(
        self,
        samples=None,
        target_values=None,
        method="ris",
        surrogate_method="auto",
        return_diagnostics=False,
        hpd_fraction=0.80,
        n_bridge_samples=None,
        n_is_samples=None,
        proposal_samples=None,
        proposal_target_values=None,
        proposal_log_prob=None,
        n_jobs=1,
        seed=None,
        pool=None,
        n_qmc_replicates=8,
        qmc_seed=42,
    ):
        """
        Estimate the exact target log-evidence log(Z) on the unit hypercube [0, 1]^N
        with autocorrelation-aware uncertainty quantification and tail diagnostics.

        Because all parameter spaces are mapped onto [0, 1]^N via the implicit prior
        transform (du = pi(theta) dtheta), the evidence is simply:
            Z = int_{[0, 1]^N} exp(L(theta(u))) du

        Parameters:
            samples (array-like, optional): Posterior samples u in [0, 1]^N of shape (M, N)
                or (n_chains, M, N). Defaults to the final adaptation pool if omitted.
            target_values (array-like, optional): Exact target log-likelihood values L(theta(u))
                corresponding to `samples`. Defaults to the final adaptation pool if omitted.
            method (str):
                - 'ris' (default): Gelfand-Dey Reverse Importance Sampling using the
                  surrogate density (0 extra target evaluations).
                - 'psis_ris': Pareto Smoothed Importance Sampling applied to RIS weights
                  (Vehtari et al., 2024; 0 extra target evaluations, stabilizes heavy tails).
                - 'truncated_ris' (alias 'thm'): Bounded Truncated RIS on an empirical HPD
                  Mahalanobis ellipsoid (Robert & Wraith, 2009; 0 extra target evaluations,
                  guaranteed finite variance).
                - 'bridge': Optimal Meng & Wong (1996) self-consistent Bridge Sampling
                  (0 extra evaluations when `n_bridge_samples=0` or custom proposal arrays
                  are supplied; otherwise draws `n_bridge_samples` from a Flow defensive
                  mixture for `FlowSurrogate`, or a calibrated logit-normal + uniform mixture).
                - 'forward_is': Unbiased Forward Importance Sampling using `FlowSurrogate`
                  defensive mixture (or custom proposal arrays), drawing `n_is_samples`
                  target evaluations.
                - 'surrogate': Pure surrogate log-evidence (error reported as 0.0).
            surrogate_method (str): Method passed to `surrogate.compute_log_evidence(...)`.
            return_diagnostics (bool): If True, return `(log_z, log_z_err, diagnostics_dict)`
                with `pareto_k`, `ess_weights`, `iact_weights`, `log_z_surrogate`, and
                `n_extra_evals`. Defaults to False for backward compatibility.
            hpd_fraction (float): Posterior coverage fraction in (0.2, 0.98) for 'truncated_ris'.
            n_bridge_samples (int, optional): Number of proposal draws for `method='bridge'`.
                Set `0` to reuse initial uniform pool with zero new likelihood calls.
            n_is_samples (int, optional): Number of proposal draws for `method='forward_is'`
                (defaults to `n_bridge_samples` if given, else 512).
            proposal_samples (array-like, optional): Custom proposal samples for 'bridge'/'forward_is'.
            proposal_target_values (array-like, optional): Exact target values at `proposal_samples`.
            proposal_log_prob (callable, optional): Normalized log-density `log_q(u)` on [0, 1]^N
                for custom proposals (defaults to Uniform `log_q = 0` when omitted).
            n_jobs (int): Parallel workers if `method='bridge'`/`'forward_is'` evaluates new samples.
            seed (int, optional): RNG seed for proposal draws.

        Returns:
            tuple: `(log_evidence, log_evidence_err)` when `return_diagnostics=False`,
                   or `(log_evidence, log_evidence_err, diagnostics)` when True.
        """
        from .utils import chain_aware_iact, psis_smooth_log_weights, weight_ess

        method_lower = method.lower()
        valid_methods = {
            "ris",
            "psis_ris",
            "truncated_ris",
            "thm",
            "bridge",
            "forward_is",
            "surrogate",
        }
        if method_lower not in valid_methods:
            raise ValueError(
                f"Unknown evidence estimation method '{method}'. Choose from "
                "'ris', 'psis_ris', 'truncated_ris', 'bridge', 'forward_is', or 'surrogate'."
            )

        try:
            surr_res = self.surrogate.compute_log_evidence(
                method=surrogate_method,
                return_err=True,
                n_qmc_replicates=n_qmc_replicates,
                qmc_seed=qmc_seed,
            )
            if isinstance(surr_res, tuple) and len(surr_res) == 2:
                log_z_surr, log_z_surr_err = float(surr_res[0]), float(surr_res[1])
            else:
                log_z_surr, log_z_surr_err = float(surr_res), 0.0
        except TypeError:
            log_z_surr = float(
                self.surrogate.compute_log_evidence(method=surrogate_method)
            )
            log_z_surr_err = 0.0

        if method_lower == "surrogate":
            diags = {
                "method": "surrogate",
                "surrogate_method": surrogate_method,
                "log_z_surrogate": log_z_surr,
                "log_z_surrogate_err": log_z_surr_err,
                "pareto_k": 0.0,
                "ess_weights": np.nan,
                "iact_weights": 1.0,
                "n_extra_evals": 0,
            }
            return (
                (log_z_surr, log_z_surr_err, diags)
                if return_diagnostics
                else (log_z_surr, log_z_surr_err)
            )

        if method_lower == "forward_is":
            is_seed = self._resolve_seed(seed)
            n_is = n_is_samples if n_is_samples is not None else n_bridge_samples
            if n_is is None and samples is not None:
                n_is = min(
                    max(256, len(np.asarray(samples).reshape(-1, self.dimension)) // 2),
                    1024,
                )
            log_z, log_z_err, diags = self._estimate_evidence_forward_is(
                log_z_surr=log_z_surr,
                n_is_samples=n_is,
                proposal_samples=proposal_samples,
                proposal_target_values=proposal_target_values,
                proposal_log_prob=proposal_log_prob,
                n_jobs=n_jobs,
                seed=is_seed,
                pool=pool,
            )
            diags["surrogate_method"] = surrogate_method
            diags["log_z_surrogate_err"] = log_z_surr_err
            return (
                (log_z, log_z_err, diags) if return_diagnostics else (log_z, log_z_err)
            )

        used_default_pool = False
        if samples is None or target_values is None:
            if len(self.history) == 0:
                raise ValueError(
                    "No samples provided and sampler history is empty. "
                    "Pass (samples, target_values) or run fit_surrogate()/sample() first."
                )
            samples = self.history[-1]["samples"]
            target_values = self.history[-1]["target_values"]
            used_default_pool = True

        u_raw = np.asarray(samples, dtype=float)
        y_arr = np.asarray(target_values, dtype=float).ravel()

        # Infer chain count for autocorrelation-aware standard errors
        n_chains = 1
        if u_raw.ndim == 3:
            n_chains = int(u_raw.shape[0])
            u_arr = u_raw.reshape(-1, self.dimension)
        elif u_raw.ndim == 1:
            u_arr = u_raw[:, np.newaxis]
        else:
            u_arr = u_raw
            if not used_default_pool:
                last_c = getattr(self, "_last_production_n_chains", 1)
                last_s = getattr(self, "_last_production_steps", 0)
                if last_c >= 1 and last_s > 0 and len(u_arr) == last_c * last_s:
                    n_chains = int(last_c)

        if len(u_arr) != len(y_arr) or len(y_arr) == 0:
            raise ValueError(
                "samples and target_values must be non-empty and have matching lengths."
            )

        if method_lower in {"truncated_ris", "thm"}:
            trunc_seed = self._resolve_seed(seed)
            log_z, log_z_err, diags = self._estimate_evidence_truncated_ris(
                u_arr,
                y_arr,
                n_chains=n_chains,
                hpd_fraction=hpd_fraction,
                seed=trunc_seed,
            )
            diags["surrogate_method"] = surrogate_method
            diags.setdefault("log_z_surrogate_err", 0.0)
            return (
                (log_z, log_z_err, diags) if return_diagnostics else (log_z, log_z_err)
            )

        if method_lower == "bridge":
            bridge_seed = self._resolve_seed(seed)
            log_z, log_z_err, diags = self._estimate_evidence_bridge(
                u_arr,
                y_arr,
                n_chains=n_chains,
                log_z_surr=log_z_surr,
                n_bridge_samples=n_bridge_samples,
                proposal_samples=proposal_samples,
                proposal_target_values=proposal_target_values,
                proposal_log_prob=proposal_log_prob,
                n_jobs=n_jobs,
                seed=bridge_seed,
                pool=pool,
            )
            diags["surrogate_method"] = surrogate_method
            diags["log_z_surrogate_err"] = log_z_surr_err
            return (
                (log_z, log_z_err, diags) if return_diagnostics else (log_z, log_z_err)
            )

        # 'ris' and 'psis_ris'
        is_flow = bool(getattr(self.surrogate, "is_normalized_density", False))
        has_res_basis = getattr(self.surrogate, "residual_surrogate", None) is not None
        if is_flow and not has_res_basis:
            # Normalized flow density q_phi integrates to 1.0 identically (log Z_tilde = 0.0)
            y_surr = self.surrogate.log_prob(u_arr)
            log_z_ris_base = 0.0
            eff_surr_err = 0.0
        else:
            y_surr = self.surrogate.evaluate(u_arr)
            log_z_ris_base = log_z_surr
            eff_surr_err = log_z_surr_err
        raw_log_w = y_surr - y_arr
        m = len(raw_log_w)

        smoothed_log_w, pareto_k = psis_smooth_log_weights(raw_log_w)
        pareto_k_val = float(pareto_k) if np.isfinite(pareto_k) else 0.0

        if method_lower == "psis_ris":
            active_log_w = smoothed_log_w
        else:
            active_log_w = raw_log_w
            if np.isfinite(pareto_k) and pareto_k >= 0.7:
                msg = (
                    f"RIS importance weights exhibit heavy upper tail (Pareto k = {pareto_k:.2f} >= 0.7), "
                    "indicating potentially infinite variance. Consider method='psis_ris', "
                    "'truncated_ris', or 'bridge'."
                )
                self._logger.warning(msg)
                warnings.warn(msg, UserWarning, stacklevel=2)

        log_mean_w = float(logsumexp(active_log_w) - math.log(m))
        log_z = float(log_z_ris_base - log_mean_w)

        norm_w = np.exp(active_log_w - log_mean_w)
        iact_w = chain_aware_iact(norm_w, n_chains=n_chains)
        if m > 1:
            rel_std = float(np.std(norm_w, ddof=1))
            log_z_mc_err = float(rel_std * math.sqrt(iact_w / m))
        else:
            log_z_mc_err = 0.0
        log_z_err = float(math.hypot(log_z_mc_err, eff_surr_err))

        diags = {
            "method": method_lower,
            "surrogate_method": surrogate_method,
            "log_z_surrogate": log_z_surr,
            "log_z_surrogate_err": float(eff_surr_err),
            "log_z_mc_err": float(log_z_mc_err),
            "pareto_k": pareto_k_val,
            "ess_weights": float(weight_ess(active_log_w)),
            "iact_weights": float(iact_w),
            "n_extra_evals": 0,
        }
        if return_diagnostics:
            return log_z, log_z_err, diags
        return log_z, log_z_err

    def sample(
        self,
        num_samples,
        max_iters=100,
        method="auto",
        proposal_std=0.02,
        hmc_steps=10,
        step_size=0.01,
        mass_diag=None,
        tau_Z=1e-3,
        tau_alpha=1e-3,
        tau_R2=0.95,
        patience_window=5,
        expansion_patience=5,
        n_jobs=1,
        resample_uniform=True,
        resample_fraction=0.05,
        max_uniform_samples=None,
        uniform_pool_strategy="hybrid",
        leverage_fraction=0.75,
        # Production sampling parameters (Unified Workflow)
        num_steps=None,
        initial_state=None,
        burn_in=0,
        thinning=1,
        tune=True,
        n_chains=None,
        return_chains=False,
        seed=None,
        # Sparse / Adaptive / Active Subspace options
        fit_method="ridge",
        lmbda_l1=None,
        lasso_selection="loo",
        prune_basis=False,
        prune_tol=1e-8,
        expansion_strategy="auto",
        expansion_max_add=20,
        expansion_max_interaction=2,
        max_basis_degree=None,
        adapt_subspace=False,
        subspace_method="auto",
        subspace_update_interval=5,
        adapt_mcmc_steps=None,
        initial_beta=1.0,
        tempering_iters=0,
        de_jump_prob=0.0,
        prod_de_jump_prob=0.0,
        pool=None,
    ):
        """
        Unified entry point for the BASILAR (Bayesian-Aitchisonian Sampler and Integrator with Log-surrogate Adaptive Regression).

        This method integrates the entire adaptive MCMC workflow:
        1. Runs the dynamic adaptation loop to fit the surrogate basis and tune the proposal parameters.
        2. Seamlessly transitions to the production phase using the calibrated surrogate and tuned parameters.

        To maintain 100% backward compatibility:
        - If `num_steps` is None (default), it runs only the adaptation phase and returns the history.
        - If `num_steps` is provided (e.g. 500), it runs both adaptation and production phases, and returns
          a tuple of `(samples, target_values)`.

        Parameters:
            num_samples (int): Size of the adaptation pool N (number of parallel chains in adaptation).
            max_iters (int): Maximum number of adaptation iterations.
            method (str): 'hmc' or 'mala'.
            proposal_std (float): Standard deviation of proposal noise / MALA step size.
            hmc_steps (int): Number of leapfrog steps for HMC.
            step_size (float): Leapfrog step size for HMC.
            mass_diag (numpy.ndarray, optional): Mass matrix diagonal elements.
            tau_Z (float): Relative log-evidence convergence tolerance.
            tau_alpha (float): Relative coefficients convergence tolerance.
            tau_R2 (float): Minimum R2 score tolerance for surrogate fit.
            patience_window (int): Patience window size W for convergence.
            expansion_patience (int): Number of low R2 steps before expanding the basis.
            n_jobs (int): Number of parallel processes to use.
            resample_uniform (bool): Whether to draw fresh uniform samples at each adaptation iteration.
            num_steps (int, optional): If provided, runs production MCMC and returns (samples, target_values).
                                       If None, runs only adaptation and returns the history.
            initial_state (numpy.ndarray, optional): Starting position in [0, 1]^N for production chains.
            burn_in (int): Number of warmup steps to discard from the beginning of each production chain.
            thinning (int): Thinning factor for production sampling.
            tune (bool): Adaptively tune step_size/proposal_std during production warmup.
            n_chains (int, optional): Number of parallel production chains. Defaults to n_jobs.
            return_chains (bool): If True, returns production samples in shape (n_chains, num_steps, N).

        Returns:
            list or tuple: If num_steps is None, returns the adaptation history (list of dicts).
                           If num_steps is provided, returns (samples, target_values).
        """
        if seed is not None:
            run_rng = np.random.default_rng(seed)
            fit_seed = int(run_rng.integers(0, 2**31 - 1))
            prod_seed = int(run_rng.integers(0, 2**31 - 1))
        else:
            fit_seed = None
            prod_seed = None

        # Reuse a single worker pool across adaptation and production when n_jobs > 1
        if pool is not None:
            shared_pool_ctx = nullcontext(pool)
        elif n_jobs == -1 or (n_jobs is not None and int(n_jobs) > 1):
            shared_pool_ctx = self.parallel_pool(n_jobs)
        else:
            shared_pool_ctx = nullcontext(None)

        with shared_pool_ctx as shared_pool:
            # Step 1: Run adaptation/calibration to fit the surrogate and tune parameters.
            self.fit_surrogate(
                num_samples=num_samples,
                max_iters=max_iters,
                method=method,
                proposal_std=proposal_std,
                hmc_steps=hmc_steps,
                step_size=step_size,
                mass_diag=mass_diag,
                tau_Z=tau_Z,
                tau_alpha=tau_alpha,
                tau_R2=tau_R2,
                patience_window=patience_window,
                expansion_patience=expansion_patience,
                n_jobs=n_jobs,
                resample_uniform=resample_uniform,
                resample_fraction=resample_fraction,
                max_uniform_samples=max_uniform_samples,
                uniform_pool_strategy=uniform_pool_strategy,
                leverage_fraction=leverage_fraction,
                seed=fit_seed,
                fit_method=fit_method,
                lmbda_l1=lmbda_l1,
                lasso_selection=lasso_selection,
                prune_basis=prune_basis,
                prune_tol=prune_tol,
                expansion_strategy=expansion_strategy,
                expansion_max_add=expansion_max_add,
                expansion_max_interaction=expansion_max_interaction,
                max_basis_degree=max_basis_degree,
                adapt_subspace=adapt_subspace,
                subspace_method=subspace_method,
                subspace_update_interval=subspace_update_interval,
                adapt_mcmc_steps=adapt_mcmc_steps,
                initial_beta=initial_beta,
                tempering_iters=tempering_iters,
                de_jump_prob=de_jump_prob,
                pool=shared_pool,
            )

            # If num_steps is None, preserve backward compatibility and return the history
            if num_steps is None:
                return self.history

            # Step 2: Seamless transition to production using the tuned proposal parameters
            # retrieved from the adaptation phase.
            prod_proposal_std = (
                self.tuned_proposal_std
                if self.tuned_proposal_std is not None
                else proposal_std
            )
            prod_step_size = (
                self.tuned_step_size if self.tuned_step_size is not None else step_size
            )

            return self.sample_production(
                num_steps=num_steps,
                initial_state=initial_state,
                method=method,
                proposal_std=prod_proposal_std,
                hmc_steps=hmc_steps,
                step_size=prod_step_size,
                mass_diag=mass_diag,
                n_chains=n_chains,
                burn_in=burn_in,
                thinning=thinning,
                tune=tune,
                n_jobs=n_jobs,
                return_chains=return_chains,
                seed=prod_seed,
                pool=shared_pool,
                de_jump_prob=prod_de_jump_prob,
            )

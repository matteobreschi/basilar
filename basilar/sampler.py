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
from .surrogate import BaseSurrogate, Surrogate, _MultiFidelitySurrogate
from .basis import FourierBasis, LegendreBasis, HaarBasis, WalshBasis
from .priors import Prior
from .proposal import (
    DualAveragingAdapter,
    Proposal,
    _mh_accept_prob,
    _mh_accept_prob_batch,
    reflect_boundaries,
)

from .parallel import (
    MPICommPool,
    _WORKER_STATE,
    _init_pool_worker,
    create_mp_pool,
    get_available_cpus,
    pool_map,
    resolve_pool_size,
)
from .parallel import (
    _target_batch_chunk_worker,
    _mcmc_adaptation_chunk_worker,
    _mcmc_single_step_cont_chunk_worker,
    _indexed_mcmc_chain_worker,
    _mcmc_chain_worker,
)
from .postprocessing import (
    _maybe_save_history_artifacts as _postproc_save_history_artifacts,
    _save_diagnostics_figure as _postproc_save_diagnostics_figure,
    _save_adaptation_trajectories_figure as _postproc_save_adaptation_trajectories_figure,
    _maybe_save_production_artifacts as _postproc_save_production_artifacts,
    _save_production_trajectory_figure as _postproc_save_production_trajectory_figure,
    _save_corner_plot as _postproc_save_corner_plot,
)
from .adaptation import (
    assess_multimodality as _adapt_assess_multimodality,
    _prune_uniform_pool as _adapt_prune_uniform_pool,
    _adapt_mass_diag as _adapt_adapt_mass_diag,
    _adapt_inv_mass_matrix as _adapt_adapt_inv_mass_matrix,
    _resolve_nuts_max_tree_depth as _adapt_resolve_nuts_max_tree_depth,
    _resolve_mass_matrix_type as _adapt_resolve_mass_matrix_type,
    _acquire_epistemic_anchors as _adapt_acquire_epistemic_anchors,
    _compute_fit_metrics as _adapt_compute_fit_metrics,
)
from .evidence import (
    _safe_cholesky_factor as _ev_safe_cholesky_factor,
    _split_evidence_folds as _ev_split_evidence_folds,
    _get_detected_modes as _ev_get_detected_modes,
    _fit_logit_gmm as _ev_fit_logit_gmm,
    _estimate_evidence_truncated_ris as _ev_estimate_evidence_truncated_ris,
    _estimate_evidence_bridge as _ev_estimate_evidence_bridge,
    _estimate_evidence_forward_is as _ev_estimate_evidence_forward_is,
    estimate_evidence as _ev_estimate_evidence,
)


class Sampler:
    """
    BASILAR (Bayesian-Aitchisonian Sampler and Integrator with Log-surrogate Adaptive Regression)
    for exact sampling from target log-likelihoods on [0, 1]^N using adaptive orthogonal basis surrogates.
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
        low_fidelity_log_likelihood=None,
        low_fidelity_grad=None,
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
        self.tuned_mass_diag = None
        self.tuned_inv_mass = None
        self.last_multimodality_info = None
        self._last_soft_floor_active = False
        self._last_effective_clip_range = None
        self._last_estimated_dkl = 0.0

        if prior is not None:
            if not isinstance(prior, Prior):
                raise TypeError("prior must be an instance of Prior")
            self.prior = prior
        else:
            self.prior = Prior(dim=self.dimension)

        self.low_fidelity_log_likelihood = low_fidelity_log_likelihood
        self.low_fidelity_grad = low_fidelity_grad
        if low_fidelity_log_likelihood is not None:
            self.surrogate = _MultiFidelitySurrogate(
                base_surrogate=self.surrogate,
                prior=self.prior,
                low_fidelity_log_likelihood=low_fidelity_log_likelihood,
                low_fidelity_grad=low_fidelity_grad,
                vectorized=self.vectorized,
            )

    def _resolve_sampling_method(self, method):
        """Resolve 'auto' sampling method and validate surrogate/boundary compatibility."""
        is_flow = bool(getattr(self.surrogate, "is_normalized_density", False))
        is_per = getattr(self.prior, "is_periodic", None)
        has_periodic = bool(is_per is not None and np.any(is_per))

        if method is None or str(method).lower() == "auto":
            if is_flow:
                if has_periodic:
                    flow_per = getattr(self.surrogate, "periodic_mask", None)
                    prior_per = np.asarray(is_per, dtype=bool)
                    if flow_per is not None and np.array_equal(
                        np.asarray(flow_per, dtype=bool), prior_per
                    ):
                        return "hybrid_flow"
                    return "hmc"
                return "hybrid_flow"
            return "hmc"

        method_lower = str(method).lower()
        if (
            method_lower in ("imh", "neutra_hmc", "hybrid_flow", "neutra_nuts")
            and not is_flow
        ):
            raise ValueError(
                f"Sampling method '{method}' requires a normalized density surrogate (FlowSurrogate)."
            )
        if (
            method_lower in ("neutra_hmc", "hybrid_flow", "neutra_nuts")
            and has_periodic
        ):
            flow_per = getattr(self.surrogate, "periodic_mask", None)
            prior_per = np.asarray(is_per, dtype=bool)
            if flow_per is None or not np.array_equal(
                np.asarray(flow_per, dtype=bool), prior_per
            ):
                raise ValueError(
                    f"Sampling method '{method}' requires FlowSurrogate(boundaries=...) "
                    "matching prior.boundaries on periodic coordinates; "
                    "otherwise use method='hmc', 'mala', 'surrogate_nuts', or 'imh'."
                )
        if method_lower == "surrogate_nuts" and not is_flow:
            b_cls = (
                self.surrogate.basis.__class__.__name__
                if self.surrogate.basis is not None
                else ""
            )
            if b_cls in ("HaarBasis", "WalshBasis"):
                raise ValueError(
                    f"Sampling method 'surrogate_nuts' requires smooth surrogate gradients, "
                    f"which are zero almost everywhere for {b_cls}."
                )
        if method_lower not in (
            "hmc",
            "mala",
            "imh",
            "neutra_hmc",
            "hybrid_flow",
            "surrogate_nuts",
            "neutra_nuts",
        ):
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
        """Persist adaptation artifacts when output_directory is configured."""
        return _postproc_save_history_artifacts(self)

    def _save_diagnostics_figure(self, filepath):
        return _postproc_save_diagnostics_figure(self, filepath)

    def _save_adaptation_trajectories_figure(self, filepath):
        return _postproc_save_adaptation_trajectories_figure(self, filepath)

    def _maybe_save_production_artifacts(self, samples, target_values):
        """Persist production posterior samples and plots when output_directory is set."""
        return _postproc_save_production_artifacts(self, samples, target_values)

    def _save_production_trajectory_figure(self, samples, filepath):
        return _postproc_save_production_trajectory_figure(self, samples, filepath)

    def _save_corner_plot(self, samples, filepath):
        return _postproc_save_corner_plot(self, samples, filepath)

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
                    vals = np.asarray(
                        self.log_likelihood(theta_batch), dtype=float
                    ).ravel()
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

    def _de_mc_step(self, U, y, beta, rng, n_jobs=1, pool=None, mode_active_mask=None):
        """
        Perform one exact Red-Black Differential-Evolution MCMC (DE-MC) global
        mode-jumping step on the walker ensemble U in [0, 1]^N (Ter Braak, 2006).

        For N >= 4, randomly partitions {0, ..., N-1} into two disjoint halves
        (S1, S2) with |S1|, |S2| >= 2:
          1. Update all m in S1 in parallel using partners (r1, r2) from frozen S2.
          2. Update all m in S2 in parallel using partners (r1, r2) from updated S1.
        Each half-step is strictly reversible and preserves the product stationary
        distribution prod_c p(u_c | d) with reflective/periodic boundaries.
        For N == 3, falls back to an exact randomized sequential scan.
        """
        N, dim = U.shape
        if N < 3:
            return U.copy(), y.copy(), 1.0

        boundaries = getattr(self.prior, "boundaries", None)
        gamma_stretch = 2.38 / math.sqrt(2.0 * dim)
        U_next = U.copy()
        y_next = y.copy()
        total_acc = 0

        mask_arr = None
        if mode_active_mask is not None:
            cand = np.asarray(mode_active_mask, dtype=bool).ravel()
            if cand.shape == (dim,) and 0 < int(np.sum(cand)) < dim:
                mask_arr = cand

        def _update_subset(active_idx, donor_idx):
            n_act = len(active_idx)
            n_don = len(donor_idx)
            U_prop = np.empty((n_act, dim), dtype=float)
            for i, m in enumerate(active_idx):
                # Draw two distinct partner indices strictly from the frozen donor subset
                pair = rng.choice(n_don, size=2, replace=False)
                r1 = donor_idx[int(pair[0])]
                r2 = donor_idx[int(pair[1])]
                is_mode_hop = float(rng.uniform(0.0, 1.0)) < 0.35
                gamma = 1.0 if is_mode_hop else gamma_stretch
                delta = gamma * (U_next[r1] - U_next[r2])
                eps = rng.normal(0.0, 1e-4, size=dim)
                if is_mode_hop:
                    if mask_arr is not None and float(rng.uniform(0.0, 1.0)) < 0.75:
                        # Frozen-mode-guided blockwise mode swap (preserves unimodal axes exactly)
                        delta = np.where(mask_arr, delta, 0.0)
                        eps = np.where(mask_arr, eps, 0.0)
                    elif dim >= 4 and float(rng.uniform(0.0, 1.0)) < 0.5:
                        # Independent random block crossover (Ter Braak & Vrugt, 2008)
                        k_sub = int(rng.integers(2, min(dim, 4) + 1))
                        sub_idx = rng.choice(dim, size=k_sub, replace=False)
                        cr_mask = np.zeros(dim, dtype=bool)
                        cr_mask[sub_idx] = True
                        delta = np.where(cr_mask, delta, 0.0)
                        eps = np.where(cr_mask, eps, 0.0)
                u_cand = U_next[m] + delta + eps
                U_prop[i] = Proposal.apply_boundaries(u_cand, boundaries=boundaries)

            y_prop = self._evaluate_target_batch(U_prop, n_jobs=n_jobs, pool=pool)
            log_alpha = beta * (y_prop - y_next[active_idx])
            acc_mask = np.log(rng.uniform(0.0, 1.0, size=n_act)) < log_alpha
            acc_idx = active_idx[acc_mask]
            U_next[acc_idx] = U_prop[acc_mask]
            y_next[acc_idx] = y_prop[acc_mask]
            return int(np.sum(acc_mask))

        if N >= 4:
            perm = rng.permutation(N)
            mid = N // 2
            s1, s2 = perm[:mid], perm[mid:]
            total_acc += _update_subset(s1, s2)
            total_acc += _update_subset(s2, s1)
        else:
            # Exact randomized sequential scan for N == 3
            for m in rng.permutation(N):
                donors = np.array([j for j in range(N) if j != m], dtype=int)
                total_acc += _update_subset(np.array([m], dtype=int), donors)

        return U_next, y_next, float(total_acc) / float(N)

    def assess_multimodality(self, samples=None, n_probe=512, barrier_points=17):
        return _adapt_assess_multimodality(
            self, samples=samples, n_probe=n_probe, barrier_points=barrier_points
        )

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
        jitter_steps=False,
        max_tree_depth=6,
        inv_mass_matrix=None,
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
        use_snap_obj = (
            is_flow
            or (not hasattr(self.surrogate, "fit_ridge"))
            or hasattr(self.surrogate, "low_fidelity_log_likelihood")
        )
        snap_arg = (
            self.surrogate.get_snapshot() if use_snap_obj else self.surrogate.basis
        )
        alpha_arg = None if use_snap_obj else self.surrogate.alpha
        boundaries = getattr(self.prior, "boundaries", None)

        U_ens = np.asarray(initial_states, dtype=float).copy()
        y_ens = self._evaluate_target_batch(U_ens, n_jobs=n_jobs, pool=pool)

        if method in ("surrogate_nuts", "neutra_nuts"):
            target_accept = 0.80
        elif method == "mala":
            target_accept = 0.50
        else:
            target_accept = 0.65
        step_sizes = np.full(n_chains, float(step_size), dtype=float)
        prop_stds = np.full(n_chains, float(proposal_std), dtype=float)
        da_adapters = (
            [
                DualAveragingAdapter(
                    float(prop_stds[c]) if method == "mala" else float(step_sizes[c]),
                    target_accept=target_accept,
                )
                for c in range(n_chains)
            ]
            if (tune and burn_in > 0 and method != "imh")
            else None
        )

        total_steps = burn_in + num_steps * thinning
        all_samples = np.empty((n_chains, num_steps, dim), dtype=float)
        all_y = np.empty((n_chains, num_steps), dtype=float)
        prod_accepts = 0.0
        prod_steps = num_steps * thinning
        n_de_steps = 0
        sqrt_mass = np.sqrt(mass_diag)
        surr_grad_basis = (
            (lambda u_in: self.surrogate.gradient(u_in, pool=None))
            if (not is_flow)
            else None
        )

        # Frozen-surrogate-guided active-coordinate mask for blockwise mode swaps
        mode_active_mask = None
        mm_info = getattr(self, "last_multimodality_info", None)
        if (
            isinstance(mm_info, dict)
            and mm_info.get("is_multimodal", False)
            and len(mm_info.get("modes", [])) >= 2
        ):
            modes_arr = np.asarray(mm_info["modes"], dtype=float)
            if modes_arr.ndim == 2 and modes_arr.shape[1] == dim:
                spread = np.ptp(modes_arr, axis=0)
                max_sp = float(np.max(spread))
                if max_sp > 0.05:
                    cand_mask = spread >= 0.25 * max_sp
                    if 0 < int(np.sum(cand_mask)) < dim:
                        mode_active_mask = cand_mask

        for step in range(total_steps):
            is_warmup = step < burn_in
            do_de = float(rng.uniform(0.0, 1.0)) < de_jump_prob

            if do_de:
                U_ens, y_ens, acc_rate = self._de_mc_step(
                    U_ens,
                    y_ens,
                    beta=1.0,
                    rng=rng,
                    n_jobs=n_jobs,
                    pool=pool,
                    mode_active_mask=mode_active_mask,
                )
                n_de_steps += 1
                if not is_warmup:
                    prod_accepts += acc_rate * n_chains
            else:
                seeds = rng.integers(0, 2**31 - 1, size=n_chains).tolist()
                acc_vec = np.zeros(n_chains, dtype=float)
                accept_prob_vec = np.zeros(n_chains, dtype=float)
                local_step_mask = np.ones(n_chains, dtype=bool)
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
                            bool(jitter_steps),
                            int(max_tree_depth),
                            inv_mass_matrix,
                        )
                        for c in range(n_chains)
                    ]
                    chunk_bounds = np.array_split(np.arange(n_chains), n_chunks)
                    chunk_args = [
                        (p_arg, b_arg, a_arg, l_arg, [specs[i] for i in cb])
                        for cb in chunk_bounds
                    ]
                    chunk_results = pool_map(
                        pool, _mcmc_single_step_cont_chunk_worker, chunk_args
                    )
                    worker_results = [it for sub in chunk_results for it in sub]
                    for c, (u_c, y_c, r_c, ap_c, used_loc) in enumerate(worker_results):
                        U_ens[c] = u_c
                        y_ens[c] = y_c
                        acc_vec[c] = float(r_c)
                        accept_prob_vec[c] = float(ap_c)
                        local_step_mask[c] = bool(used_loc)
                elif (
                    (not is_flow)
                    and method in ("hmc", "mala")
                    and inv_mass_matrix is None
                ):
                    chain_rngs = [np.random.default_rng(s) for s in seeds]
                    if method == "hmc":
                        P_init = np.array(
                            [cr.normal(0.0, sqrt_mass) for cr in chain_rngs],
                            dtype=float,
                        )
                        n_steps_vec = None
                        if jitter_steps and hmc_steps > 1:
                            low = max(1, int(math.ceil(0.5 * hmc_steps)))
                            n_steps_vec = np.array(
                                [
                                    int(cr.integers(low, hmc_steps + 1))
                                    for cr in chain_rngs
                                ],
                                dtype=int,
                            )
                        U_prop, K_curr, K_prop = Proposal.propose_hmc_batched(
                            U_ens,
                            surr_grad_basis,
                            dim,
                            mass_diag,
                            hmc_steps,
                            step_sizes,
                            boundaries=boundaries,
                            P_curr=P_init,
                            hmc_steps_per_walker=n_steps_vec,
                        )
                        y_prop = self._evaluate_target_batch(
                            U_prop, n_jobs=1, pool=None
                        )
                        log_alpha_mh = (y_prop - y_ens) - (K_prop - K_curr)
                    else:
                        noise_init = np.array(
                            [cr.normal(0.0, 1.0, size=dim) for cr in chain_rngs],
                            dtype=float,
                        )
                        U_prop, lq_prop_curr, lq_curr_prop = (
                            Proposal.propose_mala_batched(
                                U_ens,
                                surr_grad_basis,
                                dim,
                                prop_stds,
                                boundaries=boundaries,
                                noise=noise_init,
                            )
                        )
                        valid_m = np.isfinite(lq_curr_prop)
                        y_prop = y_ens.copy()
                        log_alpha_mh = np.full(n_chains, -np.inf, dtype=float)
                        if np.any(valid_m):
                            y_v = self._evaluate_target_batch(
                                U_prop[valid_m], n_jobs=1, pool=None
                            )
                            y_prop[valid_m] = y_v
                            log_alpha_mh[valid_m] = (
                                (y_v - y_ens[valid_m])
                                + lq_curr_prop[valid_m]
                                - lq_prop_curr[valid_m]
                            )
                    accept_prob_vec = _mh_accept_prob_batch(log_alpha_mh)
                    u_acc = np.array(
                        [cr.uniform(0.0, 1.0) for cr in chain_rngs], dtype=float
                    )
                    acc_mask = np.log(u_acc) < log_alpha_mh
                    U_ens[acc_mask] = U_prop[acc_mask]
                    y_ens[acc_mask] = y_prop[acc_mask]
                    acc_vec = acc_mask.astype(float)
                else:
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
                            bool(jitter_steps),
                            int(max_tree_depth),
                            inv_mass_matrix,
                        )
                        for c in range(n_chains)
                    ]
                    worker_results = _mcmc_single_step_cont_chunk_worker(
                        (self.prior, snap_arg, alpha_arg, self.log_likelihood, specs)
                    )
                    for c, (u_c, y_c, r_c, ap_c, used_loc) in enumerate(worker_results):
                        U_ens[c] = u_c
                        y_ens[c] = y_c
                        acc_vec[c] = float(r_c)
                        accept_prob_vec[c] = float(ap_c)
                        local_step_mask[c] = bool(used_loc)

                if is_warmup and da_adapters is not None:
                    for c in range(n_chains):
                        if local_step_mask[c]:
                            new_sz = da_adapters[c].update(float(accept_prob_vec[c]))
                            if method in (
                                "hmc",
                                "neutra_hmc",
                                "hybrid_flow",
                                "surrogate_nuts",
                                "neutra_nuts",
                            ):
                                step_sizes[c] = new_sz
                            elif method == "mala":
                                prop_stds[c] = new_sz
                if not is_warmup:
                    prod_accepts += float(np.sum(acc_vec))

            if is_warmup and step == burn_in - 1 and da_adapters is not None:
                for c in range(n_chains):
                    if da_adapters[c].m > 0:
                        locked_sz = da_adapters[c].final_step_size()
                        if method in (
                            "hmc",
                            "neutra_hmc",
                            "hybrid_flow",
                            "surrogate_nuts",
                            "neutra_nuts",
                        ):
                            step_sizes[c] = locked_sz
                        elif method == "mala":
                            prop_stds[c] = locked_sz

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
        return _adapt_prune_uniform_pool(
            self,
            U_init,
            y_init,
            U_mcmc,
            max_size,
            strategy=strategy,
            leverage_fraction=leverage_fraction,
            pool=pool,
        )

    @staticmethod
    def _adapt_mass_diag(U, eta=0.05, min_var=1e-6, max_var=1.0):
        return _adapt_adapt_mass_diag(U, eta=eta, min_var=min_var, max_var=max_var)

    @staticmethod
    def _adapt_inv_mass_matrix(U, shrinkage=0.05, min_var=1e-6):
        return _adapt_adapt_inv_mass_matrix(U, shrinkage=shrinkage, min_var=min_var)

    def _resolve_nuts_max_tree_depth(
        self, max_tree_depth="auto", residual_std=None, in_adaptation=False
    ):
        return _adapt_resolve_nuts_max_tree_depth(
            self,
            max_tree_depth=max_tree_depth,
            residual_std=residual_std,
            in_adaptation=in_adaptation,
        )

    def _resolve_mass_matrix_type(self, mass_matrix_type, method):
        return _adapt_resolve_mass_matrix_type(self, mass_matrix_type, method)

    def _acquire_epistemic_anchors(
        self, U_init, U_mcmc, m_new, rng, gamma=0.25, pool=None
    ):
        return _adapt_acquire_epistemic_anchors(
            self, U_init, U_mcmc, m_new, rng, gamma=gamma, pool=pool
        )

    @staticmethod
    def _compute_fit_metrics(y, y_pred, bulk_window_nats=25.0):
        return _adapt_compute_fit_metrics(y, y_pred, bulk_window_nats=bulk_window_nats)

    def fit_surrogate(
        self,
        num_samples,
        max_iters=100,
        method="auto",
        proposal_std=0.02,
        hmc_steps=10,
        step_size=0.01,
        mass_diag=None,
        adapt_mass_matrix=False,
        jitter_steps=False,
        surrogate_clip_range=500.0,
        bulk_weight_gamma=0.0,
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
        max_tree_depth="auto",
        mass_matrix_type="diagonal",
        anchor_acquisition="uniform",
        acquisition_gamma=0.25,
        residual_std_tol=None,
        loo_overfit_guard=True,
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

        # Reset history and stale caches for a fresh adaptation run
        self.history = []
        self.last_multimodality_info = None

        # Initialize proposal tuning trackers with user input
        self.tuned_proposal_std = proposal_std
        self.tuned_step_size = step_size

        eff_mass_type = self._resolve_mass_matrix_type(mass_matrix_type, method)
        user_mass_diag = mass_diag is not None
        if mass_diag is None:
            mass_diag = np.ones(dim, dtype=float)
        else:
            mass_diag = np.asarray(mass_diag, dtype=float)
        self.tuned_mass_diag = mass_diag.copy()
        inv_mass_matrix = np.eye(dim, dtype=float) if eff_mass_type == "dense" else None
        self.tuned_inv_mass = (
            inv_mass_matrix.copy() if inv_mass_matrix is not None else None
        )

        if method in ("surrogate_nuts", "neutra_nuts"):
            target_accept_adapt = 0.80
        elif method == "mala":
            target_accept_adapt = 0.50
        else:
            target_accept_adapt = 0.65
        da_adapt = (
            DualAveragingAdapter(
                proposal_std if method == "mala" else step_size,
                target_accept=target_accept_adapt,
            )
            if method != "imh"
            else None
        )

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
            # Generate N low-discrepancy points in (0, 1)^dim via Owen-scrambled Sobol QMC
            # (falls back to pseudo-random uniform above SciPy's 21201-D Sobol limit).
            if dim <= 21201:
                from scipy.stats import qmc

                sobol_seed = int(rng.integers(0, 2**31 - 1))
                sobol_engine = qmc.Sobol(d=dim, scramble=True, seed=sobol_seed)
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="The balance properties of Sobol' points require n to be a power of 2.",
                        category=UserWarning,
                    )
                    U = np.clip(sobol_engine.random(n=N), 1e-12, 1.0 - 1e-12)
            else:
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
            r2_0, r2_bulk_0, mse, sigma_r_0, sigma_r_all_0 = self._compute_fit_metrics(
                y, y_pred_0
            )
            log_Z = self.surrogate.compute_log_evidence()
            self._last_soft_floor_active = bool(
                getattr(self.surrogate, "_last_soft_floor_active", False)
            )
            self._last_effective_clip_range = None
            self._last_estimated_dkl = 0.0

            self.history.append(
                {
                    "iteration": 0,
                    "samples": U.copy(),
                    "target_values": y.copy(),
                    "coefficients": alpha.copy(),
                    "log_evidence": log_Z,
                    "mse": mse,
                    "r2": r2_0,
                    "r2_bulk": r2_bulk_0,
                    "sigma_r": sigma_r_0,
                    "sigma_r_all": sigma_r_all_0,
                    "acceptance_rate": 1.0,
                    "uniform_pool_size": int(len(U_init)),
                    "basis_size": int(self.surrogate.J),
                    "nnz_coefficients": int(np.sum(np.abs(alpha) > 1e-10)),
                    "beta": float(
                        initial_beta
                        if (tempering_iters > 0 and initial_beta < 1.0)
                        else 1.0
                    ),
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
            consecutive_loo_rejects = 0
            expansion_halted = False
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
                    tempering_iters > 0 and k <= tempering_iters and initial_beta < 1.0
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
                        if (
                            is_flow
                            or (not hasattr(self.surrogate, "fit_ridge"))
                            or hasattr(self.surrogate, "low_fidelity_log_likelihood")
                        ):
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
                        eff_depth_k = (
                            self._resolve_nuts_max_tree_depth(
                                max_tree_depth, in_adaptation=True
                            )
                            if method in ("surrogate_nuts", "neutra_nuts")
                            else 6
                        )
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
                                bool(jitter_steps),
                                int(eff_depth_k),
                                inv_mass_matrix,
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
                                jitter_steps=jitter_steps,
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
                            eff_hmc_steps = int(hmc_steps)
                            if jitter_steps and eff_hmc_steps > 1:
                                low = max(1, int(math.ceil(0.5 * eff_hmc_steps)))
                                eff_hmc_steps = int(
                                    batch_rng.integers(low, eff_hmc_steps + 1)
                                )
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
                                eff_hmc_steps,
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
                                eff_hmc_steps = int(hmc_steps)
                                if jitter_steps and eff_hmc_steps > 1:
                                    low = max(1, int(math.ceil(0.5 * eff_hmc_steps)))
                                    eff_hmc_steps = int(
                                        batch_rng.integers(low, eff_hmc_steps + 1)
                                    )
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
                                    eff_hmc_steps,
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
                elif (
                    not is_flow
                    and method in ("hmc", "mala")
                    and inv_mass_matrix is None
                ):
                    # Batched serial walker evolution for basis surrogates: eliminates
                    # per-walker gradient dispatch and enables true vectorized likelihood calls,
                    # while using per-walker RNG streams for exact serial-vs-parallel reproducibility.
                    walker_rngs = [np.random.default_rng(s) for s in seeds]
                    sqrt_mass = np.sqrt(mass_diag)
                    boundaries = getattr(self.prior, "boundaries", None)
                    surr_grad = (
                        (lambda u_in: beta_k * self.surrogate.gradient(u_in, pool=None))
                        if beta_k != 1.0
                        else (lambda u_in: self.surrogate.gradient(u_in, pool=None))
                    )

                    total_acceptances = 0
                    for _adapt_step in range(n_adapt_steps):
                        U_next = U.copy()
                        y_next = y.copy()

                        if method == "hmc":
                            P_init = np.array(
                                [wr.normal(0.0, sqrt_mass) for wr in walker_rngs],
                                dtype=float,
                            )
                            n_steps_vec = None
                            if jitter_steps and hmc_steps > 1:
                                low = max(1, int(math.ceil(0.5 * hmc_steps)))
                                n_steps_vec = np.array(
                                    [
                                        int(wr.integers(low, hmc_steps + 1))
                                        for wr in walker_rngs
                                    ],
                                    dtype=int,
                                )
                            U_prop, K_curr, K_prop = Proposal.propose_hmc_batched(
                                U,
                                surr_grad,
                                dim,
                                mass_diag,
                                hmc_steps,
                                step_size,
                                boundaries=boundaries,
                                P_curr=P_init,
                                hmc_steps_per_walker=n_steps_vec,
                            )
                            y_prop = self._evaluate_target_batch(
                                U_prop, n_jobs=1, pool=None
                            )
                            log_alpha_mh = beta_k * (y_prop - y) - (K_prop - K_curr)
                        else:
                            noise_init = np.array(
                                [wr.normal(0.0, 1.0, size=dim) for wr in walker_rngs],
                                dtype=float,
                            )
                            U_prop, lq_prop_curr, lq_curr_prop = (
                                Proposal.propose_mala_batched(
                                    U,
                                    surr_grad,
                                    dim,
                                    proposal_std,
                                    boundaries=boundaries,
                                    noise=noise_init,
                                )
                            )
                            valid_m = np.isfinite(lq_curr_prop)
                            y_prop = y.copy()
                            log_alpha_mh = np.full(N, -np.inf, dtype=float)
                            if np.any(valid_m):
                                y_v = self._evaluate_target_batch(
                                    U_prop[valid_m], n_jobs=1, pool=None
                                )
                                y_prop[valid_m] = y_v
                                log_alpha_mh[valid_m] = (
                                    beta_k * (y_v - y[valid_m])
                                    + lq_curr_prop[valid_m]
                                    - lq_prop_curr[valid_m]
                                )

                        u_acc = np.array(
                            [wr.uniform(0.0, 1.0) for wr in walker_rngs],
                            dtype=float,
                        )
                        acc_mask = np.log(u_acc) < log_alpha_mh
                        U_next[acc_mask] = U_prop[acc_mask]
                        y_next[acc_mask] = y_prop[acc_mask]
                        total_acceptances += int(np.sum(acc_mask))
                        U = U_next
                        y = y_next

                    acceptances = total_acceptances / float(n_adapt_steps)
                else:
                    # Prepare arguments for serial MCMC execution
                    use_snap_obj = (
                        is_flow
                        or (not hasattr(self.surrogate, "fit_ridge"))
                        or hasattr(self.surrogate, "low_fidelity_log_likelihood")
                    )
                    snap_arg = (
                        self.surrogate.get_snapshot()
                        if use_snap_obj
                        else self.surrogate.basis
                    )
                    alpha_arg = None if use_snap_obj else self.surrogate.alpha
                    eff_depth_k = (
                        self._resolve_nuts_max_tree_depth(
                            max_tree_depth, in_adaptation=True
                        )
                        if method in ("surrogate_nuts", "neutra_nuts")
                        else 6
                    )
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
                            bool(jitter_steps),
                            int(eff_depth_k),
                            inv_mass_matrix,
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
                    m_new = max(int(N * resample_fraction), 1)
                    if str(anchor_acquisition).strip().lower() == "epistemic":
                        U_unif = self._acquire_epistemic_anchors(
                            U_init,
                            U,
                            m_new=m_new,
                            rng=rng,
                            gamma=acquisition_gamma,
                            pool=pool,
                        )
                    else:
                        U_unif = rng.uniform(0.0, 1.0, size=(m_new, dim))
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
                    and (
                        (
                            self.surrogate.basis is not None
                            and isinstance(self.surrogate.basis, ActiveSubspaceBasis)
                        )
                        or hasattr(self.surrogate, "update_subspace")
                    )
                    and k % max(1, int(subspace_update_interval)) == 0
                    and patience_counter == 0
                ):
                    sub_rank = (
                        self.surrogate.rank
                        if hasattr(self.surrogate, "update_subspace")
                        else self.surrogate.basis.rank
                    )
                    sub_res = discover_active_subspace(
                        U_combined,
                        y_combined,
                        rank=sub_rank,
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
                    if hasattr(self.surrogate, "update_subspace"):
                        self.surrogate.update_subspace(sub_res["W1"])
                    else:
                        self.surrogate.basis.update_subspace(sub_res["W1"])
                        self.basis = self.surrogate.basis
                    subspace_rotated = True

                # Non-circular soft-flooring D_KL safeguard: combine log Z gap with
                # an empirical walker-volume bound so a contaminated log_Z cannot
                # under-adapt eff_clip_range.
                d_kl_logz = (
                    max(0.0, float(np.max(y)) - float(log_Z))
                    if (len(y) > 0 and np.isfinite(log_Z) and np.any(np.isfinite(y)))
                    else 0.0
                )
                d_kl_vol = 0.0
                if len(U) >= dim + 2:
                    try:
                        cov_u = np.atleast_2d(np.cov(U, rowvar=False))
                        sign_u, ld_u = np.linalg.slogdet(
                            2.0 * math.pi * math.e * (cov_u + 1e-10 * np.eye(dim))
                        )
                        if sign_u > 0 and math.isfinite(ld_u):
                            d_kl_vol = max(0.0, -0.5 * float(ld_u))
                    except Exception:
                        d_kl_vol = 0.0
                d_kl_est = min(1e6, max(d_kl_logz, d_kl_vol))
                eff_clip_range = (
                    max(float(surrogate_clip_range), d_kl_est + 10.0)
                    if surrogate_clip_range is not None
                    else None
                )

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
                        U_combined,
                        y_combined,
                        lmbda=self.lmbda,
                        clip_range=eff_clip_range,
                        bulk_weight_gamma=bulk_weight_gamma,
                        pool=pool,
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
                        clip_range=eff_clip_range,
                        bulk_weight_gamma=bulk_weight_gamma,
                        pool=pool,
                    )
                    self.basis = self.surrogate.basis

                self._last_soft_floor_active = bool(
                    getattr(self.surrogate, "_last_soft_floor_active", False)
                )
                self._last_effective_clip_range = eff_clip_range
                self._last_estimated_dkl = float(d_kl_est)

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

                # 3. R2 (raw + bulk-restricted) and scale-free residual spread sigma_r
                # Evaluated once on current MCMC samples (the points we care about)
                y_pred = self.surrogate.evaluate(U, pool=pool)
                r2, r2_bulk, mse, sigma_r, sigma_r_all = self._compute_fit_metrics(
                    y, y_pred
                )

                acc_rate = acceptances / N

                # Dynamic global proposal parameter tuning via Nesterov Dual Averaging
                # (skip on DE-MC iterations so HMC/MALA step size is never distorted)
                if da_adapt is not None and not did_de_jump:
                    new_sz = da_adapt.update(acc_rate)
                    if method in (
                        "hmc",
                        "neutra_hmc",
                        "hybrid_flow",
                        "surrogate_nuts",
                        "neutra_nuts",
                    ):
                        step_size = new_sz
                    elif method == "mala":
                        proposal_std = new_sz

                # Optional diagonal or dense mass-matrix adaptation with variance shrinkage
                if (
                    not user_mass_diag
                    and not is_tempered
                    and method
                    in (
                        "hmc",
                        "neutra_hmc",
                        "hybrid_flow",
                        "surrogate_nuts",
                        "neutra_nuts",
                    )
                    and len(U) >= max(4, dim + 1)
                ):
                    if eff_mass_type == "dense":
                        inv_mass_matrix = self._adapt_inv_mass_matrix(U)
                        mass_diag = 1.0 / np.maximum(np.diag(inv_mass_matrix), 1e-12)
                    elif adapt_mass_matrix:
                        mass_diag = self._adapt_mass_diag(U)

                self.history.append(
                    {
                        "iteration": k,
                        "samples": U.copy(),
                        "target_values": y.copy(),
                        "coefficients": alpha.copy(),
                        "log_evidence": log_Z,
                        "mse": mse,
                        "r2": r2,
                        "r2_bulk": r2_bulk,
                        "sigma_r": sigma_r,
                        "sigma_r_all": sigma_r_all,
                        "acceptance_rate": acc_rate,
                        "uniform_pool_size": int(len(U_init)),
                        "basis_size": int(self.surrogate.J),
                        "nnz_coefficients": int(np.sum(np.abs(alpha) > 1e-10)),
                        "beta": float(beta_k),
                        "de_jump": bool(did_de_jump),
                    }
                )

                self._logger.info(
                    "Iter %d | beta=%.3f | logZ=%.6e | dZ=%.6e | dAlpha=%.6e | R2=%.6f | R2b=%.6f | sigR=%.4f | acc=%.4f | mse=%.6e | J=%d",
                    k,
                    beta_k,
                    log_Z,
                    delta_Z_rel,
                    delta_alpha_rel,
                    r2,
                    r2_bulk,
                    sigma_r,
                    acc_rate,
                    mse,
                    int(self.surrogate.J),
                )

                # --- CHECK DI CONVERGENZA (gated until tempering completes: beta == 1.0) ---
                eff_r2 = r2_bulk if is_flow else r2
                if residual_std_tol is not None:
                    fit_ok = (eff_r2 > tau_R2) or (sigma_r < float(residual_std_tol))
                else:
                    fit_ok = eff_r2 > tau_R2
                if (
                    not is_tempered
                    and delta_Z_rel < tau_Z
                    and delta_alpha_rel < tau_alpha
                    and fit_ok
                ):
                    patience_counter += 1
                else:
                    patience_counter = 0

                if patience_counter >= patience_window:
                    print(f"Convergenza raggiunta all'iterazione {k}.")
                    self._logger.info("Convergence reached at iteration %d", k)
                    break

                # --- CRITERIO DI ESPANSIONE BASE ---
                if (
                    getattr(self.surrogate, "supports_basis_expansion", True)
                    and not expansion_halted
                ):
                    if not fit_ok and patience_counter == 0:
                        iterations_since_expansion += 1
                    else:
                        iterations_since_expansion = 0
                else:
                    iterations_since_expansion = 0

                if (
                    getattr(self.surrogate, "supports_basis_expansion", True)
                    and not expansion_halted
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

                    use_loo_guard = (
                        bool(loo_overfit_guard)
                        and not is_flow
                        and self.basis is not None
                        and hasattr(self.surrogate, "fit_ridge")
                    )
                    old_basis = None
                    old_alpha = None
                    old_j = int(self.surrogate.J)
                    loo_before = float("inf")
                    y_eff_c = None
                    w_eff_c = None
                    if use_loo_guard:
                        from .sparse import compute_blatman_sudret_loo
                        from .surrogate import _apply_soft_floor_and_weights

                        old_basis = self.basis
                        old_alpha = (
                            None
                            if self.surrogate.alpha is None
                            else np.asarray(self.surrogate.alpha, dtype=float).copy()
                        )
                        y_eff_c, w_eff_c = _apply_soft_floor_and_weights(
                            y_combined,
                            clip_range=eff_clip_range,
                            bulk_weight_gamma=bulk_weight_gamma,
                        )
                        loo_before = compute_blatman_sudret_loo(
                            self.basis.evaluate(U_combined, pool=pool),
                            y_eff_c,
                            self.basis.get_gram_matrix(),
                            self.lmbda,
                            weights=w_eff_c,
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
                            aniso_kwargs = dict(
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
                            if hasattr(self.basis, "family_names"):
                                aniso_kwargs["families"] = list(self.basis.family_names)
                            new_basis = self.basis.__class__(**aniso_kwargs)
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

                        if use_loo_guard and int(self.surrogate.J) > old_j:
                            from .sparse import compute_blatman_sudret_loo

                            if int(self.surrogate.J) >= len(U_combined) - 1:
                                self._logger.info(
                                    "LOO overfitting guard: rolling back expansion J=%d -> %d (J >= M-1=%d) and halting further expansion.",
                                    int(self.surrogate.J),
                                    old_j,
                                    len(U_combined) - 1,
                                )
                                self.surrogate.update_basis(old_basis)
                                self.surrogate.alpha = old_alpha
                                self.basis = old_basis
                                expansion_halted = True
                            elif int(self.surrogate.J) > int(0.25 * len(U_combined)):
                                loo_after = compute_blatman_sudret_loo(
                                    self.basis.evaluate(U_combined, pool=pool),
                                    y_eff_c,
                                    self.basis.get_gram_matrix(),
                                    self.lmbda,
                                    weights=w_eff_c,
                                )
                                if (not math.isfinite(loo_after)) or (
                                    math.isfinite(loo_before)
                                    and loo_after > 1.15 * loo_before
                                ):
                                    consecutive_loo_rejects += 1
                                    self._logger.info(
                                        "LOO overfitting guard (%d/2): rolling back expansion J=%d -> %d (LOO %.4e -> %.4e).",
                                        consecutive_loo_rejects,
                                        int(self.surrogate.J),
                                        old_j,
                                        loo_before,
                                        loo_after,
                                    )
                                    self.surrogate.update_basis(old_basis)
                                    self.surrogate.alpha = old_alpha
                                    self.basis = old_basis
                                    if consecutive_loo_rejects >= 2:
                                        expansion_halted = True
                                        self._logger.info(
                                            "LOO overfitting guard: halting further basis expansion after 2 consecutive rejections."
                                        )
                                else:
                                    consecutive_loo_rejects = 0
                    except TypeError as exp_err:
                        self._logger.info(
                            "Skipping automatic basis expansion: %s", exp_err
                        )

                    iterations_since_expansion = 0

                k += 1

            self._maybe_save_history_artifacts()

        if da_adapt is not None and da_adapt.m > 0:
            locked_sz = da_adapt.final_step_size()
            if method in (
                "hmc",
                "neutra_hmc",
                "hybrid_flow",
                "surrogate_nuts",
                "neutra_nuts",
            ):
                step_size = locked_sz
            elif method == "mala":
                proposal_std = locked_sz

        self.tuned_proposal_std = proposal_std
        self.tuned_step_size = step_size
        self.tuned_mass_diag = mass_diag.copy()
        self.tuned_inv_mass = (
            inv_mass_matrix.copy() if inv_mass_matrix is not None else None
        )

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
        jitter_steps=False,
        max_tree_depth="auto",
        mass_matrix_type="diagonal",
        anchor_acquisition="uniform",
        acquisition_gamma=0.25,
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
            tuned_m = getattr(self, "tuned_mass_diag", None)
            mass_diag = (
                np.asarray(tuned_m, dtype=float).copy()
                if tuned_m is not None
                else np.ones(dim)
            )
        else:
            mass_diag = np.asarray(mass_diag, dtype=float)

        eff_mass_type = self._resolve_mass_matrix_type(mass_matrix_type, method)
        if eff_mass_type == "dense":
            tuned_inv = getattr(self, "tuned_inv_mass", None)
            if tuned_inv is not None and tuned_inv.shape == (dim, dim):
                inv_mass_matrix = np.asarray(tuned_inv, dtype=float).copy()
            elif len(self.history) > 0 and len(self.history[-1]["samples"]) >= max(
                4, dim + 1
            ):
                inv_mass_matrix = self._adapt_inv_mass_matrix(
                    self.history[-1]["samples"]
                )
            else:
                inv_mass_matrix = np.eye(dim, dtype=float)
        else:
            inv_mass_matrix = None

        eff_max_depth = (
            self._resolve_nuts_max_tree_depth(max_tree_depth, in_adaptation=False)
            if method in ("surrogate_nuts", "neutra_nuts")
            else 6
        )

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
                    jitter_steps=jitter_steps,
                    max_tree_depth=eff_max_depth,
                    inv_mass_matrix=inv_mass_matrix,
                )
            rates = [mean_rate]
            chains_results = None
        else:
            # Prepare arguments for independent MCMC workers
            use_snap_obj = (
                is_flow
                or (not hasattr(self.surrogate, "fit_ridge"))
                or hasattr(self.surrogate, "low_fidelity_log_likelihood")
            )
            snap_arg = (
                self.surrogate.get_snapshot() if use_snap_obj else self.surrogate.basis
            )
            alpha_arg = None if use_snap_obj else self.surrogate.alpha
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
                        1.0,
                        bool(jitter_steps),
                        int(eff_max_depth),
                        inv_mass_matrix,
                    )
                )

            chains_results = []
            want_pool = n_chains > 1 and (pool is not None or n_jobs > 1)
            did_pool = False

            if want_pool:
                prod_pool_ctx = (
                    nullcontext(pool)
                    if pool is not None
                    else self.parallel_pool(n_jobs)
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
                                        (None, a[1], a[2], None, *a[4:])
                                        for a in args_list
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
                                    chains_results = [
                                        indexed[c] for c in range(n_chains)
                                    ]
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
                if (
                    (not is_flow)
                    and method in ("hmc", "mala")
                    and inv_mass_matrix is None
                    and n_chains > 1
                ):
                    # Lock-step batched serial production for basis surrogates with exact
                    # per-chain RNG draw order (bitwise parity with n_jobs > 1 workers).
                    boundaries = getattr(self.prior, "boundaries", None)
                    sqrt_mass = np.sqrt(mass_diag)
                    surr_grad = lambda u_in: self.surrogate.gradient(u_in, pool=None)
                    chain_rngs = [np.random.default_rng(s) for s in seeds]
                    U_cur = np.asarray(initial_states, dtype=float).copy()
                    y_cur = self._evaluate_target_batch(U_cur, n_jobs=1, pool=None)
                    if method in ("surrogate_nuts", "neutra_nuts"):
                        target_accept = 0.80
                    elif method == "mala":
                        target_accept = 0.50
                    else:
                        target_accept = 0.65
                    step_sizes = np.full(n_chains, float(step_size), dtype=float)
                    prop_stds = np.full(n_chains, float(proposal_std), dtype=float)
                    da_adapters = (
                        [
                            DualAveragingAdapter(
                                (
                                    float(prop_stds[c])
                                    if method == "mala"
                                    else float(step_sizes[c])
                                ),
                                target_accept=target_accept,
                            )
                            for c in range(n_chains)
                        ]
                        if (tune and burn_in > 0)
                        else None
                    )
                    total_steps = burn_in + num_steps * thinning
                    all_samples = np.empty((n_chains, num_steps, dim), dtype=float)
                    all_y = np.empty((n_chains, num_steps), dtype=float)
                    prod_accepts = np.zeros(n_chains, dtype=float)
                    prod_steps = num_steps * thinning

                    for step in range(total_steps):
                        is_warmup = step < burn_in
                        if method == "hmc":
                            P_init = np.array(
                                [cr.normal(0.0, sqrt_mass) for cr in chain_rngs],
                                dtype=float,
                            )
                            n_steps_vec = None
                            if jitter_steps and hmc_steps > 1:
                                low = max(1, int(math.ceil(0.5 * hmc_steps)))
                                n_steps_vec = np.array(
                                    [
                                        int(cr.integers(low, hmc_steps + 1))
                                        for cr in chain_rngs
                                    ],
                                    dtype=int,
                                )
                            U_prop, K_curr, K_prop = Proposal.propose_hmc_batched(
                                U_cur,
                                surr_grad,
                                dim,
                                mass_diag,
                                hmc_steps,
                                step_sizes,
                                boundaries=boundaries,
                                P_curr=P_init,
                                hmc_steps_per_walker=n_steps_vec,
                            )
                            y_prop = self._evaluate_target_batch(
                                U_prop, n_jobs=1, pool=None
                            )
                            log_alpha_mh = (y_prop - y_cur) - (K_prop - K_curr)
                        else:
                            noise_init = np.array(
                                [cr.normal(0.0, 1.0, size=dim) for cr in chain_rngs],
                                dtype=float,
                            )
                            U_prop, lq_prop_curr, lq_curr_prop = (
                                Proposal.propose_mala_batched(
                                    U_cur,
                                    surr_grad,
                                    dim,
                                    prop_stds,
                                    boundaries=boundaries,
                                    noise=noise_init,
                                )
                            )
                            valid_m = np.isfinite(lq_curr_prop)
                            y_prop = y_cur.copy()
                            log_alpha_mh = np.full(n_chains, -np.inf, dtype=float)
                            if np.any(valid_m):
                                y_v = self._evaluate_target_batch(
                                    U_prop[valid_m], n_jobs=1, pool=None
                                )
                                y_prop[valid_m] = y_v
                                log_alpha_mh[valid_m] = (
                                    (y_v - y_cur[valid_m])
                                    + lq_curr_prop[valid_m]
                                    - lq_prop_curr[valid_m]
                                )
                        u_acc = np.array(
                            [cr.uniform(0.0, 1.0) for cr in chain_rngs], dtype=float
                        )
                        acc_mask = np.log(u_acc) < log_alpha_mh
                        U_cur[acc_mask] = U_prop[acc_mask]
                        y_cur[acc_mask] = y_prop[acc_mask]
                        if is_warmup and da_adapters is not None:
                            ap_vec = _mh_accept_prob_batch(log_alpha_mh)
                            for c in range(n_chains):
                                new_sz = da_adapters[c].update(float(ap_vec[c]))
                                if method == "hmc":
                                    step_sizes[c] = new_sz
                                else:
                                    prop_stds[c] = new_sz
                            if step == burn_in - 1:
                                for c in range(n_chains):
                                    if da_adapters[c].m > 0:
                                        locked_sz = da_adapters[c].final_step_size()
                                        if method == "hmc":
                                            step_sizes[c] = locked_sz
                                        else:
                                            prop_stds[c] = locked_sz
                        elif not is_warmup:
                            prod_accepts += acc_mask.astype(float)
                            p_step = step - burn_in
                            if p_step % thinning == 0:
                                idx_out = p_step // thinning
                                all_samples[:, idx_out, :] = U_cur
                                all_y[:, idx_out] = y_cur

                    rates = (
                        (prod_accepts / float(prod_steps)).tolist()
                        if prod_steps > 0
                        else [1.0] * n_chains
                    )
                else:
                    # Serial execution fallback (single chain, flow, or IMH)
                    chains_results = []
                    for args in args_list:
                        chains_results.append(_mcmc_chain_worker(args))

                    all_samples = []
                    all_y = []
                    rates = []
                    for samples, y_vals, rate in chains_results:
                        all_samples.append(samples)
                        all_y.append(y_vals)
                        rates.append(rate)

                    all_samples = np.array(
                        all_samples
                    )  # Shape (n_chains, num_steps, dim)
                    all_y = np.array(all_y)  # Shape (n_chains, num_steps)
            else:
                # Unpack parallel results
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
                r_hat_split = diags.get("r_hat_split", np.nan)
                ess_bulk = diags.get("ess_bulk", np.nan)
                ess_tail = diags.get("ess_tail", np.nan)

                # Format strings for pretty logs
                if dim == 1:
                    self._logger.info(
                        "MCMC Diagnostics: R-hat = %.4f | Split R-hat = %.4f | "
                        "ESS = %.1f (bulk: %.1f, tail: %.1f) | IACT = %.2f",
                        r_hat,
                        r_hat_split,
                        ess,
                        ess_bulk,
                        ess_tail,
                        iact,
                    )
                else:
                    self._logger.info(
                        "MCMC Diagnostics:\n"
                        "  R-hat range:       [%.4f, %.4f] (mean: %.4f)\n"
                        "  Split R-hat range: [%.4f, %.4f] (max: %.4f)\n"
                        "  ESS range:         [%.1f, %.1f] (total: %.1f)\n"
                        "  Bulk-ESS range:    [%.1f, %.1f] (min: %.1f)\n"
                        "  Tail-ESS range:    [%.1f, %.1f] (min: %.1f)\n"
                        "  IACT range:        [%.2f, %.2f] (mean: %.2f)",
                        np.min(r_hat),
                        np.max(r_hat),
                        np.mean(r_hat),
                        np.nanmin(r_hat_split),
                        np.nanmax(r_hat_split),
                        np.nanmax(r_hat_split),
                        np.min(ess),
                        np.max(ess),
                        np.sum(ess),
                        np.nanmin(ess_bulk),
                        np.nanmax(ess_bulk),
                        np.nanmin(ess_bulk),
                        np.nanmin(ess_tail),
                        np.nanmax(ess_tail),
                        np.nanmin(ess_tail),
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

    @staticmethod
    def _safe_cholesky_factor(cov, base_jitter=1e-8):
        return _ev_safe_cholesky_factor(cov, base_jitter=base_jitter)

    def _split_evidence_folds(self, u_arr, y_arr, n_chains, fit_samples=None):
        return _ev_split_evidence_folds(
            self, u_arr, y_arr, n_chains, fit_samples=fit_samples
        )

    def _get_detected_modes(self):
        return _ev_get_detected_modes(self)

    def _fit_logit_gmm(self, u_fit, modes_u, n_em=15, inflate=1.2):
        return _ev_fit_logit_gmm(self, u_fit, modes_u, n_em=n_em, inflate=inflate)

    def _estimate_evidence_truncated_ris(
        self,
        u_arr,
        y_arr,
        n_chains,
        hpd_fraction=0.8,
        n_mc=8192,
        seed=None,
        fit_samples=None,
        cross_fit=True,
    ):
        return _ev_estimate_evidence_truncated_ris(
            self,
            u_arr,
            y_arr,
            n_chains,
            hpd_fraction=hpd_fraction,
            n_mc=n_mc,
            seed=seed,
            fit_samples=fit_samples,
            cross_fit=cross_fit,
        )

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
        fit_samples=None,
        cross_fit=True,
    ):
        return _ev_estimate_evidence_bridge(
            self,
            u_arr,
            y_arr,
            n_chains,
            log_z_surr,
            n_bridge_samples=n_bridge_samples,
            proposal_samples=proposal_samples,
            proposal_target_values=proposal_target_values,
            proposal_log_prob=proposal_log_prob,
            n_jobs=n_jobs,
            seed=seed,
            pool=pool,
            fit_samples=fit_samples,
            cross_fit=cross_fit,
        )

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
        return _ev_estimate_evidence_forward_is(
            self,
            log_z_surr,
            n_is_samples=n_is_samples,
            proposal_samples=proposal_samples,
            proposal_target_values=proposal_target_values,
            proposal_log_prob=proposal_log_prob,
            n_jobs=n_jobs,
            seed=seed,
            pool=pool,
        )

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
        return _ev_estimate_evidence(
            self,
            samples=samples,
            target_values=target_values,
            method=method,
            surrogate_method=surrogate_method,
            return_diagnostics=return_diagnostics,
            hpd_fraction=hpd_fraction,
            n_bridge_samples=n_bridge_samples,
            n_is_samples=n_is_samples,
            proposal_samples=proposal_samples,
            proposal_target_values=proposal_target_values,
            proposal_log_prob=proposal_log_prob,
            n_jobs=n_jobs,
            seed=seed,
            pool=pool,
            n_qmc_replicates=n_qmc_replicates,
            qmc_seed=qmc_seed,
        )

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
        adapt_mass_matrix=False,
        jitter_steps=False,
        surrogate_clip_range=500.0,
        bulk_weight_gamma=0.0,
        max_tree_depth="auto",
        mass_matrix_type="diagonal",
        anchor_acquisition="uniform",
        acquisition_gamma=0.25,
        residual_std_tol=None,
        loo_overfit_guard=True,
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
                adapt_mass_matrix=adapt_mass_matrix,
                jitter_steps=jitter_steps,
                surrogate_clip_range=surrogate_clip_range,
                bulk_weight_gamma=bulk_weight_gamma,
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
                max_tree_depth=max_tree_depth,
                mass_matrix_type=mass_matrix_type,
                anchor_acquisition=anchor_acquisition,
                acquisition_gamma=acquisition_gamma,
                residual_std_tol=residual_std_tol,
                loo_overfit_guard=loo_overfit_guard,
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
                jitter_steps=jitter_steps,
                max_tree_depth=max_tree_depth,
                mass_matrix_type=mass_matrix_type,
                anchor_acquisition=anchor_acquisition,
                acquisition_gamma=acquisition_gamma,
            )

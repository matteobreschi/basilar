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
        ) = spec[:14]
        jitter_steps = bool(spec[14]) if len(spec) >= 15 else False
        max_tree_depth = (
            int(spec[15]) if len(spec) >= 16 and spec[15] is not None else 6
        )
        inv_mass_matrix = spec[16] if len(spec) >= 17 else None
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
                    jitter_steps,
                    max_tree_depth,
                    inv_mass_matrix,
                )
            )
        )
    return results


def _mcmc_single_step_cont_chunk_worker(args):
    """
    Chunked single-step worker for parallel production DE-MC local steps.
    Returns `(u_next, y_next, accepted_flag, accept_prob, used_local_step)` per
    chain so warmup Dual Averaging uses exact continuous acceptance probabilities
    without altering `_mcmc_chain_worker`'s 3-tuple return contract.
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
    if hasattr(basis, "_get_eval_flow"):
        basis._get_eval_flow(single_thread=True)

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

    def _raw_surrogate_val_and_grad(u):
        if alpha is None and hasattr(basis, "evaluate") and hasattr(basis, "gradient"):
            return float(basis.evaluate(u)), basis.gradient(u)
        if hasattr(basis, "evaluate") and hasattr(basis, "contract_gradient"):
            return float(np.dot(basis.evaluate(u), alpha)), basis.contract_gradient(
                u, alpha
            )
        val_phi = basis.evaluate(u)
        grad_phi = basis.gradient(u)
        return float(np.dot(alpha, val_phi)), np.dot(alpha, grad_phi)

    boundaries = getattr(prior, "boundaries", None)
    results = []
    for spec in chain_specs:
        (
            _chain_id,
            _num_steps,
            _burn_in,
            _thinning,
            initial_state,
            method,
            proposal_std,
            hmc_steps,
            step_size,
            mass_diag,
            _tune,
            seed,
            initial_target_value,
            beta,
        ) = spec[:14]
        jitter_steps = bool(spec[14]) if len(spec) >= 15 else False
        max_tree_depth = (
            int(spec[15]) if len(spec) >= 16 and spec[15] is not None else 6
        )
        inv_mass_matrix = spec[16] if len(spec) >= 17 else None
        beta = float(beta)
        rng = (
            np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        )
        dim = len(mass_diag)
        u_curr = initial_state.copy()
        if initial_target_value is not None:
            y_curr = initial_target_value
        else:
            y_curr = log_likelihood(prior.map_u_to_theta(u_curr))

        surrogate_grad = (
            (lambda u: beta * _raw_surrogate_grad(u))
            if beta != 1.0
            else _raw_surrogate_grad
        )
        method_lower = method.lower()
        step_mode = method_lower
        if method_lower == "hybrid_flow":
            step_mode = "imh" if float(rng.uniform(0.0, 1.0)) < 0.20 else "neutra_hmc"

        inner_acc_prob = None
        if step_mode == "hmc":
            if inv_mass_matrix is not None:
                u_prop, K_curr, K_prop = Proposal.propose_hmc_dense(
                    u_curr,
                    surrogate_grad,
                    dim,
                    inv_mass_matrix,
                    hmc_steps,
                    step_size,
                    boundaries=boundaries,
                    rng=rng,
                    jitter_steps=jitter_steps,
                )
            else:
                u_prop, K_curr, K_prop = Proposal.propose_hmc(
                    u_curr,
                    surrogate_grad,
                    dim,
                    mass_diag,
                    hmc_steps,
                    step_size,
                    boundaries=boundaries,
                    rng=rng,
                    jitter_steps=jitter_steps,
                )
            if not math.isfinite(K_prop):
                y_prop = y_curr
                log_alpha_mh = -np.inf
            else:
                y_prop = log_likelihood(prior.map_u_to_theta(u_prop))
                log_alpha_mh = beta * (y_prop - y_curr) - (K_prop - K_curr)
        elif step_mode == "surrogate_nuts":
            (
                u_prop,
                surr_curr,
                surr_prop,
                mean_tree_acc,
                _t_depth,
                _n_leap,
                _div,
            ) = Proposal.propose_surrogate_nuts(
                u_curr,
                _raw_surrogate_val_and_grad,
                dim,
                mass_diag,
                step_size,
                max_tree_depth=max_tree_depth,
                boundaries=boundaries,
                beta=beta,
                rng=rng,
                inv_mass_matrix=inv_mass_matrix,
            )
            inner_acc_prob = float(mean_tree_acc)
            if np.array_equal(u_prop, u_curr):
                y_prop = y_curr
                log_alpha_mh = 0.0
            else:
                y_prop = log_likelihood(prior.map_u_to_theta(u_prop))
                log_alpha_mh = beta * ((y_prop - surr_prop) - (y_curr - surr_curr))
        elif step_mode == "neutra_nuts":
            (
                u_prop,
                lq_curr,
                lq_prop,
                lres_curr,
                lres_prop,
                mean_tree_acc,
                _t_depth,
                _n_leap,
                _div,
            ) = Proposal.propose_neutra_nuts(
                u_curr,
                basis,
                dim,
                mass_diag,
                step_size,
                max_tree_depth=max_tree_depth,
                rng=rng,
                inv_mass_matrix=inv_mass_matrix,
            )
            inner_acc_prob = float(mean_tree_acc)
            if np.array_equal(u_prop, u_curr):
                y_prop = y_curr
                log_alpha_mh = 0.0
            else:
                y_prop = log_likelihood(prior.map_u_to_theta(u_prop))
                log_alpha_mh = (beta * y_prop - lq_prop - lres_prop) - (
                    beta * y_curr - lq_curr - lres_curr
                )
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
                y_prop = log_likelihood(prior.map_u_to_theta(u_prop))
                log_alpha_mh = (
                    beta * (y_prop - y_curr) + log_q_curr_prop - log_q_prop_curr
                )
        elif step_mode == "imh":
            u_prop, lq_curr, lq_prop = Proposal.propose_imh(u_curr, basis, rng=rng)
            y_prop = log_likelihood(prior.map_u_to_theta(u_prop))
            log_alpha_mh = beta * (y_prop - y_curr) - (lq_prop - lq_curr)
        elif step_mode == "neutra_hmc":
            eff_hmc_steps = int(hmc_steps)
            if jitter_steps and eff_hmc_steps > 1:
                low = max(1, int(math.ceil(0.5 * eff_hmc_steps)))
                eff_hmc_steps = int(rng.integers(low, eff_hmc_steps + 1))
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
                eff_hmc_steps,
                step_size,
                rng=rng,
            )
            if not valid:
                y_prop = y_curr
                log_alpha_mh = -np.inf
            else:
                y_prop = log_likelihood(prior.map_u_to_theta(u_prop))
                log_alpha_mh = (
                    beta * (y_prop - y_curr)
                    - (lq_prop - lq_curr)
                    + (lp_base_prop - lp_base_curr)
                    - (K_prop - K_curr)
                )
        else:
            raise ValueError(f"Unknown sampling method: {method}")

        acc_prob = (
            inner_acc_prob
            if inner_acc_prob is not None
            else _mh_accept_prob(log_alpha_mh)
        )
        accepted = False
        if np.log(rng.uniform(0.0, 1.0)) < log_alpha_mh:
            u_curr = u_prop
            y_curr = y_prop
            accepted = True

        results.append(
            (u_curr, y_curr, 1.0 if accepted else 0.0, acc_prob, step_mode != "imh")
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
    jitter_steps = False
    max_tree_depth = 6
    inv_mass_matrix = None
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
        if len(args) >= 19:
            jitter_steps = bool(args[18])
        if len(args) >= 20 and args[19] is not None:
            max_tree_depth = int(args[19])
        if len(args) >= 21:
            inv_mass_matrix = args[20]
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

        def _raw_surrogate_val_and_grad(u):
            return float(basis.evaluate(u)), basis.gradient(u)

    elif hasattr(basis, "contract_gradient"):

        def _raw_surrogate_grad(u):
            return basis.contract_gradient(u, alpha)

        def _raw_surrogate_val_and_grad(u):
            return float(np.dot(basis.evaluate(u), alpha)), basis.contract_gradient(
                u, alpha
            )

    else:

        def _raw_surrogate_grad(u):
            grad_phi = basis.gradient(u)
            return np.dot(alpha, grad_phi)

        def _raw_surrogate_val_and_grad(u):
            return float(np.dot(basis.evaluate(u), alpha)), np.dot(
                alpha, basis.gradient(u)
            )

    if beta != 1.0:

        def surrogate_grad(u):
            return beta * _raw_surrogate_grad(u)

    else:
        surrogate_grad = _raw_surrogate_grad

    method_lower = method.lower()
    if method_lower in ("surrogate_nuts", "neutra_nuts"):
        target_accept = 0.80
    elif method_lower == "mala":
        target_accept = 0.50
    else:
        target_accept = 0.65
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
    da_adapter = None
    if tune and warmup_steps > 0 and method_lower != "imh":
        init_sz = proposal_std if method_lower == "mala" else step_size
        da_adapter = DualAveragingAdapter(init_sz, target_accept=target_accept)

    for step in range(total_steps):
        is_warmup = step < warmup_steps
        step_mode = method_lower
        if method_lower == "hybrid_flow":
            step_mode = "imh" if float(rng.uniform(0.0, 1.0)) < 0.20 else "neutra_hmc"

        # Proposal
        inner_acc_prob = None
        if step_mode == "hmc":
            if inv_mass_matrix is not None:
                u_prop, K_curr, K_prop = Proposal.propose_hmc_dense(
                    u_curr,
                    surrogate_grad,
                    dim,
                    inv_mass_matrix,
                    hmc_steps,
                    step_size,
                    boundaries=boundaries,
                    rng=rng,
                    jitter_steps=jitter_steps,
                )
            else:
                u_prop, K_curr, K_prop = Proposal.propose_hmc(
                    u_curr,
                    surrogate_grad,
                    dim,
                    mass_diag,
                    hmc_steps,
                    step_size,
                    boundaries=boundaries,
                    rng=rng,
                    jitter_steps=jitter_steps,
                )
            if not math.isfinite(K_prop):
                y_prop = y_curr
                log_alpha_mh = -np.inf
            else:
                theta_prop = prior.map_u_to_theta(u_prop)
                y_prop = log_likelihood(theta_prop)
                log_alpha_mh = beta * (y_prop - y_curr) - (K_prop - K_curr)

        elif step_mode == "surrogate_nuts":
            (
                u_prop,
                surr_curr,
                surr_prop,
                mean_tree_acc,
                _t_depth,
                _n_leap,
                _div,
            ) = Proposal.propose_surrogate_nuts(
                u_curr,
                _raw_surrogate_val_and_grad,
                dim,
                mass_diag,
                step_size,
                max_tree_depth=max_tree_depth,
                boundaries=boundaries,
                beta=beta,
                rng=rng,
                inv_mass_matrix=inv_mass_matrix,
            )
            inner_acc_prob = float(mean_tree_acc)
            if np.array_equal(u_prop, u_curr):
                y_prop = y_curr
                log_alpha_mh = 0.0
            else:
                theta_prop = prior.map_u_to_theta(u_prop)
                y_prop = log_likelihood(theta_prop)
                log_alpha_mh = beta * ((y_prop - surr_prop) - (y_curr - surr_curr))

        elif step_mode == "neutra_nuts":
            (
                u_prop,
                lq_curr,
                lq_prop,
                lres_curr,
                lres_prop,
                mean_tree_acc,
                _t_depth,
                _n_leap,
                _div,
            ) = Proposal.propose_neutra_nuts(
                u_curr,
                basis,
                dim,
                mass_diag,
                step_size,
                max_tree_depth=max_tree_depth,
                rng=rng,
                inv_mass_matrix=inv_mass_matrix,
            )
            inner_acc_prob = float(mean_tree_acc)
            if np.array_equal(u_prop, u_curr):
                y_prop = y_curr
                log_alpha_mh = 0.0
            else:
                theta_prop = prior.map_u_to_theta(u_prop)
                y_prop = log_likelihood(theta_prop)
                log_alpha_mh = (beta * y_prop - lq_prop - lres_prop) - (
                    beta * y_curr - lq_curr - lres_curr
                )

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
            eff_hmc_steps = int(hmc_steps)
            if jitter_steps and eff_hmc_steps > 1:
                low = max(1, int(math.ceil(0.5 * eff_hmc_steps)))
                eff_hmc_steps = int(rng.integers(low, eff_hmc_steps + 1))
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
                eff_hmc_steps,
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
        if np.log(rng.uniform(0.0, 1.0)) < log_alpha_mh:
            u_curr = u_prop
            y_curr = y_prop
            if not is_warmup:
                acceptances += 1

        # Per-step continuous Nesterov Dual Averaging during warmup (skip IMH steps)
        if is_warmup and da_adapter is not None:
            if step_mode != "imh":
                da_stat = (
                    inner_acc_prob
                    if inner_acc_prob is not None
                    else _mh_accept_prob(log_alpha_mh)
                )
                new_sz = da_adapter.update(da_stat)
                if method_lower in (
                    "hmc",
                    "neutra_hmc",
                    "hybrid_flow",
                    "surrogate_nuts",
                    "neutra_nuts",
                ):
                    step_size = new_sz
                elif method_lower == "mala":
                    proposal_std = new_sz
            if step == warmup_steps - 1 and da_adapter.m > 0:
                locked_sz = da_adapter.final_step_size()
                if method_lower in (
                    "hmc",
                    "neutra_hmc",
                    "hybrid_flow",
                    "surrogate_nuts",
                    "neutra_nuts",
                ):
                    step_size = locked_sz
                elif method_lower == "mala":
                    proposal_std = locked_sz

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

    def _de_mc_step(self, U, y, beta, rng, n_jobs=1, pool=None):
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

        def _update_subset(active_idx, donor_idx):
            n_act = len(active_idx)
            n_don = len(donor_idx)
            U_prop = np.empty((n_act, dim), dtype=float)
            for i, m in enumerate(active_idx):
                # Draw two distinct partner indices strictly from the frozen donor subset
                pair = rng.choice(n_don, size=2, replace=False)
                r1 = donor_idx[int(pair[0])]
                r2 = donor_idx[int(pair[1])]
                gamma = 1.0 if float(rng.uniform(0.0, 1.0)) < 0.2 else gamma_stretch
                eps = rng.normal(0.0, 1e-4, size=dim)
                u_cand = U_next[m] + gamma * (U_next[r1] - U_next[r2]) + eps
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
        probe_samples = (
            samples
            if samples is not None
            else (self.history[-1]["samples"] if len(self.history) > 0 else None)
        )
        if hasattr(self.surrogate, "_build_laplace_mixture"):
            try:
                comps, _ = self.surrogate._build_laplace_mixture(
                    n_probe=n_probe, extra_starts=probe_samples
                )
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
                    y_arr = np.asarray(
                        self.surrogate.evaluate(u_arr), dtype=float
                    ).ravel()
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
                scale_ij = math.sqrt(0.5 * (mode_scales[i] ** 2 + mode_scales[j] ** 2))
                min_sep = min(min_sep, dist / max(scale_ij, 1e-6))
                seg = (1.0 - ts[:, np.newaxis]) * modes_u[i][np.newaxis, :] + ts[
                    :, np.newaxis
                ] * modes_u[j][np.newaxis, :]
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
        rec_p_de = float(np.clip(0.10 + 0.30 * score, 0.10, 0.35)) if is_multi else 0.0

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
        use_snap_obj = is_flow or (not hasattr(self.surrogate, "fit_ridge")) or hasattr(self.surrogate, "low_fidelity_log_likelihood")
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

    @staticmethod
    def _adapt_mass_diag(U, eta=0.05, min_var=1e-6, max_var=1.0):
        """
        Estimate diagonal HMC mass matrix M_diag ~ 1 / Var(u) with shrinkage
        toward the mean marginal variance and unit geometric-mean normalization
        so global step_size tuning remains scale-invariant.
        """
        U_arr = np.asarray(U, dtype=float)
        if U_arr.ndim != 2 or len(U_arr) < 2:
            return np.ones(U_arr.shape[-1], dtype=float)
        var_hat = np.var(U_arr, axis=0, ddof=1)
        var_mean = float(np.mean(var_hat))
        if not np.isfinite(var_mean) or var_mean <= 0.0:
            return np.ones(U_arr.shape[1], dtype=float)
        inv_m = np.clip((1.0 - eta) * var_hat + eta * var_mean, min_var, max_var)
        m_diag = 1.0 / inv_m
        # Normalize to unit geometric mean so DualAveragingAdapter's step_size scale stays calibrated
        geom_mean = float(np.exp(np.mean(np.log(m_diag))))
        if np.isfinite(geom_mean) and geom_mean > 0.0:
            m_diag = m_diag / geom_mean
        return m_diag

    @staticmethod
    def _adapt_inv_mass_matrix(U, shrinkage=0.05, min_var=1e-6):
        """
        Estimate a dense SPD inverse mass matrix A = M^{-1} ~ Cov(u) with
        diagonal shrinkage and unit determinant normalization (geometric mean
        of eigenvalues == 1.0) so global step_size tuning stays scale-invariant.
        """
        U_arr = np.asarray(U, dtype=float)
        if U_arr.ndim != 2 or len(U_arr) < 2:
            return np.eye(U_arr.shape[-1], dtype=float)
        d = U_arr.shape[1]
        cov = np.cov(U_arr, rowvar=False, ddof=1)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]], dtype=float)
        cov = 0.5 * (cov + cov.T)
        diag_cov = np.diag(np.diag(cov))
        eta = float(np.clip(shrinkage, 0.0, 1.0))
        A = (1.0 - eta) * cov + eta * diag_cov + float(min_var) * np.eye(d, dtype=float)
        A = 0.5 * (A + A.T)
        sign, logdet = np.linalg.slogdet(A)
        if sign > 0 and math.isfinite(logdet):
            scale = math.exp(logdet / float(d))
            if scale > 0.0 and math.isfinite(scale):
                A = A / scale
        return A

    def _resolve_nuts_max_tree_depth(
        self, max_tree_depth="auto", residual_std=None, in_adaptation=False
    ):
        """Resolve explicit or auto-gated NUTS max tree depth in [1, 10]."""
        if not isinstance(max_tree_depth, str):
            return max(1, min(int(max_tree_depth), 10))
        if max_tree_depth.strip().lower() != "auto":
            raise ValueError(
                f"Invalid max_tree_depth '{max_tree_depth}'. Use 'auto' or an integer in [1, 10]."
            )
        if residual_std is None and len(getattr(self, "history", ())) > 0:
            last = self.history[-1]
            u_h = np.asarray(last["samples"], dtype=float)
            y_h = np.asarray(last["target_values"], dtype=float)
            try:
                is_flow = bool(getattr(self.surrogate, "is_normalized_density", False))
                y_hat = (
                    self.surrogate.log_prob(u_h)
                    if is_flow
                    and getattr(self.surrogate, "residual_surrogate", None) is None
                    else self.surrogate.evaluate(u_h)
                )
                residual_std = float(np.std(y_h - y_hat))
            except Exception:
                residual_std = None
        if residual_std is None or not math.isfinite(residual_std):
            depth = 4
        elif residual_std < 0.5:
            depth = 6
        elif residual_std < 1.2:
            depth = 4
        elif residual_std < 2.0:
            depth = 3
        else:
            depth = 2
        if in_adaptation:
            depth = min(depth, 4)
        return depth

    def _resolve_mass_matrix_type(self, mass_matrix_type, method):
        """Validate mass_matrix_type and apply dim <= 64 and reflective-NUTS guardrails."""
        mtype = str(mass_matrix_type).strip().lower()
        if mtype not in ("diagonal", "dense"):
            raise ValueError(
                f"Unknown mass_matrix_type '{mass_matrix_type}'. Choose 'diagonal' or 'dense'."
            )
        if mtype == "dense" and self.dimension > 64:
            self._logger.warning(
                "mass_matrix_type='dense' is capped at dim <= 64 (got dim=%d); "
                "falling back to 'diagonal'.",
                self.dimension,
            )
            return "diagonal"
        if mtype == "dense" and method == "surrogate_nuts":
            is_per = getattr(self.prior, "is_periodic", None)
            all_per = bool(
                is_per is not None and len(is_per) == self.dimension and np.all(is_per)
            )
            if not all_per:
                msg = (
                    "surrogate_nuts with reflective boundaries requires a diagonal mass matrix "
                    "to preserve mirror-tiling equivariance; falling back to 'diagonal'."
                )
                self._logger.warning(msg)
                warnings.warn(msg, UserWarning, stacklevel=3)
                return "diagonal"
        return mtype

    def _acquire_epistemic_anchors(
        self, U_init, U_mcmc, m_new, rng, gamma=0.25, pool=None
    ):
        """
        Epistemic active anchor acquisition on [0, 1]^N.
        Reserves 20% of `m_new` slots for pure uniform defense and selects the
        remaining slots greedily from a cheap candidate pool maximizing:
            a(u) = gamma * (L_tilde(u) - max L_tilde_cand)
                 + 0.5 * log(max(u_epist(u), 1e-12))
        with a diversity exclusion radius of 0.05 * sqrt(N).
        """
        d = self.dimension
        m_new = max(1, int(m_new))
        n_def = max(1, int(round(0.20 * m_new)))
        n_acq = m_new - n_def
        U_def = rng.uniform(0.0, 1.0, size=(n_def, d))
        if n_acq <= 0:
            return U_def

        n_cand = max(256, 8 * n_acq)
        U_cand = rng.uniform(0.0, 1.0, size=(n_cand, d))
        L_cand = np.asarray(
            self.surrogate.evaluate(U_cand, pool=pool), dtype=float
        ).ravel()

        is_flow = bool(getattr(self.surrogate, "is_normalized_density", False))
        basis_obj = getattr(self.surrogate, "basis", None)
        use_basis_lev = (
            (not is_flow)
            and (basis_obj is not None)
            and hasattr(basis_obj, "get_gram_matrix")
        )

        if use_basis_lev:
            Phi_c = basis_obj.evaluate(U_cand, pool=pool)
            Phi_u = basis_obj.evaluate(U_init, pool=pool)
            Phi_m = basis_obj.evaluate(U_mcmc, pool=pool)
            G = basis_obj.get_gram_matrix()
            C = (Phi_u.T @ Phi_u) + (Phi_m.T @ Phi_m) + float(self.lmbda) * G
            try:
                c_f, low_f = cho_factor(C, lower=True, check_finite=False)
                X = cho_solve((c_f, low_f), Phi_c.T, check_finite=False)
            except np.linalg.LinAlgError:
                X = np.linalg.pinv(C) @ Phi_c.T
            u_epist = np.maximum(np.sum(Phi_c * X.T, axis=1), 0.0)
        else:
            ref_pool = np.vstack([U_init, U_mcmc]) if len(U_init) > 0 else U_mcmc
            u_epist = np.empty(n_cand, dtype=float)
            chunk = max(1, min(n_cand, 2_000_000 // max(1, len(ref_pool))))
            for start in range(0, n_cand, chunk):
                end = min(n_cand, start + chunk)
                diff = U_cand[start:end, None, :] - ref_pool[None, :, :]
                u_epist[start:end] = np.min(np.sum(diff * diff, axis=2), axis=1)

        L_max = float(np.max(L_cand))
        score = float(gamma) * (L_cand - L_max) + 0.5 * np.log(
            np.maximum(u_epist, 1e-12)
        )

        # Greedy diverse selection
        excl_r2 = (0.05 * math.sqrt(float(d))) ** 2
        order = np.argsort(score)[::-1]
        picked_idx = []
        for idx in order:
            cand = U_cand[idx]
            if not picked_idx:
                picked_idx.append(int(idx))
            else:
                dists2 = np.sum((U_cand[picked_idx] - cand[None, :]) ** 2, axis=1)
                if float(np.min(dists2)) >= excl_r2:
                    picked_idx.append(int(idx))
            if len(picked_idx) >= n_acq:
                break
        if len(picked_idx) < n_acq:
            picked_set = set(picked_idx)
            for idx in order:
                if int(idx) not in picked_set:
                    picked_idx.append(int(idx))
                    picked_set.add(int(idx))
                if len(picked_idx) >= n_acq:
                    break

        U_acq = U_cand[picked_idx]
        return np.vstack([U_acq, U_def])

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
                        if is_flow or (not hasattr(self.surrogate, "fit_ridge")) or hasattr(self.surrogate, "low_fidelity_log_likelihood"):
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
                    use_snap_obj = is_flow or (not hasattr(self.surrogate, "fit_ridge")) or hasattr(self.surrogate, "low_fidelity_log_likelihood")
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
                        clip_range=surrogate_clip_range,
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
                        clip_range=surrogate_clip_range,
                        bulk_weight_gamma=bulk_weight_gamma,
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
        """Return lower Cholesky factor of a covariance matrix with adaptive jitter."""
        d = cov.shape[0]
        cov_sym = 0.5 * (cov + cov.T)
        eye_d = np.eye(d, dtype=float)
        for scale in (0.0, 1.0, 100.0, 1e4, 1e6):
            jitter = base_jitter * scale
            try:
                # Zero the upper triangle: cho_factor leaves the original upper
                # triangle untouched, which corrupts downstream `x @ l_chol.T`!
                return np.tril(
                    cho_factor(
                        cov_sym + jitter * eye_d, lower=True, check_finite=False
                    )[0]
                )
            except np.linalg.LinAlgError:
                continue
        var_diag = np.maximum(np.diag(cov_sym), base_jitter)
        return np.diag(np.sqrt(var_diag))

    def _split_evidence_folds(self, u_arr, y_arr, n_chains, fit_samples=None):
        """
        Choose an out-of-sample fitting strategy for proposal-based evidence
        estimators (Truncated RIS and logit-normal Bridge sampling) to prevent
        O(N / M_eff) in-sample overfitting bias.

        Returns:
            (fit_mode, folds) where each fold is (u_fit, u_eval, y_eval, n_chains_eval).
        """
        m, d = u_arr.shape
        min_fit = max(d + 2, 16)

        if fit_samples is not None:
            u_fit = np.asarray(fit_samples, dtype=float)
            if u_fit.ndim == 1:
                u_fit = u_fit[:, np.newaxis]
            elif u_fit.ndim == 3:
                u_fit = u_fit.reshape(-1, d)
            if len(u_fit) >= max(2, d + 1):
                return "external", [(u_fit, u_arr, y_arr, n_chains)]

        de_active = float(getattr(self, "last_prod_de_jump_prob", 0.0) or 0.0) > 0.0

        # Prioritize disjoint production cross-fitting so warm-started chains do not
        # retain correlation with history[-1]["samples"] (which biases GMM bridge).
        if n_chains >= 2 and m % n_chains == 0:
            steps_per_chain = m // n_chains
            if de_active and steps_per_chain >= 40:
                guard = max(2, int(round(0.05 * steps_per_chain)))
                t_end_a = (steps_per_chain // 2) - guard
                t_start_b = (steps_per_chain // 2) + guard
                if t_end_a >= 2 and (steps_per_chain - t_start_b) >= 2:
                    u_3d = u_arr.reshape(n_chains, steps_per_chain, d)
                    y_2d = y_arr.reshape(n_chains, steps_per_chain)
                    u_a = u_3d[:, :t_end_a, :].reshape(-1, d)
                    y_a = y_2d[:, :t_end_a].ravel()
                    u_b = u_3d[:, t_start_b:, :].reshape(-1, d)
                    y_b = y_2d[:, t_start_b:].ravel()
                    if len(u_a) >= min_fit and len(u_b) >= min_fit:
                        return "cross_fit_blocks", [
                            (u_a, u_b, y_b, n_chains),
                            (u_b, u_a, y_a, n_chains),
                        ]
            if steps_per_chain >= 2:
                c_a = n_chains // 2
                c_b = n_chains - c_a
                u_3d = u_arr.reshape(n_chains, steps_per_chain, d)
                y_2d = y_arr.reshape(n_chains, steps_per_chain)
                u_a = u_3d[:c_a].reshape(-1, d)
                y_a = y_2d[:c_a].ravel()
                u_b = u_3d[c_a:].reshape(-1, d)
                y_b = y_2d[c_a:].ravel()
                if len(u_a) >= min_fit and len(u_b) >= min_fit:
                    return "cross_fit_chains", [
                        (u_a, u_b, y_b, c_b),
                        (u_b, u_a, y_a, c_a),
                    ]

        if m >= max(2 * (d + 2), 32):
            if de_active and m >= 80:
                guard = max(2, int(round(0.05 * m)))
                mid = m // 2
                u_a, y_a = u_arr[: mid - guard], y_arr[: mid - guard]
                u_b, y_b = u_arr[mid + guard :], y_arr[mid + guard :]
                if len(u_a) >= min_fit and len(u_b) >= min_fit:
                    return "cross_fit_blocks", [
                        (u_a, u_b, y_b, 1),
                        (u_b, u_a, y_a, 1),
                    ]
            mid = m // 2
            u_a, y_a = u_arr[:mid], y_arr[:mid]
            u_b, y_b = u_arr[mid:], y_arr[mid:]
            return "cross_fit_split", [
                (u_a, u_b, y_b, 1),
                (u_b, u_a, y_a, 1),
            ]

        if len(getattr(self, "history", ())) > 0:
            last_entry = self.history[-1]
            # Only use history[-1] when it comes from an adapted posterior step
            # (iteration >= 1), never raw uniform initialization (iteration == 0).
            if int(last_entry.get("iteration", 0)) >= 1:
                hist_u = np.asarray(last_entry["samples"], dtype=float)
                if hist_u.ndim == 1:
                    hist_u = hist_u[:, np.newaxis]
                if len(hist_u) >= min_fit:
                    is_same = hist_u.shape == u_arr.shape and np.array_equal(
                        hist_u, u_arr
                    )
                    if not is_same:
                        # Guard against unconverged adaptation ensembles (e.g. high-D
                        # hitting max_iters) whose scale mismatch would distort T-RIS/Bridge.
                        std_hist = np.std(hist_u, axis=0)
                        std_arr = np.std(u_arr, axis=0)
                        mean_shift = float(
                            np.max(
                                np.abs(np.mean(hist_u, axis=0) - np.mean(u_arr, axis=0))
                                / (std_arr + 1e-4)
                            )
                        )
                        scale_ratio = float(
                            np.max(
                                np.maximum(
                                    (std_hist + 1e-4) / (std_arr + 1e-4),
                                    (std_arr + 1e-4) / (std_hist + 1e-4),
                                )
                            )
                        )
                        if mean_shift <= 1.5 and scale_ratio <= 1.5:
                            return "adaptation_pool", [(hist_u, u_arr, y_arr, n_chains)]

        return "in_sample_fallback", [(u_arr, u_arr, y_arr, n_chains)]

    def _get_detected_modes(self):
        """Return list of detected mode centers in [0, 1]^N if multimodal (K >= 2)."""
        mm = getattr(self, "last_multimodality_info", None)
        if mm is None and not getattr(self.surrogate, "is_normalized_density", False):
            # Lazily probe the frozen surrogate (zero extra target evaluations) so
            # multimodal envelopes activate regardless of numeric vs "auto" de_jump_prob.
            try:
                mm = self.assess_multimodality()
            except Exception:
                mm = {"is_multimodal": False, "modes": []}
            self.last_multimodality_info = mm
        if not isinstance(mm, dict) or not mm.get("is_multimodal", False):
            return []
        modes = mm.get("modes") or []
        if len(modes) < 2:
            return []
        arr = [np.asarray(m, dtype=float).ravel() for m in modes]
        return [m for m in arr if len(m) == self.dimension and np.all(np.isfinite(m))]

    def _fit_logit_gmm(self, u_fit, modes_u, n_em=15, inflate=1.2):
        """
        Lightweight EM Gaussian mixture in logit space initialized at detected
        modes. Falls back to single-component (K=1) if clusters collapse.

        Returns:
            list of (log_pi, mu_z, l_chol, logdet_z) tuples with sum(exp(log_pi)) == 1.
        """
        m_fit, d = u_fit.shape
        u_clip = np.clip(u_fit, 1e-9, 1.0 - 1e-9)
        z = np.log(u_clip) - np.log1p(-u_clip)

        def _single_comp():
            mu_z = np.mean(z, axis=0)
            if m_fit <= d + 1:
                cov_z = np.diag(np.var(z, axis=0) + 0.1)
            elif d == 1:
                cov_z = np.array([[float(np.var(z[:, 0], ddof=1)) + 1e-4]])
            else:
                cov_z = np.cov(z, rowvar=False) + 1e-4 * np.eye(d)
            l_z = self._safe_cholesky_factor(inflate * cov_z, base_jitter=1e-6)
            logdet_z = float(2.0 * np.sum(np.log(np.diag(l_z))))
            return [(0.0, mu_z, l_z, logdet_z)]

        if len(modes_u) < 2 or m_fit < 2 * max(d + 2, 16):
            return _single_comp()

        m_clip = np.clip(np.asarray(modes_u, dtype=float), 1e-6, 1.0 - 1e-6)
        mus = np.log(m_clip) - np.log1p(-m_clip)
        k = len(mus)
        eye_d = np.eye(d, dtype=float)
        base_var = np.maximum(np.var(z, axis=0), 1e-3)
        covs = [np.diag(base_var) for _ in range(k)]
        log_pis = np.full(k, -math.log(k), dtype=float)

        for _ in range(n_em):
            log_resp = np.empty((m_fit, k), dtype=float)
            valid_em = True
            for c in range(k):
                l_c = self._safe_cholesky_factor(covs[c], base_jitter=1e-4)
                logdet_c = float(2.0 * np.sum(np.log(np.diag(l_c))))
                diff_c = z - mus[c]
                w_c = cho_solve((l_c, True), diff_c.T, check_finite=False).T
                quad_c = np.sum(diff_c * w_c, axis=1)
                log_resp[:, c] = log_pis[c] - 0.5 * (
                    d * math.log(2.0 * math.pi) + logdet_c + quad_c
                )
            log_norm = logsumexp(log_resp, axis=1, keepdims=True)
            resp = np.exp(log_resp - log_norm)
            nk = np.sum(resp, axis=0)

            keep = nk >= max(float(d + 2), 8.0)
            if int(np.sum(keep)) < 2:
                return _single_comp()
            if not np.all(keep):
                resp = resp[:, keep]
                resp /= np.maximum(np.sum(resp, axis=1, keepdims=True), 1e-300)
                nk = np.sum(resp, axis=0)
                k = resp.shape[1]
                mus = mus[keep]
                covs = [covs[i] for i, flag in enumerate(keep) if flag]

            log_pis = np.log(nk / float(m_fit))
            for c in range(k):
                w = resp[:, c]
                mu_c = (w @ z) / nk[c]
                diff_c = z - mu_c
                cov_c = ((diff_c * w[:, None]).T @ diff_c) / nk[c] + 1e-3 * eye_d
                if not (np.all(np.isfinite(mu_c)) and np.all(np.isfinite(cov_c))):
                    valid_em = False
                    break
                mus[c] = mu_c
                covs[c] = cov_c
            if not valid_em:
                return _single_comp()

        comps = []
        for c in range(k):
            l_c = self._safe_cholesky_factor(inflate * covs[c], base_jitter=1e-5)
            logdet_c = float(2.0 * np.sum(np.log(np.diag(l_c))))
            comps.append((float(log_pis[c]), mus[c], l_c, logdet_c))
        # Ensure exact normalization of mixture weights
        lse_pi = float(logsumexp([c[0] for c in comps]))
        return [(c[0] - lse_pi, c[1], c[2], c[3]) for c in comps]

    def _estimate_evidence_truncated_ris(
        self,
        u_arr,
        y_arr,
        n_chains,
        hpd_fraction=0.80,
        n_mc=8192,
        seed=None,
        fit_samples=None,
        cross_fit=True,
    ):
        """
        Bounded Truncated Reverse Importance Sampling (Robert & Wraith, 2009)
        on an empirical posterior HPD Mahalanobis ellipsoid A_alpha intersect [0, 1]^N.

        Fits the ellipsoid strictly out-of-sample (via explicit `fit_samples`,
        converged adaptation pool, or 2-fold chain-level cross-fitting) to avoid
        O(N / M_eff) in-sample overfitting bias.
        """
        from .utils import chain_aware_iact, psis_smooth_log_weights, weight_ess

        m_total, d = u_arr.shape
        alpha_cov = float(np.clip(hpd_fraction, 0.2, 0.98))
        is_flow = bool(getattr(self.surrogate, "is_normalized_density", False))
        has_res_basis = getattr(self.surrogate, "residual_surrogate", None) is not None

        if cross_fit or fit_samples is not None:
            fit_mode, folds = self._split_evidence_folds(
                u_arr, y_arr, n_chains, fit_samples=fit_samples
            )
        else:
            fit_mode, folds = "in_sample", [(u_arr, u_arr, y_arr, n_chains)]

        def _eval_single_fold(u_fit, u_eval, y_eval, nc_eval, fold_seed):
            m_fit = len(u_fit)
            m_eval = len(u_eval)
            modes_u = self._get_detected_modes()

            # Build 1 unimodal ellipsoid or K Voronoi-disjoint ellipsoids (if multimodal)
            ellipsoids = []
            if len(modes_u) >= 2 and not is_flow and m_fit >= 2 * max(d + 2, 16):
                mode_mat = np.asarray(modes_u, dtype=float)
                dists = np.linalg.norm(
                    u_fit[:, None, :] - mode_mat[None, :, :], axis=-1
                )
                assign = np.argmin(dists, axis=1)
                for c in range(len(modes_u)):
                    u_c = u_fit[assign == c]
                    if len(u_c) < max(d + 2, 16):
                        continue
                    mu_c = np.mean(u_c, axis=0)
                    cov_c = (
                        np.array([[float(np.var(u_c[:, 0], ddof=1)) + 1e-10]])
                        if d == 1
                        else np.cov(u_c, rowvar=False) + 1e-6 * np.eye(d)
                    )
                    l_c = self._safe_cholesky_factor(cov_c, base_jitter=1e-6)
                    ld_c = float(2.0 * np.sum(np.log(np.diag(l_c))))
                    diff_c = u_c - mu_c
                    w_c = cho_solve((l_c, True), diff_c.T, check_finite=False).T
                    d2_c = np.sum(diff_c * w_c, axis=1)
                    r2_c = float(np.quantile(d2_c, alpha_cov))
                    ellipsoids.append(
                        (mu_c, l_c, ld_c, r2_c, math.sqrt(max(r2_c, 1e-12)))
                    )

            def _integrate_ellipsoid_trunc_gauss(
                mu_c,
                l_c,
                ld_c,
                r2_c,
                total_n,
                seed_base,
                all_ellipsoids=None,
                cell_idx=None,
                use_flow_logp=False,
            ):
                """
                Integrate exp(L_tilde(u)) over E_c cap [0, 1]^d (optionally restricted
                to Voronoi cell `cell_idx`) via R=8 Owen-scrambled Sobol replicates of
                Truncated-Gaussian Radial Importance Sampling.
                Returns (log_z_c, qmc_se_c) or (None, 0.0) if zero valid draws.
                """
                from scipy.stats import chi2, norm, qmc

                n_rep = 8
                m_rep = max(6, int(np.ceil(np.log2(max(64, total_n // n_rep)))))
                n_per = 1 << m_rep
                p_c = max(float(chi2.cdf(r2_c, df=d)), 1e-12)
                log_p_c = math.log(p_c)
                lo_p = min(1e-12, 0.25 * p_c)
                hi_p = max(lo_p, p_c - 1e-12)
                log_norm_c = -0.5 * (d * math.log(2.0 * math.pi) + ld_c) - log_p_c
                b_seed = 42 if seed_base is None else int(seed_base)

                rep_logz = []
                for r in range(n_rep):
                    rep_seed = (b_seed + r) % (2**31 - 1)
                    if d == 1:
                        u_sob = qmc.Sobol(
                            d=2, scramble=True, seed=rep_seed
                        ).random_base2(m=m_rep)
                        signs = np.where(u_sob[:, 0] < 0.5, -1.0, 1.0)
                        u_r = np.clip(u_sob[:, 1] * p_c, lo_p, hi_p)
                        r2_draws = chi2.ppf(u_r, df=1)
                        ell_pts = mu_c + (signs * np.sqrt(r2_draws))[:, None] * l_c[0, 0]
                    else:
                        u_sob = qmc.Sobol(
                            d=d + 1, scramble=True, seed=rep_seed
                        ).random_base2(m=m_rep)
                        z_dir = norm.ppf(np.clip(u_sob[:, :d], 1e-7, 1.0 - 1e-7))
                        norms = np.maximum(
                            np.linalg.norm(z_dir, axis=1, keepdims=True), 1e-12
                        )
                        u_r = np.clip(u_sob[:, d] * p_c, lo_p, hi_p)
                        r2_draws = chi2.ppf(u_r, df=d)
                        ell_pts = (
                            mu_c
                            + ((z_dir / norms) * np.sqrt(r2_draws)[:, None]) @ l_c.T
                        )

                    in_box = np.all((ell_pts >= 0.0) & (ell_pts <= 1.0), axis=1)
                    if not np.any(in_box):
                        continue
                    pts_kept = ell_pts[in_box]
                    r2_kept = r2_draws[in_box]

                    if all_ellipsoids is not None and cell_idx is not None:
                        k_all = len(all_ellipsoids)
                        d2_b = np.empty((len(pts_kept), k_all), dtype=float)
                        for c2, (mu_2, l_2, _, _, _) in enumerate(all_ellipsoids):
                            d2_v = pts_kept - mu_2
                            w_v = cho_solve((l_2, True), d2_v.T, check_finite=False).T
                            d2_b[:, c2] = np.sum(d2_v * w_v, axis=1)
                        own_mask = np.argmin(d2_b, axis=1) == cell_idx
                        if not np.any(own_mask):
                            continue
                        pts_kept = pts_kept[own_mask]
                        r2_kept = r2_kept[own_mask]

                    log_q = log_norm_c - 0.5 * r2_kept
                    if use_flow_logp:
                        y_ell = self.surrogate.log_prob(pts_kept)
                    else:
                        y_ell = self.surrogate.evaluate(pts_kept)
                    rep_logz.append(float(logsumexp(y_ell - log_q) - math.log(n_per)))

                if not rep_logz:
                    return None, 0.0
                rep_arr = np.asarray(rep_logz, dtype=float)
                log_z_c = float(logsumexp(rep_arr) - math.log(n_rep))
                se_c = (
                    float(np.std(rep_arr, ddof=1) / math.sqrt(len(rep_arr)))
                    if len(rep_arr) > 1
                    else 0.0
                )
                return log_z_c, se_c

            qmc_se = 0.0
            if len(ellipsoids) >= 2:
                # Strict Voronoi-disjoint multi-ellipsoid membership (zero double-counting)
                k_ell = len(ellipsoids)
                d2_eval_mat = np.empty((m_eval, k_ell), dtype=float)
                r2_vec = np.empty(k_ell, dtype=float)
                for c, (mu_c, l_c, _, r2_c, _) in enumerate(ellipsoids):
                    de = u_eval - mu_c
                    we = cho_solve((l_c, True), de.T, check_finite=False).T
                    d2_eval_mat[:, c] = np.sum(de * we, axis=1)
                    r2_vec[c] = r2_c
                best_eval = np.argmin(d2_eval_mat, axis=1)
                in_ell = d2_eval_mat[np.arange(m_eval), best_eval] <= r2_vec[best_eval]
                if not np.any(in_ell):
                    flat_min = np.argmin(np.min(d2_eval_mat, axis=1))
                    in_ell[flat_min] = True

                log_z_parts = []
                se_parts = []
                per_cell_n = max(512, int(n_mc) // k_ell)
                for c, (mu_c, l_c, ld_c, r2_c, _) in enumerate(ellipsoids):
                    cell_seed = (
                        None if fold_seed is None else int(fold_seed) + 1009 * c
                    )
                    lz_c, se_c = _integrate_ellipsoid_trunc_gauss(
                        mu_c,
                        l_c,
                        ld_c,
                        r2_c,
                        per_cell_n,
                        cell_seed,
                        all_ellipsoids=ellipsoids,
                        cell_idx=c,
                        use_flow_logp=False,
                    )
                    if lz_c is not None:
                        log_z_parts.append(lz_c)
                        se_parts.append(se_c)

                if not log_z_parts:
                    raise RuntimeError(
                        "Voronoi multi-ellipsoid T-RIS had zero valid volume."
                    )
                log_z_surr_trunc = float(logsumexp(log_z_parts))
                qmc_se = float(
                    math.sqrt(
                        sum(
                            (math.exp(lz_c - log_z_surr_trunc) * se_c) ** 2
                            for lz_c, se_c in zip(log_z_parts, se_parts)
                        )
                    )
                )
                y_surr_in = self.surrogate.evaluate(u_eval[in_ell])
            else:
                mu_hat = np.mean(u_fit, axis=0)
                if m_fit <= d + 1:
                    var_diag = np.var(u_fit, axis=0) + 1e-4
                    cov_hat = np.diag(var_diag)
                elif d == 1:
                    cov_hat = np.array([[float(np.var(u_fit[:, 0], ddof=1)) + 1e-10]])
                else:
                    cov_emp = np.cov(u_fit, rowvar=False)
                    if d >= 16:
                        var_diag = np.var(u_fit, axis=0, ddof=1) + 1e-8
                        shrink = min(0.85, float(d) / max(0.10 * float(m_fit), 1.0))
                        cov_hat = (
                            (1.0 - shrink) * cov_emp
                            + shrink * np.diag(var_diag)
                            + 1e-8 * np.eye(d)
                        )
                    else:
                        cov_hat = cov_emp + 1e-8 * np.eye(d)

                l_chol = self._safe_cholesky_factor(cov_hat, base_jitter=1e-8)
                logdet_cov = float(2.0 * np.sum(np.log(np.diag(l_chol))))

                diff_fit = u_fit - mu_hat
                w_fit = cho_solve((l_chol, True), diff_fit.T, check_finite=False).T
                d2_fit = np.sum(diff_fit * w_fit, axis=1)
                r2_thr = float(np.quantile(d2_fit, alpha_cov))
                if d >= 16:
                    from scipy.stats import chi2

                    r2_thr = max(r2_thr, float(chi2.ppf(alpha_cov, df=d)))

                diff_eval = u_eval - mu_hat
                w_eval = cho_solve((l_chol, True), diff_eval.T, check_finite=False).T
                d2_eval = np.sum(diff_eval * w_eval, axis=1)
                in_ell = d2_eval <= r2_thr
                if not np.any(in_ell):
                    in_ell[np.argmin(d2_eval)] = True

                used_flow_mc = False
                if is_flow:
                    u_mc = self.surrogate.sample(n_mc, seed=fold_seed)
                    diff_mc = u_mc - mu_hat
                    w_mc = cho_solve((l_chol, True), diff_mc.T, check_finite=False).T
                    d2_mc = np.sum(diff_mc * w_mc, axis=1)
                    in_ell_mc = d2_mc <= r2_thr
                    if np.any(in_ell_mc):
                        used_flow_mc = True
                        if has_res_basis:
                            res_mc = self.surrogate.evaluate_residual(u_mc[in_ell_mc])
                            log_z_surr_trunc = float(
                                logsumexp(res_mc) - math.log(len(u_mc))
                            )
                            y_surr_in = self.surrogate.evaluate(u_eval[in_ell])
                        else:
                            log_z_surr_trunc = float(
                                math.log(float(np.sum(in_ell_mc)) / float(len(u_mc)))
                            )
                            y_surr_in = self.surrogate.log_prob(u_eval[in_ell])

                if not used_flow_mc:
                    use_flp = bool(is_flow and not has_res_basis)
                    lz_trunc, qmc_se = _integrate_ellipsoid_trunc_gauss(
                        mu_hat,
                        l_chol,
                        logdet_cov,
                        r2_thr,
                        max(4096, int(n_mc)),
                        fold_seed,
                        all_ellipsoids=None,
                        cell_idx=None,
                        use_flow_logp=use_flp,
                    )
                    if lz_trunc is None:
                        raise RuntimeError(
                            "Truncated RIS ellipsoid has zero intersection with [0, 1]^N."
                        )
                    log_z_surr_trunc = lz_trunc
                    if use_flp:
                        y_surr_in = self.surrogate.log_prob(u_eval[in_ell])
                    else:
                        y_surr_in = self.surrogate.evaluate(u_eval[in_ell])

            lw_in = y_surr_in - y_eval[in_ell]
            log_mean_w = float(logsumexp(lw_in) - math.log(m_eval))
            log_z_f = float(log_z_surr_trunc - log_mean_w)

            norm_w_full = np.zeros(m_eval, dtype=float)
            norm_w_full[in_ell] = np.exp(lw_in - log_mean_w)

            iact_w = chain_aware_iact(norm_w_full, n_chains=nc_eval)
            if m_eval > 1:
                rel_std = float(np.std(norm_w_full, ddof=1))
                err_f = float(rel_std * math.sqrt(iact_w / m_eval))
            else:
                err_f = 0.0
            err_f = float(math.sqrt(err_f**2 + qmc_se**2))

            _, pareto_k = psis_smooth_log_weights(lw_in)
            ess_w = weight_ess(lw_in)
            return log_z_f, err_f, log_z_surr_trunc, pareto_k, ess_w, iact_w

        if len(folds) == 1:
            u_fit, u_eval, y_eval, nc_eval = folds[0]
            log_z, log_z_err, log_z_surr_trunc, pareto_k, ess_w, iact_w = (
                _eval_single_fold(u_fit, u_eval, y_eval, nc_eval, seed)
            )
            diags = {
                "method": "truncated_ris",
                "log_z_surrogate": log_z_surr_trunc,
                "pareto_k": float(pareto_k) if np.isfinite(pareto_k) else 0.0,
                "ess_weights": float(ess_w),
                "iact_weights": float(iact_w),
                "hpd_fraction": alpha_cov,
                "fit_mode": fit_mode,
                "n_extra_evals": 0,
            }
            return log_z, log_z_err, diags

        fold_rng = np.random.default_rng(seed)
        f_results = []
        for u_fit, u_eval, y_eval, nc_eval in folds:
            f_seed = int(fold_rng.integers(0, 2**31 - 1)) if seed is not None else None
            f_results.append(_eval_single_fold(u_fit, u_eval, y_eval, nc_eval, f_seed))

        log_z = float(0.5 * (f_results[0][0] + f_results[1][0]))
        log_z_err = float(0.5 * math.sqrt(f_results[0][1] ** 2 + f_results[1][1] ** 2))
        log_z_surr_trunc = float(0.5 * (f_results[0][2] + f_results[1][2]))
        pk_vals = [float(r[3]) for r in f_results if np.isfinite(r[3])]
        diags = {
            "method": "truncated_ris",
            "log_z_surrogate": log_z_surr_trunc,
            "pareto_k": float(max(pk_vals)) if pk_vals else 0.0,
            "ess_weights": float(f_results[0][4] + f_results[1][4]),
            "iact_weights": float(0.5 * (f_results[0][5] + f_results[1][5])),
            "hpd_fraction": alpha_cov,
            "fit_mode": fit_mode,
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
        fit_samples=None,
        cross_fit=True,
    ):
        """
        Optimal Meng & Wong (1996) Bridge Sampling estimator on [0, 1]^N with
        Frühwirth-Schnatter (2004) autocorrelation-adjusted standard error.

        Supports two modes:
          1. Custom / zero-extra-eval proposal (`proposal_samples` + `proposal_target_values`,
             or `n_bridge_samples == 0` reusing `history[0]` i.i.d. uniform draws).
          2. Calibrated logit-normal + defensive Uniform([0,1]^N) mixture proposal
             (`n_bridge_samples > 0`), fitted out-of-sample (external `fit_samples`,
             adaptation pool, or 2-fold chain-level cross-fitting) to avoid
             O(N / M_eff) overfitting bias.
        """
        from .utils import chain_aware_iact, weight_ess

        def _solve_meng_wong(y1, lq1, y2, lq2, nc_eval):
            m1_len = len(y1)
            m2_len = len(y2)
            l1 = y1 - lq1
            l2 = y2 - lq2
            log_s1 = math.log(m1_len / float(m1_len + m2_len))
            log_s2 = math.log(m2_len / float(m1_len + m2_len))

            r = float(log_z_surr) if np.isfinite(log_z_surr) else float(np.median(l1))
            for _ in range(300):
                log_num_terms = l2 - np.logaddexp(log_s1 + l2, log_s2 + r)
                log_den_terms = -np.logaddexp(log_s1 + l1, log_s2 + r)
                r_next = float(
                    (logsumexp(log_num_terms) - math.log(m2_len))
                    - (logsumexp(log_den_terms) - math.log(m1_len))
                )
                if abs(r_next - r) < 1e-12:
                    r = r_next
                    break
                r = r_next

            f1 = np.exp(-np.logaddexp(log_s1 + (l1 - r), log_s2))
            f2 = np.exp((l2 - r) - np.logaddexp(log_s1 + (l2 - r), log_s2))

            iact_f1 = chain_aware_iact(f1, n_chains=nc_eval)
            mean_f1 = max(float(np.mean(f1)), 1e-300)
            mean_f2 = max(float(np.mean(f2)), 1e-300)
            var_term_1 = (
                (iact_f1 / m1_len) * (float(np.var(f1, ddof=1)) / (mean_f1 * mean_f1))
                if m1_len > 1
                else 0.0
            )
            var_term_2 = (
                (1.0 / m2_len) * (float(np.var(f2, ddof=1)) / (mean_f2 * mean_f2))
                if m2_len > 1
                else 0.0
            )
            err = float(math.sqrt(max(0.0, var_term_1 + var_term_2)))
            ess_w = float(weight_ess(np.log(np.maximum(f2, 1e-300))))
            return float(r), err, ess_w, float(iact_f1)

        m1, d = u_arr.shape
        n_extra_evals = 0
        fit_mode = "custom"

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
                lq1 = np.zeros(m1, dtype=float)
                lq2 = np.zeros(len(u2), dtype=float)
            elif callable(proposal_log_prob):
                lq1 = np.asarray(proposal_log_prob(u_arr), dtype=float).ravel()
                lq2 = np.asarray(proposal_log_prob(u2), dtype=float).ravel()
            else:
                raise TypeError(
                    "proposal_log_prob must be None (Uniform) or a callable log_q(u)."
                )
            r, log_z_err, ess_w, iact_f1 = _solve_meng_wong(
                y_arr, lq1, y2, lq2, n_chains
            )
        elif n_bridge_samples is not None and int(n_bridge_samples) == 0:
            fit_mode = "uniform_history"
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
            r, log_z_err, ess_w, iact_f1 = _solve_meng_wong(
                y_arr, lq1, y2, lq2, n_chains
            )
        else:
            m2 = (
                min(max(256, m1 // 2), 1024)
                if n_bridge_samples is None
                else max(16, int(n_bridge_samples))
            )
            beta_unif = 0.10
            rng = np.random.default_rng(seed)

            def _eval_batch(u_pts, active_pool):
                if active_pool is not None:
                    return self._evaluate_target_batch(
                        u_pts, n_jobs=n_jobs, pool=active_pool
                    )
                return self._evaluate_target_batch(u_pts, n_jobs=1, pool=None)

            pool_ctx = (
                nullcontext(pool)
                if pool is not None
                else (self.parallel_pool(n_jobs) if n_jobs > 1 else nullcontext(None))
            )

            with pool_ctx as active_pool:
                if getattr(self.surrogate, "is_normalized_density", False):
                    fit_mode = "flow"
                    n_unif = max(2, int(round(beta_unif * m2)))
                    n_flow = m2 - n_unif
                    flow_seed = int(rng.integers(0, 2**31 - 1))
                    u2_flow = self.surrogate.sample(n_flow, seed=flow_seed)
                    u2_unif = rng.uniform(1e-8, 1.0 - 1e-8, size=(n_unif, d))
                    u2 = np.vstack([u2_flow, u2_unif])

                    def _eval_log_q_flow(u_pts):
                        return np.logaddexp(
                            math.log(1.0 - beta_unif) + self.surrogate.log_prob(u_pts),
                            math.log(beta_unif),
                        )

                    y2 = _eval_batch(u2, active_pool)
                    n_extra_evals = int(len(u2))
                    lq1 = _eval_log_q_flow(u_arr)
                    lq2 = _eval_log_q_flow(u2)
                    r, log_z_err, ess_w, iact_f1 = _solve_meng_wong(
                        y_arr, lq1, y2, lq2, n_chains
                    )
                else:
                    if cross_fit or fit_samples is not None:
                        fit_mode, folds = self._split_evidence_folds(
                            u_arr, y_arr, n_chains, fit_samples=fit_samples
                        )
                    else:
                        fit_mode, folds = "in_sample", [(u_arr, u_arr, y_arr, n_chains)]

                    def _run_logit_normal_fold(u_fit, u_eval, y_eval, nc_eval, m2_fold):
                        modes_u = self._get_detected_modes()
                        gmm_comps = self._fit_logit_gmm(u_fit, modes_u, inflate=1.2)
                        k_gmm = len(gmm_comps)

                        def _eval_log_q(u_pts):
                            uc = np.clip(u_pts, 1e-12, 1.0 - 1e-12)
                            z = np.log(uc) - np.log1p(-uc)
                            log_terms = np.empty((len(uc), k_gmm), dtype=float)
                            for c, (lpi_c, mu_c, l_c, ld_c) in enumerate(gmm_comps):
                                diff_c = z - mu_c
                                w_c = cho_solve(
                                    (l_c, True), diff_c.T, check_finite=False
                                ).T
                                quad_c = np.sum(diff_c * w_c, axis=1)
                                log_terms[:, c] = lpi_c - 0.5 * (
                                    d * math.log(2.0 * math.pi) + ld_c + quad_c
                                )
                            lp_z = logsumexp(log_terms, axis=1)
                            ljac = -np.sum(np.log(uc) + np.log1p(-uc), axis=-1)
                            return np.logaddexp(
                                math.log(1.0 - beta_unif) + lp_z + ljac,
                                math.log(beta_unif),
                            )

                        n_unif = max(2, int(round(beta_unif * m2_fold)))
                        n_logit = max(1, m2_fold - n_unif)
                        pis = np.array([math.exp(c[0]) for c in gmm_comps], dtype=float)
                        pis /= np.sum(pis)
                        comp_ids = rng.choice(k_gmm, size=n_logit, p=pis)
                        z_draws = np.empty((n_logit, d), dtype=float)
                        for c, (_, mu_c, l_c, _) in enumerate(gmm_comps):
                            mask_c = comp_ids == c
                            n_c = int(np.sum(mask_c))
                            if n_c > 0:
                                z_draws[mask_c] = (
                                    mu_c + rng.normal(size=(n_c, d)) @ l_c.T
                                )
                        u2_logit = 1.0 / (1.0 + np.exp(-np.clip(z_draws, -30.0, 30.0)))
                        u2_unif = rng.uniform(1e-9, 1.0 - 1e-9, size=(n_unif, d))
                        u2_f = np.vstack([u2_logit, u2_unif])

                        y2_f = _eval_batch(u2_f, active_pool)
                        lq1_f = _eval_log_q(u_eval)
                        lq2_f = _eval_log_q(u2_f)
                        r_f, err_f, ess_f, iact_f = _solve_meng_wong(
                            y_eval, lq1_f, y2_f, lq2_f, nc_eval
                        )
                        return r_f, err_f, ess_f, iact_f, int(len(u2_f))

                    if len(folds) == 1:
                        u_fit, u_eval, y_eval, nc_eval = folds[0]
                        r, log_z_err, ess_w, iact_f1, n_extra_evals = (
                            _run_logit_normal_fold(u_fit, u_eval, y_eval, nc_eval, m2)
                        )
                    else:
                        m2_a = max(8, m2 // 2)
                        m2_b = max(8, m2 - m2_a)
                        res_a = _run_logit_normal_fold(*folds[0], m2_a)
                        res_b = _run_logit_normal_fold(*folds[1], m2_b)
                        r = float(0.5 * (res_a[0] + res_b[0]))
                        log_z_err = float(
                            0.5 * math.sqrt(res_a[1] ** 2 + res_b[1] ** 2)
                        )
                        ess_w = float(res_a[2] + res_b[2])
                        iact_f1 = float(0.5 * (res_a[3] + res_b[3]))
                        n_extra_evals = int(res_a[4] + res_b[4])

        diags = {
            "method": "bridge",
            "log_z_surrogate": log_z_surr,
            "pareto_k": 0.0,  # Bridge scores f1, f2 are deterministically bounded in [0, 1/s_k]
            "ess_weights": float(ess_w),
            "iact_weights": float(iact_f1),
            "fit_mode": fit_mode,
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
            "auto",
        }
        if method_lower not in valid_methods:
            raise ValueError(
                f"Unknown evidence estimation method '{method}'. Choose from "
                "'ris', 'psis_ris', 'truncated_ris', 'bridge', 'forward_is', 'surrogate', or 'auto'."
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

        if method_lower == "auto":
            lz_psis, err_psis, diag_psis = self.estimate_evidence(
                samples=u_raw,
                target_values=y_arr,
                method="psis_ris",
                surrogate_method=surrogate_method,
                return_diagnostics=True,
                n_qmc_replicates=n_qmc_replicates,
                qmc_seed=qmc_seed,
            )
            pareto_k = float(diag_psis.get("pareto_k", np.nan))
            ess_w = float(diag_psis.get("ess_weights", 0.0))
            qmc_err = float(diag_psis.get("log_z_surrogate_err", 0.0))
            m_eval = len(u_arr)

            reasons = []
            if not (math.isfinite(lz_psis) and math.isfinite(err_psis)):
                reasons.append("non-finite psis_ris estimate")
            if math.isfinite(pareto_k) and pareto_k >= 0.7:
                reasons.append(f"pareto_k={pareto_k:.3f} >= 0.7")
            ess_thresh = max(20.0, 0.01 * m_eval)
            if not math.isfinite(ess_w) or ess_w < ess_thresh:
                reasons.append(f"ess_weights={ess_w:.1f} < {ess_thresh:.1f}")
            if not math.isfinite(qmc_err) or qmc_err >= 0.5:
                reasons.append(f"log_z_surrogate_err={qmc_err:.3f} >= 0.5")

            if not reasons:
                diag_auto = dict(diag_psis)
                diag_auto["method"] = "auto"
                diag_auto["selected_method"] = "psis_ris"
                diag_auto["fallback_reason"] = None
                diag_auto["psis_pareto_k"] = pareto_k
                diag_auto["n_extra_evals"] = 0
                return (
                    (lz_psis, err_psis, diag_auto)
                    if return_diagnostics
                    else (lz_psis, err_psis)
                )

            fallback_reason = "; ".join(reasons)
            self._logger.info(
                "estimate_evidence(method='auto'): falling back from psis_ris to "
                "truncated_ris (%s).",
                fallback_reason,
            )
            try:
                trunc_seed = self._resolve_seed(seed)
                lz_tr, err_tr, diag_tr = self._estimate_evidence_truncated_ris(
                    u_arr,
                    y_arr,
                    n_chains=n_chains,
                    hpd_fraction=hpd_fraction,
                    seed=trunc_seed,
                )
                diag_tr["surrogate_method"] = surrogate_method
                diag_tr.setdefault("log_z_surrogate_err", 0.0)
                diag_tr["method"] = "auto"
                diag_tr["selected_method"] = "truncated_ris"
                diag_tr["fallback_reason"] = fallback_reason
                diag_tr["psis_pareto_k"] = pareto_k
                diag_tr["n_extra_evals"] = 0
                return (
                    (lz_tr, err_tr, diag_tr) if return_diagnostics else (lz_tr, err_tr)
                )
            except Exception as exc:
                self._logger.warning(
                    "estimate_evidence(method='auto'): truncated_ris fallback failed (%s); "
                    "returning psis_ris.",
                    exc,
                )
                diag_auto = dict(diag_psis)
                diag_auto["method"] = "auto"
                diag_auto["selected_method"] = "psis_ris"
                diag_auto["fallback_reason"] = (
                    f"{fallback_reason} (truncated_ris failed: {exc})"
                )
                diag_auto["psis_pareto_k"] = pareto_k
                diag_auto["n_extra_evals"] = 0
                return (
                    (lz_psis, err_psis, diag_auto)
                    if return_diagnostics
                    else (lz_psis, err_psis)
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
        adapt_mass_matrix=False,
        jitter_steps=False,
        surrogate_clip_range=500.0,
        bulk_weight_gamma=0.0,
        max_tree_depth="auto",
        mass_matrix_type="diagonal",
        anchor_acquisition="uniform",
        acquisition_gamma=0.25,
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

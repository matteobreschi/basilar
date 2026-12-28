"""Parallel execution utilities and optional MPI backend for BASILAR.

Provides:
- Container/SLURM-aware CPU discovery (`get_available_cpus`, `get_physical_cpu_count`).
- Cross-platform multiprocessing pool creation (`create_mp_pool`) using
  `forkserver` (fallback `spawn`) on Linux/Unix to avoid BLAS/OpenMP fork
  deadlocks, and `spawn` on Windows/macOS, with eager worker warmup and
  single-threaded BLAS enforcement.
- Optional `mpi4py` SPMD communicator pool (`MPICommPool`) supporting dynamic
  master-worker scheduling and state broadcasting (`comm.bcast`), plus
  duck-typed adapters for external executors (`MPIPoolExecutor`,
  `ProcessPoolExecutor`, `schwimmbad.MPIPool`).
"""

import multiprocessing
import os
import pickle
import sys

# Per-worker state populated once per worker process or MPI rank.
_WORKER_STATE = {}

_BLAS_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _enforce_single_thread_blas():
    """Constrain worker BLAS/OpenMP pools to 1 thread to avoid oversubscription."""
    for var in _BLAS_THREAD_ENV_VARS:
        os.environ[var] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:
        pass
    try:
        import torch

        if torch.get_num_threads() != 1:
            torch.set_num_threads(1)
    except Exception:
        pass


def get_available_cpus():
    """Return the number of CPUs available to the current process.

    Respects SLURM (`SLURM_CPUS_PER_TASK`) and Linux cgroup/CPU affinity
    (`os.sched_getaffinity(0)`) before falling back to `os.cpu_count()`.
    """
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus:
        try:
            # Handle strings like "16" or "16(x2)" cleanly
            cleaned = slurm_cpus.split("(")[0].strip()
            val = int(cleaned)
            if val >= 1:
                return val
        except (ValueError, TypeError):
            pass

    if hasattr(os, "sched_getaffinity"):
        try:
            aff = os.sched_getaffinity(0)
            if aff:
                return max(1, len(aff))
        except OSError:
            pass

    return max(1, os.cpu_count() or 1)


def get_physical_cpu_count():
    """Best-effort fast physical core count, falling back to `get_available_cpus()`."""
    try:
        import psutil

        phys = psutil.cpu_count(logical=False)
        if phys and phys >= 1:
            return int(phys)
    except Exception:
        pass

    if sys.platform.startswith("linux"):
        try:
            pairs = set()
            phys_id = None
            core_id = None
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    stripped = line.strip()
                    if not stripped:
                        if phys_id is not None and core_id is not None:
                            pairs.add((phys_id, core_id))
                        phys_id = None
                        core_id = None
                    elif stripped.startswith("physical id"):
                        phys_id = stripped.split(":", 1)[1].strip()
                    elif stripped.startswith("core id"):
                        core_id = stripped.split(":", 1)[1].strip()
            if phys_id is not None and core_id is not None:
                pairs.add((phys_id, core_id))
            if pairs:
                return len(pairs)
        except OSError:
            pass

    return get_available_cpus()


def _init_pool_worker(log_likelihood, prior):
    """Pool worker initializer enforcing single-threaded BLAS and caching state."""
    _enforce_single_thread_blas()
    _WORKER_STATE["log_likelihood"] = log_likelihood
    _WORKER_STATE["prior"] = prior
    _WORKER_STATE["basis"] = None
    _WORKER_STATE["alpha"] = None
    _WORKER_STATE["surrogate_snapshot"] = None


def _warmup_worker(_idx):
    """Lightweight no-op task executed at pool startup to pay import latency upfront."""
    return True


def _select_mp_context():
    """Select the safest multiprocessing context for the host platform.

    Linux/Unix uses `forkserver` (falling back to `spawn`) to prevent
    BLAS/OpenMP fork deadlocks while maintaining fast startup. Windows and
    macOS use `spawn`.
    """
    if sys.platform in ("win32", "darwin"):
        return multiprocessing.get_context("spawn")
    try:
        return multiprocessing.get_context("forkserver")
    except ValueError:
        return multiprocessing.get_context("spawn")


def create_mp_pool(n_jobs, log_likelihood, prior, warmup=True):
    """Create a pre-initialized `multiprocessing.Pool` with optional eager warmup.

    Parameters:
        n_jobs (int): Number of worker processes (or -1 for available CPUs).
        log_likelihood (callable): Picklable target log-likelihood callable.
        prior (Prior): Picklable prior object.
        warmup (bool): If True, wait for workers to initialize before returning.

    Returns:
        multiprocessing.pool.Pool: Configured worker pool.
    """
    if n_jobs == -1:
        n_jobs = get_available_cpus()
    n_procs = max(1, int(n_jobs))

    # Fast pre-flight picklability check so unpicklable targets fall back cleanly
    pickle.dumps((log_likelihood, prior))

    ctx = _select_mp_context()
    pool = ctx.Pool(
        processes=n_procs,
        initializer=_init_pool_worker,
        initargs=(log_likelihood, prior),
    )
    pool._basis_initialized = True
    pool._basis_n_procs = n_procs

    if warmup:
        pool.map(_warmup_worker, range(n_procs))

    return pool


class MPICommPool:
    """Master-worker pool backed by an MPI communicator (optional `mpi4py`).

    Designed for SPMD execution (`mpirun -n K python script.py`). Rank 0 drives
    `Sampler` and distributes work via `map()`; worker ranks (`rank > 0`) enter
    `wait()` until rank 0 calls `close()` or exits the context manager.
    """

    _TAG_TASK = 101
    _TAG_RESULT = 102
    _TAG_BCAST_STATE = 103
    _TAG_STOP = 104
    _TAG_ERROR = 105

    def __init__(self, comm=None):
        if comm is None:
            try:
                from mpi4py import MPI
            except ImportError as exc:
                raise ImportError(
                    "MPI backend requires 'mpi4py'. Install it with: pip install basilar[mpi]"
                ) from exc
            self.comm = MPI.COMM_WORLD
            self._any_source = MPI.ANY_SOURCE
            self._any_tag = MPI.ANY_TAG
            self._status_cls = MPI.Status
        else:
            self.comm = comm
            self._any_source = getattr(comm, "ANY_SOURCE", -1)
            self._any_tag = getattr(comm, "ANY_TAG", -1)
            self._status_cls = getattr(comm, "Status", None)

        self.rank = int(self.comm.Get_rank())
        self.size = int(self.comm.Get_size())
        self._closed = False
        self._basis_initialized = True
        self._basis_n_procs = max(1, self.size - 1)

        if self.rank > 0:
            _enforce_single_thread_blas()

    @property
    def _processes(self):
        return self._basis_n_procs

    def is_master(self):
        """Return True on rank 0."""
        return self.rank == 0

    def bcast_state(
        self,
        log_likelihood=None,
        prior=None,
        basis=None,
        alpha=None,
        surrogate_snapshot=None,
    ):
        """Broadcast shared callable/surrogate state from rank 0 to all workers."""
        if not self.is_master():
            raise RuntimeError("Only the master rank (rank 0) may call bcast_state().")

        payload = {}
        if log_likelihood is not None:
            payload["log_likelihood"] = log_likelihood
        if prior is not None:
            payload["prior"] = prior
        if basis is not None:
            payload["basis"] = basis
            payload["surrogate_snapshot"] = None
        if alpha is not None:
            payload["alpha"] = alpha
        if surrogate_snapshot is not None:
            payload["surrogate_snapshot"] = surrogate_snapshot
            payload["basis"] = None
            payload["alpha"] = None

        _WORKER_STATE.update(payload)

        if self.size <= 1:
            return

        for worker_rank in range(1, self.size):
            self.comm.send(None, dest=worker_rank, tag=self._TAG_BCAST_STATE)
        self.comm.bcast(payload, root=0)

    def wait(self):
        """Worker event loop for ranks > 0; returns when master signals stop."""
        if self.is_master() or self.size <= 1:
            return

        _enforce_single_thread_blas()
        while True:
            status = self._status_cls() if self._status_cls is not None else None
            msg = (
                self.comm.recv(source=0, tag=self._any_tag, status=status)
                if status is not None
                else self.comm.recv(source=0, tag=self._any_tag)
            )
            tag = status.Get_tag() if status is not None else msg[0]
            if tag == self._TAG_STOP:
                break
            elif tag == self._TAG_BCAST_STATE:
                payload = self.comm.bcast(None, root=0)
                if isinstance(payload, dict):
                    _WORKER_STATE.update(payload)
            elif tag == self._TAG_TASK:
                idx, func, arg = msg
                try:
                    res = func(arg)
                    self.comm.send((idx, res), dest=0, tag=self._TAG_RESULT)
                except Exception as exc:
                    self.comm.send((idx, exc), dest=0, tag=self._TAG_ERROR)

    def map(self, func, iterable):
        """Dynamically distribute `func(item)` across MPI worker ranks."""
        if not self.is_master():
            raise RuntimeError("Only the master rank (rank 0) may call MPICommPool.map().")

        items = list(iterable)
        n_items = len(items)
        if n_items == 0:
            return []

        if self.size <= 1:
            return [func(item) for item in items]

        n_workers = self.size - 1
        results = [None] * n_items
        next_idx = 0
        in_flight = 0

        # Seed each worker with one initial task
        for worker_rank in range(1, min(n_workers, n_items) + 1):
            self.comm.send(
                (next_idx, func, items[next_idx]),
                dest=worker_rank,
                tag=self._TAG_TASK,
            )
            next_idx += 1
            in_flight += 1

        first_exc = None
        while in_flight > 0:
            status = self._status_cls() if self._status_cls is not None else None
            msg = (
                self.comm.recv(
                    source=self._any_source, tag=self._any_tag, status=status
                )
                if status is not None
                else self.comm.recv(source=self._any_source, tag=self._any_tag)
            )
            worker_rank = status.Get_source() if status is not None else None
            tag = status.Get_tag() if status is not None else None
            in_flight -= 1

            idx, payload = msg
            if tag == self._TAG_ERROR:
                if first_exc is None:
                    first_exc = payload
            else:
                results[idx] = payload

            if next_idx < n_items and first_exc is None and worker_rank is not None:
                self.comm.send(
                    (next_idx, func, items[next_idx]),
                    dest=worker_rank,
                    tag=self._TAG_TASK,
                )
                next_idx += 1
                in_flight += 1

        if first_exc is not None:
            raise first_exc

        return results

    def close(self):
        """Signal worker ranks to exit their wait loop."""
        if self._closed:
            return
        self._closed = True
        if self.is_master() and self.size > 1:
            for worker_rank in range(1, self.size):
                self.comm.send(None, dest=worker_rank, tag=self._TAG_STOP)

    def join(self):
        """Compatibility no-op matching `multiprocessing.Pool.join()`."""
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.is_master():
            self.close()
        return False


def resolve_pool_size(pool, n_jobs=1):
    """Infer worker count across multiprocessing, MPI, and futures executors."""
    if pool is None:
        return max(1, int(n_jobs) if n_jobs not in (None, -1) else get_available_cpus())

    for attr in ("_basis_n_procs", "_processes", "_max_workers"):
        val = getattr(pool, attr, None)
        if isinstance(val, int) and val >= 1:
            return val

    if hasattr(pool, "size") and isinstance(pool.size, int) and pool.size > 1:
        return max(1, pool.size - 1)

    if n_jobs == -1:
        return get_available_cpus()
    return max(1, int(n_jobs) if n_jobs is not None else 1)


def pool_map(pool, func, items):
    """Map `func` over `items` across multiprocessing, MPI, or concurrent executors."""
    return list(pool.map(func, items))


# =====================================================================
# Top-level picklable MP / MPI worker kernels
# =====================================================================
import math
import numpy as np
from .proposal import (
    DualAveragingAdapter,
    Proposal,
    _mh_accept_prob,
    _mh_accept_prob_batch,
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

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

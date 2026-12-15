"""Tests for cross-platform parallel pool management, CPU quota discovery,
external futures executors, and optional MPI backend (`MPICommPool`).
"""

import concurrent.futures
import os
import queue
import sys
import threading

import numpy as np
import pytest

from basilar.basis import LegendreBasis
from basilar.parallel import (
    MPICommPool,
    get_available_cpus,
    get_physical_cpu_count,
    resolve_pool_size,
)
from basilar.sampler import Sampler


def _coupled_4d_target(u):
    u_arr = np.asarray(u, dtype=float)
    d = u_arr - 0.5
    quad = np.sum((d / 0.14) ** 2) + 0.35 * np.sum(d[:-1] * d[1:]) / (0.14**2)
    return float(-0.5 * quad)


class _MockStatus:
    def __init__(self, source=0, tag=0):
        self._source = source
        self._tag = tag

    def Get_source(self):
        return self._source

    def Get_tag(self):
        return self._tag


class _MockMPIComm:
    """Thread-backed in-memory MPI communicator for deterministic rank 0..K-1 testing."""

    ANY_SOURCE = -1
    ANY_TAG = -1
    Status = _MockStatus

    def __init__(self, size):
        self._size = size
        self._local = threading.local()
        self._channels = {(s, d): queue.Queue() for s in range(size) for d in range(size)}
        self._bcast_cond = threading.Condition()
        self._bcast_history = []

    def bind_rank(self, rank):
        self._local.rank = rank

    def Get_rank(self):
        return int(getattr(self._local, "rank", 0))

    def Get_size(self):
        return self._size

    def send(self, obj, dest, tag=0):
        src = self.Get_rank()
        self._channels[(src, int(dest))].put((src, int(tag), obj))

    def recv(self, source=-1, tag=-1, status=None):
        me = self.Get_rank()
        sources = range(self._size) if source == self.ANY_SOURCE else [int(source)]
        while True:
            for src in sources:
                q = self._channels[(src, me)]
                if not q.empty():
                    # Peek/pull matching tag
                    with q.mutex:
                        for i, item in enumerate(q.queue):
                            item_src, item_tag, payload = item
                            if tag == self.ANY_TAG or item_tag == tag:
                                del q.queue[i]
                                if status is not None:
                                    status._source = item_src
                                    status._tag = item_tag
                                return payload
            threading.Event().wait(0.001)

    def bcast(self, obj, root=0):
        rank = self.Get_rank()
        with self._bcast_cond:
            if rank == root:
                self._bcast_history.append(obj)
                self._bcast_cond.notify_all()
                return obj
            seen = getattr(self._local, "bcast_seen", 0)
            while len(self._bcast_history) <= seen:
                self._bcast_cond.wait(timeout=0.05)
            val = self._bcast_history[seen]
            self._local.bcast_seen = seen + 1
            return val


def test_cpu_discovery_respects_slurm_and_affinity(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    assert get_available_cpus() == 4

    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "6(x2)")
    assert get_available_cpus() == 6

    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 2, 4})
        assert get_available_cpus() == 3

    assert get_physical_cpu_count() >= 1


def test_parallel_pool_warmup_and_serial_equivalence():
    """Verify warmed multiprocessing pool produces bit-identical results vs serial."""
    basis_ser = LegendreBasis(dimension=4, max_degree=3, index_type="total_degree")
    sampler_ser = Sampler(_coupled_4d_target, basis_ser, lmbda=1e-5, seed=1234)
    chains_ser, y_ser = sampler_ser.sample(
        num_samples=48,
        max_iters=4,
        method="hmc",
        hmc_steps=4,
        step_size=0.04,
        tau_Z=1e-6,
        tau_alpha=1e-6,
        tau_R2=0.999,
        n_jobs=1,
        num_steps=80,
        burn_in=30,
        n_chains=8,
        tune=True,
        return_chains=True,
        seed=99,
    )
    logz_ser, _ = sampler_ser.estimate_evidence(chains_ser, y_ser, method="psis_ris", seed=77)

    basis_par = LegendreBasis(dimension=4, max_degree=3, index_type="total_degree")
    sampler_par = Sampler(_coupled_4d_target, basis_par, lmbda=1e-5, seed=1234)
    chains_par, y_par = sampler_par.sample(
        num_samples=48,
        max_iters=4,
        method="hmc",
        hmc_steps=4,
        step_size=0.04,
        tau_Z=1e-6,
        tau_alpha=1e-6,
        tau_R2=0.999,
        n_jobs=4,
        num_steps=80,
        burn_in=30,
        n_chains=8,
        tune=True,
        return_chains=True,
        seed=99,
    )
    logz_par, _ = sampler_par.estimate_evidence(chains_par, y_par, method="psis_ris", seed=77)

    assert np.allclose(chains_ser, chains_par, atol=1e-12)
    assert np.allclose(y_ser, y_par, atol=1e-12)
    assert np.isclose(logz_ser, logz_par, atol=1e-12)


def test_external_concurrent_futures_executor():
    """Verify duck-typed ProcessPoolExecutor compatibility via pool=... argument."""
    basis_ser = LegendreBasis(dimension=4, max_degree=2, index_type="total_degree")
    sampler_ser = Sampler(_coupled_4d_target, basis_ser, lmbda=1e-5, seed=321)
    chains_ser, _ = sampler_ser.sample(
        num_samples=32,
        max_iters=2,
        method="hmc",
        hmc_steps=3,
        step_size=0.04,
        n_jobs=1,
        num_steps=40,
        burn_in=15,
        n_chains=4,
        return_chains=True,
        seed=55,
    )

    basis_fut = LegendreBasis(dimension=4, max_degree=2, index_type="total_degree")
    sampler_fut = Sampler(_coupled_4d_target, basis_fut, lmbda=1e-5, seed=321)
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as executor:
        assert resolve_pool_size(executor, 1) == 2
        chains_fut, _ = sampler_fut.sample(
            num_samples=32,
            max_iters=2,
            method="hmc",
            hmc_steps=3,
            step_size=0.04,
            num_steps=40,
            burn_in=15,
            n_chains=4,
            return_chains=True,
            seed=55,
            pool=executor,
        )

    assert np.allclose(chains_ser, chains_fut, atol=1e-12)


def test_mpi_comm_pool_mock_end_to_end():
    """Verify MPICommPool master/worker dispatch, bcast_state, and exact serial equivalence."""
    basis_ser = LegendreBasis(dimension=4, max_degree=3, index_type="total_degree")
    sampler_ser = Sampler(_coupled_4d_target, basis_ser, lmbda=1e-5, seed=2025)
    chains_ser, y_ser = sampler_ser.sample(
        num_samples=40,
        max_iters=3,
        method="hmc",
        hmc_steps=4,
        step_size=0.04,
        tau_Z=1e-6,
        tau_alpha=1e-6,
        tau_R2=0.999,
        n_jobs=1,
        num_steps=60,
        burn_in=20,
        n_chains=6,
        tune=True,
        return_chains=True,
        seed=88,
    )

    mock_comm = _MockMPIComm(size=4)
    worker_errors = []

    def _run_worker_rank(r):
        try:
            mock_comm.bind_rank(r)
            worker_pool = MPICommPool(comm=mock_comm)
            assert not worker_pool.is_master()
            worker_pool.wait()
        except Exception as exc:
            worker_errors.append((r, exc))

    threads = [
        threading.Thread(target=_run_worker_rank, args=(r,), daemon=True)
        for r in range(1, 4)
    ]
    for t in threads:
        t.start()

    mock_comm.bind_rank(0)
    basis_mpi = LegendreBasis(dimension=4, max_degree=3, index_type="total_degree")
    sampler_mpi = Sampler(_coupled_4d_target, basis_mpi, lmbda=1e-5, seed=2025)
    with sampler_mpi.parallel_pool(backend="mpi", comm=mock_comm) as mpi_pool:
        assert mpi_pool.is_master()
        assert resolve_pool_size(mpi_pool) == 3
        chains_mpi, y_mpi = sampler_mpi.sample(
            num_samples=40,
            max_iters=3,
            method="hmc",
            hmc_steps=4,
            step_size=0.04,
            tau_Z=1e-6,
            tau_alpha=1e-6,
            tau_R2=0.999,
            num_steps=60,
            burn_in=20,
            n_chains=6,
            tune=True,
            return_chains=True,
            seed=88,
            pool=mpi_pool,
        )

    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert not worker_errors, f"Worker ranks raised errors: {worker_errors}"
    assert np.allclose(chains_ser, chains_mpi, atol=1e-12)
    assert np.allclose(y_ser, y_mpi, atol=1e-12)


def test_mpi_missing_raises_helpful_error(monkeypatch):
    """Verify missing mpi4py yields an actionable ImportError."""
    monkeypatch.setitem(sys.modules, "mpi4py", None)
    with pytest.raises(ImportError, match="mpi4py"):
        MPICommPool()

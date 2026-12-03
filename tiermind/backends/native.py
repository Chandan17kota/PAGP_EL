"""ctypes bindings for the native libraries (parallel_engine/build/).

Every backend exposes the same interface:  backend.evaluate(X: (P, N) int8) -> (P, 11) float64
and records `backend.last` (timing of the last call, ms). The math lives in the shared tables
(tiermind.core.objectives.EvalTables), so changing backend never changes the optimisation problem.
"""
from __future__ import annotations

import ctypes as C
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from ..core.objectives import N_AGG, EvalTables
from ..core.placement import RepairPlan

BUILD = Path(os.environ.get("TM_BUILD_DIR", Path(__file__).resolve().parents[2] / "parallel_engine" / "build"))
_WIN = platform.system() == "Windows"


class TmTables(C.Structure):
    _fields_ = [("n", C.c_int64), ("cost", C.c_void_p), ("wlat", C.c_void_p), ("bad", C.c_void_p),
                ("s", C.c_void_p), ("lam", C.c_void_p), ("p", C.c_void_p)]


class TmRepairPlan(C.Structure):
    _fields_ = [("n", C.c_int64), ("fix_tier", C.c_void_p), ("crit", C.c_void_p), ("allowed", C.c_void_p),
                ("demote0", C.c_void_p), ("n_demote0", C.c_int64), ("demote1", C.c_void_p), ("n_demote1", C.c_int64),
                ("dense", C.c_void_p), ("cap", C.c_double * 3), ("lim", C.c_double * 3), ("passes", C.c_int32)]


class TmTiming(C.Structure):
    _fields_ = [("h2d_ms", C.c_double), ("kernel_ms", C.c_double), ("d2h_ms", C.c_double), ("total_ms", C.c_double)]


class TmCudaOpts(C.Structure):
    _fields_ = [("variant", C.c_int), ("block", C.c_int), ("cand_tile", C.c_int), ("soa", C.c_int),
                ("persistent", C.c_int), ("grid_files", C.c_int)]


def _ptr(a: np.ndarray) -> int:
    return a.ctypes.data


def _load(stem: str):
    path = BUILD / (f"{stem}.dll" if _WIN else f"lib{stem}.so")
    if not path.exists():
        raise FileNotFoundError(f"{path} not built: run `python parallel_engine/build.py`")
    return C.CDLL(str(path))


_cpu = None
_cuda = None


def cpu_lib():
    global _cpu
    if _cpu is None:
        _cpu = _load("tm_cpu")
        _cpu.tm_cpu_info.argtypes = [C.c_char_p, C.c_int]
        _cpu.tm_cpu_eval_seq.argtypes = [C.POINTER(TmTables), C.c_void_p, C.c_int64, C.c_void_p]
        _cpu.tm_cpu_eval_omp.argtypes = [C.POINTER(TmTables), C.c_void_p, C.c_int64, C.c_void_p, C.c_int, C.c_int,
                                         C.c_int, C.c_int]
        _cpu.tm_cpu_repair.argtypes = [C.POINTER(TmRepairPlan), C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_int]
    return _cpu


def cuda_lib():
    global _cuda
    if _cuda is None:
        _cuda = _load("tm_cuda")
        _cuda.tm_cuda_info.argtypes = [C.c_char_p, C.c_int]
        _cuda.tm_cuda_last_error.restype = C.c_char_p
        _cuda.tm_cuda_create.argtypes = [C.POINTER(TmTables), C.POINTER(C.c_double)]
        _cuda.tm_cuda_create.restype = C.c_void_p
        _cuda.tm_cuda_destroy.argtypes = [C.c_void_p]
        _cuda.tm_cuda_eval.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int64, C.c_void_p, C.POINTER(TmCudaOpts),
                                       C.POINTER(TmTiming)]
        _cuda.tm_cuda_bytes_needed.argtypes = [C.c_int64, C.c_int64, C.c_int, C.c_int64]
        _cuda.tm_cuda_bytes_needed.restype = C.c_double
        _cuda.tm_cuda_free_mem.argtypes = [C.POINTER(C.c_double), C.POINTER(C.c_double)]
    return _cuda


def cpu_info() -> dict:
    b = C.create_string_buffer(512)
    cpu_lib().tm_cpu_info(b, 512)
    return json.loads(b.value.decode())


def cuda_info() -> dict:
    try:
        lib = cuda_lib()
    except (FileNotFoundError, OSError) as e:
        return {"available": False, "reason": str(e)}
    b = C.create_string_buffer(1024)
    lib.tm_cuda_info(b, 1024)
    return json.loads(b.value.decode())


def _tables_struct(t: EvalTables) -> TmTables:
    return TmTables(t.N, _ptr(t.cost), _ptr(t.wlat), _ptr(t.bad), _ptr(t.s), _ptr(t.lam), _ptr(t.p))


def _as_genes(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X)
    if X.dtype != np.int8 or not X.flags.c_contiguous:
        X = np.ascontiguousarray(X, dtype=np.int8)
    return X


# ------------------------------------------------------------------------------------------ backends

class Backend:
    key = "?"
    label = "?"

    def __init__(self):
        self.last: dict = {}

    def evaluate(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self):
        pass


class NumpyBackend(Backend):
    key, label = "E0", "Python / NumPy reference"

    def __init__(self, t: EvalTables):
        super().__init__()
        self.t = t

    def evaluate(self, X):
        from ..core.objectives import evaluate_numpy
        t0 = time.perf_counter()
        out = evaluate_numpy(self.t, X)
        self.last = {"total_ms": (time.perf_counter() - t0) * 1e3}
        return out


class CpuSeqBackend(Backend):
    key, label = "E1", "Sequential C++"

    def __init__(self, t: EvalTables):
        super().__init__()
        self.t, self.ts, self.lib = t, _tables_struct(t), cpu_lib()

    def evaluate(self, X):
        X = _as_genes(X)
        out = np.empty((X.shape[0], N_AGG))
        t0 = time.perf_counter()
        self.lib.tm_cpu_eval_seq(C.byref(self.ts), _ptr(X), X.shape[0], _ptr(out))
        self.last = {"total_ms": (time.perf_counter() - t0) * 1e3}
        return out


class CpuOmpBackend(Backend):
    key, label = "E2", "OpenMP C++"

    def __init__(self, t: EvalTables, threads: int = 0, strategy: int = 0, schedule: int = 0, chunk: int = 1):
        super().__init__()
        self.t, self.ts, self.lib = t, _tables_struct(t), cpu_lib()
        self.threads, self.strategy, self.schedule, self.chunk = threads, strategy, schedule, chunk

    def evaluate(self, X):
        X = _as_genes(X)
        out = np.empty((X.shape[0], N_AGG))
        t0 = time.perf_counter()
        self.lib.tm_cpu_eval_omp(C.byref(self.ts), _ptr(X), X.shape[0], _ptr(out), self.threads, self.strategy,
                                 self.schedule, self.chunk)
        self.last = {"total_ms": (time.perf_counter() - t0) * 1e3}
        return out


class CudaBackend(Backend):
    """E3 (variant 0) / E4 (variant 1). Tables are uploaded once in the constructor (one epoch)."""

    def __init__(self, t: EvalTables, variant: int = 1, block: int = 256, cand_tile: int = 4, soa: bool = True,
                 persistent: bool = True, x_bytes: int = 1, grid_files: int = 0, mem_fraction: float = 0.8):
        super().__init__()
        self.lib = cuda_lib()
        self.t, self.ts = t, _tables_struct(t)
        up = C.c_double(0.0)
        self.h = self.lib.tm_cuda_create(C.byref(self.ts), C.byref(up))
        if not self.h:
            raise RuntimeError(self.lib.tm_cuda_last_error().decode())
        self.upload_ms = up.value
        self.opts = TmCudaOpts(variant, block, cand_tile, int(soa), int(persistent), grid_files)
        self.x_bytes = x_bytes
        self.mem_fraction = mem_fraction
        self.key = "E3" if variant == 0 else "E4"
        self.label = "Basic CUDA" if variant == 0 else "Optimised CUDA"

    def max_batch(self, P: int) -> int:
        """Largest candidate batch that fits in `mem_fraction` of free device memory."""
        f, tot = C.c_double(), C.c_double()
        self.lib.tm_cuda_free_mem(C.byref(f), C.byref(tot))
        per = self.lib.tm_cuda_bytes_needed(self.t.N, 1, self.x_bytes, self.opts.grid_files) - \
            self.lib.tm_cuda_bytes_needed(self.t.N, 0, self.x_bytes, self.opts.grid_files)
        cap = int(self.mem_fraction * f.value / max(per, 1.0))
        return max(1, min(P, cap, 65535))

    def evaluate(self, X):
        X = _as_genes(X)
        if self.x_bytes == 4:
            X = X.astype(np.int32)
        P = X.shape[0]
        out = np.empty((P, N_AGG))
        if P == 0:
            self.last = {"total_ms": 0.0}
            return out
        tim = TmTiming()
        acc = {"h2d_ms": 0.0, "kernel_ms": 0.0, "d2h_ms": 0.0, "total_ms": 0.0, "batches": 0}
        bs = self.max_batch(P)
        t0 = time.perf_counter()
        for a in range(0, P, bs):
            Xb = np.ascontiguousarray(X[a:a + bs])
            ob = out[a:a + bs]
            rc = self.lib.tm_cuda_eval(self.h, _ptr(Xb), self.x_bytes, Xb.shape[0], _ptr(ob), C.byref(self.opts),
                                       C.byref(tim))
            if rc != 0:
                raise RuntimeError(self.lib.tm_cuda_last_error().decode())
            for k in ("h2d_ms", "kernel_ms", "d2h_ms"):
                acc[k] += getattr(tim, k)
            acc["batches"] += 1
        acc["total_ms"] = (time.perf_counter() - t0) * 1e3
        self.last = acc
        return out

    def close(self):
        if self.h:
            self.lib.tm_cuda_destroy(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ------------------------------------------------------------------------------------------ repair

class NativeRepair:
    """Batch repair in C++ (OpenMP over candidates when threads != 1). Same result as repair_fast."""

    def __init__(self, plan: RepairPlan, threads: int = 0):
        prob = plan.prob
        self.lib = cpu_lib()
        self.keep = {
            "fix": np.ascontiguousarray(plan.fix_tier, dtype=np.int8),
            "crit": np.ascontiguousarray(prob.crit, dtype=np.uint8),
            "allowed": np.ascontiguousarray(prob.allowed, dtype=np.uint8),
            "d0": np.ascontiguousarray(plan.demote_order[0], dtype=np.int64),
            "d1": np.ascontiguousarray(plan.demote_order[1], dtype=np.int64),
            "dense": np.ascontiguousarray(plan.dense_order, dtype=np.int64),
            "s": np.ascontiguousarray(prob.s, dtype=np.float64),
            "lam": np.ascontiguousarray(prob.lam, dtype=np.float64),
        }
        k = self.keep
        self.plan = TmRepairPlan(prob.N, _ptr(k["fix"]), _ptr(k["crit"]), _ptr(k["allowed"]), _ptr(k["d0"]),
                                 len(k["d0"]), _ptr(k["d1"]), len(k["d1"]), _ptr(k["dense"]),
                                 (C.c_double * 3)(*prob.C), (C.c_double * 3)(*plan.lim), 4)
        self.threads = threads

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.int8, order="C", copy=True)
        self.lib.tm_cpu_repair(C.byref(self.plan), _ptr(self.keep["s"]), _ptr(self.keep["lam"]), _ptr(X),
                               X.shape[0], self.threads)
        return X

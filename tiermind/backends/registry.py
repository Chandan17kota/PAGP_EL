"""One place that knows which execution backends exist on this machine and how to build them.

Capability detection is honest by construction:
  * E2 is reported as `parallel: false` when the native library was built without OpenMP (the Windows/zig
    build). It still runs (the OpenMP entry point falls back to the sequential loop), but every label,
    trace and API answer says so; it is never presented as multicore execution.
  * E3/E4 are `available` only if libtm_cuda loads AND reports a device. There is no silent CPU fallback:
    asking for E4 on a machine without CUDA raises BackendUnavailable.
"""
from __future__ import annotations

import os
import platform
from functools import lru_cache

import numpy as np

from ..core.objectives import EvalTables
from ..core.placement import RepairPlan
from . import native

BACKEND_KEYS = ("E0", "E1", "E2", "E3", "E4")
LABELS = {
    "E0": "NumPy reference",
    "E1": "Sequential C++",
    "E2": "OpenMP C++",
    "E3": "Basic CUDA",
    "E4": "Optimised CUDA",
    "E5": "Adaptive selector",
}
DEVICE = {"E0": "cpu", "E1": "cpu", "E2": "cpu", "E3": "gpu", "E4": "gpu", "E5": "adaptive"}


class BackendUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def capabilities() -> dict:
    """What can run here, with reasons. Cached: the native libraries do not change while running."""
    caps: dict = {"platform": platform.platform(), "cpu_count": os.cpu_count(), "backends": {}}
    try:
        ci = native.cpu_info()
        cpu_ok, cpu_reason = True, None
    except Exception as e:  # noqa: BLE001
        ci, cpu_ok, cpu_reason = {}, False, str(e)
    gi = native.cuda_info()
    omp = bool(ci.get("openmp"))
    caps["cpu_lib"] = ci or {"error": cpu_reason}
    caps["gpu"] = gi
    b = caps["backends"]
    b["E0"] = {"available": True, "parallel": False, "device": "cpu", "label": LABELS["E0"], "note": None}
    b["E1"] = {"available": cpu_ok, "parallel": False, "device": "cpu", "label": LABELS["E1"],
               "note": cpu_reason}
    b["E2"] = {"available": cpu_ok, "parallel": omp, "device": "cpu",
               "threads": int(ci.get("max_threads", 1)) if cpu_ok else 0,
               "label": LABELS["E2"] if omp else "OpenMP C++ (build WITHOUT OpenMP: runs sequentially)",
               "note": None if omp else "This native build has no OpenMP runtime (Windows/zig). E2 executes the "
                                        "sequential loop; its timings are NOT multicore results."}
    gpu_ok = bool(gi.get("available"))
    for k in ("E3", "E4"):
        b[k] = {"available": gpu_ok, "parallel": gpu_ok, "device": "gpu", "label": LABELS[k],
                "note": None if gpu_ok else (gi.get("reason") or "no CUDA device")}
    return caps


def available(key: str) -> bool:
    return bool(capabilities()["backends"].get(key, {}).get("available"))


def make_backend(key: str, t: EvalTables, **kw) -> native.Backend:
    if key not in BACKEND_KEYS:
        raise ValueError(f"unknown backend {key!r}")
    if not available(key):
        raise BackendUnavailable(f"{key} ({LABELS[key]}) is not available here: "
                                 f"{capabilities()['backends'][key].get('note')}")
    if key == "E0":
        return native.NumpyBackend(t)
    if key == "E1":
        return native.CpuSeqBackend(t)
    if key == "E2":
        P_hint = kw.get("pop_size", 100)
        strategy = 0 if P_hint >= 2 * (os.cpu_count() or 1) else 1
        return native.CpuOmpBackend(t, threads=kw.get("threads", 0), strategy=kw.get("strategy", strategy))
    if key == "E3":
        return native.CudaBackend(t, variant=0, x_bytes=4, persistent=False)
    return native.CudaBackend(t, variant=1, block=kw.get("block", 256), cand_tile=kw.get("cand_tile", 4),
                              soa=True, persistent=True, x_bytes=1)


def make_repair(plan: RepairPlan, mode: str = "native"):
    """Batch repair callable for run_nsga2, or None for the Python reference (repair_fast per candidate).
    Native repair is bit-identical to repair_fast (tests/test_backends.py)."""
    if mode == "native" and available("E1"):
        return native.NativeRepair(plan, threads=0)
    return None


class TimedEvaluator:
    """Wraps a backend's evaluate() and accumulates its per-call timing breakdown (h2d/kernel/d2h/total)."""

    def __init__(self, backend: native.Backend):
        self.b = backend
        self.calls = 0
        self.candidates = 0
        self.acc: dict[str, float] = {}

    def __call__(self, X: np.ndarray) -> np.ndarray:
        out = self.b.evaluate(X)
        self.calls += 1
        self.candidates += int(X.shape[0])
        for k, v in self.b.last.items():
            if isinstance(v, (int, float)):
                self.acc[k] = self.acc.get(k, 0.0) + float(v)
        return out

    def summary(self) -> dict:
        return {"backend": self.b.key, "calls": self.calls, "candidates": self.candidates,
                **{f"{k}": round(v, 4) for k, v in self.acc.items()}}

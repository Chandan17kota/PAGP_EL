"""Evaluator benchmarks: correctness check + timing of E0-E4 on identical candidate matrices.

    python -m benchmarks.bench_evaluators --suite quick   --out results/run_<tag>
    python -m benchmarks.bench_evaluators --suite full    --out results/run_<tag>

Experiments (each row: median + IQR over `reps` timed runs after `warmup` runs):
  scaling   files N x population P, every backend                        (evaluator stress test, NOT full NSGA-II)
  threads   OpenMP thread count x strategy (population- vs file-parallel)
  ablation  cumulative CUDA optimisation stages S0..S6
  blocks    CUDA block size for E3 and E4
Every timed result is checked against E0 (or E1 when E0 is skipped for memory) before it is recorded.
Nothing is estimated: a configuration that cannot run is recorded with its reason.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from tiermind.backends import native
from tiermind.core.objectives import A_CRIT, build_tables, evaluate_numpy
from tiermind.core.params import PROFILES
from tiermind.core.problem import budget_for, latency_matrix, make_problem
from tiermind.simulation.workload import Workload, make_files

SUITES = {
    "quick": {"N": [1000, 10000, 100000], "P": [100], "threads_N": 100000, "ablation_N": 100000,
              "ablation_P": 100, "reps": 5, "warmup": 2},
    "full": {"N": [1000, 5000, 10000, 50000, 100000, 500000, 1000000], "P": [50, 100, 200, 500],
             "threads_N": 100000, "ablation_N": 100000, "ablation_P": 200, "reps": 9, "warmup": 3},
}
E0_MAX_ELEMS = 2e7  # E0 allocates several P x N float64 temporaries; beyond this it is skipped (recorded)


def hardware() -> dict:
    meta = {"platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
            "cpu_count": os.cpu_count(), "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                meta["cpu_model"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        meta["cpu_model"] = platform.processor()
    try:
        meta["cpu_lib"] = native.cpu_info()
    except Exception as e:  # noqa: BLE001
        meta["cpu_lib"] = {"error": str(e)}
    meta["gpu"] = native.cuda_info()
    for cmd, key in ((["nvcc", "--version"], "nvcc"), (["git", "rev-parse", "HEAD"], "git_commit")):
        try:
            meta[key] = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[-1]
        except Exception:  # noqa: BLE001
            meta[key] = None
    bi = native.BUILD / "build_info.json"
    meta["build"] = json.loads(bi.read_text()) if bi.exists() else None
    return meta


def make_problem_n(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    f = make_files(n, rng)
    tiers = PROFILES["cloud"]
    L = latency_matrix(tiers, f)
    lam = Workload(f, 0.3, rng).step(0.0)
    p = rng.integers(0, 3, n).astype(np.int8)
    prob = make_problem(tiers, f.size, L, f.sigma, lam, p)
    prob.budget = budget_for(prob, 0.05)
    return prob


def population(n: int, P: int, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 3, (P, n), dtype=np.int8)


def agree(ref: np.ndarray, got: np.ndarray) -> float:
    """Max relative error on continuous aggregates; raises if integer counts differ."""
    if not np.array_equal(ref[:, A_CRIT:], got[:, A_CRIT:]):
        raise AssertionError("integer aggregates differ")
    d = np.abs(ref[:, :A_CRIT] - got[:, :A_CRIT]) / np.maximum(np.abs(ref[:, :A_CRIT]), 1e-300)
    m = float(d.max()) if d.size else 0.0
    if m > 1e-9:
        raise AssertionError(f"relative error {m:.2e}")
    return m


def timeit(b, X, ref, warmup, reps) -> dict:
    out = None
    for _ in range(warmup):
        out = b.evaluate(X)
    err = agree(ref, out if out is not None else b.evaluate(X))
    wall, parts = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        b.evaluate(X)
        wall.append((time.perf_counter() - t0) * 1e3)
        parts.append(dict(b.last))
    wall = np.array(wall)
    row = {"median_ms": float(np.median(wall)), "q1_ms": float(np.percentile(wall, 25)),
           "q3_ms": float(np.percentile(wall, 75)), "min_ms": float(wall.min()), "reps": reps, "max_rel_err": err}
    for k in ("h2d_ms", "kernel_ms", "d2h_ms"):
        if k in parts[0]:
            row[k] = float(np.median([p[k] for p in parts]))
    elems = X.shape[0] * X.shape[1]
    row["cand_per_s"] = X.shape[0] / (row["median_ms"] / 1e3)
    row["elem_per_s"] = elems / (row["median_ms"] / 1e3)
    if "kernel_ms" in row and row["kernel_ms"] > 0:
        row["kernel_elem_per_s"] = elems / (row["kernel_ms"] / 1e3)
    return row


def cuda_ok() -> bool:
    return bool(native.cuda_info().get("available"))


def e4_default(t, **kw):
    cfg = dict(variant=1, block=256, cand_tile=4, soa=True, persistent=True, x_bytes=1)
    cfg.update(kw)
    return native.CudaBackend(t, **cfg)


def run_scaling(s, log) -> list[dict]:
    rows = []
    for n in s["N"]:
        prob = make_problem_n(n)
        t = build_tables(prob)
        for P in s["P"]:
            X = population(n, P)
            e0_ok = P * n <= E0_MAX_ELEMS
            cands = []
            if e0_ok:
                cands.append(("E0", lambda: native.NumpyBackend(t)))
            cands += [("E1", lambda: native.CpuSeqBackend(t)),
                      ("E2", lambda: native.CpuOmpBackend(t, threads=0, strategy=0 if P >= 2 * (os.cpu_count() or 1) else 1))]
            if cuda_ok():
                cands += [("E3", lambda: native.CudaBackend(t, variant=0, x_bytes=4, persistent=False)),
                          ("E4", lambda: e4_default(t))]
            ref = evaluate_numpy(t, X) if e0_ok else native.CpuSeqBackend(t).evaluate(X)
            for key, mk in cands:
                b = None
                try:
                    b = mk()
                    r = timeit(b, X, ref, s["warmup"], s["reps"] if key != "E0" or n <= 100000 else 3)
                    r.update({"exp": "scaling", "backend": key, "N": n, "P": P, "status": "ok"})
                    if key in ("E3", "E4"):
                        r["upload_ms"] = b.upload_ms
                except Exception as e:  # noqa: BLE001
                    r = {"exp": "scaling", "backend": key, "N": n, "P": P, "status": f"failed: {e}"}
                finally:
                    if b is not None:
                        b.close()
                rows.append(r)
                log(r)
            if not e0_ok:
                rows.append({"exp": "scaling", "backend": "E0", "N": n, "P": P,
                             "status": f"skipped: P*N > {E0_MAX_ELEMS:.0e} (NumPy temporaries)"})
    return rows


def run_threads(s, log) -> list[dict]:
    n, P = s["threads_N"], 100
    t = build_tables(make_problem_n(n))
    X = population(n, P)
    ref = native.CpuSeqBackend(t).evaluate(X)
    rows = []
    base = timeit(native.CpuSeqBackend(t), X, ref, s["warmup"], s["reps"])["median_ms"]
    mx = native.cpu_info().get("max_threads", 1)
    counts = sorted({1, 2, 4, 8, 16, 32, mx} & set(range(1, mx + 1)))
    for strat in (0, 1):
        for sched in (0, 1):
            for th in counts:
                r = timeit(native.CpuOmpBackend(t, threads=th, strategy=strat, schedule=sched), X, ref,
                           s["warmup"], s["reps"])
                r.update({"exp": "threads", "backend": "E2", "N": n, "P": P, "threads": th,
                          "strategy": ["population", "file"][strat], "schedule": ["static", "dynamic"][sched],
                          "speedup_vs_E1": base / r["median_ms"], "efficiency": base / r["median_ms"] / th,
                          "status": "ok"})
                rows.append(r)
                log(r)
    return rows


ABLATION = [
    ("S0 basic kernel, int32 genes, tables re-uploaded", dict(variant=0, x_bytes=4, persistent=False)),
    ("S1 + persistent device tables", dict(variant=0, x_bytes=4, persistent=True)),
    ("S2 + uint8 genes", dict(variant=0, x_bytes=1, persistent=True)),
    ("S3 optimised kernel: warp shuffle, register accumulators, 2-stage (AoS, T=1)",
     dict(variant=1, cand_tile=1, soa=False)),
    ("S4 + SoA tier planes", dict(variant=1, cand_tile=1, soa=True)),
    ("S5 + candidate tiling T=2", dict(variant=1, cand_tile=2, soa=True)),
    ("S6 + candidate tiling T=4", dict(variant=1, cand_tile=4, soa=True)),
    ("S7 + candidate tiling T=8", dict(variant=1, cand_tile=8, soa=True)),
]


def run_ablation(s, log) -> list[dict]:
    if not cuda_ok():
        return [{"exp": "ablation", "status": "skipped: no CUDA device"}]
    n, P = s["ablation_N"], s["ablation_P"]
    t = build_tables(make_problem_n(n))
    X = population(n, P)
    ref = native.CpuSeqBackend(t).evaluate(X)
    rows = []
    for name, cfg in ABLATION:
        full = dict(block=256, cand_tile=1, soa=False, persistent=True, x_bytes=1)
        full.update(cfg)
        b = native.CudaBackend(t, **full)
        r = timeit(b, X, ref, s["warmup"], s["reps"])
        b.close()
        r.update({"exp": "ablation", "stage": name, "N": n, "P": P, "cfg": full, "status": "ok"})
        rows.append(r)
        log(r)
    for variant, blocks in ((0, [64, 128, 256, 512]), (1, [64, 128, 256, 512, 1024])):
        for bs in blocks:
            cfg = dict(variant=0, x_bytes=1, persistent=True, block=bs) if variant == 0 else \
                dict(variant=1, cand_tile=4, soa=True, block=bs)
            b = native.CudaBackend(t, **cfg)
            try:
                r = timeit(b, X, ref, s["warmup"], s["reps"])
                r.update({"exp": "blocks", "backend": "E3" if variant == 0 else "E4", "block": bs, "N": n, "P": P,
                          "status": "ok"})
            except Exception as e:  # noqa: BLE001
                r = {"exp": "blocks", "backend": "E3" if variant == 0 else "E4", "block": bs, "status": f"failed: {e}"}
            b.close()
            rows.append(r)
            log(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=list(SUITES), default="quick")
    ap.add_argument("--only", nargs="*", default=["scaling", "threads", "ablation"])
    ap.add_argument("--out", default="results/run_local")
    a = ap.parse_args()
    s = SUITES[a.suite]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def log(r):
        keys = ("exp", "backend", "stage", "N", "P", "threads", "strategy", "block", "median_ms", "kernel_ms", "status")
        print("  ".join(f"{k}={r[k]:.3f}" if isinstance(r.get(k), float) else f"{k}={r[k]}" for k in keys if k in r),
              flush=True)

    meta = hardware()
    meta["suite"] = a.suite
    print(json.dumps(meta, indent=1))
    rows = []
    for exp, fn in (("scaling", run_scaling), ("threads", run_threads), ("ablation", run_ablation)):
        if exp in a.only:
            print(f"\n== {exp}")
            rows += fn(s, log)
    (out / "evaluators.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    cols = sorted({k for r in rows for k in r if not isinstance(r[k], dict)})
    with open(out / "evaluators.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: v for k, v in r.items() if k in cols})
    print(f"\nwrote {out / 'evaluators.json'} and evaluators.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()

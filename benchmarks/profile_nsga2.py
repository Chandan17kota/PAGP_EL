"""Phase-1 profiling: where does NSGA-II (P4) spend its time with the Python reference evaluator (E0)?

    python -m benchmarks.profile_nsga2 --n 1000 10000 50000 --pop 100 --gen 30 --out results/profile_e0.json
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np

from tiermind.core.params import PROFILES
from tiermind.core.problem import budget_for, latency_matrix, make_problem
from tiermind.optimization.nsga2 import NSGA2Config, run_nsga2
from tiermind.simulation.workload import Workload, make_files


def make_epoch_problem(n: int, seed: int, profile: str = "cloud", phi: float = 0.05, mig_frac: float = 0.05):
    rng = np.random.default_rng(seed)
    tiers = PROFILES[profile]
    f = make_files(n, rng)
    L = latency_matrix(tiers, f)
    wl = Workload(f, 0.3, rng)
    lam = wl.step(0.0)
    # a realistic "day 2" state: the current placement is the MCKP placement for yesterday's demand
    from tiermind.core.placement import mckp
    p0 = np.full(n, 2, dtype=np.int8)
    prob0 = make_problem(tiers, f.size, L, f.sigma, lam, p0)
    B = budget_for(prob0, phi)
    p = mckp(prob0, B)
    lam2 = wl.step(0.1)
    prob = make_problem(tiers, f.size, L, f.sigma, lam2, p)
    prob.budget = B
    prob.mig_budget = mig_frac * float(f.size.sum())
    return prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[1000, 10000])
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--gen", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for n in a.n:
        t0 = time.perf_counter()
        prob = make_epoch_problem(n, a.seed)
        t_build = time.perf_counter() - t0
        r = run_nsga2(prob, NSGA2Config(pop_size=a.pop, n_gen=a.gen, seed=a.seed))
        tot = r.wall_s
        print(f"\nN={n} pop={a.pop} gen={r.n_gen} evals={r.n_evals} wall={tot:.2f}s "
              f"(problem build {t_build:.2f}s) feasible={int(r.feasible.sum())}/{len(r.feasible)}")
        for k, v in sorted(r.profile.items(), key=lambda kv: -kv[1]["seconds"]):
            print(f"  {k:<18} {v['seconds']:8.3f}s  {100 * v['seconds'] / tot:5.1f}%  calls={v['calls']}")
        rows.append({"n": n, "pop": a.pop, "n_gen": r.n_gen, "n_evals": r.n_evals, "wall_s": tot,
                     "profile": r.profile, "n_feasible": int(r.feasible.sum())})
    if a.out:
        meta = {"host": platform.node() and "local", "machine": platform.machine(), "python": platform.python_version(),
                "processor": platform.processor(), "backend": "E0 numpy"}
        with open(a.out, "w") as fh:
            json.dump({"meta": meta, "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()

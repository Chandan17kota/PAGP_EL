"""P4: constrained three-objective NSGA-II placement (pymoo), with a pluggable evaluation backend.

RECONSTRUCTED. The original tierlab P4 (pymoo NSGA-II + repair) was not available. What is known from
the research artefacts: objectives (cost INR, weighted latency ms, GB moved), constraint repair, and
heuristic seeding (the E9 "no_seeding" ablation). The operator choices below are documented defaults:

  encoding    x in {0,1,2}^N (integer)
  sampling    seeded: P1 (MCKP), B4, B2, current placement p, then random perturbations of the seeds
  crossover   uniform crossover (prob 0.9)
  mutation    random tier reset, per-gene probability `pm` (default 1/N * mut_genes)
  repair      repair_fast (bit-identical to the engine's repair)
  survival    pymoo RankAndCrowding (non-dominated sort + crowding distance)

Every component is wall-clock timed (`Profile`), which is how the GPU target is chosen
(docs/04_PROFILING.md), instead of assuming that fitness evaluation dominates.
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2, RankAndCrowding
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.problem import Problem as PymooProblem
from pymoo.core.repair import Repair
from pymoo.core.termination import Termination
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.algorithms.moo.nsga2 import binary_tournament
from pymoo.optimize import minimize

from ..core.objectives import N_CON, build_tables, derive, evaluate_numpy
from ..core.placement import RepairPlan, b2_hotness, b4_hybrid, mckp, repair_fast
from ..core.problem import Problem

Evaluator = Callable[[np.ndarray], np.ndarray]  # (P, N) int8 -> (P, N_AGG) float64


class Profile:
    """Accumulates wall-clock seconds per optimiser component."""

    def __init__(self):
        self.t: dict[str, float] = defaultdict(float)
        self.n: dict[str, int] = defaultdict(int)

    def add(self, key: str, dt: float, n: int = 1):
        self.t[key] += dt
        self.n[key] += n

    def as_dict(self) -> dict:
        return {k: {"seconds": self.t[k], "calls": self.n[k]} for k in sorted(self.t)}


# ----------------------------------------------------------------------------- pymoo glue

class TierProblem(PymooProblem):
    def __init__(self, prob: Problem, evaluator: Evaluator, prof: Profile):
        super().__init__(n_var=prob.N, n_obj=3, n_ieq_constr=N_CON, xl=0, xu=2, vtype=int)
        self.prob, self.evaluator, self.prof = prob, evaluator, prof
        self.n_evals = 0

    def _evaluate(self, X, out, *args, **kwargs):
        t0 = time.perf_counter()
        Xi = np.ascontiguousarray(X, dtype=np.int8)
        t1 = time.perf_counter()
        agg = self.evaluator(Xi)
        t2 = time.perf_counter()
        F, G = derive(self.prob, agg)
        out["F"], out["G"] = F, G
        t3 = time.perf_counter()
        self.prof.add("encode", t1 - t0)
        self.prof.add("evaluate", t2 - t1, X.shape[0])
        self.prof.add("derive", t3 - t2)
        self.n_evals += X.shape[0]


class TimedRepair(Repair):
    def __init__(self, plan: RepairPlan, prof: Profile, batch_repair: Callable | None = None):
        super().__init__()
        self.plan, self.prof, self.batch_repair = plan, prof, batch_repair

    def _do(self, problem, X, **kwargs):
        t0 = time.perf_counter()
        Xi = np.asarray(X).astype(np.int8)
        if self.batch_repair is not None:
            R = self.batch_repair(Xi)
        else:
            R = np.stack([repair_fast(self.plan, x) for x in Xi]) if len(Xi) else Xi
        self.prof.add("repair", time.perf_counter() - t0, len(Xi))
        return R.astype(X.dtype if hasattr(X, "dtype") else np.int64)


class UniformTierCrossover(Crossover):
    def __init__(self, prof: Profile, prob: float = 0.9):
        super().__init__(2, 2, prob=prob)
        self.prof = prof

    def _do(self, problem, X, random_state=None, **kwargs):
        t0 = time.perf_counter()
        rng = random_state if random_state is not None else np.random.default_rng()
        _, n_matings, n_var = X.shape
        M = rng.random((n_matings, n_var)) < 0.5
        Y = np.empty_like(X)
        Y[0] = np.where(M, X[0], X[1])
        Y[1] = np.where(M, X[1], X[0])
        self.prof.add("crossover", time.perf_counter() - t0, n_matings)
        return Y


class TierResetMutation(Mutation):
    def __init__(self, prof: Profile, pm: float):
        super().__init__()
        self.prof, self.pm = prof, pm

    def _do(self, problem, X, random_state=None, **kwargs):
        t0 = time.perf_counter()
        rng = random_state if random_state is not None else np.random.default_rng()
        X = np.array(X, copy=True)
        mask = rng.random(X.shape) < self.pm
        X[mask] = rng.integers(0, 3, size=int(mask.sum()))
        self.prof.add("mutation", time.perf_counter() - t0, len(X))
        return X


class TimedSurvival(RankAndCrowding):
    def __init__(self, prof: Profile):
        super().__init__()
        self.prof = prof

    def _do(self, problem, pop, *args, **kwargs):
        t0 = time.perf_counter()
        r = super()._do(problem, pop, *args, **kwargs)
        self.prof.add("survival", time.perf_counter() - t0)
        return r


class TimedSelection(TournamentSelection):
    def __init__(self, prof: Profile):
        super().__init__(func_comp=binary_tournament)
        self.prof = prof

    def _do(self, *args, **kwargs):
        t0 = time.perf_counter()
        r = super()._do(*args, **kwargs)
        self.prof.add("selection", time.perf_counter() - t0)
        return r


class WallClockOrGen(Termination):
    """Stop after `n_gen` generations or `time_budget_s` seconds, whichever comes first."""

    def __init__(self, n_gen: int | None, time_budget_s: float | None):
        super().__init__()
        self.n_gen, self.budget, self.t0 = n_gen, time_budget_s, None

    def _update(self, algorithm):
        if self.t0 is None:
            self.t0 = time.perf_counter()
        p_gen = algorithm.n_gen / self.n_gen if self.n_gen else 0.0
        p_time = (time.perf_counter() - self.t0) / self.budget if self.budget else 0.0
        return max(p_gen, p_time)


# ----------------------------------------------------------------------------- driver

@dataclass
class NSGA2Config:
    pop_size: int = 100
    n_gen: int | None = 50
    time_budget_s: float | None = None
    mut_genes: float = 4.0  # expected mutated genes per child
    seed: int = 0
    seeding: bool = True


@dataclass
class NSGA2Result:
    X: np.ndarray  # final population placements (P, N)
    F: np.ndarray
    G: np.ndarray
    feasible: np.ndarray
    n_gen: int
    n_evals: int
    wall_s: float
    profile: dict
    history: list = field(default_factory=list)  # per generation: n_evals, t, best objectives, n_feasible


def seeded_population(prob: Problem, plan: RepairPlan, pop_size: int, rng: np.random.Generator,
                      seeding: bool = True) -> np.ndarray:
    N = prob.N
    seeds = []
    if seeding:
        B = prob.budget if np.isfinite(prob.budget) else np.inf
        seeds = [mckp(prob, B), b4_hybrid(prob, B), b2_hotness(prob, B), prob.p.copy()]
        seeds = [repair_fast(plan, s) for s in seeds]
    X = []
    for j in range(pop_size):
        if j < len(seeds):
            X.append(seeds[j])
        elif seeds:
            x = seeds[j % len(seeds)].copy()
            m = rng.random(N) < min(0.05, 20.0 / N)
            x[m] = rng.integers(0, 3, int(m.sum()))
            X.append(repair_fast(plan, x))
        else:
            X.append(repair_fast(plan, rng.integers(0, 3, N).astype(np.int8)))
    return np.stack(X).astype(np.int8)


def run_nsga2(prob: Problem, cfg: NSGA2Config, evaluator: Evaluator | None = None,
              batch_repair: Callable | None = None, initial: np.ndarray | None = None,
              progress: Callable[[dict], None] | None = None, record_front: bool = False) -> NSGA2Result:
    """`progress` (optional) receives each generation's history entry; raising inside it cancels the run.
    `record_front` adds the feasible non-dominated objective vectors of every generation to the history
    (used for hypervolume progression). Neither option changes the optimisation itself."""
    prof = Profile()
    t_start = time.perf_counter()
    t0 = time.perf_counter()
    tables = build_tables(prob)
    plan = RepairPlan(prob)
    prof.add("setup_tables_plan", time.perf_counter() - t0)
    if evaluator is None:
        evaluator = lambda X: evaluate_numpy(tables, X)  # noqa: E731
    rng = np.random.default_rng(cfg.seed)
    t0 = time.perf_counter()
    X0 = initial if initial is not None else seeded_population(prob, plan, cfg.pop_size, rng, cfg.seeding)
    prof.add("seeding", time.perf_counter() - t0)

    problem = TierProblem(prob, evaluator, prof)
    algo = NSGA2(
        pop_size=cfg.pop_size, sampling=X0.astype(np.int64),
        selection=TimedSelection(prof),
        crossover=UniformTierCrossover(prof), mutation=TierResetMutation(prof, cfg.mut_genes / prob.N),
        repair=TimedRepair(plan, prof, batch_repair), survival=TimedSurvival(prof),
        eliminate_duplicates=False,
    )
    history = []

    def callback(algorithm):
        pop = algorithm.pop
        F, G = pop.get("F"), pop.get("G")
        ok = (G <= 1e-9).all(axis=1)
        best = F[ok].min(axis=0).tolist() if ok.any() else [None] * 3
        h = {"gen": algorithm.n_gen, "n_evals": problem.n_evals,
             "t": time.perf_counter() - t_start, "n_feasible": int(ok.sum()), "best": best}
        if record_front:
            Ff = F[ok]
            if len(Ff):
                from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
                Ff = Ff[NonDominatedSorting().do(Ff, only_non_dominated_front=True)]
            h["front"] = Ff.tolist()
        history.append(h)
        if progress is not None:
            progress(h)

    res = minimize(problem, algo, WallClockOrGen(cfg.n_gen, cfg.time_budget_s), seed=cfg.seed,
                   callback=callback, verbose=False, copy_algorithm=False)
    pop = algo.pop
    X, F, G = pop.get("X").astype(np.int8), pop.get("F"), pop.get("G")
    wall = time.perf_counter() - t_start
    accounted = sum(prof.t.values())
    prof.add("framework_other", max(0.0, wall - accounted))
    return NSGA2Result(X, F, G, (G <= 1e-9).all(axis=1), algo.n_gen, problem.n_evals, wall,
                       prof.as_dict(), history)

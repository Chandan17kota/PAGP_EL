"""Explainable choice of one placement from an NSGA-II population.

Policy (documented, deterministic):
  1. Candidate set = feasible solutions (all normalised constraints g <= 1e-9).
  2. Keep the non-dominated ones (pymoo NonDominatedSorting on F = (cost, latency, GB moved)).
  3. Min-max normalise each objective over that front (a constant objective normalises to 0).
  4. Score = w . f_norm with the preference weights below; lowest score wins.
  5. Ties: lowest (score, f1, f2, f3, population index), so the result never depends on dict/hash order.
If no solution is feasible, nothing is selected here: the caller must report the infeasibility (with the
least-violating candidate and its violated constraints) instead of applying a constraint-violating plan.

Changing the preference only re-ranks VALID existing solutions; it never changes the objective model.
"""
from __future__ import annotations

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

PREFERENCES = {
    "balanced": (1 / 3, 1 / 3, 1 / 3),
    "cost": (0.6, 0.2, 0.2),
    "performance": (0.2, 0.6, 0.2),
    "stability": (0.2, 0.2, 0.6),
}
CONSTRAINT_NAMES = ["budget", "capacity_nvme", "capacity_ssd", "capacity_hdd", "iops_nvme", "iops_ssd",
                    "iops_hdd", "critical_sla", "migration_budget", "invalid_genes"]
TOL = 1e-9


def violated(g: np.ndarray) -> list[dict]:
    return [{"constraint": CONSTRAINT_NAMES[j], "value": float(g[j])} for j in range(len(g)) if g[j] > TOL]


def pareto_front(F: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Indices (into F) of feasible non-dominated solutions, ascending."""
    ok = np.flatnonzero((G <= TOL).all(axis=1))
    if ok.size == 0:
        return ok
    nd = NonDominatedSorting().do(F[ok], only_non_dominated_front=True)
    return np.sort(ok[nd])


def normalise(Ff: np.ndarray) -> np.ndarray:
    lo, hi = Ff.min(axis=0), Ff.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return (Ff - lo) / span


def select(F: np.ndarray, G: np.ndarray, preference: str = "balanced") -> dict:
    if preference not in PREFERENCES:
        raise ValueError(f"unknown preference {preference!r}; one of {sorted(PREFERENCES)}")
    front = pareto_front(F, G)
    if front.size == 0:
        cv = np.clip(G, 0, None).sum(axis=1)
        j = int(np.lexsort((np.arange(len(cv)), cv))[0])
        return {"status": "infeasible", "index": None, "least_violating": j,
                "violations": violated(G[j]), "front": [], "scores": []}
    Fn = normalise(F[front])
    w = np.array(PREFERENCES[preference])
    score = Fn @ w
    order = np.lexsort((front, F[front, 2], F[front, 1], F[front, 0], score))
    best = int(front[order[0]])
    return {"status": "ok", "index": best, "preference": preference, "weights": list(w),
            "front": front.tolist(), "scores": score.tolist(),
            "normalised": Fn.tolist(), "rank_in_front": int(order[0])}


def choices(F: np.ndarray, G: np.ndarray) -> dict:
    """The selection every preference would make (for the UI's preference selector)."""
    return {p: select(F, G, p).get("index") for p in PREFERENCES}


def hypervolume_series(fronts: list[list[list[float]]]) -> dict:
    """Hypervolume of each generation's feasible front, on ONE normalisation for the whole run:
    ideal/nadir over the union of all recorded fronts, reference point 1.1 in every objective.
    Comparable within a run (and between runs only if the same bounds are passed in)."""
    pts = [np.asarray(f) for f in fronts if len(f)]
    if not pts:
        return {"hv": [None] * len(fronts), "ideal": None, "nadir": None}
    allp = np.vstack(pts)
    return hypervolume_with_bounds(fronts, allp.min(axis=0), allp.max(axis=0))


def hypervolume_with_bounds(fronts, ideal, nadir) -> dict:
    from pymoo.indicators.hv import HV
    ideal, nadir = np.asarray(ideal, float), np.asarray(nadir, float)
    # An objective whose range is only rounding noise (e.g. backends agreeing to 1e-14) must not be stretched
    # to [0, 1]: that turns summation-order differences into large, fake hypervolume differences.
    tol = 1e-9 * np.maximum(1.0, np.maximum(np.abs(ideal), np.abs(nadir)))
    span = np.where(nadir - ideal > tol, nadir - ideal, 1.0)
    ind = HV(ref_point=np.full(3, 1.1))
    out = []
    for f in fronts:
        if not len(f):
            out.append(None)
            continue
        z = (np.asarray(f) - ideal) / span
        z = z[(z <= 1.1).all(axis=1)]
        out.append(float(ind(z)) if len(z) else 0.0)
    return {"hv": out, "ideal": ideal.tolist(), "nadir": nadir.tolist(), "ref": 1.1}

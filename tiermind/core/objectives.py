"""Canonical objective and constraint definitions (the contract every backend E0-E5 must match).

The original pymoo problem class from `tierlab` was not available. The definitions below are
reconstructed from engine.ts (makeProblem, storageCost, budgetFor, repair, limitMigration and the
reported epoch metrics) and from the research result tables (f1 cost INR, f2 weighted latency ms,
f3 GB moved). See docs/03_MATHEMATICAL_MODEL.md for derivations and the list of unverified points.

For a candidate placement x in {0, 1, 2}^N (0 = hot/NVMe, 1 = warm/SSD, 2 = cold/HDD):

  storage(x) = sum_i price[x_i] * s_i                         INR / epoch
  moved(x)   = sum_i [x_i != p_i] * s_i                       GB
  f1(x)      = storage(x) + mu * moved(x)                     INR / epoch   (minimise)
  f2(x)      = sum_i w_i * L[i, x_i] / sum_i w_i              ms            (minimise)
  f3(x)      = moved(x)                                       GB            (minimise)

with w_i = (1 + beta*sigma_i) * lambda_i  (importance- and access-weighted, beta = 3).

Constraints (feasible when every g <= 0):
  g_budget   = storage(x) - B
  g_cap[k]   = sum_{i: x_i = k} s_i      - C_k               (k = 0, 1, 2)
  g_iops[k]  = sum_{i: x_i = k} lambda_i - 0.8 * P_k         (80 % IOPS headroom)
  g_crit     = #{i : sigma_i >= 0.8 and L[i, x_i] > 1 ms}    (critical-file SLA)
  g_mig      = moved(x) - M                                   (migration budget)
  g_invalid  = #{i : x_i not in {0, 1, 2}}

Every backend returns the same 11 raw per-candidate AGGREGATES (below); F and G are derived from
them on the host by `derive`, so backends never disagree about scaling or units.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .problem import K_TIERS, Problem

# Aggregate layout (per candidate, float64). Shared with parallel_engine/include/tm_eval.h.
A_STORAGE, A_WLAT, A_MOVED = 0, 1, 2
A_GB0 = 3  # 3..5  GB per tier
A_IO0 = 6  # 6..8  IOPS per tier
A_CRIT, A_INVALID = 9, 10
N_AGG = 11
N_OBJ = 3
N_CON = 10


@dataclass
class EvalTables:
    """Per-file x per-tier contribution tables, built once per epoch on the host.

    Every backend consumes exactly these arrays, so per-element arithmetic is identical across
    E0-E5 and only the summation order (and therefore rounding) can differ.
    """

    cost: np.ndarray  # (N, K) float64  price_k * s_i
    wlat: np.ndarray  # (N, K) float64  w_i * L[i, k]
    bad: np.ndarray  # (N, K) uint8    critical file i would violate its SLA on tier k
    s: np.ndarray  # (N,)   float64
    lam: np.ndarray  # (N,)   float64
    p: np.ndarray  # (N,)   int8     current tier

    @property
    def N(self) -> int:
        return int(self.s.shape[0])


def build_tables(prob: Problem) -> EvalTables:
    if prob.K != K_TIERS:
        raise ValueError(f"TierMind-GPU backends are compiled for K = {K_TIERS} tiers")
    cost = np.ascontiguousarray(prob.price[None, :] * prob.s[:, None])
    wlat = np.ascontiguousarray(prob.w[:, None] * prob.L)
    bad = np.ascontiguousarray(((prob.crit[:, None] == 1) & (prob.allowed == 0)).astype(np.uint8))
    return EvalTables(cost, wlat, bad, np.ascontiguousarray(prob.s, dtype=np.float64),
                      np.ascontiguousarray(prob.lam, dtype=np.float64), np.ascontiguousarray(prob.p, dtype=np.int8))


def evaluate_scalar(t: EvalTables, x: np.ndarray) -> np.ndarray:
    """Literal per-file loop for ONE candidate. Slow; used only as the readable test oracle."""
    a = np.zeros(N_AGG)
    for i in range(t.N):
        k = int(x[i])
        if k < 0 or k >= K_TIERS:
            a[A_INVALID] += 1
            continue
        a[A_STORAGE] += t.cost[i, k]
        a[A_WLAT] += t.wlat[i, k]
        if k != t.p[i]:
            a[A_MOVED] += t.s[i]
        a[A_GB0 + k] += t.s[i]
        a[A_IO0 + k] += t.lam[i]
        a[A_CRIT] += t.bad[i, k]
    return a


def evaluate_numpy(t: EvalTables, X: np.ndarray) -> np.ndarray:
    """E0: vectorised NumPy evaluator for a population X of shape (P, N). Returns (P, N_AGG).

    This is the Python reference backend and the baseline the native backends are compared with.
    """
    X = np.asarray(X)
    P = X.shape[0]
    valid = (X >= 0) & (X < K_TIERS)
    Xc = np.where(valid, X, 0).astype(np.intp)
    out = np.zeros((P, N_AGG))
    rows = np.arange(t.N)[None, :]
    vf = valid.astype(np.float64)
    out[:, A_STORAGE] = (t.cost[rows, Xc] * vf).sum(1)
    out[:, A_WLAT] = (t.wlat[rows, Xc] * vf).sum(1)
    out[:, A_MOVED] = ((Xc != t.p[None, :]) * vf * t.s[None, :]).sum(1)
    for k in range(K_TIERS):
        on = (Xc == k) & valid
        out[:, A_GB0 + k] = on @ t.s
        out[:, A_IO0 + k] = on @ t.lam
    out[:, A_CRIT] = (t.bad[rows, Xc] * valid).sum(1)
    out[:, A_INVALID] = (~valid).sum(1)
    return out


def derive(prob: Problem, agg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Objectives F (P, 3) and normalised constraints G (P, 10) from raw aggregates.

    Constraints are divided by their limits so pymoo's summed constraint violation is not dominated by
    whichever unit happens to have the largest numbers (INR vs GB vs IOPS).
    """
    agg = np.atleast_2d(agg)
    W = float(prob.w.sum()) or 1.0
    m = prob.model
    F = np.column_stack([
        agg[:, A_STORAGE] + m.mu * agg[:, A_MOVED],
        agg[:, A_WLAT] / W,
        agg[:, A_MOVED],
    ])
    lim = prob.iops_limit
    G = np.empty((agg.shape[0], N_CON))
    G[:, 0] = (agg[:, A_STORAGE] - prob.budget) / prob.budget if np.isfinite(prob.budget) else -1.0
    for k in range(K_TIERS):
        G[:, 1 + k] = (agg[:, A_GB0 + k] - prob.C[k]) / max(prob.C[k], 1e-12)
        G[:, 4 + k] = (agg[:, A_IO0 + k] - lim[k]) / max(lim[k], 1e-12)
    G[:, 7] = agg[:, A_CRIT]
    G[:, 8] = (agg[:, A_MOVED] - prob.mig_budget) / max(prob.mig_budget, 1e-9) if np.isfinite(prob.mig_budget) else -1.0
    G[:, 9] = agg[:, A_INVALID]
    return F, G


def feasible(G: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    return (G <= tol).all(axis=1)

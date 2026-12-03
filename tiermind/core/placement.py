"""Storage placement algorithms B2, B3, B4, P1 (MCKP greedy), constraint repair, migration limiting and
the online P5 policy.

REUSED: literal ports of engine.ts (greedyFill, b2/b3/b4, mckp, repair, limitMigration, OnlineLite).
Loops and stable sorts follow the TypeScript exactly (JS Array.sort is stable; so is Python's sorted),
and running sums are accumulated in the same order, so placements are bit-identical to the original.
This is checked by tests/test_golden_engine.py.

ADAPTED: `repair_fast` gives the same result as `repair` (tested) but presorts the candidate-independent
repair orderings once per epoch. That is what makes repair cheap enough to run on every NSGA-II
offspring, and it is the formulation the native backends use.
"""
from __future__ import annotations

import math

import numpy as np

from .problem import Problem


def _loads(prob: Problem, x: np.ndarray) -> tuple[list[float], list[float]]:
    gb = [0.0] * prob.K
    io = [0.0] * prob.K
    s, lam = prob.s, prob.lam
    for i in range(prob.N):
        k = int(x[i])
        gb[k] += s[i]
        io[k] += lam[i]
    return gb, io


def _lim(prob: Problem) -> list[float]:
    return [float(v) * prob.model.headroom for v in prob.P]


# ----------------------------------------------------------------------------- B2 / B3 / B4

def greedy_fill(prob: Problem, order, budget: float) -> np.ndarray:
    """Start everything on the cheapest tier; walk `order` putting each file on the fastest tier that
    still has capacity, IOPS headroom and budget."""
    K, N, s, lam, price = prob.K, prob.N, prob.s, prob.lam, prob.price
    b = K - 1
    x = np.full(N, b, dtype=np.int8)
    spent = 0.0
    for i in range(N):
        spent += price[b] * s[i]
    gb, io = _loads(prob, x)
    lim = _lim(prob)
    for i in order:
        for k in range(b):
            d = (price[k] - price[b]) * s[i]
            if gb[k] + s[i] <= prob.C[k] and io[k] + lam[i] <= lim[k] and spent + d <= budget:
                x[i] = k
                spent += d
                gb[k] += s[i]; io[k] += lam[i]; gb[b] -= s[i]; io[b] -= lam[i]
                break
    return x


def b2_hotness(prob: Problem, B: float) -> np.ndarray:
    """B2: hotness-first (IOPS per GB)."""
    d = prob.lam / prob.s
    return greedy_fill(prob, sorted(range(prob.N), key=lambda i: -d[i]), B)


def b3_importance(prob: Problem, B: float) -> np.ndarray:
    """B3: semantic-importance-first; only files with sigma >= 0.5 are promoted."""
    sg = prob.sigma
    return greedy_fill(prob, sorted([i for i in range(prob.N) if sg[i] >= 0.5], key=lambda i: -sg[i]), B)


def b4_hybrid(prob: Problem, B: float) -> np.ndarray:
    """B4: importance-weighted hotness w_i / s_i."""
    d = prob.w / prob.s
    return greedy_fill(prob, sorted(range(prob.N), key=lambda i: -d[i]), B)


# ----------------------------------------------------------------------------- P1: MCKP greedy

def mckp(prob: Problem, B: float, do_repair: bool = True) -> np.ndarray:
    """P1: multiple-choice knapsack greedy. Each file's tier options are reduced to their LP-efficient
    (upper convex hull) chain in (cost, -weighted latency); upgrades are bought in order of value per
    rupee while budget, capacity and IOPS headroom allow."""
    N, K, s, w, L, price = prob.N, prob.K, prob.s, prob.w, prob.L, prob.price
    cur = np.zeros(N, dtype=np.int8)
    rank: list[dict[int, int]] = []
    incs: list[tuple[float, int, int]] = []
    spent = 0.0
    for i in range(N):
        opts = sorted([k for k in range(K) if prob.allowed[i, k]], key=lambda k: price[k])
        V = lambda j: -w[i] * L[i, j]  # noqa: E731
        Wt = lambda j: price[j] * s[i]  # noqa: E731
        hull: list[int] = []
        for k in opts:
            v, wt = V(k), Wt(k)
            if hull and v <= V(hull[-1]) + 1e-15:
                continue
            while len(hull) >= 2:
                a, bb = hull[-2], hull[-1]
                if (V(bb) - V(a)) * (wt - Wt(a)) <= (v - V(a)) * (Wt(bb) - Wt(a)):
                    hull.pop()
                else:
                    break
            hull.append(k)
        if not hull:  # not reachable with the shipped tier profiles; documented guard
            hull = [0]
        cur[i] = hull[0]
        spent += price[hull[0]] * s[i]
        rank.append({k: j for j, k in enumerate(hull)})
        for j in range(1, len(hull)):
            a, b = hull[j - 1], hull[j]
            dw = (price[b] - price[a]) * s[i]
            dv = w[i] * (L[i, a] - L[i, b])
            incs.append((dv / dw if dw > 0 else math.inf, i, b))
    gb, io = _loads(prob, cur)
    lim = _lim(prob)
    incs.sort(key=lambda t: -t[0])
    for _, i, to in incs:
        c = int(cur[i])
        if rank[i][c] >= rank[i][to]:
            continue
        d = (price[to] - price[c]) * s[i]
        if spent + d > B or gb[to] + s[i] > prob.C[to] or io[to] + prob.lam[i] > lim[to]:
            continue
        cur[i] = to
        spent += d
        gb[c] -= s[i]; io[c] -= prob.lam[i]; gb[to] += s[i]; io[to] += prob.lam[i]
    return repair(prob, cur) if do_repair else cur


# ----------------------------------------------------------------------------- repair

def repair(prob: Problem, x0: np.ndarray) -> np.ndarray:
    """Literal port of engine.ts repair (itself the sequential form of tierlab/opt/repair.py):
    1. critical files on a disallowed tier go to the slowest allowed tier;
    2. an over-full or over-loaded tier k demotes files to k+1, lowest latency-gain per GB first;
    3. an over-loaded bottom tier promotes its densest (IOPS/GB) files to the slowest tier with headroom.
    Up to 4 passes."""
    N, K, s, lam, w, L = prob.N, prob.K, prob.s, prob.lam, prob.w, prob.L
    b = K - 1
    x = np.array(x0, dtype=np.int8, copy=True)
    for i in range(N):
        if prob.crit[i] and not prob.allowed[i, x[i]]:
            for k in range(K - 1, -1, -1):
                if prob.allowed[i, k]:
                    x[i] = k
                    break
    lim = _lim(prob)
    for _ in range(4):
        gb, io = _loads(prob, x)
        for k in range(b):
            if gb[k] <= prob.C[k] + 1e-9 and io[k] <= lim[k] + 1e-9:
                continue
            on = [i for i in range(N) if x[i] == k and prob.allowed[i, k + 1]]
            on.sort(key=lambda i: w[i] * (L[i, k + 1] - L[i, k]) / s[i])
            for i in on:
                if gb[k] <= prob.C[k] + 1e-9 and io[k] <= lim[k] + 1e-9:
                    break
                x[i] = k + 1
                gb[k] -= s[i]; io[k] -= lam[i]; gb[k + 1] += s[i]; io[k + 1] += lam[i]
        if io[b] <= lim[b] + 1e-9:
            break
        dense = [i for i in range(N) if x[i] == b]
        dense.sort(key=lambda i: -(lam[i] / s[i]))
        for i in dense:
            if io[b] <= lim[b] + 1e-9:
                break
            for k in range(b - 1, -1, -1):
                if io[k] + lam[i] <= lim[k]:
                    x[i] = k
                    gb[k] += s[i]; io[k] += lam[i]; gb[b] -= s[i]; io[b] -= lam[i]
                    break
    return x


class RepairPlan:
    """Candidate-independent parts of `repair`, computed once per epoch.

    The repair orderings depend only on file attributes, never on the candidate, so one stable sort
    per tier is shared by every candidate in every generation. Per candidate, repair then becomes a
    linear scan over a presorted list instead of O(N log N) sorting.
    """

    def __init__(self, prob: Problem):
        N, K = prob.N, prob.K
        self.prob = prob
        idx = np.arange(N)
        # step 1: slowest allowed tier per file (-1 if none)
        self.fix_tier = np.full(N, -1, dtype=np.int8)
        for k in range(K):
            self.fix_tier[prob.allowed[:, k] == 1] = k
        # step 2: demotion order out of tier k (files allowed on k+1), ascending gain per GB
        self.demote_order = []
        for k in range(K - 1):
            cand = idx[prob.allowed[:, k + 1] == 1]
            key = prob.w[cand] * (prob.L[cand, k + 1] - prob.L[cand, k]) / prob.s[cand]
            self.demote_order.append(cand[np.argsort(key, kind="stable")])
        # step 3: promotion order out of the bottom tier, descending IOPS per GB
        self.dense_order = idx[np.argsort(-(prob.lam / prob.s), kind="stable")]
        self.lim = np.array(_lim(prob))


def repair_fast(plan: RepairPlan, x0: np.ndarray) -> np.ndarray:
    """Same result as `repair`, using the presorted plan and sequential (order-preserving) sums."""
    prob = plan.prob
    K, s, lam, C, lim = prob.K, prob.s, prob.lam, prob.C, plan.lim
    b = K - 1
    x = np.array(x0, dtype=np.int8, copy=True)
    x[(x < 0) | (x >= K)] = K - 1  # invalid gene -> cheapest tier (same rule as the native repair)
    bad = (prob.crit == 1) & (prob.allowed[np.arange(prob.N), x] == 0)
    x[bad] = plan.fix_tier[bad]
    for _ in range(4):
        gb = [0.0] * K
        io = [0.0] * K
        for k in range(K):  # sequential-order sums, matching the reference loop's rounding
            on = x == k
            gb[k] = float(np.add.accumulate(s[on])[-1]) if on.any() else 0.0
            io[k] = float(np.add.accumulate(lam[on])[-1]) if on.any() else 0.0
        for k in range(b):
            if gb[k] <= C[k] + 1e-9 and io[k] <= lim[k] + 1e-9:
                continue
            order = plan.demote_order[k]
            for i in order[x[order] == k]:
                if gb[k] <= C[k] + 1e-9 and io[k] <= lim[k] + 1e-9:
                    break
                x[i] = k + 1
                gb[k] -= s[i]; io[k] -= lam[i]; gb[k + 1] += s[i]; io[k + 1] += lam[i]
        if io[b] <= lim[b] + 1e-9:
            break
        order = plan.dense_order
        for i in order[x[order] == b]:
            if io[b] <= lim[b] + 1e-9:
                break
            for k in range(b - 1, -1, -1):
                if io[k] + lam[i] <= lim[k]:
                    x[i] = k
                    gb[k] += s[i]; io[k] += lam[i]; gb[b] -= s[i]; io[b] -= lam[i]
                    break
    return x


# ----------------------------------------------------------------------------- migration limit + P5

def limit_migration(prob: Problem, x: np.ndarray, M: float) -> np.ndarray:
    """Keep at most M GB of moves: critical-SLA fixes always go first, then moves by benefit per GB."""
    K, s, w, L, price, p = prob.K, prob.s, prob.w, prob.L, prob.price, prob.p
    moved = [i for i in range(prob.N) if x[i] != p[i]]
    tot = 0.0
    for i in moved:
        tot += s[i]
    if tot <= M:
        return x
    W = 0.0
    for v in w:
        W += v

    def score(i):
        return (w[i] * (L[i, p[i]] - L[i, x[i]]) / W + 1e-3 * s[i] * (price[p[i]] - price[x[i]])) / s[i]

    def must(i):
        return bool(prob.crit[i] and not prob.allowed[i, p[i]])

    moved.sort(key=lambda i: (-int(must(i)), -score(i)))
    y = np.array(x, dtype=np.int8, copy=True)
    used = 0.0
    for i in moved:
        if must(i) or used + s[i] <= M:
            used += s[i]
        else:
            y[i] = p[i]
    return repair(prob, y)


class OnlineP5:
    """P5 online policy (engine.ts OnlineLite): MCKP target + 10 % hysteresis on benefit density
    psi = w/s + migration budget M. In TierMind-GPU the MCKP target can be replaced by the NSGA-II
    decision (optimization/nsga2.py), which is the research P5 (= P4 + online controls)."""

    def __init__(self, hysteresis: float = 0.1):
        self.psi_last: np.ndarray | None = None
        self.h = hysteresis

    def apply_controls(self, prob: Problem, target: np.ndarray, M: float, first: bool) -> np.ndarray:
        psi = prob.w / prob.s
        if first or self.psi_last is None:
            self.psi_last = psi.copy()
            return target
        x = np.array(target, dtype=np.int8, copy=True)
        last = self.psi_last
        changed = np.abs(psi - last) > self.h * np.maximum(last, 1e-12)
        keep = (x != prob.p) & ~changed
        x[keep] = prob.p[keep]
        x = repair(prob, x)
        if math.isfinite(M):
            x = limit_migration(prob, x, M)
        mv = x != prob.p
        self.psi_last[mv] = psi[mv]
        return x

    def place(self, prob: Problem, B: float, M: float, first: bool) -> np.ndarray:
        return self.apply_controls(prob, mckp(prob, B), M, first)

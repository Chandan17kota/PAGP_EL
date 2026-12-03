"""The per-epoch TierMind placement problem.

`latency_matrix`, `make_problem` and `budget_for` are line-by-line ports of engine.ts
(latencyMatrix / makeProblem / budgetFor). They are verified against the original TypeScript by
tests/test_golden_engine.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .params import MODEL, Model, Tier

K_TIERS = 3  # hot (NVMe), warm (SSD), cold (HDD). The native backends are compiled for K = 3.


def seqsum(a: np.ndarray) -> float:
    """Left-to-right sum, matching the original engine's loops bit-for-bit (np.sum is pairwise)."""
    a = np.asarray(a, dtype=np.float64)
    return float(np.add.accumulate(a)[-1]) if a.size else 0.0


@dataclass
class FileSet:
    """Static file attributes (structure of arrays)."""

    cls: np.ndarray  # int8   file class index into CLASSES
    size: np.ndarray  # float64 GB
    sigma: np.ndarray  # float64 true semantic importance in [0, 1]
    read: np.ndarray  # float64 read fraction
    seq: np.ndarray  # float64 sequential fraction
    io_kb: np.ndarray  # float64 IO size, KB
    bursty: np.ndarray  # uint8

    @property
    def n(self) -> int:
        return int(self.size.shape[0])


def latency_matrix(tiers: list[Tier], f: FileSet) -> np.ndarray:
    """Expected per-IO service latency L[i, k] (ms) of file i on tier k, without queueing.

    L = read*t.read + (1-read)*t.write  [+ (1-seq)*(seek + rot/2) on HDD]  + transfer(io_kb on bw)
    """
    L = np.empty((f.n, len(tiers)), dtype=np.float64)
    for k, t in enumerate(tiers):
        a = f.read * t.read + (1.0 - f.read) * t.write
        if t.hdd:
            a = a + (1.0 - f.seq) * (t.seek + t.rot / 2.0)
        L[:, k] = a + (f.io_kb / 1024.0 / t.bw) * 1000.0
    return L


@dataclass
class Problem:
    """Everything needed to evaluate a candidate placement x in {0..K-1}^N.

    Immutable during one optimisation epoch, which is what lets the GPU keep it resident.
    """

    s: np.ndarray  # (N,)  GB
    lam: np.ndarray  # (N,)  predicted IOPS (EWMA estimate)
    sigma: np.ndarray  # (N,)  importance used by the optimiser (may be noisy)
    w: np.ndarray  # (N,)  (1 + beta*sigma) * lam
    L: np.ndarray  # (N,K) ms
    price: np.ndarray  # (K,)  INR / GB / epoch
    C: np.ndarray  # (K,)  capacity, GB
    P: np.ndarray  # (K,)  IOPS capacity
    crit: np.ndarray  # (N,)  uint8, sigma >= tau
    allowed: np.ndarray  # (N,K) uint8, tier meets the critical-latency target (always 1 for non-critical)
    p: np.ndarray  # (N,)  int8 current placement
    budget: float = np.inf  # storage-cost budget B, INR / epoch
    mig_budget: float = np.inf  # migration budget M, GB per epoch
    model: Model = field(default_factory=lambda: MODEL)

    @property
    def N(self) -> int:
        return int(self.s.shape[0])

    @property
    def K(self) -> int:
        return int(self.price.shape[0])

    @property
    def iops_limit(self) -> np.ndarray:
        return self.P * self.model.headroom


def make_problem(
    tiers: list[Tier],
    size: np.ndarray,
    L: np.ndarray,
    sigma: np.ndarray,
    lam: np.ndarray,
    p: np.ndarray,
    model: Model = MODEL,
    price: np.ndarray | None = None,
) -> Problem:
    """Port of engine.ts makeProblem. `price` may override tier prices (price-shock scenarios)."""
    total = seqsum(size)
    w = (1.0 + model.beta * sigma) * lam
    crit = (sigma >= model.tau).astype(np.uint8)
    allowed = ((crit[:, None] == 0) | (L <= model.lmax)).astype(np.uint8)
    pr = np.array([t.price for t in tiers]) if price is None else np.asarray(price, dtype=np.float64)
    return Problem(
        s=size, lam=lam, sigma=sigma, w=w, L=L, price=pr,
        C=np.array([t.cap_frac * total for t in tiers]), P=np.array([t.iops for t in tiers], dtype=np.float64),
        crit=crit, allowed=allowed, p=np.asarray(p, dtype=np.int8), model=model,
    )


def budget_for(prob: Problem, phi: float) -> float:
    """B = cheapest-everything cost + phi * (all-on-hot cost - cheapest cost). engine.ts budgetFor."""
    total = seqsum(prob.s)
    lo = float(prob.price.min()) * total
    hi = float(prob.price[0]) * total
    return lo + phi * (hi - lo)

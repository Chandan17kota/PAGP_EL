"""Seeded synthetic file population and access workload.

ADAPTED from engine.ts (makeFiles, Workload): the same six file classes, log-normal sizes, uniform
sigma per class, Gaussian-copula link between sigma and popularity (rho), Zipf(1) popularity, ML bursts
(x3 with p = 0.3, else x1/7) and popularity drift by random shuffling. Rewritten on NumPy's PCG64 so it
scales to 10^6 files; it is statistically equivalent to the original, NOT bit-identical (the golden
tests use the original engine's own numbers instead).

All workloads are SYNTHETIC. They are not enterprise traces.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtri

from ..core.params import CLASSES, MODEL
from ..core.problem import FileSet


def make_files(n: int, rng: np.random.Generator, class_shares: list[float] | None = None) -> FileSet:
    shares = np.array(class_shares if class_shares is not None else [c.share for c in CLASSES])
    counts = np.round(shares / shares.sum() * n).astype(int)
    cls = np.repeat(np.arange(len(CLASSES)), counts)[:n]
    if cls.size < n:
        cls = np.concatenate([cls, np.full(n - cls.size, 3)])
    rng.shuffle(cls)
    med = np.array([c.med_mb for c in CLASSES])[cls]
    lo = np.array([c.sigma_lo for c in CLASSES])[cls]
    hi = np.array([c.sigma_hi for c in CLASSES])[cls]
    return FileSet(
        cls=cls.astype(np.int8),
        size=np.exp(np.log(med) + 0.8 * rng.standard_normal(n)) / 1024.0,  # GB
        sigma=lo + (hi - lo) * rng.random(n),
        read=np.array([c.read for c in CLASSES])[cls],
        seq=np.array([c.seq for c in CLASSES])[cls],
        io_kb=np.array([c.io_kb for c in CLASSES])[cls].astype(np.float64),
        bursty=np.array([c.bursty for c in CLASSES], dtype=np.uint8)[cls],
    )


class Workload:
    """Per-file request rates (IOPS). `base` is the normalised Zipf popularity."""

    def __init__(self, f: FileSet, rho: float, rng: np.random.Generator, total_iops: float = MODEL.total_iops):
        n = f.n
        self.f, self.rng, self.total_iops = f, rng, total_iops
        order_sigma = np.argsort(f.sigma, kind="stable")
        z = np.empty(n)
        z[order_sigma] = ndtri((np.arange(n) + 0.5) / n)
        h = rho * z + np.sqrt(max(0.0, 1 - rho * rho)) * rng.standard_normal(n)
        rank = np.empty(n)
        rank[np.argsort(-h, kind="stable")] = np.arange(n)
        self.base = 1.0 / (rank + 1.0)
        self.base /= self.base.sum()
        self.boost = np.ones(n)  # scenario multipliers (surges)

    def shuffle(self, frac: float, idx: np.ndarray | None = None):
        """Swap popularity among a random share of files (drift), or among `idx`."""
        n = self.f.n
        if idx is None:
            m = int(round(frac * n))
            if m < 2:
                return
            idx = self.rng.choice(n, m, replace=False)
        self.base[idx] = self.base[self.rng.permutation(idx)]

    def step(self, drift: float) -> np.ndarray:
        if drift > 0:
            self.shuffle(drift)
        w = self.base * self.boost
        b = self.f.bursty == 1
        w[b] *= np.where(self.rng.random(int(b.sum())) < 0.3, 3.0, 1.0 / 7.0)
        return w / w.sum() * self.total_iops

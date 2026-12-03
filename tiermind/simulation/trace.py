"""Exogenous world: the file universe (including future arrivals) and the per-epoch demand trace.

Generated ONCE from (seed, config, workload events) before any placement policy runs. Every policy and
backend compared on the same seed therefore receives bit-identical inputs, and changing animation or
optimiser settings can never change the demand that the infrastructure experiences.

Model (extends tiermind.simulation.workload, which is unchanged):
  * popularity `base` (Zipf, sigma-correlated) and ML bursts follow Workload exactly;
  * the daily request vector is  lam = base*burst / sum_active(base*burst) * total_iops * demand_scale * boost
    i.e. the boost of a surge is applied AFTER normalisation, so a surge adds load (documented change);
  * files that have not arrived yet have zero demand and are not part of the placement problem;
  * archive arrivals use the backups/media class mix.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.params import CLASSES, MODEL
from ..core.problem import FileSet
from .workload import Workload, make_files

ARCHIVE_SHARES = [0.0, 0.0, 0.0, 0.0, 0.4, 0.6]  # media 40 %, backups 60 %


def _concat(sets: list[FileSet]) -> FileSet:
    return FileSet(*[np.concatenate([getattr(s, f) for s in sets]) for f in
                     ("cls", "size", "sigma", "read", "seq", "io_kb", "bursty")])


@dataclass
class World:
    files: FileSet  # universe, base files first, then arrivals in epoch order
    arrival: np.ndarray  # (U,) int32, -1 = present from the start, else arrival epoch
    landing: np.ndarray  # (U,) int8, landing tier of arrivals (-1 for base files)
    sigma_t: np.ndarray  # (E+1, U) semantic importance per epoch (row 0 = warm-up)
    lam_t: np.ndarray  # (E+1, U) observed IOPS per epoch (row 0 = warm-up day before epoch 0)
    surge_mask: np.ndarray  # (E+1, U) bool, file under an active critical surge
    n_base: int

    @property
    def U(self) -> int:
        return self.files.n

    def active(self, e: int) -> np.ndarray:
        """Files present during epoch e (warm-up row is e = -1)."""
        return self.arrival <= e


def build_world(n_files: int, n_epochs: int, events: list[dict], seed: int, rho: float = 0.3,
                drift: float = 0.1, total_iops: float = MODEL.total_iops) -> World:
    rng = np.random.default_rng(seed)
    base = make_files(n_files, rng)
    sets, arrival, landing = [base], [np.full(n_files, -1, np.int32)], [np.full(n_files, -1, np.int8)]
    for ev in events:  # arrivals are part of the universe from the start (deterministic ids)
        if ev["type"] in ("archive_arrival", "file_arrival"):
            k = ev["n_files"]
            fs = make_files(k, rng, ARCHIVE_SHARES if ev["type"] == "archive_arrival" else None)
            sets.append(fs)
            arrival.append(np.full(k, ev["epoch"], np.int32))
            landing.append(np.full(k, ev["landing_tier"], np.int8))
    files = _concat(sets)
    arrival = np.concatenate(arrival)
    landing = np.concatenate(landing)
    U = files.n
    wl = Workload(files, rho, rng, total_iops)
    sigma = files.sigma.copy()
    E = n_epochs
    lam_t = np.zeros((E + 1, U))
    sigma_t = np.zeros((E + 1, U))
    surge_t = np.zeros((E + 1, U), dtype=bool)
    boost = np.ones(U)
    scale_until: list[tuple[int, float]] = []  # (last epoch inclusive, factor)
    surges: list[tuple[int, np.ndarray, float]] = []
    by_epoch: dict[int, list[dict]] = {}
    for ev in events:
        by_epoch.setdefault(ev["epoch"], []).append(ev)
    names = [c.name for c in CLASSES]
    for row in range(E + 1):
        e = row - 1  # row 0 = warm-up day (e = -1)
        for ev in by_epoch.get(e, []):
            t = ev["type"]
            if t == "critical_surge":
                act = np.flatnonzero((sigma >= ev["sigma_min"]) & (arrival <= e))
                m = int(round(ev["frac"] * act.size))
                idx = np.sort(rng.choice(act, m, replace=False)) if m else np.array([], int)
                surges.append((e + ev["duration"] - 1, idx, ev["factor"]))
            elif t == "workload_reversal":
                m = int(round(ev["frac"] * U))
                idx = np.sort(rng.choice(U, m, replace=False)) if m < U else np.arange(U)
                order = idx[np.argsort(-wl.base[idx], kind="stable")]  # hottest first
                vals = np.sort(wl.base[idx])  # ascending: hottest file gets the smallest value
                wl.base[order] = vals
            elif t == "popularity_drift":
                wl.shuffle(ev["frac"])
            elif t == "importance_shift":
                cand = np.flatnonzero(files.cls == names.index(ev["cls"]))
                m = int(round(ev["frac"] * cand.size))
                if m:
                    sigma[np.sort(rng.choice(cand, m, replace=False))] = ev["sigma"]
            elif t == "demand_scale":
                scale_until.append((e + ev["duration"] - 1, ev["factor"]))
        if row > 0 and drift > 0:
            wl.shuffle(drift)
        w = wl.base.copy()
        b = files.bursty == 1
        w[b] *= np.where(rng.random(int(b.sum())) < 0.3, 3.0, 1.0 / 7.0)
        act = arrival <= e
        w[~act] = 0.0
        tot = w.sum()
        lam = w / tot * total_iops if tot > 0 else w
        boost[:] = 1.0
        for last, idx, f in surges:
            if e <= last:
                boost[idx] *= f
                surge_t[row, idx] = True
        for last, f in scale_until:
            if e <= last:
                lam *= f
        lam_t[row] = lam * boost
        sigma_t[row] = sigma
    return World(files, arrival, landing, sigma_t, lam_t, surge_t, n_files)

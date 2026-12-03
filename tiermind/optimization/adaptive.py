"""E5: calibration-based adaptive backend selection (no hard-coded thresholds).

1. Admission: a backend takes part only if it is available here AND its aggregates agree with E1 on a
   calibration population (relative error <= 1e-9, integer counts exact). E2 without OpenMP is excluded
   as a separate choice because it executes the same sequential loop as E1 (it would only add noise).
2. Calibration: for each admitted backend, measure the full evaluator call (wall clock; for CUDA this
   includes H2D/D2H transfers) at several population sizes on the current epoch's tables, median of
   `reps`, and fit  t(P, N) = a + b * P * N  by least squares (a >= 0, b >= 0).
3. Decision per epoch: predicted time of one population evaluation for every admitted backend; the
   current backend is kept unless another is predicted >= `gain` (15 %) faster for `patience` (2)
   consecutive decisions. An optional deadline marks backends whose predicted evaluator time for the
   whole optimisation exceeds it.
4. Feedback: after the epoch the measured mean time per call refits `b` (exponential smoothing, 0.5).
Every decision is returned as an explanation record (predictions, measured, reason).
"""
from __future__ import annotations

import time

import numpy as np

from ..backends import registry
from ..core.objectives import A_CRIT, EvalTables


def _agree(ref: np.ndarray, got: np.ndarray) -> float:
    if not np.array_equal(ref[:, A_CRIT:], got[:, A_CRIT:]):
        return float("inf")
    d = np.abs(ref[:, :A_CRIT] - got[:, :A_CRIT]) / np.maximum(np.abs(ref[:, :A_CRIT]), 1e-300)
    return float(d.max()) if d.size else 0.0


class AdaptiveSelector:
    def __init__(self, gain: float = 0.15, patience: int = 2, reps: int = 3, candidates=("E0", "E1", "E2", "E3", "E4")):
        self.gain, self.patience, self.reps = gain, patience, reps
        self.candidates = candidates
        self.model: dict[str, dict] = {}
        self.excluded: dict[str, str] = {}
        self.current: str | None = None
        self.streak: dict[str, int] = {}
        self.history: list[dict] = []
        self.calibration: dict = {}

    # ------------------------------------------------------------------ calibration
    def calibrate(self, t: EvalTables, pop_size: int, seed: int = 12345) -> dict:
        caps = registry.capabilities()["backends"]
        rng = np.random.default_rng(seed)
        sizes = sorted({max(2, pop_size // 4), max(2, pop_size // 2), pop_size})
        Xmax = rng.integers(0, 3, (max(sizes), t.N)).astype(np.int8)
        ref = registry.make_backend("E1", t).evaluate(Xmax) if caps["E1"]["available"] else None
        rows = []
        for key in self.candidates:
            c = caps.get(key, {})
            if not c.get("available"):
                self.excluded[key] = c.get("note") or "not available"
                continue
            if key == "E2" and not c.get("parallel"):
                self.excluded[key] = "build without OpenMP: identical sequential loop to E1"
                continue
            b = None
            try:
                b = registry.make_backend(key, t, pop_size=pop_size)
                if ref is not None:
                    err = _agree(ref, b.evaluate(Xmax))
                    if err > 1e-9:
                        self.excluded[key] = f"disagrees with E1 (max rel err {err:.2e})"
                        continue
                pts = []
                for P in sizes:
                    X = Xmax[:P]
                    b.evaluate(X)  # warm-up
                    ts = []
                    for _ in range(self.reps):
                        t0 = time.perf_counter()
                        b.evaluate(X)
                        ts.append(time.perf_counter() - t0)
                    pts.append((P * t.N, float(np.median(ts))))
                A = np.array([[1.0, w] for w, _ in pts])
                y = np.array([s for _, s in pts])
                (a, bb), *_ = np.linalg.lstsq(A, y, rcond=None)
                a, bb = max(float(a), 0.0), max(float(bb), 1e-15)
                self.model[key] = {"a": a, "b": bb, "points": pts}
                rows.append({"backend": key, "a_s": a, "b_s_per_elem": bb, "points": pts})
            except Exception as e:  # noqa: BLE001
                self.excluded[key] = f"calibration failed: {e}"
            finally:
                if b is not None:
                    b.close()
        self.calibration = {"N": t.N, "sizes": sizes, "reps": self.reps, "fits": rows,
                            "excluded": dict(self.excluded)}
        return self.calibration

    def predict(self, key: str, P: int, N: int) -> float:
        m = self.model[key]
        return m["a"] + m["b"] * P * N

    # ------------------------------------------------------------------ decision
    def choose(self, P: int, N: int, n_gen: int | None = None, deadline_s: float | None = None) -> dict:
        if not self.model:
            raise RuntimeError("AdaptiveSelector.choose() before calibrate()")
        preds = {k: self.predict(k, P, N) for k in self.model}
        evals_per_run = (n_gen or 0) * P
        feas = {k: (deadline_s is None or n_gen is None or preds[k] * (n_gen + 1) <= deadline_s) for k in preds}
        pool = [k for k in preds if feas[k]] or list(preds)
        best = min(pool, key=lambda k: (preds[k], k))
        reason: str
        if self.current is None or self.current not in preds:
            chosen, reason = best, "initial choice: lowest predicted evaluator time"
        elif best == self.current:
            chosen, reason = best, "current backend is still predicted fastest"
            self.streak = {}
        else:
            gain = 1.0 - preds[best] / preds[self.current]
            if gain >= self.gain:
                self.streak[best] = self.streak.get(best, 0) + 1
                for k in list(self.streak):
                    if k != best:
                        self.streak.pop(k)
                if self.streak[best] >= self.patience:
                    chosen, reason = best, (f"switched: {best} predicted {gain:.0%} faster for "
                                            f"{self.patience} consecutive epochs")
                    self.streak = {}
                else:
                    chosen, reason = self.current, (f"hysteresis: {best} predicted {gain:.0%} faster, "
                                                    f"{self.streak[best]}/{self.patience} epochs")
            else:
                chosen, reason = self.current, f"hysteresis: predicted gain {gain:.0%} < {self.gain:.0%}"
                self.streak = {}
        self.current = chosen
        rec = {"chosen": chosen, "reason": reason, "predicted_s": preds, "P": P, "N": N,
               "deadline_s": deadline_s, "within_deadline": feas, "evals_per_run": evals_per_run,
               "excluded": dict(self.excluded)}
        self.history.append(rec)
        return rec

    def feedback(self, key: str, P: int, N: int, measured_call_s: float) -> None:
        """Refit the slope from a measured mean evaluator call (exponential smoothing)."""
        m = self.model.get(key)
        if m is None or P * N <= 0:
            return
        b_obs = max((measured_call_s - m["a"]) / (P * N), 1e-15)
        m["b"] = 0.5 * m["b"] + 0.5 * b_obs
        if self.history:
            self.history[-1]["measured_call_s"] = measured_call_s

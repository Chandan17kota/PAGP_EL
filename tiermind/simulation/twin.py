"""Multi-epoch digital twin of a three-tier storage system: the simulation orchestration layer.

Epoch lifecycle (one epoch = one simulated day, Model.epoch_s):

  begin   apply infrastructure events, activate arrivals, build the planning problem from the FORECAST
          demand lam_hat (EWMA of past observations, Model.alpha), measure the current placement p
          ("pre") and raise planning incidents.
  decide  (decision epochs) run the configured policy on the planning problem: P4 = NSGA-II on the chosen
          backend (E0-E4, or E5 adaptive), or P1/B2/B3/B4/P5/static. Pre and post are both measured on
          the SAME forecast workload, so the reported improvement is attributable to the decision.
  commit  choose a placement (preference policy over the feasible Pareto front, or an explicit index),
          validate it (all 10 constraints), plan + schedule migrations, apply executed moves.
  end     the day happens: observed demand lam_obs is revealed. "realized" = selected placement under
          lam_obs; "no_action" = the old placement under the same lam_obs (counterfactual), so workload
          change is never credited to the optimiser. Update the EWMA forecast.

Latency is the model's analytical per-IO service latency L[i,k] (no queueing); it is labelled as such
everywhere. Capacity is fixed infrastructure: cap_frac x INITIAL data volume (x scenario multipliers),
so arrivals create real capacity pressure. The cost budget follows the active data volume at CONTRACT
(base) prices: price shocks are not compensated. Everything is synthetic.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Callable

import numpy as np

from ..backends import registry
from ..core.objectives import N_AGG, build_tables, derive, evaluate_numpy
from ..core.params import CLASSES, MODEL, PROFILES, Model
from ..core.placement import OnlineP5, RepairPlan, b2_hotness, b3_importance, b4_hybrid, limit_migration, mckp, repair
from ..core.problem import FileSet, Problem, latency_matrix, make_problem
from ..optimization import decision as dec
from ..optimization.adaptive import AdaptiveSelector
from ..optimization.nsga2 import NSGA2Config, run_nsga2
from . import migration as mig
from .scenarios import INFRA_EVENTS, WORKLOAD_EVENTS, ScenarioError, validate_events
from .trace import World, build_world

POLICIES = ("P4", "P1", "P5", "B2", "B3", "B4", "static")
DECISION_MODES = ("every_epoch", "every_k", "on_incident", "manual")
TIER_NAMES = ["NVMe", "SSD", "HDD"]


class Cancelled(Exception):
    pass


@dataclass
class SimConfig:
    name: str = "experiment"
    seed: int = 7
    n_files: int = 2000
    n_epochs: int = 12
    profile: str = "cloud"
    rho: float = 0.3  # importance-popularity correlation
    drift: float = 0.1  # daily popularity shuffle share
    phi: float = 0.05  # budget position between cheapest and all-hot cost
    mig_frac: float = 0.05  # migration budget per epoch, share of active volume
    policy: str = "P4"
    initial_policy: str = "P1"
    backend: str = "E1"  # E0..E4 or E5 (adaptive)
    preference: str = "balanced"
    decision_mode: str = "every_epoch"
    decision_every: int = 1
    pop_size: int = 60
    n_gen: int | None = 25
    time_budget_s: float | None = None
    deadline_s: float | None = None
    mut_genes: float = 4.0
    repair: str = "native"  # native (C++, bit-identical) | python
    events: list = field(default_factory=list)
    scenario_keys: list = field(default_factory=list)
    detail_files_max: int = 5000  # per-file per-epoch arrays exported up to this many files
    moves_max: int = 3000

    def validate(self) -> "SimConfig":
        if self.profile not in PROFILES:
            raise ValueError(f"profile must be one of {sorted(PROFILES)}")
        if self.policy not in POLICIES or self.initial_policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        if self.backend not in (*registry.BACKEND_KEYS, "E5"):
            raise ValueError("backend must be E0..E5")
        if self.preference not in dec.PREFERENCES:
            raise ValueError(f"preference must be one of {sorted(dec.PREFERENCES)}")
        if self.decision_mode not in DECISION_MODES:
            raise ValueError(f"decision_mode must be one of {DECISION_MODES}")
        if not 10 <= self.n_files <= 2_000_000:
            raise ValueError("n_files must be in [10, 2e6]")
        if not 1 <= self.n_epochs <= 365:
            raise ValueError("n_epochs must be in [1, 365]")
        if not 4 <= self.pop_size <= 2000 or self.pop_size % 2:
            raise ValueError("pop_size must be even and in [4, 2000]")
        if self.n_gen is None and self.time_budget_s is None:
            raise ValueError("give n_gen or time_budget_s")
        if not 0 <= self.phi <= 1 or not 0 <= self.mig_frac <= 1:
            raise ValueError("phi and mig_frac must be in [0, 1]")
        if self.decision_every < 1:
            raise ValueError("decision_every must be >= 1")
        self.events = validate_events(self.events, self.n_epochs)
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SimConfig":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**copy.deepcopy(d)).validate()


def _r(a, nd=6):
    """Compact JSON floats (significant digits), arrays to lists."""
    a = np.asarray(a, dtype=float)
    return [float(f"{v:.{nd}g}") for v in a.ravel()]


def _subset(f: FileSet, idx: np.ndarray) -> FileSet:
    return FileSet(*[getattr(f, k)[idx] for k in ("cls", "size", "sigma", "read", "seq", "io_kb", "bursty")])


class Simulation:
    """Stateful, step-wise simulation. `run()` executes every epoch with automatic decisions."""

    def __init__(self, cfg: SimConfig, on_event: Callable[[dict], None] | None = None,
                 cancel: Callable[[], bool] | None = None):
        self.cfg = cfg.validate()
        self.model: Model = MODEL
        self.on_event, self.cancel = on_event, cancel
        self.t0 = time.perf_counter()
        self.seq = 0
        self.events: list[dict] = []
        self.epochs: list[dict] = []
        self.tiers_base = PROFILES[cfg.profile]
        self.world: World = build_world(cfg.n_files, cfg.n_epochs, cfg.events, cfg.seed, cfg.rho, cfg.drift)
        w = self.world
        self.L_u = latency_matrix(self.tiers_base, w.files)
        self.U = w.U
        self.V0 = float(w.files.size[w.arrival < 0].sum())
        self.cap_mult = np.ones(3)
        self.cap_set = [None, None, None]
        self.iops_mult = np.ones(3)
        self.price_mult = np.ones(3)
        self.mig_frac = cfg.mig_frac
        self.budget_mult = 1.0
        self.x = np.full(self.U, -1, dtype=np.int8)
        self.last_move_epoch = np.full(self.U, -1, dtype=np.int32)
        self.lam_hat = np.zeros(self.U)
        self.e = 0
        self.p5 = OnlineP5()
        self.adaptive: AdaptiveSelector | None = None
        self.pending: dict | None = None
        self.prev_lam_hat: np.ndarray | None = None
        self.detail = self.U <= cfg.detail_files_max
        self._emit("SIMULATION_STARTED", {"config": cfg.to_dict(), "universe": self.U, "base_files": w.n_base,
                                          "capabilities": registry.capabilities()["backends"]})
        self._provision()

    # ------------------------------------------------------------------ infrastructure
    def _emit(self, typ: str, data: dict, epoch: int | None = None):
        ev = {"seq": self.seq, "type": typ, "epoch": self.e if epoch is None else epoch,
              "t_wall_s": round(time.perf_counter() - self.t0, 6), "data": data}
        self.seq += 1
        self.events.append(ev)
        if self.on_event:
            self.on_event(ev)
        # cancellation only at safe points: before an epoch mutates state, or inside the optimiser
        if typ in ("EPOCH_STARTED", "OPTIMIZATION_STARTED", "GENERATION_COMPLETED") and self.cancel and self.cancel():
            raise Cancelled()

    def tiers(self):
        return [replace(t, price=t.price * self.price_mult[k], iops=t.iops * self.iops_mult[k])
                for k, t in enumerate(self.tiers_base)]

    def capacity(self) -> np.ndarray:
        C = np.array([t.cap_frac * self.V0 for t in self.tiers_base])
        for k in range(3):
            if self.cap_set[k] is not None:
                C[k] = self.cap_set[k] * self.V0
        return C * self.cap_mult

    def budget(self, idx: np.ndarray) -> float:
        V = float(self.world.files.size[idx].sum())
        base = np.array([t.price for t in self.tiers_base])
        lo, hi = float(base.min()) * V, float(base[0]) * V
        return (lo + self.cfg.phi * (hi - lo)) * self.budget_mult

    def problem(self, idx: np.ndarray, lam: np.ndarray, p: np.ndarray, sigma: np.ndarray) -> Problem:
        f = self.world.files
        tiers = self.tiers()
        prob = make_problem(tiers, f.size[idx], self.L_u[idx], sigma[idx], lam[idx], p, self.model)
        prob.C = self.capacity()
        prob.budget = self.budget(idx)
        prob.mig_budget = self.mig_frac * float(f.size[idx].sum())
        return prob

    def infra_state(self, prob: Problem) -> dict:
        return {"price": _r(prob.price), "capacity_gb": _r(prob.C), "iops": _r(prob.P),
                "iops_limit": _r(prob.iops_limit), "budget": float(prob.budget),
                "mig_budget_gb": float(prob.mig_budget), "W": float(prob.w.sum())}

    # ------------------------------------------------------------------ metrics
    def metrics(self, prob: Problem, x: np.ndarray, cls: np.ndarray) -> dict:
        t = build_tables(prob)
        agg = evaluate_numpy(t, x[None, :])
        F, G = derive(prob, agg)
        a = agg[0]
        gb, io = a[3:6], a[6:9]
        crit_total = int(prob.crit.sum())
        files = np.bincount(x, minlength=3)
        by_class = np.zeros((3, len(CLASSES)), dtype=int)
        np.add.at(by_class, (x, cls), 1)
        return {
            "storage_cost": float(a[0]), "migration_cost": float(self.model.mu * a[2]), "f1_cost": float(F[0, 0]),
            "latency_ms": float(F[0, 1]), "moved_gb": float(a[2]),
            "gb": _r(gb), "iops": _r(io), "files": files.tolist(),
            "cap_util": _r(gb / np.maximum(prob.C, 1e-12)),
            "iops_util": _r(io / np.maximum(prob.P, 1e-12)),
            "iops_util_vs_limit": _r(io / np.maximum(prob.iops_limit, 1e-12)),
            "budget": float(prob.budget), "budget_util": float(a[0] / prob.budget) if prob.budget > 0 else None,
            "crit_total": crit_total, "crit_violations": int(a[9]),
            "sla_compliance": 1.0 - a[9] / crit_total if crit_total else 1.0,
            "feasible": bool((G[0] <= dec.TOL).all()), "violations": dec.violated(G[0]),
            "class_by_tier": by_class.tolist(), "total_iops": float(prob.lam.sum()),
            "total_gb": float(prob.s.sum()), "n_files": int(prob.N),
        }

    def incidents(self, m: dict, phase: str) -> list[dict]:
        out = []
        for k in range(3):
            u = m["cap_util"][k]
            if u > 1.0 + 1e-9:
                out.append({"type": "CAPACITY_EXCEEDED", "severity": "critical", "tier": k, "phase": phase,
                            "value": u, "message": f"{TIER_NAMES[k]} holds {u:.0%} of its capacity"})
            elif u >= 0.9:
                out.append({"type": "CAPACITY_PRESSURE", "severity": "warning", "tier": k, "phase": phase,
                            "value": u, "message": f"{TIER_NAMES[k]} at {u:.0%} of capacity"})
            v = m["iops_util_vs_limit"][k]
            if v > 1.0 + 1e-9:
                out.append({"type": "IOPS_OVERLOAD", "severity": "critical", "tier": k, "phase": phase, "value": v,
                            "message": f"{TIER_NAMES[k]} demand is {v:.0%} of its 80% IOPS headroom"})
            elif v >= 0.9:
                out.append({"type": "IOPS_PRESSURE", "severity": "warning", "tier": k, "phase": phase, "value": v,
                            "message": f"{TIER_NAMES[k]} at {v:.0%} of its IOPS headroom"})
        bu = m["budget_util"]
        if bu is not None and bu > 1.0 + 1e-9:
            out.append({"type": "BUDGET_EXCEEDED", "severity": "critical", "phase": phase, "value": bu,
                        "message": f"storage spend is {bu:.0%} of the budget"})
        if m["crit_violations"] > 0:
            out.append({"type": "SLA_VIOLATION", "severity": "critical", "phase": phase,
                        "value": m["crit_violations"],
                        "message": f"{m['crit_violations']} critical files on storage slower than 1 ms"})
        return out

    # ------------------------------------------------------------------ setup
    def _provision(self):
        """Initial placement (provisioning, not migration): initial_policy from an all-HDD start."""
        w = self.world
        idx = np.flatnonzero(w.active(-1))
        self.lam_hat = w.lam_t[0].copy()  # warm-up observation seeds the forecast
        p0 = np.full(idx.size, 2, dtype=np.int8)
        prob = self.problem(idx, self.lam_hat, p0, w.sigma_t[0])
        prob.mig_budget = np.inf
        x = self._heuristic(self.cfg.initial_policy if self.cfg.initial_policy not in ("P4", "static", "P5")
                            else "P1", prob)
        self.x[idx] = x
        m = self.metrics(prob, x, w.files.cls[idx])
        self.initial = {"policy": self.cfg.initial_policy, "metrics": m, "placement": self._pstr()}
        self._emit("PLACEMENT_SELECTED", {"phase": "provisioning", "policy": self.initial["policy"],
                                          "files": m["files"], "gb": m["gb"]}, epoch=-1)

    def _pstr(self) -> str:
        return "".join("-" if v < 0 else str(int(v)) for v in self.x)

    def _heuristic(self, pol: str, prob: Problem) -> np.ndarray:
        B = prob.budget
        if pol == "P1":
            return mckp(prob, B)
        if pol == "B2":
            return repair(prob, b2_hotness(prob, B))
        if pol == "B3":
            return repair(prob, b3_importance(prob, B))
        if pol == "B4":
            return repair(prob, b4_hybrid(prob, B))
        raise ValueError(pol)

    # ------------------------------------------------------------------ epoch lifecycle
    @property
    def done(self) -> bool:
        return self.e >= self.cfg.n_epochs

    def begin(self) -> dict:
        if self.done:
            raise RuntimeError("simulation finished")
        if self.pending is not None:
            raise RuntimeError("epoch already begun; commit it first")
        e, w = self.e, self.world
        self._emit("EPOCH_STARTED", {"epoch": e})
        for ev in [ev for ev in self.cfg.events if ev["epoch"] == e]:
            self._apply_infra(ev)
            self._emit("SCENARIO_TRIGGERED", {"event": ev, "family": "infra" if ev["type"] in INFRA_EVENTS
                                              else "workload"})
        new = np.flatnonzero(w.arrival == e)
        if new.size:
            self.x[new] = w.landing[new]
            act_prev = np.flatnonzero(w.arrival < e)
            # prior forecast for a new file: mean forecast of active files of its class (no peeking)
            for c in np.unique(w.files.cls[new]):
                same = act_prev[w.files.cls[act_prev] == c]
                prior = float(self.lam_hat[same].mean()) if same.size else float(self.lam_hat[act_prev].mean())
                self.lam_hat[new[w.files.cls[new] == c]] = prior
            self._emit("WORKLOAD_UPDATED", {"arrivals": int(new.size), "arrived_gb": float(w.files.size[new].sum()),
                                            "landing_tiers": np.bincount(w.landing[new], minlength=3).tolist()})
        idx = np.flatnonzero(w.active(e))
        sigma = w.sigma_t[e + 1]
        p = self.x[idx].copy()
        prob = self.problem(idx, self.lam_hat, p, sigma)
        pre = self.metrics(prob, p, w.files.cls[idx])
        inc = self.incidents(pre, "planning")
        shift = None
        if self.prev_lam_hat is not None:
            a, b = self.lam_hat[idx], self.prev_lam_hat[idx]
            shift = float(np.abs(a - b).sum() / max(b.sum(), 1e-12))
            if shift > 0.25:
                inc.append({"type": "DEMAND_SHIFT", "severity": "warning", "phase": "planning", "value": shift,
                            "message": f"forecast demand changed by {shift:.0%} (L1) since the last epoch"})
        surge = int(w.surge_mask[e + 1][idx].sum())
        self._emit("WORKLOAD_UPDATED", {"forecast_total_iops": float(self.lam_hat[idx].sum()),
                                        "active_files": int(idx.size), "surging_files": surge,
                                        "demand_shift": shift})
        for i in inc:
            self._emit("INFRASTRUCTURE_ALERT", i)
        self.pending = {"epoch": e, "idx": idx, "prob": prob, "p": p, "pre": pre, "incidents": inc,
                        "sigma": sigma, "decided": None, "demand_shift": shift, "surging": surge,
                        "prob_lam_hat": self.lam_hat.copy()}
        return self._public_pending()

    def _apply_infra(self, ev: dict):
        t = ev["type"]
        if t == "capacity_scale":
            self.cap_mult[ev["tier"]] *= ev["factor"]
        elif t == "set_capacity_frac":
            self.cap_set[ev["tier"]] = ev["frac"]
            self.cap_mult[ev["tier"]] = 1.0
        elif t == "iops_scale":
            self.iops_mult[ev["tier"]] *= ev["factor"]
        elif t == "price_scale":
            self.price_mult[ev["tier"]] *= ev["factor"]
        elif t == "set_migration_frac":
            self.mig_frac = ev["frac"]
        elif t == "budget_scale":
            self.budget_mult *= ev["factor"]

    def should_decide(self) -> bool:
        m, e = self.cfg.decision_mode, self.pending["epoch"] if self.pending else self.e
        if m == "every_epoch":
            return True
        if m == "every_k":
            return e % self.cfg.decision_every == 0
        if m == "on_incident":
            return any(i["severity"] == "critical" or i["type"] == "DEMAND_SHIFT" for i in self.pending["incidents"])
        return False

    def decide(self, policy: str | None = None, backend: str | None = None) -> dict:
        """Run the optimiser on the pending epoch. Returns the candidate set (not yet applied)."""
        pd = self.pending
        if pd is None:
            raise RuntimeError("call begin() first")
        policy = policy or self.cfg.policy
        backend = backend or self.cfg.backend
        prob, p = pd["prob"], pd["p"]
        e = pd["epoch"]
        self._emit("OPTIMIZATION_STARTED", {"policy": policy, "backend": backend if policy == "P4" else None,
                                            "N": prob.N, "P": self.cfg.pop_size if policy == "P4" else 1})
        t_start = time.perf_counter()
        out: dict = {"policy": policy, "rule_based": policy != "P4"}
        if policy == "static":
            X = p[None, :].copy()
            out["target_moves_dropped"] = 0
        elif policy in ("P1", "B2", "B3", "B4", "P5"):
            if policy == "P5":
                target = mckp(prob, prob.budget)
                X1 = self.p5.apply_controls(prob, target, prob.mig_budget, first=(e == 0))
            else:
                target = self._heuristic(policy, prob)
                X1 = limit_migration(prob, target, prob.mig_budget)
            out["target_moves"] = int((target != p).sum())
            out["target_moves_dropped"] = int(((target != p) & (X1 == p)).sum())
            out["deferred_files"] = np.flatnonzero((target != p) & (X1 == p)).tolist()[:2000]
            X = X1[None, :]
        else:
            X = self._run_p4(prob, backend, out)
        X = np.ascontiguousarray(X, dtype=np.int8)
        agg = evaluate_numpy(build_tables(prob), X)
        F, G = derive(prob, agg)
        out.update({"X": X, "F": F, "G": G, "agg": agg, "wall_s": time.perf_counter() - t_start})
        out["choices"] = dec.choices(F, G)
        out["front"] = dec.pareto_front(F, G).tolist()
        self._emit("PARETO_FRONT_UPDATED", {"front_size": len(out["front"]), "population": int(len(F)),
                                            "feasible": int((G <= dec.TOL).all(axis=1).sum()),
                                            "choices": out["choices"]})
        pd["decided"] = out
        return self._public_pending()

    def _run_p4(self, prob: Problem, backend: str, out: dict) -> np.ndarray:
        cfg = self.cfg
        tables = build_tables(prob)
        sel_rec = None
        if backend == "E5":
            if self.adaptive is None:
                self.adaptive = AdaptiveSelector()
                out["calibration"] = self.adaptive.calibrate(tables, cfg.pop_size)
            sel_rec = self.adaptive.choose(cfg.pop_size, prob.N, cfg.n_gen, cfg.deadline_s)
            key = sel_rec["chosen"]
        else:
            key = backend
        caps = registry.capabilities()["backends"][key]
        self._emit("BACKEND_SELECTED", {"requested": backend, "backend": key, "label": caps["label"],
                                        "device": caps["device"], "parallel": caps.get("parallel"),
                                        "adaptive": sel_rec})
        b = registry.make_backend(key, tables, pop_size=cfg.pop_size)
        ev = registry.TimedEvaluator(b)
        plan = RepairPlan(prob)
        rep = registry.make_repair(plan, cfg.repair)
        gens = []

        def progress(h):
            g = {"gen": h["gen"], "n_evals": h["n_evals"], "t_s": h["t"], "n_feasible": h["n_feasible"],
                 "best": h["best"], "front_size": len(h.get("front", []))}
            gens.append(g)
            self._emit("GENERATION_COMPLETED", g)

        try:
            r = run_nsga2(prob, NSGA2Config(pop_size=cfg.pop_size, n_gen=cfg.n_gen, time_budget_s=cfg.time_budget_s,
                                            mut_genes=cfg.mut_genes, seed=cfg.seed * 1000 + self.e),
                          evaluator=ev, batch_repair=rep, progress=progress, record_front=True)
        finally:
            b.close()
        hv = dec.hypervolume_series([h.get("front", []) for h in r.history])
        for g, v in zip(gens, hv["hv"]):
            g["hv"] = v
        if self.adaptive is not None and backend == "E5" and ev.calls:
            self.adaptive.feedback(key, cfg.pop_size, prob.N, ev.acc.get("total_ms", 0.0) / 1e3 / ev.calls)
        first_feasible = next((g["t_s"] for g in gens if g["n_feasible"] > 0), None)
        out.update({"backend": key, "backend_label": caps["label"], "backend_parallel": caps.get("parallel"),
                    "adaptive": sel_rec, "generations": gens, "hv_bounds": {k: hv[k] for k in ("ideal", "nadir")},
                    "profile": r.profile, "n_gen": r.n_gen, "n_evals": r.n_evals, "optimizer_wall_s": r.wall_s,
                    "evaluator": ev.summary(), "repair_mode": "native" if rep is not None else "python",
                    "time_to_first_feasible_s": first_feasible})
        return r.X

    def commit(self, index: int | None = None, preference: str | None = None) -> dict:
        """Apply a candidate (explicit index, or the preference policy). Ends the epoch."""
        pd = self.pending
        if pd is None:
            raise RuntimeError("call begin() first")
        if pd["decided"] is None and self.should_decide():
            self.decide()
        e, prob, p, idx = pd["epoch"], pd["prob"], pd["p"], pd["idx"]
        w = self.world
        cls = w.files.cls[idx]
        d = pd["decided"]
        selection: dict
        if d is None:
            x = p.copy()
            selection = {"status": "no_decision", "reason": f"decision_mode={self.cfg.decision_mode}"}
        elif d["policy"] == "static":
            x = p.copy()
            selection = {"status": "static", "reason": "baseline policy: placement never changes"}
        else:
            F, G, X = d["F"], d["G"], d["X"]
            if index is not None:
                if not 0 <= index < len(X):
                    raise ValueError("candidate index out of range")
                if not (G[index] <= dec.TOL).all():
                    raise ValueError("refusing to apply an infeasible candidate: "
                                     + ", ".join(v["constraint"] for v in dec.violated(G[index])))
                selection = {"status": "ok", "index": int(index), "preference": "manual"}
            else:
                selection = dec.select(F, G, preference or self.cfg.preference)
            if selection["status"] == "ok":
                x = X[selection["index"]].copy()
            else:
                # no feasible candidate: apply the least-violating one ONLY if it violates less than doing
                # nothing; report the infeasibility either way (never claimed as success)
                j = selection["least_violating"]
                pre_g = derive(prob, evaluate_numpy(build_tables(prob), p[None, :]))[1][0]
                cv_new, cv_old = float(np.clip(G[j], 0, None).sum()), float(np.clip(pre_g, 0, None).sum())
                if cv_new < cv_old - 1e-12:
                    x = X[j].copy()
                    selection["applied"] = "least_violating"
                else:
                    x = p.copy()
                    selection["applied"] = "kept_current"
                selection["cv_applied"] = min(cv_new, cv_old)
                selection["cv_before"] = cv_old
                inc = {"type": "INFEASIBLE_DECISION", "severity": "critical", "phase": "decision",
                       "value": len(selection["violations"]),
                       "message": "no feasible placement found; violated: " +
                                  ", ".join(v["constraint"] for v in selection["violations"]),
                       "violations": selection["violations"], "applied": selection["applied"]}
                pd["incidents"].append(inc)
                self._emit("INFRASTRUCTURE_ALERT", inc)
        post_plan = self.metrics(prob, x, cls)
        self._emit("PLACEMENT_SELECTED", {"selection": {k: v for k, v in selection.items()
                                                        if k not in ("normalised", "scores", "front")},
                                          "post_feasible": post_plan["feasible"],
                                          "post_violations": post_plan["violations"]})
        # ---- migration plan + capacity-safe schedule
        W = float(prob.w.sum())
        over = [pd["pre"]["cap_util"][k] > 1 + 1e-9 or pd["pre"]["iops_util_vs_limit"][k] > 1 + 1e-9 for k in range(3)]
        moves = mig.plan_moves(idx, p, x, prob.s, prob.w, prob.L, prob.price, prob.crit, prob.allowed, over,
                               pd["pre"]["iops_util_vs_limit"][2] > 1 + 1e-9, W, self.model.mu,
                               rule_based=(d is None or d["rule_based"]))
        gb0 = np.array([prob.s[p == k].sum() for k in range(3)])
        sch = mig.schedule(moves, gb0, prob.C, self.tiers(), self.model)
        if d is not None and d.get("target_moves_dropped"):
            pd["incidents"].append({"type": "MIGRATION_BUDGET_LIMITED", "severity": "warning", "phase": "decision",
                                    "value": d["target_moves_dropped"],
                                    "message": f"{d['target_moves_dropped']} desired moves deferred: migration "
                                               f"budget {prob.mig_budget:.0f} GB"})
        if selection.get("status") == "infeasible" and not (d and d.get("target_moves_dropped")) and any(
                v["constraint"] == "migration_budget" for v in selection["violations"]):
            pd["incidents"].append({"type": "MIGRATION_BUDGET_LIMITED", "severity": "warning", "phase": "decision",
                                    "value": None, "message": "the migration budget is among the binding "
                                                              "constraints of an infeasible epoch"})
        self._emit("MIGRATION_PLANNED", {"moves": len(moves), "gb": float(sum(m["gb"] for m in moves)),
                                         "blocked": len(sch["blocked"]), "makespan_s": sch["makespan_s"],
                                         "by_lane": self._lanes(moves)})
        if sch["blocked"]:
            for j in sch["blocked"]:
                x[np.searchsorted(idx, moves[j]["file"])] = moves[j]["src"]
            inc = {"type": "MIGRATION_BLOCKED", "severity": "warning", "phase": "migration",
                   "value": len(sch["blocked"]),
                   "message": f"{len(sch['blocked'])} moves could not be sequenced within capacity; not applied"}
            pd["incidents"].append(inc)
            self._emit("INFRASTRUCTURE_ALERT", inc)
            post_plan = self.metrics(prob, x, cls)
        if sch["window_exceeded"]:
            inc = {"type": "MIGRATION_WINDOW_EXCEEDED", "severity": "warning", "phase": "migration",
                   "value": sch["makespan_s"] / sch["window_s"],
                   "message": f"migrations need {sch['makespan_s'] / 3600:.1f} h of a {sch['window_s'] / 3600:.0f} h "
                              f"epoch at 20% bandwidth share"}
            pd["incidents"].append(inc)
            self._emit("INFRASTRUCTURE_ALERT", inc)
        executed = [moves[j] for j in sch["order"]]
        moved_ids = np.array([m["file"] for m in executed], dtype=np.int64)
        self.x[idx] = x
        if moved_ids.size:
            self.last_move_epoch[moved_ids] = e
        self._emit("MIGRATION_COMPLETED", {"executed": len(executed),
                                           "gb": float(sum(m["gb"] for m in executed)),
                                           "makespan_s": sch["makespan_s"],
                                           "sample": [{k: m[k] for k in ("file", "src", "dst", "gb", "reason")}
                                                      for m in executed[:40]]})
        # ---- the day happens: observed demand
        lam_obs = w.lam_t[e + 1]
        prob_obs = self.problem(idx, lam_obs, p, pd["sigma"])
        realized = self.metrics(prob_obs, x, cls)
        no_action = self.metrics(prob_obs, p, cls)
        obs_inc = self.incidents(realized, "observed")
        for i in obs_inc:
            self._emit("INFRASTRUCTURE_ALERT", i)
        fc_err = float(np.abs(lam_obs[idx] - self.lam_hat[idx]).sum() / max(lam_obs[idx].sum(), 1e-12))
        rec = self._record(pd, x, selection, post_plan, moves, sch, realized, no_action, obs_inc, fc_err, lam_obs)
        self.epochs.append(rec)
        self.prev_lam_hat = self.lam_hat.copy()
        a = self.model.alpha
        self.lam_hat[idx] = a * lam_obs[idx] + (1 - a) * self.lam_hat[idx]
        self._emit("EPOCH_COMPLETED", {"epoch": e, "realized": {k: realized[k] for k in
                                                               ("storage_cost", "latency_ms", "sla_compliance",
                                                                "moved_gb", "feasible")},
                                       "no_action": {k: no_action[k] for k in ("storage_cost", "latency_ms",
                                                                               "sla_compliance", "feasible")}})
        self.pending = None
        self.e += 1
        return rec

    def _lanes(self, moves):
        lanes: dict[str, dict] = {}
        for m in moves:
            k = f"{m['src']}->{m['dst']}"
            l = lanes.setdefault(k, {"n": 0, "gb": 0.0})
            l["n"] += 1
            l["gb"] += m["gb"]
        return lanes

    def _record(self, pd, x, selection, post_plan, moves, sch, realized, no_action, obs_inc, fc_err, lam_obs) -> dict:
        prob, idx, d = pd["prob"], pd["idx"], pd["decided"]
        rec = {"epoch": pd["epoch"], "active_files": int(idx.size), "infra": self.infra_state(prob),
               "placement": self._pstr(), "pre": pd["pre"], "post_plan": post_plan, "realized": realized,
               "no_action": no_action, "incidents": pd["incidents"] + obs_inc, "forecast_error_l1": fc_err,
               "demand_shift_l1": pd["demand_shift"], "surging_files": pd["surging"], "selection": selection}
        if self.detail:
            rec["lam_obs"] = _r(lam_obs, 5)
            rec["lam_hat"] = _r(pd["prob_lam_hat"], 5)  # the forecast the decision was based on
            ch = np.flatnonzero(pd["sigma"] != self.world.sigma_t[0])
            rec["sigma_changed"] = {"files": ch.tolist(), "sigma": _r(pd["sigma"][ch], 4)}
        rec["migration"] = {"moves": moves[: self.cfg.moves_max], "n_moves": len(moves),
                            "truncated": len(moves) > self.cfg.moves_max,
                            "executed_order": sch["order"][: self.cfg.moves_max], "blocked": sch["blocked"],
                            "timeline": sch["timeline"][: self.cfg.moves_max], "makespan_s": sch["makespan_s"],
                            "window_exceeded": sch["window_exceeded"], "lane_utilisation": sch["lane_utilisation"],
                            "lanes": self._lanes(moves)}
        if d is not None:
            F, G, agg = d["F"], d["G"], d["agg"]
            feas = (G <= dec.TOL).all(axis=1)
            rng = np.random.default_rng(pd["epoch"])
            ncols = min(64, prob.N)
            cols = np.sort(rng.choice(prob.N, ncols, replace=False))
            rows = np.arange(min(16, len(d["X"])))
            opt = {k: d[k] for k in ("policy", "rule_based", "wall_s", "choices", "front") if k in d}
            for k in ("backend", "backend_label", "backend_parallel", "adaptive", "generations", "hv_bounds",
                      "profile", "n_gen", "n_evals", "optimizer_wall_s", "evaluator", "repair_mode",
                      "time_to_first_feasible_s", "calibration", "target_moves", "target_moves_dropped",
                      "deferred_files"):
                if k in d:
                    opt[k] = d[k]
            opt["population"] = {"F": [_r(f) for f in F], "feasible": feas.tolist(),
                                 "cv": _r(np.clip(G, 0, None).sum(axis=1)),
                                 "gb": [_r(a[3:6]) for a in agg], "iops": [_r(a[6:9]) for a in agg],
                                 "violations": [[v["constraint"] for v in dec.violated(g)] for g in G]}
            opt["matrix_sample"] = {"files": idx[cols].tolist(), "rows": rows.tolist(),
                                    "genes": d["X"][np.ix_(rows, cols)].tolist()}
            rec["optimization"] = opt
        return rec

    def _public_pending(self) -> dict:
        pd = self.pending
        out = {"epoch": pd["epoch"], "pre": pd["pre"], "incidents": pd["incidents"], "decided": None}
        d = pd["decided"]
        if d is not None:
            F, G = d["F"], d["G"]
            out["decided"] = {"policy": d["policy"], "front": d["front"], "choices": d["choices"],
                              "F": [_r(f) for f in F], "feasible": (G <= dec.TOL).all(axis=1).tolist(),
                              "violations": [[v["constraint"] for v in dec.violated(g)] for g in G],
                              "gb": [_r(a[3:6]) for a in d["agg"]], "backend": d.get("backend"),
                              "wall_s": d["wall_s"]}
        return out

    def step(self, optimize: bool | None = None) -> dict:
        self.begin()
        if optimize or (optimize is None and self.should_decide()):
            self.decide()
        return self.commit()

    def inject(self, events: list[dict]) -> list[dict]:
        """Add scenario events during a live run (from the current epoch on). Arrival events change the file
        universe and must be scheduled before the run starts."""
        if self.pending is not None:
            raise RuntimeError("inject between epochs (after commit)")
        evs = []
        for ev in events:
            ev = dict(ev)
            ev.setdefault("epoch", self.e)
            if ev["epoch"] < self.e:
                raise ScenarioError("cannot inject an event into the past")
            if ev.get("type") in ("archive_arrival", "file_arrival"):
                raise ScenarioError("arrival events must be configured before the run starts")
            evs.append(ev)
        allv = validate_events(self.cfg.events + evs, self.cfg.n_epochs)
        if any(ev["type"] in WORKLOAD_EVENTS for ev in evs):
            new = build_world(self.cfg.n_files, self.cfg.n_epochs, allv, self.cfg.seed, self.cfg.rho, self.cfg.drift)
            if not np.array_equal(new.lam_t[: self.e + 1], self.world.lam_t[: self.e + 1]):
                raise RuntimeError("internal: regenerated trace changed the past")  # guarded invariant
            self.world = new
        self.cfg.events = allv
        for ev in evs:
            self._emit("SCENARIO_TRIGGERED", {"event": ev, "injected": True, "scheduled_epoch": ev["epoch"]})
        return evs

    def run(self) -> "Simulation":
        while not self.done:
            self.step()
        return self

    # ------------------------------------------------------------------ export
    def files_table(self) -> dict:
        f, w = self.world.files, self.world
        out = {"n": self.U, "class_names": [c.name for c in CLASSES], "cls": f.cls.tolist(),
               "size_gb": _r(f.size), "sigma0": _r(w.sigma_t[0], 4), "arrival": w.arrival.tolist(),
               "landing": w.landing.tolist(), "read": _r(f.read, 3), "seq": _r(f.seq, 3), "io_kb": _r(f.io_kb),
               "L_ms": [_r(r, 5) for r in self.L_u], "last_move_epoch": self.last_move_epoch.tolist(),
               "sigma_final": _r(w.sigma_t[-1], 4)}
        if not self.detail:
            out = {k: v for k, v in out.items() if k in ("n", "class_names")}
            out["note"] = f"per-file data omitted (n > detail_files_max={self.cfg.detail_files_max})"
        return out

    def tiers_table(self) -> list[dict]:
        return [{"index": k, "name": t.name, "base_price_inr_gb_epoch": t.price, "read_ms": t.read,
                 "write_ms": t.write, "seek_ms": t.seek, "rot_ms": t.rot, "bw_mb_s": t.bw, "iops": t.iops,
                 "cap_frac": t.cap_frac, "hdd": t.hdd} for k, t in enumerate(self.tiers_base)]

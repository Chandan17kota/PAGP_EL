"""Parallel Reality Lab experiments: fair backend comparisons on identical inputs.

Fairness rules applied everywhere:
  * every backend gets the SAME problem (same seed -> same files, workload, placement, constraints) and the
    SAME initial NSGA-II population (passed explicitly);
  * backends run one after another in one process (never concurrently: no resource contention), and the
    order alternates between repeats to cancel warm-up/thermal order effects;
  * an unavailable backend is recorded as unavailable with its reason; E2 without OpenMP is labelled;
  * hypervolume is computed on common bounds per repeat (union of every backend's fronts), so values are
    comparable between backends within a repeat.

Modes
  equal_work   identical candidate matrices -> evaluator time, agreement, throughput, speedup vs E1;
               plus the full optimiser for a fixed number of generations from the same initial population.
  timed        each backend gets the same wall-clock budget; from the recorded per-generation timestamps
               we derive equal-time results (at the budget) and deadline results (at each deadline <= budget).
"""
from __future__ import annotations

import time

import numpy as np

from ..backends import registry
from ..core.objectives import A_CRIT, build_tables, derive, evaluate_numpy
from ..core.placement import RepairPlan
from ..optimization import decision as dec
from ..optimization.nsga2 import NSGA2Config, run_nsga2, seeded_population
from ..simulation.twin import SimConfig, Simulation
from . import schema
from .hardware import hardware

E0_MAX_ELEMS = 2e7


def epoch_problem(n_files: int, seed: int, profile: str = "cloud", events: list | None = None, epoch: int = 1):
    """A realistic planning problem: epoch `epoch` of the twin with the placement left unchanged since
    provisioning, so demand has drifted away from it (forecast demand of that epoch).

    Epoch 0 is NOT used: there the current placement was just optimised by P1 for exactly that demand and
    dominates every alternative, so the feasible front is a single point and no quality race exists."""
    sim = Simulation(SimConfig(name="probe", n_files=n_files, n_epochs=epoch + 1, seed=seed, profile=profile,
                               policy="static", events=events or []))
    for _ in range(epoch):
        sim.step(optimize=False)
    sim.begin()
    return sim.pending["prob"]


def _agree(ref, got) -> dict:
    ints = bool(np.array_equal(ref[:, A_CRIT:], got[:, A_CRIT:]))
    d = np.abs(ref[:, :A_CRIT] - got[:, :A_CRIT]) / np.maximum(np.abs(ref[:, :A_CRIT]), 1e-300)
    return {"integer_exact": ints, "max_rel_err": float(d.max()) if d.size else 0.0}


def _row_unavailable(key: str) -> dict:
    c = registry.capabilities()["backends"].get(key, {})
    return {"backend": key, "status": "unavailable", "reason": c.get("note") or "not available",
            "label": c.get("label")}


def equal_work(backends: list[str], n_files: int, pop: int, reps: int = 5, warmup: int = 2, seed: int = 7,
               n_gen: int = 10, log=print) -> dict:
    prob = epoch_problem(n_files, seed)
    t = build_tables(prob)
    plan = RepairPlan(prob)
    X = seeded_population(prob, plan, pop, np.random.default_rng(seed))
    use_e0 = pop * n_files <= E0_MAX_ELEMS
    ref_key = "E0" if use_e0 else "E1"
    ref = evaluate_numpy(t, X) if use_e0 else registry.make_backend("E1", t).evaluate(X)
    _, G_ref = derive(prob, ref)
    caps = registry.capabilities()["backends"]
    rows = []
    for key in backends:
        if not registry.available(key):
            rows.append(_row_unavailable(key))
            continue
        if key == "E0" and not use_e0:
            rows.append({"backend": "E0", "status": "skipped", "reason": f"P*N > {E0_MAX_ELEMS:.0e}"})
            continue
        b = registry.make_backend(key, t, pop_size=pop)
        try:
            for _ in range(warmup):
                out = b.evaluate(X)
            out = b.evaluate(X)
            ag = _agree(ref, out)
            _, G = derive(prob, out)
            ag["feasibility_identical"] = bool(np.array_equal((G <= dec.TOL).all(1), (G_ref <= dec.TOL).all(1)))
            wall, parts = [], []
            for _ in range(reps):
                t0 = time.perf_counter()
                b.evaluate(X)
                wall.append((time.perf_counter() - t0) * 1e3)
                parts.append(dict(b.last))
            wall = np.array(wall)
            row = {"backend": key, "label": caps[key]["label"], "parallel": caps[key].get("parallel"),
                   "device": caps[key]["device"], "status": "ok", "median_ms": float(np.median(wall)),
                   "q1_ms": float(np.percentile(wall, 25)), "q3_ms": float(np.percentile(wall, 75)),
                   "min_ms": float(wall.min()), "reps": reps, "warmup": warmup, "agreement": ag,
                   "reference": ref_key, "elem_per_s": pop * n_files / (np.median(wall) / 1e3),
                   "cand_per_s": pop / (np.median(wall) / 1e3)}
            for k in ("h2d_ms", "kernel_ms", "d2h_ms"):
                if k in parts[0]:
                    row[k] = float(np.median([p[k] for p in parts]))
            if hasattr(b, "upload_ms"):
                row["table_upload_ms"] = b.upload_ms
            rows.append(row)
            log(f"  equal-work {key}: {row['median_ms']:.3f} ms  agree={ag}")
        finally:
            b.close()
    base = next((r["median_ms"] for r in rows if r["backend"] == "E1" and r["status"] == "ok"), None)
    for r in rows:
        if r["status"] == "ok" and base:
            r["speedup_vs_E1"] = base / r["median_ms"]
    # full optimiser, fixed generations, same initial population and seed
    opt = []
    X0 = seeded_population(prob, plan, pop, np.random.default_rng(seed + 1))
    first_X = None
    for key in backends:
        if not registry.available(key) or (key == "E0" and not use_e0):
            continue
        b = registry.make_backend(key, t, pop_size=pop)
        ev = registry.TimedEvaluator(b)
        try:
            r = run_nsga2(prob, NSGA2Config(pop_size=pop, n_gen=n_gen, seed=seed), evaluator=ev,
                          batch_repair=registry.make_repair(plan), initial=X0)
        finally:
            b.close()
        same = None if first_X is None else bool(np.array_equal(first_X, r.X))
        first_X = r.X if first_X is None else first_X
        opt.append({"backend": key, "wall_s": r.wall_s, "n_gen": r.n_gen, "n_evals": r.n_evals,
                    "profile": r.profile, "evaluator": ev.summary(), "n_feasible": int(r.feasible.sum()),
                    "final_population_identical_to_first": same})
        log(f"  equal-generations {key}: {r.wall_s:.2f} s")
    return {"N": n_files, "P": pop, "seed": seed, "rows": rows, "optimizer_equal_generations": opt,
            "n_gen": n_gen}


def timed(backends: list[str], n_files: int, pop: int, budget_s: float, repeats: int = 3,
          deadlines: list[float] | None = None, seed: int = 7, target_frac: float = 0.95, log=print) -> dict:
    deadlines = sorted(deadlines or [budget_s * f for f in (0.1, 0.25, 0.5, 1.0)])
    runnable = [k for k in backends if registry.available(k)]
    runs = []
    for rep in range(repeats):
        s = seed + rep
        prob = epoch_problem(n_files, s)
        t = build_tables(prob)
        plan = RepairPlan(prob)
        X0 = seeded_population(prob, plan, pop, np.random.default_rng(s))
        order = runnable if rep % 2 == 0 else runnable[::-1]
        rep_runs = {}
        for key in order:
            b = registry.make_backend(key, t, pop_size=pop)
            ev = registry.TimedEvaluator(b)
            try:
                r = run_nsga2(prob, NSGA2Config(pop_size=pop, n_gen=None, time_budget_s=budget_s, seed=s),
                              evaluator=ev, batch_repair=registry.make_repair(plan), initial=X0, record_front=True)
            finally:
                b.close()
            sel = dec.select(r.F, r.G, "balanced")
            rep_runs[key] = {"backend": key, "repeat": rep, "seed": s, "order": order.index(key),
                             "history": r.history, "wall_s": r.wall_s, "n_gen": r.n_gen, "n_evals": r.n_evals,
                             "n_feasible": int(r.feasible.sum()), "evaluator": ev.summary(),
                             "selected_F": r.F[sel["index"]].tolist() if sel["status"] == "ok" else None,
                             "profile": r.profile}
            log(f"  timed rep {rep} {key}: {r.n_gen} gens, {r.n_evals} evals in {r.wall_s:.2f} s")
        fronts = [h.get("front", []) for rr in rep_runs.values() for h in rr["history"]]
        pts = [np.asarray(f) for f in fronts if len(f)]
        if pts:
            allp = np.vstack(pts)
            ideal, nadir = allp.min(0), allp.max(0)
            for rr in rep_runs.values():
                hv = dec.hypervolume_with_bounds([h.get("front", []) for h in rr["history"]], ideal, nadir)["hv"]
                for h, v in zip(rr["history"], hv):
                    h["hv"] = v
            best = max((h.get("hv") or 0.0) for rr in rep_runs.values() for h in rr["history"])
        else:
            best = 0.0
        for rr in rep_runs.values():
            hist = rr["history"]
            rr["final_hv"] = hist[-1].get("hv") if hist else None
            rr["target_hv"] = target_frac * best
            tt = next((h["t"] for h in hist if (h.get("hv") or 0.0) >= target_frac * best and best > 0), None)
            rr["time_to_target_s"] = tt
            rr["deadlines"] = []
            for d in deadlines:
                upto = [h for h in hist if h["t"] <= d]
                last = upto[-1] if upto else None
                rr["deadlines"].append({"deadline_s": d, "generations": last["gen"] if last else 0,
                                        "evaluations": last["n_evals"] if last else 0,
                                        "feasible_incumbent": bool(last and last["n_feasible"] > 0),
                                        "hv": last.get("hv") if last else None,
                                        "target_reached": tt is not None and tt <= d})
            for h in hist:  # keep the trace compact
                h["front_size"] = len(h.pop("front", []))
            runs.append(rr)
    summary = {}
    for key in runnable:
        rs = [r for r in runs if r["backend"] == key]
        summary[key] = {
            "median_generations": float(np.median([r["n_gen"] for r in rs])),
            "median_evaluations": float(np.median([r["n_evals"] for r in rs])),
            "median_final_hv": float(np.median([r["final_hv"] or 0.0 for r in rs])),
            "deadline_success_rate": {str(d): float(np.mean([r["deadlines"][j]["target_reached"] for r in rs]))
                                      for j, d in enumerate(deadlines)},
            "feasible_incumbent_rate": {str(d): float(np.mean([r["deadlines"][j]["feasible_incumbent"] for r in rs]))
                                        for j, d in enumerate(deadlines)},
        }
    return {"N": n_files, "P": pop, "budget_s": budget_s, "repeats": repeats, "deadlines": deadlines,
            "target_frac": target_frac, "runs": runs, "summary": summary,
            "unavailable": [_row_unavailable(k) for k in backends if k not in runnable],
            "policy": "Each repeat uses a different seed (workload). Backends run sequentially, alternating "
                      "order. Time counts everything inside run_nsga2 (seeding excluded: the initial "
                      "population is shared and precomputed)."}


def comparison_document(name: str, backends: list[str], ew: list[dict] | None, tm: list[dict] | None, mode: str,
                        config: dict) -> dict:
    return schema.envelope("tiermind-gpu/comparison", name, mode, hardware(), config,
                           backends=backends, equal_work=ew or [], timed=tm or [])


def policies_document(name: str, policies: list[str], base: dict, mode: str, log=print) -> dict:
    """Same world (seed, events), different placement policies -> placement quality over time."""
    out = {}
    for pol in policies:
        cfg = SimConfig.from_dict({**base, "policy": pol, "name": f"{name}-{pol}"})
        t0 = time.perf_counter()
        sim = Simulation(cfg).run()
        series = [{"epoch": r["epoch"], "storage_cost": r["realized"]["storage_cost"],
                   "latency_ms": r["realized"]["latency_ms"], "moved_gb": r["realized"]["moved_gb"],
                   "sla_compliance": r["realized"]["sla_compliance"], "feasible": r["post_plan"]["feasible"],
                   "violations": [v["constraint"] for v in r["post_plan"]["violations"]],
                   "f1_cost": r["realized"]["f1_cost"], "incidents": len(r["incidents"])} for r in sim.epochs]
        out[pol] = {"series": series, "wall_s": time.perf_counter() - t0,
                    "summary": schema.simulation_document(sim, mode, {}, "completed")["summary"]}
        log(f"  policy {pol}: {out[pol]['wall_s']:.1f} s")
    return schema.envelope("tiermind-gpu/policies", name, mode, hardware(), base, policies=policies, results=out)

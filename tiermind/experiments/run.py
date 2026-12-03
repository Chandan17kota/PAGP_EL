"""Experiment CLI (the same entry points the API and the Colab notebook use).

    python -m tiermind.experiments.run simulate --scenario NIGHTFALL --policy P4 --backend E1
    python -m tiermind.experiments.run compare  --backends E0 E1 E2 E4 --n 2000 20000 --pop 100
    python -m tiermind.experiments.run policies --scenario NIGHTFALL
    python -m tiermind.experiments.run demo-pack [--mode colab] [--gpu]

Outputs go to results/experiments/ and are indexed in results/experiments/index.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ..backends import registry
from ..simulation.scenarios import preset_events
from ..simulation.twin import SimConfig, Simulation
from . import compare, schema
from .hardware import hardware

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "experiments"


def simulation_config(scenarios: list[str], **kw) -> SimConfig:
    events, overrides = preset_events(scenarios)
    d = {**overrides, **{k: v for k, v in kw.items() if v is not None}}
    d["events"] = events + d.get("events", [])
    d["scenario_keys"] = scenarios
    return SimConfig.from_dict(d)


def run_simulation(cfg: SimConfig, mode: str, on_event=None, cancel=None) -> dict:
    sim = Simulation(cfg, on_event=on_event, cancel=cancel)
    t0 = time.perf_counter()
    sim.run()
    sim._emit("EXPERIMENT_COMPLETED", {"wall_s": time.perf_counter() - t0, "epochs": len(sim.epochs)})
    return schema.simulation_document(sim, mode, hardware())


def index_entry(path: Path, doc: dict) -> dict:
    return {"file": path.name, "id": doc["id"], "schema": doc["schema"], "name": doc["name"],
            "created_utc": doc["created_utc"], "mode": doc["provenance"]["mode"],
            "backend": doc.get("config", {}).get("backend"), "policy": doc.get("config", {}).get("policy"),
            "scenario": doc.get("config", {}).get("scenario_keys"),
            "gpu": (doc["provenance"]["hardware"].get("gpu") or {}).get("name"),
            "openmp": doc["provenance"]["hardware"].get("openmp_enabled"),
            "status": doc.get("status", "completed")}


def write(doc: dict, name: str, out: Path = OUT) -> Path:
    errs = schema.validate(doc)
    if errs:
        raise SystemExit(f"refusing to write an invalid document: {errs}")
    p = schema.save(doc, out / f"{name}.json")
    idx_p = out / "index.json"
    idx = json.loads(idx_p.read_text()) if idx_p.exists() else {"experiments": []}
    idx["experiments"] = [e for e in idx["experiments"] if e["file"] != p.name] + [index_entry(p, doc)]
    idx_p.write_text(json.dumps(idx, indent=1))
    print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")
    return p


def reindex(out: Path = OUT) -> int:
    """Rebuild index.json from the validated documents present (e.g. after unzipping a Colab package)."""
    entries = []
    for p in sorted(out.glob("*.json*")):
        if p.name.startswith("index."):
            continue
        try:
            doc = schema.load(p)
        except Exception as e:  # noqa: BLE001 - report and skip unreadable files
            print(f"skip {p.name}: {e}")
            continue
        errs = schema.validate(doc)
        if errs:
            print(f"skip {p.name}: {errs}")
            continue
        entries.append(index_entry(p, doc))
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.json").write_text(json.dumps({"experiments": entries}, indent=1))
    print(f"indexed {len(entries)} documents in {out}")
    return len(entries)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tiermind.experiments.run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--scenario", nargs="*", default=["A"])
    s.add_argument("--policy", default="P4")
    s.add_argument("--backend", default="E1")
    s.add_argument("--n", type=int, default=None)
    s.add_argument("--epochs", type=int, default=None)
    s.add_argument("--pop", type=int, default=None)
    s.add_argument("--gen", type=int, default=None)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--preference", default="balanced")
    s.add_argument("--mode", default="batch-local", choices=schema.MODES)
    s.add_argument("--name", default=None)
    c = sub.add_parser("compare")
    c.add_argument("--backends", nargs="+", default=["E0", "E1", "E2", "E3", "E4"])
    c.add_argument("--n", type=int, nargs="+", default=[2000, 20000])
    c.add_argument("--pop", type=int, default=100)
    c.add_argument("--budget", type=float, default=5.0)
    c.add_argument("--repeats", type=int, default=3)
    c.add_argument("--skip-timed", action="store_true")
    c.add_argument("--mode", default="batch-local", choices=schema.MODES)
    c.add_argument("--name", default=None)
    p = sub.add_parser("policies")
    p.add_argument("--scenario", nargs="*", default=["NIGHTFALL"])
    p.add_argument("--policies", nargs="+", default=["static", "B2", "B4", "P1", "P5", "P4"])
    p.add_argument("--mode", default="batch-local", choices=schema.MODES)
    d = sub.add_parser("demo-pack")
    d.add_argument("--mode", default="batch-local", choices=schema.MODES)
    d.add_argument("--gpu", action="store_true", help="also run GPU experiments (needs CUDA)")
    sub.add_parser("reindex", help="rebuild results/experiments/index.json from the documents present")
    a = ap.parse_args(argv)

    if a.cmd == "simulate":
        cfg = simulation_config(a.scenario, n_files=a.n, n_epochs=a.epochs, pop_size=a.pop, n_gen=a.gen,
                                seed=a.seed, policy=a.policy, backend=a.backend, preference=a.preference,
                                name=a.name or f"sim-{'-'.join(a.scenario)}-{a.policy}-{a.backend}")
        doc = run_simulation(cfg, a.mode)
        write(doc, cfg.name)
    elif a.cmd == "compare":
        name = a.name or f"compare-{'-'.join(a.backends)}"
        ew = [compare.equal_work(a.backends, n, a.pop) for n in a.n]
        tm = [] if a.skip_timed else [compare.timed(a.backends, n, a.pop, a.budget, a.repeats) for n in a.n]
        doc = compare.comparison_document(name, a.backends, ew, tm, a.mode,
                                          {"N": a.n, "P": a.pop, "budget_s": a.budget, "repeats": a.repeats})
        write(doc, name)
    elif a.cmd == "policies":
        base = simulation_config(a.scenario, n_files=2000, n_epochs=10).to_dict()
        doc = compare.policies_document(f"policies-{'-'.join(a.scenario)}", a.policies, base, a.mode)
        write(doc, doc["name"])
    elif a.cmd == "demo-pack":
        demo_pack(a.mode, a.gpu)
    elif a.cmd == "reindex":
        reindex()


def demo_pack(mode: str, gpu: bool):
    """The offline replay package: genuinely executed runs, labelled with how they were produced."""
    tag = "gpu" if gpu else "cpu"
    sim_backend = "E4" if gpu else "E1"
    if gpu and not registry.available("E4"):
        raise SystemExit("--gpu requested but E4 is not available here")
    write(run_simulation(simulation_config(["NIGHTFALL"], n_files=2000, n_epochs=8, backend=sim_backend,
                                           name=f"Operation Nightfall ({tag})"), mode), f"nightfall-{tag}")
    for key, epochs in (("A", 8), ("B", 8), ("C", 8), ("D", 8), ("E", 8), ("F", 8), ("G", 8), ("I", 8)):
        write(run_simulation(simulation_config([key], n_files=1500, n_epochs=epochs, pop_size=40, n_gen=15,
                                               backend=sim_backend, name=f"Scenario {key} ({tag})"), mode),
              f"scenario-{key}-{tag}")
    write(run_simulation(simulation_config(["NIGHTFALL"], n_files=2000, n_epochs=8, backend="E5",
                                           name=f"Adaptive execution E5 ({tag})"), mode), f"adaptive-{tag}")
    base = simulation_config(["NIGHTFALL"], n_files=1500, n_epochs=8, pop_size=40, n_gen=15).to_dict()
    write(compare.policies_document(f"Policy comparison: Nightfall ({tag})", ["static", "B2", "B4", "P1", "P5", "P4"],
                                    base, mode), f"policies-nightfall-{tag}")
    bks = ["E0", "E1", "E2", "E3", "E4"]
    ns = [2000, 20000, 100000] if gpu else [2000, 20000]
    ew = [compare.equal_work(bks, n, 100) for n in ns]
    tm = [compare.timed(bks, n, 100, 4.0, 3) for n in ns[:2]]
    write(compare.comparison_document(f"Parallel Reality ({tag})", bks, ew, tm, mode,
                                      {"N": ns, "P": 100, "budget_s": 4.0, "repeats": 3}), f"parallel-reality-{tag}")


if __name__ == "__main__":
    sys.exit(main())

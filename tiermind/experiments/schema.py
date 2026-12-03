"""Versioned experiment documents shared by the Python engine, the Colab notebook and the frontend.

Document kinds (field `schema`):
  tiermind-gpu/simulation   a multi-epoch simulation run (events + per-epoch records)
  tiermind-gpu/comparison   Parallel Reality comparisons (equal work / equal time / deadline)
  tiermind-gpu/policies     policy comparison on one workload trace (placement quality, not speed)

`provenance.mode` says how the numbers were produced: "live-local" (this machine, through the API),
"batch-local" (CLI on this machine) or "colab" (notebook). The frontend labels recorded documents as
REPLAY and never as live computation. `validate()` checks structure before anything is rendered; the
frontend repeats the essential checks (frontend/src/lib/schema.ts).
"""
from __future__ import annotations

import gzip
import json
import time
import uuid
from pathlib import Path

SCHEMA_VERSION = "1.0"
KINDS = ("tiermind-gpu/simulation", "tiermind-gpu/comparison", "tiermind-gpu/policies")
EVENT_TYPES = {"SIMULATION_STARTED", "EPOCH_STARTED", "WORKLOAD_UPDATED", "SCENARIO_TRIGGERED",
               "INFRASTRUCTURE_ALERT", "OPTIMIZATION_STARTED", "GENERATION_COMPLETED", "BACKEND_SELECTED",
               "PARETO_FRONT_UPDATED", "PLACEMENT_SELECTED", "MIGRATION_PLANNED", "MIGRATION_COMPLETED",
               "EPOCH_COMPLETED", "EXPERIMENT_COMPLETED", "EXPERIMENT_FAILED"}

LIMITATIONS = [
    "All files, workloads and scenarios are synthetic (seeded generators); they are not enterprise traces.",
    "Latency is the analytical per-IO service latency of the TierMind model (no queueing delay).",
    "Migration timing/sequencing is a documented simulation extension (20% bandwidth share, capacity-safe order).",
    "The P4 NSGA-II driver is a reconstruction of the unavailable tierlab implementation (docs/01_SOURCE_AUDIT.md).",
    "Move explanations for NSGA-II are interpretations of the selected solution, not causal reasons.",
]


def new_id(prefix: str) -> str:
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


def envelope(kind: str, name: str, mode: str, hardware: dict, config: dict, **body) -> dict:
    assert kind in KINDS
    return {"schema": kind, "schema_version": SCHEMA_VERSION, "id": new_id(kind.split("/")[1][:3]),
            "name": name, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "provenance": {"mode": mode, "hardware": hardware}, "config": config,
            "limitations": LIMITATIONS, **body}


def simulation_document(sim, mode: str, hardware: dict, status: str = "completed", error: str | None = None) -> dict:
    epochs = sim.epochs
    summary = {}
    if epochs:
        ok = [r for r in epochs]
        summary = {
            "epochs": len(ok),
            "total_moved_gb": sum(r["realized"]["moved_gb"] for r in ok),
            "mean_latency_ms": sum(r["realized"]["latency_ms"] for r in ok) / len(ok),
            "mean_latency_no_action_ms": sum(r["no_action"]["latency_ms"] for r in ok) / len(ok),
            "mean_storage_cost": sum(r["realized"]["storage_cost"] for r in ok) / len(ok),
            "mean_sla_compliance": sum(r["realized"]["sla_compliance"] for r in ok) / len(ok),
            "infeasible_epochs": sum(1 for r in ok if not r["post_plan"]["feasible"]),
            "incidents": sum(len(r["incidents"]) for r in ok),
            "optimizer_wall_s": sum(r.get("optimization", {}).get("optimizer_wall_s", 0.0) for r in ok),
            "evaluated_candidates": sum(r.get("optimization", {}).get("n_evals", 0) for r in ok),
        }
    doc = envelope("tiermind-gpu/simulation", sim.cfg.name, mode, hardware, sim.cfg.to_dict(),
                   status=status, error=error, tiers=sim.tiers_table(), files=sim.files_table(),
                   initial=sim.initial, epochs=epochs, events=sim.events, summary=summary,
                   adaptive=(sim.adaptive.history if sim.adaptive else None))
    return doc


MODES = ("live-local", "batch-local", "colab")


def validate(doc: dict) -> list[str]:
    """Structural validation; returns a list of problems (empty = valid)."""
    errs = []
    if not isinstance(doc, dict):
        return ["document is not a JSON object"]
    if doc.get("schema") not in KINDS:
        errs.append(f"unknown schema {doc.get('schema')!r}")
    v = str(doc.get("schema_version", ""))
    if v.split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        errs.append(f"incompatible schema_version {v!r} (expected {SCHEMA_VERSION})")
    for k in ("id", "name", "created_utc", "provenance", "config"):
        if k not in doc:
            errs.append(f"missing {k!r}")
    mode = (doc.get("provenance") or {}).get("mode")
    if "provenance" in doc and mode not in MODES:
        errs.append(f"unknown provenance mode {mode!r} (expected one of {', '.join(MODES)})")
    if doc.get("schema") == "tiermind-gpu/simulation":
        for k in ("tiers", "files", "epochs", "events"):
            if k not in doc:
                errs.append(f"missing {k!r}")
        prev = -1
        for ev in doc.get("events", []):
            if ev.get("type") not in EVENT_TYPES:
                errs.append(f"unknown event type {ev.get('type')!r}")
                break
            if ev.get("seq", -1) <= prev:
                errs.append("event sequence numbers are not strictly increasing")
                break
            prev = ev["seq"]
        U = doc.get("files", {}).get("n")
        for r in doc.get("epochs", []):
            if U is not None and len(r.get("placement", "")) != U:
                errs.append(f"epoch {r.get('epoch')}: placement length != number of files")
                break
    return errs


def save(doc: dict, path: str | Path, compress: bool | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dumps(doc)
    if compress or (compress is None and path.suffix == ".gz"):
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(data)
    else:
        path.write_text(data, encoding="utf-8")
    return path


def load(path: str | Path) -> dict:
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def clean(o):
    """Non-finite floats -> None (JSON has no Infinity/NaN), numpy scalars/arrays -> Python."""
    import math

    import numpy as np
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def dumps(doc) -> str:
    return json.dumps(clean(doc), separators=(",", ":"), allow_nan=False, default=_default)


def _default(o):
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")

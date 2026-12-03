"""Operational scenarios as validated, deterministic event schedules.

A scenario is a list of events {"type": ..., "epoch": e, ...}. Two families:

  workload events   change the exogenous request trace (applied when the trace is generated, BEFORE any
                    policy runs, so every algorithm/backend compared on a seed sees identical demand)
  infra events      change prices, capacities, IOPS, the migration budget or the cost budget from `epoch`
                    onward (multipliers compose; `set_*` events replace)

Application order inside one epoch: events sorted stably by epoch, then applied in the order given.
Every event is validated up front; contradictory combinations (two `set_` events for the same quantity
and tier in the same epoch) are rejected instead of silently picking one.

All scenarios are SYNTHETIC stress conditions on a synthetic workload, not replays of real incidents.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

WORKLOAD_EVENTS = {"critical_surge", "workload_reversal", "popularity_drift", "importance_shift",
                   "demand_scale", "archive_arrival", "file_arrival"}
INFRA_EVENTS = {"capacity_scale", "set_capacity_frac", "iops_scale", "price_scale", "set_migration_frac",
                "budget_scale"}
ALL_EVENTS = WORKLOAD_EVENTS | INFRA_EVENTS

# what each event type accepts: name -> (type, required, default, (lo, hi))
PARAMS = {
    "critical_surge": {"duration": (int, False, 3, (1, 10_000)), "factor": (float, False, 6.0, (1.0, 1000.0)),
                       "sigma_min": (float, False, 0.8, (0.0, 1.0)), "frac": (float, False, 0.5, (0.0, 1.0))},
    "workload_reversal": {"frac": (float, False, 1.0, (0.0, 1.0))},
    "popularity_drift": {"frac": (float, False, 0.3, (0.0, 1.0))},
    "importance_shift": {"cls": (str, True, None, None), "sigma": (float, True, None, (0.0, 1.0)),
                         "frac": (float, False, 1.0, (0.0, 1.0))},
    "demand_scale": {"factor": (float, True, None, (0.01, 100.0)), "duration": (int, False, 10_000, (1, 10_000))},
    "archive_arrival": {"n_files": (int, True, None, (1, 5_000_000)), "landing_tier": (int, False, 2, (0, 2))},
    "file_arrival": {"n_files": (int, True, None, (1, 5_000_000)), "landing_tier": (int, False, 1, (0, 2))},
    "capacity_scale": {"tier": (int, True, None, (0, 2)), "factor": (float, True, None, (0.001, 1000.0))},
    "set_capacity_frac": {"tier": (int, True, None, (0, 2)), "frac": (float, True, None, (0.0001, 100.0))},
    "iops_scale": {"tier": (int, True, None, (0, 2)), "factor": (float, True, None, (0.001, 1000.0))},
    "price_scale": {"tier": (int, True, None, (0, 2)), "factor": (float, True, None, (0.01, 100.0))},
    "set_migration_frac": {"frac": (float, True, None, (0.0, 1.0))},
    "budget_scale": {"factor": (float, True, None, (0.01, 100.0))},
}

DESCRIPTIONS = {
    "critical_surge": "Demand for a share of semantically important files (sigma >= sigma_min) is multiplied "
                      "by `factor` for `duration` epochs. Applied after normalisation, so it ADDS load.",
    "workload_reversal": "Popularity ranking is inverted for `frac` of the files: hot becomes cold and vice versa.",
    "popularity_drift": "Popularity is shuffled among a random `frac` of the files (one-off drift burst).",
    "importance_shift": "Semantic importance of `frac` of the files of class `cls` is set to `sigma` "
                        "(explicitly labelled synthetic scenario input, not an AI model output).",
    "demand_scale": "Aggregate request rate multiplied by `factor` for `duration` epochs.",
    "archive_arrival": "`n_files` large, rarely accessed files (backups/media) arrive on `landing_tier`.",
    "file_arrival": "`n_files` new files with the default class mix arrive on `landing_tier`.",
    "capacity_scale": "Capacity of `tier` multiplied by `factor` from this epoch on.",
    "set_capacity_frac": "Capacity of `tier` set to `frac` x the INITIAL data volume.",
    "iops_scale": "IOPS capability of `tier` multiplied by `factor`.",
    "price_scale": "Price of `tier` multiplied by `factor`. The cost budget is NOT raised to compensate.",
    "set_migration_frac": "Migration budget per epoch set to `frac` x the active data volume.",
    "budget_scale": "Storage-cost budget multiplied by `factor`.",
}


class ScenarioError(ValueError):
    pass


def validate_events(events: list[dict], n_epochs: int) -> list[dict]:
    """Return a normalised, defaulted, stably epoch-sorted copy, or raise ScenarioError."""
    out = []
    for j, ev in enumerate(events or []):
        if not isinstance(ev, dict):
            raise ScenarioError(f"event #{j} is not an object")
        typ = ev.get("type")
        if typ not in ALL_EVENTS:
            raise ScenarioError(f"event #{j}: unknown type {typ!r}")
        e = ev.get("epoch")
        if not isinstance(e, int) or isinstance(e, bool) or not 0 <= e < n_epochs:
            raise ScenarioError(f"event #{j} ({typ}): epoch must be an integer in [0, {n_epochs - 1}]")
        norm = {"type": typ, "epoch": e}
        spec = PARAMS[typ]
        for k in ev:
            if k not in spec and k not in ("type", "epoch", "label"):
                raise ScenarioError(f"event #{j} ({typ}): unknown parameter {k!r}")
        for k, (ty, req, default, rng) in spec.items():
            if k not in ev:
                if req:
                    raise ScenarioError(f"event #{j} ({typ}): missing {k!r}")
                norm[k] = default
                continue
            v = ev[k]
            try:
                v = ty(v)
            except (TypeError, ValueError):
                raise ScenarioError(f"event #{j} ({typ}): {k} must be {ty.__name__}") from None
            if rng is not None and not rng[0] <= v <= rng[1]:
                raise ScenarioError(f"event #{j} ({typ}): {k}={v} outside [{rng[0]}, {rng[1]}]")
            norm[k] = v
        if typ == "importance_shift":
            from ..core.params import CLASSES
            if norm["cls"] not in [c.name for c in CLASSES]:
                raise ScenarioError(f"event #{j}: unknown file class {norm['cls']!r}")
        if "label" in ev:
            norm["label"] = str(ev["label"])[:80]
        out.append(norm)
    out.sort(key=lambda d: d["epoch"])  # stable: same-epoch events keep their given order
    seen = set()
    for ev in out:
        if ev["type"] in ("set_capacity_frac",):
            key = (ev["type"], ev["epoch"], ev["tier"])
        elif ev["type"] == "set_migration_frac":
            key = (ev["type"], ev["epoch"])
        else:
            continue
        if key in seen:
            raise ScenarioError(f"contradictory events: two {ev['type']} at epoch {ev['epoch']}")
        seen.add(key)
    return out


@dataclass(frozen=True)
class ScenarioPreset:
    key: str
    name: str
    summary: str
    events: tuple
    overrides: tuple = ()  # (config key, value) pairs

    def to_dict(self):
        return {"key": self.key, "name": self.name, "summary": self.summary,
                "events": [dict(e) for e in self.events], "overrides": dict(self.overrides)}


PRESETS: dict[str, ScenarioPreset] = {p.key: p for p in [
    ScenarioPreset("A", "Normal enterprise operations",
                   "Ordinary daily popularity drift; baseline optimisation behaviour.", ()),
    ScenarioPreset("B", "Critical data surge",
                   "Half of the critical files see 8x demand for 4 epochs from epoch 3.",
                   ({"type": "critical_surge", "epoch": 3, "duration": 4, "factor": 8.0, "sigma_min": 0.8,
                     "frac": 0.5},)),
    ScenarioPreset("C", "Hot storage saturation",
                   "NVMe capacity shrinks to 2% of the data volume at epoch 2 (e.g. a failed shelf).",
                   ({"type": "set_capacity_frac", "epoch": 2, "tier": 0, "frac": 0.02},)),
    ScenarioPreset("D", "Storage price shock",
                   "NVMe and SSD prices rise 80% at epoch 3; the budget is not raised.",
                   ({"type": "price_scale", "epoch": 3, "tier": 0, "factor": 1.8},
                    {"type": "price_scale", "epoch": 3, "tier": 1, "factor": 1.8})),
    ScenarioPreset("E", "Archive accumulation",
                   "Large, rarely accessed backup/media files arrive on SSD at epochs 2 and 5.",
                   ({"type": "archive_arrival", "epoch": 2, "n_files": 200, "landing_tier": 1},
                    {"type": "archive_arrival", "epoch": 5, "n_files": 200, "landing_tier": 1})),
    ScenarioPreset("F", "Workload reversal",
                   "At epoch 3 the popularity ranking inverts: cold files become hot and hot files cool down.",
                   ({"type": "workload_reversal", "epoch": 3, "frac": 1.0},)),
    ScenarioPreset("G", "Migration restriction",
                   "From epoch 2 only 0.5% of the data volume may move per epoch.",
                   ({"type": "set_migration_frac", "epoch": 2, "frac": 0.005},)),
    ScenarioPreset("H", "Large-scale computational stress test",
                   "50,000 files and a population of 200: the computational motivation for parallel evaluation.",
                   (), (("n_files", 50000), ("pop_size", 200), ("n_gen", 20), ("n_epochs", 3))),
    ScenarioPreset("I", "Infrastructure expansion",
                   "At epoch 3 NVMe capacity doubles and HDD IOPS triple (new spindles).",
                   ({"type": "capacity_scale", "epoch": 3, "tier": 0, "factor": 2.0},
                    {"type": "iops_scale", "epoch": 3, "tier": 2, "factor": 3.0})),
    ScenarioPreset("NIGHTFALL", "Operation Nightfall",
                   "Healthy start -> critical surge at epoch 2 -> NVMe restricted to 1.5% and migration to "
                   "1% of volume at epoch 3 -> recovery.",
                   ({"type": "critical_surge", "epoch": 2, "duration": 4, "factor": 10.0, "sigma_min": 0.8,
                     "frac": 0.6, "label": "Critical workload surge"},
                    {"type": "set_capacity_frac", "epoch": 3, "tier": 0, "frac": 0.015,
                     "label": "NVMe shelf degraded"},
                    {"type": "set_migration_frac", "epoch": 3, "frac": 0.01, "label": "Migration window cut"})),
]}


def preset_events(keys: list[str]) -> tuple[list[dict], dict]:
    """Combine presets (J = custom = any combination). Overrides from several presets must agree."""
    events, overrides = [], {}
    for k in keys:
        if k not in PRESETS:
            raise ScenarioError(f"unknown scenario preset {k!r}")
        p = PRESETS[k]
        events += copy.deepcopy([dict(e) for e in p.events])
        for ck, v in p.overrides:
            if ck in overrides and overrides[ck] != v:
                raise ScenarioError(f"presets disagree on {ck}: {overrides[ck]} vs {v}")
            overrides[ck] = v
    return events, overrides

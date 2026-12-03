"""Migration planning, explanation and scheduling.

plan_moves      the explicit list of (file, src, dst, GB) between the current and the selected placement,
                with each move's objective deltas and a reason code.
explain         reason codes are derived from the move's measured effect (and, for rule-based policies,
                from the rule that produced it). For NSGA-II they are labelled `interpretation`: an
                evolutionary search has no unique causal reason per gene.
schedule        DOCUMENTED SIMULATION EXTENSION (not part of the original TierMind model):
                * capacity-safe order: a move starts only when its destination tier has room, so
                  intermediate states never exceed capacity (a feasible final placement does NOT imply a
                  feasible sequence: tiers can block each other). Demotions go first because they free
                  fast tiers. Moves that can never start are reported as BLOCKED and NOT applied.
                * timing: a move of s GB on lane (src -> dst) takes s*1024 / (share * min(bw_src, bw_dst))
                  seconds (share = Model.share = 20 % of the slower tier's bandwidth, chunking ignored).
                  Lanes run in parallel, moves within a lane sequentially. If a lane needs more than one
                  epoch the overrun is reported; by default the moves still complete (not deferred).
"""
from __future__ import annotations

import numpy as np

from ..core.params import Model, Tier

REASONS = {
    "sla_fix": "Moved to satisfy the critical-file latency SLA (current tier violates L <= 1 ms).",
    "capacity_relief": "Demoted to relieve a tier that exceeds its capacity or IOPS limit.",
    "iops_relief": "Promoted out of an IOPS-saturated HDD tier.",
    "promote_demand": "Promoted: its importance-weighted access demand makes the latency gain worth the cost.",
    "demote_cost": "Demoted to cheaper storage: its demand no longer justifies the faster tier's price.",
    "rebalance": "Moved as part of a trade-off with no single dominant effect.",
}


def plan_moves(ids: np.ndarray, p: np.ndarray, x: np.ndarray, s: np.ndarray, w: np.ndarray, L: np.ndarray,
               price: np.ndarray, crit: np.ndarray, allowed: np.ndarray, over_tier: list[bool], hdd_iops_over: bool,
               W: float, mu: float, rule_based: bool) -> list[dict]:
    moved = np.flatnonzero(x != p)
    out = []
    for i in moved:
        a, b = int(p[i]), int(x[i])
        d_cost = float((price[b] - price[a]) * s[i])
        d_lat = float(w[i] * (L[i, b] - L[i, a]) / W) if W > 0 else 0.0
        if crit[i] and not allowed[i, a] and allowed[i, b]:
            r = "sla_fix"
        elif b > a and over_tier[a]:
            r = "capacity_relief"
        elif a == 2 and b < a and hdd_iops_over:
            r = "iops_relief"
        elif b < a and d_lat < 0:
            r = "promote_demand"
        elif b > a and d_cost < 0:
            r = "demote_cost"
        else:
            r = "rebalance"
        out.append({"file": int(ids[i]), "src": a, "dst": b, "gb": float(s[i]), "d_cost": d_cost,
                    "d_latency_ms": d_lat, "migration_cost": float(mu * s[i]), "reason": r,
                    "basis": "rule" if rule_based else "interpretation"})
    return out


def schedule(moves: list[dict], gb0: np.ndarray, C: np.ndarray, tiers: list[Tier], model: Model) -> dict:
    """Capacity-safe execution order + per-lane timing. Returns executed, blocked and the timeline."""
    gb = np.array(gb0, dtype=float)
    pending = sorted(range(len(moves)), key=lambda j: (-(moves[j]["dst"] - moves[j]["src"]), j))
    order: list[int] = []
    progress = True
    while pending and progress:
        progress = False
        rest = []
        for j in pending:
            m = moves[j]
            if gb[m["dst"]] + m["gb"] <= C[m["dst"]] + 1e-9 or m["dst"] == m["src"]:
                gb[m["src"]] -= m["gb"]
                gb[m["dst"]] += m["gb"]
                order.append(j)
                progress = True
            else:
                rest.append(j)
        pending = rest
    lanes: dict[tuple[int, int], float] = {}
    timeline = []
    for j in order:
        m = moves[j]
        lane = (m["src"], m["dst"])
        bw = model.share * min(tiers[m["src"]].bw, tiers[m["dst"]].bw)  # MB/s
        dur = m["gb"] * 1024.0 / bw
        t0 = lanes.get(lane, 0.0)
        lanes[lane] = t0 + dur
        timeline.append({"move": j, "start_s": t0, "end_s": t0 + dur})
    makespan = max(lanes.values()) if lanes else 0.0
    lane_util = {f"{a}->{b}": v / model.epoch_s for (a, b), v in lanes.items()}
    return {"order": order, "blocked": pending, "timeline": timeline, "makespan_s": makespan,
            "window_s": model.epoch_s, "window_exceeded": makespan > model.epoch_s, "lane_utilisation": lane_util}

"""Bit-exact agreement between the Python port and the ORIGINAL TierMind engine (engine.ts).

Fixture produced by tools/golden/dump_engine.js from TierMind-main @ c3013f1.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from tiermind.core.params import PROFILES
from tiermind.core.placement import (OnlineP5, RepairPlan, b2_hotness, b3_importance, b4_hybrid, mckp, repair,
                                     repair_fast)
from tiermind.core.problem import FileSet, budget_for, latency_matrix, make_problem

FIX = json.loads((Path(__file__).parent / "fixtures" / "golden_engine.json").read_text())
CASES = FIX["cases"]
IDS = [f"{c['profile']}-{c['n']}" for c in CASES]


def build(c, lam=None, p=None):
    tiers = PROFILES[c["profile"]]
    n = c["n"]
    L = np.array(c["L"]).reshape(n, 3)
    lam = np.array(c["lam"] if lam is None else lam)
    p = np.full(n, 2, dtype=np.int8) if p is None else np.array(p, dtype=np.int8)
    return make_problem(tiers, np.array(c["files"]["size"]), L, np.array(c["sigma"]), lam, p)


@pytest.mark.parametrize("c", CASES, ids=IDS)
def test_latency_matrix(c):
    f = c["files"]
    n = c["n"]
    fs = FileSet(cls=np.array(f["cls"], dtype=np.int8), size=np.array(f["size"]), sigma=np.zeros(n),
                 read=np.array(f["read"]), seq=np.array(f["seq"]), io_kb=np.array(f["ioKb"]),
                 bursty=np.zeros(n, dtype=np.uint8))
    L = latency_matrix(PROFILES[c["profile"]], fs)
    np.testing.assert_array_equal(L.ravel(), np.array(c["L"]))


@pytest.mark.parametrize("c", CASES, ids=IDS)
def test_budget_and_baselines(c):
    prob = build(c)
    for bc in c["budgets"]:
        B = budget_for(prob, bc["phi"])
        assert B == bc["B"]
        np.testing.assert_array_equal(b2_hotness(prob, B), bc["b2"], err_msg="B2")
        np.testing.assert_array_equal(b3_importance(prob, B), bc["b3"], err_msg="B3")
        np.testing.assert_array_equal(b4_hybrid(prob, B), bc["b4"], err_msg="B4")
        np.testing.assert_array_equal(mckp(prob, B), bc["p1"], err_msg="P1")


@pytest.mark.parametrize("c", CASES, ids=IDS)
def test_repair_and_fast_repair(c):
    prob = build(c)
    plan = RepairPlan(prob)
    for rc in c["repair"]:
        x = np.array(rc["x"], dtype=np.int8)
        np.testing.assert_array_equal(repair(prob, x), rc["out"])
        np.testing.assert_array_equal(repair_fast(plan, x), rc["out"])


@pytest.mark.parametrize("c", CASES, ids=IDS)
def test_online_p5(c):
    on = c["online"]
    o = OnlineP5()
    prob = build(c)
    x1 = o.place(prob, on["B"], np.inf, True)
    np.testing.assert_array_equal(x1, on["x1"])
    prob2 = build(c, lam=on["lam2"], p=x1)
    x2 = o.place(prob2, on["B"], on["M"], False)
    np.testing.assert_array_equal(x2, on["x2"])

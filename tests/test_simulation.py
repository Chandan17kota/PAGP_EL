"""Phase 2/3: multi-epoch simulation orchestration, scenarios, migration scheduling and experiment documents."""
import json

import numpy as np
import pytest

from tiermind.backends import registry
from tiermind.core.objectives import build_tables, derive, evaluate_numpy
from tiermind.experiments import schema
from tiermind.optimization import decision as dec
from tiermind.simulation import migration as mig
from tiermind.simulation.scenarios import ScenarioError, preset_events, validate_events
from tiermind.simulation.trace import build_world
from tiermind.simulation.twin import SimConfig, Simulation

SMALL = dict(n_files=400, n_epochs=5, pop_size=20, n_gen=6, seed=3)


def run(**kw):
    cfg = SimConfig.from_dict({**SMALL, **kw})
    return Simulation(cfg).run()


def nightfall(**kw):
    ev, _ = preset_events(["NIGHTFALL"])
    return run(events=ev, **kw)


# ----------------------------------------------------------------------------- determinism and inputs

@pytest.mark.parametrize("policy", ["P1", "P4"])
def test_reproducible(policy):
    a, b = nightfall(policy=policy), nightfall(policy=policy)
    assert [r["placement"] for r in a.epochs] == [r["placement"] for r in b.epochs]
    assert [r["realized"]["latency_ms"] for r in a.epochs] == [r["realized"]["latency_ms"] for r in b.epochs]


def test_workload_trace_is_exogenous():
    """Every policy sees bit-identical demand (the trace is generated before any policy runs)."""
    ev, _ = preset_events(["NIGHTFALL"])
    w1 = build_world(400, 5, validate_events(ev, 5), seed=3)
    sims = [nightfall(policy=p) for p in ("static", "P1", "P4")]
    for s in sims:
        assert np.array_equal(s.world.lam_t, w1.lam_t)
        for r in s.epochs:
            idx = np.flatnonzero(s.world.active(r["epoch"]))
            assert r["realized"]["total_iops"] == pytest.approx(w1.lam_t[r["epoch"] + 1][idx].sum(), rel=1e-12)


def test_surge_adds_load():
    ev = validate_events([{"type": "critical_surge", "epoch": 2, "duration": 2, "factor": 5.0}], 5)
    w = build_world(400, 5, ev, seed=1)
    tot = w.lam_t.sum(axis=1)
    assert tot[3] > tot[2] * 1.05 and w.surge_mask[3].any() and not w.surge_mask[2].any()
    assert not w.surge_mask[5].any()  # duration 2 -> epochs 2, 3 only (rows 3, 4)


def test_static_realized_equals_no_action_counterfactual():
    s = nightfall(policy="static")
    for r in s.epochs:
        assert r["realized"]["latency_ms"] == pytest.approx(r["no_action"]["latency_ms"], rel=1e-12)
        assert r["migration"]["n_moves"] == 0


# ----------------------------------------------------------------------------- constraint honesty

@pytest.mark.parametrize("policy", ["P1", "P4", "B4"])
def test_selection_never_hides_violations(policy):
    s = nightfall(policy=policy)
    for r in s.epochs:
        sel = r["selection"]
        if sel["status"] == "ok" and not r["migration"]["blocked"]:
            assert r["post_plan"]["feasible"], (r["epoch"], r["post_plan"]["violations"])
            assert r["post_plan"]["moved_gb"] <= r["infra"]["mig_budget_gb"] + 1e-6
        if sel["status"] == "infeasible":
            assert any(i["type"] == "INFEASIBLE_DECISION" for i in r["incidents"])
            assert sel["cv_applied"] <= sel["cv_before"] + 1e-12
        if not r["post_plan"]["feasible"]:
            assert sel["status"] != "ok" or r["migration"]["blocked"]


def test_post_metrics_match_canonical_derive():
    s = nightfall(policy="P4")
    s2 = Simulation(SimConfig.from_dict({**SMALL, "policy": "P4", "events": preset_events(["NIGHTFALL"])[0]}))
    s2.step()
    s2.begin()
    pd = s2.pending
    F, G = derive(pd["prob"], evaluate_numpy(build_tables(pd["prob"]), pd["p"][None, :]))
    assert pd["pre"]["f1_cost"] == pytest.approx(F[0, 0])
    assert pd["pre"]["latency_ms"] == pytest.approx(F[0, 1])
    assert pd["pre"]["feasible"] == bool((G <= dec.TOL).all())
    assert s.epochs[1]["pre"]["f1_cost"] == pytest.approx(F[0, 0])


def test_placement_history_matches_executed_moves():
    s = nightfall(policy="P4")
    prev = s.initial["placement"]
    for r in s.epochs:
        cur = r["placement"]
        changed = {i for i, (a, b) in enumerate(zip(prev, cur)) if a != b and a != "-"}
        mv = r["migration"]
        executed = {mv["moves"][j]["file"] for j in mv["executed_order"]}
        assert changed == executed
        for j in mv["blocked"]:
            assert cur[mv["moves"][j]["file"]] == str(mv["moves"][j]["src"])
        prev = cur


def test_schedule_is_capacity_safe_and_reports_blocking():
    from tiermind.core.params import MODEL, PROFILES
    tiers = PROFILES["cloud"]
    C = np.array([10.0, 10.0, 100.0])
    gb0 = np.array([10.0, 10.0, 0.0])  # both fast tiers full
    moves = [{"src": 1, "dst": 0, "gb": 5.0}, {"src": 0, "dst": 1, "gb": 5.0}, {"src": 0, "dst": 2, "gb": 4.0}]
    sch = mig.schedule(moves, gb0, C, tiers, MODEL)
    gb = gb0.copy()
    for j in sch["order"]:
        m = moves[j]
        assert gb[m["dst"]] + m["gb"] <= C[m["dst"]] + 1e-9
        gb[m["src"]] -= m["gb"]
        gb[m["dst"]] += m["gb"]
    assert sch["order"][0] == 2  # the demotion to HDD frees NVMe first
    swap_c = np.array([10.0, 10.0, 0.0])  # no free space anywhere: a pure swap cannot be sequenced
    sch2 = mig.schedule(moves[:2], gb0, swap_c, tiers, MODEL)
    assert sorted(sch2["blocked"]) == [0, 1] and sch2["order"] == []


def test_preferences_rank_valid_solutions_only():
    rng = np.random.default_rng(0)
    F = rng.random((40, 3))
    G = np.where(rng.random((40, 10)) < 0.05, 0.5, -1.0)
    ok = (G <= dec.TOL).all(1)
    picks = {p: dec.select(F, G, p) for p in dec.PREFERENCES}
    for p, s in picks.items():
        assert ok[s["index"]]
        assert s["index"] in dec.pareto_front(F, G)
    assert F[picks["cost"]["index"], 0] <= F[picks["performance"]["index"], 0] + 1e-12
    assert F[picks["performance"]["index"], 1] <= F[picks["cost"]["index"], 1] + 1e-12
    G_all_bad = np.ones((5, 10))
    s = dec.select(F[:5], G_all_bad)
    assert s["status"] == "infeasible" and s["index"] is None and s["violations"]


def test_manual_commit_refuses_infeasible_candidate():
    s = Simulation(SimConfig.from_dict({**SMALL, "policy": "P4"}))
    s.begin()
    s.decide()
    G = s.pending["decided"]["G"]
    bad = np.flatnonzero(~(G <= dec.TOL).all(1))
    if bad.size:
        with pytest.raises(ValueError):
            s.commit(index=int(bad[0]))
    good = int(np.flatnonzero((G <= dec.TOL).all(1))[0])
    rec = s.commit(index=good)
    assert rec["selection"]["index"] == good and rec["post_plan"]["feasible"]


# ----------------------------------------------------------------------------- scenarios

def test_scenario_validation():
    with pytest.raises(ScenarioError):
        validate_events([{"type": "nope", "epoch": 0}], 3)
    with pytest.raises(ScenarioError):
        validate_events([{"type": "price_scale", "epoch": 5, "tier": 0, "factor": 2}], 3)
    with pytest.raises(ScenarioError):
        validate_events([{"type": "set_migration_frac", "epoch": 1, "frac": 0.1},
                         {"type": "set_migration_frac", "epoch": 1, "frac": 0.2}], 3)
    with pytest.raises(ScenarioError):
        validate_events([{"type": "price_scale", "epoch": 1, "tier": 0}], 3)  # missing factor
    ev = validate_events([{"type": "price_scale", "epoch": 2, "tier": 0, "factor": 2},
                          {"type": "budget_scale", "epoch": 0, "factor": 1.1}], 3)
    assert [e["epoch"] for e in ev] == [0, 2]


def test_infra_events_take_effect():
    s = run(policy="P1", events=[{"type": "price_scale", "epoch": 2, "tier": 0, "factor": 2.0},
                                 {"type": "set_capacity_frac", "epoch": 3, "tier": 0, "frac": 0.01},
                                 {"type": "set_migration_frac", "epoch": 1, "frac": 0.01}])
    p = [r["infra"]["price"][0] for r in s.epochs]
    assert p[2] == pytest.approx(2 * p[1])
    assert s.epochs[3]["infra"]["capacity_gb"][0] == pytest.approx(0.01 * s.V0, rel=1e-5)
    assert s.epochs[1]["infra"]["mig_budget_gb"] < s.epochs[0]["infra"]["mig_budget_gb"]


def test_arrivals_land_and_count():
    s = run(policy="P1", events=[{"type": "archive_arrival", "epoch": 2, "n_files": 50, "landing_tier": 1}])
    assert s.U == 450
    assert s.epochs[1]["active_files"] == 400 and s.epochs[2]["active_files"] == 450
    assert all(c == "-" for c in s.epochs[1]["placement"][400:])


def test_live_injection_keeps_the_past():
    s = Simulation(SimConfig.from_dict({**SMALL, "policy": "P1"}))
    s.step()
    s.step()
    past = s.world.lam_t[:3].copy()
    s.inject([{"type": "critical_surge", "duration": 2, "factor": 6.0}])
    assert np.array_equal(s.world.lam_t[:3], past)
    s.run()
    assert s.epochs[2]["surging_files"] > 0
    with pytest.raises(ScenarioError):
        s2 = Simulation(SimConfig.from_dict({**SMALL, "policy": "P1"}))
        s2.step()
        s2.inject([{"type": "file_arrival", "n_files": 3}])


# ----------------------------------------------------------------------------- backends and documents

def test_e1_and_e2_drive_identical_simulations():
    if not registry.available("E1"):
        pytest.skip("native library not built")
    a, b = nightfall(policy="P4", backend="E1"), nightfall(policy="P4", backend="E2")
    assert [r["placement"] for r in a.epochs] == [r["placement"] for r in b.epochs]


def test_unavailable_backend_is_an_error_not_a_fallback():
    if registry.available("E4"):
        pytest.skip("CUDA present")
    s = Simulation(SimConfig.from_dict({**SMALL, "policy": "P4", "backend": "E4"}))
    s.begin()
    with pytest.raises(registry.BackendUnavailable):
        s.decide()


def test_adaptive_never_picks_unavailable_or_unvalidated():
    s = nightfall(policy="P4", backend="E5")
    for h in s.adaptive.history:
        assert registry.available(h["chosen"])
        assert h["chosen"] not in h["excluded"]
    if not registry.capabilities()["backends"]["E2"]["parallel"]:
        assert "E2" in s.adaptive.excluded


def test_document_is_valid_json_without_nan():
    s = nightfall(policy="P4")
    doc = schema.simulation_document(s, "batch-local", {"x": 1})
    assert schema.validate(doc) == []
    txt = schema.dumps(doc)
    assert "Infinity" not in txt and "NaN" not in txt
    back = json.loads(txt)
    assert len(back["epochs"]) == SMALL["n_epochs"] and back["schema_version"] == schema.SCHEMA_VERSION
    bad = dict(back, schema_version="9.0")
    assert schema.validate(bad)
    unlabelled = dict(back, provenance={**back["provenance"], "mode": "cpu"})  # provenance must be explicit
    assert any("provenance mode" in e for e in schema.validate(unlabelled))


def test_hypervolume_ignores_rounding_noise():
    """Backends agree to ~1e-14; that must not become a hypervolume difference (it once read 1.331 vs 0.011)."""
    from tiermind.optimization.decision import hypervolume_series
    a = [[690.3127, 0.4177, 0.0]]
    b = [[690.3127 * (1 + 3e-15), 0.4177 * (1 - 2e-15), 0.0]]
    hv = hypervolume_series([a, b])["hv"]
    assert hv[0] == pytest.approx(hv[1])


def test_comparison_problem_has_a_quality_race():
    """The equal-time / deadline benchmark must use a problem whose feasible front can still improve."""
    import numpy as np
    from tiermind.core.placement import RepairPlan
    from tiermind.experiments.compare import epoch_problem
    from tiermind.optimization.nsga2 import NSGA2Config, run_nsga2
    prob = epoch_problem(500, 7)
    r = run_nsga2(prob, NSGA2Config(pop_size=30, n_gen=10, seed=7), batch_repair=None, record_front=True)
    sizes = [len(np.unique(np.round(h["front"], 9), axis=0)) for h in r.history if len(h["front"])]
    assert max(sizes) > 1

"""Phase 4: local API (worker processes, sessions, jobs, cancellation, validation)."""
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tiermind.api import server  # noqa: E402

CFG = {"n_files": 300, "n_epochs": 3, "pop_size": 16, "n_gen": 4, "seed": 5, "policy": "P4", "backend": "E1"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    server.EXPERIMENTS = tmp_path_factory.mktemp("experiments")
    with TestClient(server.app) as c:
        yield c


def _wait(client, jid, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("completed", "failed", "cancelled"):
            return j
        time.sleep(0.3)
    raise AssertionError("job did not finish")


def test_health_reports_honest_capabilities(client):
    h = client.get("/api/health").json()
    b = h["capabilities"]["backends"]
    assert b["E0"]["available"] is True
    if not h["hardware"]["openmp_enabled"]:
        assert b["E2"]["parallel"] is False and "WITHOUT OpenMP" in b["E2"]["label"]
    if not h["hardware"]["cuda_available"]:
        assert b["E4"]["available"] is False


def test_scenarios_and_validation(client):
    s = client.get("/api/scenarios").json()
    assert {p["key"] for p in s["presets"]} >= {"A", "B", "C", "D", "E", "F", "G", "H", "I", "NIGHTFALL"}
    r = client.post("/api/jobs", json={"kind": "simulation", "args": {"config": {**CFG, "n_files": 3}}})
    assert r.status_code == 422
    r = client.post("/api/jobs", json={"kind": "simulation",
                                       "args": {"config": {**CFG, "events": [{"type": "bogus", "epoch": 0}]}}})
    assert r.status_code == 422


def test_simulation_job_streams_and_persists(client):
    jid = client.post("/api/jobs", json={"kind": "simulation", "args": {"config": CFG}}).json()["id"]
    j = _wait(client, jid)
    assert j["status"] == "completed", j
    with client.stream("GET", f"/api/jobs/{jid}/events") as r:
        body = "".join(r.iter_text())
    assert "GENERATION_COMPLETED" in body and "EXPERIMENT_COMPLETED" in body and "event: end" in body
    names = [e["file"] for e in client.get("/api/experiments").json()["experiments"]]
    assert j["result"]["file"] in names
    doc = client.get(f"/api/experiments/results/{j['result']['file']}").json()
    assert doc["provenance"]["mode"] == "live-local" and len(doc["epochs"]) == 3


def test_job_cancellation(client):
    cfg = {**CFG, "n_files": 3000, "n_epochs": 30, "n_gen": 40, "pop_size": 60}
    jid = client.post("/api/jobs", json={"kind": "simulation", "args": {"config": cfg}}).json()["id"]
    t0 = time.time()
    while client.get(f"/api/jobs/{jid}").json()["status"] != "running" and time.time() - t0 < 60:
        time.sleep(0.2)
    time.sleep(2.0)
    client.delete(f"/api/jobs/{jid}")
    assert _wait(client, jid)["status"] == "cancelled"


def test_interactive_session(client):
    r = client.post("/api/sessions", json={"config": CFG})
    assert r.status_code == 200, r.text
    sid = r.json()["id"]
    assert r.json()["files"]["n"] == 300
    c = lambda cmd, **a: client.post(f"/api/sessions/{sid}/command", json={"cmd": cmd, "args": a})  # noqa: E731
    b = c("begin").json()
    assert b["ok"] and b["result"]["epoch"] == 0
    d = c("decide").json()["result"]["decided"]
    feasible = [i for i, f in enumerate(d["feasible"]) if f]
    infeasible = [i for i, f in enumerate(d["feasible"]) if not f]
    if infeasible:
        assert c("commit", index=infeasible[0]).status_code == 409  # never applies a violating plan
    rec = c("commit", index=feasible[0]).json()["result"]
    assert rec["selection"]["index"] == feasible[0]
    assert c("inject", events=[{"type": "price_scale", "tier": 0, "factor": 1.5}]).json()["ok"]
    rec = c("step").json()["result"]
    assert rec["epoch"] == 1
    exp = c("export", save=True).json()
    assert exp["ok"] and exp["result"]["file"].startswith("session-")
    client.delete(f"/api/sessions/{sid}")

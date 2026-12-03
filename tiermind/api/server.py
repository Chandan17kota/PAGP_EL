"""Local API for the TierMind-GPU frontend.

    python -m tiermind.api.server            # http://127.0.0.1:8765  (serves frontend/dist if built)

Design
  * Long computations never run in the event loop: every job and every interactive session is a separate
    worker PROCESS (multiprocessing, spawn-safe). Batch jobs are executed one at a time by a single job
    thread so timing experiments are not distorted by each other (sessions are interactive and may overlap;
    each comparison document records how many other computations were active when it started).
  * Progress: application events go worker -> queue -> per-job buffer -> Server-Sent Events.
  * Results are written as validated schema documents to results/experiments/ (+ index.json).
"""
from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import os
import queue
import threading
import time
import uuid
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ..backends import registry
from ..experiments import schema
from ..experiments.hardware import hardware
from ..simulation import scenarios
from ..simulation.twin import SimConfig
from . import workers

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
EXPERIMENTS = RESULTS / "experiments"
BUNDLED = ROOT / "frontend" / "public" / "data"
DIST = ROOT / "frontend" / "dist"
CTX = mp.get_context("spawn")

app = FastAPI(title="TierMind-GPU API", version=schema.SCHEMA_VERSION)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Stream:
    """Buffered events of one job/session; filled by a drain thread, read by SSE clients."""

    def __init__(self):
        self.items: list[dict] = []
        self.lock = threading.Lock()
        self.closed = False

    def add(self, item: dict):
        with self.lock:
            item["i"] = len(self.items)
            self.items.append(item)

    def since(self, i: int) -> list[dict]:
        with self.lock:
            return self.items[i:]


JOBS: dict[str, dict] = {}
SESSIONS: dict[str, dict] = {}
JOB_Q: "queue.Queue[str]" = queue.Queue()


def _active_compute() -> int:
    return sum(1 for j in JOBS.values() if j["status"] == "running") + \
        sum(1 for s in SESSIONS.values() if s.get("busy"))


def _job_runner():
    while True:
        jid = JOB_Q.get()
        job = JOBS.get(jid)
        if job is None or job["status"] == "cancelled":
            continue
        job["status"] = "running"
        job["started"] = time.time()
        job["args"]["concurrent_computations_at_start"] = _active_compute() - 1
        q, cancel = CTX.Queue(), CTX.Event()
        job["cancel"] = cancel
        p = CTX.Process(target=workers.batch_job, args=(job["kind"], job["args"], q, cancel, str(EXPERIMENTS)),
                        daemon=True)
        p.start()
        job["proc"] = p
        while True:
            try:
                kind, payload = q.get(timeout=0.5)
            except queue.Empty:
                if not p.is_alive():
                    if job["status"] == "running":
                        job["status"] = "failed"
                        job["error"] = f"worker exited with code {p.exitcode}"
                        job["stream"].add({"kind": "error", "data": {"message": job["error"]}})
                    break
                continue
            job["stream"].add({"kind": kind, "data": payload})
            if kind == "event":
                job["last_event"] = payload
            elif kind == "done":
                job["status"], job["result"] = "completed", payload
            elif kind == "cancelled":
                job["status"] = "cancelled"
            elif kind == "error":
                job["status"], job["error"] = "failed", payload.get("message")
            if kind in ("done", "cancelled", "error"):
                break
        p.join(timeout=5)
        job["finished"] = time.time()
        job["stream"].closed = True


threading.Thread(target=_job_runner, daemon=True, name="job-runner").start()


# ----------------------------------------------------------------------------------------- info

@app.get("/api/health")
def health():
    caps = registry.capabilities()
    return {"ok": True, "schema_version": schema.SCHEMA_VERSION, "capabilities": caps, "hardware": hardware(),
            "jobs_running": sum(1 for j in JOBS.values() if j["status"] == "running"),
            "sessions": len(SESSIONS)}


@app.get("/api/scenarios")
def get_scenarios():
    return {"presets": [p.to_dict() for p in scenarios.PRESETS.values()],
            "event_types": {k: {"description": scenarios.DESCRIPTIONS[k],
                                "family": "workload" if k in scenarios.WORKLOAD_EVENTS else "infra",
                                "params": {n: {"type": t.__name__, "required": r, "default": d,
                                               "range": list(rg) if rg else None}
                                           for n, (t, r, d, rg) in scenarios.PARAMS[k].items()}}
                            for k in sorted(scenarios.ALL_EVENTS)},
            "defaults": SimConfig().to_dict()}


def _index(dirpath: Path, origin: str) -> list[dict]:
    p = dirpath / "index.json"
    if not p.exists():
        return []
    try:
        return [{**e, "origin": origin} for e in json.loads(p.read_text())["experiments"]]
    except Exception:  # noqa: BLE001
        return []


@app.get("/api/experiments")
def list_experiments():
    items = _index(EXPERIMENTS, "results") + _index(BUNDLED, "bundled")
    seen, out = set(), []
    for e in sorted(items, key=lambda e: e["created_utc"], reverse=True):
        if e["id"] in seen:
            continue
        seen.add(e["id"])
        out.append(e)
    return {"experiments": out}


def _safe(dirpath: Path, name: str) -> Path:
    p = (dirpath / name).resolve()
    if p.parent != dirpath.resolve() or not p.exists():
        raise HTTPException(404, "not found")
    return p


@app.get("/api/experiments/{origin}/{name}")
def get_experiment(origin: str, name: str):
    base = {"results": EXPERIMENTS, "bundled": BUNDLED}.get(origin)
    if base is None:
        raise HTTPException(404, "unknown origin")
    return FileResponse(_safe(base, name), media_type="application/json")


@app.post("/api/experiments/import")
async def import_experiment(request: Request):
    try:
        doc = json.loads(await request.body())
    except Exception:  # noqa: BLE001
        raise HTTPException(400, "body is not JSON") from None
    errs = schema.validate(doc)
    if errs:
        raise HTTPException(422, {"errors": errs})
    from ..experiments.run import write
    p = write(doc, f"imported-{doc['id']}", EXPERIMENTS)
    return {"file": p.name, "id": doc["id"]}


@app.get("/api/benchmarks")
def benchmarks():
    """Every recorded evaluator benchmark and NSGA-II profile under results/ (measured, never estimated)."""
    out = []
    for p in sorted(RESULTS.rglob("*.json")):
        if "experiments" in p.parts:
            continue
        try:
            d = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            continue
        if isinstance(d, dict) and "rows" in d and "meta" in d:
            kind = "evaluators" if p.name.startswith("evaluators") else "profile"
            out.append({"file": str(p.relative_to(RESULTS)).replace(os.sep, "/"), "kind": kind,
                        "meta": d["meta"], "rows": d["rows"]})
    bundled = BUNDLED / "benchmarks.json"
    if bundled.exists():
        try:
            for b in json.loads(bundled.read_text())["benchmarks"]:
                if b["file"] not in {o["file"] for o in out}:
                    out.append({**b, "origin": "bundled"})
        except Exception:  # noqa: BLE001
            pass
    return {"benchmarks": out}


# ----------------------------------------------------------------------------------------- jobs

@app.post("/api/jobs")
def create_job(body: dict = Body(...)):
    kind = body.get("kind")
    args = body.get("args", {})
    try:
        if kind in ("simulation", "policies"):
            args["config"] = SimConfig.from_dict(args.get("config", {})).to_dict()
        elif kind == "compare":
            bad = [b for b in args.get("backends", []) if b not in registry.BACKEND_KEYS]
            if bad or not args.get("backends") or not args.get("N"):
                raise ValueError("compare needs backends (E0..E4) and N")
        else:
            raise ValueError("kind must be simulation, compare or policies")
    except (ValueError, scenarios.ScenarioError) as e:
        raise HTTPException(422, str(e)) from None
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"id": jid, "kind": kind, "args": args, "status": "queued", "created": time.time(),
                 "stream": Stream(), "result": None, "error": None, "last_event": None}
    JOB_Q.put(jid)
    return {"id": jid, "status": "queued"}


def _job_public(j: dict) -> dict:
    return {k: j.get(k) for k in ("id", "kind", "status", "created", "started", "finished", "result", "error",
                                  "last_event")} | {"events": len(j["stream"].items),
                                                    "config": j["args"].get("config", j["args"])}


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": [_job_public(j) for j in sorted(JOBS.values(), key=lambda j: -j["created"])]}


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    j = JOBS.get(jid)
    if j is None:
        raise HTTPException(404, "no such job")
    return _job_public(j)


@app.delete("/api/jobs/{jid}")
def cancel_job(jid: str):
    j = JOBS.get(jid)
    if j is None:
        raise HTTPException(404, "no such job")
    if j["status"] == "queued":
        j["status"] = "cancelled"
        j["stream"].closed = True
    elif j["status"] == "running" and j.get("cancel") is not None:
        j["cancel"].set()
    return _job_public(j)


async def _sse(stream: Stream, start: int, request: Request):
    i = start
    while True:
        if await request.is_disconnected():
            return
        items = stream.since(i)
        for it in items:
            yield f"data: {json.dumps(it, separators=(',', ':'))}\n\n"
        i += len(items)
        if stream.closed and not stream.since(i):
            yield "event: end\ndata: {}\n\n"
            return
        if not items:
            yield ": keep-alive\n\n"
            await asyncio.sleep(0.15)


@app.get("/api/jobs/{jid}/events")
def job_events(jid: str, request: Request, start: int = 0):
    j = JOBS.get(jid)
    if j is None:
        raise HTTPException(404, "no such job")
    return StreamingResponse(_sse(j["stream"], start, request), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ----------------------------------------------------------------------------------------- sessions

def _session_drain(sid: str):
    s = SESSIONS[sid]
    while not s["stream"].closed:
        try:
            kind, payload = s["q"].get(timeout=0.5)
        except queue.Empty:
            if not s["proc"].is_alive():
                s["stream"].closed = True
                s["replies"].put({"ok": False, "error": "session worker exited"})
            continue
        if kind == "reply":
            s["replies"].put(payload)
        else:
            s["stream"].add({"kind": kind, "data": payload})


@app.post("/api/sessions")
async def create_session(body: dict = Body(...)):
    try:
        cfg = SimConfig.from_dict(body.get("config", {})).to_dict()
    except (ValueError, scenarios.ScenarioError) as e:
        raise HTTPException(422, str(e)) from None
    sid = uuid.uuid4().hex[:10]
    cmd_q, q, cancel = CTX.Queue(), CTX.Queue(), CTX.Event()
    p = CTX.Process(target=workers.session_worker, args=(cfg, cmd_q, q, cancel), daemon=True)
    p.start()
    SESSIONS[sid] = {"id": sid, "config": cfg, "proc": p, "cmd_q": cmd_q, "q": q, "cancel": cancel,
                     "stream": Stream(), "replies": queue.Queue(), "busy": True, "created": time.time(),
                     "lock": asyncio.Lock()}
    threading.Thread(target=_session_drain, args=(sid,), daemon=True).start()
    rep = await asyncio.get_running_loop().run_in_executor(None, SESSIONS[sid]["replies"].get)
    SESSIONS[sid]["busy"] = False
    if not rep.get("ok"):
        _close_session(sid)
        raise HTTPException(422, rep.get("error"))
    return {"id": sid, **rep["result"]}


@app.post("/api/sessions/{sid}/command")
async def session_command(sid: str, body: dict = Body(...)):
    s = SESSIONS.get(sid)
    if s is None:
        raise HTTPException(404, "no such session")
    cmd = body.get("cmd")
    if cmd == "cancel":
        s["cancel"].set()
        return {"ok": True}
    async with s["lock"]:
        s["busy"] = True
        s["cmd_q"].put((cmd, body.get("args", {})))
        rep = await asyncio.get_running_loop().run_in_executor(None, s["replies"].get)
        s["busy"] = False
    if cmd == "export" and rep.get("ok"):
        doc = rep["result"]["document"]
        if body.get("args", {}).get("save"):
            from ..experiments.run import write
            p = write(doc, f"session-{doc['id']}", EXPERIMENTS)
            rep["result"] = {"file": p.name, "id": doc["id"]}
    return JSONResponse(rep, status_code=200 if rep.get("ok") else 409)


@app.get("/api/sessions/{sid}/events")
def session_events(sid: str, request: Request, start: int = 0):
    s = SESSIONS.get(sid)
    if s is None:
        raise HTTPException(404, "no such session")
    return StreamingResponse(_sse(s["stream"], start, request), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _close_session(sid: str):
    s = SESSIONS.pop(sid, None)
    if s:
        s["stream"].closed = True
        try:
            s["cmd_q"].put(None)
            s["proc"].join(timeout=2)
            if s["proc"].is_alive():
                s["proc"].terminate()
        except Exception:  # noqa: BLE001
            pass


@app.delete("/api/sessions/{sid}")
def delete_session(sid: str):
    _close_session(sid)
    return {"ok": True}


# ----------------------------------------------------------------------------------------- frontend

if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")
    if (DIST / "data").exists():
        app.mount("/data", StaticFiles(directory=DIST / "data"), name="data")

    @app.get("/{path:path}")
    def spa(path: str):
        f = (DIST / path).resolve()
        if path and f.is_file() and DIST.resolve() in f.parents:
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
else:
    @app.get("/")
    def root():
        return Response("TierMind-GPU API is running. Build the frontend (frontend: npm run build) or use the "
                        "Vite dev server on http://localhost:5173.", media_type="text/plain")


def main():
    import argparse

    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    print(f"TierMind-GPU API on http://{a.host}:{a.port}  (frontend: {'built' if DIST.exists() else 'not built'})")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    mp.freeze_support()
    main()

"""Worker-process entry points (top-level functions so they pickle under Windows `spawn`).

Batch jobs run start-to-finish in their own process and stream application events through a queue.
Sessions keep a live Simulation in their own process and execute one command at a time (begin, decide,
commit, step, inject, export), which is what the interactive UI drives. Cancellation is cooperative: the
simulation checks the shared Event at every emitted event (at least once per NSGA-II generation).
"""
from __future__ import annotations

import traceback


def _send(q, kind, payload):
    from ..experiments.schema import clean
    q.put((kind, clean(payload)))


def batch_job(kind: str, args: dict, q, cancel, out_dir: str):
    from pathlib import Path

    from ..experiments import compare, run, schema
    from ..simulation.twin import Cancelled, SimConfig
    try:
        def on_event(ev):
            _send(q, "event", ev)

        def log(msg):
            _send(q, "log", {"message": msg})
            if cancel.is_set():
                raise Cancelled()

        out = Path(out_dir)
        if kind == "simulation":
            cfg = SimConfig.from_dict(args["config"])
            doc = run.run_simulation(cfg, "live-local", on_event=on_event, cancel=cancel.is_set)
            name = args.get("file") or f"live-{doc['id']}"
        elif kind == "compare":
            bks, ns, pop = args["backends"], args["N"], args.get("P", 100)
            ew = [compare.equal_work(bks, n, pop, reps=args.get("reps", 5), n_gen=args.get("n_gen", 10), log=log)
                  for n in ns] if args.get("equal_work", True) else []
            tm = [compare.timed(bks, n, pop, args.get("budget_s", 4.0), args.get("repeats", 3),
                                args.get("deadlines"), log=log) for n in ns] if args.get("timed", True) else []
            doc = compare.comparison_document(args.get("name", "Parallel Reality (live)"), bks, ew, tm,
                                              "live-local", args)
            name = args.get("file") or f"live-{doc['id']}"
        elif kind == "policies":
            base = SimConfig.from_dict(args["config"]).to_dict()
            doc = compare.policies_document(args.get("name", "Policy comparison (live)"), args["policies"], base,
                                            "live-local", log=log)
            name = args.get("file") or f"live-{doc['id']}"
        else:
            raise ValueError(f"unknown job kind {kind!r}")
        p = run.write(doc, name, out)
        _send(q, "done", {"file": p.name, "id": doc["id"], "schema": doc["schema"]})
    except Cancelled:
        _send(q, "cancelled", {})
    except Exception as e:  # noqa: BLE001
        _send(q, "error", {"message": str(e), "trace": traceback.format_exc()[-4000:]})


def session_worker(config: dict, cmd_q, q, cancel):
    from ..experiments import schema
    from ..experiments.hardware import hardware
    from ..simulation.twin import Cancelled, SimConfig, Simulation
    try:
        sim = Simulation(SimConfig.from_dict(config), on_event=lambda ev: _send(q, "event", ev),
                         cancel=cancel.is_set)
        _send(q, "reply", {"ok": True, "result": {"tiers": sim.tiers_table(), "files": sim.files_table(),
                                                  "initial": sim.initial, "config": sim.cfg.to_dict()}})
    except Exception as e:  # noqa: BLE001
        _send(q, "reply", {"ok": False, "error": str(e)})
        return
    while True:
        msg = cmd_q.get()
        if msg is None:
            return
        cmd, a = msg
        cancel.clear()
        try:
            if cmd == "begin":
                res = sim.begin()
            elif cmd == "decide":
                res = sim.decide(a.get("policy"), a.get("backend"))
            elif cmd == "commit":
                res = sim.commit(a.get("index"), a.get("preference"))
            elif cmd == "step":
                res = sim.step(a.get("optimize"))
            elif cmd == "inject":
                res = {"injected": sim.inject(a["events"])}
            elif cmd == "state":
                res = {"epoch": sim.e, "done": sim.done, "pending": sim.pending is not None,
                       "n_epochs": sim.cfg.n_epochs}
            elif cmd == "export":
                doc = schema.simulation_document(sim, "live-local", hardware(),
                                                 status="completed" if sim.done else "partial")
                res = {"document": doc}
            else:
                raise ValueError(f"unknown command {cmd!r}")
            _send(q, "reply", {"ok": True, "result": res, "epoch": sim.e, "done": sim.done})
        except Cancelled:
            # the begun epoch stays pending (its infra events are already applied exactly once);
            # the client may decide again or commit
            _send(q, "reply", {"ok": False, "error": "cancelled", "epoch": sim.e,
                               "pending": sim.pending is not None})
        except Exception as e:  # noqa: BLE001
            _send(q, "reply", {"ok": False, "error": str(e), "trace": traceback.format_exc()[-3000:]})

"""Copy the recorded experiment package into frontend/public/data for OFFLINE replay.

    python tools/bundle_demo.py                # demo-pack documents (nightfall-*, scenario-*, ...)
    python tools/bundle_demo.py --all          # every document in results/experiments

Also writes scenarios.json (the scenario catalogue) and benchmarks.json (every measured evaluator benchmark
and NSGA-II profile under results/), so the frontend works with no Python process at all. Only files that
pass schema validation are bundled.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tiermind.experiments import schema  # noqa: E402

SRC = ROOT / "results" / "experiments"
DST = ROOT / "frontend" / "public" / "data"
DEMO_PREFIXES = ("nightfall-", "scenario-", "adaptive-", "policies-", "parallel-reality-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    DST.mkdir(parents=True, exist_ok=True)
    for old in DST.glob("*.json"):
        old.unlink()
    from tiermind.experiments.run import reindex
    reindex(SRC)  # picks up documents unzipped from a Colab package
    idx = json.loads((SRC / "index.json").read_text())["experiments"] if (SRC / "index.json").exists() else []
    keep = []
    for e in idx:
        if not a.all and not e["file"].startswith(DEMO_PREFIXES):
            continue
        p = SRC / e["file"]
        if not p.exists():
            continue
        errs = schema.validate(schema.load(p))
        if errs:
            print(f"skip {p.name}: {errs}")
            continue
        shutil.copy(p, DST / p.name)
        keep.append(e)
    (DST / "index.json").write_text(json.dumps({"experiments": keep}, indent=1))
    from tiermind.api.server import benchmarks, get_scenarios
    (DST / "scenarios.json").write_text(json.dumps(get_scenarios()))
    b = benchmarks()["benchmarks"]
    (DST / "benchmarks.json").write_text(json.dumps({"benchmarks": [x for x in b if x.get("origin") != "bundled"]}))
    print(f"bundled {len(keep)} experiments + scenarios + {len(b)} benchmark files into {DST}")


if __name__ == "__main__":
    main()

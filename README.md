# TierMind-GPU

**A hardware-aware heterogeneous CPU–GPU framework for real-time multi-objective semantic storage tiering.**
PAGP course project, built on the TierMind research model (cost-aware semantic tiering across NVMe / SSD / HDD).

> Status: simulation platform, API, interactive frontend and offline replay are in place; CUDA results arrive
> from the Colab notebook (see `docs/02_ARCHITECTURE.md`). All workloads are synthetic.

## What is here

| Part | Where | State |
|---|---|---|
| Source audit of the original TierMind | `docs/01_SOURCE_AUDIT.md` | done |
| Architecture, risks, phase plan | `docs/02_ARCHITECTURE.md` | done |
| Full implementation report (what was built, verified, measured, not done) | `docs/03_IMPLEMENTATION_REPORT.md` | done |
| TierMind model + B2/B3/B4/P1/repair/P5 (bit-exact vs original engine) | `tiermind/core/` | done, 12 golden tests |
| P4 NSGA-II (pymoo), instrumented per component | `tiermind/optimization/nsga2.py` | done (reconstructed) |
| E0 NumPy, E1 C++, E2 OpenMP, native repair | `tiermind/backends/native.py`, `parallel_engine/cpu/` | done, tested |
| E3 basic CUDA, E4 optimised CUDA (ablation switches) | `parallel_engine/cuda/tm_cuda.cu` | written; first compile on Colab |
| Colab pipeline (build → test → benchmark → GPU experiment pack) | `notebooks/TierMind_GPU_Master.ipynb` | ready, not yet run |
| Multi-epoch digital twin, scenarios A–I + Operation Nightfall, migrations | `tiermind/simulation/` | done, 23 tests |
| Pareto decisions, preferences, hypervolume, E5 adaptive selector | `tiermind/optimization/` | done |
| Versioned experiment documents, CLI, backend comparisons | `tiermind/experiments/` | done |
| FastAPI server: jobs, live sessions, SSE, cancellation | `tiermind/api/` | done, 5 tests |
| Interactive frontend (10 pages, guided demo, offline replay) | `frontend/` | done, Playwright smoke test |

## Start the app (Windows)
```bat
start.bat          :: first run: creates .venv, compiles the C++ evaluators, builds the frontend
                   :: then serves API + UI on http://127.0.0.1:8765 and opens the browser
start.bat --dev    :: additionally runs the Vite dev server (hot reload) on http://127.0.0.1:5173
replay.bat         :: offline replay of the bundled experiments only, no Python engine (port 4173)
```
Manual equivalent: `python -m tiermind.api.server --port 8765` after `cd frontend && npm install && npm run build`.
Node.js 20+ is needed only to build the frontend.

**What is live and what is replay.** The top bar always says which: *Live · local engine* means the number
was computed just now by the Python engine on this machine; *Replay* badges mark recorded documents
(recorded CPU run, or Colab run). The GPU Architecture page is an analytical schematic of `tm_cuda.cu`, not
telemetry. On this laptop CUDA is unavailable and the native build has no OpenMP, so E2 is labelled
sequential and E3/E4 are shown as unavailable until Colab results are imported.

Start with **Launch Operation Nightfall** (bottom-left): a 9-stage guided run in which a critical data
surge, an NVMe capacity loss and a migration freeze hit the same system, and the optimiser has to recover.

## Experiments from the command line
```bash
python -m tiermind.experiments.run simulate --scenario B --policy P4 --backend E1
python -m tiermind.experiments.run compare --backends E0 E1 E2 --n 2000 20000
python -m tiermind.experiments.run policies --scenario NIGHTFALL
python -m tiermind.experiments.run demo-pack           # regenerate the offline replay package
python tools/bundle_demo.py                            # copy it into frontend/public/data
python tools/e2e_smoke.py                              # browser test against a running server (Edge)
```
Timing experiments must run on an otherwise idle machine; every document records hardware and build.

After a Colab run, unzip `tiermind_results_<time>.zip` in the repo root and run `python tools/bundle_demo.py`;
the GPU documents (`*-gpu.json`) then appear in Experiment History, Parallel Reality and Performance.

## Run on Colab (GPU)
1. Push this folder to a GitHub repository (private is fine).
2. Open `notebooks/TierMind_GPU_Master.ipynb` in Colab, select a **T4 GPU** runtime, and set `REPO_URL`
   in the first code cell. For a private repo, add a Colab secret `GH_TOKEN` (read-only token).
3. **Run all.** The notebook builds, runs every correctness test (benchmarks are refused if any fail),
   benchmarks, records the GPU replay pack (Nightfall, scenarios, adaptive, Parallel Reality on E3/E4)
   and downloads `tiermind_results_<time>.zip`.

## Run locally (CPU only)
```bash
pip install -r requirements.txt            # + `pip install ziglang` on Windows for the native build
python parallel_engine/build.py            # Linux: g++ -fopenmp (+ nvcc if present); Windows: zig, no OpenMP
python -m pytest -q                        # golden, backends, simulation and API tests
python -m benchmarks.profile_nsga2 --n 1000 10000
```

## Regenerating the golden fixture (needs the original TierMind repo)
```bash
npx tsc ../TierMind-main/src/lib/engine.ts --outDir build/golden --target es2020 --module commonjs
node tools/golden/dump_engine.js build/golden/engine.js tests/fixtures/golden_engine.json
```

## Integrity rules followed
No result in this repository is estimated or typed in by hand: every number comes from a run whose JSON
records hardware, compiler, seed and configuration. Prior TierMind research numbers are quoted only as
such, in the audit.

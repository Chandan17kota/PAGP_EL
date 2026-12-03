# 03 — Implementation report: the TierMind-GPU simulation platform and interactive frontend

This document records everything built in response to the *master implementation prompt* (simulation
platform + interactive frontend), how each part works, how it was verified, what the recorded results say,
and what is still missing. It is written to be read on its own; `02_ARCHITECTURE.md` holds the shorter
architecture summary and `01_SOURCE_AUDIT.md` the audit of the original TierMind engine.

Date of this report: 3 December 2026. Hardware used for every number below: Windows 11 laptop,
Intel64 Family 6 Model 186 (12 logical cores), integrated GPU only, native build by zig/clang 22.1.8
**without OpenMP**, **no CUDA device**.

---

## Contents
1. [Starting point: what already existed](#1-starting-point-what-already-existed)
2. [Summary of what was built](#2-summary-of-what-was-built)
3. [The simulation engine (Phase 2)](#3-the-simulation-engine-phase-2)
4. [Decisions, preferences and hypervolume](#4-decisions-preferences-and-hypervolume)
5. [Migration planning and scheduling](#5-migration-planning-and-scheduling)
6. [Backend registry and the E5 adaptive selector (Phase 10)](#6-backend-registry-and-the-e5-adaptive-selector-phase-10)
7. [Experiments, documents and replay (Phase 3)](#7-experiments-documents-and-replay-phase-3)
8. [Backend comparisons: Parallel Reality](#8-backend-comparisons-parallel-reality)
9. [The API server (Phase 4)](#9-the-api-server-phase-4)
10. [The frontend (Phases 5-8, 11)](#10-the-frontend-phases-5-8-11)
11. [Colab notebook extension (Phase 9)](#11-colab-notebook-extension-phase-9)
12. [Testing and verification (Phase 12)](#12-testing-and-verification-phase-12)
13. [Recorded results on this laptop](#13-recorded-results-on-this-laptop)
14. [Problems found and fixed during the work](#14-problems-found-and-fixed-during-the-work)
15. [Integrity rules and how they are enforced](#15-integrity-rules-and-how-they-are-enforced)
16. [Limitations and work not done](#16-limitations-and-work-not-done)
17. [How to run everything](#17-how-to-run-everything)
18. [File inventory](#18-file-inventory)

---

## 1. Starting point: what already existed

When this work began, the repository already contained (and these were **reused, not rebuilt**):

| Existing part | Location | Role |
|---|---|---|
| TierMind model: parameters, problem, objectives, placement heuristics B2/B3/B4/P1, repair, P5 | `tiermind/core/` | the optimisation problem itself; bit-exact against the original TypeScript engine (12 golden tests) |
| Synthetic workload generator | `tiermind/simulation/workload.py` | seeded files with classes, sizes, importance σ, demand λ |
| P4 NSGA-II on pymoo, instrumented per component | `tiermind/optimization/nsga2.py` | the multi-objective optimiser |
| ctypes bindings E0-E4 + native repair | `tiermind/backends/native.py` | E0 NumPy, E1 sequential C++, E2 OpenMP, E3/E4 CUDA |
| Native code | `parallel_engine/` (`tm_cpu.cpp`, `tm_cuda.cu`, `build.py`) | the evaluators; CUDA kernels E3 (`k_basic`) and E4 (`k_opt`) |
| Benchmarks | `benchmarks/profile_nsga2.py`, `bench_evaluators.py` | NSGA-II component profile, evaluator scaling |
| Colab notebook generator | `tools/make_notebook.py` | build → test → benchmark on a GPU runtime |
| Tests | `tests/test_golden_engine.py`, `tests/test_backends.py` | 12 golden + 13 backend agreement tests |
| Docs | `docs/01_SOURCE_AUDIT.md`, `docs/02_ARCHITECTURE.md`, `README.md` | audit, architecture, plan |

The model in brief, because everything below builds on it:

* **3 tiers** NVMe / SSD / HDD, each with price per GB·day, capacity, IOPS limit and per-IO latency.
* A **placement** assigns every file to one tier. Three objectives are minimised:
  * f1 = storage cost + μ·(GB moved), μ = 0.5 (₹/day);
  * f2 = importance-weighted service latency Σ w·L / Σ w with w = (1 + 3σ)·λ (ms, analytical, no queueing);
  * f3 = GB moved.
* **10 normalised constraints**: budget; capacity ×3; IOPS ×3 at 80 % headroom; critical-file SLA
  (files with σ ≥ 0.8 must see ≤ 1 ms); migration budget; invalid genes.
* Every backend returns the same **11 aggregates per candidate**; one host function `derive()` turns them into
  objectives and constraints, so a backend can change speed but never the problem.

---

## 2. Summary of what was built

| Phase (master prompt) | Delivered | Main files |
|---|---|---|
| 1 Audit | re-read of the existing engine and plan; no rebuild of working parts | — |
| 2 Multi-epoch orchestration | seeded world, scenarios A-I + Nightfall, digital twin with begin/decide/commit lifecycle, incidents, counterfactuals | `tiermind/simulation/{trace,scenarios,twin,migration}.py` |
| 3 Experiment and replay infrastructure | versioned JSON documents, 15 typed events, validation, import/export, index, offline pack | `tiermind/experiments/{schema,run,hardware}.py`, `tools/bundle_demo.py` |
| 4 Backend API | FastAPI, spawned worker processes, jobs + interactive sessions, SSE streaming, safe cancellation | `tiermind/api/{server,workers}.py` |
| 5 Core frontend | design system, sidebar (10 pages), top bar with honest status badges, Mission Control | `frontend/src/components/*`, `pages/MissionControl.tsx` |
| 6 Digital Twin | canvas isometric / 2D data centre, rack and file inspection, migration arcs, virtualised file table | `components/DataCenter.tsx`, `FileInspector.tsx`, `pages/DigitalTwin.tsx` |
| 7 Parallel Reality + GPU Architecture | equal work / equal wall-clock / deadline race; kernel schematic using the host code's launch formulas | `pages/ParallelReality.tsx`, `pages/GpuArchitecture.tsx`, `tiermind/experiments/compare.py` |
| 8 Pareto Intelligence + Performance Lab | 3 projections of the population, preferences, pinning, convergence and HV; scaling, OpenMP, ablation, block size, profile, Amdahl explorer | `pages/Pareto.tsx`, `pages/Performance.tsx` |
| 9 Colab extension | notebook records the GPU replay pack and a large-N comparison | `tools/make_notebook.py`, `notebooks/TierMind_GPU_Master.ipynb` |
| 10 E5 adaptive execution | calibrated cost models, admission by agreement, hysteresis, deadline check | `tiermind/optimization/adaptive.py`, `pages/Adaptive.tsx` |
| 11 Operation Nightfall + offline replay | 9-stage guided demo, replay by default, optional live run; works with no Python process | `components/Nightfall.tsx`, `frontend/public/data/` |
| 12 Testing and polish | 23 simulation + 5 API tests, Playwright UI test (online and offline), start scripts, docs | `tests/`, `tools/e2e_smoke.py`, `start.bat`, `replay.bat` |

Roughly 7,100 lines of new Python, TypeScript and scripts. Existing files that were *changed*:
`tiermind/optimization/nsga2.py` (progress callback, cancellation, per-generation front), `tools/make_notebook.py`,
`requirements.txt`, `.gitignore`, `README.md`, `docs/02_ARCHITECTURE.md`.

---

## 3. The simulation engine (Phase 2)

### 3.1 The world is generated before any policy runs — `tiermind/simulation/trace.py`

`build_world(n_files, n_epochs, events, seed, rho, drift)` returns a `World` containing:

* `files` — the base population from the existing workload generator plus any files that will arrive later
  (scenario `file_arrival` / `archive_arrival`);
* `arrival[i]` (epoch a file appears) and `landing[i]` (tier it lands on);
* `sigma_t` — importance per epoch, `lam_t` — demand per epoch (row 0 is a warm-up row used to seed the
  forecast);
* `surge_mask` — which files are surging in which epoch;
* `n_base` — how many files exist from the start.

Demand drifts each epoch (`drift`, log-normal popularity noise; `rho` controls autocorrelation). Workload
events (surges, reversals, popularity drift, importance shifts, demand scaling, arrivals) are applied to this
trace **before** simulation. Consequence: every policy and every backend sees exactly the same demand
(the trace is *exogenous*), so differences between runs come only from decisions. A test checks this.

### 3.2 Scenarios and validation — `tiermind/simulation/scenarios.py`

Two event families:

* **Workload events** (shape the trace): `critical_surge`, `workload_reversal`, `popularity_drift`,
  `importance_shift`, `demand_scale`, `archive_arrival`, `file_arrival`.
* **Infrastructure events** (change the system at an epoch): `capacity_scale`, `set_capacity_frac`,
  `iops_scale`, `price_scale`, `set_migration_frac`, `budget_scale`.

Each event type has a parameter specification (types, ranges, required/optional). `validate_events`
rejects unknown types or parameters, out-of-range values, events past the last epoch and contradictory
`set_*` events on the same epoch/tier, with a message naming the problem. Presets:

| Key | Name | What happens |
|---|---|---|
| A | Normal enterprise operations | daily popularity drift only |
| B | Critical data surge | half of the critical files see 8× demand for 4 epochs from epoch 3 |
| C | Hot storage saturation | NVMe capacity drops to 2 % of data volume at epoch 2 |
| D | Storage price shock | NVMe and SSD prices +80 % at epoch 3, budget unchanged |
| E | Archive accumulation | 200 large, cold backup/media files land on SSD at epochs 2 and 5 |
| F | Workload reversal | popularity ranking inverts at epoch 3 |
| G | Migration restriction | from epoch 2 only 0.5 % of data may move per epoch |
| H | Large-scale stress test | 50,000 files, population 200 (computational motivation) |
| I | Infrastructure expansion | NVMe capacity ×2 and HDD IOPS ×3 at epoch 3 |
| NIGHTFALL | Operation Nightfall | 10× surge on 60 % of critical files from epoch 2; at epoch 3 NVMe restricted to 1.5 % of volume and migration to 1 % |

### 3.3 The digital twin — `tiermind/simulation/twin.py`

`SimConfig` holds every parameter (defaults: seed 7, 2,000 files, 12 epochs, cloud profile, φ = 0.05 budget
position, migration budget 5 % of volume per epoch, policy P4, backend E1, preference balanced, population 60,
25 generations, native repair). `Simulation` runs one epoch (= one simulated day) in three explicit steps so
that the API and the UI can stop between them:

1. **`begin()`** — applies the epoch's infrastructure events; activates arriving files (a new file's demand
   forecast starts at its class mean); builds the planning problem from the **forecast** demand
   (EWMA, α = 0.3); computes "pre" metrics and incidents for the current placement; raises `DEMAND_SHIFT`
   when the observed-vs-forecast change exceeds 25 %.
2. **`decide(policy, backend)`** — produces candidates without applying anything:
   * `static` keeps the placement;
   * P1 / B2 / B3 / B4 run the existing heuristics, then `limit_migration` enforces the migration budget;
   * P5 runs the online controller;
   * P4 runs NSGA-II on the chosen backend through the registry, streaming `GENERATION_COMPLETED` events with
     hypervolume, and returns the final population, its feasibility, violations, front and the choice each
     preference would make.
3. **`commit(index | preference)`** — selects a candidate (see §4), refuses a manually chosen infeasible
   candidate, plans and schedules the migrations (§5), reverts moves the schedule had to block, then measures
   the result on the **observed** demand: `realized` (after the decision) and `no_action` (the old placement
   on the same demand). The forecast is then updated with the observation.

`step()` runs all three; `run()` runs every epoch; `inject(events)` adds infrastructure events to a running
simulation while guaranteeing that already-simulated epochs are unchanged.

**Metrics per state** (`metrics()`): storage, migration and total cost, latency, GB moved, GB and IOPS per
tier, files per tier, capacity and IOPS utilisation (also vs. the 80 % headroom limit), budget and budget
utilisation, number of critical files and of SLA violations, SLA compliance, feasibility with the list of
violated constraints, class-by-tier counts.

**Incidents** (`incidents()` and the lifecycle): `CAPACITY_EXCEEDED`, `CAPACITY_PRESSURE`, `IOPS_OVERLOAD`,
`IOPS_PRESSURE`, `BUDGET_EXCEEDED`, `SLA_VIOLATION`, `DEMAND_SHIFT`, `INFEASIBLE_DECISION`,
`MIGRATION_BUDGET_LIMITED` (de-duplicated), `MIGRATION_WINDOW_EXCEEDED`.

**Epoch record** (what the frontend replays): epoch, active files, infrastructure state, the placement as a
compact string (`'0'/'1'/'2'` per file, `'-'` if not yet arrived), pre / planned / realised / no-action metrics,
incidents, forecast error, demand shift, surging files, the selection, observed and forecast demand, files
whose importance changed, the migration plan and schedule, and for P4 an `optimization` block (population
objectives, feasibility, violations, a 16 × 64 sample of the candidate matrix, per-generation history,
component profile, evaluator timings, backend and its honest label, adaptive decision, calibration, choices,
front, and moves dropped by the migration limit).

Cancellation from the API is honoured only at safe points (`EPOCH_STARTED`, `OPTIMIZATION_STARTED`,
`GENERATION_COMPLETED`) so that a cancel can never leave a half-applied commit.

---

## 4. Decisions, preferences and hypervolume

`tiermind/optimization/decision.py`.

* **Feasible front**: the non-dominated set among candidates that satisfy all 10 constraints.
* **Preferences** re-rank only that front: objectives are min-max normalised over the feasible front, the
  score is a weighted sum, lowest wins, ties are broken by (f1, f2, f3, index) so the choice is deterministic.

  | Preference | weights (f1 cost, f2 latency, f3 moved) |
  |---|---|
  | balanced | ⅓, ⅓, ⅓ |
  | cost | 0.6, 0.2, 0.2 |
  | performance | 0.2, 0.6, 0.2 |
  | stability | 0.2, 0.2, 0.6 |

* **When nothing is feasible**: the least-violating candidate (smallest total constraint violation) is applied
  only if it violates *less* than the current placement; otherwise the current placement is kept. Either
  way an `INFEASIBLE_DECISION` incident is raised and the violations stay visible. Infeasibility is never
  hidden by picking "the best of a bad lot" silently.
* **A design consequence worth knowing**: migration is counted in f1 (μ·GB) *and* f3, so "balanced" leans
  towards moving little. This is the model's genuine behaviour and is explained in the UI rather than changed.
* **Hypervolume**: pymoo's HV with a reference point of 1.1 in every normalised objective. Within one run all
  generations share one normalisation (`hypervolume_series`); comparisons between backends pass common bounds
  (`hypervolume_with_bounds`). Objectives whose range is only rounding noise are not stretched (see §14).

---

## 5. Migration planning and scheduling

`tiermind/simulation/migration.py` — a documented *extension* of the original model, which only counts GB moved.

* **`plan_moves`** lists the moves between the old and new placement with a **reason code** — `sla_fix`,
  `capacity_relief`, `iops_relief`, `promote_demand`, `demote_cost`, `rebalance` — and whether the reason
  follows from a rule (`basis: rule`) or is an interpretation of an NSGA-II choice (`basis: interpretation`;
  NSGA-II has no causal reasons).
* **`schedule`** orders moves so that no tier ever exceeds capacity mid-migration: demotions first (they free
  fast-tier space), then promotions that now fit. Moves that cannot be made safe are **blocked and not
  applied** (the placement is reverted for those files). Each tier pair is a lane running at 20 % of the
  slower tier's bandwidth; the output contains the order, a timeline, the makespan, lane utilisation and
  whether the 24-hour window was exceeded.

---

## 6. Backend registry and the E5 adaptive selector (Phase 10)

### 6.1 Registry — `tiermind/backends/registry.py`

`capabilities()` probes once and reports, for E0-E4: available or not, whether it is actually parallel,
device, a label and a note. On this laptop:

* E0 NumPy — available, sequential.
* E1 sequential C++ — available.
* E2 "OpenMP C++" — available but labelled **"build WITHOUT OpenMP: runs sequentially"**, `parallel: false`.
* E3 / E4 CUDA — unavailable, with the reason (no CUDA library built / no device).

`make_backend(key)` raises `BackendUnavailable` instead of silently substituting another backend.
`TimedEvaluator` wraps a backend and accumulates its measured times; `make_repair` returns the native repair.

### 6.2 E5 adaptive — `tiermind/optimization/adaptive.py`

* **Admission**: a backend is used only if its results on a probe matrix agree with E1 (integers exact,
  floating values to ≤ 1e-9 relative). E2 is excluded when it has no OpenMP ("identical sequential loop to E1");
  unavailable backends are excluded with their reason.
* **Calibration**: short measured runs fit `t(P, N) = a + b·P·N` per backend by least squares.
* **Choice**: lowest predicted time; switching requires a ≥ 15 % predicted gain for 2 consecutive epochs
  (hysteresis), and a deadline check if a decision deadline is set.
* **Feedback**: measured times update the model after every epoch.
* Every choice is recorded with predictions, exclusions and the reason, and shown on the Adaptive page.

On this laptop the honest outcome is that E5 chooses E1 every epoch (only E0 and E1 are admissible and E1
is predicted ≈ 8× faster). E5 only becomes interesting with CUDA (Colab).

---

## 7. Experiments, documents and replay (Phase 3)

### 7.1 Documents — `tiermind/experiments/schema.py`

Every result is a JSON document with `schema_version = "1.0"` and one of three kinds:

* `tiermind-gpu/simulation` — a full multi-epoch run (tiers, files table, epoch records, event log);
* `tiermind-gpu/comparison` — a Parallel Reality backend comparison;
* `tiermind-gpu/policies` — several placement policies on the same trace.

Every document carries `provenance.mode` — exactly one of **`live-local`** (computed through the API on this
machine), **`batch-local`** (CLI on this machine) or **`colab`** (the notebook) — plus a hardware block
(`hardware.py`: platform, CPU, cores, OpenMP enabled, CUDA available, GPU, nvcc, compiler, git commit),
the full configuration, and a list of **limitations** that is always shown with the results:

1. all files, workloads and scenarios are synthetic;
2. latency is the analytical per-IO service latency (no queueing);
3. migration timing is a documented simulation extension;
4. P4 NSGA-II is a reconstruction of the unavailable original implementation;
5. move explanations for NSGA-II are interpretations, not causal reasons.

The event log uses 15 typed events: `SIMULATION_STARTED`, `EPOCH_STARTED`, `WORKLOAD_UPDATED`,
`SCENARIO_TRIGGERED`, `INFRASTRUCTURE_ALERT`, `OPTIMIZATION_STARTED`, `GENERATION_COMPLETED`, `BACKEND_SELECTED`,
`PARETO_FRONT_UPDATED`, `PLACEMENT_SELECTED`, `MIGRATION_PLANNED`, `MIGRATION_COMPLETED`, `EPOCH_COMPLETED`,
`EXPERIMENT_COMPLETED`, `EXPERIMENT_FAILED`, with strictly increasing sequence numbers.

`validate()` checks kind, version, required fields, provenance mode, event types and order, and that every
placement string has one entry per file. `clean()` replaces NaN/∞ by `null` so documents are strict JSON.
`save`/`load` support `.json.gz`. The frontend repeats the essential checks in `frontend/src/lib/schema.ts`
before rendering anything, including imported files.

### 7.2 CLI — `tiermind/experiments/run.py`

```
python -m tiermind.experiments.run simulate  --scenario B --policy P4 --backend E1 [--n --epochs --pop --gen --seed --preference --mode --name]
python -m tiermind.experiments.run compare   --backends E0 E1 E2 --n 2000 20000 [--pop --budget --repeats --skip-timed --mode --name]
python -m tiermind.experiments.run policies  --scenario NIGHTFALL [--policies ...]
python -m tiermind.experiments.run demo-pack [--mode colab --gpu]
python -m tiermind.experiments.run reindex
```

`write()` refuses invalid documents and maintains `results/experiments/index.json`. `reindex` rebuilds the
index from the documents present (used after unzipping a Colab package). `demo-pack` produces the offline
replay package: Nightfall, scenarios A-G and I, adaptive E5, the policy comparison on Nightfall and the
Parallel Reality comparison (file suffix `-cpu`, or `-gpu` with `--gpu`, which runs the simulations on E4).

### 7.3 Offline package — `tools/bundle_demo.py`

Re-indexes, validates and copies the demo documents into `frontend/public/data/`, and writes
`scenarios.json` (the scenario catalogue) and `benchmarks.json` (every evaluator benchmark and NSGA-II
profile under `results/`). With this the built frontend runs with no Python process at all.

---

## 8. Backend comparisons: Parallel Reality

`tiermind/experiments/compare.py` keeps the three contributions of the project separate:
*better placement* (policies), *faster computation* (equal work), *better quality under a deadline*
(equal wall-clock / deadline race).

* **Benchmark problem** (`epoch_problem`): epoch 1 of the twin with the placement left unchanged since
  provisioning, so demand has drifted and the optimiser has something to improve (see §14 for why epoch 0
  was wrong).
* **Equal work** (`equal_work`): one seeded candidate matrix, each backend first checked for agreement with the
  reference (integer aggregates exact, max relative error of the floating ones), then timed (warm-up + 5
  repeats, median and IQR, throughput). It also runs the full optimiser for the same number of generations
  with the same seed and initial population and reports wall time split into evaluate / repair / other, and
  whether the final population is identical to the first backend's (it is, for E1 and E2).
* **Equal wall-clock** (`timed`): each backend gets the same time budget, same problem, same initial
  population and seed; runs are **sequential** (never concurrent) and the order alternates between repeats.
  Hypervolume uses common bounds per repeat. Recorded per generation: time, evaluations, feasible count,
  front size, HV.
* **Deadline race**: from the same records, the time each backend needs to reach 95 % of the best
  hypervolume any backend reached in that repeat, and success rates at deadlines of 10/25/50/100 % of the
  budget.
* **Policies** (`policies_document`): static, B2, B4, P1, P5, P4 on the identical trace; per-epoch series and
  a summary (moved GB, mean latency vs. no-action, mean storage cost, SLA compliance, infeasible epochs,
  incidents, optimiser time).

---

## 9. The API server (Phase 4)

`tiermind/api/server.py` (FastAPI + uvicorn), `tiermind/api/workers.py`.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | status, schema version, honest capabilities (E0-E4 availability, OpenMP, CUDA) |
| `GET /api/scenarios` | event specifications, descriptions, presets |
| `GET /api/experiments` | recorded documents (from `results/` and the bundled pack) |
| `GET /api/experiments/{origin}/{name}` | one document |
| `POST /api/experiments/import` | validate and store an uploaded document |
| `GET /api/benchmarks` | every evaluator benchmark / profile JSON under `results/` |
| `POST /api/jobs`, `GET /api/jobs`, `GET/DELETE /api/jobs/{id}` | batch jobs: simulation, compare, policies; cancel |
| `GET /api/jobs/{id}/events` | Server-Sent Events: progress, generation events, done / error / cancelled |
| `POST /api/sessions` | start an interactive simulation |
| `POST /api/sessions/{id}/command` | `begin`, `decide`, `commit`, `step`, `inject`, `state`, `export` (409 with the reason on failure) |
| `GET /api/sessions/{id}/events`, `DELETE /api/sessions/{id}` | session event stream; close |

Design points:

* Computation runs in **spawned worker processes** (one per job or session), so the server stays responsive and
  a crash cannot take it down. Batch jobs run **one at a time** on a single runner thread, so timings are
  never distorted by concurrent jobs.
* Cancellation sets a flag the worker checks at the safe points (§3.3). A cancelled session keeps its pending
  epoch, so infrastructure events can never be applied twice.
* The server also serves the built frontend (`frontend/dist`) as a single-page app.
* Start: `python -m tiermind.api.server --port 8765` (or `start.bat`).

---

## 10. The frontend (Phases 5-8, 11)

Stack: React 19, TypeScript 7 (tsgo), Vite 8, Tailwind 4, Recharts 3, Zustand 5, lucide icons. The data
centre is drawn on a 2D canvas (no WebGL), so it runs on integrated graphics; a "lightweight graphics"
switch reduces particles and resolution further.

### 10.1 Shell and data flow

* **Sidebar** with the 10 numbered pages and the Operation Nightfall launcher.
* **Top bar**: experiment name, provenance badge, scenario, policy, day, backend; and system badges — API
  online / offline replay, OpenMP on/off, CUDA here or not, LIVE or REPLAY.
* **Provenance badges** (`ModeBadge`): *● Live · local engine*, *Replay · recorded CPU run*,
  *Replay · Colab run*. Every number on screen belongs to exactly one of these.
* **Store** (`store.ts`): the loaded document, cursor (current day), playback (speed, play/pause), selection
  and filters, and the live session (start, step, plan, commit, inject, cancel, stop, save). The API client
  (`lib/api.ts`) falls back to `/data` when the API is unreachable.
* **Playback bar**: day slider, play/pause, step; in live mode "next" asks the engine to compute the next day.

### 10.2 Pages

1. **Mission Control** — KPIs (files, managed storage, cost/day vs budget, weighted latency, critical-file SLA,
   migrations), the virtual data centre, incidents, the optimisation decision of the day, operational activity
   (event feed), and time series of cost vs budget, latency (realised vs no-action), utilisation and data moved.
   Buttons: start a live simulation, optimise now, trigger a scenario event, compare backends, launch Nightfall.
2. **Digital Twin** — the data centre in isometric or 2D schematic view (zoom, pan, rotate), three tier zones
   with 8 logical racks each (rack = file id mod 8), fill = GB used, LEDs = IOPS vs limit, sampled access
   particles (1 dot ≈ a stated number of IOPS), migration arcs timed from the schedule, pulsing alerts on
   incidents; class filters and a "critical only" highlight; per-tier panels (capacity, IOPS vs 80 % headroom,
   class mix); a virtualised table of all files (search, sort) and a file inspector (history of tier,
   demand, importance, latency).
3. **Parallel Reality Lab** — two "realities" side by side (choose backends A and B): equal work (median,
   IQR, throughput, speedup, agreement), equal wall-clock (both optimisers replayed on one shared real-time
   clock from their recorded timestamps), deadline race (movable deadline, who reaches the target). Unavailable
   backends are listed with their reason, never estimated. A form runs a new comparison on this machine.
4. **GPU Architecture** — a 6-stage, **explicitly educational** walk through `tm_cuda.cu`: candidate matrix,
   work decomposition (E3 grid `(⌈N/B⌉, P)` vs E4 grid-stride `(gx, ⌈P/T⌉)` with
   `gx = min(⌈8·SMs/gy⌉, ⌈N/B⌉)`), file-level computation, memory architecture (bytes per element, shared
   memory, registers), parallel reduction (E3 tree + atomics vs E4 warp shuffle + deterministic 2-stage
   reduction) and the trip back to the CPU. Launch geometry uses the host code's formulas; values in stages
   1, 3 and 5 come from the loaded experiment; a "Measured on a GPU" card stays empty until Colab data exists.
5. **Pareto Intelligence** — the final population in three projections (cost-latency, cost-moved,
   latency-moved) with front / feasible / infeasible / selected / current placement marked; click a point for
   details (objectives, deltas vs current, GB per tier, violated constraints); pin up to three to compare;
   the four preferences and which solution each picks; convergence, hypervolume and feasible-count charts.
   In a live session, any feasible solution can be applied from here.
6. **Performance Laboratory** — choose a benchmark file: evaluator scaling (log-log), speedup vs E1,
   experimental-integrity card (platform, CPU, compiler, OpenMP, GPU, nvcc, suite, correctness),
   OpenMP thread scaling, CUDA ablation S0-S7, kernel block size (each says plainly when not measured),
   the end-to-end NSGA-II profile, and an **Amdahl explorer** that predicts end-to-end speedup from the
   measured profile fractions.
7. **Adaptive Execution** — E5's calibration fits, predictions vs measurements, chosen backend per epoch and
   the reasons, exclusions.
8. **Scenario Studio** — the presets, a custom event builder validated by the engine, and all infrastructure
   and optimisation settings; start as a live session or a batch experiment.
9. **Experiment History** — every recorded document with provenance, hardware, backend, scenario; open,
   download, import a JSON file (validated before it is shown).
10. **Research & Documentation** — the model, constraints, limitations, and the policy evidence from the
    policy-comparison document.

### 10.3 Operation Nightfall (Phase 11)

A 9-stage guided demo (`components/Nightfall.tsx`) that drives the other pages: a healthy system, the
critical surge, the NVMe failure and migration freeze, how the optimiser reacts (Pareto front),
CPU vs GPU computation (the comparison document), the GPU schematic, adaptive execution, recovery, and the
evidence (policy comparison). It replays the recorded `nightfall-*` document by default and can optionally
run the same configuration live on the engine.

---

## 11. Colab notebook extension (Phase 9)

`tools/make_notebook.py` regenerates `notebooks/TierMind_GPU_Master.ipynb`. In addition to the existing
build → test → benchmark flow, it now:

* runs `demo-pack --mode colab --gpu` (simulations on E4, the Parallel Reality comparison including E3/E4)
  and a large-scale comparison `compare --backends E0 E1 E2 E3 E4 --n 100000 500000 --skip-timed`;
* skips this step with the reason when no GPU is visible (a CPU-only Colab run would add nothing);
* zips benchmarks (`results/run_<tag>/`) and experiment documents (`results/experiments/*-gpu.json`) with
  repo-relative paths, so unzipping in the repo root and running `python tools/bundle_demo.py` makes them
  appear in the frontend.

**This notebook has not been executed yet** — there is no GPU here.

---

## 12. Testing and verification (Phase 12)

### 12.1 Automated tests — `python -m pytest -q` → 53 passed

| File | Tests | What they check |
|---|---|---|
| `test_golden_engine.py` (existing) | 12 | bit-exact agreement with the original TypeScript engine |
| `test_backends.py` (existing) | 13 | E0-E4 agreement and edge cases (CUDA ones skip without a GPU) |
| `test_simulation.py` (new) | 23 | below |
| `test_api.py` (new) | 5 | honest capabilities; scenario validation; a simulation job streams events and is persisted; job cancellation; an interactive session (begin, decide, commit, inject, export) |

`test_simulation.py`: reproducibility for a seed; the trace is identical across policies (exogenous);
a surge adds load; for `static`, realised = no-action; selection never hides violations; post-decision metrics
equal the canonical `derive()`; the placement history matches executed moves; the schedule is capacity-safe
and reports blocking; preferences rank feasible solutions only; a manual commit of an infeasible candidate is
refused; scenario validation (parametrised); infrastructure events take effect; arrivals land and are counted;
live injection keeps the past unchanged; E1 and E2 drive identical simulations; an unavailable backend raises
instead of falling back; E5 never picks an unavailable or unvalidated backend; documents are valid strict JSON
and an unknown provenance mode is rejected; hypervolume ignores rounding noise; the comparison problem has a
real quality race.

### 12.2 Browser test — `tools/e2e_smoke.py`

Playwright drives the real UI in Microsoft Edge and fails on any page error or console error:

* loads Mission Control, plays the recording and checks that the day advances;
* opens all 10 pages and checks that each renders;
* clicks through the 6 GPU Architecture stages;
* runs all 9 stages of Operation Nightfall;
* (online) starts a live session, advances a day, runs "Optimize now", applies the balanced choice and checks
  that the next day is computed.

`--offline` runs the same against `vite preview` with the API stopped (the `replay.bat` situation) and
expects the "Offline replay" badge. Both modes pass. Screenshots were inspected; the issues found are in §14.

---

## 13. Recorded results on this laptop

These come from the current `results/experiments/*-cpu.json`, recorded with `demo-pack` on an otherwise idle
machine. They describe **this laptop only**: no OpenMP, no CUDA.

### 13.1 Equal work (same candidate matrix, P = 100)

| N files | E0 NumPy | E1 C++ | E2 "OpenMP" (sequential here) | E1 vs E0 |
|---|---|---|---|---|
| 2,000 | 19.07 ms | 1.18 ms | 1.22 ms | ≈ 16× |
| 20,000 | 191.7 ms | 13.19 ms | 13.39 ms | ≈ 14.5× |

Agreement with the reference: max relative error 2.6e-15 (N = 2,000) and 9.1e-15 (N = 20,000); integer
aggregates exact; feasibility identical. E2 ≈ E1 because the code path is the same without OpenMP.

Full optimiser for 10 generations with the same seed and initial population: at N = 20,000, E0 3.64 s,
E1 1.82 s, E2 1.75 s, and E1/E2 end with exactly the same population. The evaluator is ≈ 14× faster but the
whole optimiser only ≈ 2×: the rest (repair, pymoo's sorting, Python) is unchanged — Amdahl's law.

### 13.2 Equal wall-clock and deadline race (4 s budget, 3 repeats)

| N | backend | median generations | median final HV | reached 95 %-of-best HV by 4 s |
|---|---|---|---|---|
| 2,000 | E0 | 85 | 0.745 | 1 of 3 |
| 2,000 | E1 | 147 | 0.785 | 3 of 3 |
| 2,000 | E2 | 147 | 0.785 | 3 of 3 |
| 20,000 | E0 | 13 | 0.477 | 0 of 3 |
| 20,000 | E1 | 25 | 0.554 | 3 of 3 |
| 20,000 | E2 | 25 | 0.554 | 3 of 3 |

This is the "better quality under a deadline" contribution in measured form: a faster evaluator buys more
generations in the same time, and that turns into a better front. E1 and E2 agree within about 2 % (145-148
generations), which is the measurement noise on an idle machine.

### 13.3 Operation Nightfall (P4 on E1, 2,000 files, 8 days)

| Day | decision | feasible after | cost ₹/day | latency ms | moved GB | front size |
|---|---|---|---|---|---|---|
| 0 | ok | yes | 690.3 | 0.456 | 0 | 3 |
| 1 | ok | yes | 690.3 | 0.526 | 0 | 25 |
| 2 (surge) | ok | yes | 690.3 | 0.431 | 0 | 24 |
| 3 (NVMe 1.5 %, migration 1 %) | **infeasible** — least-violating plan applied, flagged | no (migration budget 1.42×) | 735.8 | 0.536 | 121.9 | 0 |
| 4 | ok | yes | 678.4 | 0.545 | 6.6 | 23 |
| 5-7 | ok | yes | 676.5-682.0 | 0.511-0.664 | 1.4-12.4 | 24-33 |

On day 3 nothing feasible exists: the NVMe tier is over capacity and fixing it needs more movement than the
new migration budget allows. The engine applies the least-violating plan (it violates less than staying put),
raises `CAPACITY_EXCEEDED` and `INFEASIBLE_DECISION`, and the system is feasible again from day 4.

### 13.4 Policy comparison on the same Nightfall trace (1,500 files, 8 days)

| Policy | infeasible days | moved GB | mean latency ms (no-action) | mean storage ₹/day | incidents |
|---|---|---|---|---|---|
| static | 5 | 0 | 0.562 (0.562) | 491.36 | 12 |
| B2 | 5 | 164.3 | 0.543 (0.541) | 491.36 | 22 |
| B4 | 5 | 165.9 | 0.535 (0.534) | 491.36 | 22 |
| P1 | 5 | 104.0 | 0.516 (0.520) | 491.36 | 22 |
| P5 | 5 | 0 | 0.562 (0.562) | 491.36 | 26 |
| **P4** | **1** | 99.8 | 0.555 (0.569) | **484.69** | 14 |

P4 is the only policy that recovers feasibility after the capacity loss, with the lowest storage cost and
fewer moved GB than the heuristics. P1 has the lowest latency but stays infeasible. This is the "better
placement" contribution, separate from speed.

### 13.5 Adaptive E5

E5 selected E1 on all 8 days (E2 excluded: no OpenMP; E3/E4 unavailable; E1 predicted ≈ 8× faster than E0).

---

## 14. Problems found and fixed during the work

| Problem | How it was found | Fix |
|---|---|---|
| Non-finite floats (NaN/∞) made invalid JSON | document validation | `schema.clean()`; documents written with `allow_nan=False` |
| Cancelling a session cleared its pending epoch, risking infrastructure events being applied twice | review of the session protocol | the pending epoch is kept on cancel |
| Cancellation during `commit` could leave a half-applied state | review | cancellation only at the three safe event types |
| Isometric data centre cut off at the top | Playwright screenshots | the projection is fitted to the scene's real extent; drawing and hit-testing share one function |
| Log-scale bar charts started at 1 ms, so sub-millisecond E1/E2 bars disappeared; speedup chart hid E0's 0.06× bars | screenshots | axes start and end on whole decades around the data |
| Profile axis showed "100.00000000000001 %" | screenshots | fixed domain and ticks |
| Demo pack written with an undocumented provenance label (`cpu`) that only displayed by accident | reading the badge code | Python and TypeScript validators now accept only `live-local`, `batch-local`, `colab`; the CLI restricts `--mode`; a test covers it |
| Two demo-pack recordings were distorted by other work running at the same time (E1 measured 5× slower; E1 and E2 differing by up to 1.7×) | comparing E1 with E2, which run identical code | both recordings discarded; the pack was regenerated on an idle machine |
| **Fake hypervolume differences**: the deadline race showed E0 "winning" with HV 1.331 vs 0.011 | the HV values were exact powers of 1.1 and constant over all generations | two causes, both fixed: (1) the benchmark problem used epoch 0, where the current placement already dominates everything, so the front was one point and there was no race — it now uses epoch 1, after demand has drifted (front grows from 2 to 26-84 points); (2) min-max normalisation stretched 1e-14 rounding differences between backends to the full [0, 1] range — ranges below 1e-9 relative are no longer stretched. Two regression tests added |
| Colab notebook would have zipped GPU documents under a folder the frontend never reads | review | repo-relative zip paths + `reindex` |

---

## 15. Integrity rules and how they are enforced

| Rule from the prompt | Enforcement |
|---|---|
| Never fabricate benchmarks | every number is produced by a run whose document records hardware, build, seed and configuration; unavailable backends are listed with a reason, never estimated; contaminated recordings were discarded (§14) |
| Never present CPU fallback as CUDA | `BackendUnavailable` instead of fallback; a test; "No CUDA here" badge; GPU Architecture page labelled educational/analytical |
| Never present the non-OpenMP build as multicore | E2 labelled "build WITHOUT OpenMP: runs sequentially", `parallel: false`; excluded by E5; OpenMP-off badge; Performance page refuses to show thread scaling from this build |
| Never hide constraint violations | infeasible decisions are flagged with an incident and their violations; manual commit of an infeasible candidate is refused; a test |
| Label live / replay / analytical / educational | `provenance.mode` validated in Python and TypeScript; badges on every page; "analytical" and "educational" tags where values are computed from formulas |
| Frontend metrics engine-driven | the UI computes no model metrics of its own except clearly labelled analytical helpers (Amdahl, launch geometry) |
| Keep the three contributions separate | policies (placement quality), equal work (speed), equal time / deadline (quality under a deadline) are separate documents and separate pages |
| Don't rebuild working components | the core model, heuristics, native code and benchmarks were reused unchanged; only `nsga2.py` got hooks |

---

## 16. Limitations and work not done

* **No GPU results yet.** E3/E4 exist (pre-existing code) and the notebook now records the GPU replay pack, but
  nothing has run on a GPU. Every GPU panel says "not measured yet".
* **No multicore results.** The Windows build has no OpenMP; E2 is sequential here. Thread scaling needs the
  Linux/Colab build.
* **P4-batch driver not built.** The original plan's array-based NSGA-II with device-resident variation and
  repair was not implemented. Only evaluation is accelerated, so end-to-end speedup is bounded by Amdahl's law
  (≈ 2× here for a ≈ 14× faster evaluator).
* **Synthetic workloads** only; latency is analytical (no queueing); migration timing is an extension.
* **Single user, local machine.** The API has no authentication and binds to 127.0.0.1; jobs run one at a time.
* Frontend bundle is ≈ 890 kB (not code-split); a few non-blocking lint warnings remain.
* Nothing has been committed to git.

---

## 17. How to run everything

```bat
start.bat            :: first run creates .venv, compiles the C++ evaluators, builds the frontend,
                     :: then serves API + UI on http://127.0.0.1:8765
start.bat --dev      :: also the Vite dev server with hot reload on http://127.0.0.1:5173
replay.bat           :: offline replay of the bundled experiments, no Python (http://127.0.0.1:4173)
```

```bash
python -m pytest -q                                    # 53 tests
python -m tiermind.experiments.run demo-pack           # re-record the replay pack (idle machine!)
python tools/bundle_demo.py                            # copy it into the frontend
cd frontend && npm run build                           # rebuild the UI
python tools/e2e_smoke.py                              # browser test (server running)
python tools/e2e_smoke.py --offline --url http://127.0.0.1:4173
python tools/make_notebook.py                          # regenerate the Colab notebook
```

After a Colab run: unzip `tiermind_results_<time>.zip` in the repository root, then
`python tools/bundle_demo.py` and rebuild the frontend.

---

## 18. File inventory

New Python:

```
tiermind/backends/registry.py          capabilities, honest labels, BackendUnavailable, TimedEvaluator
tiermind/simulation/scenarios.py       event types, parameter specs, validation, presets A-I + NIGHTFALL
tiermind/simulation/trace.py           seeded exogenous world (arrivals, importance, demand, surges)
tiermind/simulation/migration.py       move reasons, capacity-safe schedule, lanes, makespan
tiermind/simulation/twin.py            Simulation: begin / decide / commit, metrics, incidents, records
tiermind/optimization/decision.py      feasible front, preferences, least-violating, hypervolume
tiermind/optimization/adaptive.py      E5: admission, calibration, hysteresis, deadline, feedback
tiermind/experiments/schema.py         document kinds, validation, provenance modes, limitations
tiermind/experiments/run.py            CLI: simulate / compare / policies / demo-pack / reindex
tiermind/experiments/compare.py        equal work, equal time, deadline race, policy comparison
tiermind/experiments/hardware.py       hardware and build metadata
tiermind/api/server.py                 FastAPI endpoints, SSE, jobs, sessions, static frontend
tiermind/api/workers.py                spawned batch and session workers, safe cancellation
tests/test_simulation.py, tests/test_api.py
tools/bundle_demo.py, tools/e2e_smoke.py
```

New frontend (`frontend/src/`):

```
App.tsx, main.tsx, index.css, store.ts
lib/        api.ts, types.ts, schema.ts, format.ts, model.ts
components/ ui.tsx, Shell.tsx, Panels.tsx, DataCenter.tsx, FileInspector.tsx, DecisionPanel.tsx, Nightfall.tsx
pages/      MissionControl, DigitalTwin, ParallelReality, GpuArchitecture, Pareto, Performance,
            Adaptive, ScenarioStudio, History, Research
public/data/  the offline replay package (generated)
```

Other: `start.bat`, `replay.bat`, `docs/03_IMPLEMENTATION_REPORT.md` (this file); changed `nsga2.py`,
`tools/make_notebook.py`, `notebooks/TierMind_GPU_Master.ipynb`, `requirements.txt`, `.gitignore`,
`README.md`, `docs/02_ARCHITECTURE.md`.

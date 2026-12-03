# 02 — TierMind-GPU architecture, risks and phase plan

## Two independent axes (never mixed)

* **Placement algorithm** (what decision is made): B2, B3, B4, P1, P4 (NSGA-II), P5 (online controls).
* **Execution backend** (how fast the same math runs): E0 NumPy, E1 sequential C++, E2 OpenMP, E3 basic CUDA,
  E4 optimised CUDA, E5 adaptive selector.

Every backend consumes the same per-epoch **EvalTables** (`cost[i,k] = price_k·s_i`, `wlat[i,k] = w_i·L_ik`,
`bad[i,k]`, `s`, `λ`, `p`) and returns the same 11 aggregates per candidate; objectives and constraints are
derived from them on the host by one function (`core/objectives.derive`). Changing backend therefore cannot
change the optimisation problem; only summation order (rounding, ≤ 1e-10 relative) differs.

## Heterogeneous division of work (driven by the Phase-1 profile)

```
 CPU (control-heavy, tiny data)                     GPU / OpenMP (data-parallel over P x N)
 ─────────────────────────────                      ────────────────────────────────────────
 simulation clock, workload, scenarios
 build Problem + EvalTables + RepairPlan  ──once/epoch──▶ resident tables (SoA, packed metadata)
 binary tournament on (rank, crowding)   ──indices──▶  crossover + mutation (counter-based RNG)
                                                        repair (presorted plan, per candidate)
                                                        evaluate (P segmented reductions of N)
 non-dominated sort + crowding (pymoo)   ◀──P x 11 aggregates──
 survivor indices                        ──indices──▶  gather survivors (population never leaves device)
 Pareto decision → migrations → simulate
```

Why: with pymoo + any evaluator, evaluation is ≤ 39 % of runtime (Amdahl ≤ 1.6×). Population-scale work
that is O(P·N) (variation, repair, evaluation) belongs on the device; O(P²) work on 3 objectives (sorting,
crowding) is tiny and control-flow heavy, so it stays on the CPU. Per generation only O(P) indices and
P × 11 doubles cross PCIe.

### Optimiser drivers
1. **P4-pymoo** (reference): pymoo NSGA-II with pluggable evaluator + native batch repair. Used for solution-quality
   reference and the "accelerate the evaluator only" Amdahl experiment.
2. **P4-batch** (Phase 5): array-based NSGA-II whose population is a contiguous uint8 matrix; reuses pymoo's
   non-dominated sorting/crowding; variation+repair+evaluation in the selected backend. Validated against
   P4-pymoo by hypervolume distributions over seeds (not identical fronts).

Counter-based RNG (hash of seed, generation, child, gene) makes offspring identical on E1/E2/E4, so backend
comparisons in *equal-work* mode evolve exactly the same populations.

## CUDA design (E3 → E4), each step a measured ablation stage

| Stage | Change | Hypothesis |
|---|---|---|
| S0 | 1 thread per (candidate, file), shared-memory tree reduction, atomics, int32 genes, tables re-uploaded | baseline |
| S1 | tables resident for the epoch | removes ~35·N bytes of H2D per call |
| S2 | uint8 genes | 4× less population H2D |
| S3 | grid-stride, register accumulators, warp-shuffle reduction, deterministic 2-stage reduction | fewer syncs/shared traffic, reproducible sums |
| S4 | SoA tier planes | coalesced metadata loads |
| S5–S7 | candidate tiling T = 2/4/8 | file metadata loaded once per T candidates (~35 B → 1 B + 35/T B per element); register pressure grows with T |
| blocks | 64…1024 threads | occupancy vs. registers (ptxas report saved) |

Branch-free tier selects avoid dynamic register indexing (which would spill accumulators to local memory).
Memory estimation (`tm_cuda_bytes_needed`, `cudaMemGetInfo`) batches populations that do not fit.

## Adaptive execution (E5, Phase 5)
Calibrate each backend's cost model `t(P, N) = a + b·P·N` (+ transfer term for CUDA) from short measured runs
at start-up; pick the minimum predicted end-to-end time among feasible backends (memory, deadline); hysteresis:
switch only if predicted gain > 15 % for 2 consecutive epochs. Explainable: the UI shows both predictions and the
measured time.

## Simulation and research platform (master prompt phases 2-11)

```
 seeded World (exogenous trace, built before any policy runs)          tiermind/simulation/trace.py
   files, arrivals, sigma_t, lambda_t, surge mask; scenario events      tiermind/simulation/scenarios.py
        │
 Simulation.begin(epoch)  infra events → active files → EWMA forecast → pre metrics + incidents
 Simulation.decide()      policy P1/B2/B3/B4/P5 or P4 NSGA-II on a registry backend (E0-E5)
 Simulation.commit()      preference selection over the feasible front (or least-violating, flagged)
                          → migration plan + capacity-safe schedule → realised vs no-action metrics
        │  typed events (EPOCH_STARTED … EPOCH_COMPLETED)                tiermind/simulation/twin.py
        ▼
 versioned documents (schema 1.0: simulation / comparison / policies)   tiermind/experiments/
        │                                       │
 FastAPI (jobs + interactive sessions, SSE)     frontend/public/data (offline replay pack)
 tiermind/api/                                  tools/bundle_demo.py
        └──────────────► React frontend (frontend/) ◄──────────────┘
```

* **One epoch = one simulated day.** Demand is observed after the decision; the forecast is EWMA (α = 0.3).
  "Planned" metrics use the forecast, "realised" and "no action" use the same observed demand, so the
  difference is the effect of the decision alone.
* **Decisions.** Preference weights only re-rank the *feasible* non-dominated front (min-max normalised,
  balanced ⅓ each, others 0.6/0.2/0.2, deterministic ties). When nothing is feasible the least-violating
  candidate is applied only if it violates less than the current placement, and an `INFEASIBLE_DECISION`
  incident is raised either way. Migration is counted in f1 (μ·GB) and f3, so *balanced* prefers few moves.
* **Migrations** (documented extension): demotions first, capacity-safe ordering, blocked moves are not
  applied, lane timing at 20 % of the slower tier's bandwidth. Reason codes (`sla_fix`, `capacity_relief`,
  `iops_relief`, `promote_demand`, `demote_cost`, `rebalance`) are labelled as rule or interpretation.
* **Backends** come from `tiermind/backends/registry.py`; an unavailable backend raises `BackendUnavailable`
  and is never silently replaced. E2 on the Windows zig build has no OpenMP and is labelled sequential.
* **E5 adaptive** (`tiermind/optimization/adaptive.py`): admission by agreement with E1, least-squares
  `t = a + b·P·N`, hysteresis (15 % gain for 2 epochs), deadline check, feedback from measured times.
* **Comparisons** (`tiermind/experiments/compare.py`): equal work (same matrix, agreement checked first),
  equal wall-clock (sequential runs, alternating order, common hypervolume normalisation per repeat) and
  deadline race (time to 95 % of the best hypervolume). Runs are never concurrent.
* **Provenance.** Every document records `provenance.mode` (`live-local`, `batch-local`, `colab`) and the
  hardware/build block; both the Python and the TypeScript validators reject anything else.

## Repository map
```
tiermind/core/          params (reused constants), problem, objectives (canonical math), placement (B2..P5)
tiermind/simulation/    workload, trace (seeded world), scenarios (A-I, Nightfall, validation), migration, twin
tiermind/optimization/  nsga2 (P4-pymoo, progress + cancellation), decision (fronts, preferences, HV), adaptive (E5)
tiermind/backends/      native.py: ctypes bindings E0-E4, NativeRepair; registry.py: capabilities + honest labels
tiermind/experiments/   schema (v1.0 documents), run (CLI: simulate/compare/policies/demo-pack/reindex), compare
tiermind/api/           server (FastAPI, SSE, serves frontend/dist), workers (spawned processes, safe cancellation)
parallel_engine/        include/tm_eval.h (C ABI), cpu/tm_cpu.cpp (E1/E2/repair), cuda/tm_cuda.cu (E3/E4), build.py
benchmarks/             profile_nsga2.py, bench_evaluators.py
tests/                  golden, backends, simulation (23), api (5)
notebooks/              TierMind_GPU_Master.ipynb (generated by tools/make_notebook.py)
frontend/               Vite + React 19 + TypeScript + Tailwind 4 + Recharts + Zustand; canvas digital twin
tools/                  bundle_demo.py (offline pack), make_notebook.py, e2e_smoke.py (Playwright UI test)
```
Binding choice: C ABI + ctypes instead of pybind11, so one header builds with g++, nvcc and a Windows toolchain
without Python-ABI matching; per-call overhead is microseconds against millisecond evaluations.

## Risks

| Risk | Mitigation |
|---|---|
| Original P4 unavailable → reconstruction may differ | documented assumptions; ask for tierlab; quality compared statistically |
| CUDA code cannot be compiled on the laptop | Colab notebook compiles + runs the full agreement suite before any benchmark |
| T4 FP64 throughput is 1/32 of FP32 | kernel is memory-bound (~1–5 B/element); FP64 kept for exact agreement; FP32-table variant is a possible measured ablation |
| GPU gains small at small N (launch/transfer) | reported honestly; this is the input to E5 |
| Repair is sequential per candidate (greedy) | parallel across candidates; GPU version: block-per-candidate with prefix-scan demotion (exact up to summation order) |
| pymoo object overhead | P4-batch driver (Phase 5) |
| Colab session limits / GPU type varies | hardware metadata recorded per run; replay mode never depends on a live runtime |

## Phase status (master implementation prompt)

| Phase | State |
|---|---|
| 1 Audit | done (`01_SOURCE_AUDIT.md`, profiling) |
| 2 Multi-epoch orchestration | done: `simulation/twin.py`, 23 tests |
| 3 Experiment / replay infrastructure | done: schema 1.0, events, import/export, index, offline pack |
| 4 Backend API | done: FastAPI, worker processes, SSE, sessions, cancellation at safe points |
| 5-8 Frontend | done: Mission Control, Digital Twin, Parallel Reality, GPU Architecture, Pareto, Performance, Adaptive, Scenario Studio, History, Docs |
| 9 Colab extension | done in the notebook; **not yet executed** (no GPU here): GPU documents appear after the first Colab run |
| 10 E5 adaptive | done; on this laptop it chooses among E0/E1 only (no OpenMP, no CUDA) |
| 11 Operation Nightfall + offline replay | done (9 stages, replay by default, optional live run) |
| 12 Testing and polish | pytest suite, Playwright smoke test (online and offline), start scripts |

Not built from the original plan: the array-based **P4-batch** driver and device-resident variation/repair.
P4 uses pymoo with a pluggable evaluator, so only evaluation is accelerated and Amdahl's law bounds the
end-to-end gain; the Performance Laboratory shows this bound from measured profiles.

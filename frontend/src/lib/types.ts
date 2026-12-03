// Experiment document types (mirror of tiermind/experiments/schema.py, schema_version 1.x).

export type TierIdx = 0 | 1 | 2

export interface Violation { constraint: string; value: number }

export interface Metrics {
  storage_cost: number
  migration_cost: number
  f1_cost: number
  latency_ms: number
  moved_gb: number
  gb: number[]
  iops: number[]
  files: number[]
  cap_util: number[]
  iops_util: number[]
  iops_util_vs_limit: number[]
  budget: number
  budget_util: number | null
  crit_total: number
  crit_violations: number
  sla_compliance: number
  feasible: boolean
  violations: Violation[]
  class_by_tier: number[][]
  total_iops: number
  total_gb: number
  n_files: number
}

export interface Incident {
  type: string
  severity: 'critical' | 'warning' | 'info'
  phase: string
  tier?: number
  value: number | null
  message: string
  violations?: Violation[]
  applied?: string
}

export interface Move {
  file: number
  src: number
  dst: number
  gb: number
  d_cost: number
  d_latency_ms: number
  migration_cost: number
  reason: string
  basis: 'rule' | 'interpretation'
}

export interface Generation {
  gen: number
  n_evals: number
  t_s: number
  n_feasible: number
  best: (number | null)[]
  front_size: number
  hv?: number | null
}

export interface Optimization {
  policy: string
  rule_based: boolean
  wall_s: number
  choices: Record<string, number | null>
  front: number[]
  backend?: string
  backend_label?: string
  backend_parallel?: boolean
  adaptive?: AdaptiveDecision | null
  generations?: Generation[]
  profile?: Record<string, { seconds: number; calls: number }>
  n_gen?: number
  n_evals?: number
  optimizer_wall_s?: number
  evaluator?: Record<string, number | string>
  repair_mode?: string
  time_to_first_feasible_s?: number | null
  calibration?: Calibration
  target_moves?: number
  target_moves_dropped?: number
  population: {
    F: number[][]
    feasible: boolean[]
    cv: number[]
    gb: number[][]
    iops: number[][]
    violations: string[][]
  }
  matrix_sample: { files: number[]; rows: number[]; genes: number[][] }
}

export interface Selection {
  status: 'ok' | 'infeasible' | 'no_decision' | 'static'
  index?: number | null
  preference?: string
  weights?: number[]
  least_violating?: number
  violations?: Violation[]
  applied?: string
  cv_applied?: number
  cv_before?: number
  reason?: string
}

export interface EpochRecord {
  epoch: number
  active_files: number
  infra: { price: number[]; capacity_gb: number[]; iops: number[]; iops_limit: number[]; budget: number; mig_budget_gb: number; W: number }
  placement: string
  pre: Metrics
  post_plan: Metrics
  realized: Metrics
  no_action: Metrics
  incidents: Incident[]
  forecast_error_l1: number
  demand_shift_l1: number | null
  surging_files: number
  selection: Selection
  lam_obs?: number[]
  lam_hat?: number[]
  sigma_changed?: { files: number[]; sigma: number[] }
  migration: {
    moves: Move[]
    n_moves: number
    truncated: boolean
    executed_order: number[]
    blocked: number[]
    timeline: { move: number; start_s: number; end_s: number }[]
    makespan_s: number
    window_exceeded: boolean
    lane_utilisation: Record<string, number>
    lanes: Record<string, { n: number; gb: number }>
  }
  optimization?: Optimization
}

export interface AppEvent { seq: number; type: string; epoch: number; t_wall_s: number; data: Record<string, unknown> }

export interface Tier {
  index: number; name: string; base_price_inr_gb_epoch: number; read_ms: number; write_ms: number
  seek_ms: number; rot_ms: number; bw_mb_s: number; iops: number; cap_frac: number; hdd: boolean
}

export interface FilesTable {
  n: number
  class_names: string[]
  cls?: number[]
  size_gb?: number[]
  sigma0?: number[]
  sigma_final?: number[]
  arrival?: number[]
  landing?: number[]
  L_ms?: number[][]
  last_move_epoch?: number[]
  read?: number[]
  seq?: number[]
  io_kb?: number[]
  note?: string
}

export interface Hardware {
  platform?: string; cpu_model?: string; cpu_count?: number; openmp_enabled?: boolean; cuda_available?: boolean
  gpu?: { available?: boolean; name?: string; cc?: string; sms?: number; reason?: string; global_mem_mb?: number }
  cpu_lib?: { compiler?: string; openmp?: number; max_threads?: number }
  nvcc?: string | null; python?: string; numpy?: string; pymoo?: string; in_colab?: boolean; time_utc?: string
  build?: unknown
}

export interface Provenance { mode: string; hardware: Hardware }

export interface SimConfig {
  name: string; seed: number; n_files: number; n_epochs: number; profile: string; rho: number; drift: number
  phi: number; mig_frac: number; policy: string; initial_policy: string; backend: string; preference: string
  decision_mode: string; decision_every: number; pop_size: number; n_gen: number | null
  time_budget_s: number | null; deadline_s: number | null; mut_genes: number; repair: string
  events: ScenarioEvent[]; scenario_keys: string[]; detail_files_max: number; moves_max: number
}

export interface ScenarioEvent { type: string; epoch: number; label?: string; [k: string]: unknown }

export interface AdaptiveDecision {
  chosen: string; reason: string; predicted_s: Record<string, number>; P: number; N: number
  deadline_s: number | null; within_deadline: Record<string, boolean>; excluded: Record<string, string>
  measured_call_s?: number
}
export interface Calibration {
  N: number; sizes: number[]; reps: number
  fits: { backend: string; a_s: number; b_s_per_elem: number; points: [number, number][] }[]
  excluded: Record<string, string>
}

export interface SimulationDoc {
  schema: 'tiermind-gpu/simulation'
  schema_version: string
  id: string
  name: string
  created_utc: string
  provenance: Provenance
  config: SimConfig
  limitations: string[]
  status: string
  error: string | null
  tiers: Tier[]
  files: FilesTable
  initial: { policy: string; metrics: Metrics; placement: string }
  epochs: EpochRecord[]
  events: AppEvent[]
  summary: Record<string, number>
  adaptive: AdaptiveDecision[] | null
}

export interface EqualWorkRow {
  backend: string; label?: string; parallel?: boolean; device?: string; status: string; reason?: string
  median_ms?: number; q1_ms?: number; q3_ms?: number; min_ms?: number; reps?: number; warmup?: number
  agreement?: { integer_exact: boolean; max_rel_err: number; feasibility_identical: boolean }
  reference?: string; elem_per_s?: number; cand_per_s?: number; speedup_vs_E1?: number
  h2d_ms?: number; kernel_ms?: number; d2h_ms?: number; table_upload_ms?: number
}

export interface TimedRun {
  backend: string; repeat: number; seed: number; order: number
  history: { gen: number; n_evals: number; t: number; n_feasible: number; best: (number | null)[]; hv?: number | null; front_size: number }[]
  wall_s: number; n_gen: number; n_evals: number; n_feasible: number; final_hv: number | null
  target_hv: number; time_to_target_s: number | null; selected_F: number[] | null
  deadlines: { deadline_s: number; generations: number; evaluations: number; feasible_incumbent: boolean; hv: number | null; target_reached: boolean }[]
  profile: Record<string, { seconds: number; calls: number }>
  evaluator: Record<string, number | string>
}

export interface ComparisonDoc {
  schema: 'tiermind-gpu/comparison'
  schema_version: string; id: string; name: string; created_utc: string; provenance: Provenance
  config: Record<string, unknown>; limitations: string[]; backends: string[]
  equal_work: { N: number; P: number; seed: number; rows: EqualWorkRow[]; n_gen: number
    optimizer_equal_generations: { backend: string; wall_s: number; n_gen: number; n_evals: number; n_feasible: number; final_population_identical_to_first: boolean | null; profile: Record<string, { seconds: number; calls: number }>; evaluator: Record<string, number | string> }[] }[]
  timed: { N: number; P: number; budget_s: number; repeats: number; deadlines: number[]; target_frac: number; runs: TimedRun[]
    summary: Record<string, { median_generations: number; median_evaluations: number; median_final_hv: number; deadline_success_rate: Record<string, number>; feasible_incumbent_rate: Record<string, number> }>
    unavailable: EqualWorkRow[]; policy: string }[]
}

export interface PoliciesDoc {
  schema: 'tiermind-gpu/policies'
  schema_version: string; id: string; name: string; created_utc: string; provenance: Provenance
  config: SimConfig; limitations: string[]; policies: string[]
  results: Record<string, { series: { epoch: number; storage_cost: number; latency_ms: number; moved_gb: number; sla_compliance: number; feasible: boolean; violations: string[]; f1_cost: number; incidents: number }[]; wall_s: number; summary: Record<string, number> }>
}

export type AnyDoc = SimulationDoc | ComparisonDoc | PoliciesDoc

export interface IndexEntry {
  file: string; id: string; schema: string; name: string; created_utc: string; mode: string
  backend?: string | null; policy?: string | null; scenario?: string[] | null; gpu?: string | null
  openmp?: boolean | null; status?: string; origin?: 'results' | 'bundled' | 'local'
}

export interface BackendCap { available: boolean; parallel: boolean; device: string; label: string; note: string | null; threads?: number }
export interface Health {
  ok: boolean; schema_version: string
  capabilities: { backends: Record<string, BackendCap>; cpu_lib: Hardware['cpu_lib']; gpu: Hardware['gpu']; platform: string; cpu_count: number }
  hardware: Hardware; jobs_running: number; sessions: number
}

export interface BenchmarkFile {
  file: string; kind: 'evaluators' | 'profile'; origin?: string
  meta: Record<string, unknown> & Hardware & { suite?: string; backend?: string }
  rows: Record<string, unknown>[]
}

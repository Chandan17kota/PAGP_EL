export const TIER_NAMES = ['NVMe', 'SSD', 'HDD'] as const
export const TIER_LONG = ['Hot · NVMe', 'Warm · SSD', 'Cold · HDD'] as const
export const TIER_COLORS = ['#22d3ee', '#34d399', '#f59e0b'] as const
export const TIER_DIM = ['#0e4a57', '#0f4a3a', '#5a3d0a'] as const
export const CLASS_COLORS = ['#f0516a', '#a78bfa', '#60a5fa', '#94a3b8', '#f472b6', '#fbbf24']
export const BACKEND_COLORS: Record<string, string> = {
  E0: '#94a3b8', E1: '#8b8cf6', E2: '#c084fc', E3: '#4ade80', E4: '#76e36b', E5: '#38bdf8',
}
export const BACKEND_LABEL: Record<string, string> = {
  E0: 'E0 · NumPy', E1: 'E1 · Seq C++', E2: 'E2 · OpenMP', E3: 'E3 · Basic CUDA', E4: 'E4 · Opt. CUDA', E5: 'E5 · Adaptive',
}
export const PREF_LABEL: Record<string, string> = {
  balanced: 'Balanced', cost: 'Cost priority', performance: 'Performance priority', stability: 'Migration stability',
}
export const POLICY_LABEL: Record<string, string> = {
  P4: 'P4 · NSGA-II', P1: 'P1 · MCKP greedy', P5: 'P5 · Online (P1 + hysteresis)', B2: 'B2 · Hotness-first',
  B3: 'B3 · Importance-first', B4: 'B4 · Hybrid', static: 'Static (no action)',
}
export const CONSTRAINT_LABEL: Record<string, string> = {
  budget: 'Cost budget', capacity_nvme: 'NVMe capacity', capacity_ssd: 'SSD capacity', capacity_hdd: 'HDD capacity',
  iops_nvme: 'NVMe IOPS', iops_ssd: 'SSD IOPS', iops_hdd: 'HDD IOPS', critical_sla: 'Critical-file SLA',
  migration_budget: 'Migration budget', invalid_genes: 'Invalid genes',
}

export function fmt(v: number | null | undefined, d = 2): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—'
  const a = Math.abs(v)
  if (a !== 0 && (a >= 1e6 || a < 1e-3)) return v.toExponential(Math.max(1, d - 1))
  return v.toLocaleString('en-US', { maximumFractionDigits: d, minimumFractionDigits: a >= 100 ? 0 : Math.min(d, 2) })
}
export const pct = (v: number | null | undefined, d = 0) =>
  v === null || v === undefined || !Number.isFinite(v) ? '—' : `${(v * 100).toFixed(d)}%`
export const inr = (v: number | null | undefined) => (v === null || v === undefined ? '—' : `₹${fmt(v, 1)}`)
export const gb = (v: number | null | undefined) => {
  if (v === null || v === undefined) return '—'
  return Math.abs(v) >= 1024 ? `${fmt(v / 1024, 2)} TB` : `${fmt(v, 1)} GB`
}
export const ms = (v: number | null | undefined, d = 3) => (v === null || v === undefined ? '—' : `${fmt(v, d)} ms`)
export function dur(s: number | null | undefined): string {
  if (s === null || s === undefined) return '—'
  if (s < 1e-3) return `${(s * 1e6).toFixed(0)} µs`
  if (s < 1) return `${(s * 1e3).toFixed(1)} ms`
  if (s < 120) return `${s.toFixed(2)} s`
  return `${(s / 60).toFixed(1)} min`
}
export const delta = (a: number, b: number) => (b - a) / (Math.abs(a) || 1)
export const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x))

// log axes must start at a decade at or below the smallest value, otherwise sub-1 ms bars vanish
const decades = (v: (number | undefined | null)[]) => {
  const ok = v.filter((x): x is number => typeof x === "number" && x > 0)
  if (!ok.length) return [1, 10]
  return [10 ** Math.floor(Math.log10(Math.min(...ok))), 10 ** Math.ceil(Math.log10(Math.max(...ok)) + 1e-9)]
}
export const logDomain = (v: (number | undefined | null)[]): [number, number] => { const [a, b] = decades(v); return [a, b] }
export const logTicks = (v: (number | undefined | null)[]) => { const [a, b] = decades(v); const t: number[] = []; for (let x = a; x <= b * 1.0001; x *= 10) t.push(x); return t }

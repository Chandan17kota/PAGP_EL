// API client. When the local Python API is not reachable the app runs in OFFLINE REPLAY mode and reads the
// bundled experiment package from /data (public/data, copied there by tools/bundle_demo.py).
import type { AnyDoc, BenchmarkFile, Health, IndexEntry } from './types'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function j<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init)
  if (!r.ok) {
    let msg = r.statusText
    try {
      const b = await r.json()
      msg = typeof b.detail === 'string' ? b.detail : b.error ?? JSON.stringify(b.detail ?? b)
    } catch { /* not JSON */ }
    throw new ApiError(r.status, msg)
  }
  return r.json() as Promise<T>
}

export async function getHealth(): Promise<Health | null> {
  try {
    const ctl = new AbortController()
    const t = setTimeout(() => ctl.abort(), 2500)
    const h = await j<Health>('/api/health', { signal: ctl.signal })
    clearTimeout(t)
    return h
  } catch {
    return null
  }
}

export async function listExperiments(online: boolean): Promise<IndexEntry[]> {
  if (online) {
    try {
      return (await j<{ experiments: IndexEntry[] }>('/api/experiments')).experiments
    } catch { /* fall through to bundled */ }
  }
  try {
    const idx = await j<{ experiments: IndexEntry[] }>('/data/index.json')
    return idx.experiments.map(e => ({ ...e, origin: 'bundled' as const })).sort((a, b) => b.created_utc.localeCompare(a.created_utc))
  } catch {
    return []
  }
}

const docCache = new Map<string, AnyDoc>()

export async function loadExperiment(e: IndexEntry, online: boolean): Promise<AnyDoc> {
  const key = `${e.origin}/${e.file}`
  const hit = docCache.get(key)
  if (hit) return hit
  const url = e.origin === 'bundled' && !online ? `/data/${e.file}` : `/api/experiments/${e.origin}/${e.file}`
  let doc: AnyDoc
  try {
    doc = await j<AnyDoc>(url)
  } catch (err) {
    if (e.origin === 'bundled') doc = await j<AnyDoc>(`/data/${e.file}`)
    else throw err
  }
  docCache.set(key, doc)
  return doc
}

export function cacheLocalDoc(file: string, doc: AnyDoc) {
  docCache.set(`local/${file}`, doc)
}

export async function getBenchmarks(online: boolean): Promise<BenchmarkFile[]> {
  if (online) {
    try {
      return (await j<{ benchmarks: BenchmarkFile[] }>('/api/benchmarks')).benchmarks
    } catch { /* fall through */ }
  }
  try {
    return (await j<{ benchmarks: BenchmarkFile[] }>('/data/benchmarks.json')).benchmarks
  } catch {
    return []
  }
}

export interface ScenarioCatalog {
  presets: { key: string; name: string; summary: string; events: Record<string, unknown>[]; overrides: Record<string, unknown> }[]
  event_types: Record<string, { description: string; family: string; params: Record<string, { type: string; required: boolean; default: unknown; range: number[] | null }> }>
  defaults: Record<string, unknown>
}

export async function getScenarios(online: boolean): Promise<ScenarioCatalog | null> {
  try {
    return await j<ScenarioCatalog>(online ? '/api/scenarios' : '/data/scenarios.json')
  } catch {
    try { return await j<ScenarioCatalog>('/data/scenarios.json') } catch { return null }
  }
}

export const api = {
  createJob: (kind: string, args: Record<string, unknown>) =>
    j<{ id: string; status: string }>('/api/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ kind, args }) }),
  listJobs: () => j<{ jobs: JobInfo[] }>('/api/jobs'),
  getJob: (id: string) => j<JobInfo>(`/api/jobs/${id}`),
  cancelJob: (id: string) => j<JobInfo>(`/api/jobs/${id}`, { method: 'DELETE' }),
  createSession: (config: Record<string, unknown>) =>
    j<SessionInit>('/api/sessions', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ config }) }),
  command: async <T = unknown>(sid: string, cmd: string, args: Record<string, unknown> = {}) => {
    const r = await fetch(`/api/sessions/${sid}/command`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ cmd, args }) })
    const b = await r.json()
    if (!b.ok) throw new ApiError(r.status, b.error ?? 'command failed')
    return b.result as T
  },
  closeSession: (sid: string) => fetch(`/api/sessions/${sid}`, { method: 'DELETE' }),
  importDoc: (doc: unknown) =>
    j<{ file: string; id: string }>('/api/experiments/import', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(doc) }),
}

export interface JobInfo {
  id: string; kind: string; status: string; created: number; started?: number; finished?: number
  result: { file: string; id: string; schema: string } | null; error: string | null
  last_event: { type: string; epoch: number; data: Record<string, unknown> } | null; events: number
  config: Record<string, unknown>
}

export interface SessionInit {
  id: string
  tiers: import('./types').Tier[]
  files: import('./types').FilesTable
  initial: { policy: string; metrics: import('./types').Metrics; placement: string }
  config: import('./types').SimConfig
}

/** Subscribe to a job or session event stream (SSE). Returns an unsubscribe function. */
export function subscribe(url: string, onItem: (it: { kind: string; data: Record<string, unknown> }) => void, onEnd?: () => void) {
  const es = new EventSource(url)
  es.onmessage = m => {
    try { onItem(JSON.parse(m.data)) } catch { /* ignore malformed */ }
  }
  es.addEventListener('end', () => { es.close(); onEnd?.() })
  es.onerror = () => { /* EventSource retries automatically; server closes with 'end' */ }
  return () => es.close()
}

export function download(name: string, data: unknown) {
  const blob = new Blob([JSON.stringify(data)], { type: 'application/json' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

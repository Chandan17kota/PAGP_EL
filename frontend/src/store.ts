// Central application state (zustand). One "simulation view" serves both sources:
//   replay  a recorded experiment document (labelled REPLAY with its provenance), or
//   live    an interactive session on the local Python engine (labelled LIVE), whose epoch records are
//           appended as the engine produces them.
// Pages never compute simulation results themselves; they render these records.
import { create } from 'zustand'
import { api, cacheLocalDoc, getHealth, listExperiments, loadExperiment, subscribe } from './lib/api'
import { validateDoc } from './lib/schema'
import type { AnyDoc, AppEvent, ComparisonDoc, EpochRecord, Health, IndexEntry, PoliciesDoc, ScenarioEvent, SimulationDoc } from './lib/types'

export type PageKey = 'mission' | 'twin' | 'parallel' | 'gpu' | 'pareto' | 'performance' | 'adaptive' | 'studio' | 'history' | 'docs'

export interface PendingDecision {
  epoch: number
  pre: EpochRecord['pre']
  incidents: EpochRecord['incidents']
  decided: null | {
    policy: string; front: number[]; choices: Record<string, number | null>; F: number[][]; feasible: boolean[]
    violations: string[][]; gb: number[][]; backend: string | null; wall_s: number
  }
}

interface State {
  online: boolean | null
  health: Health | null
  page: PageKey
  experiments: IndexEntry[]
  sim: SimulationDoc | null
  simEntry: IndexEntry | null
  source: 'replay' | 'live' | null
  comparison: ComparisonDoc | null
  policies: PoliciesDoc | null
  adaptiveDoc: SimulationDoc | null
  cursor: number
  playing: boolean
  speed: number
  selectedTier: number | null
  selectedFile: number | null
  followFile: boolean
  classFilter: boolean[]
  critOnly: boolean
  view: 'iso' | 'flat'
  lite: boolean
  sessionId: string | null
  busy: string | null
  pending: PendingDecision | null
  error: string | null
  toast: string | null
  nightfall: { active: boolean; stage: number }
  // actions
  init: () => Promise<void>
  refreshExperiments: () => Promise<void>
  go: (p: PageKey) => void
  openEntry: (e: IndexEntry) => Promise<AnyDoc | null>
  openFirst: (pred: (e: IndexEntry) => boolean) => Promise<AnyDoc | null>
  importDoc: (doc: unknown, name: string) => Promise<void>
  setCursor: (c: number) => void
  setPlaying: (p: boolean) => void
  set: (p: Partial<State>) => void
  startLive: (config: Record<string, unknown>) => Promise<void>
  stepLive: (optimize?: boolean) => Promise<void>
  planLive: (policy?: string, backend?: string) => Promise<void>
  commitLive: (opts: { index?: number; preference?: string }) => Promise<void>
  injectLive: (events: ScenarioEvent[]) => Promise<void>
  cancelLive: () => Promise<void>
  stopLive: () => Promise<void>
  saveLive: () => Promise<void>
  flash: (msg: string) => void
}

let unsubscribe: (() => void) | null = null

export const useStore = create<State>((set, get) => ({
  online: null,
  health: null,
  page: (location.hash.replace('#/', '') as PageKey) || 'mission',
  experiments: [],
  sim: null,
  simEntry: null,
  source: null,
  comparison: null,
  policies: null,
  adaptiveDoc: null,
  cursor: 0,
  playing: false,
  speed: 1,
  selectedTier: null,
  selectedFile: null,
  followFile: false,
  classFilter: [true, true, true, true, true, true],
  critOnly: false,
  view: 'iso',
  lite: false,
  sessionId: null,
  busy: null,
  pending: null,
  error: null,
  toast: null,
  nightfall: { active: false, stage: 0 },

  init: async () => {
    const health = await getHealth()
    set({ health, online: !!health })
    await get().refreshExperiments()
    const { sim } = get()
    if (!sim) {
      await get().openFirst(e => e.file.startsWith('nightfall-'))
    }
    if (!get().comparison) {
      const ex = get().experiments.find(e => e.schema === 'tiermind-gpu/comparison')
      if (ex) {
        const d = await loadExperiment(ex, !!health).catch(() => null)
        if (d && d.schema === 'tiermind-gpu/comparison') set({ comparison: d })
      }
    }
  },

  refreshExperiments: async () => {
    const experiments = await listExperiments(!!get().online)
    set({ experiments })
  },

  go: p => {
    location.hash = `#/${p}`
    set({ page: p })
  },

  openEntry: async e => {
    try {
      set({ busy: `Loading ${e.name}…` })
      const doc = await loadExperiment(e, !!get().online)
      const errs = validateDoc(doc)
      if (errs.length) throw new Error(`invalid document: ${errs.join('; ')}`)
      if (doc.schema === 'tiermind-gpu/simulation') {
        if (get().sessionId) await get().stopLive()
        set({ sim: doc, simEntry: e, source: 'replay', cursor: Math.min(0, doc.epochs.length - 1), playing: false,
          pending: null, selectedFile: null })
        if (doc.config.backend === 'E5') set({ adaptiveDoc: doc })
      } else if (doc.schema === 'tiermind-gpu/comparison') set({ comparison: doc })
      else set({ policies: doc })
      set({ busy: null })
      return doc
    } catch (err) {
      set({ busy: null, error: String((err as Error).message ?? err) })
      return null
    }
  },

  openFirst: async pred => {
    const e = get().experiments.find(pred)
    return e ? get().openEntry(e) : null
  },

  importDoc: async (doc, name) => {
    const errs = validateDoc(doc)
    if (errs.length) {
      set({ error: `Import rejected: ${errs.join('; ')}` })
      return
    }
    const d = doc as AnyDoc
    const entry: IndexEntry = { file: name, id: d.id, schema: d.schema, name: d.name, created_utc: d.created_utc,
      mode: d.provenance.mode, origin: 'local', backend: (d.config as { backend?: string }).backend ?? null }
    cacheLocalDoc(name, d)
    if (get().online) {
      try { await api.importDoc(d); await get().refreshExperiments() } catch (err) { set({ error: String(err) }) }
    }
    if (!get().experiments.find(x => x.id === d.id)) set({ experiments: [entry, ...get().experiments] })
    await get().openEntry(entry)
    get().flash(`Imported “${d.name}” (validated)`)
  },

  setCursor: c => {
    const sim = get().sim
    if (!sim) return
    set({ cursor: Math.max(-1, Math.min(sim.epochs.length - 1, c)) })
  },
  setPlaying: p => set({ playing: p }),
  set: p => set(p),

  // ---------------------------------------------------------------- live sessions
  startLive: async config => {
    if (!get().online) { set({ error: 'Live simulation needs the local API (python -m tiermind.api.server).' }); return }
    await get().stopLive()
    set({ busy: 'Starting live simulation (building file universe and workload trace)…', error: null })
    try {
      const s = await api.createSession(config)
      const sim: SimulationDoc = {
        schema: 'tiermind-gpu/simulation', schema_version: get().health?.schema_version ?? '1.0', id: `session-${s.id}`,
        name: `${s.config.name} (live)`, created_utc: new Date().toISOString(),
        provenance: { mode: 'live-local', hardware: get().health?.hardware ?? {} }, config: s.config, limitations: [],
        status: 'running', error: null, tiers: s.tiers, files: s.files, initial: s.initial, epochs: [], events: [],
        summary: {}, adaptive: null,
      }
      set({ sim, simEntry: null, source: 'live', sessionId: s.id, cursor: -1, playing: false, pending: null, busy: null })
      unsubscribe?.()
      unsubscribe = subscribe(`/api/sessions/${s.id}/events`, it => {
        if (it.kind !== 'event') return
        const cur = get().sim
        if (!cur || get().sessionId !== s.id) return
        cur.events.push(it.data as unknown as AppEvent)
        set({ sim: { ...cur } })
      })
    } catch (err) {
      set({ busy: null, error: String((err as Error).message ?? err) })
    }
  },

  stepLive: async optimize => {
    const { sessionId, sim } = get()
    if (!sessionId || !sim) return
    if (sim.epochs.length >= sim.config.n_epochs) { set({ playing: false }); return }
    set({ busy: `Simulating day ${sim.epochs.length}…` })
    try {
      const pend = get().pending
      const rec = pend
        ? await api.command<EpochRecord>(sessionId, 'commit', {})
        : await api.command<EpochRecord>(sessionId, 'step', optimize === undefined ? {} : { optimize })
      const cur = get().sim!
      cur.epochs.push(rec)
      if (cur.epochs.length >= cur.config.n_epochs) cur.status = 'completed'
      set({ sim: { ...cur }, cursor: cur.epochs.length - 1, busy: null, pending: null })
    } catch (err) {
      set({ busy: null, playing: false, error: String((err as Error).message ?? err) })
    }
  },

  planLive: async (policy, backend) => {
    const { sessionId } = get()
    if (!sessionId) return
    try {
      if (!get().pending) {
        set({ busy: 'Observing infrastructure state…' })
        const p = await api.command<PendingDecision>(sessionId, 'begin')
        set({ pending: p })
      }
      set({ busy: `Optimising (${policy ?? get().sim?.config.policy}${backend ? ' on ' + backend : ''})…` })
      const p = await api.command<PendingDecision>(sessionId, 'decide', { policy, backend })
      set({ pending: p, busy: null })
    } catch (err) {
      set({ busy: null, error: String((err as Error).message ?? err) })
    }
  },

  commitLive: async ({ index, preference }) => {
    const { sessionId } = get()
    if (!sessionId) return
    set({ busy: 'Applying placement and executing migrations…' })
    try {
      const rec = await api.command<EpochRecord>(sessionId, 'commit', { index, preference })
      const cur = get().sim!
      cur.epochs.push(rec)
      if (cur.epochs.length >= cur.config.n_epochs) cur.status = 'completed'
      set({ sim: { ...cur }, cursor: cur.epochs.length - 1, busy: null, pending: null })
    } catch (err) {
      set({ busy: null, error: String((err as Error).message ?? err) })
    }
  },

  injectLive: async events => {
    const { sessionId, pending } = get()
    if (!sessionId) return
    if (pending) { set({ error: 'Finish the current epoch (apply a decision) before triggering a scenario.' }); return }
    try {
      const r = await api.command<{ injected: ScenarioEvent[] }>(sessionId, 'inject', { events })
      const cur = get().sim!
      cur.config.events = [...cur.config.events, ...r.injected]
      set({ sim: { ...cur } })
      get().flash(`Scenario scheduled from day ${r.injected[0]?.epoch}`)
    } catch (err) {
      set({ error: String((err as Error).message ?? err) })
    }
  },

  cancelLive: async () => {
    const { sessionId } = get()
    if (sessionId) await api.command(sessionId, 'cancel').catch(() => null)
  },

  stopLive: async () => {
    unsubscribe?.()
    unsubscribe = null
    const { sessionId } = get()
    if (sessionId) await api.closeSession(sessionId).catch(() => null)
    set({ sessionId: null, pending: null, playing: false })
  },

  saveLive: async () => {
    const { sessionId } = get()
    if (!sessionId) return
    try {
      const r = await api.command<{ file: string }>(sessionId, 'export', { save: true })
      await get().refreshExperiments()
      get().flash(`Saved to results/experiments/${r.file}`)
    } catch (err) {
      set({ error: String((err as Error).message ?? err) })
    }
  },

  flash: msg => {
    set({ toast: msg })
    setTimeout(() => { if (get().toast === msg) set({ toast: null }) }, 3500)
  },
}))

window.addEventListener('hashchange', () => {
  const p = location.hash.replace('#/', '') as PageKey
  if (p && p !== useStore.getState().page) useStore.setState({ page: p })
})

/** Records up to and including the cursor. cursor = -1 means "after provisioning, before epoch 0". */
export function useEpoch() {
  const sim = useStore(s => s.sim)
  const cursor = useStore(s => s.cursor)
  if (!sim) return { sim: null, rec: null, prevPlacement: '', idx: -1 }
  const idx = Math.min(cursor, sim.epochs.length - 1)
  const rec = idx >= 0 ? sim.epochs[idx] : null
  const prevPlacement = idx > 0 ? sim.epochs[idx - 1].placement : sim.initial.placement
  return { sim, rec, prevPlacement, idx }
}

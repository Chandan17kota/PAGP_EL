// Client-side validation of experiment documents before anything is rendered (mirrors schema.validate).
import type { AnyDoc } from './types'

export const SCHEMA_MAJOR = '1'
export const MODES = ['live-local', 'batch-local', 'colab']
const KINDS = ['tiermind-gpu/simulation', 'tiermind-gpu/comparison', 'tiermind-gpu/policies']
const EVENTS = new Set(['SIMULATION_STARTED', 'EPOCH_STARTED', 'WORKLOAD_UPDATED', 'SCENARIO_TRIGGERED',
  'INFRASTRUCTURE_ALERT', 'OPTIMIZATION_STARTED', 'GENERATION_COMPLETED', 'BACKEND_SELECTED', 'PARETO_FRONT_UPDATED',
  'PLACEMENT_SELECTED', 'MIGRATION_PLANNED', 'MIGRATION_COMPLETED', 'EPOCH_COMPLETED', 'EXPERIMENT_COMPLETED', 'EXPERIMENT_FAILED'])

export function validateDoc(d: unknown): string[] {
  const errs: string[] = []
  if (!d || typeof d !== 'object') return ['not a JSON object']
  const doc = d as Record<string, unknown>
  if (!KINDS.includes(String(doc.schema))) errs.push(`unknown schema ${String(doc.schema)}`)
  if (String(doc.schema_version ?? '').split('.')[0] !== SCHEMA_MAJOR) errs.push(`incompatible schema_version ${String(doc.schema_version)}`)
  for (const k of ['id', 'name', 'created_utc', 'provenance', 'config']) if (!(k in doc)) errs.push(`missing ${k}`)
  const mode = (doc.provenance as { mode?: string } | undefined)?.mode
  if ('provenance' in doc && !MODES.includes(String(mode))) errs.push(`unknown provenance mode ${String(mode)}`)
  if (doc.schema === 'tiermind-gpu/simulation') {
    for (const k of ['tiers', 'files', 'epochs', 'events']) if (!(k in doc)) errs.push(`missing ${k}`)
    const n = (doc.files as { n?: number })?.n
    const epochs = (doc.epochs as { placement?: string; epoch?: number }[]) ?? []
    for (const r of epochs) {
      if (n !== undefined && r.placement?.length !== n) { errs.push(`epoch ${r.epoch}: placement length mismatch`); break }
    }
    let prev = -1
    for (const e of (doc.events as { seq: number; type: string }[]) ?? []) {
      if (!EVENTS.has(e.type)) { errs.push(`unknown event ${e.type}`); break }
      if (e.seq <= prev) { errs.push('event sequence not increasing'); break }
      prev = e.seq
    }
  }
  return errs
}

export function isSim(d: AnyDoc | null | undefined): d is Extract<AnyDoc, { schema: 'tiermind-gpu/simulation' }> {
  return !!d && d.schema === 'tiermind-gpu/simulation'
}

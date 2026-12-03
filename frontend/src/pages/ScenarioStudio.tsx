import { Plus, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Badge, Button, Card, Field, Note, NumInput, Select } from '../components/ui'
import { api, getScenarios, subscribe } from '../lib/api'
import type { ScenarioCatalog } from '../lib/api'
import { BACKEND_LABEL, POLICY_LABEL, PREF_LABEL, TIER_NAMES } from '../lib/format'
import { useStore } from '../store'

const DEFAULT = { name: 'Custom experiment', seed: 7, n_files: 2000, n_epochs: 10, profile: 'cloud', phi: 0.05, mig_frac: 0.05, policy: 'P4', backend: 'E1', preference: 'balanced', pop_size: 60, n_gen: 25, decision_mode: 'every_epoch', decision_every: 1 }

export function ScenarioStudio() {
  const st = useStore()
  const [cat, setCat] = useState<ScenarioCatalog | null>(null)
  const [cfg, setCfg] = useState<Record<string, unknown>>(DEFAULT)
  const [events, setEvents] = useState<Record<string, unknown>[]>([])
  const [keys, setKeys] = useState<string[]>([])
  const [newType, setNewType] = useState('critical_surge')
  const [job, setJob] = useState<{ id: string; status: string; msg: string } | null>(null)
  useEffect(() => { getScenarios(!!st.online).then(setCat) }, [st.online])
  const caps = st.health?.capabilities.backends ?? {}
  const up = (k: string, v: unknown) => setCfg(c => ({ ...c, [k]: v }))
  const applyPreset = (key: string) => {
    const p = cat?.presets.find(x => x.key === key)
    if (!p) return
    setKeys(k => (k.includes(key) ? k : [...k, key]))
    setEvents(e => [...e, ...p.events.map(x => ({ ...x }))])
    if (Object.keys(p.overrides).length) setCfg(c => ({ ...c, ...p.overrides }))
  }
  const addEvent = () => {
    const spec = cat?.event_types[newType]
    if (!spec) return
    const ev: Record<string, unknown> = { type: newType, epoch: 1 }
    for (const [k, s] of Object.entries(spec.params)) ev[k] = s.default ?? (s.type === 'int' ? (k === 'tier' ? 0 : 100) : s.type === 'str' ? 'logs' : 1.0)
    setEvents([...events, ev])
  }
  const full = { ...cfg, events, scenario_keys: keys.length ? keys : ['J'] }
  const runBatch = async () => {
    try {
      const r = await api.createJob('simulation', { config: full })
      setJob({ id: r.id, status: 'queued', msg: '' })
      subscribe(`/api/jobs/${r.id}/events`, it => {
        const d = it.data as { type?: string; epoch?: number; message?: string; file?: string }
        setJob(j => j && ({ ...j, status: it.kind === 'done' ? 'completed' : it.kind === 'error' ? 'failed' : it.kind === 'cancelled' ? 'cancelled' : 'running', msg: it.kind === 'event' ? `${d.type} · day ${d.epoch}` : String(d.message ?? it.kind) }))
        if (it.kind === 'done') st.refreshExperiments().then(() => {
          const e = useStore.getState().experiments.find(x => x.file === d.file)
          if (e) st.openEntry(e).then(() => st.go('mission'))
        })
      })
    } catch (e) { st.set({ error: String((e as Error).message) }) }
  }
  return (
    <div className="space-y-3">
      {!st.online && <Note kind="warn">Offline: scenarios can be composed and inspected, but running them needs the local API (<code>python -m tiermind.api.server</code>). Recorded scenarios A–I are in Experiment History.</Note>}
      <Card title="Scenario presets" sub="Deterministic for a given seed. Combine several; contradictory combinations are rejected by the engine.">
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2 xl:grid-cols-5">
          {cat?.presets.map(p => (
            <button key={p.key} onClick={() => applyPreset(p.key)} className={`rounded-lg border p-2.5 text-left hover:border-cyan-500/50 ${keys.includes(p.key) ? 'border-cyan-500/50 bg-cyan-500/5' : 'border-line'}`}>
              <div className="flex items-center gap-1.5"><Badge kind={p.key === 'NIGHTFALL' ? 'analytical' : 'mute'}>{p.key}</Badge><span className="text-[12.5px] font-semibold">{p.name}</span></div>
              <div className="mt-1 text-[11.5px] leading-snug text-mute">{p.summary}</div>
            </button>
          ))}
        </div>
      </Card>
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-[1fr_420px]">
        <Card title="Event schedule (Scenario J · custom builder)" right={
          <div className="flex gap-1.5">
            <Select value={newType} onChange={setNewType} options={Object.keys(cat?.event_types ?? {}).map(k => ({ value: k, label: k }))} />
            <Button small onClick={addEvent}><Plus size={13} />add</Button>
            <Button small kind="ghost" onClick={() => { setEvents([]); setKeys([]) }}>clear</Button>
          </div>}>
          {events.length === 0 ? <div className="text-[12px] text-mute">No events: scenario A (normal operations with daily popularity drift).</div> : (
            <div className="space-y-2">
              {events.map((ev, i) => {
                const spec = cat?.event_types[String(ev.type)]
                return (
                  <div key={i} className="rounded-lg border border-line p-2.5">
                    <div className="mb-1.5 flex items-center justify-between">
                      <div className="flex items-center gap-2"><Badge kind={spec?.family === 'workload' ? 'analytical' : 'cpu'}>{spec?.family}</Badge><span className="font-mono text-[12px]">{String(ev.type)}</span></div>
                      <button onClick={() => setEvents(events.filter((_, j) => j !== i))} className="text-mute hover:text-rose-300"><Trash2 size={14} /></button>
                    </div>
                    <div className="mb-1.5 text-[11px] text-mute">{spec?.description}</div>
                    <div className="flex flex-wrap gap-2">
                      <Field label="epoch"><NumInput value={Number(ev.epoch)} min={0} onChange={v => setEvents(events.map((e, j) => j === i ? { ...e, epoch: v } : e))} className="w-20" /></Field>
                      {Object.entries(spec?.params ?? {}).map(([k, s]) => (
                        <Field key={k} label={k} hint={s.range ? `range ${s.range.join('–')}` : undefined}>
                          {k === 'tier' ? <Select value={String(ev[k])} onChange={v => setEvents(events.map((e, j) => j === i ? { ...e, [k]: Number(v) } : e))} options={TIER_NAMES.map((t, q) => ({ value: String(q), label: t }))} />
                            : s.type === 'str' ? <Select value={String(ev[k])} onChange={v => setEvents(events.map((e, j) => j === i ? { ...e, [k]: v } : e))} options={['critical', 'active', 'ml_data', 'logs', 'media', 'backups'].map(c => ({ value: c, label: c }))} />
                              : <NumInput value={Number(ev[k])} step={s.type === 'float' ? 0.01 : 1} onChange={v => setEvents(events.map((e, j) => j === i ? { ...e, [k]: v } : e))} className="w-24" />}
                        </Field>
                      ))}
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </Card>
        <Card title="Infrastructure & optimisation">
          <div className="grid grid-cols-2 gap-2.5">
            <Field label="name"><input value={String(cfg.name)} onChange={e => up('name', e.target.value)} className="rounded-lg border border-line bg-panel2 px-2 py-1.5 text-[12.5px]" /></Field>
            <Field label="seed"><NumInput value={Number(cfg.seed)} onChange={v => up('seed', v)} /></Field>
            <Field label="files"><NumInput value={Number(cfg.n_files)} min={10} step={500} onChange={v => up('n_files', v)} /></Field>
            <Field label="epochs (days)"><NumInput value={Number(cfg.n_epochs)} min={1} max={365} onChange={v => up('n_epochs', v)} /></Field>
            <Field label="tier profile"><Select value={String(cfg.profile)} onChange={v => up('profile', v)} options={[{ value: 'cloud', label: 'cloud (INR list prices)' }, { value: 'onprem', label: 'on-prem' }]} /></Field>
            <Field label="budget position φ" hint="0 = cheapest-everything cost, 1 = all-NVMe cost"><NumInput value={Number(cfg.phi)} step={0.01} onChange={v => up('phi', v)} /></Field>
            <Field label="migration budget (share of volume)"><NumInput value={Number(cfg.mig_frac)} step={0.005} onChange={v => up('mig_frac', v)} /></Field>
            <Field label="policy"><Select value={String(cfg.policy)} onChange={v => up('policy', v)} options={Object.entries(POLICY_LABEL).map(([k, l]) => ({ value: k, label: l }))} /></Field>
            <Field label="backend (P4)"><Select value={String(cfg.backend)} onChange={v => up('backend', v)} options={['E0', 'E1', 'E2', 'E3', 'E4', 'E5'].map(b => ({ value: b, label: BACKEND_LABEL[b] + (b !== 'E5' && st.online && !caps[b]?.available ? ' (unavailable)' : ''), disabled: b !== 'E5' && st.online === true && !caps[b]?.available }))} /></Field>
            <Field label="preference"><Select value={String(cfg.preference)} onChange={v => up('preference', v)} options={Object.entries(PREF_LABEL).map(([k, l]) => ({ value: k, label: l }))} /></Field>
            <Field label="population"><NumInput value={Number(cfg.pop_size)} step={2} onChange={v => up('pop_size', v)} /></Field>
            <Field label="generations"><NumInput value={Number(cfg.n_gen)} onChange={v => up('n_gen', v)} /></Field>
            <Field label="decision mode"><Select value={String(cfg.decision_mode)} onChange={v => up('decision_mode', v)} options={['every_epoch', 'every_k', 'on_incident', 'manual'].map(m => ({ value: m, label: m }))} /></Field>
            <Field label="every k epochs"><NumInput value={Number(cfg.decision_every)} min={1} onChange={v => up('decision_every', v)} /></Field>
          </div>
          <div className="mt-3 flex flex-wrap gap-2">
            <Button kind="primary" disabled={!st.online} onClick={() => { st.startLive(full); st.go('mission') }}>Start live session</Button>
            <Button disabled={!st.online || job?.status === 'running'} onClick={runBatch}>Run as batch experiment</Button>
            {job && (job.status === 'running' || job.status === 'queued') && <Button kind="danger" small onClick={() => api.cancelJob(job.id)}>Cancel</Button>}
          </div>
          {job && <div className="mt-2 font-mono text-[11px] text-mute">[{job.status}] {job.msg}</div>}
          <div className="mt-2 text-[11px] text-mute">Validation happens in the engine: unknown parameters, out-of-range values, events past the last epoch and contradictory set-events are rejected with a message.</div>
        </Card>
      </div>
    </div>
  )
}

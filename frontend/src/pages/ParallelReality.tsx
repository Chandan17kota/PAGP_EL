import { Cpu, Pause, Play, RotateCcw, Zap } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Bar as RBar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Badge, Button, Card, Empty, Field, ModeBadge, Note, NumInput, Select, Tabs, chartTooltip } from '../components/ui'
import { api, subscribe } from '../lib/api'
import { BACKEND_COLORS, BACKEND_LABEL, dur, fmt, logDomain, logTicks, pct } from '../lib/format'
import type { ComparisonDoc, EqualWorkRow, TimedRun } from '../lib/types'
import { useStore } from '../store'

type Mode = 'work' | 'time' | 'deadline'

function stateAt(run: TimedRun | undefined, t: number) {
  if (!run) return null
  const h = run.history.filter(x => x.t <= t)
  const last = h[h.length - 1]
  return { gens: last?.gen ?? 0, evals: last?.n_evals ?? 0, hv: last?.hv ?? null, feasible: last?.n_feasible ?? 0, target: run.time_to_target_s !== null && run.time_to_target_s <= t }
}

function Reality({ side, backend, doc, mode, row, run, t, deadline }: {
  side: 'A' | 'B'; backend: string; doc: ComparisonDoc; mode: Mode; row?: EqualWorkRow; run?: TimedRun; t: number; deadline: number
}) {
  const health = useStore(s => s.health)
  const hw = doc.provenance.hardware
  const gpu = backend === 'E3' || backend === 'E4'
  const s = stateAt(run, mode === 'deadline' ? deadline : t)
  const unavailable = row && row.status !== 'ok'
  const noOmp = backend === 'E2' && hw.openmp_enabled === false
  return (
    <div className={`rounded-xl border p-4 ${gpu ? 'border-lime-500/30 bg-lime-500/[0.03]' : 'border-indigo-400/30 bg-indigo-500/[0.03]'}`}>
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="rounded-md bg-panel2 px-1.5 py-0.5 text-[11px] font-bold text-mute">REALITY {side}</span>
          {gpu ? <Zap size={16} className="text-gpu" /> : <Cpu size={16} className="text-cpu" />}
          <span className="text-[14px] font-semibold" style={{ color: BACKEND_COLORS[backend] }}>{BACKEND_LABEL[backend]}</span>
        </div>
        <div className="flex gap-1">
          {noOmp && <Badge kind="warn" title="This build has no OpenMP runtime">sequential build</Badge>}
          <Badge kind={gpu ? 'gpu' : 'cpu'}>{gpu ? (hw.gpu?.name ?? 'GPU') : (hw.cpu_model?.slice(0, 22) ?? 'CPU')}</Badge>
        </div>
      </div>
      {unavailable ? (
        <div className="mt-4"><Note kind="warn">Not measured in this recording: {row?.reason ?? row?.status}. {gpu && !health?.hardware.cuda_available ? 'Run the Colab notebook to record validated GPU results.' : ''}</Note></div>
      ) : mode === 'work' ? (
        <div className="mt-3 grid grid-cols-2 gap-3 text-[12px]">
          <div><div className="text-mute">median / population</div><div className="num text-2xl font-semibold">{fmt(row?.median_ms, 3)} ms</div><div className="num text-[11px] text-mute">IQR {fmt(row?.q1_ms, 3)}–{fmt(row?.q3_ms, 3)} · {row?.reps} reps</div></div>
          <div><div className="text-mute">throughput</div><div className="num text-2xl font-semibold">{fmt((row?.elem_per_s ?? 0) / 1e6, 1)}</div><div className="text-[11px] text-mute">M file-candidate pairs / s</div></div>
          <div><div className="text-mute">speedup vs E1</div><div className="num text-lg">{row?.speedup_vs_E1 ? `${fmt(row.speedup_vs_E1, 2)}×` : '—'}</div></div>
          <div><div className="text-mute">agreement vs {row?.reference}</div>
            <div className="num text-[11.5px]">max rel err {fmt(row?.agreement?.max_rel_err, 2)}<br />integers {row?.agreement?.integer_exact ? 'exact' : 'DIFFER'} · feasibility {row?.agreement?.feasibility_identical ? 'identical' : 'DIFFERS'}</div></div>
          {row?.kernel_ms !== undefined && <div className="col-span-2 num text-[11px] text-mute">H2D {fmt(row.h2d_ms, 3)} · kernel {fmt(row.kernel_ms, 3)} · D2H {fmt(row.d2h_ms, 3)} ms (CUDA events)</div>}
        </div>
      ) : (
        <div className="mt-3 grid grid-cols-4 gap-2 text-[12px]">
          <div><div className="text-mute">generations</div><div className="num text-2xl font-semibold">{s?.gens ?? 0}</div></div>
          <div><div className="text-mute">evaluations</div><div className="num text-2xl font-semibold">{(s?.evals ?? 0).toLocaleString()}</div></div>
          <div><div className="text-mute">hypervolume</div><div className="num text-lg">{fmt(s?.hv, 4)}</div></div>
          <div><div className="text-mute">{mode === 'deadline' ? 'target met?' : 'feasible'}</div><div className="num text-lg">{mode === 'deadline' ? (s?.target ? <span className="text-emerald-300">yes</span> : <span className="text-rose-300">no</span>) : s?.feasible}</div></div>
          <div className="col-span-4 mt-1 h-1.5 overflow-hidden rounded-full bg-[#0a1120]">
            <div className="h-full transition-all" style={{ width: `${Math.min(100, ((mode === 'deadline' ? deadline : t) / (run?.wall_s || 1)) * 100)}%`, background: BACKEND_COLORS[backend] }} />
          </div>
        </div>
      )}
    </div>
  )
}

export function ParallelReality() {
  const st = useStore()
  const doc = st.comparison
  const [mode, setMode] = useState<Mode>('work')
  const [ni, setNi] = useState(0)
  const [a, setA] = useState('E0')
  const [b, setB] = useState('E1')
  const [rep, setRep] = useState(0)
  const [t, setT] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [deadline, setDeadline] = useState(1)
  const raf = useRef(0)
  const timed = doc?.timed[Math.min(ni, (doc?.timed.length ?? 1) - 1)]
  const ew = doc?.equal_work[Math.min(ni, (doc?.equal_work.length ?? 1) - 1)]
  const runA = timed?.runs.find(r => r.backend === a && r.repeat === rep)
  const runB = timed?.runs.find(r => r.backend === b && r.repeat === rep)
  const budget = timed?.budget_s ?? 1

  useEffect(() => { setT(0); setPlaying(false) }, [doc, ni, rep, a, b])
  useEffect(() => { if (timed) setDeadline(Math.min(budget, timed.deadlines[1] ?? budget / 4)) }, [timed, budget])
  useEffect(() => {
    if (!playing) return
    let last = performance.now()
    const tick = (now: number) => {
      const dt = (now - last) / 1000
      last = now
      setT(x => {
        const nx = x + dt // real time: the SAME clock drives both realities (recorded timestamps)
        if (nx >= budget) { setPlaying(false); return budget }
        return nx
      })
      raf.current = requestAnimationFrame(tick)
    }
    raf.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf.current)
  }, [playing, budget])

  const comparisons = st.experiments.filter(e => e.schema === 'tiermind-gpu/comparison')
  const curve = useMemo(() => {
    if (!timed) return []
    const grid = Array.from({ length: 60 }, (_, i) => ((i + 1) / 60) * budget)
    return grid.map(d => {
      const row: Record<string, number> = { d }
      for (const k of doc!.backends) {
        const rs = timed.runs.filter(r => r.backend === k)
        if (!rs.length) continue
        row[k] = rs.filter(r => r.time_to_target_s !== null && r.time_to_target_s <= d).length / rs.length
      }
      return row
    })
  }, [timed, doc, budget])
  const hvSeries = useMemo(() => {
    const pts: Record<string, number | null>[] = []
    for (const [k, r] of [['A', runA], ['B', runB]] as const) for (const h of r?.history ?? []) pts.push({ t: h.t, [k]: h.hv ?? null })
    return pts.sort((x, y) => (x.t as number) - (y.t as number))
  }, [runA, runB])

  if (!doc) {
    return <Empty title="No comparison recorded yet">Run <code>python -m tiermind.experiments.run compare</code>, the demo pack, or start one below with the API online.</Empty>
  }
  const rowOf = (k: string) => ew?.rows.find(r => r.backend === k)
  const backends = doc.backends
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        <Select value={doc.id} onChange={id => { const e = comparisons.find(x => x.id === id); if (e) st.openEntry(e) }}
          options={comparisons.map(e => ({ value: e.id, label: e.name }))} />
        <ModeBadge mode={doc.provenance.mode} />
        <Tabs value={mode} onChange={setMode} tabs={[{ value: 'work', label: '1 · Equal work' }, { value: 'time', label: '2 · Equal wall-clock' }, { value: 'deadline', label: '3 · Deadline race' }]} />
        <Select value={String(ni)} onChange={v => setNi(Number(v))} options={(mode === 'work' ? doc.equal_work : doc.timed).map((x, i) => ({ value: String(i), label: `N = ${x.N.toLocaleString()} files · P = ${x.P}` }))} />
        <span className="text-[12px] text-mute">A</span><Select value={a} onChange={setA} options={backends.map(k => ({ value: k, label: BACKEND_LABEL[k] }))} />
        <span className="text-[12px] text-mute">B</span><Select value={b} onChange={setB} options={backends.map(k => ({ value: k, label: BACKEND_LABEL[k] }))} />
      </div>
      <Note>
        {mode === 'work' && 'Both evaluators receive the identical candidate matrix (seeded NSGA-II population of a real epoch). Isolates computational acceleration: results must agree, only time differs.'}
        {mode === 'time' && `Both optimisers get the same ${budget} s budget, same problem, same initial population and seed. The recorded per-generation timestamps of two SEQUENTIAL runs are replayed on one shared real-time clock — neither side is slowed or sped up.`}
        {mode === 'deadline' && 'A placement decision is "ready" when the feasible front reaches the target hypervolume (95 % of the best any backend reached in that repeat). Move the deadline to see which backend makes it — computed from recorded generation timestamps.'}
      </Note>
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <Reality side="A" backend={a} doc={doc} mode={mode} row={rowOf(a)} run={runA} t={t} deadline={deadline} />
        <Reality side="B" backend={b} doc={doc} mode={mode} row={rowOf(b)} run={runB} t={t} deadline={deadline} />
      </div>

      {mode === 'work' && ew && (
        <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
          <Card title={`Evaluator time per population (N = ${ew.N.toLocaleString()}, P = ${ew.P})`} sub="median of repeated measurements; unavailable backends are listed, never estimated">
            <div style={{ height: 230 }}>
              <ResponsiveContainer>
                <BarChart data={ew.rows.filter(r => r.status === 'ok').map(r => ({ k: r.backend, ms: r.median_ms }))}>
                  <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="k" /><YAxis width={50} scale="log" domain={logDomain(ew.rows.filter(r => r.status === 'ok').map(r => r.median_ms))} ticks={logTicks(ew.rows.filter(r => r.status === 'ok').map(r => r.median_ms))} tickFormatter={v => fmt(Number(v), 3)} allowDataOverflow />
                  <Tooltip {...chartTooltip} formatter={(v) => `${fmt(Number(v), 3)} ms`} />
                  <RBar dataKey="ms" isAnimationActive={false}>{ew.rows.filter(r => r.status === 'ok').map(r => <Cell key={r.backend} fill={BACKEND_COLORS[r.backend]} />)}</RBar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div className="mt-1 flex flex-wrap gap-1.5">{ew.rows.filter(r => r.status !== 'ok').map(r => <Badge key={r.backend} kind="mute" title={r.reason}>{r.backend}: {r.status}</Badge>)}</div>
          </Card>
          <Card title={`Full optimiser, equal generations (${ew.n_gen} generations, same seed and initial population)`}>
            <table className="num w-full text-[12px]">
              <thead className="text-mute"><tr><th className="text-left">backend</th><th className="text-right">wall</th><th className="text-right">evaluate</th><th className="text-right">repair</th><th className="text-right">other</th><th className="text-right">same final pop.</th></tr></thead>
              <tbody>
                {ew.optimizer_equal_generations.map(o => {
                  const ev = o.profile.evaluate?.seconds ?? 0, rp = o.profile.repair?.seconds ?? 0
                  return (
                    <tr key={o.backend} className="border-t border-line/40">
                      <td className="py-1" style={{ color: BACKEND_COLORS[o.backend] }}>{o.backend}</td>
                      <td className="text-right">{dur(o.wall_s)}</td><td className="text-right">{pct(ev / o.wall_s)}</td><td className="text-right">{pct(rp / o.wall_s)}</td><td className="text-right">{pct(1 - (ev + rp) / o.wall_s)}</td>
                      <td className="text-right">{o.final_population_identical_to_first === null ? 'ref' : o.final_population_identical_to_first ? 'yes' : 'no'}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
            <div className="mt-2 text-[11px] text-mute">Faster evaluation shrinks only the "evaluate" share: the end-to-end gain is bounded by Amdahl's law (see Performance Laboratory).</div>
          </Card>
        </div>
      )}

      {mode !== 'work' && timed && (
        <>
          <div className="flex flex-wrap items-center gap-3 rounded-xl border border-line bg-panel px-3 py-2">
            <span className="text-[12px] text-mute">Repeat (seed)</span>
            <Select value={String(rep)} onChange={v => setRep(Number(v))} options={Array.from({ length: timed.repeats }, (_, i) => ({ value: String(i), label: `#${i} · seed ${timed.runs.find(r => r.repeat === i)?.seed}` }))} />
            {mode === 'time' ? (
              <>
                <Button kind="primary" small onClick={() => { if (t >= budget) setT(0); setPlaying(!playing) }}>{playing ? <Pause size={13} /> : <Play size={13} />}{playing ? 'Pause' : 'Replay in real time'}</Button>
                <Button small kind="ghost" onClick={() => { setT(0); setPlaying(false) }}><RotateCcw size={13} /></Button>
                <input type="range" min={0} max={budget} step={0.01} value={t} onChange={e => { setPlaying(false); setT(Number(e.target.value)) }} className="flex-1" />
                <span className="num w-24 text-[12px]">t = {t.toFixed(2)} s</span>
              </>
            ) : (
              <>
                <span className="text-[12px] text-mute">Deadline</span>
                <input type="range" min={0.05} max={budget} step={0.05} value={deadline} onChange={e => setDeadline(Number(e.target.value))} className="flex-1" />
                <span className="num w-24 text-[12px]">{deadline.toFixed(2)} s</span>
              </>
            )}
          </div>
          <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
            <Card title={mode === 'time' ? 'Hypervolume over wall-clock time (this repeat)' : 'Deadline success rate across repeats'}>
              <div style={{ height: 240 }}>
                <ResponsiveContainer>
                  {mode === 'time' ? (
                    <LineChart data={hvSeries}>
                      <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="t" type="number" domain={[0, budget]} tickFormatter={v => `${fmt(v, 1)}s`} /><YAxis width={50} domain={['auto', 'auto']} />
                      <Tooltip {...chartTooltip} /><Legend wrapperStyle={{ fontSize: 11 }} />
                      <Line dataKey="A" name={`A · ${a}`} stroke={BACKEND_COLORS[a]} dot={false} connectNulls isAnimationActive={false} />
                      <Line dataKey="B" name={`B · ${b}`} stroke={BACKEND_COLORS[b]} strokeDasharray="5 3" dot={false} connectNulls isAnimationActive={false} />
                    </LineChart>
                  ) : (
                    <LineChart data={curve}>
                      <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="d" type="number" domain={[0, budget]} tickFormatter={v => `${fmt(v, 1)}s`} /><YAxis width={40} domain={[0, 1]} tickFormatter={v => pct(v)} />
                      <Tooltip {...chartTooltip} formatter={(v) => pct(Number(v))} /><Legend wrapperStyle={{ fontSize: 11 }} />
                      {backends.filter(k => timed.runs.some(r => r.backend === k)).map(k => <Line key={k} dataKey={k} stroke={BACKEND_COLORS[k]} dot={false} isAnimationActive={false} type="stepAfter" />)}
                    </LineChart>
                  )}
                </ResponsiveContainer>
              </div>
            </Card>
            <Card title={`Summary over ${timed.repeats} repeats (budget ${budget} s)`}>
              <table className="num w-full text-[12px]">
                <thead className="text-mute"><tr><th className="text-left">backend</th><th className="text-right">median gens</th><th className="text-right">median evals</th><th className="text-right">median final HV</th><th className="text-right">success @ {deadline.toFixed(2)} s</th></tr></thead>
                <tbody>
                  {Object.entries(timed.summary).map(([k, s]) => {
                    const rs = timed.runs.filter(r => r.backend === k)
                    const sr = rs.filter(r => r.time_to_target_s !== null && r.time_to_target_s <= deadline).length / (rs.length || 1)
                    return (
                      <tr key={k} className="border-t border-line/40">
                        <td className="py-1" style={{ color: BACKEND_COLORS[k] }}>{BACKEND_LABEL[k]}</td>
                        <td className="text-right">{fmt(s.median_generations, 0)}</td><td className="text-right">{fmt(s.median_evaluations, 0)}</td>
                        <td className="text-right">{fmt(s.median_final_hv, 4)}</td><td className="text-right">{pct(sr)}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
              {timed.unavailable.length > 0 && <div className="mt-2 flex flex-wrap gap-1">{timed.unavailable.map(u => <Badge key={u.backend} kind="mute" title={u.reason}>{u.backend} not run: unavailable</Badge>)}</div>}
              <div className="mt-2 text-[11px] text-mute">{timed.policy} More evaluations do not guarantee a better front; compare the HV columns, not only the counts.</div>
            </Card>
          </div>
        </>
      )}
      <LiveComparison />
    </div>
  )
}

function LiveComparison() {
  const st = useStore()
  const caps = st.health?.capabilities.backends ?? {}
  const [bks, setBks] = useState<string[]>(['E0', 'E1', 'E2'])
  const [n, setN] = useState(5000)
  const [p, setP] = useState(100)
  const [budget, setBudget] = useState(3)
  const [repeats, setRepeats] = useState(3)
  const [job, setJob] = useState<{ id: string; status: string; log: string[] } | null>(null)
  const start = async () => {
    try {
      const r = await api.createJob('compare', { backends: bks, N: [n], P: p, budget_s: budget, repeats, name: `Parallel Reality (live) N=${n}` })
      setJob({ id: r.id, status: 'queued', log: [] })
      subscribe(`/api/jobs/${r.id}/events`, it => {
        setJob(j => j && ({ ...j, status: it.kind === 'done' ? 'completed' : it.kind === 'error' ? 'failed' : it.kind === 'cancelled' ? 'cancelled' : 'running', log: [...j.log, String(it.data.message ?? it.kind)].slice(-8) }))
        if (it.kind === 'done') {
          st.refreshExperiments().then(() => {
            const e = useStore.getState().experiments.find(x => x.file === it.data.file)
            if (e) st.openEntry(e)
          })
        }
      })
    } catch (e) { st.set({ error: String((e as Error).message) }) }
  }
  return (
    <Card title="Run a new comparison on this machine" sub="Executed sequentially in a worker process; the document records hardware, build and any concurrent computation." right={!st.online && <Badge kind="mute">needs API</Badge>}>
      <div className="flex flex-wrap items-end gap-3">
        <div className="flex flex-wrap gap-2">
          {['E0', 'E1', 'E2', 'E3', 'E4'].map(k => (
            <label key={k} className={`flex items-center gap-1 text-[12px] ${caps[k]?.available ? '' : 'opacity-40'}`} title={caps[k]?.note ?? ''}>
              <input type="checkbox" disabled={!caps[k]?.available} checked={bks.includes(k)} onChange={e => setBks(e.target.checked ? [...bks, k] : bks.filter(x => x !== k))} />{BACKEND_LABEL[k]}
            </label>
          ))}
        </div>
        <Field label="files N"><NumInput value={n} onChange={setN} min={100} step={1000} className="w-28" /></Field>
        <Field label="population P"><NumInput value={p} onChange={setP} min={10} step={10} className="w-24" /></Field>
        <Field label="budget s"><NumInput value={budget} onChange={setBudget} min={0.5} step={0.5} className="w-20" /></Field>
        <Field label="repeats"><NumInput value={repeats} onChange={setRepeats} min={1} max={10} className="w-20" /></Field>
        <Button kind="primary" disabled={!st.online || bks.length < 1 || (job?.status === 'running' || job?.status === 'queued')} onClick={start}>Run comparison</Button>
        {job && (job.status === 'running' || job.status === 'queued') && <Button kind="danger" small onClick={() => api.cancelJob(job.id)}>Cancel</Button>}
      </div>
      {job && <div className="mt-2 font-mono text-[11px] text-mute">[{job.status}] {job.log.join(' · ')}</div>}
    </Card>
  )
}

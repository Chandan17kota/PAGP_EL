import { useEffect, useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Badge, Card, Empty, Field, Note, Select, Stat, chartTooltip } from '../components/ui'
import { getBenchmarks } from '../lib/api'
import { BACKEND_COLORS, BACKEND_LABEL, dur, fmt, logDomain, logTicks, pct } from '../lib/format'
import type { BenchmarkFile } from '../lib/types'
import { useStore } from '../store'

type Row = Record<string, unknown> & { exp?: string; backend?: string; N?: number; P?: number; median_ms?: number; status?: string }
const COMPONENTS = ['evaluate', 'repair', 'framework_other', 'seeding', 'crossover', 'mutation', 'survival', 'selection', 'encode', 'derive', 'setup_tables_plan']
const COMP_COLORS: Record<string, string> = { evaluate: '#22d3ee', repair: '#f59e0b', framework_other: '#64748b', seeding: '#a78bfa', crossover: '#34d399', mutation: '#10b981', survival: '#f472b6', selection: '#fb7185', encode: '#94a3b8', derive: '#cbd5e1', setup_tables_plan: '#e2e8f0' }

export function Performance() {
  const online = useStore(s => s.online)
  const sim = useStore(s => s.sim)
  const [files, setFiles] = useState<BenchmarkFile[]>([])
  const [fi, setFi] = useState(0)
  const [P, setP] = useState<number | null>(null)
  useEffect(() => { getBenchmarks(!!online).then(setFiles) }, [online])
  const evals = files.filter(f => f.kind === 'evaluators')
  const profiles = files.filter(f => f.kind === 'profile')
  const cur = evals[Math.min(fi, evals.length - 1)]
  const rows = useMemo(() => (cur?.rows ?? []) as Row[], [cur])
  const Ps = [...new Set(rows.filter(r => r.exp === 'scaling').map(r => r.P as number))]
  const pSel = P ?? Ps[0]
  const scaling = useMemo(() => {
    const ok = rows.filter(r => r.exp === 'scaling' && r.status === 'ok' && r.P === pSel)
    const Ns = [...new Set(ok.map(r => r.N as number))].sort((a, b) => a - b)
    return Ns.map(N => {
      const o: Record<string, number> = { N }
      for (const r of ok.filter(r => r.N === N)) o[r.backend as string] = r.median_ms as number
      const e1 = o.E1
      for (const k of ['E0', 'E2', 'E3', 'E4']) if (o[k] && e1) o[`s_${k}`] = e1 / o[k]
      return o
    })
  }, [rows, pSel])
  const bks = ['E0', 'E1', 'E2', 'E3', 'E4'].filter(k => scaling.some(s => s[k] !== undefined))
  const speedVals = scaling.flatMap(s => ['E0', 'E2', 'E3', 'E4'].map(k => Number(s[`s_${k}`])).filter(v => Number.isFinite(v) && v > 0))
  const skipped = rows.filter(r => r.status && r.status !== 'ok')
  const threads = rows.filter(r => r.exp === 'threads' && r.status === 'ok')
  const ablation = rows.filter(r => r.exp === 'ablation' && r.status === 'ok')
  const blocks = rows.filter(r => r.exp === 'blocks' && r.status === 'ok')
  const omp = Boolean(cur?.meta.cpu_lib?.openmp)

  // NSGA-II component profiles: recorded profile files + the loaded simulation's optimiser runs
  const profRows = useMemo(() => {
    const out: { label: string; wall: number; parts: Record<string, number> }[] = []
    for (const f of profiles) for (const r of f.rows as { n: number; pop: number; wall_s: number; profile: Record<string, { seconds: number }> }[]) {
      out.push({ label: `N=${r.n.toLocaleString()} · ${String(f.meta.backend ?? 'E0')} · ${f.file.split('/')[0]}`, wall: r.wall_s, parts: Object.fromEntries(Object.entries(r.profile).map(([k, v]) => [k, v.seconds])) })
    }
    if (sim) {
      const opts = sim.epochs.map(e => e.optimization).filter(o => o?.profile && o.optimizer_wall_s)
      if (opts.length) {
        const agg: Record<string, number> = {}
        let wall = 0
        for (const o of opts) { wall += o!.optimizer_wall_s!; for (const [k, v] of Object.entries(o!.profile!)) agg[k] = (agg[k] ?? 0) + v.seconds }
        out.push({ label: `N=${sim.epochs[0].active_files.toLocaleString()} · ${opts[0]!.backend} · ${sim.name} (${opts.length} epochs)`, wall, parts: agg })
      }
    }
    return out
  }, [profiles, sim])
  const [pi, setPi] = useState(0)
  const prof = profRows[Math.min(pi, profRows.length - 1)]
  const fe = prof ? (prof.parts.evaluate ?? 0) / prof.wall : 0.35
  const fr = prof ? (prof.parts.repair ?? 0) / prof.wall : 0.25
  const [se, setSe] = useState(10)
  const [sr, setSr] = useState(1)
  const amdahl = (a: number, b: number) => 1 / (1 - fe - fr + fe / a + fr / b)
  const curve = [1, 2, 4, 8, 16, 32, 64, 128, 256, 1000].map(s => ({ s, eval_only: amdahl(s, 1), both: amdahl(s, s), limit: 1 / (1 - fe) }))

  if (!files.length && !sim) return <Empty title="No benchmark results found">Run <code>python -m benchmarks.bench_evaluators</code> or the Colab notebook; results/*.json are picked up automatically.</Empty>
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-end gap-3">
        <Field label="evaluator benchmark file">
          <Select value={String(fi)} onChange={v => setFi(Number(v))} options={evals.map((f, i) => ({ value: String(i), label: `${f.file} · ${String(f.meta.suite ?? '')} · ${f.meta.gpu?.available ? f.meta.gpu.name : 'CPU only'}` }))} />
        </Field>
        {Ps.length > 1 && <Field label="population P"><Select value={String(pSel)} onChange={v => setP(Number(v))} options={Ps.map(p => ({ value: String(p), label: String(p) }))} /></Field>}
        <Badge kind="replay">measured · recorded</Badge>
        {cur && !omp && <Badge kind="warn" title="E2 rows come from a build without OpenMP">E2 = sequential build (no OpenMP)</Badge>}
      </div>
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-[1fr_1fr_320px]">
        <Card title={`Evaluator scalability (P = ${pSel ?? '—'})`} sub="median ms per population evaluation, log scales · isolated evaluator, NOT full NSGA-II">
          <div style={{ height: 260 }}>
            <ResponsiveContainer>
              <LineChart data={scaling}>
                <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="N" scale="log" type="number" domain={['auto', 'auto']} tickFormatter={v => v >= 1e6 ? `${v / 1e6}M` : v >= 1e3 ? `${v / 1e3}k` : v} />
                <YAxis scale="log" domain={['auto', 'auto']} width={50} allowDataOverflow /><Tooltip {...chartTooltip} formatter={(v) => `${fmt(Number(v), 3)} ms`} /><Legend wrapperStyle={{ fontSize: 11 }} />
                {bks.map(k => <Line key={k} dataKey={k} name={BACKEND_LABEL[k]} stroke={BACKEND_COLORS[k]} strokeWidth={2} isAnimationActive={false} />)}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title="Speedup vs sequential C++ (E1)" sub="E1 / backend, same candidate matrix, results verified against the reference before timing">
          <div style={{ height: 260 }}>
            <ResponsiveContainer>
              <BarChart data={scaling}>
                <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="N" tickFormatter={v => v.toLocaleString()} /><YAxis width={44} scale="log" domain={logDomain(speedVals)} ticks={logTicks(speedVals)} tickFormatter={v => `${fmt(Number(v), 3)}×`} allowDataOverflow /><Tooltip {...chartTooltip} formatter={(v) => `${fmt(Number(v), 2)}×`} /><Legend wrapperStyle={{ fontSize: 11 }} />
                {['E0', 'E2', 'E3', 'E4'].filter(k => bks.includes(k)).map(k => <Bar key={k} dataKey={`s_${k}`} name={BACKEND_LABEL[k]} fill={BACKEND_COLORS[k]} isAnimationActive={false} />)}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title="Experimental integrity">
          {cur ? (
            <div className="text-[12px]">
              <Stat label="platform" value={<span className="text-[11px]">{String(cur.meta.platform ?? '').slice(0, 28)}</span>} />
              <Stat label="CPU" value={<span className="text-[11px]">{String(cur.meta.cpu_model ?? '').slice(0, 28)}</span>} />
              <Stat label="cores" value={String(cur.meta.cpu_count ?? '—')} />
              <Stat label="compiler" value={<span className="text-[11px]">{cur.meta.cpu_lib?.compiler ?? '—'}</span>} />
              <Stat label="OpenMP" value={omp ? `yes · ${cur.meta.cpu_lib?.max_threads} threads` : 'NOT enabled'} tone={omp ? '#34d399' : '#fbbf24'} />
              <Stat label="GPU" value={cur.meta.gpu?.available ? `${cur.meta.gpu.name} (cc ${cur.meta.gpu.cc})` : 'none'} />
              <Stat label="nvcc" value={<span className="text-[11px]">{String(cur.meta.nvcc ?? '—').slice(0, 30)}</span>} />
              <Stat label="suite / reps" value={`${String(cur.meta.suite ?? '—')} / ${String((rows.find(r => r.reps) as Row | undefined)?.reps ?? '—')}`} />
              <Stat label="recorded" value={String(cur.meta.time_utc ?? '—')} />
              <Stat label="correctness" value="every row checked vs E0/E1 before timing" tone="#34d399" />
              {skipped.length > 0 && <div className="mt-2 space-y-0.5">{skipped.slice(0, 6).map((r, i) => <div key={i} className="text-[11px] text-mute">{String(r.exp)} {String(r.backend ?? r.stage ?? '')} N={String(r.N ?? '')}: {String(r.status)}</div>)}</div>}
            </div>
          ) : <div className="text-[12px] text-mute">No evaluator benchmark recorded.</div>}
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-3 xl:grid-cols-3">
        <Card title="OpenMP thread scaling" sub="speedup vs E1 by thread count, strategy and schedule">
          {threads.length && omp ? (
            <div style={{ height: 220 }}>
              <ResponsiveContainer>
                <LineChart data={[...new Set(threads.map(r => r.threads as number))].sort((a, b) => a - b).map(t => {
                  const o: Record<string, number> = { t }
                  for (const r of threads.filter(r => r.threads === t)) o[`${String(r.strategy)}/${String(r.schedule)}`] = r.speedup_vs_E1 as number
                  return o
                })}>
                  <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="t" /><YAxis width={36} /><Tooltip {...chartTooltip} /><Legend wrapperStyle={{ fontSize: 10.5 }} />
                  {['population/static', 'population/dynamic', 'file/static', 'file/dynamic'].map((k, i) => <Line key={k} dataKey={k} stroke={['#8b8cf6', '#c084fc', '#22d3ee', '#34d399'][i]} isAnimationActive={false} />)}
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : <Note kind="warn">{omp ? 'No thread-scaling rows in this file.' : 'This benchmark comes from a build without OpenMP, so no multicore speedup is reported. The Colab/Linux build (g++ -fopenmp) records this experiment.'}</Note>}
        </Card>
        <Card title="CUDA optimisation ablation (S0 → S7)" sub="each stage adds one optimisation; same matrix, verified">
          {ablation.length ? (
            <div style={{ height: 220 }}>
              <ResponsiveContainer>
                <BarChart data={ablation.map(r => ({ s: String(r.stage).split(' ')[0], total: r.median_ms, kernel: r.kernel_ms, h2d: r.h2d_ms }))}>
                  <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="s" /><YAxis width={40} /><Tooltip {...chartTooltip} formatter={(v) => `${fmt(Number(v), 3)} ms`} /><Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="h2d" name="H2D" stackId="a" fill="#fbbf24" isAnimationActive={false} /><Bar dataKey="kernel" name="kernel" stackId="a" fill="#76e36b" isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : <Note>Not measured yet: needs a CUDA device. The Colab notebook runs stages S0–S7 (int32→uint8 genes, resident tables, warp-shuffle 2-stage reduction, SoA, candidate tiling T=2/4/8).</Note>}
        </Card>
        <Card title="Kernel block size" sub="E3 / E4 median ms by threads per block">
          {blocks.length ? (
            <div style={{ height: 220 }}>
              <ResponsiveContainer>
                <BarChart data={[...new Set(blocks.map(r => r.block as number))].sort((a, b) => a - b).map(b => ({ b, E3: blocks.find(r => r.block === b && r.backend === 'E3')?.median_ms, E4: blocks.find(r => r.block === b && r.backend === 'E4')?.median_ms }))}>
                  <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="b" /><YAxis width={40} /><Tooltip {...chartTooltip} /><Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="E3" fill={BACKEND_COLORS.E3} isAnimationActive={false} /><Bar dataKey="E4" fill={BACKEND_COLORS.E4} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : <Note>Not measured yet: needs a CUDA device (Colab).</Note>}
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
        <Card title="End-to-end NSGA-II profile" sub="share of wall-clock time per component (measured, instrumented driver)">
          {profRows.length ? (
            <div style={{ height: 70 + profRows.length * 34 }}>
              <ResponsiveContainer>
                <BarChart layout="vertical" data={profRows.map(p => ({ label: p.label, ...Object.fromEntries(COMPONENTS.map(c => [c, (p.parts[c] ?? 0) / p.wall * 100])) }))}>
                  <CartesianGrid strokeDasharray="3 3" /><XAxis type="number" domain={[0, 100]} ticks={[0, 25, 50, 75, 100]} unit="%" allowDataOverflow /><YAxis type="category" dataKey="label" width={250} tick={{ fontSize: 10 }} />
                  <Tooltip {...chartTooltip} formatter={(v) => `${fmt(Number(v), 1)}%`} /><Legend wrapperStyle={{ fontSize: 10.5 }} />
                  {COMPONENTS.map(c => <Bar key={c} dataKey={c} stackId="a" fill={COMP_COLORS[c]} isAnimationActive={false} />)}
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : <div className="text-[12px] text-mute">No profile recorded.</div>}
        </Card>
        <Card title="Amdahl's law explorer" right={<Badge kind="analytical">analytical, from measured fractions</Badge>}>
          <div className="mb-2 flex flex-wrap items-end gap-3">
            <Field label="measured profile"><Select value={String(pi)} onChange={v => setPi(Number(v))} options={profRows.map((p, i) => ({ value: String(i), label: p.label.slice(0, 60) }))} /></Field>
            <div className="text-[12px]">evaluate <b className="num">{pct(fe, 1)}</b> · repair <b className="num">{pct(fr, 1)}</b> · rest <b className="num">{pct(1 - fe - fr, 1)}</b>{prof && <span className="text-mute"> · wall {dur(prof.wall)}</span>}</div>
          </div>
          <div className="grid grid-cols-2 gap-3 text-[12px]">
            <label>evaluator speedup ×<b className="num">{se}</b><input type="range" min={1} max={500} value={se} onChange={e => setSe(Number(e.target.value))} className="w-full" /></label>
            <label>repair speedup ×<b className="num">{sr}</b><input type="range" min={1} max={500} value={sr} onChange={e => setSr(Number(e.target.value))} className="w-full" /></label>
          </div>
          <div className="my-2 text-[13px]">Predicted end-to-end speedup: <b className="num text-cyan-300">{fmt(amdahl(se, sr), 2)}×</b> <span className="text-mute">(limit with only the evaluator accelerated: {fmt(1 / (1 - fe), 2)}×)</span></div>
          <div style={{ height: 170 }}>
            <ResponsiveContainer>
              <LineChart data={curve}>
                <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="s" scale="log" type="number" domain={[1, 1000]} /><YAxis width={36} /><Tooltip {...chartTooltip} formatter={(v) => `${fmt(Number(v), 2)}×`} /><Legend wrapperStyle={{ fontSize: 11 }} />
                <Line dataKey="eval_only" name="evaluator only" stroke="#22d3ee" isAnimationActive={false} />
                <Line dataKey="both" name="evaluator + repair" stroke="#f59e0b" isAnimationActive={false} />
                <Line dataKey="limit" name="evaluator-only limit" stroke="#64748b" strokeDasharray="4 3" dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="text-[11px] text-mute">S = 1 / ((1 − f_e − f_r) + f_e/s_e + f_r/s_r). This is why the architecture moves variation + repair + evaluation to the device together (docs/02_ARCHITECTURE.md), and why equal-time experiments show fewer extra generations than the raw evaluator speedup.</div>
        </Card>
      </div>
    </div>
  )
}

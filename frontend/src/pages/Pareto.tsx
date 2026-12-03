import { useMemo, useState } from 'react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from 'recharts'
import { Violations } from '../components/Panels'
import { PlaybackBar } from '../components/Shell'
import { Badge, Button, Card, Empty, Note, chartTooltip } from '../components/ui'
import { CONSTRAINT_LABEL, PREF_LABEL, TIER_COLORS, TIER_NAMES, fmt, gb, inr, ms } from '../lib/format'
import { useEpoch, useStore } from '../store'

interface Pop { F: number[][]; feasible: boolean[]; violations: string[][]; gb: number[][]; front: number[]; choices: Record<string, number | null> }

const AXES = [
  { i: 0, name: 'Cost f1 (₹/day incl. migration)' },
  { i: 1, name: 'Weighted latency f2 (ms)' },
  { i: 2, name: 'Data moved f3 (GB)' },
]

export function Pareto() {
  const { sim, rec } = useEpoch()
  const pending = useStore(s => s.pending)
  const busy = useStore(s => s.busy)
  const commitLive = useStore(s => s.commitLive)
  const [sel, setSel] = useState<number | null>(null)
  const [pins, setPins] = useState<number[]>([])
  const live = !!pending?.decided
  const pop: Pop | null = useMemo(() => {
    if (pending?.decided) return { ...pending.decided }
    const o = rec?.optimization
    if (!o) return null
    return { F: o.population.F, feasible: o.population.feasible, violations: o.population.violations, gb: o.population.gb, front: o.front, choices: o.choices }
  }, [pending, rec])
  const applied = !live && rec?.selection.status === 'ok' ? rec.selection.index ?? null : null
  if (!sim) return <Empty title="No simulation loaded" />
  if (!pop) {
    return (
      <div className="space-y-3">
        <PlaybackBar compact />
        <Empty title="No optimisation in this epoch">Move the cursor to an epoch where the optimiser ran (P4 produces a full population; rule-based policies produce a single candidate).</Empty>
      </div>
    )
  }
  const front = new Set(pop.front)
  const cur = sel ?? applied ?? pop.front[0] ?? 0
  const pts = pop.F.map((f, i) => ({ i, f0: f[0], f1: f[1], f2: f[2], kind: front.has(i) ? 'front' : pop.feasible[i] ? 'feasible' : 'infeasible' }))
  const series = (kind: string) => pts.filter(p => p.kind === kind)
  const gens = rec?.optimization?.generations ?? []
  const pre = pending?.pre ?? rec?.pre
  const pick = (d: unknown) => {
    const x = d as { i?: number; payload?: { i?: number } }
    const i = x.payload?.i ?? x.i
    if (i !== undefined) setSel(i)
  }
  const plot = (a: number, b: number) => (
    <ResponsiveContainer>
      <ScatterChart margin={{ top: 8, right: 10, bottom: 18, left: 0 }}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis type="number" dataKey={`f${a}`} name={AXES[a].name} domain={['auto', 'auto']} tickFormatter={v => fmt(v, 3)} label={{ value: AXES[a].name, position: 'insideBottom', offset: -8, fill: '#8090ad', fontSize: 10.5 }} />
        <YAxis type="number" dataKey={`f${b}`} name={AXES[b].name} domain={['auto', 'auto']} width={58} tickFormatter={v => fmt(v, 3)} />
        <ZAxis range={[28, 28]} />
        <Tooltip {...chartTooltip} formatter={(v) => fmt(Number(v), 4)} />
        <Scatter name="infeasible" data={series('infeasible')} fill="#475569" shape="cross" onClick={pick} isAnimationActive={false} />
        <Scatter name="feasible, dominated" data={series('feasible')} fill="#34d39966" onClick={pick} isAnimationActive={false} />
        <Scatter name="Pareto front" data={series('front')} fill="#22d3ee" shape="star" onClick={pick} isAnimationActive={false} />
        <Scatter name="selected" data={pts.filter(p => p.i === cur)} fill="#ffffff" shape="diamond" isAnimationActive={false} />
        {pre && <Scatter name="current placement" data={[{ f0: pre.f1_cost, f1: pre.latency_ms, f2: pre.moved_gb }]} fill="#f59e0b" shape="triangle" isAnimationActive={false} />}
      </ScatterChart>
    </ResponsiveContainer>
  )
  const detail = (i: number) => (
    <div key={i} className="space-y-1.5 rounded-lg border border-line bg-panel2/50 p-2.5 text-[12px]">
      <div className="flex items-center justify-between">
        <span className="font-semibold">Solution #{i}</span>
        <span className="flex gap-1">{front.has(i) && <Badge kind="ok">non-dominated</Badge>}{i === applied && <Badge kind="live">applied</Badge>}</span>
      </div>
      <div className="num grid grid-cols-3 gap-1 text-[11.5px]">
        <span>{inr(pop.F[i][0])}</span><span>{ms(pop.F[i][1], 4)}</span><span>{gb(pop.F[i][2])}</span>
      </div>
      {pre && <div className="num text-[11px] text-mute">vs current: {fmt(pop.F[i][0] - pre.f1_cost, 2)} ₹ · {fmt(pop.F[i][1] - pre.latency_ms, 5)} ms · +{gb(pop.F[i][2])} moved</div>}
      <div className="flex h-2 overflow-hidden rounded">{pop.gb[i].map((g, k) => <div key={k} style={{ flex: g, background: TIER_COLORS[k] }} />)}</div>
      <div className="num text-[11px] text-mute">{TIER_NAMES.map((t, k) => `${t} ${gb(pop.gb[i][k])}`).join(' · ')}</div>
      {pop.feasible[i] ? <Violations list={[]} /> : <div className="flex flex-wrap gap-1">{pop.violations[i].map(v => <Badge key={v} kind="crit">{CONSTRAINT_LABEL[v] ?? v}</Badge>)}</div>}
      {live && pop.feasible[i] && <Button small kind="primary" disabled={!!busy} onClick={() => commitLive({ index: i })}>Apply this placement</Button>}
    </div>
  )
  return (
    <div className="space-y-3">
      <PlaybackBar compact />
      {live && <Note>Showing the <b>pending live decision</b> for day {pending!.epoch}. Click a feasible solution and apply it, or choose a preference.</Note>}
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-3">
        {[[0, 1], [0, 2], [1, 2]].map(([a, b]) => (
          <Card key={`${a}${b}`} title={`${AXES[a].name.split(' (')[0]} vs ${AXES[b].name.split(' (')[0]}`}>
            <div style={{ height: 270 }}>{plot(a, b)}</div>
          </Card>
        ))}
      </div>
      <div className="flex flex-wrap gap-3 text-[11px] text-mute">
        <span><span className="text-cyan-300">★</span> feasible non-dominated</span><span><span className="text-emerald-300/60">●</span> feasible dominated</span><span><span className="text-slate-500">✚</span> infeasible</span><span>◆ selected</span><span><span className="text-amber-400">▲</span> current placement (before decision)</span>
        <span>· {pop.F.length} candidates, {pop.feasible.filter(Boolean).length} feasible, front {pop.front.length}. Points come from the final NSGA-II population.</span>
      </div>
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-[360px_1fr]">
        <Card title="Operational preference" sub="Re-ranks valid solutions only; the objective model never changes.">
          <div className="space-y-1.5">
            {Object.entries(pop.choices).map(([p, i]) => (
              <button key={p} onClick={() => i !== null && setSel(i)} disabled={i === null}
                className={`flex w-full items-center justify-between rounded-lg border px-2.5 py-1.5 text-left text-[12px] ${i === cur ? 'border-cyan-500/50 bg-cyan-500/10' : 'border-line hover:bg-panel2'}`}>
                <span>{PREF_LABEL[p]}{!live && rec?.selection.preference === p ? ' (policy used)' : ''}</span>
                <span className="num text-mute">{i === null ? 'none feasible' : `#${i}`}</span>
              </button>
            ))}
          </div>
          <div className="mt-2 text-[10.5px] leading-relaxed text-mute">
            Policy: min-max normalise f1–f3 over the feasible front, score = w·f (balanced ⅓ each; cost/performance/stability weight their objective 0.6, others 0.2), lowest wins; ties by (f1, f2, f3, index).
            Note that migration appears in f1 (μ·GB) <i>and</i> f3, so "balanced" leans towards fewer moves.
          </div>
          {live && <div className="mt-2 flex flex-wrap gap-1">{Object.keys(pop.choices).map(p => <Button key={p} small disabled={!!busy} onClick={() => commitLive({ preference: p })}>Apply {PREF_LABEL[p]}</Button>)}</div>}
        </Card>
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
          <Card title="Selected solution" right={<Button small kind="ghost" disabled={pins.includes(cur) || pins.length >= 3} onClick={() => setPins([...pins, cur])}>pin to compare</Button>}>
            {detail(cur)}
          </Card>
          <Card title="Compare pinned solutions" right={pins.length > 0 && <Button small kind="ghost" onClick={() => setPins([])}>clear</Button>}>
            {pins.length === 0 ? <div className="text-[12px] text-mute">Pin up to three solutions to compare them side by side.</div> : <div className="space-y-2">{pins.map(detail)}</div>}
          </Card>
        </div>
      </div>
      {gens.length > 0 && (
        <div className="grid grid-cols-1 gap-3 xl:grid-cols-3">
          <Card title="Convergence: best feasible objectives">
            <div style={{ height: 200 }}>
              <ResponsiveContainer>
                <LineChart data={gens.map(g => ({ gen: g.gen, f0: g.best[0], f1: g.best[1], f2: g.best[2] }))}>
                  <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="gen" /><YAxis yAxisId="a" width={50} domain={['auto', 'auto']} /><YAxis yAxisId="b" orientation="right" width={50} domain={['auto', 'auto']} />
                  <Tooltip {...chartTooltip} /><Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line yAxisId="a" dataKey="f0" name="min cost" stroke="#22d3ee" dot={false} isAnimationActive={false} />
                  <Line yAxisId="b" dataKey="f1" name="min latency" stroke="#34d399" dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Card>
          <Card title="Hypervolume progression" sub="Feasible front per generation; one normalisation per run, reference point 1.1">
            <div style={{ height: 200 }}>
              <ResponsiveContainer>
                <LineChart data={gens}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="gen" /><YAxis width={50} domain={['auto', 'auto']} /><Tooltip {...chartTooltip} />
                  <Line dataKey="hv" name="hypervolume" stroke="#a78bfa" strokeWidth={2} dot={false} isAnimationActive={false} /></LineChart>
              </ResponsiveContainer>
            </div>
          </Card>
          <Card title="Feasible candidates and front size">
            <div style={{ height: 200 }}>
              <ResponsiveContainer>
                <LineChart data={gens}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="gen" /><YAxis width={40} /><Tooltip {...chartTooltip} /><Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line dataKey="n_feasible" name="feasible in population" stroke="#34d399" dot={false} isAnimationActive={false} />
                  <Line dataKey="front_size" name="front size" stroke="#22d3ee" dot={false} isAnimationActive={false} /></LineChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>
      )}
    </div>
  )
}

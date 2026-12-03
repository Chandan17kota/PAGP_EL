import { AlertTriangle, ArrowRight, CircleCheck, Siren } from 'lucide-react'
import { useMemo } from 'react'
import type { ReactElement, ReactNode } from 'react'
import { Area, AreaChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { AppEvent, EpochRecord, Incident, Metrics, SimulationDoc } from '../lib/types'
import { CLASS_COLORS, CONSTRAINT_LABEL, TIER_COLORS, TIER_LONG, TIER_NAMES, fmt, gb, inr, ms, pct } from '../lib/format'
import { Badge, Bar, chartTooltip } from './ui'

export function IncidentList({ incidents, max = 50 }: { incidents: Incident[]; max?: number }) {
  if (!incidents.length) return <div className="flex items-center gap-2 py-2 text-[12px] text-emerald-300/80"><CircleCheck size={14} />No incidents in this epoch</div>
  return (
    <ul className="space-y-1.5">
      {incidents.slice(0, max).map((i, j) => (
        <li key={j} className={`flex gap-2 rounded-lg border px-2.5 py-1.5 text-[12px] ${i.severity === 'critical' ? 'border-rose-500/30 bg-rose-500/5' : 'border-amber-500/25 bg-amber-500/5'}`}>
          {i.severity === 'critical' ? <Siren size={14} className="mt-0.5 shrink-0 text-rose-400" /> : <AlertTriangle size={14} className="mt-0.5 shrink-0 text-amber-400" />}
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="font-semibold">{i.type.replaceAll('_', ' ').toLowerCase()}</span>
              {i.tier !== undefined && i.tier !== null && <span className="text-[11px]" style={{ color: TIER_COLORS[i.tier] }}>{TIER_NAMES[i.tier]}</span>}
              <Badge kind="mute">{i.phase}</Badge>
            </div>
            <div className="text-mute">{i.message}</div>
          </div>
        </li>
      ))}
    </ul>
  )
}

const EV_TEXT: Record<string, (e: AppEvent) => string> = {
  EPOCH_STARTED: e => `Day ${e.epoch} started`,
  SCENARIO_TRIGGERED: e => `Scenario: ${String((e.data.event as { label?: string; type: string })?.label ?? (e.data.event as { type: string })?.type)}`,
  OPTIMIZATION_STARTED: e => `Optimisation ${String(e.data.policy)}${e.data.backend ? ' on ' + String(e.data.backend) : ''} · N=${String(e.data.N)}`,
  BACKEND_SELECTED: e => `Backend ${String(e.data.backend)} (${String(e.data.label)})`,
  PARETO_FRONT_UPDATED: e => `Pareto front: ${String(e.data.front_size)} solutions, ${String(e.data.feasible)}/${String(e.data.population)} feasible`,
  PLACEMENT_SELECTED: e => {
    const s = e.data.selection as { status?: string; preference?: string; index?: number } | undefined
    return e.data.phase === 'provisioning' ? 'Initial provisioning placement' : `Placement selected (${s?.status}${s?.preference ? ', ' + s.preference : ''})`
  },
  MIGRATION_PLANNED: e => `Migration plan: ${String(e.data.moves)} moves, ${fmt(Number(e.data.gb), 1)} GB`,
  MIGRATION_COMPLETED: e => `Migrations executed: ${String(e.data.executed)}`,
  EPOCH_COMPLETED: e => `Day ${e.epoch} completed`,
  INFRASTRUCTURE_ALERT: e => `⚠ ${String(e.data.message)}`,
  WORKLOAD_UPDATED: e => e.data.arrivals ? `${String(e.data.arrivals)} files arrived` : `Demand forecast ${fmt(Number(e.data.forecast_total_iops), 0)} IOPS${e.data.surging_files ? ` · ${String(e.data.surging_files)} surging` : ''}`,
}

export function EventFeed({ events, epoch, max = 40 }: { events: AppEvent[]; epoch: number; max?: number }) {
  const list = useMemo(() => events.filter(e => e.epoch <= epoch && e.type !== 'GENERATION_COMPLETED' && EV_TEXT[e.type]).slice(-max).reverse(), [events, epoch, max])
  return (
    <ul className="space-y-1 font-mono text-[11px]">
      {list.map(e => (
        <li key={e.seq} className="flex gap-2">
          <span className="num shrink-0 text-mute">d{e.epoch < 0 ? '-' : e.epoch} +{e.t_wall_s.toFixed(2)}s</span>
          <span className={e.type === 'INFRASTRUCTURE_ALERT' ? 'text-amber-300' : e.type.startsWith('SCENARIO') ? 'text-violet-300' : 'text-ink/85'}>{EV_TEXT[e.type](e)}</span>
        </li>
      ))}
    </ul>
  )
}

export function TimelineCharts({ sim, upto, which = ['cost', 'latency', 'util', 'migration'] }: { sim: SimulationDoc; upto: number; which?: string[] }) {
  const data = sim.epochs.map(r => ({
    day: r.epoch,
    cost: r.realized.storage_cost, costNoAct: r.no_action.storage_cost, budget: r.infra.budget,
    lat: r.realized.latency_ms, latNoAct: r.no_action.latency_ms,
    capN: r.realized.cap_util[0] * 100, capS: r.realized.cap_util[1] * 100, capH: r.realized.cap_util[2] * 100,
    ioH: r.realized.iops_util_vs_limit[2] * 100,
    moved: r.realized.moved_gb, migBudget: r.infra.mig_budget_gb,
  }))
  const charts: Record<string, ReactNode> = {
    cost: (
      <LineChart data={data}>
        <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="day" /><YAxis width={48} />
        <Tooltip {...chartTooltip} formatter={(v) => `₹${fmt(Number(v), 1)}`} />
        <Line dataKey="budget" name="budget" stroke="#f0516a" strokeDasharray="4 3" dot={false} isAnimationActive={false} />
        <Line dataKey="costNoAct" name="no action" stroke="#64748b" strokeDasharray="2 3" dot={false} isAnimationActive={false} />
        <Line dataKey="cost" name="storage cost" stroke="#22d3ee" strokeWidth={2} dot={false} isAnimationActive={false} />
        <ReferenceLine x={upto} stroke="#ffffff55" />
      </LineChart>
    ),
    latency: (
      <LineChart data={data}>
        <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="day" /><YAxis width={48} domain={['auto', 'auto']} />
        <Tooltip {...chartTooltip} formatter={(v) => `${fmt(Number(v), 4)} ms`} />
        <Line dataKey="latNoAct" name="no action (same demand)" stroke="#64748b" strokeDasharray="2 3" dot={false} isAnimationActive={false} />
        <Line dataKey="lat" name="weighted latency" stroke="#34d399" strokeWidth={2} dot={false} isAnimationActive={false} />
        <ReferenceLine x={upto} stroke="#ffffff55" />
      </LineChart>
    ),
    util: (
      <LineChart data={data}>
        <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="day" /><YAxis width={40} unit="%" />
        <Tooltip {...chartTooltip} formatter={(v) => `${fmt(Number(v), 1)}%`} />
        <ReferenceLine y={100} stroke="#f0516a" strokeDasharray="4 3" />
        <Line dataKey="capN" name="NVMe capacity" stroke={TIER_COLORS[0]} dot={false} isAnimationActive={false} />
        <Line dataKey="capS" name="SSD capacity" stroke={TIER_COLORS[1]} dot={false} isAnimationActive={false} />
        <Line dataKey="capH" name="HDD capacity" stroke={TIER_COLORS[2]} dot={false} isAnimationActive={false} />
        <Line dataKey="ioH" name="HDD IOPS / headroom" stroke={TIER_COLORS[2]} strokeDasharray="3 3" dot={false} isAnimationActive={false} />
        <ReferenceLine x={upto} stroke="#ffffff55" />
      </LineChart>
    ),
    migration: (
      <AreaChart data={data}>
        <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="day" /><YAxis width={48} />
        <Tooltip {...chartTooltip} formatter={(v) => `${fmt(Number(v), 1)} GB`} />
        <Area dataKey="moved" name="moved" stroke="#a78bfa" fill="#a78bfa33" isAnimationActive={false} />
        <Line dataKey="migBudget" name="budget" stroke="#f0516a" strokeDasharray="4 3" dot={false} isAnimationActive={false} />
        <ReferenceLine x={upto} stroke="#ffffff55" />
      </AreaChart>
    ),
  }
  const titles: Record<string, string> = { cost: 'Storage cost (₹/day) vs budget', latency: 'Importance-weighted latency (ms, analytical)', util: 'Utilisation', migration: 'Data moved (GB/day)' }
  return (
    <div className={`grid gap-3 ${which.length > 2 ? 'grid-cols-2 xl:grid-cols-4' : 'grid-cols-2'}`}>
      {which.map(w => (
        <div key={w} className="rounded-xl border border-line bg-panel p-2.5">
          <div className="mb-1 px-1 text-[11.5px] font-medium text-mute">{titles[w]}</div>
          <div style={{ height: 150 }}><ResponsiveContainer>{charts[w] as ReactElement}</ResponsiveContainer></div>
        </div>
      ))}
    </div>
  )
}

export function TierPanel({ k, m, rec, classNames }: { k: number; m: Metrics; rec: EpochRecord | null; classNames: string[] }) {
  const cap = rec?.infra.capacity_gb[k]
  const lim = rec?.infra.iops_limit[k]
  const byClass = m.class_by_tier[k] ?? []
  const tot = byClass.reduce((a, b) => a + b, 0) || 1
  return (
    <div className="space-y-2.5">
      <div className="flex items-center justify-between">
        <div className="text-[13px] font-semibold" style={{ color: TIER_COLORS[k] }}>{TIER_LONG[k]}</div>
        {rec && <span className="num text-[11px] text-mute">₹{fmt(rec.infra.price[k], 3)}/GB·day</span>}
      </div>
      <div>
        <div className="mb-1 flex justify-between text-[11.5px]"><span className="text-mute">Capacity</span><span className="num">{gb(m.gb[k])} / {gb(cap)} · {pct(m.cap_util[k])}</span></div>
        <Bar value={m.cap_util[k]} color={TIER_COLORS[k]} />
      </div>
      <div>
        <div className="mb-1 flex justify-between text-[11.5px]"><span className="text-mute">IOPS vs 80% headroom</span><span className="num">{fmt(m.iops[k], 1)} / {fmt(lim, 0)} · {pct(m.iops_util_vs_limit[k])}</span></div>
        <Bar value={m.iops_util_vs_limit[k]} color={TIER_COLORS[k]} />
      </div>
      <div className="text-[11.5px] text-mute">{m.files[k]} files</div>
      <div className="flex h-2 overflow-hidden rounded-full">
        {byClass.map((c, j) => <div key={j} style={{ width: `${(c / tot) * 100}%`, background: CLASS_COLORS[j] }} title={`${classNames[j]}: ${c}`} />)}
      </div>
      <div className="flex flex-wrap gap-x-2.5 gap-y-0.5 text-[10.5px] text-mute">
        {byClass.map((c, j) => c > 0 && <span key={j}><span style={{ color: CLASS_COLORS[j] }}>■</span> {classNames[j]} {c}</span>)}
      </div>
    </div>
  )
}

export function MetricDelta({ label, a, b, fmtv, lowerBetter = true }: { label: string; a: number; b: number; fmtv: (v: number) => string; lowerBetter?: boolean }) {
  const d = b - a
  const rel = a !== 0 ? d / Math.abs(a) : 0
  const good = lowerBetter ? d < 0 : d > 0
  const tone = Math.abs(rel) < 1e-6 ? '#8090ad' : good ? '#34d399' : '#f0516a'
  return (
    <div className="flex items-center justify-between gap-2 py-1 text-[12.5px]">
      <span className="text-mute">{label}</span>
      <span className="num flex items-center gap-1.5">
        {fmtv(a)} <ArrowRight size={12} className="text-mute" /> <b>{fmtv(b)}</b>
        <span className="w-[58px] text-right text-[11px]" style={{ color: tone }}>{Math.abs(rel) < 1e-6 ? '±0' : `${rel > 0 ? '+' : ''}${(rel * 100).toFixed(1)}%`}</span>
      </span>
    </div>
  )
}

export function Violations({ list }: { list: { constraint: string; value: number }[] }) {
  if (!list.length) return <Badge kind="ok">all 10 constraints satisfied</Badge>
  return (
    <div className="flex flex-wrap gap-1">
      {list.map(v => <Badge key={v.constraint} kind="crit" title={`normalised g = ${fmt(v.value, 4)}`}>{CONSTRAINT_LABEL[v.constraint] ?? v.constraint}</Badge>)}
    </div>
  )
}

export const metricRows = (a: Metrics, b: Metrics) => [
  { label: 'Storage cost / day', a: a.storage_cost, b: b.storage_cost, f: inr },
  { label: 'Weighted latency', a: a.latency_ms, b: b.latency_ms, f: (v: number) => ms(v, 4) },
  { label: 'Critical-file SLA', a: a.sla_compliance, b: b.sla_compliance, f: (v: number) => pct(v, 1), up: true },
  { label: 'Data moved', a: a.moved_gb, b: b.moved_gb, f: gb },
]

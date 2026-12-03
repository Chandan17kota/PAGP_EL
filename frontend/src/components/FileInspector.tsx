// File Decision Intelligence: why is this file where it is? Every number is an exact counterfactual
// computed from engine-exported values (lib/model.ts). For NSGA-II there is no unique causal reason per
// gene, so explanations are labelled "interpretation of the selected solution".
import { useMemo, useState } from 'react'
import type { EpochRecord, Move, SimulationDoc } from '../lib/types'
import { counterfactual, fileAt } from '../lib/model'
import { TIER_COLORS, TIER_NAMES, fmt, gb, inr } from '../lib/format'
import { Badge, Note } from './ui'

const REASON_TEXT: Record<string, string> = {
  sla_fix: 'Moved to satisfy the critical-file latency SLA (its previous tier is slower than 1 ms).',
  capacity_relief: 'Demoted to relieve a tier that exceeded its capacity or IOPS limit.',
  iops_relief: 'Promoted out of the IOPS-saturated HDD tier.',
  promote_demand: 'Promoted: its importance-weighted demand makes the latency gain worth the extra cost.',
  demote_cost: 'Demoted to cheaper storage: its demand no longer justifies the faster tier’s price.',
  rebalance: 'Moved as part of a trade-off with no single dominant effect.',
}

export function FileInspector({ sim, rec, prev, fileId }: { sim: SimulationDoc; rec: EpochRecord; prev: string; fileId: number }) {
  const f = useMemo(() => fileAt(sim.files, rec, prev, fileId), [sim, rec, prev, fileId])
  const history = useMemo(() => {
    const out: { epoch: number; from: number; to: number }[] = []
    let last = sim.initial.placement[fileId]
    for (const r of sim.epochs) {
      if (r.epoch > rec.epoch) break
      const c = r.placement[fileId]
      if (last !== '-' && c !== last && c !== '-') out.push({ epoch: r.epoch, from: Number(last), to: Number(c) })
      last = c
    }
    return out
  }, [sim, rec.epoch, fileId])
  if (!sim.files.cls) return <Note kind="warn">Per-file data was not exported for this run ({sim.files.note}).</Note>
  if (!f) return <Note>File #{fileId} is not active on day {rec.epoch} (arrives on day {sim.files.arrival?.[fileId]}).</Note>
  const move: Move | undefined = rec.migration.moves.find(m => m.file === fileId)
  const executed = move ? rec.migration.executed_order.some(j => rec.migration.moves[j] === move) : false
  const blocked = move ? rec.migration.blocked.some(j => rec.migration.moves[j] === move) : false
  const opt = rec.optimization
  const deferred = (opt as { deferred_files?: number[] } | undefined)?.deferred_files?.includes(fileId)
  const ruleBased = opt ? opt.rule_based : true
  const m = rec.post_plan
  const cfs = [0, 1, 2].map(k => counterfactual(f, k, rec, m))
  const lamW = f.lamHat ?? 0
  const better = cfs.filter(c => c.tier !== f.tier && c.dLatencyMs < 0)
  const cheaper = cfs.filter(c => c.tier !== f.tier && c.dCost < 0)

  const interp: string[] = []
  if (!move) {
    if (deferred) interp.push('Migration deferred: the policy wanted to move this file but the migration budget was exhausted (rule: limit_migration keeps the highest benefit-per-GB moves).')
    for (const c of better) {
      if (c.notes.length) interp.push(`A faster ${TIER_NAMES[c.tier]} placement would ${c.notes.join(', ')}.`)
      else interp.push(`Moving to ${TIER_NAMES[c.tier]} would lower weighted latency by ${fmt(-c.dLatencyMs, 6)} ms but add ${inr(c.dCost)}/day storage and ${inr(Math.abs(c.migrationCost))} migration cost — not chosen in this trade-off.`)
    }
    for (const c of cheaper) {
      if (c.notes.length) interp.push(`A cheaper ${TIER_NAMES[c.tier]} placement would ${c.notes.join(', ')}.`)
      else interp.push(`Demoting to ${TIER_NAMES[c.tier]} would save ${inr(-c.dCost)}/day but raise weighted latency by ${fmt(c.dLatencyMs, 6)} ms.`)
    }
    if (!better.length && !cheaper.length) interp.push('Already on the tier that is both fastest and cheapest among the alternatives it could use.')
  }

  return (
    <div className="space-y-3 text-[12.5px]">
      <div className="grid grid-cols-2 gap-x-4 gap-y-1">
        <span className="text-mute">File</span><span className="num">#{fileId} · {sim.files.class_names[f.cls]}</span>
        <span className="text-mute">Size</span><span className="num">{gb(f.size)}</span>
        <span className="text-mute">Semantic importance σ</span><span className="num">{fmt(f.sigma, 3)} {f.critical && <Badge kind="crit">critical</Badge>}</span>
        <span className="text-mute">Forecast demand (EWMA)</span><span className="num">{fmt(lamW, 4)} IOPS</span>
        <span className="text-mute">Observed demand (day)</span><span className="num">{fmt(f.lamObs, 4)} IOPS</span>
        <span className="text-mute">Tier before → after</span>
        <span className="num"><span style={{ color: TIER_COLORS[f.prevTier] }}>{TIER_NAMES[f.prevTier]}</span> → <span style={{ color: TIER_COLORS[f.tier] }}>{TIER_NAMES[f.tier]}</span></span>
        <span className="text-mute">Latency target</span><span className="num">{f.critical ? '≤ 1 ms (critical SLA)' : 'none (weighted objective only)'}</span>
      </div>

      <table className="w-full text-[11.5px]">
        <thead className="text-mute">
          <tr className="border-b border-line"><th className="py-1 text-left">Tier</th><th className="text-right">L (ms)</th><th className="text-right">₹/day</th><th className="text-right">Δ cost</th><th className="text-right">Δ latency obj.</th><th className="text-right">feasible?</th></tr>
        </thead>
        <tbody className="num">
          {cfs.map(c => (
            <tr key={c.tier} className={`border-b border-line/40 ${c.tier === f.tier ? 'bg-white/[0.03]' : ''}`}>
              <td className="py-1" style={{ color: TIER_COLORS[c.tier] }}>{TIER_NAMES[c.tier]}{c.tier === f.tier ? ' ●' : ''}</td>
              <td className="text-right">{fmt(f.L[c.tier], 3)}</td>
              <td className="text-right">{fmt(c.storageCost, 3)}</td>
              <td className="text-right">{c.tier === f.tier ? '—' : fmt(c.dCost, 3)}</td>
              <td className="text-right">{c.tier === f.tier ? '—' : fmt(c.dLatencyMs, 6)}</td>
              <td className="text-right" title={c.notes.join('; ')}>{c.tier === f.tier ? '' : c.notes.length ? <span className="text-rose-300">no</span> : <span className="text-emerald-300">yes</span>}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="text-[10.5px] text-mute">Δ values: moving only this file, all else as applied, under the forecast demand the decision used. Feasibility checks capacity, 80 % IOPS headroom, budget and SLA.</div>

      <div className="rounded-lg border border-line bg-panel2/60 p-2.5">
        <div className="mb-1 flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-mute">
          Decision on day {rec.epoch}
          <Badge kind={ruleBased ? 'mute' : 'analytical'}>{ruleBased ? 'rule-based policy' : 'interpretation of the selected solution'}</Badge>
        </div>
        {move ? (
          <div className="space-y-1">
            <div>{REASON_TEXT[move.reason] ?? move.reason}</div>
            <div className="num text-[11.5px] text-mute">Δ storage {inr(move.d_cost)}/day · Δ latency objective {fmt(move.d_latency_ms, 6)} ms · migration {inr(move.migration_cost)}</div>
            {blocked && <Badge kind="warn">blocked by capacity sequencing — not executed</Badge>}
            {executed && <Badge kind="ok">executed</Badge>}
          </div>
        ) : (
          <ul className="list-disc space-y-1 pl-4">{interp.map((t, i) => <li key={i}>{t}</li>)}</ul>
        )}
      </div>

      <div>
        <div className="mb-1 text-[11px] font-semibold uppercase tracking-wider text-mute">Migration history</div>
        {history.length === 0 ? <div className="text-mute">No migrations{f.arrival >= 0 ? ` since arrival on day ${f.arrival}` : ''}.</div> : (
          <ul className="num space-y-0.5 text-[11.5px]">
            {history.map(h => <li key={h.epoch}>day {h.epoch}: <span style={{ color: TIER_COLORS[h.from] }}>{TIER_NAMES[h.from]}</span> → <span style={{ color: TIER_COLORS[h.to] }}>{TIER_NAMES[h.to]}</span></li>)}
          </ul>
        )}
      </div>
    </div>
  )
}

/** Virtualised file table (fixed row height): renders only the visible rows. */
export function FileTable({ sim, rec, onPick, selected }: { sim: SimulationDoc; rec: EpochRecord; onPick: (i: number) => void; selected: number | null }) {
  const [q, setQ] = useState('')
  const [sort, setSort] = useState<'demand' | 'size' | 'sigma' | 'id' | 'moved'>('demand')
  const [scroll, setScroll] = useState(0)
  const files = sim.files
  const rows = useMemo(() => {
    if (!files.cls) return []
    const moved = new Set(rec.migration.moves.map(m => m.file))
    let ids: number[] = []
    for (let i = 0; i < files.n; i++) if (rec.placement[i] !== '-') ids.push(i)
    if (q.trim()) {
      const t = q.trim().toLowerCase()
      ids = ids.filter(i => String(i) === t || files.class_names[files.cls![i]].includes(t))
    }
    const lam = rec.lam_hat ?? []
    const key: Record<string, (i: number) => number> = {
      demand: i => -(lam[i] ?? 0), size: i => -files.size_gb![i], sigma: i => -files.sigma0![i], id: i => i, moved: i => (moved.has(i) ? 0 : 1),
    }
    return ids.sort((a, b) => key[sort](a) - key[sort](b))
  }, [files, rec, q, sort])
  const H = 26, view = 320
  const first = Math.floor(scroll / H), count = Math.ceil(view / H) + 2
  const lam = rec.lam_hat ?? []
  return (
    <div>
      <div className="mb-2 flex gap-2">
        <input value={q} onChange={e => setQ(e.target.value)} placeholder="file id or class…" className="flex-1 rounded-lg border border-line bg-panel2 px-2 py-1 text-[12px] outline-none" />
        <select value={sort} onChange={e => setSort(e.target.value as typeof sort)} className="rounded-lg border border-line bg-panel2 px-1.5 text-[11.5px]">
          <option value="demand">by demand</option><option value="size">by size</option><option value="sigma">by importance</option><option value="moved">moved first</option><option value="id">by id</option>
        </select>
      </div>
      <div className="grid grid-cols-[60px_1fr_70px_60px_80px] border-b border-line px-2 pb-1 text-[10.5px] uppercase tracking-wider text-mute"><span>id</span><span>class</span><span className="text-right">GB</span><span className="text-right">σ</span><span className="text-right">IOPS</span></div>
      <div className="relative overflow-auto" style={{ height: view }} onScroll={e => setScroll((e.target as HTMLDivElement).scrollTop)}>
        <div style={{ height: rows.length * H }}>
          {rows.slice(first, first + count).map((i, j) => {
            const t = Number(rec.placement[i])
            return (
              <button key={i} onClick={() => onPick(i)} style={{ top: (first + j) * H, height: H }}
                className={`num absolute left-0 right-0 grid grid-cols-[60px_1fr_70px_60px_80px] items-center px-2 text-left text-[11.5px] hover:bg-white/[0.04] ${selected === i ? 'bg-cyan-500/10' : ''}`}>
                <span><span style={{ color: TIER_COLORS[t] }}>■</span> {i}</span>
                <span className="truncate font-sans">{files.class_names[files.cls![i]]}</span>
                <span className="text-right">{fmt(files.size_gb![i], 2)}</span>
                <span className="text-right">{fmt(files.sigma0![i], 2)}</span>
                <span className="text-right">{fmt(lam[i], 3)}</span>
              </button>
            )
          })}
        </div>
      </div>
      <div className="mt-1 text-[10.5px] text-mute">{rows.length.toLocaleString()} active files (virtualised list)</div>
    </div>
  )
}

// Operation Nightfall: the guided evaluator demonstration (9 stages, ~5-7 minutes).
// Default: offline REPLAY of the recorded nightfall run (works without Python or internet).
// Optional: LIVE mode re-runs the same seeded scenario on the local engine, and stage 4 executes the
// optimisation on the backend the evaluator chooses.
import { ChevronLeft, ChevronRight, Moon, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { NIGHTFALL_CONFIG } from '../pages/MissionControl'
import { useStore } from '../store'
import type { PageKey } from '../store'
import { BACKEND_COLORS, BACKEND_LABEL, CONSTRAINT_LABEL, dur, fmt, gb, inr, ms, pct } from '../lib/format'
import { Badge, Button, ModeBadge, Select } from './ui'
import { MetricDelta } from './Panels'

const STAGES: { title: string; page: PageKey; epoch: number | null }[] = [
  { title: 'Normal operations', page: 'mission', epoch: 1 },
  { title: 'Critical workload surge', page: 'mission', epoch: 2 },
  { title: 'Resource restrictions', page: 'mission', epoch: 3 },
  { title: 'Launch optimisation', page: 'mission', epoch: 3 },
  { title: 'CPU versus GPU computation', page: 'parallel', epoch: null },
  { title: 'Explore the Pareto front', page: 'pareto', epoch: 3 },
  { title: 'Reconfigure the infrastructure', page: 'twin', epoch: 3 },
  { title: 'Evaluate the outcome', page: 'mission', epoch: 4 },
  { title: 'Scientific evidence', page: 'performance', epoch: null },
]

export function Nightfall() {
  const st = useStore()
  const nf = st.nightfall
  const [backend, setBackend] = useState('E1')
  const sim = st.sim
  const isNightfall = sim?.config.scenario_keys?.includes('NIGHTFALL')
  const live = st.source === 'live'

  // ensure the nightfall experiment is loaded when the guide opens
  useEffect(() => {
    if (nf.active && !isNightfall && st.experiments.length) {
      useStore.getState().openFirst(e => e.file.startsWith('nightfall-gpu')).then(d => d ?? useStore.getState().openFirst(e => e.file.startsWith('nightfall-')))
    }
  }, [nf.active, isNightfall, st.experiments.length])

  // stage entry: navigate + move the epoch cursor (replay) or advance the live engine
  useEffect(() => {
    if (!nf.active || !sim) return
    const s = STAGES[nf.stage]
    st.go(s.page)
    if (s.epoch !== null && !live) st.setCursor(Math.min(s.epoch, sim.epochs.length - 1))
    st.setPlaying(false)
    if (nf.stage === 5 || nf.stage === 6) st.set({ view: 'iso' })
  }, [nf.active, nf.stage, sim?.id])

  if (!nf.active) return null
  const stage = nf.stage
  const setStage = (k: number) => st.set({ nightfall: { active: true, stage: Math.max(0, Math.min(STAGES.length - 1, k)) } })
  const r = (e: number) => sim?.epochs[Math.min(e, (sim?.epochs.length ?? 1) - 1)]
  const e1 = r(1), e2 = r(2), e3 = r(3), e4 = r(4)
  const cmp = st.comparison
  const ewBig = cmp?.equal_work[cmp.equal_work.length - 1]
  const caps = st.health?.capabilities.backends ?? {}

  const runLiveTo3 = async () => {
    await st.startLive({ ...NIGHTFALL_CONFIG, backend })
    for (let i = 0; i < 3; i++) await useStore.getState().stepLive()
    setStage(2)
  }

  const body = () => {
    if (!sim || !isNightfall) return <div className="text-mute">Loading the Operation Nightfall recording…</div>
    switch (stage) {
      case 0: return (
        <>
          <p>A synthetic enterprise data centre: <b>{e1?.active_files.toLocaleString()} files</b> ({gb(e1?.realized.total_gb)}) on NVMe, SSD and HDD. Every day the engine forecasts demand and decides where each file should live.</p>
          <p>The organisation wants <b>low cost</b> (₹{fmt(e1?.realized.storage_cost, 0)}/day of a ₹{fmt(e1?.infra.budget, 0)} budget), <b>low importance-weighted latency</b> ({ms(e1?.realized.latency_ms, 4)}) and <b>stability</b> (few migrations) — objectives that conflict. Critical files must stay under 1 ms: SLA {pct(e1?.realized.sla_compliance, 1)}.</p>
          {st.online && !live && (
            <div className="flex flex-wrap items-center gap-2 rounded-lg border border-line p-2">
              <span className="text-[11.5px] text-mute">Optional: run the same seeded scenario live on this machine</span>
              <Select value={backend} onChange={setBackend} options={['E0', 'E1', 'E2', 'E3', 'E4', 'E5'].map(b => ({ value: b, label: BACKEND_LABEL[b], disabled: b !== 'E5' && !caps[b]?.available }))} />
              <Button small kind="primary" onClick={runLiveTo3}>Run live</Button>
            </div>
          )}
        </>
      )
      case 1: return (
        <>
          <p><b className="text-violet-300">Day 2 — crisis.</b> {e2?.surging_files} semantically important files suddenly receive ×10 demand (a critical workload surge). Watch the access activity rise on the racks holding them.</p>
          <p>Forecast demand shifted by {pct(e2?.demand_shift_l1)} (L1); total observed load {fmt(e2?.realized.total_iops, 0)} IOPS vs {fmt(e1?.realized.total_iops, 0)} the day before. Importance-weighted latency rose to {ms(e2?.realized.latency_ms, 4)}.</p>
        </>
      )
      case 2: return (
        <>
          <p><b className="text-rose-300">Day 3 — restrictions.</b> An NVMe shelf degrades: hot capacity drops to <b>{gb(e3?.infra.capacity_gb[0])}</b>, and the migration window is cut to <b>{gb(e3?.infra.mig_budget_gb)}</b> per day.</p>
          <p>The current placement now holds {pct(e3?.pre.cap_util[0])} of NVMe capacity. The engine cannot simply move every important file to NVMe — this is exactly the constrained, cost-aware semantic placement problem.</p>
          <div className="flex flex-wrap gap-1">{e3?.incidents.filter(i => i.phase === 'planning').map((i, j) => <Badge key={j} kind={i.severity === 'critical' ? 'crit' : 'warn'}>{i.type.replaceAll('_', ' ')}</Badge>)}</div>
        </>
      )
      case 3: {
        const o = e3?.optimization
        if (live) return (
          <>
            <p>Run NSGA-II now on the local engine for day {sim.epochs.length}.</p>
            <div className="flex items-center gap-2"><Select value={backend} onChange={setBackend} options={['E0', 'E1', 'E2', 'E3', 'E4', 'E5'].map(b => ({ value: b, label: BACKEND_LABEL[b], disabled: b !== 'E5' && !caps[b]?.available }))} />
              <Button kind="primary" small disabled={!!st.busy} onClick={() => st.planLive('P4', backend)}>Optimise</Button></div>
            {st.pending?.decided && <p className="text-emerald-300">Done: {st.pending.decided.F.length} candidates, {st.pending.decided.feasible.filter(Boolean).length} feasible, front {st.pending.decided.front.length}, {dur(st.pending.decided.wall_s)}.</p>}
          </>
        )
        return (
          <>
            <p>The engine built the day-3 problem ({e3?.active_files.toLocaleString()} files × 3 tiers, 10 constraints) and ran <b>NSGA-II</b> on <b style={{ color: BACKEND_COLORS[o?.backend ?? 'E1'] }}>{o?.backend_label}</b>{o?.backend === 'E2' && o.backend_parallel === false ? ' (sequential build)' : ''}.</p>
            <p className="num">{o?.n_gen} generations · {o?.n_evals?.toLocaleString()} candidate evaluations · {fmt((o?.n_evals ?? 0) * (e3?.active_files ?? 0) / 1e6, 1)} M file-candidate contributions · {dur(o?.optimizer_wall_s)} wall-clock.</p>
            <p>Each population is a P × N matrix; evaluating it is P independent reductions over N files — the data-parallel part that GPUs accelerate.</p>
          </>
        )
      }
      case 4: return (
        <>
          <p>The same candidate matrix, evaluated by every backend (results must agree; only time differs):</p>
          {ewBig ? (
            <table className="num w-full text-[11.5px]"><tbody>
              {ewBig.rows.map(r => <tr key={r.backend}><td style={{ color: BACKEND_COLORS[r.backend] }}>{BACKEND_LABEL[r.backend]}</td><td className="text-right">{r.status === 'ok' ? `${fmt(r.median_ms, 3)} ms` : r.status}</td><td className="text-right">{r.speedup_vs_E1 ? `${fmt(r.speedup_vs_E1, 2)}× vs E1` : ''}</td></tr>)}
            </tbody></table>
          ) : <p className="text-mute">No comparison recorded.</p>}
          <p className="text-[11.5px] text-mute">N = {ewBig?.N.toLocaleString()}, P = {ewBig?.P}. {cmp && <ModeBadge mode={cmp.provenance.mode} />} {cmp?.provenance.hardware.cuda_available ? '' : 'No CUDA device in this recording — GPU rows come from the Colab notebook.'}</p>
        </>
      )
      case 5: {
        const o = e3?.optimization
        return (
          <>
            <p>NSGA-II returns alternative placements, not one answer. The plots show cost, latency and data moved for the whole final population; ★ marks feasible non-dominated solutions.</p>
            <p>{o?.front.length ? `${o.front.length} feasible trade-offs` : 'No fully feasible placement existed under the restrictions'} — choose cost, performance, stability or balanced. The preference only re-ranks valid solutions.</p>
            {live && st.pending?.decided && <p className="text-cyan-300">Live: click a solution and press “Apply this placement”, or use a preference button.</p>}
          </>
        )
      }
      case 6: return (
        <>
          <p>The selected plan becomes an explicit migration list with a capacity-safe execution order. Coloured squares travel along the engine's lane schedule; racks refill as files move.</p>
          <p className="num">{e3?.migration.executed_order.length} moves executed ({gb(e3?.realized.moved_gb)}), {e3?.migration.blocked.length} blocked; lanes: {Object.entries(e3?.migration.lanes ?? {}).map(([k, v]) => `${k} ${v.n}`).join(', ')}.</p>
          <p className="text-[11.5px] text-mute">Click any moved file in the list to see why it moved (labelled as an interpretation of the selected solution).</p>
        </>
      )
      case 7: {
        if (!e3) return null
        const sel = e3.selection
        return (
          <>
            <div className="text-[11px] uppercase tracking-wider text-mute">Day 3 decision · same forecast demand</div>
            <MetricDelta label="Storage cost/day" a={e3.pre.storage_cost} b={e3.post_plan.storage_cost} fmtv={inr} />
            <MetricDelta label="Weighted latency" a={e3.pre.latency_ms} b={e3.post_plan.latency_ms} fmtv={v => ms(v, 4)} />
            <MetricDelta label="NVMe capacity used" a={e3.pre.cap_util[0]} b={e3.post_plan.cap_util[0]} fmtv={v => pct(v)} />
            <div className="mt-1 text-[11px] uppercase tracking-wider text-mute">Day 4 vs doing nothing · same observed demand</div>
            {e4 && <MetricDelta label="Weighted latency" a={e4.no_action.latency_ms} b={e4.realized.latency_ms} fmtv={v => ms(v, 4)} />}
            {e4 && <MetricDelta label="Storage cost/day" a={e4.no_action.storage_cost} b={e4.realized.storage_cost} fmtv={inr} />}
            {sel.status === 'infeasible'
              ? <p className="mt-1 text-amber-200">Honest result: on day 3 no fully feasible placement existed ({sel.violations?.map(v => CONSTRAINT_LABEL[v.constraint]).join(', ')}). The engine applied the least-violating plan, reducing the violation from {fmt(sel.cv_before, 3)} to {fmt(sel.cv_applied, 3)}; {e4?.post_plan.feasible ? 'by day 4 the infrastructure was back within every constraint.' : 'the scenario was still partially unresolved on day 4.'}</p>
              : <p className="mt-1">All constraints satisfied after the decision.</p>}
          </>
        )
      }
      case 8: {
        const s = sim.summary
        return (
          <>
            <ul className="num space-y-0.5 text-[12px]">
              <li>optimiser wall-clock (all epochs): {dur(s.optimizer_wall_s)}</li>
              <li>candidate evaluations: {s.evaluated_candidates?.toLocaleString()}</li>
              <li>mean latency: {ms(s.mean_latency_ms, 4)} vs {ms(s.mean_latency_no_action_ms, 4)} without action</li>
              <li>infeasible epochs (reported): {s.infeasible_epochs}</li>
              <li>hardware: {sim.provenance.hardware.cpu_model}{sim.provenance.hardware.gpu?.available ? ` + ${sim.provenance.hardware.gpu.name}` : ''} · OpenMP {sim.provenance.hardware.openmp_enabled ? 'on' : 'off'}</li>
            </ul>
            <p>The Performance Laboratory shows the measured evaluator scaling, speedup vs sequential C++, the NSGA-II component profile and Amdahl's law: why a large evaluator speedup gives a smaller end-to-end gain.</p>
          </>
        )
      }
    }
    return null
  }

  return (
    <div className="fixed bottom-4 right-4 z-40 w-[420px] rounded-2xl border border-violet-400/40 bg-[#0c1222]/95 shadow-2xl shadow-violet-900/30 backdrop-blur">
      <div className="flex items-center gap-2 border-b border-violet-400/20 px-4 py-2.5">
        <Moon size={16} className="text-violet-300" />
        <div className="flex-1">
          <div className="text-[12.5px] font-semibold text-violet-100">Operation Nightfall · {stage + 1}/9</div>
          <div className="text-[11px] text-violet-200/70">{STAGES[stage].title}</div>
        </div>
        {sim && <ModeBadge mode={sim.provenance.mode} />}
        <button onClick={() => st.set({ nightfall: { active: false, stage } })} className="text-mute hover:text-ink"><X size={16} /></button>
      </div>
      <div className="max-h-[46vh] space-y-2 overflow-auto px-4 py-3 text-[12.5px] leading-relaxed">{body()}</div>
      <div className="flex items-center gap-2 border-t border-violet-400/20 px-4 py-2">
        <div className="flex flex-1 gap-1">{STAGES.map((_, i) => <button key={i} onClick={() => setStage(i)} className={`h-1.5 flex-1 rounded-full ${i <= stage ? 'bg-violet-400' : 'bg-line'}`} />)}</div>
        <Button small kind="ghost" disabled={stage === 0} onClick={() => setStage(stage - 1)}><ChevronLeft size={14} /></Button>
        <Button small kind="primary" disabled={stage === STAGES.length - 1} onClick={() => setStage(stage + 1)}>Next<ChevronRight size={14} /></Button>
      </div>
    </div>
  )
}

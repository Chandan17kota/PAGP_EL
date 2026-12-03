import { Activity, Database, GitCompareArrows, HardDrive, IndianRupee, Moon, Play, ShieldCheck, Timer, Truck, Zap } from 'lucide-react'
import { useState } from 'react'
import { DataCenter } from '../components/DataCenter'
import { DecisionPanel } from '../components/DecisionPanel'
import { EventFeed, IncidentList, TierPanel, TimelineCharts } from '../components/Panels'
import { PlaybackBar } from '../components/Shell'
import { Badge, Button, Card, Empty, Kpi, Note, Select } from '../components/ui'
import { POLICY_LABEL, TIER_NAMES, fmt, gb, inr, ms, pct } from '../lib/format'
import { useEpoch, useStore } from '../store'

export const NIGHTFALL_CONFIG = {
  name: 'Operation Nightfall', n_files: 2000, n_epochs: 8, policy: 'P4', backend: 'E1', pop_size: 60, n_gen: 25,
  scenario_keys: ['NIGHTFALL'],
  events: [
    { type: 'critical_surge', epoch: 2, duration: 4, factor: 10.0, sigma_min: 0.8, frac: 0.6, label: 'Critical workload surge' },
    { type: 'set_capacity_frac', epoch: 3, tier: 0, frac: 0.015, label: 'NVMe shelf degraded' },
    { type: 'set_migration_frac', epoch: 3, frac: 0.01, label: 'Migration window cut' },
  ],
}

const QUICK_EVENTS: Record<string, { label: string; ev: Record<string, unknown> }> = {
  surge: { label: 'Critical data surge (×8, 3 days)', ev: { type: 'critical_surge', duration: 3, factor: 8, sigma_min: 0.8, frac: 0.5 } },
  saturate: { label: 'NVMe saturation (2 % of volume)', ev: { type: 'set_capacity_frac', tier: 0, frac: 0.02 } },
  price: { label: 'NVMe price shock (+80 %)', ev: { type: 'price_scale', tier: 0, factor: 1.8 } },
  reversal: { label: 'Workload reversal', ev: { type: 'workload_reversal', frac: 1.0 } },
  migcut: { label: 'Migration restriction (0.5 %)', ev: { type: 'set_migration_frac', frac: 0.005 } },
  expand: { label: 'Expand HDD IOPS ×3', ev: { type: 'iops_scale', tier: 2, factor: 3 } },
}

export function MissionControl() {
  const { sim, rec, idx } = useEpoch()
  const st = useStore()
  const [quick, setQuick] = useState('surge')
  if (!sim) return <Empty title="No experiment loaded">Open one from Experiment History, or start the local API and run a live simulation.</Empty>
  const m = rec ? rec.realized : sim.initial.metrics
  const live = st.source === 'live'
  const activeMoves = rec?.migration.executed_order.length ?? 0
  const placement = rec ? rec.placement : sim.initial.placement
  const crit = (rec?.incidents ?? []).filter(i => i.severity === 'critical').length
  const opt = rec?.optimization
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <Button kind="primary" disabled={!st.online || !!st.busy} title={st.online ? 'Start an interactive session on the local engine' : 'Needs the local API'}
          onClick={() => st.startLive({ ...sim.config, name: sim.config.name.replace(/ \(.*\)$/, '') })}><Play size={14} />Start live simulation</Button>
        <Button disabled={!live || !!st.busy || sim.epochs.length >= sim.config.n_epochs} onClick={() => st.planLive()} title="Observe the next day and run the optimiser; you choose what to apply">
          <Zap size={14} />Optimize now</Button>
        <div className="flex items-center gap-1">
          <Select value={quick} onChange={setQuick} options={Object.entries(QUICK_EVENTS).map(([k, v]) => ({ value: k, label: v.label }))} />
          <Button disabled={!live || !!st.pending} onClick={() => st.injectLive([{ ...QUICK_EVENTS[quick].ev, epoch: sim.epochs.length } as never])}
            title={live ? 'Inject from the next epoch (validated by the engine)' : 'Start a live simulation first'}>Trigger scenario</Button>
        </div>
        <Button onClick={() => st.go('parallel')}><GitCompareArrows size={14} />Compare backends</Button>
        <Button kind="default" onClick={() => st.set({ nightfall: { active: true, stage: 0 } })}><Moon size={14} />Launch Operation Nightfall</Button>
        {live && <Button kind="ghost" onClick={() => st.saveLive()}>Save session</Button>}
        {!st.online && <span className="text-[11.5px] text-mute">Offline replay: live controls need <code className="text-ink">python -m tiermind.api.server</code></span>}
      </div>

      <div className="grid grid-cols-3 gap-3 xl:grid-cols-6">
        <Kpi icon={<Database size={13} />} label="Files" value={m.n_files.toLocaleString()} sub={`${sim.files.class_names.length} synthetic classes`} />
        <Kpi icon={<HardDrive size={13} />} label="Managed storage" value={gb(m.total_gb)} sub={TIER_NAMES.map((t, k) => `${t} ${pct(m.gb[k] / m.total_gb)}`).join(' · ')} />
        <Kpi icon={<IndianRupee size={13} />} label="Storage cost / day" value={inr(m.storage_cost)} sub={`budget ${pct(m.budget_util)} used`} tone={m.budget_util && m.budget_util > 1 ? '#f0516a' : undefined} />
        <Kpi icon={<Timer size={13} />} label="Weighted latency" value={ms(m.latency_ms, 4)} sub="analytical service latency, no queueing" />
        <Kpi icon={<ShieldCheck size={13} />} label="Critical-file SLA" value={pct(m.sla_compliance, 1)} sub={`${m.crit_violations} of ${m.crit_total} violate 1 ms`} tone={m.crit_violations ? '#f0516a' : '#34d399'} />
        <Kpi icon={<Truck size={13} />} label="Migrations" value={activeMoves} sub={rec ? `${gb(rec.realized.moved_gb)} of ${gb(rec.infra.mig_budget_gb)} budget` : 'provisioning'} />
      </div>

      <div className="grid grid-cols-1 gap-3 xl:grid-cols-[1fr_360px]">
        <div className="space-y-3">
          <Card pad={false} title="Virtual data centre" sub={rec ? `Day ${rec.epoch}: placement after the decision, observed demand` : 'Initial provisioning placement'}
            right={<>
              {crit > 0 && <Badge kind="crit">{crit} critical</Badge>}
              <Badge kind="mute">{st.view === 'iso' ? 'isometric' : '2D'}</Badge>
            </>}>
            <div className="grid-bg rounded-b-xl">
              <DataCenter rec={rec} placement={placement} files={sim.files} capacity={rec?.infra.capacity_gb ?? sim.tiers.map(t => t.cap_frac * sim.initial.metrics.total_gb)}
                iopsLimit={rec?.infra.iops_limit ?? sim.tiers.map(t => t.iops * 0.8)} selectedTier={st.selectedTier} selectedFile={st.selectedFile}
                classFilter={st.classFilter} critOnly={st.critOnly} view={st.view} lite={st.lite} playing={st.playing}
                epochMs={3000 / st.speed} onTier={k => st.set({ selectedTier: k })} height={420} />
            </div>
          </Card>
          <PlaybackBar />
        </div>
        <div className="space-y-3">
          {st.pending && <DecisionPanel />}
          <Card title="Infrastructure incidents" right={<Badge kind="mute">day {idx < 0 ? '—' : idx}</Badge>}>
            <div className="max-h-[210px] overflow-auto"><IncidentList incidents={rec?.incidents ?? []} /></div>
          </Card>
          <Card title="Optimisation decision">
            {opt ? (
              <div className="space-y-1.5 text-[12px]">
                <div className="flex flex-wrap gap-1.5">
                  <Badge kind="mute">{POLICY_LABEL[opt.policy] ?? opt.policy}</Badge>
                  {opt.backend && <Badge kind={opt.backend === 'E3' || opt.backend === 'E4' ? 'gpu' : 'cpu'} title={opt.backend_label}>{opt.backend_label}</Badge>}
                  {opt.backend === 'E2' && opt.backend_parallel === false && <Badge kind="warn">no OpenMP: sequential</Badge>}
                  <Badge kind={rec!.selection.status === 'ok' ? 'ok' : rec!.selection.status === 'infeasible' ? 'crit' : 'mute'}>{rec!.selection.status}{rec!.selection.preference ? ` · ${rec!.selection.preference}` : ''}</Badge>
                </div>
                {opt.n_evals !== undefined && <div className="text-mute">{opt.n_gen} generations · {opt.n_evals?.toLocaleString()} candidate evaluations · {fmt(opt.optimizer_wall_s, 2)} s</div>}
                <div className="text-mute">Planned: cost {inr(rec!.pre.storage_cost)} → {inr(rec!.post_plan.storage_cost)}, latency {ms(rec!.pre.latency_ms, 4)} → {ms(rec!.post_plan.latency_ms, 4)}</div>
                {rec!.selection.status === 'infeasible' && <Note kind="crit">No feasible placement: {rec!.selection.applied === 'least_violating' ? 'applied the least-violating candidate (reduces violation)' : 'kept the current placement (no candidate violates less)'}.</Note>}
                <Button small kind="ghost" onClick={() => st.go('pareto')}>Inspect Pareto front →</Button>
              </div>
            ) : <div className="text-[12px] text-mute">{rec ? rec.selection.reason ?? 'No optimisation this epoch.' : 'Initial placement by ' + sim.initial.policy}</div>}
          </Card>
          <Card title="Operational activity" right={<Activity size={14} className="text-mute" />}>
            <div className="max-h-[200px] overflow-auto"><EventFeed events={sim.events} epoch={idx} /></div>
          </Card>
        </div>
      </div>

      {st.selectedTier !== null && (
        <Card title="Tier inspector" right={<Button small kind="ghost" onClick={() => st.set({ selectedTier: null })}>close</Button>}>
          <div className="max-w-md"><TierPanel k={st.selectedTier} m={m} rec={rec} classNames={sim.files.class_names} /></div>
        </Card>
      )}
      {sim.epochs.length > 0 && <TimelineCharts sim={sim} upto={idx} />}
    </div>
  )
}

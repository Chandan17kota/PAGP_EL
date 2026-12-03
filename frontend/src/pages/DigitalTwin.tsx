import { useMemo } from 'react'
import { DataCenter, RACKS } from '../components/DataCenter'
import { FileInspector, FileTable } from '../components/FileInspector'
import { IncidentList, TierPanel } from '../components/Panels'
import { PlaybackBar } from '../components/Shell'
import { Badge, Button, Card, Empty, Note, Tabs } from '../components/ui'
import { CLASS_COLORS, TIER_COLORS, TIER_NAMES, dur, fmt, gb, inr, pct } from '../lib/format'
import { useEpoch, useStore } from '../store'

export function DigitalTwin() {
  const { sim, rec, prevPlacement } = useEpoch()
  const st = useStore()
  const moves = useMemo(() => {
    if (!rec) return []
    return rec.migration.executed_order.map(j => rec.migration.moves[j]).filter(Boolean)
  }, [rec])
  if (!sim) return <Empty title="No simulation loaded" />
  const m = rec ? rec.realized : sim.initial.metrics
  const placement = rec ? rec.placement : sim.initial.placement
  const reasons = moves.reduce<Record<string, number>>((a, mv) => { a[mv.reason] = (a[mv.reason] ?? 0) + 1; return a }, {})
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        <Tabs value={st.view} onChange={v => st.set({ view: v })} tabs={[{ value: 'iso', label: 'Isometric' }, { value: 'flat', label: '2D schematic' }]} />
        <label className="flex items-center gap-1.5 text-[12px] text-mute"><input type="checkbox" checked={st.lite} onChange={e => st.set({ lite: e.target.checked })} />Lightweight graphics (integrated GPUs)</label>
        <label className="flex items-center gap-1.5 text-[12px] text-mute"><input type="checkbox" checked={st.critOnly} onChange={e => st.set({ critOnly: e.target.checked })} />Highlight critical data only</label>
        <div className="flex flex-wrap items-center gap-2 text-[11.5px]">
          {sim.files.class_names.map((c, j) => (
            <label key={c} className="flex items-center gap-1"><input type="checkbox" checked={st.classFilter[j]}
              onChange={e => { const f = [...st.classFilter]; f[j] = e.target.checked; st.set({ classFilter: f }) }} />
              <span style={{ color: CLASS_COLORS[j] }}>{c}</span></label>
          ))}
        </div>
      </div>
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-[1fr_380px]">
        <div className="space-y-3">
          <Card pad={false} title="Digital twin" sub="Drag to pan · wheel to zoom · click a zone or rack. Filtered-out racks are dimmed."
            right={rec && rec.migration.window_exceeded ? <Badge kind="warn">migration window exceeded</Badge> : null}>
            <div className="grid-bg rounded-b-xl">
              <DataCenter rec={rec} placement={placement} files={sim.files} capacity={rec?.infra.capacity_gb ?? sim.tiers.map(t => t.cap_frac * sim.initial.metrics.total_gb)}
                iopsLimit={rec?.infra.iops_limit ?? sim.tiers.map(t => t.iops * 0.8)} selectedTier={st.selectedTier} selectedFile={st.selectedFile}
                classFilter={st.classFilter} critOnly={st.critOnly} view={st.view} lite={st.lite} playing={st.playing} epochMs={3000 / st.speed}
                onTier={k => st.set({ selectedTier: k })} height={540} />
            </div>
          </Card>
          <PlaybackBar />
          <div className="grid grid-cols-3 gap-3">
            {[0, 1, 2].map(k => (
              <Card key={k} className={st.selectedTier === k ? 'ring-1 ring-cyan-500/50' : ''}>
                <TierPanel k={k} m={m} rec={rec} classNames={sim.files.class_names} />
              </Card>
            ))}
          </div>
        </div>
        <div className="space-y-3">
          <Card title="Migration flows" sub={rec ? `Day ${rec.epoch} · lane schedule (documented extension): 20 % of the slower tier's bandwidth` : 'Provisioning'}>
            {rec ? (
              <div className="space-y-2 text-[12px]">
                {Object.entries(rec.migration.lanes).length === 0 && <div className="text-mute">No migrations this epoch.</div>}
                {Object.entries(rec.migration.lanes).map(([lane, l]) => {
                  const [a, b] = lane.split('->').map(Number)
                  return (
                    <div key={lane} className="flex items-center justify-between">
                      <span><span style={{ color: TIER_COLORS[a] }}>{TIER_NAMES[a]}</span> → <span style={{ color: TIER_COLORS[b] }}>{TIER_NAMES[b]}</span> <span className="text-mute">{b < a ? 'promote' : 'demote'}</span></span>
                      <span className="num">{l.n} files · {gb(l.gb)} · {pct(rec.migration.lane_utilisation[lane], 1)} of day</span>
                    </div>
                  )
                })}
                {rec.migration.blocked.length > 0 && <Note kind="warn">{rec.migration.blocked.length} moves could not be sequenced within intermediate capacity and were NOT applied.</Note>}
                <div className="text-mute">Makespan {dur(rec.migration.makespan_s)} of a 24 h epoch. Reasons: {Object.entries(reasons).map(([r, n]) => `${r.replace('_', ' ')} ${n}`).join(' · ') || '—'}</div>
                <div className="max-h-[160px] overflow-auto rounded border border-line/60">
                  <table className="num w-full text-[11px]">
                    <tbody>
                      {moves.slice(0, 200).map(mv => (
                        <tr key={mv.file} className="cursor-pointer border-b border-line/30 hover:bg-white/[0.03]" onClick={() => st.set({ selectedFile: mv.file })}>
                          <td className="px-1.5 py-0.5">#{mv.file}</td>
                          <td><span style={{ color: TIER_COLORS[mv.src] }}>{TIER_NAMES[mv.src]}</span>→<span style={{ color: TIER_COLORS[mv.dst] }}>{TIER_NAMES[mv.dst]}</span></td>
                          <td className="text-right">{fmt(mv.gb, 2)} GB</td>
                          <td className="px-1.5 text-right font-sans text-mute">{mv.reason.replace('_', ' ')}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : <div className="text-[12px] text-mute">Initial placement by {sim.initial.policy}; no migrations.</div>}
          </Card>
          <Card title="Files" right={st.selectedFile !== null && (
            <label className="flex items-center gap-1 text-[11.5px] text-mute"><input type="checkbox" checked={st.followFile} onChange={e => st.set({ followFile: e.target.checked })} />follow</label>
          )}>
            {rec && sim.files.cls ? <FileTable sim={sim} rec={rec} selected={st.selectedFile} onPick={i => st.set({ selectedFile: i })} /> : <div className="text-[12px] text-mute">Advance to day 0 to inspect files.</div>}
          </Card>
          {rec && st.selectedFile !== null && (
            <Card title={`File #${st.selectedFile}`} sub={`logical rack ${(st.selectedFile % RACKS) + 1} · day ${rec.epoch}`} right={<Button small kind="ghost" onClick={() => st.set({ selectedFile: null, followFile: false })}>close</Button>}>
              <FileInspector sim={sim} rec={rec} prev={prevPlacement} fileId={st.selectedFile} />
            </Card>
          )}
          <Card title="Incidents"><IncidentList incidents={rec?.incidents ?? []} /></Card>
          {rec && <Card title="Costs this epoch"><div className="num grid grid-cols-2 gap-1 text-[12px]"><span className="text-mute">storage</span><span>{inr(rec.realized.storage_cost)}</span><span className="text-mute">migration</span><span>{inr(rec.realized.migration_cost)}</span><span className="text-mute">budget</span><span>{inr(rec.infra.budget)}</span><span className="text-mute">forecast error (L1)</span><span>{pct(rec.forecast_error_l1, 1)}</span></div></Card>}
        </div>
      </div>
    </div>
  )
}

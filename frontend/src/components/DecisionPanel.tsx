// Live "Optimize now" flow: begin (observe) -> decide (run the optimiser on the engine) -> inspect the
// candidate set -> apply a preference choice or a specific feasible solution. Infeasible candidates can't be applied.
import { useState } from 'react'
import { useStore } from '../store'
import { BACKEND_LABEL, CONSTRAINT_LABEL, PREF_LABEL, TIER_COLORS, TIER_NAMES, fmt, gb, inr, ms } from '../lib/format'
import { Badge, Button, Card, Note, Select } from './ui'
import { IncidentList } from './Panels'

export function DecisionPanel() {
  const pending = useStore(s => s.pending)
  const sim = useStore(s => s.sim)
  const health = useStore(s => s.health)
  const busy = useStore(s => s.busy)
  const { planLive, commitLive, cancelLive } = useStore.getState()
  const [policy, setPolicy] = useState(sim?.config.policy ?? 'P4')
  const [backend, setBackend] = useState(sim?.config.backend ?? 'E1')
  if (!sim || !pending) return null
  const caps = health?.capabilities.backends ?? {}
  const d = pending.decided
  return (
    <Card title={`Decision for day ${pending.epoch}`} right={<Badge kind="live">live engine</Badge>}
      sub="Measured on the forecast demand. Nothing is applied until you choose.">
      <div className="space-y-3">
        <IncidentList incidents={pending.incidents} max={4} />
        <div className="flex flex-wrap items-end gap-2">
          <Select value={policy} onChange={setPolicy} options={['P4', 'P1', 'P5', 'B4', 'B2', 'B3', 'static'].map(p => ({ value: p, label: p }))} />
          {policy === 'P4' && (
            <Select value={backend} onChange={setBackend} options={['E0', 'E1', 'E2', 'E3', 'E4', 'E5'].map(b => ({
              value: b, label: `${BACKEND_LABEL[b]}${b !== 'E5' && !caps[b]?.available ? ' (unavailable)' : b === 'E2' && caps.E2 && !caps.E2.parallel ? ' (no OpenMP)' : ''}`,
              disabled: b !== 'E5' && !caps[b]?.available,
            }))} />
          )}
          <Button kind="primary" disabled={!!busy} onClick={() => planLive(policy, policy === 'P4' ? backend : undefined)}>{d ? 'Re-run optimiser' : 'Run optimiser'}</Button>
          {busy && <Button kind="danger" small onClick={() => cancelLive()}>Cancel</Button>}
        </div>
        {d && (
          <>
            <div className="text-[11.5px] text-mute">{d.policy}{d.backend ? ` on ${d.backend}` : ''} · {d.F.length} candidates · {d.feasible.filter(Boolean).length} feasible · front {d.front.length} · {fmt(d.wall_s, 2)} s wall</div>
            {d.front.length === 0 && <Note kind="crit">No feasible placement exists for this epoch under the current constraints. Applying the preference policy will report the infeasibility and apply the least-violating candidate only if it violates less than doing nothing.</Note>}
            <div className="grid grid-cols-2 gap-2">
              {Object.entries(d.choices).map(([pref, idx]) => (
                <button key={pref} disabled={!!busy} onClick={() => commitLive({ preference: pref })}
                  className="rounded-lg border border-line bg-panel2 p-2 text-left hover:border-cyan-500/50 disabled:opacity-40">
                  <div className="text-[12px] font-semibold">{PREF_LABEL[pref]}</div>
                  {idx !== null && idx !== undefined ? (
                    <div className="num mt-0.5 text-[11px] text-mute">
                      {inr(d.F[idx][0])} · {ms(d.F[idx][1], 4)} · {gb(d.F[idx][2])}
                      <div className="mt-1 flex h-1.5 overflow-hidden rounded">{d.gb[idx].map((g, k) => <div key={k} style={{ flex: g, background: TIER_COLORS[k] }} />)}</div>
                    </div>
                  ) : <div className="text-[11px] text-rose-300">no feasible choice</div>}
                </button>
              ))}
            </div>
            <div className="max-h-[180px] overflow-auto rounded-lg border border-line">
              <table className="num w-full text-[11px]">
                <thead className="sticky top-0 bg-panel text-mute"><tr><th className="p-1 text-left">#</th><th className="text-right">₹ f1</th><th className="text-right">ms f2</th><th className="text-right">GB f3</th><th className="text-left pl-2">status</th><th /></tr></thead>
                <tbody>
                  {d.F.map((f, i) => ({ f, i })).sort((a, b) => Number(d.feasible[b.i]) - Number(d.feasible[a.i]) || a.f[1] - b.f[1]).slice(0, 60).map(({ f, i }) => (
                    <tr key={i} className="border-t border-line/40">
                      <td className="p-1">{i}{d.front.includes(i) ? ' ★' : ''}</td>
                      <td className="text-right">{fmt(f[0], 1)}</td><td className="text-right">{fmt(f[1], 4)}</td><td className="text-right">{fmt(f[2], 1)}</td>
                      <td className="pl-2 font-sans">{d.feasible[i] ? <span className="text-emerald-300">feasible</span> : <span className="text-rose-300" title={d.violations[i].map(v => CONSTRAINT_LABEL[v] ?? v).join(', ')}>violates {d.violations[i].length}</span>}</td>
                      <td className="pr-1 text-right">{d.feasible[i] && <button className="text-cyan-300 hover:underline disabled:opacity-40" disabled={!!busy} onClick={() => commitLive({ index: i })}>apply</button>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="text-[10.5px] text-mute">★ = feasible non-dominated. Current placement: {TIER_NAMES.map((t, k) => `${t} ${gb(pending.pre.gb[k])}`).join(' · ')}</div>
          </>
        )}
      </div>
    </Card>
  )
}

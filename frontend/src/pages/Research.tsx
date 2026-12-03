import { useEffect } from 'react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Badge, Card, ModeBadge, Note, chartTooltip } from '../components/ui'
import { POLICY_LABEL, fmt, gb, inr, ms, pct } from '../lib/format'
import { useStore } from '../store'

const PCOL: Record<string, string> = { static: '#64748b', B2: '#f472b6', B3: '#fb7185', B4: '#fbbf24', P1: '#a78bfa', P5: '#60a5fa', P4: '#22d3ee' }

export function PolicyEvidence() {
  const doc = useStore(s => s.policies)
  const n = useStore(s => s.experiments.length)
  useEffect(() => { if (!doc && n) useStore.getState().openFirst(e => e.schema === 'tiermind-gpu/policies') }, [doc, n])
  if (!doc) return <Note>No policy comparison recorded (python -m tiermind.experiments.run policies).</Note>
  const epochs = doc.results[doc.policies[0]]?.series.map(s => s.epoch) ?? []
  const data = (key: 'latency_ms' | 'storage_cost' | 'moved_gb') => epochs.map((e, i) => ({ e, ...Object.fromEntries(doc.policies.map(p => [p, doc.results[p].series[i]?.[key]])) }))
  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2 text-[12px]"><b>{doc.name}</b><ModeBadge mode={doc.provenance.mode} /><span className="text-mute">same seed, workload trace and events for every policy</span></div>
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
        {(['latency_ms', 'storage_cost'] as const).map(k => (
          <div key={k} className="rounded-xl border border-line p-2" style={{ height: 230 }}>
            <div className="px-1 text-[11.5px] text-mute">{k === 'latency_ms' ? 'Realised weighted latency (ms)' : 'Realised storage cost (₹/day)'}</div>
            <ResponsiveContainer height="90%">
              <LineChart data={data(k)}>
                <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="e" /><YAxis width={50} domain={['auto', 'auto']} /><Tooltip {...chartTooltip} formatter={(v) => fmt(Number(v), 4)} /><Legend wrapperStyle={{ fontSize: 11 }} />
                {doc.policies.map(p => <Line key={p} dataKey={p} stroke={PCOL[p]} strokeWidth={p === 'P4' ? 2.5 : 1.3} dot={false} isAnimationActive={false} />)}
              </LineChart>
            </ResponsiveContainer>
          </div>
        ))}
      </div>
      <table className="num w-full text-[12px]">
        <thead className="text-mute"><tr><th className="text-left">policy</th><th className="text-right">mean latency</th><th className="text-right">mean cost/day</th><th className="text-right">total moved</th><th className="text-right">mean SLA</th><th className="text-right">infeasible days</th><th className="text-right">incidents</th></tr></thead>
        <tbody>
          {doc.policies.map(p => {
            const s = doc.results[p].summary
            return (
              <tr key={p} className="border-t border-line/40">
                <td className="py-1 font-sans" style={{ color: PCOL[p] }}>{POLICY_LABEL[p] ?? p}</td>
                <td className="text-right">{ms(s.mean_latency_ms, 4)}</td><td className="text-right">{inr(s.mean_storage_cost)}</td><td className="text-right">{gb(s.total_moved_gb)}</td>
                <td className="text-right">{pct(s.mean_sla_compliance, 1)}</td><td className="text-right">{s.infeasible_epochs}</td><td className="text-right">{s.incidents}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <div className="text-[11px] text-mute">“Infeasible days” counts epochs whose applied placement violates at least one constraint (reported, never hidden). Lower latency at higher cost is a trade-off, not a win; read the columns together.</div>
    </div>
  )
}

export function Research() {
  return (
    <div className="mx-auto max-w-5xl space-y-3 text-[13px] leading-relaxed">
      <Card title="What this laboratory demonstrates — three separate contributions">
        <ol className="list-decimal space-y-2 pl-5">
          <li><b>Better storage placement</b> through cost-aware, semantic, multi-objective optimisation (NSGA-II, P4) compared with heuristics (B2–B4, P1, P5) on the same workload trace. Evidence: policy comparison below, Pareto Intelligence.</li>
          <li><b>Faster computation</b> of the same mathematics through parallel execution (E0 NumPy → E1 C++ → E2 OpenMP → E3/E4 CUDA). Evidence: equal-work comparisons, which must agree numerically. Evidence: Parallel Reality mode 1, Performance Laboratory.</li>
          <li><b>Possibly better decisions under a deadline</b>: a faster evaluator completes more generations in the same wall-clock time. This is measured, not assumed — more evaluations do not guarantee a better front. Evidence: Parallel Reality modes 2 and 3.</li>
        </ol>
      </Card>
      <Card title="Contribution 1 evidence: placement policies on one workload"><PolicyEvidence /></Card>
      <Card title="Model (TierMind, reused from the research engine)">
        <div className="space-y-2">
          <p>Each epoch (one simulated day) assigns every file i to a tier xᵢ ∈ {'{'}0 NVMe, 1 SSD, 2 HDD{'}'} minimising</p>
          <pre className="overflow-x-auto rounded-lg bg-panel2 p-3 font-mono text-[12px]">{`f1 = Σ price[xᵢ]·sᵢ + μ·moved          (₹/day, μ = 0.5 ₹/GB)
f2 = Σ wᵢ·L[i,xᵢ] / Σ wᵢ                (ms), wᵢ = (1 + 3σᵢ)·λᵢ
f3 = moved = Σ [xᵢ ≠ pᵢ]·sᵢ               (GB)
subject to  storage ≤ B,  GB_k ≤ C_k,  IOPS_k ≤ 0.8·P_k,
            critical (σ ≥ 0.8) files on tiers with L ≤ 1 ms,  moved ≤ M`}</pre>
          <p>Every backend returns the same 11 aggregates per candidate; one host function derives F and G, so the backend can only change speed and summation-order rounding (verified ≤ 1e-10 relative, integer counts exact).</p>
        </div>
      </Card>
      <Card title="Simulation lifecycle (tiermind/simulation/twin.py)">
        <ol className="list-decimal space-y-1 pl-5">
          <li>The file universe and the whole demand trace are generated from the seed <b>before</b> any policy runs (identical inputs for every comparison).</li>
          <li>Begin epoch: apply scenario events, activate arrivals, forecast demand by EWMA (α = 0.3), measure the current placement, raise incidents.</li>
          <li>Decide: run the policy on the forecast problem. Pre/post are compared on the <i>same</i> forecast demand.</li>
          <li>Commit: preference policy over the feasible Pareto front (or the user's choice). If nothing is feasible, the infeasibility is reported and the least-violating candidate is applied only if it violates less than doing nothing.</li>
          <li>Migrate: explicit move list, capacity-safe execution order, per-lane timing; blocked moves are not applied.</li>
          <li>The day happens: observed demand is revealed; realised metrics and the no-action counterfactual are computed under it.</li>
        </ol>
      </Card>
      <Card title="Labels used throughout the interface">
        <div className="flex flex-wrap gap-2">
          <Badge kind="live">● Live · local engine</Badge><span className="text-mute">computed now by the Python engine on this machine</span>
          <Badge kind="replay">Replay · recorded</Badge><span className="text-mute">a recorded document, with its hardware/provenance</span>
          <Badge kind="analytical">analytical</Badge><span className="text-mute">formula from measured inputs (Amdahl, launch geometry)</span>
          <Badge kind="schematic">schematic</Badge><span className="text-mute">educational visualisation, not telemetry</span>
        </div>
      </Card>
      <Card title="Documented extensions and known limitations">
        <ul className="list-disc space-y-1 pl-5 text-mute">
          <li>All files, demand and scenarios are synthetic (seeded); they are not enterprise traces.</li>
          <li>Latency is the analytical per-IO service latency (no queueing). Displayed as such.</li>
          <li>Migration sequencing and timing (20 % bandwidth share, capacity-safe order) is a simulation extension, not part of the original model; it never changes the optimisation objective.</li>
          <li>Infrastructure capacity is fixed at cap_frac × initial volume; the cost budget follows data volume at contract prices, so price shocks are not compensated.</li>
          <li>The P4 NSGA-II driver is a documented reconstruction (the original tierlab code was unavailable); P1/B2–B4/repair are bit-identical ports verified by golden tests.</li>
          <li>Move explanations for NSGA-II are interpretations of the selected solution backed by exact counterfactuals, not causal reasons.</li>
          <li>The Windows build has no OpenMP; E2 there executes sequentially and is labelled so. CUDA results come only from validated Colab runs.</li>
        </ul>
      </Card>
      <Card title="Running it">
        <pre className="overflow-x-auto rounded-lg bg-panel2 p-3 font-mono text-[12px]">{`start.bat                         # Windows: API + built frontend on http://127.0.0.1:8765
python -m tiermind.api.server     # API only (serves frontend/dist when built)
cd frontend && npm run dev        # dev UI on :5173 (proxies /api)
cd frontend && npm run preview    # offline replay of the bundled package, no Python needed
python -m tiermind.experiments.run demo-pack && python tools/bundle_demo.py`}</pre>
      </Card>
    </div>
  )
}

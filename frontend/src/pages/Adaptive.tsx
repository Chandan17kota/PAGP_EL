import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from 'recharts'
import { Badge, Button, Card, Empty, ModeBadge, Note, chartTooltip } from '../components/ui'
import { BACKEND_COLORS, BACKEND_LABEL, dur, fmt } from '../lib/format'
import { useStore } from '../store'

export function Adaptive() {
  const st = useStore()
  const doc = st.adaptiveDoc ?? (st.sim?.config.backend === 'E5' ? st.sim : null)
  if (!doc) {
    const e = st.experiments.find(x => x.backend === 'E5')
    return (
      <Empty title="No adaptive (E5) run loaded">
        E5 calibrates every admitted backend with short measured runs, fits t(P, N) = a + b·P·N and picks the lowest predicted time with hysteresis.
        {e && <div className="mt-3"><Button kind="primary" onClick={() => st.openEntry(e)}>Open “{e.name}”</Button></div>}
      </Empty>
    )
  }
  const cal = doc.epochs.find(r => r.optimization?.calibration)?.optimization?.calibration
  const decisions = doc.epochs.filter(r => r.optimization?.adaptive).map(r => ({ epoch: r.epoch, ...r.optimization!.adaptive!, measured: r.optimization!.evaluator && Number(r.optimization!.evaluator.calls) ? Number(r.optimization!.evaluator.total_ms) / 1e3 / Number(r.optimization!.evaluator.calls) : null }))
  const keys = cal?.fits.map(f => f.backend) ?? []
  const pts = cal?.fits.flatMap(f => f.points.map(([w, s]) => ({ backend: f.backend, w, ms: s * 1e3 }))) ?? []
  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2"><span className="text-[13px] font-semibold">{doc.name}</span><ModeBadge mode={doc.provenance.mode} /></div>
      <Note>The selector is built only from measurements taken on the machine that ran it ({doc.provenance.hardware.cpu_model ?? 'unknown CPU'}{doc.provenance.hardware.gpu?.available ? `, ${doc.provenance.hardware.gpu.name}` : ', no CUDA device'}). Backends that are unavailable, fail agreement with E1, or duplicate another backend are excluded with a reason — a CPU fallback is never labelled as GPU computation.</Note>
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-3">
        <Card title="Admission" sub="availability + agreement vs E1 before any timing">
          <div className="space-y-1.5 text-[12px]">
            {keys.map(k => <div key={k} className="flex justify-between"><span style={{ color: BACKEND_COLORS[k] }}>{BACKEND_LABEL[k]}</span><Badge kind="ok">admitted</Badge></div>)}
            {Object.entries(cal?.excluded ?? {}).map(([k, why]) => <div key={k}><div className="flex justify-between"><span className="text-mute">{BACKEND_LABEL[k]}</span><Badge kind="mute">excluded</Badge></div><div className="text-[11px] text-mute">{why}</div></div>)}
          </div>
        </Card>
        <Card title="Calibration fits t = a + b·P·N" sub={cal ? `N = ${cal.N.toLocaleString()}, P ∈ {${cal.sizes.join(', ')}}, median of ${cal.reps}` : ''}>
          <div style={{ height: 200 }}>
            <ResponsiveContainer>
              <ScatterChart>
                <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="w" type="number" name="P·N" tickFormatter={v => `${fmt(v / 1e3, 0)}k`} /><YAxis dataKey="ms" type="number" name="ms" width={44} /><ZAxis range={[40, 40]} />
                <Tooltip {...chartTooltip} /><Legend wrapperStyle={{ fontSize: 11 }} />
                {keys.map(k => <Scatter key={k} name={k} data={pts.filter(p => p.backend === k)} fill={BACKEND_COLORS[k]} line isAnimationActive={false} />)}
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div className="num space-y-0.5 text-[11px]">{cal?.fits.map(f => <div key={f.backend}>{f.backend}: a = {dur(f.a_s)}, b = {fmt(f.b_s_per_elem * 1e9, 3)} ns/element</div>)}</div>
        </Card>
        <Card title="Per-epoch decisions" sub="predicted vs measured evaluator call; 15 % gain for 2 epochs to switch">
          <div style={{ height: 200 }}>
            <ResponsiveContainer>
              <LineChart data={decisions.map(d => ({ epoch: d.epoch, ...Object.fromEntries(Object.entries(d.predicted_s).map(([k, v]) => [k, v * 1e3])), measured: d.measured !== null ? d.measured * 1e3 : null }))}>
                <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="epoch" /><YAxis width={44} unit=" ms" /><Tooltip {...chartTooltip} formatter={(v) => `${fmt(Number(v), 3)} ms`} /><Legend wrapperStyle={{ fontSize: 11 }} />
                {keys.map(k => <Line key={k} dataKey={k} name={`${k} predicted`} stroke={BACKEND_COLORS[k]} strokeDasharray="4 3" dot={false} isAnimationActive={false} />)}
                <Line dataKey="measured" name="chosen, measured" stroke="#ffffff" isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
      <Card title="Backend selection history">
        <table className="num w-full text-[12px]">
          <thead className="text-mute"><tr><th className="text-left">day</th><th className="text-left">chosen</th>{keys.map(k => <th key={k} className="text-right">{k} predicted</th>)}<th className="text-right">measured call</th><th className="pl-3 text-left">reason</th></tr></thead>
          <tbody>
            {decisions.map(d => (
              <tr key={d.epoch} className="border-t border-line/40">
                <td className="py-1">{d.epoch}</td><td style={{ color: BACKEND_COLORS[d.chosen] }}>{BACKEND_LABEL[d.chosen]}</td>
                {keys.map(k => <td key={k} className="text-right">{dur(d.predicted_s[k])}</td>)}
                <td className="text-right">{dur(d.measured)}</td><td className="pl-3 font-sans text-mute">{d.reason}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </div>
  )
}

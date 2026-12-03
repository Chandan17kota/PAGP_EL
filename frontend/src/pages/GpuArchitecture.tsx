// GPU Architecture Explorer: an EDUCATIONAL EXECUTION SCHEMATIC of parallel_engine/cuda/tm_cuda.cu.
// Launch geometry, shared-memory sizes and byte counts are computed with the same formulas as the host code
// (tm_cuda_eval); values in the matrix / file / reduction stages are real numbers from the loaded experiment.
// Nothing here is live GPU telemetry; measured kernel times (if recorded) are shown separately.
import { ChevronLeft, ChevronRight, Pause, Play } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Badge, Button, Card, Field, Note, Select, Stat, Tabs } from '../components/ui'
import { BACKEND_COLORS, TIER_COLORS, TIER_NAMES, fmt } from '../lib/format'
import { MODEL } from '../lib/model'
import { useEpoch, useStore } from '../store'

const STAGES = ['Candidate matrix', 'Work decomposition', 'File-level computation', 'Memory architecture', 'Parallel reduction', 'Back to the CPU']
const AGG = ['storage', 'w·latency', 'moved GB', 'GB NVMe', 'GB SSD', 'GB HDD', 'IOPS NVMe', 'IOPS SSD', 'IOPS HDD', 'critical bad', 'invalid']
const bytes = (b: number) => (b >= 1 << 30 ? `${fmt(b / (1 << 30), 2)} GiB` : b >= 1 << 20 ? `${fmt(b / (1 << 20), 2)} MiB` : b >= 1024 ? `${fmt(b / 1024, 1)} KiB` : `${fmt(b, 0)} B`)

function geometry(v: 'E3' | 'E4', N: number, P: number, B: number, T: number, sms: number, xb: number) {
  if (v === 'E3') {
    const gx = Math.ceil(N / B)
    return { grid: [gx, P], blocks: gx * P, threads: gx * B * P, smem: 11 * B * 8, iters: 1, partials: 0, atomics: gx * P * 11,
      perElem: xb + 8 + 8 + 1 + 8 + 8 + 1, regs: 11 * 8, tile: 1, finish: 0 }
  }
  const gy = Math.ceil(P / T), fblocks = Math.ceil(N / B)
  const gx = Math.min(Math.max(1, Math.ceil((8 * sms) / gy)), fblocks)
  return { grid: [gx, gy], blocks: gx * gy, threads: gx * gy * B, smem: (B / 32) * T * 11 * 8, iters: Math.ceil(N / (gx * B)),
    partials: P * gx * 11 * 8, atomics: 0, perElem: 1 + 65 / T, regs: (9 * 8 + 2 * 4) * T, tile: T, finish: P * 11 }
}

export function GpuArchitecture() {
  const { sim, rec } = useEpoch()
  const comparison = useStore(s => s.comparison)
  const [stage, setStage] = useState(0)
  const [v, setV] = useState<'E3' | 'E4'>('E4')
  const [N, setN] = useState(100000)
  const [P, setP] = useState(100)
  const [B, setB] = useState(256)
  const [T, setT] = useState(4)
  const sms = comparison?.provenance.hardware.gpu?.sms ?? 40
  const xb = v === 'E3' ? 4 : 1
  const g = geometry(v, N, P, B, T, sms, xb)
  const ms = rec?.optimization?.matrix_sample
  const [cell, setCell] = useState<{ r: number; c: number } | null>(null)
  const [step, setStep] = useState(0)
  const [auto, setAuto] = useState(false)
  useEffect(() => { if (!auto) return; const id = setInterval(() => setStep(s => (s + 1) % 9), 900); return () => clearInterval(id) }, [auto])

  // real per-lane contributions for the reduction stage: wlat[i, x_i] of 32 sampled files, candidate row 0
  const lanes = useMemo(() => {
    if (!sim || !rec || !ms || !sim.files.L_ms || !rec.lam_hat) return null
    const vals: { file: number; tier: number; v: number }[] = []
    for (let j = 0; j < Math.min(32, ms.files.length); j++) {
      const i = ms.files[j], k = ms.genes[0][j]
      const w = (1 + MODEL.beta * (sim.files.sigma0?.[i] ?? 0)) * rec.lam_hat[i]
      vals.push({ file: i, tier: k, v: w * sim.files.L_ms[i][k] })
    }
    while (vals.length < 32) vals.push({ file: -1, tier: 0, v: 0 })
    return vals
  }, [sim, rec, ms])
  const shuffle = useMemo(() => {
    if (!lanes) return []
    const levels = [lanes.map(l => l.v)]
    for (const off of [16, 8, 4, 2, 1]) {
      const p = levels[levels.length - 1]
      levels.push(p.map((x, i) => (i + off < 32 ? x + p[i + off] : x)))
    }
    return levels
  }, [lanes])

  const measured = comparison?.equal_work.flatMap(e => e.rows.filter(r => (r.backend === 'E3' || r.backend === 'E4') && r.status === 'ok').map(r => ({ ...r, N: e.N, P: e.P }))) ?? []

  return (
    <div className="space-y-3">
      <Note kind="warn"><b>Educational execution schematic</b> of <code>parallel_engine/cuda/tm_cuda.cu</code>. Launch geometry and memory sizes use the same formulas as the host code; byte counts are analytical. It is not live GPU telemetry. Values in stages 1, 3 and 5 are real numbers from the loaded experiment ({sim?.name ?? 'none'}, day {rec?.epoch ?? '—'}).</Note>
      <div className="flex flex-wrap items-end gap-3 rounded-xl border border-line bg-panel px-3 py-2">
        <Field label="kernel"><Tabs value={v} onChange={x => { setV(x); if (x === 'E3' && B > 512) setB(256) }} tabs={[{ value: 'E3', label: 'E3 basic' }, { value: 'E4', label: 'E4 optimised' }]} /></Field>
        <Field label="files N (conceptual)"><Select value={String(N)} onChange={x => setN(Number(x))} options={[1000, 10000, 100000, 1000000].map(n => ({ value: String(n), label: n.toLocaleString() }))} /></Field>
        <Field label="population P"><Select value={String(P)} onChange={x => setP(Number(x))} options={[50, 100, 200, 500].map(n => ({ value: String(n), label: String(n) }))} /></Field>
        <Field label="threads / block"><Select value={String(B)} onChange={x => setB(Number(x))} options={(v === 'E3' ? [64, 128, 256, 512] : [64, 128, 256, 512, 1024]).map(n => ({ value: String(n), label: String(n) }))} /></Field>
        {v === 'E4' && <Field label="candidate tile T"><Select value={String(T)} onChange={x => setT(Number(x))} options={[1, 2, 4, 8].map(n => ({ value: String(n), label: String(n) }))} /></Field>}
        <div className="text-[11px] text-mute">SMs: {sms} ({comparison?.provenance.hardware.gpu?.name ?? 'T4 default'})</div>
      </div>
      <div className="flex items-center gap-1 overflow-x-auto">
        {STAGES.map((s, i) => (
          <button key={s} onClick={() => setStage(i)} className={`whitespace-nowrap rounded-lg border px-3 py-1.5 text-[12px] ${stage === i ? 'border-lime-400/50 bg-lime-500/10 text-lime-200' : 'border-line text-mute hover:text-ink'}`}>
            <span className="num mr-1.5 opacity-60">{i + 1}</span>{s}
          </button>
        ))}
        <div className="ml-auto flex gap-1">
          <Button small kind="ghost" disabled={stage === 0} onClick={() => setStage(stage - 1)}><ChevronLeft size={14} /></Button>
          <Button small kind="ghost" disabled={stage === STAGES.length - 1} onClick={() => setStage(stage + 1)}><ChevronRight size={14} /></Button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 xl:grid-cols-[1fr_340px]">
        <Card title={`${stage + 1}. ${STAGES[stage]}`}>
          {stage === 0 && (
            ms && sim ? (
              <div className="space-y-2">
                <div className="text-[12.5px] text-mute">Population = matrix X (P rows = candidate placements × N columns = files), each gene ∈ {'{0,1,2}'}. Sample: {ms.rows.length} candidates × {ms.files.length} files of the real day-{rec?.epoch} population (P = {rec?.optimization?.population.F.length}, N = {rec?.active_files}). One evaluation = {(rec!.active_files * (rec?.optimization?.population.F.length ?? 0)).toLocaleString()} file-candidate contributions.</div>
                <div className="overflow-x-auto">
                  <div className="inline-grid gap-[2px]" style={{ gridTemplateColumns: `repeat(${ms.files.length}, 11px)` }}>
                    {ms.genes.flatMap((row, r) => row.map((k, c) => (
                      <button key={`${r}-${c}`} onClick={() => setCell({ r, c })} title={`candidate ${ms.rows[r]}, file #${ms.files[c]}: ${TIER_NAMES[k]}`}
                        className={`h-[11px] w-[11px] rounded-[2px] ${cell?.r === r && cell?.c === c ? 'ring-2 ring-white' : ''}`} style={{ background: TIER_COLORS[k], opacity: 0.85 }} />
                    )))}
                  </div>
                </div>
                {cell && <div className="num text-[12px]">gene X[{ms.rows[cell.r]}, #{ms.files[cell.c]}] = {ms.genes[cell.r][cell.c]} ({TIER_NAMES[ms.genes[cell.r][cell.c]]}) — stored as 1 byte (uint8) in E4, int32 in E3/S0.</div>}
              </div>
            ) : <Note>Load a P4 simulation epoch to see a real candidate matrix sample.</Note>
          )}
          {stage === 1 && <Decomposition v={v} g={g} B={B} T={T} P={P} N={N} />}
          {stage === 2 && <FileStage />}
          {stage === 3 && <MemoryStage v={v} g={g} N={N} P={P} T={T} xb={xb} />}
          {stage === 4 && (
            lanes ? (
              <div className="space-y-2">
                <div className="flex items-center gap-2">
                  <Button small onClick={() => setAuto(!auto)}>{auto ? <Pause size={13} /> : <Play size={13} />}{auto ? 'pause' : 'animate'}</Button>
                  <input type="range" min={0} max={8} value={step} onChange={e => { setAuto(false); setStep(Number(e.target.value)) }} />
                  <span className="text-[12px] text-mute">{['per-lane register values', 'shfl_down offset 16', 'offset 8', 'offset 4', 'offset 2', 'offset 1: lane 0 holds the warp sum', `lane 0 → shared slot sm[warp][t][a]`, `fixed-order sum over ${B / 32} warps → part[c][block][a]`, 'k_finish: fixed-order sum over blocks → out[c][a]'][step]}</span>
                </div>
                <svg viewBox="0 0 660 130" className="w-full">
                  {Array.from({ length: 32 }, (_, i) => {
                    const lvl = Math.min(step, 5)
                    const val = shuffle[lvl][i]
                    const active = step >= 1 && step <= 5 && i + [16, 8, 4, 2, 1][step - 1] < 32 && i < 32 >> step
                    const done = step >= 5 && i === 0
                    return (
                      <g key={i} transform={`translate(${8 + i * 20.3},20)`}>
                        <rect width="18" height="40" rx="3" fill={done ? '#76e36b' : active ? '#22d3ee55' : '#16223b'} stroke={i < (32 >> Math.min(step, 5)) ? '#22d3ee' : '#24324f'} />
                        <text x="9" y="-5" textAnchor="middle" fontSize="8" fill="#8090ad">{i}</text>
                        <text x="9" y="24" textAnchor="middle" fontSize="7" fill="#dbe4f5" transform="rotate(-90 9 24)">{fmt(val, 2)}</text>
                        {active && <line x1="9" y1="42" x2={9 + [16, 8, 4, 2, 1][step - 1] * 20.3} y2="42" stroke="#22d3ee55" />}
                      </g>
                    )
                  })}
                  <text x="8" y="100" fontSize="11" fill="#8090ad">lane values = wᵢ·L[i, xᵢ] of 32 real files of candidate 0 (day {rec?.epoch}); warp sum = {fmt(shuffle[5]?.[0], 4)} (= Σ of the 32 contributions)</text>
                </svg>
                <div className="grid grid-cols-4 gap-2 text-[11.5px]">
                  {[['registers', `${g.tile} candidate(s) × 11 accumulators per thread`], ['warp shuffle', '5 steps, no shared memory, no __syncthreads'], ['shared memory', `${B / 32} warp slots × ${g.tile} × 11 doubles = ${bytes(g.smem)}`], ['2nd stage', v === 'E4' ? `k_finish over ${g.grid[0]} blocks, fixed order → bit-reproducible` : 'E3: atomicAdd per block (order not fixed)']].map(([a, b]) => (
                    <div key={a} className={`rounded-lg border p-2 ${step >= ['registers', 'warp shuffle', 'shared memory', '2nd stage'].indexOf(a) * 2 ? 'border-lime-500/40' : 'border-line'}`}><div className="font-semibold">{a}</div><div className="text-mute">{b}</div></div>
                  ))}
                </div>
                {v === 'E3' && <Note>E3 does not use warp shuffle: it is a shared-memory tree reduction ({Math.log2(B)} steps with __syncthreads) over {bytes(11 * B * 8)} per block, then {g.atomics.toLocaleString()} atomicAdds. Switch to E4 to follow the shuffle path.</Note>}
              </div>
            ) : <Note>Load a P4 simulation with per-file data to animate the reduction with real values.</Note>
          )}
          {stage === 5 && (
            <div className="space-y-3 text-[12.5px]">
              <svg viewBox="0 0 660 150" className="w-full">
                {[
                  { x: 10, t: 'GPU: out[P×11]', s: bytes(P * 11 * 8), c: '#76e36b' },
                  { x: 175, t: 'D2H (PCIe)', s: `${bytes(P * 11 * 8)} per call`, c: '#fbbf24' },
                  { x: 340, t: 'host: derive()', s: 'F (P×3), G (P×10)', c: '#8b8cf6' },
                  { x: 505, t: 'NSGA-II on CPU', s: 'sort, crowding, selection', c: '#8b8cf6' },
                ].map((b, i) => (
                  <g key={i}>
                    <rect x={b.x} y="40" width="145" height="60" rx="8" fill="#111a2e" stroke={b.c} />
                    <text x={b.x + 72} y="66" textAnchor="middle" fontSize="12" fill="#dbe4f5">{b.t}</text>
                    <text x={b.x + 72} y="84" textAnchor="middle" fontSize="10" fill="#8090ad">{b.s}</text>
                    {i < 3 && <path d={`M${b.x + 147} 70 L${b.x + 173} 70`} stroke="#8090ad" markerEnd="url(#ar)" />}
                  </g>
                ))}
                <defs><marker id="ar" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#8090ad" /></marker></defs>
                <text x="10" y="130" fontSize="11" fill="#8090ad">Per generation only O(P) values cross PCIe (plus the P×N uint8 offspring matrix H2D in the current pymoo driver).</text>
              </svg>
              <div>Every backend returns the same 11 aggregates per candidate ({AGG.join(', ')}). The single host function <code>objectives.derive</code> turns them into 3 objectives and 10 normalised constraints, so changing backend cannot change the optimisation problem — only summation order (≤ 1e-10 relative).</div>
              <div>Non-dominated sorting and crowding are O(P²) on 3 objectives: tiny, branch-heavy work that stays on the CPU (profiled: &lt; 1 % of runtime).</div>
            </div>
          )}
        </Card>
        <div className="space-y-3">
          <Card title="Launch geometry (from host code)" right={<Badge kind="analytical">analytical</Badge>}>
            <Stat label="grid" value={`(${g.grid[0].toLocaleString()}, ${g.grid[1].toLocaleString()})`} />
            <Stat label="blocks × threads" value={`${g.blocks.toLocaleString()} × ${B}`} />
            <Stat label="warps / block" value={B / 32} />
            <Stat label="elements (P·N)" value={(N * P).toLocaleString()} />
            <Stat label="grid-stride iterations / thread" value={g.iters} />
            <Stat label="shared memory / block" value={bytes(g.smem)} />
            <Stat label="accumulator registers / thread" value={bytes(g.regs)} />
            <Stat label="global bytes / element" value={fmt(g.perElem, 2)} />
            {v === 'E4' ? <Stat label="partials (2-stage)" value={bytes(g.partials)} /> : <Stat label="atomicAdds" value={g.atomics.toLocaleString()} />}
            <Stat label="genes H2D per call" value={bytes(N * P * xb)} />
          </Card>
          <Card title="Measured on a GPU" right={<Badge kind={measured.length ? 'replay' : 'mute'}>{measured.length ? 'recorded' : 'none yet'}</Badge>}>
            {measured.length ? (
              <table className="num w-full text-[11.5px]"><tbody>
                {measured.map((r, i) => <tr key={i}><td style={{ color: BACKEND_COLORS[r.backend] }}>{r.backend}</td><td>N={r.N.toLocaleString()}</td><td className="text-right">{fmt(r.kernel_ms, 3)} ms kernel</td><td className="text-right">{fmt(r.median_ms, 3)} ms total</td></tr>)}
              </tbody></table>
            ) : <div className="text-[12px] text-mute">No validated CUDA measurement in the loaded comparison. Run <code>notebooks/TierMind_GPU_Master.ipynb</code> on a Colab T4: it compiles, runs the agreement tests, and records kernel/H2D/D2H times.</div>}
          </Card>
        </div>
      </div>
    </div>
  )
}

function Decomposition({ v, g, B, T, P, N }: { v: 'E3' | 'E4'; g: ReturnType<typeof geometry>; B: number; T: number; P: number; N: number }) {
  const showX = Math.min(g.grid[0], 12), showY = Math.min(g.grid[1], 6)
  return (
    <div className="space-y-3 text-[12.5px]">
      <svg viewBox="0 0 660 250" className="w-full">
        <text x="0" y="12" fontSize="11" fill="#8090ad">blockIdx.x → {v === 'E3' ? 'file chunks of B files' : 'file blocks (grid-stride)'}  ·  blockIdx.y ↓ {v === 'E3' ? 'one candidate' : `tile of T = ${T} candidates`}</text>
        {Array.from({ length: showY }, (_, y) => Array.from({ length: showX }, (_, x) => (
          <g key={`${x}-${y}`} transform={`translate(${10 + x * 52},${24 + y * 36})`}>
            <rect width="48" height="32" rx="4" fill={x === 0 && y === 0 ? '#76e36b33' : '#111a2e'} stroke={x === 0 && y === 0 ? '#76e36b' : '#24324f'} />
            {Array.from({ length: Math.min(8, B / 32) }, (_, w) => <rect key={w} x={3 + (w % 4) * 11} y={4 + Math.floor(w / 4) * 13} width="9" height="11" rx="1.5" fill="#22d3ee55" />)}
          </g>
        )))}
        {g.grid[0] > showX && <text x={10 + showX * 52} y="44" fontSize="14" fill="#8090ad">… ×{g.grid[0].toLocaleString()}</text>}
        {g.grid[1] > showY && <text x="14" y={24 + showY * 36 + 14} fontSize="14" fill="#8090ad">⋮ ×{g.grid[1].toLocaleString()}</text>}
      </svg>
      {v === 'E3' ? (
        <div>E3 <code>k_basic</code>: <b>one thread per (candidate, file) element</b>. Thread (blockIdx.x·B + tid, blockIdx.y = c) reads gene X[c·N+i] and the file's table entries, writes its 11 values to shared memory, then the block tree-reduces and issues 11 atomicAdds. Grid = ({g.grid[0].toLocaleString()} × {P}) = {g.blocks.toLocaleString()} blocks for {(N * P).toLocaleString()} elements.</div>
      ) : (
        <div>E4 <code>k_opt&lt;T={T}&gt;</code>: block (bx, by) owns candidates by·T … by·T+{T - 1}. Each thread walks files i = bx·B + tid, + gx·B, … (grid-stride, {g.iters} iteration{g.iters > 1 ? 's' : ''}), loads that file's metadata <b>once</b> into registers and reuses it for all {T} candidates (coalesced 1-byte gene reads along the file axis). gx = min(⌈8·SMs/gy⌉, ⌈N/B⌉) = {g.grid[0]} so ~8 blocks per SM.</div>
      )}
      <div className="text-[11px] text-mute">Highlighted: block (0,0) and its {B / 32} warps (up to 8 drawn).</div>
    </div>
  )
}

function FileStage() {
  const { sim, rec } = useEpoch()
  const ms = rec?.optimization?.matrix_sample
  const [j, setJ] = useState(0)
  if (!sim || !rec || !ms || !sim.files.L_ms || !rec.lam_hat) return <Note>Load a P4 simulation epoch with per-file data.</Note>
  const i = ms.files[j], k = ms.genes[0][j]
  const s = sim.files.size_gb![i], sig = sim.files.sigma0![i], lam = rec.lam_hat[i]
  const w = (1 + MODEL.beta * sig) * lam
  const p = Number((rec.epoch > 0 ? sim.epochs[rec.epoch - 1].placement : sim.initial.placement)[i])
  const bad = sig >= MODEL.tau && sim.files.L_ms[i][k] > MODEL.lmax
  const rows: [string, string, string][] = [
    ['storage += cost[i,k]', `price[${k}]·sᵢ = ${fmt(rec.infra.price[k], 4)}·${fmt(s, 3)}`, fmt(rec.infra.price[k] * s, 5)],
    ['w·latency += wlat[i,k]', `wᵢ·L[i,k] = ${fmt(w, 4)}·${fmt(sim.files.L_ms[i][k], 4)}`, fmt(w * sim.files.L_ms[i][k], 5)],
    ['moved += sᵢ if k ≠ pᵢ', `k=${k}, p=${p}`, k !== p ? fmt(s, 4) : '0'],
    [`GB[${TIER_NAMES[k]}] += sᵢ`, 'branch-free select on k', fmt(s, 4)],
    [`IOPS[${TIER_NAMES[k]}] += λᵢ`, 'forecast demand', fmt(lam, 5)],
    ['critical bad += meta bit k', `σ=${fmt(sig, 3)}, L=${fmt(sim.files.L_ms[i][k], 3)} ms`, bad ? '1' : '0'],
  ]
  return (
    <div className="space-y-2 text-[12.5px]">
      <div className="flex items-center gap-2">File <Select value={String(j)} onChange={x => setJ(Number(x))} options={ms.files.slice(0, 32).map((f, q) => ({ value: String(q), label: `#${f}` }))} />
        on candidate 0 → tier <b style={{ color: TIER_COLORS[k] }}>{TIER_NAMES[k]}</b> · {sim.files.class_names[sim.files.cls![i]]}</div>
      <table className="num w-full text-[12px]"><tbody>
        {rows.map(r => <tr key={r[0]} className="border-b border-line/40"><td className="py-1 font-sans">{r[0]}</td><td className="text-mute">{r[1]}</td><td className="text-right">{r[2]}</td></tr>)}
      </tbody></table>
      <div className="text-[11px] text-mute">These are exactly the per-element operations of <code>accumulate()</code> (C++) and <code>k_opt</code> (CUDA): table look-ups and adds, no data-dependent loops — which is why the evaluation is memory-bound and maps well to SIMT.</div>
    </div>
  )
}

function MemoryStage({ v, g, N, P, T, xb }: { v: 'E3' | 'E4'; g: ReturnType<typeof geometry>; N: number; P: number; T: number; xb: number }) {
  const e3 = 4 + 34, e4 = 1 + 65 / T
  const items = [
    ['Global memory (device-resident tables)', v === 'E4' ? `SoA planes cost[k·N+i], wlat[k·N+i] (48 B/file) + s, λ (16 B) + packed meta (bad bits + p, 1 B) = 65 B/file, uploaded once per epoch` : 'AoS cost[i·3+k], wlat[i·3+k], s, λ, bad, p; S0 re-uploads all tables on every call'],
    ['Population genes', `${xb} B/gene → ${bytes(N * P * xb)} H2D per evaluation (${v === 'E4' ? 'uint8: 4× less than int32' : 'int32 in S0'})`],
    ['Registers', v === 'E4' ? `T=${T}: 9 double + 2 uint accumulators per candidate = ${bytes(g.regs)}/thread; branch-free tier selects avoid dynamic indexing (no local-memory spills)` : '11 doubles per thread'],
    ['Shared memory', `${bytes(g.smem)} per block (${v === 'E4' ? 'one slot per warp per candidate' : '11 × B doubles for the tree reduction'})`],
    ['CPU ↔ GPU per call', `H2D ${bytes(N * P * xb)} genes · D2H ${bytes(P * 11 * 8)} aggregates`],
  ]
  return (
    <div className="space-y-3 text-[12.5px]">
      {items.map(([a, b]) => <div key={a} className="rounded-lg border border-line p-2.5"><div className="font-semibold">{a}</div><div className="text-mute">{b}</div></div>)}
      <div>
        <div className="mb-1 text-[11px] uppercase tracking-wider text-mute">global bytes read per (candidate, file) element — analytical</div>
        {[['E3 basic (int32 genes)', e3, '#4ade80'], [`E4 optimised (T=${T})`, e4, '#76e36b']].map(([l, b, c]) => (
          <div key={l as string} className="mb-1 flex items-center gap-2 text-[12px]"><span className="w-44">{l}</span>
            <div className="h-3 flex-1 rounded bg-[#0a1120]"><div className="h-3 rounded" style={{ width: `${((b as number) / e3) * 100}%`, background: c as string }} /></div>
            <span className="num w-16 text-right">{fmt(b as number, 1)} B</span></div>
        ))}
        <div className="text-[11px] text-mute">Memory-bound kernel: fewer bytes per element is the main lever. Measured effect of each step: CUDA ablation S0–S7 in the Performance Laboratory (Colab run).</div>
      </div>
    </div>
  )
}

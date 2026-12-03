import { Activity, BarChart3, BookOpen, Boxes, Cpu, FlaskConical, GitCompareArrows, History, LayoutDashboard, Moon, Pause, Play, Radar, SkipBack, SkipForward, Sparkles, Zap } from 'lucide-react'
import type { ReactNode } from 'react'
import type { PageKey } from '../store'
import { useStore } from '../store'
import { BACKEND_LABEL, POLICY_LABEL, dur } from '../lib/format'
import { Badge, ModeBadge } from './ui'

const NAV: { key: PageKey; label: string; icon: ReactNode }[] = [
  { key: 'mission', label: 'Mission Control', icon: <LayoutDashboard size={16} /> },
  { key: 'twin', label: 'Digital Twin', icon: <Boxes size={16} /> },
  { key: 'parallel', label: 'Parallel Reality Lab', icon: <GitCompareArrows size={16} /> },
  { key: 'gpu', label: 'GPU Architecture', icon: <Cpu size={16} /> },
  { key: 'pareto', label: 'Pareto Intelligence', icon: <Radar size={16} /> },
  { key: 'performance', label: 'Performance Laboratory', icon: <BarChart3 size={16} /> },
  { key: 'adaptive', label: 'Adaptive Execution', icon: <Sparkles size={16} /> },
  { key: 'studio', label: 'Scenario Studio', icon: <FlaskConical size={16} /> },
  { key: 'history', label: 'Experiment History', icon: <History size={16} /> },
  { key: 'docs', label: 'Research & Documentation', icon: <BookOpen size={16} /> },
]

export function Sidebar() {
  const page = useStore(s => s.page)
  const go = useStore(s => s.go)
  const set = useStore(s => s.set)
  const nf = useStore(s => s.nightfall)
  return (
    <aside className="flex w-[232px] shrink-0 flex-col border-r border-line bg-[#080d19]">
      <div className="flex items-center gap-2.5 px-4 pb-3 pt-4">
        <svg width="30" height="30" viewBox="0 0 32 32"><rect width="32" height="32" rx="7" fill="#0f1a30" /><rect x="7" y="7" width="18" height="4" rx="1" fill="#22d3ee" /><rect x="7" y="14" width="18" height="4" rx="1" fill="#34d399" /><rect x="7" y="21" width="18" height="4" rx="1" fill="#f59e0b" /></svg>
        <div>
          <div className="text-[14px] font-bold tracking-wide">TierMind<span className="text-gpu">-GPU</span></div>
          <div className="text-[10px] leading-tight text-mute">Intelligent Storage &amp; Parallel<br />Computing Laboratory</div>
        </div>
      </div>
      <nav className="mt-2 flex-1 space-y-0.5 px-2">
        {NAV.map((n, i) => (
          <button key={n.key} onClick={() => go(n.key)}
            className={`flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-[12.5px] transition-colors ${page === n.key ? 'bg-cyan-500/10 text-cyan-200' : 'text-mute hover:bg-panel2 hover:text-ink'}`}>
            <span className={page === n.key ? 'text-cyan-300' : ''}>{n.icon}</span>
            <span className="flex-1">{n.label}</span>
            <span className="num text-[10px] opacity-40">{i + 1}</span>
          </button>
        ))}
      </nav>
      <div className="p-3">
        <button onClick={() => { set({ nightfall: { active: true, stage: nf.active ? nf.stage : 0 } }) }}
          className="flex w-full items-center gap-2 rounded-xl border border-violet-400/40 bg-gradient-to-br from-violet-500/15 to-indigo-500/10 px-3 py-2.5 text-left hover:from-violet-500/25">
          <Moon size={16} className="text-violet-300" />
          <div>
            <div className="text-[12.5px] font-semibold text-violet-100">Operation Nightfall</div>
            <div className="text-[10.5px] text-violet-200/70">Guided evaluator demo · 5–7 min</div>
          </div>
        </button>
      </div>
    </aside>
  )
}

export function TopBar() {
  const sim = useStore(s => s.sim)
  const source = useStore(s => s.source)
  const cursor = useStore(s => s.cursor)
  const online = useStore(s => s.online)
  const health = useStore(s => s.health)
  const busy = useStore(s => s.busy)
  const sessionId = useStore(s => s.sessionId)
  const rec = sim && cursor >= 0 ? sim.epochs[cursor] : null
  const backend = rec?.optimization?.backend ?? sim?.config.backend
  const caps = health?.capabilities.backends
  const gpu = health?.hardware.gpu
  const scen = sim?.config.scenario_keys?.join(' + ') || (sim?.config.events.length ? 'custom' : 'A')
  return (
    <header className="flex h-[52px] shrink-0 items-center gap-4 border-b border-line bg-[#080d19]/90 px-4">
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-2">
          <span className="truncate text-[13.5px] font-semibold">{sim?.name ?? 'No experiment loaded'}</span>
          {sim && <ModeBadge mode={sim.provenance.mode} />}
          {sim?.status === 'running' && <Badge kind="live">session {sessionId?.slice(0, 6)}</Badge>}
        </div>
        <div className="mt-0.5 flex items-center gap-3 text-[11px] text-mute">
          {sim && <span>Scenario <b className="text-ink">{scen}</b></span>}
          {sim && <span>Policy <b className="text-ink">{POLICY_LABEL[sim.config.policy] ?? sim.config.policy}</b></span>}
          {sim && <span>Day <b className="num text-ink">{cursor < 0 ? '—' : cursor}</b>/<span className="num">{sim.config.n_epochs - 1}</span></span>}
          {backend && sim?.config.policy === 'P4' && <span>Backend <b className="text-ink">{BACKEND_LABEL[backend] ?? backend}</b></span>}
        </div>
      </div>
      {busy && <div className="flex items-center gap-2 text-[11.5px] text-cyan-200"><Activity size={14} className="pulse" />{busy}</div>}
      <div className="flex items-center gap-1.5">
        <Badge kind={online ? 'ok' : 'mute'} title={online ? 'Local Python API reachable' : 'API not reachable: offline replay of the bundled package'}>{online ? 'API online' : 'Offline replay'}</Badge>
        {caps && <Badge kind={caps.E2?.parallel ? 'cpu' : 'mute'} title={caps.E2?.note ?? ''}>OpenMP {caps.E2?.parallel ? `${caps.E2.threads} thr` : 'off'}</Badge>}
        <Badge kind={gpu?.available ? 'gpu' : 'mute'} title={gpu?.available ? `${gpu.name} cc ${gpu.cc}` : (gpu?.reason ?? 'no CUDA device here')}>
          <Zap size={10} />{gpu?.available ? gpu.name : 'No CUDA here'}
        </Badge>
        {source && <Badge kind={source === 'live' ? 'live' : 'replay'}>{source}</Badge>}
      </div>
    </header>
  )
}

export function PlaybackBar({ compact = false }: { compact?: boolean }) {
  const sim = useStore(s => s.sim)
  const cursor = useStore(s => s.cursor)
  const playing = useStore(s => s.playing)
  const speed = useStore(s => s.speed)
  const source = useStore(s => s.source)
  const busy = useStore(s => s.busy)
  const { setCursor, setPlaying, set, stepLive } = useStore.getState()
  if (!sim) return null
  const n = sim.epochs.length
  const live = source === 'live'
  const rec = cursor >= 0 ? sim.epochs[cursor] : null
  const optWall = rec?.optimization?.optimizer_wall_s ?? rec?.optimization?.wall_s
  const finished = live && n >= sim.config.n_epochs
  return (
    <div className="flex flex-wrap items-center gap-3 rounded-xl border border-line bg-panel px-3 py-2">
      <div className="flex items-center gap-1">
        <button className="rounded-md p-1.5 text-mute hover:bg-panel2 hover:text-ink disabled:opacity-30" disabled={cursor <= -1} onClick={() => { setPlaying(false); setCursor(cursor - 1) }} title="Previous epoch"><SkipBack size={15} /></button>
        <button className="rounded-md border border-cyan-500/40 bg-cyan-500/10 p-1.5 text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-30" disabled={finished && cursor >= n - 1}
          onClick={() => { if (!live && cursor >= n - 1) setCursor(-1); setPlaying(!playing) }} title={playing ? 'Pause' : live ? 'Run epochs on the engine' : 'Play recorded epochs'}>
          {playing ? <Pause size={15} /> : <Play size={15} />}
        </button>
        <button className="rounded-md p-1.5 text-mute hover:bg-panel2 hover:text-ink disabled:opacity-30"
          disabled={(!live && cursor >= n - 1) || (live && (!!busy || finished && cursor >= n - 1))}
          onClick={() => { setPlaying(false); if (live && cursor >= n - 1) stepLive(); else setCursor(cursor + 1) }} title={live ? 'Advance one epoch (computes it on the engine)' : 'Next epoch'}>
          <SkipForward size={15} />
        </button>
      </div>
      <input type="range" min={-1} max={Math.max(-1, n - 1)} value={cursor} onChange={e => { setPlaying(false); setCursor(Number(e.target.value)) }} className="min-w-[120px] flex-1" title="Scrub recorded/computed epochs" />
      <div className="num w-[92px] text-[12px]">Day {cursor < 0 ? 'setup' : cursor} <span className="text-mute">/ {sim.config.n_epochs - 1}</span></div>
      {!compact && (
        <>
          <select value={speed} onChange={e => set({ speed: Number(e.target.value) })} className="rounded-md border border-line bg-panel2 px-1.5 py-1 text-[11.5px]" title="Visualisation playback speed only: never changes computed results">
            {[0.5, 1, 2, 4].map(s => <option key={s} value={s}>{s}× playback</option>)}
          </select>
          <div className="flex flex-col text-[10.5px] leading-tight text-mute">
            <span>simulated: 1 epoch = 1 day</span>
            <span>playback: {(3 / speed).toFixed(1)} s / epoch · compute: {optWall !== undefined ? dur(optWall) : '—'}{live ? '' : ' (recorded)'}</span>
          </div>
        </>
      )}
    </div>
  )
}

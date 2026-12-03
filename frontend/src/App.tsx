import { X } from 'lucide-react'
import { useEffect } from 'react'
import { Nightfall } from './components/Nightfall'
import { Sidebar, TopBar } from './components/Shell'
import { Adaptive } from './pages/Adaptive'
import { DigitalTwin } from './pages/DigitalTwin'
import { GpuArchitecture } from './pages/GpuArchitecture'
import { History } from './pages/History'
import { MissionControl } from './pages/MissionControl'
import { ParallelReality } from './pages/ParallelReality'
import { Pareto } from './pages/Pareto'
import { Performance } from './pages/Performance'
import { Research } from './pages/Research'
import { ScenarioStudio } from './pages/ScenarioStudio'
import { useStore } from './store'

const PAGES = {
  mission: MissionControl, twin: DigitalTwin, parallel: ParallelReality, gpu: GpuArchitecture, pareto: Pareto,
  performance: Performance, adaptive: Adaptive, studio: ScenarioStudio, history: History, docs: Research,
}

/** Playback driver. Replay: advance the epoch cursor on the playback clock. Live: ask the engine for the
 * next epoch whenever the previous one is done. Playback speed never changes computed results. */
function usePlayback() {
  const playing = useStore(s => s.playing)
  const speed = useStore(s => s.speed)
  const source = useStore(s => s.source)
  const busy = useStore(s => s.busy)
  const cursor = useStore(s => s.cursor)
  const n = useStore(s => s.sim?.epochs.length ?? 0)
  const total = useStore(s => s.sim?.config.n_epochs ?? 0)
  const pending = useStore(s => s.pending)
  useEffect(() => {
    if (!playing) return
    const st = useStore.getState()
    if (source === 'replay') {
      if (cursor >= n - 1) { st.setPlaying(false); return }
      const id = setTimeout(() => useStore.getState().setCursor(cursor + 1), 3000 / speed)
      return () => clearTimeout(id)
    }
    if (source === 'live') {
      if (busy || pending) return
      if (cursor < n - 1) { const id = setTimeout(() => useStore.getState().setCursor(cursor + 1), 3000 / speed); return () => clearTimeout(id) }
      if (n >= total) { st.setPlaying(false); return }
      const id = setTimeout(() => useStore.getState().stepLive(), 3000 / speed)
      return () => clearTimeout(id)
    }
  }, [playing, speed, source, busy, cursor, n, total, pending])
}

export default function App() {
  const page = useStore(s => s.page)
  const error = useStore(s => s.error)
  const toast = useStore(s => s.toast)
  const online = useStore(s => s.online)
  const set = useStore(s => s.set)
  useEffect(() => { useStore.getState().init() }, [])
  usePlayback()
  const Page = PAGES[page] ?? MissionControl
  return (
    <div className="flex h-full">
      <Sidebar />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar />
        <main className="grid-bg flex-1 overflow-auto p-4">
          {online === null ? <div className="p-10 text-center text-mute">Connecting to the local engine…</div> : <Page />}
        </main>
      </div>
      <Nightfall />
      {error && (
        <div className="fixed left-1/2 top-4 z-50 flex max-w-xl -translate-x-1/2 items-start gap-2 rounded-xl border border-rose-500/40 bg-[#1a0d14] px-4 py-2.5 text-[12.5px] text-rose-100 shadow-xl">
          <span className="flex-1">{error}</span>
          <button onClick={() => set({ error: null })}><X size={15} /></button>
        </div>
      )}
      {toast && <div className="fixed bottom-4 left-1/2 z-50 -translate-x-1/2 rounded-xl border border-cyan-500/40 bg-[#0b1626] px-4 py-2 text-[12.5px] text-cyan-100 shadow-xl">{toast}</div>}
    </div>
  )
}

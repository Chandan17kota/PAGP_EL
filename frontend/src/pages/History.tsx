import { Download, FolderOpen, Upload } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Badge, Button, Card, Empty, ModeBadge } from '../components/ui'
import { api, download, loadExperiment } from '../lib/api'
import type { JobInfo } from '../lib/api'
import { BACKEND_LABEL, POLICY_LABEL } from '../lib/format'
import { useStore } from '../store'

const KIND: Record<string, string> = { 'tiermind-gpu/simulation': 'simulation', 'tiermind-gpu/comparison': 'backend comparison', 'tiermind-gpu/policies': 'policy comparison' }

export function History() {
  const st = useStore()
  const [jobs, setJobs] = useState<JobInfo[]>([])
  const fileRef = useRef<HTMLInputElement>(null)
  useEffect(() => {
    if (!st.online) return
    const load = () => api.listJobs().then(r => setJobs(r.jobs)).catch(() => null)
    load()
    const id = setInterval(load, 2000)
    return () => clearInterval(id)
  }, [st.online])
  const onFile = async (f: File) => {
    try { st.importDoc(JSON.parse(await f.text()), f.name) } catch { st.set({ error: `${f.name} is not valid JSON` }) }
  }
  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2">
        <Button onClick={() => fileRef.current?.click()}><Upload size={14} />Import experiment JSON</Button>
        <input ref={fileRef} type="file" accept=".json,application/json" className="hidden" onChange={e => e.target.files?.[0] && onFile(e.target.files[0])} />
        <Button kind="ghost" onClick={() => st.refreshExperiments()}>Refresh</Button>
        <span className="text-[11.5px] text-mute">Imported files are validated against the schema before anything is rendered. Colab result packages (results/experiments/*.json) can be imported here.</span>
      </div>
      {st.online && jobs.length > 0 && (
        <Card title="Jobs on the local engine (this API session)">
          <table className="w-full text-[12px]">
            <thead className="text-mute"><tr><th className="text-left">job</th><th className="text-left">kind</th><th className="text-left">status</th><th className="text-left">progress</th><th /></tr></thead>
            <tbody>
              {jobs.map(j => (
                <tr key={j.id} className="border-t border-line/40">
                  <td className="num py-1">{j.id}</td><td>{j.kind}</td>
                  <td><Badge kind={j.status === 'completed' ? 'ok' : j.status === 'failed' ? 'crit' : j.status === 'running' ? 'live' : 'mute'}>{j.status}</Badge></td>
                  <td className="text-mute">{j.error ?? (j.last_event ? `${j.last_event.type} · day ${j.last_event.epoch}` : `${j.events} events`)}</td>
                  <td className="text-right">{(j.status === 'running' || j.status === 'queued') && <Button small kind="danger" onClick={() => api.cancelJob(j.id)}>cancel</Button>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
      {st.experiments.length === 0 ? <Empty title="No experiments found">Run <code>python -m tiermind.experiments.run demo-pack</code> then <code>python tools/bundle_demo.py</code>.</Empty> : (
        <Card title={`Experiments (${st.experiments.length})`} pad={false}>
          <table className="w-full text-[12px]">
            <thead className="text-mute"><tr className="border-b border-line"><th className="px-4 py-2 text-left">name</th><th className="text-left">kind</th><th className="text-left">provenance</th><th className="text-left">policy / backend</th><th className="text-left">hardware</th><th className="text-left">created (UTC)</th><th /></tr></thead>
            <tbody>
              {st.experiments.map(e => (
                <tr key={`${e.origin}-${e.id}`} className={`border-b border-line/40 hover:bg-white/[0.02] ${st.sim?.id === e.id || st.comparison?.id === e.id ? 'bg-cyan-500/5' : ''}`}>
                  <td className="px-4 py-2"><div className="font-medium">{e.name}</div><div className="num text-[10.5px] text-mute">{e.file} · {e.origin}</div></td>
                  <td>{KIND[e.schema] ?? e.schema}</td>
                  <td><ModeBadge mode={e.mode} /></td>
                  <td className="text-mute">{e.policy ? POLICY_LABEL[e.policy] ?? e.policy : '—'}{e.backend ? ` · ${BACKEND_LABEL[e.backend] ?? e.backend}` : ''}</td>
                  <td>{e.gpu ? <Badge kind="gpu">{e.gpu}</Badge> : <Badge kind="cpu">CPU{e.openmp ? ' + OpenMP' : e.openmp === false ? ' (no OpenMP)' : ''}</Badge>}</td>
                  <td className="num text-mute">{e.created_utc.replace('T', ' ').replace('Z', '')}</td>
                  <td className="pr-3 text-right whitespace-nowrap">
                    <Button small kind="primary" onClick={async () => { const d = await st.openEntry(e); if (d) st.go(d.schema === 'tiermind-gpu/comparison' ? 'parallel' : d.schema === 'tiermind-gpu/policies' ? 'docs' : e.backend === 'E5' ? 'adaptive' : 'mission') }}><FolderOpen size={13} />replay</Button>
                    <Button small kind="ghost" onClick={async () => download(e.file, await loadExperiment(e, !!st.online))}><Download size={13} /></Button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
    </div>
  )
}

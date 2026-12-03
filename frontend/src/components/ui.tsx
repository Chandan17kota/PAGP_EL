import type { ReactNode } from 'react'
import { Info } from 'lucide-react'

export function Card({ title, right, children, className = '', pad = true, sub }: {
  title?: ReactNode; right?: ReactNode; children: ReactNode; className?: string; pad?: boolean; sub?: ReactNode
}) {
  return (
    <section className={`rounded-xl border border-line bg-panel/90 shadow-[0_0_0_1px_rgba(0,0,0,0.2)] ${className}`}>
      {(title || right) && (
        <header className="flex items-center justify-between gap-3 border-b border-line/70 px-4 py-2.5">
          <div className="min-w-0">
            <h3 className="truncate text-[13px] font-semibold tracking-wide text-ink">{title}</h3>
            {sub && <div className="mt-0.5 text-[11px] text-mute">{sub}</div>}
          </div>
          <div className="flex shrink-0 items-center gap-2">{right}</div>
        </header>
      )}
      <div className={pad ? 'p-4' : ''}>{children}</div>
    </section>
  )
}

export function Kpi({ label, value, sub, tone, icon }: { label: string; value: ReactNode; sub?: ReactNode; tone?: string; icon?: ReactNode }) {
  return (
    <div className="rounded-xl border border-line bg-panel px-4 py-3">
      <div className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-wider text-mute">{icon}{label}</div>
      <div className="num mt-1.5 text-xl font-semibold" style={{ color: tone }}>{value}</div>
      {sub && <div className="mt-0.5 text-[11px] text-mute">{sub}</div>}
    </div>
  )
}

const BADGE: Record<string, string> = {
  live: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
  replay: 'bg-sky-500/15 text-sky-300 border-sky-500/40',
  analytical: 'bg-violet-500/15 text-violet-300 border-violet-500/40',
  schematic: 'bg-fuchsia-500/15 text-fuchsia-300 border-fuchsia-500/40',
  warn: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
  crit: 'bg-rose-500/15 text-rose-300 border-rose-500/40',
  ok: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
  mute: 'bg-slate-500/10 text-slate-300 border-slate-500/30',
  gpu: 'bg-lime-500/15 text-lime-300 border-lime-500/40',
  cpu: 'bg-indigo-500/15 text-indigo-300 border-indigo-500/40',
}

export function Badge({ kind = 'mute', children, title }: { kind?: keyof typeof BADGE | string; children: ReactNode; title?: string }) {
  return (
    <span title={title} className={`inline-flex items-center gap-1 whitespace-nowrap rounded-md border px-1.5 py-0.5 text-[10.5px] font-semibold uppercase tracking-wider ${BADGE[kind] ?? BADGE.mute}`}>
      {children}
    </span>
  )
}

/** Provenance label. Every number on screen belongs to exactly one of these. */
export function ModeBadge({ mode }: { mode: string | undefined }) {
  if (!mode) return null
  if (mode === 'live-local') return <Badge kind="live" title="Computed now by the local Python engine">● Live · local engine</Badge>
  if (mode === 'colab') return <Badge kind="replay" title="Recorded by the Colab notebook, replayed here; the hardware block says which GPU (if any)">Replay · Colab run</Badge>
  if (mode === 'batch-local') return <Badge kind="replay" title="Recorded by the CLI on this machine, replayed here">Replay · recorded CPU run</Badge>
  return <Badge kind="replay">Replay · {mode}</Badge>
}

export function Button({ children, onClick, kind = 'default', disabled, title, small, className = '' }: {
  children: ReactNode; onClick?: () => void; kind?: 'default' | 'primary' | 'ghost' | 'danger' | 'gpu'; disabled?: boolean; title?: string; small?: boolean; className?: string
}) {
  const k = {
    default: 'border-line bg-panel2 hover:bg-[#16223b] text-ink',
    primary: 'border-cyan-400/50 bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-200',
    ghost: 'border-transparent hover:bg-panel2 text-mute hover:text-ink',
    danger: 'border-rose-500/40 bg-rose-500/10 hover:bg-rose-500/20 text-rose-200',
    gpu: 'border-lime-400/40 bg-lime-500/10 hover:bg-lime-500/20 text-lime-200',
  }[kind]
  return (
    <button type="button" title={title} disabled={disabled} onClick={onClick}
      className={`inline-flex items-center justify-center gap-1.5 rounded-lg border font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${small ? 'px-2 py-1 text-[11.5px]' : 'px-3 py-1.5 text-[12.5px]'} ${k} ${className}`}>
      {children}
    </button>
  )
}

export function Select<T extends string>({ value, onChange, options, className = '', disabled }: {
  value: T; onChange: (v: T) => void; options: { value: T; label: string; disabled?: boolean }[]; className?: string; disabled?: boolean
}) {
  return (
    <select disabled={disabled} value={value} onChange={e => onChange(e.target.value as T)}
      className={`rounded-lg border border-line bg-panel2 px-2 py-1.5 text-[12.5px] text-ink outline-none focus:border-cyan-500/60 disabled:opacity-50 ${className}`}>
      {options.map(o => <option key={o.value} value={o.value} disabled={o.disabled}>{o.label}</option>)}
    </select>
  )
}

export function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return (
    <label className="flex flex-col gap-1">
      <span className="text-[11px] font-medium uppercase tracking-wider text-mute" title={hint}>{label}</span>
      {children}
    </label>
  )
}

export function NumInput({ value, onChange, min, max, step = 1, className = '' }: {
  value: number | null; onChange: (v: number) => void; min?: number; max?: number; step?: number; className?: string
}) {
  return (
    <input type="number" value={value ?? ''} min={min} max={max} step={step}
      onChange={e => onChange(Number(e.target.value))}
      className={`num w-full rounded-lg border border-line bg-panel2 px-2 py-1.5 text-[12.5px] outline-none focus:border-cyan-500/60 ${className}`} />
  )
}

export function Note({ children, kind = 'info' }: { children: ReactNode; kind?: 'info' | 'warn' | 'crit' }) {
  const c = { info: 'border-sky-500/30 bg-sky-500/5 text-sky-200/90', warn: 'border-amber-500/30 bg-amber-500/5 text-amber-200/90', crit: 'border-rose-500/30 bg-rose-500/5 text-rose-200/90' }[kind]
  return (
    <div className={`flex gap-2 rounded-lg border px-3 py-2 text-[12px] leading-relaxed ${c}`}>
      <Info size={14} className="mt-0.5 shrink-0" />
      <div>{children}</div>
    </div>
  )
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-line p-10 text-center">
      <div className="text-sm font-semibold text-ink">{title}</div>
      <div className="max-w-lg text-[12.5px] leading-relaxed text-mute">{children}</div>
    </div>
  )
}

export function Bar({ value, max = 1, color, warnAt = 0.9, h = 6 }: { value: number; max?: number; color: string; warnAt?: number; h?: number }) {
  const f = max > 0 ? value / max : 0
  const c = f > 1 ? '#f0516a' : f >= warnAt ? '#fbbf24' : color
  return (
    <div className="w-full overflow-hidden rounded-full bg-[#0a1120]" style={{ height: h }}>
      <div className="h-full rounded-full transition-all duration-500" style={{ width: `${Math.min(100, f * 100)}%`, background: c }} />
    </div>
  )
}

export function Tabs<T extends string>({ value, onChange, tabs }: { value: T; onChange: (v: T) => void; tabs: { value: T; label: ReactNode }[] }) {
  return (
    <div className="inline-flex rounded-lg border border-line bg-panel2 p-0.5">
      {tabs.map(t => (
        <button key={t.value} type="button" onClick={() => onChange(t.value)}
          className={`rounded-md px-2.5 py-1 text-[12px] font-medium transition-colors ${value === t.value ? 'bg-cyan-500/15 text-cyan-200' : 'text-mute hover:text-ink'}`}>
          {t.label}
        </button>
      ))}
    </div>
  )
}

export function Stat({ label, value, tone }: { label: string; value: ReactNode; tone?: string }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1 text-[12.5px]">
      <span className="text-mute">{label}</span>
      <span className="num font-medium" style={{ color: tone }}>{value}</span>
    </div>
  )
}

export const chartTooltip = {
  contentStyle: { background: '#0d1424', border: '1px solid #1e2a44', borderRadius: 8, fontSize: 12 },
  labelStyle: { color: '#8090ad' },
  itemStyle: { color: '#dbe4f5' },
}

// Isometric (or flat 2D) digital twin of the three-tier data centre, drawn on a canvas.
// Everything visible is driven by engine data for the displayed epoch:
//   rack fill     = GB of files in that logical rack / (tier capacity / RACKS)
//   rack LEDs     = observed IOPS of the rack's files (relative to the tier's 80 % IOPS headroom)
//   access dots   = SAMPLED animation of the observed request rate (legend states the sampling ratio)
//   migration     = executed moves of the epoch (sampled if many), timed by the engine's lane schedule
//   alerts        = incidents of the epoch (capacity / IOPS / SLA) on the affected tier
// Logical racks group files deterministically (file id mod RACKS); they are not physical servers.
import { useEffect, useMemo, useRef, useState } from 'react'
import type { EpochRecord, FilesTable, Move } from '../lib/types'
import { TIER_COLORS, TIER_NAMES, fmt, pct } from '../lib/format'

export const RACKS = 8

interface Props {
  rec: EpochRecord | null
  placement: string
  files: FilesTable
  capacity: number[]
  iopsLimit: number[]
  selectedTier: number | null
  selectedFile: number | null
  classFilter: boolean[]
  critOnly: boolean
  view: 'iso' | 'flat'
  lite: boolean
  playing: boolean
  epochMs: number
  onTier?: (k: number | null) => void
  onRack?: (k: number, r: number) => void
  height?: number
  showLegend?: boolean
}

interface RackStat { gb: number; iops: number; n: number; crit: number; shown: number }

export function useRackStats(placement: string, files: FilesTable, lam: number[] | undefined, classFilter: boolean[], critOnly: boolean) {
  return useMemo(() => {
    const st: RackStat[][] = [0, 1, 2].map(() => Array.from({ length: RACKS }, () => ({ gb: 0, iops: 0, n: 0, crit: 0, shown: 0 })))
    const cls = files.cls, size = files.size_gb, sig = files.sigma0
    for (let i = 0; i < placement.length; i++) {
      const c = placement.charCodeAt(i) - 48
      if (c < 0 || c > 2) continue
      const r = st[c][i % RACKS]
      const s = size ? size[i] : 0
      r.gb += s
      r.n += 1
      if (lam) r.iops += lam[i] ?? 0
      const crit = sig ? sig[i] >= 0.8 : false
      if (crit) r.crit += 1
      if ((!cls || classFilter[cls[i]]) && (!critOnly || crit)) r.shown += 1
    }
    return st
  }, [placement, files, lam, classFilter, critOnly])
}

const COS = Math.cos(Math.PI / 6), SIN = Math.sin(Math.PI / 6)
// Projected scene extent at unit scale (floors, racks of height 4.2 + LEDs, gateway, labels):
// about 44 x 31 units, centred near (-0.45, -1.05). Fit it into the canvas, then apply the camera.
function viewport(w: number, h: number, cam: { zoom: number; px: number; py: number }) {
  const S = Math.min(w / 44, h / 31) * cam.zoom
  return { S, ox: w / 2 + 0.45 * S + cam.px, oy: h / 2 + 1.05 * S + cam.py }
}

export function DataCenter(p: Props) {
  const ref = useRef<HTMLCanvasElement>(null)
  const wrap = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ w: 800, h: p.height ?? 420 })
  const [cam, setCam] = useState({ zoom: 1, px: 0, py: 0, flip: false })
  const [hover, setHover] = useState<{ x: number; y: number; text: string } | null>(null)
  const lam = p.rec?.lam_obs
  const stats = useRackStats(p.placement, p.files, lam, p.classFilter, p.critOnly)
  const rec = p.rec

  // ------------------------------------------------------------ derived, per epoch
  const alerts = useMemo(() => {
    const a: ('crit' | 'warn' | null)[] = [null, null, null]
    for (const i of rec?.incidents ?? []) {
      if (i.tier === undefined || i.tier === null) continue
      const sev = i.severity === 'critical' ? 'crit' : 'warn'
      if (a[i.tier] !== 'crit') a[i.tier] = sev
    }
    if (rec && rec.realized.crit_violations > 0) a[2] = 'crit'
    return a
  }, [rec])

  const migr = useMemo(() => {
    if (!rec) return { moves: [] as (Move & { t0: number; t1: number })[], total: 0 }
    const m = rec.migration
    const order = m.executed_order
    const tl = new Map(m.timeline.map(t => [t.move, t]))
    const span = m.makespan_s || 1
    const cap = p.lite ? 30 : 90
    const step = Math.max(1, Math.ceil(order.length / cap))
    const out: (Move & { t0: number; t1: number })[] = []
    for (let j = 0; j < order.length; j += step) {
      const mv = m.moves[order[j]]
      const t = tl.get(order[j])
      if (!mv) continue
      out.push({ ...mv, t0: t ? t.start_s / span : 0, t1: t ? Math.max(t.end_s / span, t.start_s / span + 0.04) : 1 })
    }
    return { moves: out, total: order.length }
  }, [rec, p.lite])

  const totalIops = rec?.realized.total_iops ?? 0
  const tierIops = useMemo(() => rec?.realized.iops ?? [0, 0, 0], [rec])
  const dotsPerSec = p.lite ? 6 : 16
  const iopsPerDot = totalIops > 0 ? totalIops / dotsPerSec : 0

  // ------------------------------------------------------------ resize
  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: p.height ?? el.clientHeight }))
    ro.observe(el)
    return () => ro.disconnect()
  }, [p.height])

  // ------------------------------------------------------------ drawing loop
  const epochStart = useRef(performance.now())
  useEffect(() => { epochStart.current = performance.now() }, [rec?.epoch, p.placement])
  const particles = useRef<{ k: number; r: number; born: number; dur: number }[]>([])

  useEffect(() => {
    const cv = ref.current
    if (!cv) return
    const ctx = cv.getContext('2d')!
    const dpr = Math.min(window.devicePixelRatio || 1, p.lite ? 1 : 2)
    cv.width = size.w * dpr
    cv.height = size.h * dpr
    let raf = 0
    let lastSpawn = performance.now()

    const { S, ox, oy } = viewport(size.w, size.h, cam)
    const fx = (x: number) => (cam.flip ? 40 - x : x)
    const iso = (x: number, y: number, z: number) => {
      const X = fx(x) - 20, Y = y - 4
      return [ox + (X - Y) * COS * S, oy + (X + Y) * SIN * S - z * S] as const
    }
    const zoneX = (k: number) => k * 14
    const rackPos = (k: number, r: number) => [zoneX(k) + 1.2 + (r % 4) * 2.6, 1.0 + Math.floor(r / 4) * 3.6] as const

    const poly = (pts: (readonly [number, number])[], fill: string, stroke?: string, lw = 1) => {
      ctx.beginPath()
      ctx.moveTo(pts[0][0], pts[0][1])
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1])
      ctx.closePath()
      ctx.fillStyle = fill
      ctx.fill()
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke() }
    }
    const box = (x: number, y: number, w: number, d: number, h: number, top: string, left: string, right: string, stroke?: string) => {
      const xs = cam.flip ? [x + w, x] : [x, x + w]
      const a = iso(xs[0], y, h), b = iso(xs[1], y, h), c = iso(xs[1], y + d, h), dd = iso(xs[0], y + d, h)
      const b0 = iso(xs[1], y, 0), c0 = iso(xs[1], y + d, 0), d0 = iso(xs[0], y + d, 0)
      poly([dd, c, c0, d0], left, stroke, 0.6)
      poly([b, c, c0, b0], right, stroke, 0.6)
      poly([a, b, c, dd], top, stroke, 0.6)
    }
    const shade = (hex: string, f: number) => {
      const n = parseInt(hex.slice(1), 16)
      const r = Math.min(255, ((n >> 16) & 255) * f), g = Math.min(255, ((n >> 8) & 255) * f), b = Math.min(255, (n & 255) * f)
      return `rgb(${r | 0},${g | 0},${b | 0})`
    }

    const drawIso = (now: number) => {
      // zone floors
      for (let k = 0; k < 3; k++) {
        const x0 = zoneX(k), x1 = x0 + 11.2
        const xs = cam.flip ? [x1, x0] : [x0, x1]
        const pts = [iso(xs[0], 0, 0), iso(xs[1], 0, 0), iso(xs[1], 8.2, 0), iso(xs[0], 8.2, 0)]
        const sel = p.selectedTier === k
        const al = alerts[k]
        const pulse = 0.55 + 0.45 * Math.sin(now / 260)
        poly(pts, sel ? 'rgba(34,211,238,0.07)' : 'rgba(20,32,56,0.55)',
          al === 'crit' ? `rgba(240,81,106,${pulse})` : al === 'warn' ? `rgba(251,191,36,${0.5 + 0.3 * pulse})` : sel ? TIER_COLORS[k] : '#1e2a44',
          al || sel ? 2 : 1)
        const lp = iso(x0 + 5.6, 9.6, 0)
        ctx.fillStyle = TIER_COLORS[k]
        ctx.font = `600 ${Math.max(10, S * 0.62)}px Inter, sans-serif`
        ctx.textAlign = 'center'
        ctx.fillText(TIER_NAMES[k], lp[0], lp[1])
        if (rec) {
          ctx.fillStyle = '#8090ad'
          ctx.font = `${Math.max(9, S * 0.45)}px "JetBrains Mono", monospace`
          ctx.fillText(`cap ${pct(rec.realized.cap_util[k])} · iops ${pct(rec.realized.iops_util_vs_limit[k])}`, lp[0], lp[1] + S * 0.75)
        }
      }
      // gateway (applications / clients)
      box(18.8, -6.2, 2.4, 1.6, 1.2, '#1b2a48', '#111c33', '#15223d', '#2b3c63')
      const gp = iso(20, -6.6, 1.6)
      ctx.fillStyle = '#8090ad'
      ctx.font = `${Math.max(9, S * 0.45)}px Inter, sans-serif`
      ctx.textAlign = 'center'
      ctx.fillText('applications', gp[0], gp[1] - 4)
      // racks, back to front
      const order: [number, number][] = []
      for (let k = 0; k < 3; k++) for (let r = 0; r < RACKS; r++) order.push([k, r])
      order.sort((a, b) => {
        const [ax, ay] = rackPos(a[0], a[1]), [bx, by] = rackPos(b[0], b[1])
        return fx(ax) + ay - (fx(bx) + by)
      })
      const H = 4.2
      for (const [k, r] of order) {
        const [x, y] = rackPos(k, r)
        const st = stats[k][r]
        const cap = (p.capacity[k] || 1) / RACKS
        const f = st.gb / cap
        const dim = st.shown === 0 && st.n > 0 ? 0.35 : 1
        box(x, y, 1.7, 1.2, H, '#162238', '#0e1729', '#121d33', '#24324f')
        const fh = Math.min(1, f) * (H - 0.2)
        if (fh > 0.02) {
          const col = f > 1 ? '#f0516a' : TIER_COLORS[k]
          ctx.globalAlpha = dim
          box(x + 0.08, y + 0.08, 1.54, 1.04, fh, shade(col, 1.05), shade(col, 0.55), shade(col, 0.75))
          ctx.globalAlpha = 1
        }
        // activity LEDs
        const act = Math.min(1, st.iops / Math.max(1e-9, (p.iopsLimit[k] || 1) / RACKS))
        const led = iso(x + 0.85, y, H + 0.25)
        ctx.beginPath()
        ctx.arc(led[0], led[1], Math.max(1.5, S * 0.12), 0, Math.PI * 2)
        ctx.fillStyle = act > 1 ? '#f0516a' : `rgba(${k === 0 ? '34,211,238' : k === 1 ? '52,211,153' : '245,158,11'},${0.25 + 0.75 * act * (0.7 + 0.3 * Math.sin(now / 120 + r))})`
        ctx.fill()
        if (p.selectedFile !== null && p.placement[p.selectedFile] === String(k) && p.selectedFile % RACKS === r) {
          const c = iso(x + 0.85, y + 0.6, H + 0.9)
          ctx.beginPath()
          ctx.arc(c[0], c[1], S * 0.5 + 2 * Math.sin(now / 200), 0, Math.PI * 2)
          ctx.strokeStyle = '#ffffff'
          ctx.lineWidth = 2
          ctx.stroke()
        }
      }
    }

    const drawFlat = (now: number) => {
      const colW = size.w / 3
      for (let k = 0; k < 3; k++) {
        const x0 = k * colW + 14, w = colW - 28, y0 = 56, h = size.h - 110
        const al = alerts[k]
        ctx.strokeStyle = al === 'crit' ? `rgba(240,81,106,${0.6 + 0.4 * Math.sin(now / 260)})` : al === 'warn' ? '#fbbf24' : p.selectedTier === k ? TIER_COLORS[k] : '#1e2a44'
        ctx.lineWidth = al || p.selectedTier === k ? 2 : 1
        ctx.fillStyle = 'rgba(20,32,56,0.5)'
        ctx.beginPath()
        ctx.roundRect(x0, y0, w, h, 10)
        ctx.fill()
        ctx.stroke()
        ctx.fillStyle = TIER_COLORS[k]
        ctx.font = '600 13px Inter, sans-serif'
        ctx.textAlign = 'left'
        ctx.fillText(TIER_NAMES[k], x0 + 10, y0 + 20)
        const rw = (w - 20 - 3 * 8) / 4, rh = (h - 50 - 8) / 2
        for (let r = 0; r < RACKS; r++) {
          const rx = x0 + 10 + (r % 4) * (rw + 8), ry = y0 + 32 + Math.floor(r / 4) * (rh + 8)
          const st = stats[k][r]
          const f = st.gb / ((p.capacity[k] || 1) / RACKS)
          ctx.fillStyle = '#0e1729'
          ctx.fillRect(rx, ry, rw, rh)
          ctx.globalAlpha = st.shown === 0 && st.n > 0 ? 0.35 : 1
          ctx.fillStyle = f > 1 ? '#f0516a' : TIER_COLORS[k]
          const fh = Math.min(1, f) * rh
          ctx.fillRect(rx, ry + rh - fh, rw, fh)
          ctx.globalAlpha = 1
          ctx.strokeStyle = '#24324f'
          ctx.strokeRect(rx, ry, rw, rh)
          if (p.selectedFile !== null && p.placement[p.selectedFile] === String(k) && p.selectedFile % RACKS === r) {
            ctx.strokeStyle = '#fff'
            ctx.lineWidth = 2
            ctx.strokeRect(rx - 2, ry - 2, rw + 4, rh + 4)
          }
        }
      }
    }

    const target = (k: number, r: number): [number, number] => {
      if (p.view === 'flat') {
        const colW = size.w / 3, w = colW - 28, rw = (w - 44) / 4, h = size.h - 110, rh = (h - 58) / 2
        return [k * colW + 24 + (r % 4) * (rw + 8) + rw / 2, 88 + Math.floor(r / 4) * (rh + 8) + rh / 2]
      }
      const [x, y] = rackPos(k, r)
      const q = iso(x + 0.85, y + 0.6, 4.4)
      return [q[0], q[1]]
    }
    const source = (): [number, number] => (p.view === 'flat' ? [size.w / 2, 18] : (iso(20, -5.4, 1.4) as unknown as [number, number]))

    const frame = (now: number) => {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, size.w, size.h)
      if (p.view === 'iso') drawIso(now); else drawFlat(now)
      // access dots: spawn proportional to observed tier IOPS (sampled)
      if (rec && totalIops > 0 && p.playing !== undefined) {
        const dt = (now - lastSpawn) / 1000
        const n = Math.floor(dt * dotsPerSec)
        if (n > 0) {
          lastSpawn = now
          for (let j = 0; j < n; j++) {
            let u = Math.random() * totalIops, k = 0
            while (k < 2 && u > tierIops[k]) { u -= tierIops[k]; k++ }
            const racks = stats[k]
            const tot = racks.reduce((s, x) => s + x.iops, 0) || 1
            let v = Math.random() * tot, r = 0
            while (r < RACKS - 1 && v > racks[r].iops) { v -= racks[r].iops; r++ }
            particles.current.push({ k, r, born: now, dur: 900 + Math.random() * 500 })
          }
          if (particles.current.length > (p.lite ? 40 : 140)) particles.current.splice(0, particles.current.length - (p.lite ? 40 : 140))
        }
      }
      const src = source()
      particles.current = particles.current.filter(d => now - d.born < d.dur)
      for (const d of particles.current) {
        const t = (now - d.born) / d.dur
        const [tx, ty] = target(d.k, d.r)
        const x = src[0] + (tx - src[0]) * t, y = src[1] + (ty - src[1]) * t - Math.sin(t * Math.PI) * 18
        ctx.beginPath()
        ctx.arc(x, y, 1.8, 0, Math.PI * 2)
        ctx.fillStyle = TIER_COLORS[d.k]
        ctx.globalAlpha = 1 - t * 0.6
        ctx.fill()
        ctx.globalAlpha = 1
      }
      // migrations (engine schedule, compressed into the playback window)
      if (migr.moves.length) {
        const tt = ((now - epochStart.current) / p.epochMs)
        const phase = Math.min(1, tt)
        for (const m of migr.moves) {
          const a = target(m.src, m.file % RACKS), b = target(m.dst, m.file % RACKS)
          const mx = (a[0] + b[0]) / 2, my = Math.min(a[1], b[1]) - 60
          ctx.strokeStyle = `${TIER_COLORS[m.dst]}${phase < 1 ? '33' : '14'}`
          ctx.lineWidth = 1
          ctx.beginPath()
          ctx.moveTo(a[0], a[1])
          ctx.quadraticCurveTo(mx, my, b[0], b[1])
          ctx.stroke()
          if (phase >= m.t0 && phase <= m.t1) {
            const u = (phase - m.t0) / Math.max(1e-6, m.t1 - m.t0)
            const x = (1 - u) * (1 - u) * a[0] + 2 * (1 - u) * u * mx + u * u * b[0]
            const y = (1 - u) * (1 - u) * a[1] + 2 * (1 - u) * u * my + u * u * b[1]
            ctx.beginPath()
            ctx.rect(x - 3, y - 3, 6, 6)
            ctx.fillStyle = TIER_COLORS[m.dst]
            ctx.fill()
          }
        }
      }
      raf = requestAnimationFrame(frame)
    }
    raf = requestAnimationFrame(frame)
    return () => cancelAnimationFrame(raf)
  }, [size, cam, stats, alerts, migr, rec, p.view, p.lite, p.selectedTier, p.selectedFile, p.placement, p.capacity, p.iopsLimit, p.epochMs, p.playing, totalIops, tierIops, dotsPerSec])

  // ------------------------------------------------------------ interaction
  const hit = (ex: number, ey: number): { k: number; r: number | null } | null => {
    if (p.view === 'flat') {
      const colW = size.w / 3
      const k = Math.floor(ex / colW)
      return k >= 0 && k < 3 ? { k, r: null } : null
    }
    const { S, ox, oy } = viewport(size.w, size.h, cam)
    // invert the isometric projection at z = 0
    const a = (ex - ox) / (COS * S), b = (ey - oy) / (SIN * S)
    let X = (a + b) / 2 + 20
    const Y = (b - a) / 2 + 4
    if (cam.flip) X = 40 - X
    for (let k = 0; k < 3; k++) {
      if (X >= k * 14 - 0.5 && X <= k * 14 + 11.7 && Y >= -0.5 && Y <= 9) {
        for (let r = 0; r < RACKS; r++) {
          const rx = k * 14 + 1.2 + (r % 4) * 2.6, ry = 1.0 + Math.floor(r / 4) * 3.6
          if (X >= rx - 0.3 && X <= rx + 2 && Y >= ry - 1.2 && Y <= ry + 1.5) return { k, r }
        }
        return { k, r: null }
      }
    }
    return null
  }
  const drag = useRef<{ x: number; y: number; px: number; py: number; moved: boolean } | null>(null)

  return (
    <div ref={wrap} className="relative w-full select-none" style={{ height: p.height ?? '100%' }}>
      <canvas ref={ref} style={{ width: size.w, height: size.h }} className="cursor-pointer"
        onWheel={e => { const z = Math.exp(-e.deltaY * 0.0012); setCam(c => ({ ...c, zoom: Math.min(3, Math.max(0.5, c.zoom * z)) })) }}
        onMouseDown={e => { drag.current = { x: e.clientX, y: e.clientY, px: cam.px, py: cam.py, moved: false } }}
        onMouseUp={e => {
          const d = drag.current
          drag.current = null
          if (d && d.moved) return
          const rc = (e.target as HTMLCanvasElement).getBoundingClientRect()
          const h = hit(e.clientX - rc.left, e.clientY - rc.top)
          p.onTier?.(h ? h.k : null)
          if (h && h.r !== null) p.onRack?.(h.k, h.r)
        }}
        onMouseLeave={() => { drag.current = null; setHover(null) }}
        onMouseMove={e => {
          const d = drag.current
          if (d) {
            const dx = e.clientX - d.x, dy = e.clientY - d.y
            if (Math.abs(dx) + Math.abs(dy) > 4) d.moved = true
            if (d.moved && p.view === 'iso') setCam(c => ({ ...c, px: d.px + dx, py: d.py + dy }))
            return
          }
          const rc = (e.target as HTMLCanvasElement).getBoundingClientRect()
          const h = hit(e.clientX - rc.left, e.clientY - rc.top)
          if (h && h.r !== null) {
            const st = stats[h.k][h.r]
            setHover({ x: e.clientX - rc.left, y: e.clientY - rc.top,
              text: `${TIER_NAMES[h.k]} · logical rack ${h.r + 1}\n${st.n} files · ${fmt(st.gb, 1)} GB\n${fmt(st.iops, 2)} IOPS observed · ${st.crit} critical` })
          } else setHover(null)
        }} />
      {hover && (
        <div className="pointer-events-none absolute z-10 whitespace-pre rounded-md border border-line bg-[#0b1220]/95 px-2 py-1 text-[11px] text-ink"
          style={{ left: hover.x + 12, top: hover.y + 12 }}>{hover.text}</div>
      )}
      {p.view === 'iso' && (
        <div className="absolute right-2 top-2 flex gap-1">
          <button className="rounded border border-line bg-panel2/90 px-1.5 text-[11px] text-mute hover:text-ink" onClick={() => setCam(c => ({ ...c, flip: !c.flip }))} title="Rotate view">⟲ rotate</button>
          <button className="rounded border border-line bg-panel2/90 px-1.5 text-[11px] text-mute hover:text-ink" onClick={() => setCam({ zoom: 1, px: 0, py: 0, flip: cam.flip })} title="Reset camera">reset</button>
        </div>
      )}
      {(p.showLegend ?? true) && (
        <div className="pointer-events-none absolute bottom-2 left-2 flex flex-wrap gap-x-3 gap-y-1 rounded-md bg-[#070b14]/80 px-2 py-1 text-[10.5px] text-mute">
          <span>● access dots are a <b className="text-ink">sampled</b> animation: 1 dot ≈ {fmt(iopsPerDot, 1)} IOPS/s of observed demand</span>
          <span>■ migrations: {migr.total} executed{migr.moves.length < migr.total ? ` (${migr.moves.length} animated)` : ''}</span>
          <span>racks = logical groups (file id mod {RACKS})</span>
        </div>
      )}
    </div>
  )
}

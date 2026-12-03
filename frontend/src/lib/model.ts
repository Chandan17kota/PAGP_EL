// Exact counterfactual arithmetic for the File Decision inspector. Uses ONLY values exported by the engine
// (prices, L_ik, sizes, forecast demand, sigma, capacities, IOPS limits, W) and the same formulas as
// tiermind/core/objectives.py:  f1 = storage + mu*moved,  f2 = sum w_i L_ik / W,  w_i = (1 + beta*sigma_i) * lam_i.
import type { EpochRecord, FilesTable, Metrics } from './types'

export const MODEL = { beta: 3.0, tau: 0.8, lmax: 1.0, mu: 0.5, headroom: 0.8, alpha: 0.3 }

export interface FileView {
  id: number
  cls: number
  size: number
  sigma: number
  lamHat: number | null
  lamObs: number | null
  tier: number
  prevTier: number
  critical: boolean
  arrival: number
  L: number[]
  lastMove: number
}

export function fileAt(files: FilesTable, rec: EpochRecord, prev: string, i: number): FileView | null {
  if (!files.cls || !files.size_gb || !files.L_ms) return null
  const t = rec.placement[i]
  if (t === '-' || t === undefined) return null
  // importance at this epoch: sigma0 unless a scenario changed it (sparse per-epoch export)
  let sigma = files.sigma0?.[i] ?? 0
  const ch = rec.sigma_changed
  if (ch) {
    const j = ch.files.indexOf(i)
    if (j >= 0) sigma = ch.sigma[j]
  }
  return {
    id: i, cls: files.cls[i], size: files.size_gb[i], sigma,
    lamHat: rec.lam_hat ? rec.lam_hat[i] : null, lamObs: rec.lam_obs ? rec.lam_obs[i] : null,
    tier: Number(t), prevTier: prev[i] === '-' || prev[i] === undefined ? Number(t) : Number(prev[i]),
    critical: sigma >= MODEL.tau, arrival: files.arrival?.[i] ?? -1, L: files.L_ms[i],
    lastMove: files.last_move_epoch?.[i] ?? -1,
  }
}

export interface Counterfactual {
  tier: number
  storageCost: number
  dCost: number
  dLatencyMs: number
  migrationCost: number
  slaOk: boolean
  capAfter: number[]
  iopsAfter: number[]
  capOk: boolean
  iopsOk: boolean
  budgetOk: boolean
  notes: string[]
}

/** Effect of putting file f on tier k instead of its current tier, all else equal (planning view). */
export function counterfactual(f: FileView, k: number, rec: EpochRecord, m: Metrics): Counterfactual {
  const price = rec.infra.price
  const lam = f.lamHat ?? 0
  const w = (1 + MODEL.beta * f.sigma) * lam
  const W = rec.infra.W || 1
  const dCost = (price[k] - price[f.tier]) * f.size
  const dLatencyMs = (w * (f.L[k] - f.L[f.tier])) / W
  const moved = k !== f.prevTier
  const wasMoved = f.tier !== f.prevTier
  const migrationCost = (moved ? MODEL.mu * f.size : 0) - (wasMoved ? MODEL.mu * f.size : 0)
  const capAfter = [...m.gb]
  const iopsAfter = [...m.iops]
  capAfter[f.tier] -= f.size; capAfter[k] += f.size
  iopsAfter[f.tier] -= lam; iopsAfter[k] += lam
  const capOk = capAfter.every((g, j) => g <= rec.infra.capacity_gb[j] + 1e-9)
  const iopsOk = iopsAfter.every((g, j) => g <= rec.infra.iops_limit[j] + 1e-9)
  const budgetOk = m.storage_cost + dCost <= rec.infra.budget + 1e-9
  const slaOk = !f.critical || f.L[k] <= MODEL.lmax
  const notes: string[] = []
  if (!slaOk) notes.push('violates the critical-file 1 ms SLA')
  if (!capOk) notes.push(`${['NVMe', 'SSD', 'HDD'][k]} would exceed its capacity`)
  if (!iopsOk) notes.push(`${['NVMe', 'SSD', 'HDD'][k]} would exceed its IOPS headroom`)
  if (!budgetOk) notes.push('storage spend would exceed the budget')
  return { tier: k, storageCost: price[k] * f.size, dCost, dLatencyMs, migrationCost, slaOk, capAfter, iopsAfter, capOk, iopsOk, budgetOk, notes }
}

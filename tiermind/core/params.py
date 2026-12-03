"""TierMind model constants.

REUSED VERBATIM from the original TierMind Live Lab engine (TierMind-main/src/lib/engine.ts), which is
itself a port of the `tierlab` research configs. The `tierlab` Python source was NOT available for this
project (see docs/01_SOURCE_AUDIT.md), so engine.ts is the authoritative executable reference.

Units
-----
price      INR per GB per epoch (epoch = 1 simulated day; monthly price / 30)
read/write per-IO service time, ms
seek, rot  HDD seek time and full rotation time, ms (random IO pays seek + rot/2 on average)
bw         sequential bandwidth, MB/s
ch         parallel service channels in the queue simulator
iops       tier IOPS capacity (the optimizer limits each tier to `headroom` x iops)
cap_frac   tier capacity as a fraction of the total data volume
"""
from __future__ import annotations

from dataclasses import dataclass

USD_INR = 84.0


def per_epoch(month_inr: float) -> float:
    """INR/GB/month -> INR/GB/day (engine.ts `perEpoch`)."""
    return month_inr / 30.0


@dataclass(frozen=True)
class Tier:
    name: str
    price: float
    read: float
    write: float
    seek: float
    rot: float
    bw: float
    ch: int
    iops: float
    cap_frac: float
    hdd: bool


PROFILES: dict[str, list[Tier]] = {
    "cloud": [
        Tier("NVMe", per_epoch(0.125 * USD_INR), 0.25, 0.3, 0, 0, 4000, 32, 256000, 1.0, False),
        Tier("SSD", per_epoch(0.08 * USD_INR), 0.7, 0.9, 0, 0, 2000, 8, 80000, 1.0, False),
        Tier("HDD", per_epoch(0.045 * USD_INR), 0.1, 0.1, 4, 8.33, 500, 4, 500, 1.5, True),
    ],
    "onprem": [
        Tier("NVMe", per_epoch(0.14), 0.08, 0.02, 0, 0, 5000, 32, 600000, 0.05, False),
        Tier("SSD", per_epoch(0.086), 0.15, 0.05, 0, 0, 550, 8, 90000, 0.15, False),
        Tier("HDD", per_epoch(0.033), 0.1, 0.1, 4, 8.33, 200, 4, 400, 1.5, True),
    ],
}


@dataclass(frozen=True)
class FileClass:
    name: str
    share: float
    sigma_lo: float
    sigma_hi: float
    med_mb: float
    read: float  # read fraction
    seq: float  # sequential fraction
    io_kb: float  # IO size
    bursty: bool


CLASSES: list[FileClass] = [
    FileClass("critical", 0.05, 0.85, 1.00, 50, 0.70, 0.10, 16, False),
    FileClass("active", 0.20, 0.60, 0.85, 5, 0.80, 0.30, 64, False),
    FileClass("ml_data", 0.15, 0.40, 0.70, 500, 0.95, 0.90, 1024, True),
    FileClass("logs", 0.25, 0.15, 0.40, 100, 0.10, 0.95, 256, False),
    FileClass("media", 0.20, 0.05, 0.30, 1024, 0.98, 0.95, 1024, False),
    FileClass("backups", 0.15, 0.00, 0.10, 10240, 0.50, 1.00, 1024, False),
]


@dataclass(frozen=True)
class Model:
    beta: float = 3.0  # importance weight: omega = 1 + beta * sigma
    tau: float = 0.8  # critical-file threshold on sigma
    lmax: float = 1.0  # critical-file latency target, ms
    mu: float = 0.5  # migration cost, INR per GB moved
    headroom: float = 0.8  # each tier may carry at most 80% of its IOPS capacity
    total_iops: float = 1000.0  # aggregate request rate across all files, IOPS
    alpha: float = 0.3  # EWMA weight of the newest observation
    epoch_s: float = 86400.0  # simulated seconds per decision epoch
    share: float = 0.2  # migration may use at most 20% of a tier's bandwidth
    chunk_mb: float = 64.0  # migration chunk size in the queue simulator


MODEL = Model()

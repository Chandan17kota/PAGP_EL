"""Hardware / build metadata recorded with every experiment (nothing here is estimated)."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time

import numpy as np

from ..backends import native, registry


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def hardware() -> dict:
    caps = registry.capabilities()
    meta = {"platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
            "cpu_model": _cpu_model(), "cpu_count": os.cpu_count(),
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cpu_lib": caps.get("cpu_lib"), "gpu": caps.get("gpu"),
            "openmp_enabled": bool((caps.get("cpu_lib") or {}).get("openmp")),
            "cuda_available": bool((caps.get("gpu") or {}).get("available")),
            "in_colab": "COLAB_RELEASE_TAG" in os.environ}
    try:
        import pymoo
        meta["pymoo"] = pymoo.__version__
    except Exception:  # noqa: BLE001
        pass
    for cmd, key in ((["nvcc", "--version"], "nvcc"), (["git", "rev-parse", "--short", "HEAD"], "git_commit")):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            meta[key] = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else None
        except Exception:  # noqa: BLE001
            meta[key] = None
    bi = native.BUILD / "build_info.json"
    try:
        meta["build"] = json.loads(bi.read_text()) if bi.exists() else None
    except Exception:  # noqa: BLE001
        meta["build"] = None
    return meta

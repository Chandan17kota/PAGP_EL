"""Build the native backend libraries into parallel_engine/build/.

    python parallel_engine/build.py            # CPU library always; CUDA library if nvcc is found
    python parallel_engine/build.py --arch sm_75

Linux / Colab : g++ -O3 -march=native -fopenmp  -> libtm_cpu.so ;  nvcc -O3 -> libtm_cuda.so
Windows       : `python -m ziglang c++` (pip install ziglang) -> tm_cpu.dll. zig ships no OpenMP runtime,
                so the Windows build is sequential-only (pragmas ignored) and is used for local
                correctness tests; OpenMP and CUDA results come from Linux/Colab.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "build"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def build_cpu(flags: list[str]) -> dict:
    src = str(ROOT / "cpu" / "tm_cpu.cpp")
    if platform.system() == "Windows":
        out = OUT / "tm_cpu.dll"
        cmd = [sys.executable, "-m", "ziglang", "c++", "-O3", "-std=c++17", "-shared", src, "-o", str(out)]
        openmp = False
    else:
        cxx = shutil.which("g++") or shutil.which("c++")
        out = OUT / "libtm_cpu.so"
        cmd = [cxx, "-O3", "-march=native", "-std=c++17", "-fPIC", "-shared", "-fopenmp", src, "-o", str(out)]
        openmp = True
    run(cmd + flags)
    return {"lib": out.name, "cmd": " ".join(cmd + flags), "openmp": openmp}


def build_cuda(arch: str | None) -> dict | None:
    nvcc = shutil.which("nvcc") or (Path("/usr/local/cuda/bin/nvcc") if Path("/usr/local/cuda/bin/nvcc").exists() else None)
    if not nvcc:
        print("nvcc not found: skipping the CUDA library")
        return None
    out = OUT / ("tm_cuda.dll" if platform.system() == "Windows" else "libtm_cuda.so")
    arch_flags = [f"-arch={arch}"] if arch else ["-arch=native"]
    cmd = [str(nvcc), "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", *arch_flags, "-lineinfo",
           "-Xptxas", "-v", str(ROOT / "cuda" / "tm_cuda.cu"), "-o", str(out)]
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    (OUT / "ptxas_report.txt").write_text(r.stdout + r.stderr)  # registers / spills / smem per kernel
    if r.returncode != 0 and not arch:  # older nvcc without -arch=native
        cmd[cmd.index("-arch=native")] = "-arch=sm_75"
        print("retrying with -arch=sm_75")
        r = subprocess.run(cmd, capture_output=True, text=True)
        (OUT / "ptxas_report.txt").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit("CUDA build failed")
    return {"lib": out.name, "cmd": " ".join(cmd)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default=None, help="CUDA arch, e.g. sm_75 (T4). Default: native")
    ap.add_argument("--no-cuda", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    info = {"cpu": build_cpu([])}
    info["cuda"] = None if a.no_cuda else build_cuda(a.arch)
    (OUT / "build_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

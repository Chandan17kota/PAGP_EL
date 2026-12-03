"""Generates notebooks/TierMind_GPU_Master.ipynb (keeps the notebook reviewable as plain Python).

    python tools/make_notebook.py
"""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md("""
# TierMind-GPU: build, verify and benchmark on a Colab GPU

**Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. Nothing else needs to be pasted.

The notebook: checks the GPU and CUDA → clones the repo → installs dependencies → compiles C++/OpenMP and
CUDA → runs the correctness tests → runs benchmarks → packages every result (JSON/CSV + hardware metadata)
into a zip that is downloaded at the end, including experiment documents for the frontend.
Unzip it into the repo root (benchmarks land in `results/run_<tag>/`, experiment documents in
`results/experiments/`), then run `python tools/bundle_demo.py` (or import a single JSON from the
Experiment History page) so the frontend can replay the real GPU measurements.

*Private repository:* add a Colab secret named `GH_TOKEN` (key icon in the left sidebar) holding a
fine-grained, read-only token for this one repository. The token is never printed or written to disk.
""")

code("""
# ---- parameters ------------------------------------------------------------------------------
REPO_URL = "https://github.com/<your-user>/TierMind-GPU.git"   # <- set once
BRANCH = "main"
SUITE = "quick"          # "quick" (~5 min) or "full" (~30-60 min, scaling up to 1M files)
RUN_PROFILE = True       # Phase-1 NSGA-II component profile with the Python reference evaluator
""")

code("""
import json, os, platform, shutil, subprocess, sys, time
def sh(cmd, check=True):
    print('$', cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    print(r.stdout[-6000:], r.stderr[-3000:], sep='')
    if check and r.returncode != 0:
        raise RuntimeError(f'command failed ({r.returncode}): {cmd}')
    return r
IN_COLAB = 'google.colab' in sys.modules
print('Colab:', IN_COLAB, '| Python', platform.python_version(), '|', platform.platform())
gpu = sh('nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader', check=False)
if gpu.returncode != 0:
    print('\\n*** No NVIDIA GPU visible. Runtime -> Change runtime type -> T4 GPU, then rerun. ***')
    print('CPU-only steps (E0/E1/E2 + tests) will still run; CUDA steps will be skipped.')
NVCC = shutil.which('nvcc') or ('/usr/local/cuda/bin/nvcc' if os.path.exists('/usr/local/cuda/bin/nvcc') else None)
print('nvcc:', NVCC)
if NVCC: sh(f'{NVCC} --version')
sh('lscpu | head -20', check=False)
""")

code("""
# ---- clone or update the repository -------------------------------------------------------------
WORK = '/content/TierMind-GPU' if IN_COLAB else os.path.abspath('TierMind-GPU')
url = REPO_URL
try:
    from google.colab import userdata
    tok = userdata.get('GH_TOKEN')
    if tok and url.startswith('https://'):
        url = url.replace('https://', f'https://x-access-token:{tok}@')
except Exception:
    pass  # public repository or not on Colab
if os.path.isdir(os.path.join(WORK, '.git')):
    subprocess.run(f'git -C {WORK} fetch -q origin {BRANCH} && git -C {WORK} checkout -q {BRANCH} && git -C {WORK} reset -q --hard origin/{BRANCH}', shell=True, check=True)
else:
    r = subprocess.run(['git', 'clone', '-q', '-b', BRANCH, url, WORK], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError('clone failed (check REPO_URL / GH_TOKEN): ' + r.stderr.replace(url, REPO_URL))
subprocess.run(['git', '-C', WORK, 'remote', 'set-url', 'origin', REPO_URL])  # never keep the token
os.chdir(WORK); sys.path.insert(0, WORK)
sh('git log -1 --oneline')
""")

code("""
sh(f'{sys.executable} -m pip install -q -r requirements.txt')
""")

code("""
# ---- compile: C++ (-O3 -fopenmp) and CUDA (nvcc -arch=native, ptxas register report) ------------
sh(f'{sys.executable} parallel_engine/build.py')
if os.path.exists('parallel_engine/build/ptxas_report.txt'):
    print(open('parallel_engine/build/ptxas_report.txt').read()[-4000:])
""")

code("""
# ---- correctness: golden test vs the original TierMind engine + every backend vs E0 ---------------
r = sh(f'{sys.executable} -m pytest -q -rs tests', check=False)
assert r.returncode == 0, 'tests failed: see output above. Benchmarks are not run on an incorrect build.'
from tiermind.backends import native
print(json.dumps({'cpu': native.cpu_info(), 'gpu': native.cuda_info()}, indent=1))
""")

code("""
TAG = time.strftime('%Y%m%d-%H%M%S')
OUT = f'results/run_{TAG}'
os.makedirs(OUT, exist_ok=True)
if RUN_PROFILE:
    sh(f'{sys.executable} -m benchmarks.profile_nsga2 --n 1000 10000 --pop 100 --gen 30 --out {OUT}/profile_e0.json')
""")

code("""
# ---- evaluator benchmarks: scaling, OpenMP threads, CUDA ablation + block sizes -------------------
p = subprocess.Popen([sys.executable, '-u', '-m', 'benchmarks.bench_evaluators', '--suite', SUITE, '--out', OUT],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout: print(line, end='')
assert p.wait() == 0
""")

code("""
# ---- quick look at the measured results -----------------------------------------------------------
import pandas as pd
d = json.load(open(f'{OUT}/evaluators.json'))
df = pd.DataFrame(d['rows'])
sc = df[(df.exp == 'scaling') & (df.status == 'ok')].pivot_table(index=['N', 'P'], columns='backend', values='median_ms')
print('median ms per population evaluation'); display(sc.round(3))
if 'E1' in sc:
    print('speedup vs sequential C++ (E1)'); display((sc.rdiv(sc['E1'], axis=0)).round(2))
ab = df[df.exp == 'ablation']
if 'stage' in ab: display(ab[['stage', 'median_ms', 'h2d_ms', 'kernel_ms', 'd2h_ms']].round(3))
""")

md("""
## Frontend replay pack (Phase 9)

Runs the same experiment documents the local frontend shows (Operation Nightfall, scenarios A-I, adaptive E5,
policy comparison, Parallel Reality) **on the CUDA backends**, plus a larger-scale Parallel Reality comparison.
Every document carries `provenance.mode = "colab"` and the hardware block (GPU name, compute capability,
nvcc, OpenMP), so the frontend labels it *Replay · Colab run* and never as live computation. Nothing is run
when no GPU is visible: a CPU-only Colab run would add nothing the laptop cannot record itself.
""")

code("""
# ---- experiment documents for the frontend (results/experiments/*-gpu.json) ------------------------
from tiermind.backends import registry
if registry.available('E4'):
    for cmd in ['demo-pack --mode colab --gpu',
                'compare --backends E0 E1 E2 E3 E4 --n 100000 500000 --pop 100 --skip-timed --mode colab --name parallel-reality-scale-gpu']:
        p = subprocess.Popen(f'{sys.executable} -u -m tiermind.experiments.run {cmd}', shell=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout: print(line, end='')
        assert p.wait() == 0, cmd
    print(sorted(f for f in os.listdir('results/experiments') if f.endswith('-gpu.json')))
else:
    print('E4 (CUDA) not available: skipping the GPU replay pack. Reason:', registry.capabilities()['backends']['E4'].get('note'))
""")

code("""
# ---- package everything for the frontend / report -------------------------------------------------
shutil.copy('parallel_engine/build/build_info.json', OUT)
if os.path.exists('parallel_engine/build/ptxas_report.txt'): shutil.copy('parallel_engine/build/ptxas_report.txt', OUT)
sh('nvidia-smi > ' + OUT + '/nvidia_smi.txt', check=False)
# zip paths are repo-relative: unzip in the repo root, then `python tools/bundle_demo.py`
import zipfile, glob
zipf = (f'/content/tiermind_results_{TAG}' if IN_COLAB else f'tiermind_results_{TAG}') + '.zip'
with zipfile.ZipFile(zipf, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f'{OUT}/**/*', recursive=True) + glob.glob('results/experiments/*-gpu.json'):
        if os.path.isfile(f): z.write(f)
print('packaged', zipf)
if IN_COLAB:
    from google.colab import files; files.download(zipf)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).resolve().parents[1] / "notebooks" / "TierMind_GPU_Master.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

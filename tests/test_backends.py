"""Every backend must reproduce the canonical aggregates on identical candidate matrices.

Per-element arithmetic is identical (shared tables), so only summation order differs:
relative tolerance 1e-10 on sums, exact on integer counts (critical violations, invalid genes).
CUDA cases skip automatically when libtm_cuda is not built / no GPU (e.g. on a laptop).
"""
import numpy as np
import pytest

from tiermind.backends import native
from tiermind.core.objectives import (A_CRIT, A_INVALID, N_AGG, build_tables, derive, evaluate_numpy,
                                      evaluate_scalar)
from tiermind.core.params import PROFILES
from tiermind.core.placement import RepairPlan, repair_fast
from tiermind.core.problem import budget_for, latency_matrix, make_problem
from tiermind.simulation.workload import Workload, make_files

RTOL = 1e-10


def make(n, seed=0, profile="onprem"):
    rng = np.random.default_rng(seed)
    f = make_files(n, rng)
    tiers = PROFILES[profile]
    L = latency_matrix(tiers, f)
    lam = Workload(f, 0.3, rng).step(0.0)
    p = rng.integers(0, 3, n).astype(np.int8)
    prob = make_problem(tiers, f.size, L, f.sigma, lam, p)
    prob.budget = budget_for(prob, 0.05)
    prob.mig_budget = 0.02 * float(f.size.sum())
    return prob


def population(n, P, seed=1, invalid=False):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 3, (P, n)).astype(np.int8)
    if invalid and n > 3:
        X[0, :3] = [-1, 3, 7]
    return X


def cpu_backends(t):
    try:
        native.cpu_lib()
    except (FileNotFoundError, OSError):
        return []
    return [native.CpuSeqBackend(t)] + [native.CpuOmpBackend(t, threads=4, strategy=s, schedule=sc)
                                        for s in (0, 1) for sc in (0, 1)]


def cuda_backends(t):
    if not native.cuda_info().get("available"):
        return []
    out = [native.CudaBackend(t, variant=0, x_bytes=4, persistent=False),
           native.CudaBackend(t, variant=0, x_bytes=1)]
    for T in (1, 2, 4, 8):
        for soa in (False, True):
            out.append(native.CudaBackend(t, variant=1, cand_tile=T, soa=soa))
    out.append(native.CudaBackend(t, variant=1, block=64, grid_files=1))  # single block per tile: long stride loop
    return out


def check(ref, got, label):
    assert got.shape == ref.shape, label
    np.testing.assert_allclose(got[:, :A_CRIT], ref[:, :A_CRIT], rtol=RTOL, atol=1e-9, err_msg=label)
    np.testing.assert_array_equal(got[:, A_CRIT:], ref[:, A_CRIT:], err_msg=label)


@pytest.mark.parametrize("n,P", [(1, 3), (31, 5), (33, 7), (257, 9), (5000, 37)])
def test_numpy_matches_scalar_oracle(n, P):
    t = build_tables(make(n))
    X = population(n, P, invalid=True)
    ref = np.stack([evaluate_scalar(t, x) for x in X])
    check(ref, evaluate_numpy(t, X), "E0")


@pytest.mark.parametrize("n,P", [(1, 1), (31, 5), (33, 7), (1000, 64), (20000, 33)])
def test_native_backends_agree(n, P):
    t = build_tables(make(n))
    X = population(n, P, invalid=True)
    ref = evaluate_numpy(t, X)
    backends = cpu_backends(t) + cuda_backends(t)
    if not backends:
        pytest.skip("no native library built")
    for b in backends:
        check(ref, b.evaluate(X), f"{b.key} {getattr(b, 'opts', '')}")
        b.close()


def test_edge_cases_full_tier_and_empty_population():
    n = 2000
    prob = make(n)
    t = build_tables(prob)
    X = np.stack([np.full(n, k, dtype=np.int8) for k in range(3)])  # everything on one tier
    ref = evaluate_numpy(t, X)
    for b in cpu_backends(t) + cuda_backends(t):
        check(ref, b.evaluate(X), b.key)
        assert b.evaluate(X[:0]).shape == (0, N_AGG)
        b.close()
    F, G = derive(prob, ref)
    # all-on-NVMe exceeds the on-prem NVMe capacity (5 % of the data) -> infeasible
    assert G[0, 1] > 0
    assert ref[:, A_INVALID].sum() == 0


def test_native_repair_matches_python():
    try:
        native.cpu_lib()
    except (FileNotFoundError, OSError):
        pytest.skip("no native library built")
    for seed, n in [(0, 500), (1, 4000)]:
        prob = make(n, seed)
        plan = RepairPlan(prob)
        X = population(n, 24, seed=seed + 5, invalid=True)
        X[1:6] = 0  # heavily over-full hot tier
        ref = np.stack([repair_fast(plan, x) for x in X])
        for threads in (1, 4):
            np.testing.assert_array_equal(native.NativeRepair(plan, threads)(X), ref)


def test_deterministic_generation():
    a, b = make(3000, seed=7), make(3000, seed=7)
    np.testing.assert_array_equal(a.s, b.s)
    np.testing.assert_array_equal(a.lam, b.lam)
    np.testing.assert_array_equal(a.p, b.p)

// E1 (sequential C++) and E2 (OpenMP) evaluators + native batch constraint repair.
//
// Both evaluators perform exactly the per-element arithmetic of tiermind/core/objectives.py
// (evaluate_scalar): only the summation order can differ, so results agree to ~1e-12 relative.
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../include/tm_eval.h"

namespace {

constexpr int PAD = 16;  // 16 doubles = 128 B per thread slot: no two threads share a cache line

// Accumulate one file into a candidate's aggregates. Shared by E1 and E2.
inline void accumulate(const tm_tables* t, int64_t i, int k, double* acc) {
  if (k < 0 || k >= TM_K) { acc[TM_A_INVALID] += 1.0; return; }
  const int64_t ik = i * TM_K + k;
  acc[TM_A_STORAGE] += t->cost[ik];
  acc[TM_A_WLAT] += t->wlat[ik];
  if (k != t->p[i]) acc[TM_A_MOVED] += t->s[i];
  acc[TM_A_GB0 + k] += t->s[i];
  acc[TM_A_IO0 + k] += t->lam[i];
  acc[TM_A_CRIT] += t->bad[ik];
}

inline void eval_candidate(const tm_tables* t, const int8_t* x, double* acc) {
  for (int a = 0; a < TM_NAGG; ++a) acc[a] = 0.0;
  const int64_t n = t->n;
  for (int64_t i = 0; i < n; ++i) accumulate(t, i, x[i], acc);
}

// ---------------------------------------------------------------------------------------- repair
inline bool tier_ok(const tm_repair_plan* pl, const double* gb, const double* io, int k) {
  return gb[k] <= pl->cap[k] + 1e-9 && io[k] <= pl->lim[k] + 1e-9;
}

// Port of tiermind.core.placement.repair_fast (itself bit-identical to engine.ts repair).
void repair_one(const tm_repair_plan* pl, const double* s, const double* lam, int8_t* x) {
  const int64_t n = pl->n;
  const int b = TM_K - 1;
  for (int64_t i = 0; i < n; ++i) {
    if (x[i] < 0 || x[i] >= TM_K) x[i] = (int8_t)b;  // invalid gene -> cheapest tier (documented)
    if (pl->crit[i] && !pl->allowed[i * TM_K + x[i]]) x[i] = pl->fix_tier[i];
  }
  const int64_t* dem[2] = {pl->demote0, pl->demote1};
  const int64_t ndem[2] = {pl->n_demote0, pl->n_demote1};
  for (int pass = 0; pass < pl->passes; ++pass) {
    double gb[TM_K] = {0, 0, 0}, io[TM_K] = {0, 0, 0};
    for (int64_t i = 0; i < n; ++i) { gb[x[i]] += s[i]; io[x[i]] += lam[i]; }
    for (int k = 0; k < b; ++k) {
      if (tier_ok(pl, gb, io, k)) continue;
      for (int64_t j = 0; j < ndem[k]; ++j) {
        const int64_t i = dem[k][j];
        if (x[i] != k) continue;
        if (tier_ok(pl, gb, io, k)) break;
        x[i] = (int8_t)(k + 1);
        gb[k] -= s[i]; io[k] -= lam[i]; gb[k + 1] += s[i]; io[k + 1] += lam[i];
      }
    }
    if (io[b] <= pl->lim[b] + 1e-9) break;
    for (int64_t j = 0; j < n; ++j) {
      const int64_t i = pl->dense[j];
      if (x[i] != b) continue;
      if (io[b] <= pl->lim[b] + 1e-9) break;
      for (int k = b - 1; k >= 0; --k) {
        if (io[k] + lam[i] <= pl->lim[k]) {
          x[i] = (int8_t)k;
          gb[k] += s[i]; io[k] += lam[i]; gb[b] -= s[i]; io[b] -= lam[i];
          break;
        }
      }
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------------------- API

TM_API int tm_cpu_info(char* buf, int len) {
  int threads = 1, omp = 0;
#ifdef _OPENMP
  threads = omp_get_max_threads();
  omp = _OPENMP;
#endif
#if defined(__clang__)
  const char* cc = "clang " __clang_version__;
#elif defined(__GNUC__)
  const char* cc = "gcc " __VERSION__;
#else
  const char* cc = "unknown";
#endif
  return snprintf(buf, len, "{\"compiler\": \"%s\", \"openmp\": %d, \"max_threads\": %d}", cc, omp, threads);
}

// E1: one core, candidates one after another, files in index order.
TM_API void tm_cpu_eval_seq(const tm_tables* t, const int8_t* X, int64_t P, double* out) {
  for (int64_t c = 0; c < P; ++c) eval_candidate(t, X + c * t->n, out + c * TM_NAGG);
}

// E2: OpenMP.
//   strategy 0 = population parallel: each thread evaluates whole candidates (no shared accumulators).
//   strategy 1 = file parallel: all threads split the files of one candidate; thread-local, cache-line
//                padded partial sums are combined in fixed thread order (deterministic result).
//   schedule   0 = static, 1 = dynamic (chunk = `chunk`).
TM_API void tm_cpu_eval_omp(const tm_tables* t, const int8_t* X, int64_t P, double* out, int nthreads,
                            int strategy, int schedule, int chunk) {
#ifndef _OPENMP
  (void)nthreads; (void)strategy; (void)schedule; (void)chunk;
  tm_cpu_eval_seq(t, X, P, out);
#else
  if (nthreads <= 0) nthreads = omp_get_max_threads();
  if (chunk <= 0) chunk = 1;
  if (strategy == 0) {
    if (schedule == 0) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
      for (int64_t c = 0; c < P; ++c) eval_candidate(t, X + c * t->n, out + c * TM_NAGG);
    } else {
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, chunk)
      for (int64_t c = 0; c < P; ++c) eval_candidate(t, X + c * t->n, out + c * TM_NAGG);
    }
    return;
  }
  std::vector<double> part((size_t)nthreads * PAD, 0.0);
  const int64_t n = t->n;
#pragma omp parallel num_threads(nthreads)
  {
    const int tid = omp_get_thread_num();
    const int nt = omp_get_num_threads();
    double* loc = part.data() + (size_t)tid * PAD;
    for (int64_t c = 0; c < P; ++c) {
      const int8_t* x = X + c * n;
      for (int a = 0; a < TM_NAGG; ++a) loc[a] = 0.0;
#pragma omp for schedule(static) nowait
      for (int64_t i = 0; i < n; ++i) accumulate(t, i, x[i], loc);
#pragma omp barrier
#pragma omp single
      {
        double* o = out + c * TM_NAGG;
        for (int a = 0; a < TM_NAGG; ++a) o[a] = 0.0;
        for (int r = 0; r < nt; ++r)
          for (int a = 0; a < TM_NAGG; ++a) o[a] += part[(size_t)r * PAD + a];
      }  // implicit barrier: partials are not overwritten before they are combined
    }
  }
#endif
}

// Batch repair, in place, candidates in parallel (nthreads <= 1: sequential).
TM_API void tm_cpu_repair(const tm_repair_plan* pl, const double* s, const double* lam, int8_t* X, int64_t P,
                          int nthreads) {
#ifdef _OPENMP
  if (nthreads != 1) {
    if (nthreads <= 0) nthreads = omp_get_max_threads();
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
    for (int64_t c = 0; c < P; ++c) repair_one(pl, s, lam, X + c * pl->n);
    return;
  }
#endif
  (void)nthreads;
  for (int64_t c = 0; c < P; ++c) repair_one(pl, s, lam, X + c * pl->n);
}

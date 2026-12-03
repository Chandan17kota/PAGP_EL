// TierMind-GPU native evaluation engine: shared C ABI used by every backend library.
//
// Python loads the libraries with ctypes (tiermind/backends/native.py). A plain C ABI was chosen over
// pybind11 so the same headers build with g++ (Linux/Colab), nvcc and a Windows clang/zig toolchain,
// with no compiler/Python ABI matching problems. Per-call ctypes overhead is ~microseconds, measured in
// the benchmarks and negligible next to a P x N evaluation.
//
// Problem layout (identical to tiermind/core/objectives.py):
//   N files, K = 3 tiers (0 hot, 1 warm, 2 cold), population X of P candidates, X[c*N + i] = tier.
//   Per-file x per-tier tables are row-major [i*3 + k] (array of structures, as NumPy produces them).
//   Output: P x 11 aggregates, out[c*11 + a] with the A_* layout below.
#ifndef TM_EVAL_H
#define TM_EVAL_H

#include <stdint.h>

#ifdef _WIN32
#define TM_API extern "C" __declspec(dllexport)
#else
#define TM_API extern "C" __attribute__((visibility("default")))
#endif

#define TM_K 3
#define TM_NAGG 11
enum {
  TM_A_STORAGE = 0,  // sum price[x_i] * s_i                      INR / epoch
  TM_A_WLAT = 1,     // sum w_i * L[i, x_i]                       (divide by sum w on the host)
  TM_A_MOVED = 2,    // sum s_i over files with x_i != p_i        GB
  TM_A_GB0 = 3,      // 3..5  GB per tier
  TM_A_IO0 = 6,      // 6..8  IOPS per tier
  TM_A_CRIT = 9,     // critical files on an SLA-violating tier
  TM_A_INVALID = 10  // genes outside {0,1,2}
};

typedef struct {
  int64_t n;
  const double* cost;   // [N*3] price_k * s_i
  const double* wlat;   // [N*3] w_i * L_ik
  const uint8_t* bad;   // [N*3] 1 if critical file i violates its SLA on tier k
  const double* s;      // [N]   GB
  const double* lam;    // [N]   IOPS
  const int8_t* p;      // [N]   current tier
} tm_tables;

// Candidate-independent repair plan (tiermind/core/placement.py RepairPlan), built once per epoch.
typedef struct {
  int64_t n;
  const int8_t* fix_tier;      // [N]  slowest allowed tier (critical-file fix target)
  const uint8_t* crit;         // [N]
  const uint8_t* allowed;      // [N*3]
  const int64_t* demote0;      // files allowed on tier 1, ascending demotion key out of tier 0
  int64_t n_demote0;
  const int64_t* demote1;      // files allowed on tier 2, ascending demotion key out of tier 1
  int64_t n_demote1;
  const int64_t* dense;        // all files, descending IOPS/GB
  double cap[TM_K];            // C_k, GB
  double lim[TM_K];            // headroom * P_k, IOPS
  int32_t passes;              // 4
} tm_repair_plan;

typedef struct {
  double h2d_ms;     // host -> device transfer (CUDA events)
  double kernel_ms;  // kernels only (CUDA events)
  double d2h_ms;     // device -> host transfer
  double total_ms;   // wall-clock for the whole call (host timer, synchronised)
} tm_timing;

#endif

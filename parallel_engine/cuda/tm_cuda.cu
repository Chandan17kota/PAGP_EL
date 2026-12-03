// E3 (basic CUDA) and E4 (optimised CUDA) population evaluators.
//
// Work decomposition: the population is a P x N matrix (rows = candidate placements, columns = files).
// Every (candidate, file) pair contributes to 11 per-candidate sums, so evaluation is a batched
// segmented reduction: P independent reductions of length N.
//
// E3 basic   one thread per (candidate, file) element; grid = (ceil(N/B), P); shared-memory tree
//            reduction per block; one atomicAdd per block per aggregate. Population sent as int32.
// E4 options (each is a switch so the ablation can measure it in isolation):
//   persistent  file tables stay resident on the device for the epoch (else re-uploaded every call)
//   x_bytes=1   population sent as uint8 (each gene is 0..2): 4x less PCIe traffic than int32
//   reduction   warp shuffle (__shfl_down_sync) + per-warp shared slots + deterministic second-stage
//               kernel (no atomics, bit-reproducible run to run)
//   layout      structure-of-arrays tier planes (cost[k*N+i]) instead of row-major [i*3+k]
//   cand_tile T each thread loads one file's metadata ONCE into registers and reuses it for T candidates,
//               so global traffic per element drops from ~35 B to ~1 B + 35/T B
//   accumulate  branch-free tier selects: a runtime index into a register array (acc[GB0+k]) would
//               force the accumulators into local memory
//
// Timing: CUDA events around H2D, kernels and D2H; host wall clock (after synchronisation) for the call.
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../include/tm_eval.h"

static char g_err[512] = "";

#define CK(call)                                                                                  \
  do {                                                                                            \
    cudaError_t e_ = (call);                                                                      \
    if (e_ != cudaSuccess) {                                                                      \
      snprintf(g_err, sizeof(g_err), "%s:%d %s", __FILE__, __LINE__, cudaGetErrorString(e_));     \
      return -1;                                                                                  \
    }                                                                                             \
  } while (0)

typedef struct {
  int variant;     // 0 = E3 basic kernel, 1 = E4 optimised kernel
  int block;       // threads per block
  int cand_tile;   // E4: candidates per thread (1, 2, 4, 8)
  int soa;         // E4: 1 = structure-of-arrays tables
  int persistent;  // 1 = reuse device-resident tables (0 = re-upload every call, naive host code)
  int grid_files;  // E4: blocks along the file axis per candidate group (0 = auto)
} tm_cuda_opts;

struct Ctx {
  int64_t n = 0;
  tm_tables host{};  // host pointers, kept for the non-persistent path
  double *cost = nullptr, *wlat = nullptr, *s = nullptr, *lam = nullptr;
  uint8_t* bad = nullptr;
  int8_t* p = nullptr;
  double *costT = nullptr, *wlatT = nullptr;  // SoA planes [k*N + i]
  uint8_t* meta = nullptr;                    // bits 0..2: bad on tier k; bits 4..5: current tier p
  std::vector<double> hCostT, hWlatT;         // host-side SoA copies (built once)
  std::vector<uint8_t> hMeta;
  void* X = nullptr;
  size_t capX = 0;
  double *out = nullptr, *part = nullptr;
  size_t capOut = 0, capPart = 0;
  cudaStream_t st{};
  cudaEvent_t ev[4];
  int sms = 0;
};

// ------------------------------------------------------------------------------------------ kernels

// E3: one thread per element, shared-memory tree reduction, atomics into the output.
template <typename XT>
__global__ void k_basic(const double* __restrict__ cost, const double* __restrict__ wlat,
                        const uint8_t* __restrict__ bad, const double* __restrict__ s,
                        const double* __restrict__ lam, const int8_t* __restrict__ p,
                        const XT* __restrict__ X, int64_t n, double* out) {
  extern __shared__ double sm[];  // [TM_NAGG][blockDim.x]
  const int tid = threadIdx.x;
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + tid;
  const int64_t c = blockIdx.y;
  double v[TM_NAGG];
  for (int a = 0; a < TM_NAGG; ++a) v[a] = 0.0;
  if (i < n) {
    const int k = (int)X[c * n + i];
    if (k < 0 || k >= TM_K) {
      v[TM_A_INVALID] = 1.0;
    } else {
      v[TM_A_STORAGE] = cost[i * TM_K + k];
      v[TM_A_WLAT] = wlat[i * TM_K + k];
      v[TM_A_MOVED] = (k != p[i]) ? s[i] : 0.0;
      v[TM_A_GB0 + k] = s[i];
      v[TM_A_IO0 + k] = lam[i];
      v[TM_A_CRIT] = (double)bad[i * TM_K + k];
    }
  }
  for (int a = 0; a < TM_NAGG; ++a) sm[a * blockDim.x + tid] = v[a];
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride)
      for (int a = 0; a < TM_NAGG; ++a) sm[a * blockDim.x + tid] += sm[a * blockDim.x + tid + stride];
    __syncthreads();
  }
  if (tid == 0)
    for (int a = 0; a < TM_NAGG; ++a) atomicAdd(&out[c * TM_NAGG + a], sm[a * blockDim.x]);
}

__device__ __forceinline__ double warp_sum(double v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

// E4: grid-stride over files, T candidates per thread, register accumulators, warp-shuffle reduction,
// per-block partials written to `part` (no atomics).
template <int T, bool SOA>
__global__ void k_opt(const double* __restrict__ cost, const double* __restrict__ wlat,
                      const uint8_t* __restrict__ meta, const double* __restrict__ s,
                      const double* __restrict__ lam, const uint8_t* __restrict__ X, int64_t n, int64_t P,
                      double* __restrict__ part) {
  extern __shared__ double sm[];  // [nwarps][T][TM_NAGG]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
  const int64_t c0 = (int64_t)blockIdx.y * T;

  double st[T], wl[T], mv[T], g0[T], g1[T], g2[T], q0[T], q1[T], q2[T];
  unsigned crit[T], inv[T];
#pragma unroll
  for (int t = 0; t < T; ++t) {
    st[t] = wl[t] = mv[t] = g0[t] = g1[t] = g2[t] = q0[t] = q1[t] = q2[t] = 0.0;
    crit[t] = inv[t] = 0u;
  }

  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    // load this file's metadata once ...
    double cst0, cst1, cst2, wl0, wl1, wl2;
    if (SOA) {
      cst0 = cost[i]; cst1 = cost[n + i]; cst2 = cost[2 * n + i];
      wl0 = wlat[i]; wl1 = wlat[n + i]; wl2 = wlat[2 * n + i];
    } else {
      cst0 = cost[3 * i]; cst1 = cost[3 * i + 1]; cst2 = cost[3 * i + 2];
      wl0 = wlat[3 * i]; wl1 = wlat[3 * i + 1]; wl2 = wlat[3 * i + 2];
    }
    const double si = s[i], li = lam[i];
    const unsigned m = meta[i];
    const int pi = (int)((m >> 4) & 3u);
    // ... and reuse it for T candidates (coalesced 1-byte reads of X along the file axis)
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const int64_t c = c0 + t;
      if (c < P) {
        const int k = X[c * n + i];
        if (k > 2) {
          inv[t] += 1u;
        } else {
          const bool h0 = k == 0, h1 = k == 1, h2 = k == 2;  // branch-free tier selects
          st[t] += h0 ? cst0 : (h1 ? cst1 : cst2);
          wl[t] += h0 ? wl0 : (h1 ? wl1 : wl2);
          mv[t] += (k != pi) ? si : 0.0;
          g0[t] += h0 ? si : 0.0; g1[t] += h1 ? si : 0.0; g2[t] += h2 ? si : 0.0;
          q0[t] += h0 ? li : 0.0; q1[t] += h1 ? li : 0.0; q2[t] += h2 ? li : 0.0;
          crit[t] += (m >> k) & 1u;
        }
      }
    }
  }

  // reduction: warp shuffle -> one shared slot per warp -> fixed-order sum -> one partial per block
#pragma unroll
  for (int t = 0; t < T; ++t) {
    double v[TM_NAGG] = {st[t], wl[t], mv[t], g0[t], g1[t], g2[t], q0[t], q1[t], q2[t],
                         (double)crit[t], (double)inv[t]};
#pragma unroll
    for (int a = 0; a < TM_NAGG; ++a) {
      const double r = warp_sum(v[a]);
      if (lane == 0) sm[(warp * T + t) * TM_NAGG + a] = r;
    }
  }
  __syncthreads();
  for (int j = threadIdx.x; j < T * TM_NAGG; j += blockDim.x) {
    const int t = j / TM_NAGG, a = j % TM_NAGG;
    const int64_t c = c0 + t;
    if (c >= P) continue;
    double r = 0.0;
    for (int w = 0; w < nwarps; ++w) r += sm[(w * T + t) * TM_NAGG + a];  // fixed order: deterministic
    part[(c * gridDim.x + blockIdx.x) * TM_NAGG + a] = r;
  }
}

// Second stage: out[c][a] = sum over file-blocks g of part[c][g][a], in fixed order.
__global__ void k_finish(const double* __restrict__ part, int gx, int64_t P, double* __restrict__ out) {
  const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= P * TM_NAGG) return;
  const int64_t c = j / TM_NAGG, a = j % TM_NAGG;
  double r = 0.0;
  for (int g = 0; g < gx; ++g) r += part[(c * gx + g) * TM_NAGG + a];
  out[j] = r;
}

// ------------------------------------------------------------------------------------------ host

static int upload_tables(Ctx* x) {
  const int64_t n = x->n;
  const tm_tables* t = &x->host;
  CK(cudaMemcpyAsync(x->cost, t->cost, n * 3 * sizeof(double), cudaMemcpyHostToDevice, x->st));
  CK(cudaMemcpyAsync(x->wlat, t->wlat, n * 3 * sizeof(double), cudaMemcpyHostToDevice, x->st));
  CK(cudaMemcpyAsync(x->bad, t->bad, n * 3, cudaMemcpyHostToDevice, x->st));
  CK(cudaMemcpyAsync(x->s, t->s, n * sizeof(double), cudaMemcpyHostToDevice, x->st));
  CK(cudaMemcpyAsync(x->lam, t->lam, n * sizeof(double), cudaMemcpyHostToDevice, x->st));
  CK(cudaMemcpyAsync(x->p, t->p, n, cudaMemcpyHostToDevice, x->st));
  CK(cudaMemcpyAsync(x->costT, x->hCostT.data(), n * 3 * sizeof(double), cudaMemcpyHostToDevice, x->st));
  CK(cudaMemcpyAsync(x->wlatT, x->hWlatT.data(), n * 3 * sizeof(double), cudaMemcpyHostToDevice, x->st));
  CK(cudaMemcpyAsync(x->meta, x->hMeta.data(), n, cudaMemcpyHostToDevice, x->st));
  return 0;
}

TM_API const char* tm_cuda_last_error() { return g_err; }

TM_API int tm_cuda_info(char* buf, int len) {
  int dev = 0, drv = 0, rt = 0;
  cudaDeviceProp pr;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&pr, dev) != cudaSuccess)
    return snprintf(buf, len, "{\"available\": false}");
  cudaDriverGetVersion(&drv);
  cudaRuntimeGetVersion(&rt);
  return snprintf(buf, len,
                  "{\"available\": true, \"name\": \"%s\", \"cc\": \"%d.%d\", \"sms\": %d, \"global_mem_mb\": %zu, "
                  "\"shared_per_block_kb\": %zu, \"regs_per_block\": %d, \"warp\": %d, \"max_threads_per_sm\": %d, "
                  "\"l2_kb\": %d, \"driver\": %d, \"runtime\": %d}",
                  pr.name, pr.major, pr.minor, pr.multiProcessorCount, (size_t)(pr.totalGlobalMem >> 20),
                  (size_t)(pr.sharedMemPerBlock >> 10), pr.regsPerBlock, pr.warpSize, pr.maxThreadsPerMultiProcessor,
                  pr.l2CacheSize >> 10, drv, rt);
}

TM_API void tm_cuda_destroy(void* h) {
  Ctx* x = (Ctx*)h;
  if (!x) return;
  cudaFree(x->cost); cudaFree(x->wlat); cudaFree(x->costT); cudaFree(x->wlatT); cudaFree(x->bad);
  cudaFree(x->meta); cudaFree(x->p); cudaFree(x->s); cudaFree(x->lam); cudaFree(x->X);
  cudaFree(x->out); cudaFree(x->part);
  for (int e = 0; e < 4; ++e) cudaEventDestroy(x->ev[e]);
  cudaStreamDestroy(x->st);
  delete x;
}

// Uploads the epoch's tables once. upload_ms (optional) receives the wall time of the upload.
TM_API void* tm_cuda_create(const tm_tables* t, double* upload_ms) {
  Ctx* x = new Ctx();
  x->n = t->n;
  x->host = *t;
  const int64_t n = t->n;
  x->hCostT.resize(n * 3); x->hWlatT.resize(n * 3); x->hMeta.resize(n);
  for (int k = 0; k < 3; ++k)
    for (int64_t i = 0; i < n; ++i) { x->hCostT[k * n + i] = t->cost[i * 3 + k]; x->hWlatT[k * n + i] = t->wlat[i * 3 + k]; }
  for (int64_t i = 0; i < n; ++i)
    x->hMeta[i] = (uint8_t)((t->bad[i * 3] ? 1 : 0) | (t->bad[i * 3 + 1] ? 2 : 0) | (t->bad[i * 3 + 2] ? 4 : 0) |
                            ((t->p[i] & 3) << 4));
  int dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&x->sms, cudaDevAttrMultiProcessorCount, dev);
  bool ok = cudaStreamCreate(&x->st) == cudaSuccess;
  for (int e = 0; e < 4; ++e) ok = ok && cudaEventCreate(&x->ev[e]) == cudaSuccess;
  ok = ok && cudaMalloc(&x->cost, n * 3 * sizeof(double)) == cudaSuccess;
  ok = ok && cudaMalloc(&x->wlat, n * 3 * sizeof(double)) == cudaSuccess;
  ok = ok && cudaMalloc(&x->costT, n * 3 * sizeof(double)) == cudaSuccess;
  ok = ok && cudaMalloc(&x->wlatT, n * 3 * sizeof(double)) == cudaSuccess;
  ok = ok && cudaMalloc(&x->bad, n * 3) == cudaSuccess;
  ok = ok && cudaMalloc(&x->meta, n) == cudaSuccess;
  ok = ok && cudaMalloc(&x->p, n) == cudaSuccess;
  ok = ok && cudaMalloc(&x->s, n * sizeof(double)) == cudaSuccess;
  ok = ok && cudaMalloc(&x->lam, n * sizeof(double)) == cudaSuccess;
  if (!ok) {
    snprintf(g_err, sizeof(g_err), "tm_cuda_create: allocation failed (%s)", cudaGetErrorString(cudaGetLastError()));
    tm_cuda_destroy(x);
    return nullptr;
  }
  auto t0 = std::chrono::high_resolution_clock::now();
  if (upload_tables(x) != 0 || cudaStreamSynchronize(x->st) != cudaSuccess) { tm_cuda_destroy(x); return nullptr; }
  if (upload_ms)
    upload_ms[0] = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
  return x;
}

// Bytes of device memory needed for P candidates (used by the host for safe batching).
TM_API double tm_cuda_bytes_needed(int64_t n, int64_t P, int x_bytes, int64_t gx) {
  const double tables = (double)n * (4 * 3 * 8 + 3 + 1 + 1 + 2 * 8);
  return tables + (double)P * n * x_bytes + (double)P * TM_NAGG * 8 * (1 + (gx > 0 ? gx : 64));
}

TM_API int tm_cuda_free_mem(double* free_b, double* total_b) {
  size_t f = 0, t = 0;
  CK(cudaMemGetInfo(&f, &t));
  *free_b = (double)f; *total_b = (double)t;
  return 0;
}

static int ensure(void** ptr, size_t* cap, size_t need) {
  if (*cap >= need) return 0;
  cudaFree(*ptr);
  *ptr = nullptr;
  *cap = 0;
  CK(cudaMalloc(ptr, need));
  *cap = need;
  return 0;
}

template <int T, bool SOA>
static void launch_opt(Ctx* x, dim3 grid, int block, size_t smem, int64_t P) {
  k_opt<T, SOA><<<grid, block, smem, x->st>>>(SOA ? x->costT : x->cost, SOA ? x->wlatT : x->wlat, x->meta, x->s,
                                              x->lam, (const uint8_t*)x->X, x->n, P, x->part);
}

// Evaluate P candidates. Xh: P*N genes, int8/uint8 (x_bytes = 1) or int32 (x_bytes = 4, E3 only).
TM_API int tm_cuda_eval(void* h, const void* Xh, int x_bytes, int64_t P, double* out_h, const tm_cuda_opts* o,
                        tm_timing* tim) {
  Ctx* x = (Ctx*)h;
  const int64_t n = x->n;
  const int block = o->block > 0 ? o->block : 256;
  if (block % 32 != 0 || block > 1024) { snprintf(g_err, sizeof(g_err), "block must be a multiple of 32, <= 1024"); return -1; }
  if (o->variant == 1 && x_bytes != 1) { snprintf(g_err, sizeof(g_err), "E4 expects 1-byte genes"); return -1; }
  if (x_bytes != 1 && x_bytes != 4) { snprintf(g_err, sizeof(g_err), "x_bytes must be 1 or 4"); return -1; }
  if (P <= 0 || n <= 0) { snprintf(g_err, sizeof(g_err), "empty population or file set"); return -1; }
  auto w0 = std::chrono::high_resolution_clock::now();

  if (ensure(&x->X, &x->capX, (size_t)P * n * x_bytes)) return -1;
  if (ensure((void**)&x->out, &x->capOut, (size_t)P * TM_NAGG * 8)) return -1;

  CK(cudaEventRecord(x->ev[0], x->st));
  if (!o->persistent && upload_tables(x) != 0) return -1;
  CK(cudaMemcpyAsync(x->X, Xh, (size_t)P * n * x_bytes, cudaMemcpyHostToDevice, x->st));
  CK(cudaEventRecord(x->ev[1], x->st));

  if (o->variant == 0) {
    if (block > 512) { snprintf(g_err, sizeof(g_err), "E3 block must be <= 512 (shared memory)"); return -1; }
    if (P > 65535) { snprintf(g_err, sizeof(g_err), "E3 supports P <= 65535 per call"); return -1; }
    CK(cudaMemsetAsync(x->out, 0, (size_t)P * TM_NAGG * 8, x->st));
    dim3 grid((unsigned)((n + block - 1) / block), (unsigned)P);
    const size_t smem = (size_t)TM_NAGG * block * sizeof(double);
    if (x_bytes == 4)
      k_basic<int32_t><<<grid, block, smem, x->st>>>(x->cost, x->wlat, x->bad, x->s, x->lam, x->p, (const int32_t*)x->X, n, x->out);
    else
      k_basic<int8_t><<<grid, block, smem, x->st>>>(x->cost, x->wlat, x->bad, x->s, x->lam, x->p, (const int8_t*)x->X, n, x->out);
  } else {
    const int T = o->cand_tile > 0 ? o->cand_tile : 1;
    const int64_t gy = (P + T - 1) / T;
    if (gy > 65535) { snprintf(g_err, sizeof(g_err), "too many candidate tiles per call; batch on the host"); return -1; }
    const int64_t fblocks = (n + block - 1) / block;
    int64_t gx = o->grid_files;
    if (gx <= 0) {  // enough blocks to fill every SM ~8x over, never more than the files need
      gx = (8LL * x->sms + gy - 1) / gy;
      if (gx < 1) gx = 1;
      if (gx > fblocks) gx = fblocks;
    }
    if (ensure((void**)&x->part, &x->capPart, (size_t)P * gx * TM_NAGG * 8)) return -1;
    dim3 grid((unsigned)gx, (unsigned)gy);
    const size_t smem = (size_t)(block / 32) * T * TM_NAGG * sizeof(double);
    const bool soa = o->soa != 0;
    switch (T * 2 + (soa ? 1 : 0)) {
      case 2: launch_opt<1, false>(x, grid, block, smem, P); break;
      case 3: launch_opt<1, true>(x, grid, block, smem, P); break;
      case 4: launch_opt<2, false>(x, grid, block, smem, P); break;
      case 5: launch_opt<2, true>(x, grid, block, smem, P); break;
      case 8: launch_opt<4, false>(x, grid, block, smem, P); break;
      case 9: launch_opt<4, true>(x, grid, block, smem, P); break;
      case 16: launch_opt<8, false>(x, grid, block, smem, P); break;
      case 17: launch_opt<8, true>(x, grid, block, smem, P); break;
      default: snprintf(g_err, sizeof(g_err), "cand_tile must be 1, 2, 4 or 8"); return -1;
    }
    const int64_t m = P * TM_NAGG;
    k_finish<<<(unsigned)((m + 255) / 256), 256, 0, x->st>>>(x->part, (int)gx, P, x->out);
  }
  CK(cudaGetLastError());
  CK(cudaEventRecord(x->ev[2], x->st));
  CK(cudaMemcpyAsync(out_h, x->out, (size_t)P * TM_NAGG * 8, cudaMemcpyDeviceToHost, x->st));
  CK(cudaEventRecord(x->ev[3], x->st));
  CK(cudaStreamSynchronize(x->st));
  auto w1 = std::chrono::high_resolution_clock::now();
  if (tim) {
    float a = 0, b = 0, c = 0;
    cudaEventElapsedTime(&a, x->ev[0], x->ev[1]);
    cudaEventElapsedTime(&b, x->ev[1], x->ev[2]);
    cudaEventElapsedTime(&c, x->ev[2], x->ev[3]);
    tim->h2d_ms = a; tim->kernel_ms = b; tim->d2h_ms = c;
    tim->total_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
  }
  return 0;
}

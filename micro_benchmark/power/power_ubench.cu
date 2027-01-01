// power_ubench.cu: steady-state board power and in-kernel GPC clock while one unit (or a mix of two) is busy.
//
// One persistent kernel per run. N blocks, one per SM (forced with 80 KiB dynamic SMEM); each warp runs one
// "role" (a unit-stress loop) until a %globaltimer deadline, so the run lasts the same wall time whatever the
// clock is. The kernel records its own GPC clock (clock64 / %globaltimer, per block, plus a 1 ms time series
// from block 0) and its own throughput (iterations in the steady window). A host thread samples NVML during
// the run: instant power, the energy counter, SM / memory clocks, temperatures, and the clock-event
// ("perf policy") counters that say which limiter held the clock down.
//
// Build (B6000, sm_120a):
//   nvcc -O3 -std=c++17 -arch=sm_120a power_ubench.cu -o power_ubench -lnvidia-ml -lpthread
// Run:
//   CUDA_VISIBLE_DEVICES=0 ./power_ubench --mode mma_f16 --sms 188 --warps 16 --pattern gauss --ms 3000 \
//       --skip-ms 1000 --out runs.jsonl
// Modes: idle (no kernel), sleep, spin, ffma, sfu, mma_f16, mma_bf16, lds, l2rd, dramrd, dramwr.
// A second role: --mode2 <mode> --warps2 <n> (warps [0, warps) run mode, the next warps2 run mode2).
// Patterns: zero, const, gauss, unif, randbits, sparse:<frac zero>, resample:<q> (operands only; see below).
// Output: one JSON line per run appended to --out (raw samples + a summary); a one-line summary on stderr.

#include <cuda_runtime.h>
#include <nvml.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "wgmma_ops.inc"

#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);   \
      exit(1);                                                                                   \
    }                                                                                            \
  } while (0)

enum Mode : int {
  M_IDLE = 0, M_SLEEP, M_SPIN, M_FFMA, M_SFU, M_MMA_F16, M_MMA_BF16, M_LDS, M_L2RD, M_DRAMRD, M_DRAMWR, M_NONE,
  M_MMA_FP8, M_WGMMA_F16, M_TCGEN05_F16, M_MMA_F16H, M_LDSM, M_L2CP, M_MMA_F16_RW, M_MMA_F16_K, M_MMA_F16H_K,
  M_MMA_BF16_K, M_MMA_FP8_K
};
static const char* kModeNames[] = {"idle", "sleep", "spin", "ffma", "sfu", "mma_f16", "mma_bf16",
                                   "lds", "l2rd", "dramrd", "dramwr", "none", "mma_fp8",
                                   "wgmma_f16", "tcgen05_f16", "mma_f16h", "ldsm", "l2cp", "mma_f16_rw",
                                   "mma_f16_k", "mma_f16h_k", "mma_bf16_k", "mma_fp8_k"};

constexpr int kPoolWords = 32;       // operand words per lane per pool set
constexpr int kMaxSeries = 32768;    // block-0 clock samples
constexpr int kLdsBytes = 64 * 1024;  // LDS working set inside the 80 KiB

struct KParams {
  int mode[2];
  int warps[2];
  unsigned long long dur_ns, skip_ns, sample_ns;
  unsigned throttle_ns;
  const uint32_t* pool;  // [pool_sets][32][kPoolWords]
  int pool_sets;
  uint4* buf;            // memory-mode buffer
  unsigned long long buf_mask;  // (#uint4 in buffer) - 1, power of two
  unsigned long long total_threads;
  uint32_t* sink;
};

struct BlockTel {
  unsigned int smid, pad;
  unsigned long long t0, c0, ts, cs, t1, c1;
};
struct RoleTel {
  unsigned long long iters_total, iters_steady, window_ns_sum, nwarps;
};
struct SeriesPt {
  unsigned long long t, c, it;
};
struct DevTel {
  RoleTel role[2];
  unsigned int nseries, pad;
  SeriesPt series[kMaxSeries];
};

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ unsigned int get_smid() {
  unsigned int s;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  return s;
}

// Loop skeleton shared by every role. The body runs once per iteration; after it, lane 0 reads %globaltimer
// and broadcasts it so that the exit decision is warp-uniform (mma.sync needs a converged warp).
struct LoopCtl {
  unsigned long long t0, t_skip_at, t_end_at, it, it_skip, t_skip, next_sample;
  bool skipped;
  bool rec_block;   // warp 0 lane 0 of each block: block telemetry
  bool rec_series;  // block 0 warp 0 lane 0: clock time series
  unsigned int nser;
};

__device__ __forceinline__ void loop_begin(LoopCtl& L, const KParams& P, BlockTel* bt) {
  unsigned long long t = __shfl_sync(0xffffffffu, gtimer(), 0);
  L.t0 = t;
  L.t_skip_at = t + P.skip_ns;
  L.t_end_at = t + P.dur_ns;
  L.it = 0;
  L.it_skip = 0;
  L.t_skip = t;
  L.skipped = false;
  L.next_sample = t;
  L.nser = 0;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  L.rec_block = (lane == 0 && warp == 0);
  L.rec_series = L.rec_block && blockIdx.x == 0;
  if (L.rec_block) {
    bt[blockIdx.x].smid = get_smid();
    bt[blockIdx.x].t0 = gtimer();
    bt[blockIdx.x].c0 = clock64();
  }
}

// returns true when the loop must stop; t = the time reading shared by every thread that must stop together
__device__ __forceinline__ bool loop_step_at(LoopCtl& L, const KParams& P, BlockTel* bt, DevTel* tel,
                                             unsigned long long t) {
  L.it++;
  if (!L.skipped && t >= L.t_skip_at) {
    L.skipped = true;
    L.it_skip = L.it;
    L.t_skip = t;
    if (L.rec_block) {
      bt[blockIdx.x].ts = gtimer();
      bt[blockIdx.x].cs = clock64();
    }
  }
  if (L.rec_series && t >= L.next_sample && L.nser < kMaxSeries) {
    tel->series[L.nser].t = gtimer();
    tel->series[L.nser].c = clock64();
    tel->series[L.nser].it = L.it;
    L.nser++;
    L.next_sample += P.sample_ns;
  }
  __syncwarp();
  if (t >= L.t_end_at) return true;
  if (P.throttle_ns) __nanosleep(P.throttle_ns);
  return false;
}
__device__ __forceinline__ bool loop_step(LoopCtl& L, const KParams& P, BlockTel* bt, DevTel* tel) {
  return loop_step_at(L, P, bt, tel, __shfl_sync(0xffffffffu, gtimer(), 0));
}

__device__ __forceinline__ void loop_end(LoopCtl& L, const KParams& P, BlockTel* bt, DevTel* tel, int role) {
  const int lane = threadIdx.x & 31;
  unsigned long long t = gtimer();
  if (L.rec_block) {
    bt[blockIdx.x].t1 = t;
    bt[blockIdx.x].c1 = clock64();
  }
  if (L.rec_series) tel->nseries = L.nser;
  if (lane == 0) {
    if (!L.skipped) {  // run shorter than skip: use the whole run
      L.it_skip = 0;
      L.t_skip = L.t0;
    }
    atomicAdd(&tel->role[role].iters_total, L.it);
    atomicAdd(&tel->role[role].iters_steady, L.it - L.it_skip);
    atomicAdd(&tel->role[role].window_ns_sum, t - L.t_skip);
    atomicAdd(&tel->role[role].nwarps, 1ull);
  }
}

__device__ __forceinline__ const uint32_t* lane_pool(const KParams& P) {
  const unsigned long long gwarp = (unsigned long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int set = (int)(gwarp % (unsigned long long)P.pool_sets);
  return P.pool + ((size_t)set * 32 + (threadIdx.x & 31)) * kPoolWords;
}

// ---------------------------------------------------------------- roles
// Events per iteration (per warp) are fixed per role; the host multiplies them out (kEvents below).

__device__ void role_sleep(const KParams& P, BlockTel* bt, DevTel* tel, int r) {
  LoopCtl L;
  loop_begin(L, P, bt);
  while (true) {
    __nanosleep(1000);
    if (loop_step(L, P, bt, tel)) break;
  }
  loop_end(L, P, bt, tel, r);
}

__device__ void role_spin(const KParams& P, BlockTel* bt, DevTel* tel, int r) {
  LoopCtl L;
  loop_begin(L, P, bt);
  while (true) {
    if (loop_step(L, P, bt, tel)) break;
  }
  loop_end(L, P, bt, tel, r);
}

// 512 FFMA per thread per iteration: 8 independent chains; each chain sees 8 operand pairs, then the same
// pairs with b negated, so the accumulators return (up to rounding) to where they started and keep toggling.
__device__ void role_ffma(const KParams& P, BlockTel* bt, DevTel* tel, int r) {
  const uint32_t* w = lane_pool(P);
  float a[8], b[8], acc[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    a[i] = __uint_as_float(w[i]);
    b[i] = __uint_as_float(w[8 + i]);
    acc[i] = __uint_as_float(w[16 + i]);
  }
  LoopCtl L;
  loop_begin(L, P, bt);
  while (true) {
#pragma unroll
    for (int rep = 0; rep < 4; rep++) {
#pragma unroll
      for (int k = 0; k < 8; k++) {
#pragma unroll
        for (int i = 0; i < 8; i++) acc[i] = fmaf(a[(i + k) & 7], b[(i + k) & 7], acc[i]);
      }
#pragma unroll
      for (int k = 0; k < 8; k++) {
#pragma unroll
        for (int i = 0; i < 8; i++) acc[i] = fmaf(a[(i + k) & 7], -b[(i + k) & 7], acc[i]);
      }
    }
    if (loop_step(L, P, bt, tel)) break;
  }
  loop_end(L, P, bt, tel, r);
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) s += acc[i];
  if (__float_as_uint(s) == 0x7fbadbadu) P.sink[0] = 1;
}

// 128 MUFU.EX2 per thread per iteration (8 inputs x 16), inputs nudged every iteration.
__device__ void role_sfu(const KParams& P, BlockTel* bt, DevTel* tel, int r) {
  const uint32_t* w = lane_pool(P);
  float x[8], s[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    x[i] = __uint_as_float(w[i]);
    s[i] = 0.f;
  }
  const float dx = __uint_as_float(w[8]) * 1e-3f;
  LoopCtl L;
  loop_begin(L, P, bt);
  while (true) {
#pragma unroll
    for (int k = 0; k < 16; k++) {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float y;
        asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x[(i + k) & 7]));
        s[i] += y;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) x[i] += dx;
    if (loop_step(L, P, bt, tel)) break;
  }
  loop_end(L, P, bt, tel, r);
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) t += s[i];
  if (__float_as_uint(t) == 0x7fbadbadu) P.sink[0] = 1;
}

// KIND 0: fp16 m16n8k16, 1: bf16 m16n8k16, 2: fp8 e4m3 m16n8k32 (same A / B / C register counts)
template <int KIND>
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  if (KIND == 1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  } else if (KIND == 2) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  } else if (KIND == 3) {  // fp16 accumulation (CUTLASS h16816 kernels): two f16x2 accumulator registers
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(reinterpret_cast<uint32_t&>(d[0])), "+r"(reinterpret_cast<uint32_t&>(d[1]))
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
}

// 64 mma.sync m16n8k16 per warp per iteration (4096 FLOP each). Four operand sets (A_s, B_s) and the same
// sets with B negated (sign bits flipped) so the two accumulators stay bounded; consecutive MMAs in program
// order never reuse an operand pair.
// VAR 0 (bounded, the first calibration): every second MMA uses -B, so each accumulator returns to about zero every
// 8 MMAs and flips sign constantly. VAR 1 (random walk): no negation, accumulators never reset. VAR 2 (K loop): no
// negation, accumulators reset every 256 MMAs, i.e. a GEMM K loop of K = 4096 (fp16) per output tile. A real GEMM
// accumulates like VAR 2; VAR 0 draws about 7% more board power at the same clock and FLOP rate.
template <int KIND, int VAR>
__device__ void role_mma(const KParams& P, BlockTel* bt, DevTel* tel, int r) {
  const uint32_t neg = VAR ? 0u : (KIND == 2 ? 0x80808080u : 0x80008000u);  // sign bits of every element
  const uint32_t* w = lane_pool(P);
  uint32_t A[4][4], B[4][2], NB[4][2];
#pragma unroll
  for (int s = 0; s < 4; s++) {
#pragma unroll
    for (int j = 0; j < 4; j++) A[s][j] = w[s * 4 + j];
#pragma unroll
    for (int j = 0; j < 2; j++) {
      B[s][j] = w[16 + s * 2 + j];
      NB[s][j] = B[s][j] ^ neg;
    }
  }
  float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
  float keep = 0.f;
  int kit = 0;
  LoopCtl L;
  loop_begin(L, P, bt);
  while (true) {
    if (VAR == 2 && ++kit == 8) {  // end of a K loop: keep a dependence on the result, restart from zero
      kit = 0;
      keep += acc0[0] + acc1[3];
#pragma unroll
      for (int j = 0; j < 4; j++) acc0[j] = acc1[j] = 0.f;
    }
#pragma unroll
    for (int rep = 0; rep < 4; rep++) {
#pragma unroll
      for (int s = 0; s < 4; s++) {
        mma16816<KIND>(acc0, A[s], B[s]);
        mma16816<KIND>(acc1, A[(s + 1) & 3], B[(s + 2) & 3]);
      }
#pragma unroll
      for (int s = 0; s < 4; s++) {
        mma16816<KIND>(acc0, A[s], NB[s]);
        mma16816<KIND>(acc1, A[(s + 1) & 3], NB[(s + 2) & 3]);
      }
    }
    if (loop_step(L, P, bt, tel)) break;
  }
  loop_end(L, P, bt, tel, r);
  float t = acc0[0] + acc0[1] + acc0[2] + acc0[3] + acc1[0] + acc1[1] + acc1[2] + acc1[3] + keep;
  if (__float_as_uint(t) == 0x7fbadbadu) P.sink[0] = 1;
}

// ---- native tensor instructions of H200 (wgmma, sm_90a) and B200 (tcgen05, sm_100a). Operands: the SMEM pattern
// buffer (the first 32 KiB of the LDS region, filled from the pattern buffer); A of wgmma from registers.
// Not runnable on B6000 (sm_120); compile-checked only until run on those GPUs.

// wgmma m64n64k16 f32 += f16 * f16, A from registers, B from SMEM (no-swizzle K-major descriptor as in
// ../src/h200/wgmma.cu). Per warpgroup and iteration: 4 operand sets x (+B, -B via imm-scale-b),
// committed one by one, wait_group 0 at the end of the iteration. Needs warps (of this role) in multiples of 4.
__device__ void role_wgmma(const KParams& P, BlockTel* bt, DevTel* tel, int r, uint4* smem) {
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  const uint32_t* w = lane_pool(P);
  uint32_t A[4][4];
#pragma unroll
  for (int s4 = 0; s4 < 4; s4++)
#pragma unroll
    for (int j = 0; j < 4; j++) A[s4][j] = w[s4 * 4 + j];
  const uint64_t base = (uint64_t)__cvta_generic_to_shared(smem);
  uint64_t desc[4];
#pragma unroll
  for (int s4 = 0; s4 < 4; s4++) {
    const uint64_t addr = base + (uint64_t)s4 * 2048;  // four 16 x 64 fp16 B tiles
    desc[s4] = ((addr >> 4) & 0x3fffull) | (uint64_t(64) << 16) | (uint64_t(8) << 32);
  }
  float d[32];
#pragma unroll
  for (int i = 0; i < 32; i++) d[i] = 0.f;
#define WGMMA_RS(SCALE_B, AR, DESC)                                                                               \
  asm volatile(                                                                                                   \
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"                                                                 \
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "                                                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"     \
      "%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, " #SCALE_B ", 0;\n}\n"                                      \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),       \
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),      \
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])                    \
      : "r"(AR[0]), "r"(AR[1]), "r"(AR[2]), "r"(AR[3]), "l"(DESC)                                                   \
      : "memory");                                                                                                \
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  LoopCtl L;
  loop_begin(L, P, bt);
  while (true) {
#pragma unroll
    for (int s4 = 0; s4 < 4; s4++) { WGMMA_RS(1, A[s4], desc[s4]) }
#pragma unroll
    for (int s4 = 0; s4 < 4; s4++) { WGMMA_RS(-1, A[(s4 + 1) & 3], desc[(s4 + 1) & 3]) }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (loop_step(L, P, bt, tel)) break;
  }
#undef WGMMA_RS
  loop_end(L, P, bt, tel, r);
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i++) t += d[i];
  if (__float_as_uint(t) == 0x7fbadbadu) P.sink[0] = 1;
#else
  __trap();
#endif
}

// tcgen05.mma cta_group::1 kind::f16, 128 x 128 x 16, A and B from SMEM (SWIZZLE_128B K-major descriptors over a
// 128 x 64 fp16 tile each, as ../src/b200/tcgen05.cu), accumulator in TMEM (128 columns per warp). Lane 0 of
// each warp issues 8 MMAs per iteration: the 4 K slices of the tiles, then the same with B negated (instruction
// descriptor bit 14). At most 4 warps of this role per block (512 TMEM columns).
__device__ void role_tcgen05(const KParams& P, BlockTel* bt, DevTel* tel, int r, uint4* smem) {
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM100_ALL)
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int rw = warp - (r == 0 ? 0 : P.warps[0]);  // warp index within the role
  // 1024-aligned base for the swizzled tiles inside the 64 KiB region; slots for the TMEM address and mbarrier
  const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t tiles = (s0 + 1023u) & ~1023u;
  const uint32_t slot = tiles + 32768u + 64u * (uint32_t)rw;   // [0, 4): tmem addr; [8, 16): mbarrier
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;" ::"r"(slot));
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  __syncwarp();
  uint32_t tmem;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(tmem) : "r"(slot));
  if (lane == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(slot + 8));
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  // instruction descriptor: F32 accumulate, F16 A / B, K-major, N = 128 (>> 3), M = 128 (>> 4)
  const uint32_t idesc = (1u << 4) | ((128u >> 3) << 17) | ((128u >> 4) << 24);
  const uint32_t idesc_negb = idesc | (1u << 14);
  auto sdesc = [](uint32_t addr) -> uint64_t {  // SWIZZLE_128B, version 1, LBO 1, SBO 8 x 128 B
    return (uint64_t)((addr >> 4) & 0x3fff) | ((uint64_t)1 << 16) | ((uint64_t)((8 * 128) >> 4) << 32) |
           ((uint64_t)1 << 46) | ((uint64_t)2 << 61);
  };
  const uint64_t da = sdesc(tiles), db = sdesc(tiles + 16384u);
  LoopCtl L;
  loop_begin(L, P, bt);
  uint32_t acc = 0;  // first MMA overwrites the accumulator
  while (true) {
    if (lane == 0) {
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const uint64_t a = da + (uint64_t)(2 * (k & 3)), b = db + (uint64_t)(2 * (k & 3));  // +32 B per K slice
        asm volatile(
            "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
            "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(tmem),
            "l"(a), "l"(b), "r"(k < 4 ? idesc : idesc_negb), "r"(acc));
        acc = 1;
      }
    }
    if (loop_step(L, P, bt, tel)) break;
  }
  loop_end(L, P, bt, tel, r);
  if (lane == 0)
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(slot + 8));
  asm volatile(
      "{\n.reg .pred done;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 done, [%0], 0;\n@!done bra WAIT_%=;\n}\n"
      ::"r"(slot + 8));
  __syncwarp();
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;" ::"r"(tmem));
#else
  __trap();
#endif
}

// 16 LDS.128 per thread per iteration over a 64 KiB SMEM buffer (8 KiB per warp-instruction round).
__device__ void role_lds(const KParams& P, BlockTel* bt, DevTel* tel, int r, uint4* smem) {
  const unsigned nvec = kLdsBytes / 16;
  unsigned off = threadIdx.x;
  const unsigned stride = blockDim.x;
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(smem);
  uint32_t x = 0;
  LoopCtl L;
  loop_begin(L, P, bt);
  while (true) {
#pragma unroll
    for (int u = 0; u < 16; u++) {
      uint32_t v0, v1, v2, v3;
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                   : "r"(base + ((off + u * stride) & (nvec - 1)) * 16));
      x ^= v0 ^ v1 ^ v2 ^ v3;
    }
    off = (off + 16 * stride) & (nvec - 1);
    if (loop_step(L, P, bt, tel)) break;
  }
  loop_end(L, P, bt, tel, r);
  if (x == 0x7fbadbadu) P.sink[0] = 1;
}

// 8 ldmatrix.x4 per warp per iteration (the GEMM operand path from SMEM): every lane supplies one 16 B row address,
// 32 consecutive rows = 512 B per instruction (bank-conflict free), walking the 64 KiB region.
__device__ void role_ldsm(const KParams& P, BlockTel* bt, DevTel* tel, int r, uint4* smem) {
  const unsigned nvec = kLdsBytes / 16;
  unsigned off = threadIdx.x;
  const unsigned stride = blockDim.x;
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(smem);
  uint32_t x = 0;
  LoopCtl L;
  loop_begin(L, P, bt);
  while (true) {
#pragma unroll
    for (int u = 0; u < 8; u++) {
      uint32_t v0, v1, v2, v3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                   : "r"(base + ((off + u * stride) & (nvec - 1)) * 16));
      x ^= v0 ^ v1 ^ v2 ^ v3;
    }
    off = (off + 8 * stride) & (nvec - 1);
    if (loop_step(L, P, bt, tel)) break;
  }
  loop_end(L, P, bt, tel, r);
  if (x == 0x7fbadbadu) P.sink[0] = 1;
}

// L2 -> SMEM fills with cp.async.cg (LDGSTS, the GEMM operand path from global memory): 8 x 16 B per thread per
// iteration from the L2-resident buffer (grid-strided like role_ldg) into a 4 KiB slot per warp, then wait.
__device__ void role_l2cp(const KParams& P, BlockTel* bt, DevTel* tel, int r, uint4* smem) {
  const unsigned long long gtid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned long long stride = P.total_threads;
  unsigned long long off = gtid;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem) + (((warp & 15) * 256 + lane) * 16);
  LoopCtl L;
  loop_begin(L, P, bt);
  while (true) {
#pragma unroll
    for (int u = 0; u < 8; u++) {
      const uint4* src = P.buf + ((off + u * stride) & P.buf_mask);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + u * 512), "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    off = (off + 8 * stride) & P.buf_mask;
    if (loop_step(L, P, bt, tel)) break;
  }
  loop_end(L, P, bt, tel, r);
}

// 8 independent LDG.128 (.cg: L2 only) per thread per iteration, grid-strided over the buffer.
// With a buffer that fits in L2 this is the L2 role, with a large one the DRAM role.
__device__ void role_ldg(const KParams& P, BlockTel* bt, DevTel* tel, int r) {
  const unsigned long long gtid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned long long stride = P.total_threads;
  unsigned long long off = gtid;
  uint32_t x = 0;
  LoopCtl L;
  loop_begin(L, P, bt);
  while (true) {
    uint32_t v[8][4];
#pragma unroll
    for (int u = 0; u < 8; u++) {
      const uint4* p = P.buf + ((off + u * stride) & P.buf_mask);
      asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v[u][0]), "=r"(v[u][1]), "=r"(v[u][2]), "=r"(v[u][3])
                   : "l"(p));
    }
#pragma unroll
    for (int u = 0; u < 8; u++) x ^= v[u][0] ^ v[u][1] ^ v[u][2] ^ v[u][3];
    off = (off + 8 * stride) & P.buf_mask;
    if (loop_step(L, P, bt, tel)) break;
  }
  loop_end(L, P, bt, tel, r);
  if (x == 0x7fbadbadu) P.sink[0] = 1;
}

// DRAM read stream: every warp walks its own contiguous slice of the buffer, 8 x 512 B per iteration. (The
// grid-strided walk of role_ldg over a 4 GiB buffer is served ~79% from L2 on B6000 per ncu lts / dram counters. This one is checked the same way.)
__device__ void role_ldg_seq(const KParams& P, BlockTel* bt, DevTel* tel, int r) {
  const unsigned long long gtid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned long long nwarps = P.total_threads >> 5, warp_g = gtid >> 5, lane = gtid & 31;
  const unsigned long long slice = ((P.buf_mask + 1) / nwarps) & ~255ull;  // uint4 per warp, multiple of 256
  const unsigned long long base = warp_g * slice;
  unsigned long long pos = 0;
  uint32_t x = 0;
  LoopCtl L;
  loop_begin(L, P, bt);
  while (true) {
    uint32_t v[8][4];
#pragma unroll
    for (int u = 0; u < 8; u++) {
      const uint4* p = P.buf + base + pos + u * 32 + lane;
      asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v[u][0]), "=r"(v[u][1]), "=r"(v[u][2]), "=r"(v[u][3])
                   : "l"(p));
    }
#pragma unroll
    for (int u = 0; u < 8; u++) x ^= v[u][0] ^ v[u][1] ^ v[u][2] ^ v[u][3];
    pos += 256;
    if (pos >= slice) pos = 0;
    if (loop_step(L, P, bt, tel)) break;
  }
  loop_end(L, P, bt, tel, r);
  if (x == 0x7fbadbadu) P.sink[0] = 1;
}

// 8 STG.128 (.cs, streaming) per thread per iteration of four pattern vectors held in registers.
__device__ void role_stg(const KParams& P, BlockTel* bt, DevTel* tel, int r) {
  const uint32_t* w = lane_pool(P);
  uint32_t v[4][4];
#pragma unroll
  for (int k = 0; k < 4; k++)
#pragma unroll
    for (int j = 0; j < 4; j++) v[k][j] = w[k * 4 + j];
  const unsigned long long gtid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned long long stride = P.total_threads;
  unsigned long long off = gtid;
  LoopCtl L;
  loop_begin(L, P, bt);
  while (true) {
#pragma unroll
    for (int u = 0; u < 8; u++) {
      uint4* p = P.buf + ((off + u * stride) & P.buf_mask);
      asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v[u & 3][0]), "r"(v[u & 3][1]),
                   "r"(v[u & 3][2]), "r"(v[u & 3][3])
                   : "memory");
    }
    off = (off + 8 * stride) & P.buf_mask;
    if (loop_step(L, P, bt, tel)) break;
  }
  loop_end(L, P, bt, tel, r);
}

// H200: own kernel for the wgmma role. stress_kernel cannot hold it: launch_bounds(1024) leaves 64
// registers per thread, and role_wgmma lets each warp of a warpgroup choose its own exit time, so the warpgroup can
// diverge (illegal instruction on H200). Op, descriptors and slice layout as in power_bench_h200.cu
// (k_wgmma<K_WGMMA_F16>): m64n256k16 f16, A and B from SMEM, 8 slices of 12 KiB, accumulators restart every 64.
// Role 0 = wgmma with 4 or 8 warps; the optional role 1 (l2rd / dramrd) has at most 12 - warps warps.
constexpr int kWgSlice = 12288, kWgSlices = 8;
__device__ __forceinline__ uint64_t wg_desc(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
}
__global__ void __launch_bounds__(384, 1) wgmma_kernel(KParams P, BlockTel* bt, DevTel* tel) {
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint4 smem[];
  __shared__ volatile unsigned long long wg_t[2];
  const int nw = kWgSlice * kWgSlices / 16;
  for (int i = threadIdx.x; i < nw; i += blockDim.x) smem[i] = P.buf[((unsigned long long)blockIdx.x * 3073 + i) & P.buf_mask];
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  const int warp = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
  if (warp < P.warps[0]) {
    const int wg = warp >> 2;
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(smem);
    float d[128];
#pragma unroll
    for (int i = 0; i < 128; i++) d[i] = 0.f;
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    LoopCtl L;
    loop_begin(L, P, bt);
    // the deadlines must be the same for the whole warpgroup too, else its warps leave the loop in different iterations
    if ((threadIdx.x & 127) == 0) wg_t[wg] = gtimer();
    asm volatile("bar.sync %0, 128;" ::"r"(wg + 1) : "memory");
    L.t0 = L.t_skip = L.next_sample = wg_t[wg];
    L.t_skip_at = L.t0 + P.skip_ns;
    L.t_end_at = L.t0 + P.dur_ns;
    asm volatile("bar.sync %0, 128;" ::"r"(wg + 1) : "memory");
    while (true) {  // 16 wgmmas per iteration, at most 8 in flight per warpgroup
#pragma unroll
      for (int g = 0; g < 4; g++) {
        const int sd = g ? 1 : (int)((L.it & 3) != 0);
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint32_t sl = base + (uint32_t)((g * 4 + k) & (kWgSlices - 1)) * kWgSlice;
          wgmma_m64n256k16_f16_ss(d, wg_desc(sl + wg * 2048), wg_desc(sl + 4096), k ? 1 : sd);
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      }
      if (P.throttle_ns) asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      // one time reading for the whole warpgroup: its four warps must leave the loop in the same iteration
      if ((threadIdx.x & 127) == 0) wg_t[wg] = gtimer();
      asm volatile("bar.sync %0, 128;" ::"r"(wg + 1) : "memory");
      const unsigned long long t = wg_t[wg];
      asm volatile("bar.sync %0, 128;" ::"r"(wg + 1) : "memory");
      if (loop_step_at(L, P, bt, tel, t)) break;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    loop_end(L, P, bt, tel, 0);
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 128; i++) t += d[i];
    if (__float_as_uint(t) == 0x7fbadbadu) P.sink[0] = 1;
  } else if (P.mode[1] == M_L2RD) {
    role_ldg(P, bt, tel, 1);
  } else if (P.mode[1] == M_DRAMRD) {
    role_ldg_seq(P, bt, tel, 1);
  }
#else
  __trap();  // nvcc 13.2 -arch=sm_90a also embeds a plain compute_90 PTX image
#endif
}

// up to 32 warps per block: at most 64 registers per thread
__global__ void __launch_bounds__(1024, 1) stress_kernel(KParams P, BlockTel* bt, DevTel* tel) {
  extern __shared__ uint4 smem[];
  const int warp = threadIdx.x >> 5;
  const int role = warp < P.warps[0] ? 0 : 1;
  const int mode = P.mode[role];
  const bool smem_ops = P.mode[0] == M_LDS || P.mode[1] == M_LDS || P.mode[0] == M_LDSM || P.mode[1] == M_LDSM ||
                        P.mode[0] == M_WGMMA_F16 ||
                        P.mode[1] == M_WGMMA_F16 || P.mode[0] == M_TCGEN05_F16 || P.mode[1] == M_TCGEN05_F16;
  if (smem_ops) {  // fill the LDS / tensor-operand region from the pattern buffer
    for (unsigned i = threadIdx.x; i < kLdsBytes / 16; i += blockDim.x) smem[i] = P.buf[i & P.buf_mask];
    __syncthreads();
  }
  switch (mode) {
    case M_SLEEP: role_sleep(P, bt, tel, role); break;
    case M_SPIN: role_spin(P, bt, tel, role); break;
    case M_FFMA: role_ffma(P, bt, tel, role); break;
    case M_SFU: role_sfu(P, bt, tel, role); break;
    case M_MMA_F16: role_mma<0, 0>(P, bt, tel, role); break;
    case M_MMA_BF16: role_mma<1, 0>(P, bt, tel, role); break;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890      // no fp8 mma on the A100
    case M_MMA_FP8: role_mma<2, 0>(P, bt, tel, role); break;
#endif
    case M_MMA_F16H: role_mma<3, 0>(P, bt, tel, role); break;
    case M_MMA_F16_RW: role_mma<0, 1>(P, bt, tel, role); break;
    case M_MMA_F16_K: role_mma<0, 2>(P, bt, tel, role); break;
    case M_MMA_BF16_K: role_mma<1, 2>(P, bt, tel, role); break;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
    case M_MMA_FP8_K: role_mma<2, 2>(P, bt, tel, role); break;
#endif
    case M_MMA_F16H_K: role_mma<3, 2>(P, bt, tel, role); break;
    case M_WGMMA_F16: role_wgmma(P, bt, tel, role, smem); break;
    case M_TCGEN05_F16: role_tcgen05(P, bt, tel, role, smem); break;
    case M_LDS: role_lds(P, bt, tel, role, smem); break;
    case M_LDSM: role_ldsm(P, bt, tel, role, smem); break;
    case M_L2CP: role_l2cp(P, bt, tel, role, smem); break;
    case M_L2RD: role_ldg(P, bt, tel, role); break;
    case M_DRAMRD: role_ldg_seq(P, bt, tel, role); break;
    case M_DRAMWR: role_stg(P, bt, tel, role); break;
    default: break;
  }
}

// ---------------------------------------------------------------- data patterns
// Values are generated on the host for the operand pool and on the device (hash) for big buffers.

__host__ __device__ inline uint32_t hash32(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return (uint32_t)x;
}
__host__ __device__ inline float u01(uint32_t h) { return ((h >> 8) + 0.5f) * (1.0f / 16777216.0f); }
__host__ __device__ inline float gauss_from(uint64_t key) {
  float u1 = u01(hash32(key * 2 + 1)), u2 = u01(hash32(key * 2 + 2));
  return sqrtf(-2.f * logf(u1)) * cosf(6.2831853f * u2);
}
__host__ __device__ inline uint16_t f2h_bits(float f) {  // round-to-nearest fp32 -> fp16 bits (no NaN input)
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int exp = (int)((x >> 23) & 0xff) - 127 + 15;
  uint32_t mant = x & 0x7fffffu;
  if (exp >= 31) return (uint16_t)(sign | 0x7bffu);  // clamp to max finite
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    mant |= 0x800000u;
    uint32_t shift = (uint32_t)(14 - exp);
    uint32_t h = mant >> shift;
    if ((mant >> (shift - 1)) & 1u) h++;
    return (uint16_t)(sign | h);
  }
  uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
  if (mant & 0x1000u) h++;
  return (uint16_t)h;
}
__host__ __device__ inline uint16_t f2bf_bits(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  x += 0x7fffu + ((x >> 16) & 1u);
  return (uint16_t)(x >> 16);
}

enum Pat : int { P_ZERO = 0, P_CONST, P_GAUSS, P_UNIF, P_RANDBITS, P_SPARSE, P_RESAMPLE, P_SMALLINT };
struct PatSpec {
  int kind = P_GAUSS;
  float arg = 0.f;
  std::string name = "gauss";
};

// one 16-bit element (fp16 or bf16) of a pattern, fresh draw from key
__host__ __device__ inline uint16_t elem16(int kind, float arg, bool bf16, uint64_t key) {
  float v;
  switch (kind) {
    case P_ZERO: return 0;
    case P_CONST: return bf16 ? 0x3F80u : 0x3C00u;
    case P_SMALLINT: v = (float)(int)((2.f * u01(hash32(key)) - 1.f) * (arg + 1.f)); break;   // CUTLASS default fill: trunc(uniform(-4, 4))
    case P_UNIF: v = 2.f * u01(hash32(key)) - 1.f; break;
    case P_RANDBITS: {
      uint32_t h = hash32(key);
      uint16_t b = (uint16_t)h;
      if (bf16) {
        if (((b >> 7) & 0xff) == 0xff) b ^= 0x4000u;  // no inf/nan
      } else {
        if (((b >> 10) & 0x1f) == 0x1f) b ^= 0x4000u;
      }
      return b;
    }
    case P_SPARSE:
      if (u01(hash32(key ^ 0x5bd1e995ull)) < arg) return 0;
      v = gauss_from(key);
      break;
    default: v = gauss_from(key); break;  // gauss, resample (fresh draws)
  }
  return bf16 ? f2bf_bits(v) : f2h_bits(v);
}

// one fp8 e4m3 element (bias 7, max 448, no inf; 0x7f / 0xff are NaN)
__host__ __device__ inline uint8_t f2e4m3_bits(float f) {
  uint8_t sign = f < 0 ? 0x80 : 0;
  float a = fabsf(f);
  if (a >= 448.f) return sign | 0x7e;
  if (a < 0.0009765625f) return sign;  // below half of the smallest subnormal 2^-9
  int e;
  float m = frexpf(a, &e);              // a = m * 2^e, m in [0.5, 1)
  int exp = e - 1 + 7;                  // biased exponent of 1.xxx form
  if (exp <= 0) {                       // subnormal: value = mant * 2^-9
    int mant = (int)lrintf(a * 512.f);
    if (mant >= 8) return sign | 0x08;
    return sign | (uint8_t)mant;
  }
  int mant = (int)lrintf((m * 2.f - 1.f) * 8.f);
  if (mant == 8) { mant = 0; exp++; }
  if (exp > 15 || (exp == 15 && mant == 7)) return sign | 0x7e;
  return sign | (uint8_t)(exp << 3) | (uint8_t)mant;
}
__host__ __device__ inline uint8_t elem8(int kind, float arg, uint64_t key) {
  switch (kind) {
    case P_ZERO: return 0;
    case P_CONST: return 0x38;  // 1.0
    case P_UNIF: return f2e4m3_bits(2.f * u01(hash32(key)) - 1.f);
    case P_RANDBITS: {
      uint8_t b = (uint8_t)hash32(key);
      if ((b & 0x7f) == 0x7f) b ^= 0x01;
      return b;
    }
    case P_SPARSE:
      if (u01(hash32(key ^ 0x5bd1e995ull)) < arg) return 0;
      return f2e4m3_bits(gauss_from(key));
    default: return f2e4m3_bits(gauss_from(key));
  }
}

// fp32 element for ffma / sfu operands
inline float elem32(int kind, float arg, uint64_t key, bool sfu) {
  switch (kind) {
    case P_ZERO: return 0.f;
    case P_CONST: return 1.f;
    case P_UNIF: return 2.f * u01(hash32(key)) - 1.f;
    case P_RANDBITS: {  // random sign and mantissa, exponent within 2^-16..2^15 (ffma) / -8..7 (sfu)
      uint32_t h = hash32(key), h2 = hash32(key + 77);
      int span = sfu ? 16 : 32, lo = sfu ? 119 : 111;
      uint32_t e = (uint32_t)(lo + (int)(h2 % (uint32_t)span));
      uint32_t bits = (h & 0x807fffffu) | (e << 23);
      float f;
      memcpy(&f, &bits, 4);
      return f;
    }
    case P_SPARSE:
      if (u01(hash32(key ^ 0x5bd1e995ull)) < arg) return 0.f;
      return gauss_from(key);
    default: return gauss_from(key);
  }
}

__global__ void gt_kernel(unsigned long long* out) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  out[0] = t;
}

__global__ void fill_kernel(uint4* buf, unsigned long long n, int kind, float arg, uint64_t seed) {
  for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (unsigned long long)gridDim.x * blockDim.x) {
    uint32_t w[4];
    for (int j = 0; j < 4; j++) {
      uint64_t key = seed ^ ((i * 4 + j) * 0x9E3779B97F4A7C15ull);
      if (kind == P_RANDBITS) {
        w[j] = hash32(key);
      } else {
        uint32_t lo = elem16(kind, arg, false, key), hi = elem16(kind, arg, false, key ^ 0xabcdefull);
        w[j] = lo | (hi << 16);
      }
    }
    buf[i] = make_uint4(w[0], w[1], w[2], w[3]);
  }
}

// ---------------------------------------------------------------- host side

struct Args {
  std::string mode = "mma_f16", mode2 = "none";
  int sms = -1, warps = 16, warps2 = 0;
  PatSpec pat;
  double ms = 3000, skip_ms = 1000, pre_ms = 500, post_ms = 300;
  unsigned throttle_ns = 0;
  double ws_mib = -1;
  int sample_us = 2000;
  bool series = true;
  bool keep_series = false;   // record the 1 ms clock series of every burst, not only of the last one
  double gap_jitter_ms = 0;   // extra gap, uniform in [0, this), drawn per burst
  std::string out = "", tag = "";
  uint64_t seed = 12345;
  int bursts = 1;            // repeat the kernel, --gap-ms idle in between
  double gap_ms = 0;
};

static int mode_from(const std::string& s) {
  for (int i = 0; i < (int)(sizeof(kModeNames) / sizeof(kModeNames[0])); i++)
    if (s == kModeNames[i]) return i;
  fprintf(stderr, "unknown mode %s\n", s.c_str());
  exit(1);
}
static PatSpec pat_from(const std::string& s) {
  PatSpec p;
  p.name = s;
  auto colon = s.find(':');
  std::string k = s.substr(0, colon);
  float arg = colon == std::string::npos ? -1.f : (float)atof(s.c_str() + colon + 1);
  if (k == "zero") p.kind = P_ZERO;
  else if (k == "const") p.kind = P_CONST;
  else if (k == "gauss") p.kind = P_GAUSS;
  else if (k == "smallint") { p.kind = P_SMALLINT; p.arg = arg < 0 ? 3.f : arg; }
  else if (k == "unif") p.kind = P_UNIF;
  else if (k == "randbits") p.kind = P_RANDBITS;
  else if (k == "sparse") { p.kind = P_SPARSE; p.arg = arg < 0 ? 0.5f : arg; }
  else if (k == "resample") { p.kind = P_RESAMPLE; p.arg = arg < 0 ? 1.f : arg; }
  else { fprintf(stderr, "unknown pattern %s\n", s.c_str()); exit(1); }
  return p;
}

static Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    std::string k = argv[i];
    auto nx = [&]() -> std::string {
      if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(1); }
      return argv[++i];
    };
    if (k == "--mode") a.mode = nx();
    else if (k == "--mode2") a.mode2 = nx();
    else if (k == "--sms") a.sms = atoi(nx().c_str());
    else if (k == "--warps") a.warps = atoi(nx().c_str());
    else if (k == "--warps2") a.warps2 = atoi(nx().c_str());
    else if (k == "--pattern") a.pat = pat_from(nx());
    else if (k == "--ms") a.ms = atof(nx().c_str());
    else if (k == "--skip-ms") a.skip_ms = atof(nx().c_str());
    else if (k == "--pre-ms") a.pre_ms = atof(nx().c_str());
    else if (k == "--post-ms") a.post_ms = atof(nx().c_str());
    else if (k == "--throttle-ns") a.throttle_ns = (unsigned)atoi(nx().c_str());
    else if (k == "--ws-mib") a.ws_mib = atof(nx().c_str());
    else if (k == "--sample-us") a.sample_us = atoi(nx().c_str());
    else if (k == "--bursts") a.bursts = atoi(nx().c_str());
    else if (k == "--gap-ms") a.gap_ms = atof(nx().c_str());
    else if (k == "--no-series") a.series = false;
    else if (k == "--keep-series") a.keep_series = true;
    else if (k == "--gap-jitter-ms") a.gap_jitter_ms = atof(nx().c_str());
    else if (k == "--out") a.out = nx();
    else if (k == "--tag") a.tag = nx();
    else if (k == "--seed") a.seed = strtoull(nx().c_str(), nullptr, 10);
    else { fprintf(stderr, "unknown arg %s\n", k.c_str()); exit(1); }
  }
  return a;
}

// events per warp-iteration and their unit, per mode
struct EvInfo { double per_warp_iter; const char* unit; };
static EvInfo ev_info(int m) {
  switch (m) {
    case M_FFMA: return {32.0 * 512 * 2, "flop"};        // 512 FFMA per thread
    case M_SFU: return {32.0 * 128, "op"};               // 128 EX2 per thread
    case M_MMA_F16:
    case M_MMA_F16_RW:
    case M_MMA_F16_K:
    case M_MMA_F16H_K:
    case M_MMA_BF16_K:
    case M_MMA_F16H:
    case M_MMA_BF16: return {64.0 * 4096, "flop"};       // 64 m16n8k16 per warp
    case M_MMA_FP8:
    case M_MMA_FP8_K: return {64.0 * 8192, "flop"};      // 64 m16n8k32 per warp
    case M_WGMMA_F16: return {16.0 * 524288 / 4, "flop"};  // 16 m64n256k16 per warpgroup = per 4 warps
    case M_TCGEN05_F16: return {8.0 * 524288, "flop"};    // 8 128x128x16 per issuing warp
    case M_LDS: return {32.0 * 16 * 16, "byte"};         // 16 LDS.128 per thread
    case M_L2RD:
    case M_DRAMRD:
    case M_DRAMWR: return {32.0 * 8 * 16, "byte"};       // 8 x 16 B per thread
    case M_LDSM: return {8.0 * 512, "byte"};             // 8 ldmatrix.x4 per warp
    case M_L2CP: return {32.0 * 8 * 16, "byte"};         // 8 x 16 B cp.async per thread
    default: return {0.0, "iter"};
  }
}

// NVML sampling
static const unsigned kFieldIds[] = {
    NVML_FI_DEV_POWER_INSTANT, NVML_FI_DEV_POWER_AVERAGE, NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION,
    NVML_FI_DEV_MEMORY_TEMP,
    NVML_FI_DEV_PERF_POLICY_POWER, NVML_FI_DEV_PERF_POLICY_THERMAL, NVML_FI_DEV_PERF_POLICY_SYNC_BOOST,
    NVML_FI_DEV_PERF_POLICY_BOARD_LIMIT, NVML_FI_DEV_PERF_POLICY_LOW_UTILIZATION,
    NVML_FI_DEV_PERF_POLICY_RELIABILITY, NVML_FI_DEV_PERF_POLICY_TOTAL_APP_CLOCKS,
    NVML_FI_DEV_PERF_POLICY_TOTAL_BASE_CLOCKS, NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN,
    NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN, NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN,
    NVML_FI_DEV_POWER_SYNC_BALANCING_FREQ, NVML_FI_DEV_POWER_SYNC_BALANCING_AF, NVML_FI_DEV_EDPP_MULTIPLIER};
static const char* kFieldNames[] = {
    "p_inst_mw", "p_avg_mw", "energy_mj", "t_mem_c", "pol_power_ns", "pol_thermal_ns", "pol_syncboost_ns",
    "pol_boardlimit_ns", "pol_lowutil_ns", "pol_reliability_ns", "pol_appclk_ns", "pol_baseclk_ns",
    "swtherm_ns", "hwtherm_ns", "hwbrake_ns", "sync_freq", "sync_af", "edpp_pct"};
constexpr int kNF = sizeof(kFieldIds) / sizeof(kFieldIds[0]);

struct Sample {
  double t_ms;  // host time since program start
  double f[kNF];
  double sm_mhz, mem_mhz, gr_mhz, t_gpu_c;
  unsigned long long reasons;
  int pstate;
};

static double field_val(const nvmlFieldValue_t& v) {
  if (v.nvmlReturn != NVML_SUCCESS) return NAN;
  switch (v.valueType) {
    case NVML_VALUE_TYPE_DOUBLE: return v.value.dVal;
    case NVML_VALUE_TYPE_UNSIGNED_INT: return (double)v.value.uiVal;
    case NVML_VALUE_TYPE_UNSIGNED_LONG: return (double)v.value.ulVal;
    case NVML_VALUE_TYPE_UNSIGNED_LONG_LONG: return (double)v.value.ullVal;
    case NVML_VALUE_TYPE_SIGNED_LONG_LONG: return (double)v.value.sllVal;
    case NVML_VALUE_TYPE_SIGNED_INT: return (double)v.value.siVal;
    default: return NAN;
  }
}

using Clock = std::chrono::steady_clock;
static Clock::time_point g_t0;
static long long g_rt0_ns;  // CLOCK_REALTIME at g_t0
static long long rt_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch())
      .count();
}
static double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now() - g_t0).count(); }

static void sampler(nvmlDevice_t dev, int period_us, std::atomic<bool>* stop, std::vector<Sample>* out) {
  nvmlFieldValue_t fv[kNF];
  auto next = Clock::now();
  while (!stop->load()) {
    Sample s;
    s.t_ms = now_ms();
    for (int i = 0; i < kNF; i++) {
      memset(&fv[i], 0, sizeof(fv[i]));
      fv[i].fieldId = kFieldIds[i];
    }
    nvmlDeviceGetFieldValues(dev, kNF, fv);
    for (int i = 0; i < kNF; i++) s.f[i] = field_val(fv[i]);
    unsigned int c = 0;
    s.sm_mhz = nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &c) == NVML_SUCCESS ? c : NAN;
    s.mem_mhz = nvmlDeviceGetClockInfo(dev, NVML_CLOCK_MEM, &c) == NVML_SUCCESS ? c : NAN;
    s.gr_mhz = nvmlDeviceGetClockInfo(dev, NVML_CLOCK_GRAPHICS, &c) == NVML_SUCCESS ? c : NAN;
    nvmlTemperature_t tt;
    memset(&tt, 0, sizeof(tt));
    tt.version = nvmlTemperature_v1;
    tt.sensorType = NVML_TEMPERATURE_GPU;
    s.t_gpu_c = nvmlDeviceGetTemperatureV(dev, &tt) == NVML_SUCCESS ? tt.temperature : NAN;
    unsigned long long rs = 0;
    s.reasons = nvmlDeviceGetCurrentClocksEventReasons(dev, &rs) == NVML_SUCCESS ? rs : ~0ull;
    nvmlPstates_t ps;
    s.pstate = nvmlDeviceGetPerformanceState(dev, &ps) == NVML_SUCCESS ? (int)ps : -1;
    out->push_back(s);
    next += std::chrono::microseconds(period_us);
    std::this_thread::sleep_until(next);
  }
}

static void jnum(FILE* f, double v) {
  if (std::isfinite(v)) fprintf(f, "%.6g", v);
  else fprintf(f, "null");
}

int main(int argc, char** argv) {
  g_t0 = Clock::now();
  g_rt0_ns = rt_ns();
  Args A = parse(argc, argv);
  const int m0 = mode_from(A.mode), m1 = A.warps2 > 0 ? mode_from(A.mode2) : M_NONE;

  CK(cudaSetDevice(0));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  char pci[64];
  CK(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0));
  if (nvmlInit_v2() != NVML_SUCCESS) { fprintf(stderr, "nvmlInit failed\n"); return 1; }
  nvmlDevice_t dev;
  if (nvmlDeviceGetHandleByPciBusId_v2(pci, &dev) != NVML_SUCCESS) { fprintf(stderr, "nvml handle failed\n"); return 1; }
  char uuid[96] = {0};
  nvmlDeviceGetUUID(dev, uuid, sizeof(uuid));
  unsigned int plimit = 0, maxsm = 0, maxmem = 0;
  nvmlDeviceGetEnforcedPowerLimit(dev, &plimit);
  nvmlDeviceGetMaxClockInfo(dev, NVML_CLOCK_SM, &maxsm);
  nvmlDeviceGetMaxClockInfo(dev, NVML_CLOCK_MEM, &maxmem);

  const int nsm = prop.multiProcessorCount;
  const int sms = A.sms < 0 ? nsm : std::min(A.sms, nsm);
  const int warps_total = A.warps + A.warps2;
  if (warps_total < 1 || warps_total > 32) { fprintf(stderr, "warps must be 1..32\n"); return 1; }

  // operand pool: one shared set for patterns without per-warp randomness, 256 sets otherwise
  const bool shared_pool = A.pat.kind == P_ZERO || A.pat.kind == P_CONST || A.pat.kind == P_RESAMPLE;
  const int pool_sets = shared_pool ? 1 : 256;
  std::vector<uint32_t> pool((size_t)pool_sets * 32 * kPoolWords, 0);
  double toggle_frac = NAN;  // mean fraction of operand bits flipping between consecutive MMA operands
  {
    const int ops_mode = (m0 == M_FFMA || m0 == M_SFU || m0 == M_MMA_F16 || m0 == M_MMA_F16H || m0 == M_MMA_F16_RW ||
                          m0 == M_MMA_F16_K || m0 == M_MMA_F16H_K || m0 == M_MMA_BF16_K || m0 == M_MMA_FP8_K ||
                          m0 == M_MMA_BF16 || m0 == M_MMA_FP8 ||
                          m0 == M_DRAMWR) ? m0 : m1;
    const bool bf16 = ops_mode == M_MMA_BF16 || ops_mode == M_MMA_BF16_K,
               fp8 = ops_mode == M_MMA_FP8 || ops_mode == M_MMA_FP8_K;
    for (int s = 0; s < pool_sets; s++)
      for (int l = 0; l < 32; l++) {
        uint32_t* w = &pool[((size_t)s * 32 + l) * kPoolWords];
        uint64_t base = A.seed * 1000003ull + ((uint64_t)s * 32 + l) * 4096;
        if (ops_mode == M_FFMA || ops_mode == M_SFU) {
          for (int i = 0; i < kPoolWords; i++) {
            float v = elem32(A.pat.kind, A.pat.arg, base + i, ops_mode == M_SFU);
            if (i >= 16 && i < 24) v = A.pat.kind == P_ZERO ? 0.f : 0.5f * v;  // ffma accumulator start
            memcpy(&w[i], &v, 4);
          }
        } else {
          // 16-bit operand words. For resample:q the four A sets (and four B sets) form a chain in which each
          // element is redrawn with probability q, otherwise copied from the previous set.
          auto h = [&](int word, int half, int set_chain_pos) -> uint16_t {
            const uint64_t key = base + (uint64_t)(word * 2 + half) * 131 + set_chain_pos;
            if (fp8)  // two e4m3 elements per 16-bit half
              return (uint16_t)(elem8(A.pat.kind, A.pat.arg, key) | (elem8(A.pat.kind, A.pat.arg, key ^ 0x5555ull) << 8));
            return elem16(A.pat.kind, A.pat.arg, bf16, key);
          };
          for (int grp = 0; grp < 2; grp++) {  // grp 0: A words (4 sets x 4), grp 1: B words (4 sets x 2)
            const int per = grp == 0 ? 4 : 2, off = grp == 0 ? 0 : 16;
            for (int j = 0; j < per; j++)
              for (int half = 0; half < 2; half++) {
                uint16_t prev = h(off + j, half, 0);
                for (int s4 = 0; s4 < 4; s4++) {
                  uint16_t cur = prev;
                  if (s4 > 0) {
                    if (A.pat.kind == P_RESAMPLE) {
                      if (u01(hash32(base * 7 + (uint64_t)(off + j) * 97 + half * 13 + s4)) < A.pat.arg)
                        cur = h(off + j, half, 1000 + s4);
                    } else {
                      cur = h(off + s4 * per + j, half, 0);
                    }
                  }
                  uint32_t& word = w[off + s4 * per + j];
                  word = (word & (half ? 0x0000ffffu : 0xffff0000u)) | ((uint32_t)cur << (half ? 16 : 0));
                  prev = cur;
                }
              }
          }
        }
      }
    if (ops_mode == M_MMA_F16 || ops_mode == M_MMA_F16H || ops_mode == M_MMA_F16_RW || ops_mode == M_MMA_BF16 ||
        ops_mode == M_MMA_FP8 || ops_mode == M_MMA_F16_K || ops_mode == M_MMA_F16H_K || ops_mode == M_MMA_BF16_K ||
        ops_mode == M_MMA_FP8_K) {
      const uint32_t negm = fp8 ? 0x80808080u : 0x80008000u;
      // program order of one role_mma iteration: for s: (A_s,B_s),(A_s+1,B_s+2); then the same with -B.
      // Fraction of operand bits that flip between consecutive MMAs of one warp (cyclic), averaged over lanes.
      int seq[16][3];
      for (int k = 0; k < 16; k++) {
        int s = (k >> 1) & 3, neg = k >= 8, second = k & 1;
        seq[k][0] = second ? (s + 1) & 3 : s;
        seq[k][1] = second ? (s + 2) & 3 : s;
        seq[k][2] = neg;
      }
      double flips = 0, bits = 0;
      for (int l = 0; l < 32; l++) {
        const uint32_t* w = &pool[(size_t)l * kPoolWords];
        for (int k = 0; k < 16; k++) {
          const int* a = seq[k];
          const int* b = seq[(k + 1) & 15];
          for (int j = 0; j < 4; j++) flips += __builtin_popcount(w[a[0] * 4 + j] ^ w[b[0] * 4 + j]);
          for (int j = 0; j < 2; j++)
            flips += __builtin_popcount((w[16 + a[1] * 2 + j] ^ (a[2] ? negm : 0u)) ^
                                        (w[16 + b[1] * 2 + j] ^ (b[2] ? negm : 0u)));
          bits += 6 * 32;
        }
      }
      toggle_frac = flips / bits;
    }
  }
  uint32_t* d_pool;
  CK(cudaMalloc(&d_pool, pool.size() * 4));
  CK(cudaMemcpy(d_pool, pool.data(), pool.size() * 4, cudaMemcpyHostToDevice));

  // memory buffer
  const bool uses_buf = m0 == M_LDS || m1 == M_LDS || m0 == M_LDSM || m1 == M_LDSM || m0 == M_L2CP || m1 == M_L2CP ||
                        m0 == M_WGMMA_F16 || m1 == M_WGMMA_F16 ||
                        m0 == M_TCGEN05_F16 || m1 == M_TCGEN05_F16 || m0 == M_L2RD || m1 == M_L2RD || m0 == M_DRAMRD ||
                        m1 == M_DRAMRD || m0 == M_DRAMWR || m1 == M_DRAMWR;
  double ws_mib = A.ws_mib;
  if (ws_mib < 0) {
    if (m0 == M_DRAMRD || m1 == M_DRAMRD || m0 == M_DRAMWR || m1 == M_DRAMWR) ws_mib = 4096;
    else if (m0 == M_L2RD || m1 == M_L2RD || m0 == M_L2CP || m1 == M_L2CP) ws_mib = 32;
    else ws_mib = 1;
  }
  if ((m0 == M_L2RD || m1 == M_L2RD) && (m0 == M_DRAMRD || m1 == M_DRAMRD)) {
    fprintf(stderr, "l2rd and dramrd share one buffer; run them separately\n");
    return 1;
  }
  uint4* d_buf = nullptr;
  unsigned long long nvec = 1;
  if (uses_buf) {
    unsigned long long bytes = (unsigned long long)(ws_mib * 1048576.0);
    while (nvec * 16 < bytes) nvec <<= 1;
    CK(cudaMalloc(&d_buf, nvec * 16));
    fill_kernel<<<1024, 256>>>(d_buf, nvec, A.pat.kind, A.pat.arg, A.seed);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
  }
  uint32_t* d_sink;
  CK(cudaMalloc(&d_sink, 64));
  BlockTel* d_bt;
  CK(cudaMalloc(&d_bt, sizeof(BlockTel) * sms));
  CK(cudaMemset(d_bt, 0, sizeof(BlockTel) * sms));
  DevTel* d_tel;
  CK(cudaMalloc(&d_tel, sizeof(DevTel)));
  CK(cudaMemset(d_tel, 0, sizeof(DevTel)));

  KParams P;
  P.mode[0] = m0;
  P.mode[1] = m1;
  P.warps[0] = A.warps;
  P.warps[1] = A.warps2;
  P.dur_ns = (unsigned long long)(A.ms * 1e6);
  P.skip_ns = (unsigned long long)(A.skip_ms * 1e6);
  P.sample_ns = std::max<unsigned long long>(1000000ull, P.dur_ns / 30000);  // series fits kMaxSeries
  P.throttle_ns = A.throttle_ns;
  P.pool = d_pool;
  P.pool_sets = pool_sets;
  P.buf = d_buf;
  P.buf_mask = nvec - 1;
  P.total_threads = (unsigned long long)sms * warps_total * 32;
  P.sink = d_sink;
  // more than half of an SM's shared memory, so that at most one block fits per SM on any GPU
  const int smem_bytes = std::max<int>(kLdsBytes, std::min<int>((int)prop.sharedMemPerBlockOptin,
                                                               (int)prop.sharedMemPerMultiprocessor / 2 + 1024));
  const bool wg_kernel = m0 == M_WGMMA_F16;
  if (wg_kernel && ((A.warps != 4 && A.warps != 8) || warps_total > 12)) { fprintf(stderr, "wgmma_f16: --warps 4 or 8, warps + warps2 <= 12\n"); return 1; }
  if (m1 == M_WGMMA_F16) { fprintf(stderr, "wgmma_f16 must be --mode, not --mode2\n"); return 1; }
  CK(cudaFuncSetAttribute(wgmma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  CK(cudaFuncSetAttribute(stress_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));

  std::vector<Sample> samples;
  samples.reserve(200000);
  std::atomic<bool> stop{false};
  std::thread th(sampler, dev, A.sample_us, &stop, &samples);

  // %globaltimer is close to unix time but can be off by seconds: measure its offset to CLOCK_REALTIME with a
  // one-thread kernel (best of 8 by round trip)
  long long gt_off_ns = 0, gt_rtt_ns = -1;
  {
    unsigned long long* d_gt;
    CK(cudaMalloc(&d_gt, 8));
    for (int i = 0; i < 8; i++) {
      long long h0 = rt_ns();
      gt_kernel<<<1, 1>>>(d_gt);
      CK(cudaDeviceSynchronize());
      long long h1 = rt_ns();
      unsigned long long g;
      CK(cudaMemcpy(&g, d_gt, 8, cudaMemcpyDeviceToHost));
      if (gt_rtt_ns < 0 || h1 - h0 < gt_rtt_ns) { gt_rtt_ns = h1 - h0; gt_off_ns = (long long)g - (h0 + h1) / 2; }
    }
    CK(cudaFree(d_gt));
  }
  std::this_thread::sleep_for(std::chrono::microseconds((long)(A.pre_ms * 1000)));
  std::vector<double> burst_t;     // host time of every launch
  std::vector<std::vector<SeriesPt>> burst_s;
  std::mt19937 jrng(12345);
  double t_launch = now_ms(), t_done;
  if (m0 == M_IDLE) {
    std::this_thread::sleep_for(std::chrono::microseconds((long)(A.ms * 1000)));
    t_done = now_ms();
  } else {
    for (int b = 0; b < A.bursts; b++) {
      if (b && A.gap_ms > 0) std::this_thread::sleep_for(std::chrono::microseconds((long)((A.gap_ms + A.gap_jitter_ms * (jrng() / 4294967296.0)) * 1000)));
      if (b == A.bursts - 1) CK(cudaMemset(d_tel, 0, sizeof(DevTel)));
      burst_t.push_back(now_ms());
      if (wg_kernel) wgmma_kernel<<<sms, warps_total * 32, smem_bytes>>>(P, d_bt, d_tel);
      else stress_kernel<<<sms, warps_total * 32, smem_bytes>>>(P, d_bt, d_tel);
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
      if (A.keep_series) {
        unsigned n = 0;
        CK(cudaMemcpy(&n, &d_tel->nseries, 4, cudaMemcpyDeviceToHost));
        burst_s.emplace_back(n);
        if (n) CK(cudaMemcpy(burst_s.back().data(), d_tel->series, n * sizeof(SeriesPt), cudaMemcpyDeviceToHost));
      }
    }
    t_done = now_ms();
  }
  std::this_thread::sleep_for(std::chrono::microseconds((long)(A.post_ms * 1000)));
  stop = true;
  th.join();

  std::vector<BlockTel> bt(sms);
  DevTel* tel = (DevTel*)malloc(sizeof(DevTel));
  CK(cudaMemcpy(bt.data(), d_bt, sizeof(BlockTel) * sms, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(tel, d_tel, sizeof(DevTel), cudaMemcpyDeviceToHost));

  // ---- summary
  // in-kernel clock: per block (c1-cs)/(t1-ts) over the steady window; whole run (c1-c0)/(t1-t0)
  double clk_steady = NAN, clk_min = NAN, clk_max = NAN, clk_run = NAN;
  std::vector<unsigned> smids;
  if (m0 != M_IDLE) {
    double s = 0, sr = 0;
    int n = 0;
    clk_min = 1e30;
    clk_max = 0;
    for (auto& b : bt) {
      smids.push_back(b.smid);
      double f = (b.t1 > b.ts && b.ts) ? (double)(b.c1 - b.cs) / (double)(b.t1 - b.ts) * 1e3 : NAN;  // MHz
      double fr = (double)(b.c1 - b.c0) / (double)(b.t1 - b.t0) * 1e3;
      if (std::isfinite(f)) {
        s += f;
        n++;
        clk_min = std::min(clk_min, f);
        clk_max = std::max(clk_max, f);
      }
      sr += fr;
    }
    clk_steady = n ? s / n : NAN;
    clk_run = sr / bt.size();
  }
  double rate[2] = {NAN, NAN}, per_clk_sm[2] = {NAN, NAN};
  for (int r = 0; r < 2; r++) {
    const int m = r == 0 ? m0 : m1;
    if (m == M_NONE || m == M_IDLE) continue;
    const RoleTel& rt = tel->role[r];
    if (!rt.nwarps) continue;
    double win_s = (double)rt.window_ns_sum / rt.nwarps * 1e-9;
    rate[r] = (double)rt.iters_steady * ev_info(m).per_warp_iter / win_s;  // events / s
    per_clk_sm[r] = rate[r] / (clk_steady * 1e6) / sms;
  }
  // NVML over the steady window. The kernel's own window (%globaltimer, unix ns) mapped to host time when the two
  // clocks agree; otherwise (or for idle) the host window from the launch. Under a profiler the launch can be delayed
  // by seconds (ncu --clock-control), so the host window alone is not enough.
  double k_ts_ms = NAN, k_t1_ms = NAN;
  if (m0 != M_IDLE) {
    unsigned long long ts_max = 0, t1_min = ~0ull;
    for (auto& b : bt)
      if (b.ts && b.t1 > b.ts) { ts_max = std::max(ts_max, b.ts); t1_min = std::min(t1_min, b.t1); }
    if (ts_max && t1_min != ~0ull) {
      k_ts_ms = (double)((long long)ts_max - gt_off_ns - g_rt0_ns) * 1e-6;
      k_t1_ms = (double)((long long)t1_min - gt_off_ns - g_rt0_ns) * 1e-6;
    }
  }
  const bool k_ok = std::isfinite(k_t1_ms) && k_t1_ms > t_launch - 50 && k_t1_ms < t_done + 50 && k_ts_ms < k_t1_ms;
  const double w0 = k_ok ? k_ts_ms : t_launch + A.skip_ms, w1 = (k_ok ? std::min(k_t1_ms, t_done) : t_done) - 20.0;
  double p_inst = 0, smc = 0, memc = 0, tg = 0, tm = 0;
  int nw = 0;
  const Sample *first = nullptr, *last = nullptr;
  double pre_p = 0;
  int npre = 0;
  unsigned long long reasons_or = 0;
  for (auto& s : samples) {
    if (s.t_ms < t_launch - 50 && s.t_ms > t_launch - A.pre_ms + 100) { pre_p += s.f[0]; npre++; }
    if (s.t_ms < w0 || s.t_ms > w1) continue;
    if (!first) first = &s;
    last = &s;
    p_inst += s.f[0];
    smc += s.sm_mhz;
    memc += s.mem_mhz;
    tg += s.t_gpu_c;
    tm += s.f[3];
    reasons_or |= s.reasons;
    nw++;
  }
  double p_energy = NAN, frac[kNF];
  for (int i = 0; i < kNF; i++) frac[i] = NAN;
  if (nw >= 2 && last->t_ms > first->t_ms) {
    double dt_ms = last->t_ms - first->t_ms;
    {  // least-squares slope of the energy counter (mJ) against time (ms) = W
      double st = 0, se = 0, stt = 0, ste = 0;
      int k = 0;
      for (auto& s : samples) {
        if (s.t_ms < w0 || s.t_ms > w1 || !std::isfinite(s.f[2])) continue;
        double tt = s.t_ms - first->t_ms, ee = s.f[2] - first->f[2];
        st += tt; se += ee; stt += tt * tt; ste += tt * ee; k++;
      }
      p_energy = k >= 2 ? (k * ste - st * se) / (k * stt - st * st) : NAN;
    }
    for (int i = 4; i <= 14; i++) frac[i] = (last->f[i] - first->f[i]) / (dt_ms * 1e6);
    frac[15] = (last->f[15] - first->f[15]);
    frac[16] = (last->f[16] - first->f[16]);
  }

  fprintf(stderr,
          "[%s%s%s x%d sms w%d+%d %s] clk %.0f MHz (run %.0f, blocks %.0f-%.0f) | P inst %.1f W energy %.1f W "
          "(idle-before %.1f W) | Tgpu %.1f C | rate0 %.4g %s/s (%.4g /clk/SM) rate1 %.4g | nvml-smclk %.0f | "
          "pwrcap-frac %.2f rel-frac %.2f | samples %d\n",
          A.mode.c_str(), m1 != M_NONE ? "+" : "", m1 != M_NONE ? A.mode2.c_str() : "", sms, A.warps, A.warps2,
          A.pat.name.c_str(), clk_steady, clk_run, clk_min, clk_max, nw ? p_inst / nw / 1000 : NAN, p_energy,
          npre ? pre_p / npre / 1000 : NAN, nw ? tg / nw : NAN, rate[0], ev_info(m0).unit, per_clk_sm[0], rate[1],
          nw ? smc / nw : NAN, frac[4], frac[9], nw);

  if (!A.out.empty()) {
    FILE* f = fopen(A.out.c_str(), "a");
    if (!f) { perror("open out"); return 1; }
    fprintf(f, "{\"tool\":\"power_ubench\",\"gpu_name\":\"%s\",\"uuid\":\"%s\",\"pci\":\"%s\",\"sm_count\":%d,", prop.name,
            uuid, pci, nsm);
    fprintf(f, "\"power_limit_mw\":%u,\"max_sm_mhz\":%u,\"max_mem_mhz\":%u,", plimit, maxsm, maxmem);
    fprintf(f, "\"mode\":\"%s\",\"mode2\":\"%s\",\"sms\":%d,\"warps\":%d,\"warps2\":%d,\"pattern\":\"%s\",",
            A.mode.c_str(), m1 != M_NONE ? A.mode2.c_str() : "none", sms, A.warps, A.warps2, A.pat.name.c_str());
    fprintf(f, "\"ms\":%g,\"skip_ms\":%g,\"throttle_ns\":%u,\"ws_mib\":%g,\"tag\":\"%s\",\"seed\":%llu,", A.ms,
            A.skip_ms, A.throttle_ns, uses_buf ? (double)nvec * 16 / 1048576.0 : 0.0, A.tag.c_str(),
            (unsigned long long)A.seed);
    fprintf(f, "\"operand_toggle_frac\":");
    jnum(f, toggle_frac);
    if (A.keep_series) {  // [t since the first sample of the first burst (ns), clock64 since the same]
      fprintf(f, ",\"burst_series\":[");
      for (size_t b = 0; b < burst_s.size(); b++) {
        fprintf(f, "%s[", b ? "," : "");
        for (size_t i = 0; i < burst_s[b].size(); i++)
          fprintf(f, "%s[%llu,%llu]", i ? "," : "", burst_s[b][i].t - burst_s[0][0].t, burst_s[b][i].c - burst_s[0][0].c);
        fprintf(f, "]");
      }
      fprintf(f, "]");
    }
    fprintf(f, ",\"burst_t_ms\":[");
    for (size_t i = 0; i < burst_t.size(); i++) fprintf(f, "%s%.3f", i ? "," : "", burst_t[i]);
    fprintf(f, "]");
    fprintf(f, ",\"summary\":{\"clk_steady_mhz\":");
    jnum(f, clk_steady);
    fprintf(f, ",\"clk_run_mhz\":");
    jnum(f, clk_run);
    fprintf(f, ",\"clk_block_min_mhz\":");
    jnum(f, clk_min);
    fprintf(f, ",\"clk_block_max_mhz\":");
    jnum(f, clk_max);
    for (int r = 0; r < 2; r++) {
      fprintf(f, ",\"rate%d_per_s\":", r);
      jnum(f, rate[r]);
      fprintf(f, ",\"rate%d_per_clk_sm\":", r);
      jnum(f, per_clk_sm[r]);
      fprintf(f, ",\"unit%d\":\"%s\"", r, ev_info(r == 0 ? m0 : m1).unit);
    }
    fprintf(f, ",\"p_inst_w\":");
    jnum(f, nw ? p_inst / nw / 1000 : NAN);
    fprintf(f, ",\"p_energy_w\":");
    jnum(f, p_energy);
    fprintf(f, ",\"p_idle_before_w\":");
    jnum(f, npre ? pre_p / npre / 1000 : NAN);
    fprintf(f, ",\"nvml_sm_mhz\":");
    jnum(f, nw ? smc / nw : NAN);
    fprintf(f, ",\"nvml_mem_mhz\":");
    jnum(f, nw ? memc / nw : NAN);
    fprintf(f, ",\"t_gpu_c\":");
    jnum(f, nw ? tg / nw : NAN);
    fprintf(f, ",\"t_mem_c\":");
    jnum(f, nw ? tm / nw : NAN);
    fprintf(f, ",\"t_gpu_c_end\":");
    jnum(f, last ? last->t_gpu_c : NAN);
    for (int i = 4; i <= 14; i++) {
      fprintf(f, ",\"frac_%s\":", kFieldNames[i]);
      jnum(f, frac[i]);
    }
    fprintf(f, ",\"d_sync_freq\":");
    jnum(f, frac[15]);
    fprintf(f, ",\"d_sync_af\":");
    jnum(f, frac[16]);
    fprintf(f, ",\"edpp_pct\":");
    jnum(f, last ? last->f[17] : NAN);
    fprintf(f, ",\"reasons_or\":%llu,\"n_samples_window\":%d,\"t_launch_ms\":%.3f,\"t_done_ms\":%.3f", reasons_or,
            nw, t_launch, t_done);
    fprintf(f, ",\"k_ts_ms\":");
    jnum(f, k_ts_ms);
    fprintf(f, ",\"k_t1_ms\":");
    jnum(f, k_t1_ms);
    fprintf(f, ",\"window_from_kernel\":%s,\"w0_ms\":%.3f,\"w1_ms\":%.3f,\"gt_offset_ns\":%lld,\"gt_rtt_ns\":%lld}",
            k_ok ? "true" : "false", w0, w1, gt_off_ns, gt_rtt_ns);
    fprintf(f, ",\"smids\":[");
    for (size_t i = 0; i < smids.size(); i++) fprintf(f, "%s%u", i ? "," : "", smids[i]);
    fprintf(f, "]");
    if (A.series) {
      fprintf(f, ",\"kernel_series\":[");
      unsigned ns = std::min<unsigned>(tel->nseries, kMaxSeries);
      for (unsigned i = 0; i < ns; i++)
        fprintf(f, "%s[%llu,%llu,%llu]", i ? "," : "", tel->series[i].t, tel->series[i].c, tel->series[i].it);
      fprintf(f, "],\"nvml_fields\":[\"t_ms\"");
      for (int i = 0; i < kNF; i++) fprintf(f, ",\"%s\"", kFieldNames[i]);
      fprintf(f, ",\"sm_mhz\",\"mem_mhz\",\"gr_mhz\",\"t_gpu_c\",\"reasons\",\"pstate\"],\"nvml_series\":[");
      for (size_t i = 0; i < samples.size(); i++) {
        const Sample& s = samples[i];
        fprintf(f, "%s[%.3f", i ? "," : "", s.t_ms);
        for (int k = 0; k < kNF; k++) { fprintf(f, ","); jnum(f, s.f[k]); }
        fprintf(f, ",");
        jnum(f, s.sm_mhz);
        fprintf(f, ",");
        jnum(f, s.mem_mhz);
        fprintf(f, ",");
        jnum(f, s.gr_mhz);
        fprintf(f, ",");
        jnum(f, s.t_gpu_c);
        fprintf(f, ",%llu,%d]", s.reasons, s.pstate);
      }
      fprintf(f, "]");
    }
    fprintf(f, "}\n");
    fclose(f);
  }
  nvmlShutdown();
  return 0;
}

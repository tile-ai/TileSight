#pragma once
// Power microbenchmarks of the H200 and the B200: one kernel per energy event class. This file has the kernels that both GPUs share, the
// tensor kernels are in power_bench_h200.cu and power_bench_b200.cu, and the host side is in power_bench_host.cuh.
// run_powerbench.py drives the library and samples NVML while the kernels run.
//
// Every kernel:
//   - runs one CTA per SM (dynamic shared memory >= 116 KiB forbids a second CTA), so the grid size is
//     the number of active SMs;
//   - records clock64 and %globaltimer at its start and end in thread 0 (after a __syncthreads), so
//     sum(dclock) / sum(dglobaltimer) is the in-kernel SM clock, independent of nvidia-smi;
//   - takes its operand values from a device "pool" filled by the host with one data distribution
//     (zeros, constant, small integers, gaussian, uniform, random bits), because switching activity,
//     and so energy, depends on the data.
//
// Event counts per launch are computed on the host from the parameters (run_powerbench.py).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <ctime>

struct Rec {
  unsigned long long clk0, clk1, gt0, gt1;
  unsigned int smid, pad;
};

enum Kind {
  K_SLEEP = 0,      // warps nanosleep until `iters` SM cycles have passed (SM resident, near idle)
  K_SPIN = 1,       // warps spin on clock64 for `iters` cycles (light integer activity)
  K_FFMA = 2,       // fp32 FMA chains: iters x 128 FFMA per thread
  K_SFU = 3,        // ex2.approx: iters x 128 MUFU.EX2 (+128 FADD) per thread
  K_LDS = 4,        // shared-memory loads: iters x 16 LDS.128 per thread
  K_GLD = 5,        // ld.global.cg.v4 over a working set of ws_bytes (L1.5 / L2 / DRAM by size)
  K_GST = 6,        // st.global.cs.v4 over ws_bytes (DRAM write)
  K_GCOPY = 7,      // ld.global.cs + st.global.cs (DRAM copy) over two halves of ws_bytes
  K_WGMMA256 = 8,   // wgmma m64n256k16 bf16 SS, 2 warpgroups
  K_WGMMA128 = 9,   // wgmma m64n128k16 bf16 SS, 2 warpgroups
  K_WGMMA_FP8 = 10, // wgmma m64n256k32 e4m3 SS, 2 warpgroups
  K_TMA = 11,        // cp.async.bulk global -> shared (the TMA path of GEMM producers) over ws_bytes
  K_WGMMA_F16 = 12,  // wgmma m64n256k16 f16 SS, 2 warpgroups (fp16 operands, as torch.randn fp16)
  K_FADD = 13,       // fp32 add chains: iters x 128 FADD per thread (the SFU kernel without ex2)
  K_FMNMX = 14,      // fp32 max chains x = max(-x, c): iters x 128 FMNMX per thread (ALU pipe)
  K_F2FP = 15,       // fp32 -> f16x2 packs: iters x 64 F2FP (+64 HADD2.F32 unpack) per thread (ALU pipe)
  K_STS = 16,        // shared-memory stores: iters x 16 STS.128 per thread
  // tcgen05 kinds (B200): see TC_KINDS
  K_TC_F16 = 20, K_TC_BF16 = 21, K_TC_F16H = 22, K_TC_FP8 = 23, K_TC_F16H_N128 = 24, K_TC_F16H_M64 = 25,
  K_TC2_F16H = 26, K_TC2_F16H_M128 = 27, K_TC2_F16H_N128 = 28, K_TC2_F16H_SQ128 = 29, K_TC2_BF16 = 30, K_TC2_FP8 = 31,
  // GEMM-like tcgen05 kernels (kappa decomposition): see k_gemm
  K_GEMM2 = 40, K_GEMM2_M128 = 41, K_GEMM1 = 42,
};

struct Params {
  int kind;
  long long iters;          // work iterations per thread (or cycles for SLEEP/SPIN)
  int gap;                  // SM cycles of clock64 spin after every `chunk` iterations (0 = none)
  int gap2;                 // loader warpgroup: spin cycles after each 4-load step
  int loader_tma;           // wgmma loader: 0 = ld.global.cg (LSU), 1 = 16 KiB bulk copies (TMA)
  int chunk;
  const uint32_t* pool;     // operand pool
  long long pool_words;
  uint4* buf;               // global buffer for GLD/GST/GCOPY
  long long ws_vec;         // working set in uint4 (16 B) units
  float* sink;
  Rec* rec;
  int launch_idx;
#ifdef POWER_BENCH_B200
  int valid_a;              // tcgen05 kinds: rows of A (of the whole pair, M index) holding pool data; the rest are
  int valid_b;              // zero, as TMA's out-of-bounds fill of a padded tile (0 = all rows valid, < 0 = none); same for B (N)
#endif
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
__device__ __forceinline__ void spin_cycles(int cycles) {
  if (cycles > 0) {
    long long t0 = clock64();
    while (clock64() - t0 < cycles) {
    }
  }
}

struct Stamp {
  unsigned long long clk0, gt0;
  unsigned int pad;
};
#define s_pad_store(v) (s.pad = (v))
__device__ __forceinline__ void stamp_begin(Stamp& s) {
  __syncthreads();
  if (threadIdx.x == 0) {
    s.gt0 = gtimer();
    s.clk0 = clock64();
    s.pad = 0;
  }
}
__device__ __forceinline__ void stamp_end(const Stamp& s, const Params& p) {
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long c1 = clock64();
    unsigned long long g1 = gtimer();
    Rec r;
    r.clk0 = s.clk0;
    r.clk1 = c1;
    r.gt0 = s.gt0;
    r.gt1 = g1;
    r.smid = get_smid();
    r.pad = s.pad;
    p.rec[(long long)p.launch_idx * gridDim.x + blockIdx.x] = r;
  }
}

__device__ __forceinline__ float pool_f(const Params& p, long long i) {
  return __uint_as_float(p.pool[i % p.pool_words]);
}

// ---------------------------------------------------------------- idle / spin
__global__ void k_sleep(Params p) {
  __shared__ Stamp s;
  stamp_begin(s);
  long long t0 = clock64();
  if (p.kind == K_SLEEP) {
    while (clock64() - t0 < p.iters) __nanosleep(1000);
  } else {
    while (clock64() - t0 < p.iters) {
    }
  }
  stamp_end(s, p);
}

// ---------------------------------------------------------------- FFMA
// x_j <- fma(x_j, m_j, c_{(u+j)%8}): with |m| < 1 the values keep cycling (sustained toggling) for
// random data, and settle for zero / constant data, as the data semantics suggest.
__global__ void k_ffma(Params p) {
  __shared__ Stamp s;
  long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  float x[8], m[8], c[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    x[j] = pool_f(p, tid * 24 + j);
    float mm = pool_f(p, tid * 24 + 8 + j);
    m[j] = mm / (1.0f + fabsf(mm));         // |m| < 1: bounded values, data-dependent toggling
    c[j] = pool_f(p, tid * 24 + 16 + j);
  }
  stamp_begin(s);
  for (long long it = 0; it < p.iters; ++it) {
#pragma unroll
    for (int u = 0; u < 16; ++u) {
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = fmaf(x[j], m[j], c[(u + j) & 7]);
    }
    if (p.gap && (it % p.chunk) == p.chunk - 1) spin_cycles(p.gap);
  }
  stamp_end(s, p);
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) acc += x[j];
  if (acc == 123.456f) p.sink[tid] = acc;
}

// ---------------------------------------------------------------- SFU
__device__ __forceinline__ float ex2a(float v) {
  float r;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
  return r;
}
__global__ void k_sfu(Params p) {
  __shared__ Stamp s;
  long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  float x[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) x[j] = -0.5f + 0.25f * pool_f(p, tid * 8 + j);
  stamp_begin(s);
  for (long long it = 0; it < p.iters; ++it) {
#pragma unroll
    for (int u = 0; u < 16; ++u) {
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = ex2a(x[j]) - 1.5f;   // (0.5,1) - 1.5 -> (-1,-0.5)
    }
    if (p.gap && (it % p.chunk) == p.chunk - 1) spin_cycles(p.gap);
  }
  stamp_end(s, p);
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) acc += x[j];
  if (acc == 123.456f) p.sink[tid] = acc;
}

// ---------------------------------------------------------------- CUDA-core op classes (FADD, FMNMX, F2FP)
__global__ void k_cuda_ops(Params p) {
  __shared__ Stamp s;
  long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  float x[8], c[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    x[j] = pool_f(p, tid * 16 + j);
    c[j] = pool_f(p, tid * 16 + 8 + j);
  }
  stamp_begin(s);
  if (p.kind == K_FADD) {
    for (long long it = 0; it < p.iters; ++it) {
#pragma unroll
      for (int u = 0; u < 16; ++u) {
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = x[j] + c[(u + j) & 7] - 0.0f;   // one FADD (the -0.0f folds away)
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = x[j] * 0.5f;   // keep the values bounded: 1 FMUL per 16 FADD
    }
  } else if (p.kind == K_FMNMX) {
    for (long long it = 0; it < p.iters; ++it) {
#pragma unroll
      for (int u = 0; u < 16; ++u) {
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = fmaxf(-x[j], c[(u + j) & 7]);
      }
    }
  } else {   // K_F2FP: pack two fp32 to f16x2, unpack, feed back
    for (long long it = 0; it < p.iters; ++it) {
#pragma unroll
      for (int u = 0; u < 16; ++u) {
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
          __half2 h = __floats2half2_rn(x[j], x[j + 1]);
          h = __hneg2(h);
          float2 f = __half22float2(h);
          x[j] = f.x + c[(u + j) & 7];
          x[j + 1] = f.y;
        }
      }
    }
  }
  stamp_end(s, p);
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) acc += x[j];
  if (acc == 123.456f) p.sink[tid] = acc;
}

// ---------------------------------------------------------------- STS
__global__ void k_sts(Params p) {
  extern __shared__ __align__(16) uint4 sm4[];
  __shared__ Stamp s;
  const int n4 = 65536 / 16;
  long long w = ((long long)blockIdx.x * 1024 + threadIdx.x) * 4;
  uint4 v = make_uint4(p.pool[w % p.pool_words], p.pool[(w + 1) % p.pool_words], p.pool[(w + 2) % p.pool_words],
                       p.pool[(w + 3) % p.pool_words]);
  stamp_begin(s);
  int base = threadIdx.x;
  for (long long it = 0; it < p.iters; ++it) {
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      v.x ^= (uint32_t)u;
      sm4[(base + u * 256) & (n4 - 1)] = v;
    }
    base = (base + 37) & (n4 - 1);
  }
  stamp_end(s, p);
  if (threadIdx.x == 0 && sm4[(blockIdx.x * 7) & (n4 - 1)].x == 0x12345678u) p.sink[0] = 1.f;
}

// ---------------------------------------------------------------- LDS
// 64 KiB of shared data copied from the pool; each thread reads 16 B per load, consecutive threads
// consecutive 16 B (conflict-free), 16 loads per iteration.
__global__ void k_lds(Params p) {
  extern __shared__ __align__(16) uint4 sm4[];
  __shared__ Stamp s;
  const int n4 = 65536 / 16;
  for (int i = threadIdx.x; i < n4; i += blockDim.x) {
    long long w = ((long long)blockIdx.x * 4099 + i) * 4;
    sm4[i] = make_uint4(p.pool[w % p.pool_words], p.pool[(w + 1) % p.pool_words],
                        p.pool[(w + 2) % p.pool_words], p.pool[(w + 3) % p.pool_words]);
  }
  uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  stamp_begin(s);
  int base = threadIdx.x;
  for (long long it = 0; it < p.iters; ++it) {
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      uint4 v = sm4[(base + u * 256) & (n4 - 1)];
      a0 ^= v.x;
      a1 ^= v.y;
      a2 ^= v.z;
      a3 ^= v.w;
    }
    base = (base + 37) & (n4 - 1);
    if (p.gap && (it % p.chunk) == p.chunk - 1) spin_cycles(p.gap);
  }
  stamp_end(s, p);
  if ((a0 ^ a1 ^ a2 ^ a3) == 0x12345678u) p.sink[threadIdx.x] = 1.f;
}

// ---------------------------------------------------------------- global memory
__device__ __forceinline__ uint4 ld_cg(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}
__device__ __forceinline__ uint4 ld_cs(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}
__device__ __forceinline__ void st_cs(uint4* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}

// Each iteration: every thread touches 4 vectors (unrolled for memory-level parallelism); the whole
// grid sweeps the working set cyclically. iters = sweeps x (ws_vec / (4 x threads)).
__global__ void k_gmem(Params p) {
  extern __shared__ __align__(16) uint4 dummy[];
  __shared__ Stamp s;
  const long long nthr = (long long)gridDim.x * blockDim.x;
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  uint4 wv = make_uint4(p.pool[(tid * 4) % p.pool_words], p.pool[(tid * 4 + 1) % p.pool_words],
                        p.pool[(tid * 4 + 2) % p.pool_words], p.pool[(tid * 4 + 3) % p.pool_words]);
  // offsets of the 4 vectors of a step and the per-step advance, all reduced modulo the working set
  // (one conditional subtraction per access keeps every index in range, with no division in the loop)
  const long long half = p.ws_vec / 2;
  const long long lim = (p.kind == K_GCOPY) ? half : p.ws_vec;
  long long uoff[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) uoff[u] = ((long long)u * nthr) % lim;
  const long long adv = (4 * nthr) % lim;
  long long idx = tid % lim;
  stamp_begin(s);
  for (long long it = 0; it < p.iters; ++it) {
    if (p.kind == K_GLD) {
      uint4 v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        long long k = idx + uoff[u];
        if (k >= lim) k -= lim;
        if (p.gap2 > 0) {
          // 2D-tile pattern (gap2 = row pitch in 16 B vectors): 128 B segments taken down the rows of a
          // (ws / pitch) x pitch array before moving to the next 128 B column, as a GEMM tile load does
          const long long rows = lim / p.gap2;
          const long long seg = k >> 3;
          k = (seg % rows) * p.gap2 + ((seg / rows) << 3) + (k & 7);
          if (k >= lim) k -= lim;
        }
        v[u] = ld_cg(p.buf + k);
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        a0 ^= v[u].x;
        a1 ^= v[u].y;
        a2 ^= v[u].z;
        a3 ^= v[u].w;
      }
    } else if (p.kind == K_GST) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        long long k = idx + uoff[u];
        if (k >= lim) k -= lim;
        st_cs(p.buf + k, wv);
      }
    } else {  // K_GCOPY: read from the first half, write to the second half
      uint4 v[4];
      long long kk[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        long long k = idx + uoff[u];
        if (k >= lim) k -= lim;
        kk[u] = k;
        v[u] = ld_cs(p.buf + k);
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) st_cs(p.buf + half + kk[u], v[u]);
    }
    idx += adv;
    if (idx >= lim) idx -= lim;
    if (p.gap && (it % p.chunk) == p.chunk - 1) spin_cycles(p.gap);
  }
  stamp_end(s, p);
  if ((a0 ^ a1 ^ a2 ^ a3) == 0x12345678u) p.sink[threadIdx.x] = 1.f;
}

// ---------------------------------------------------------------- TMA (bulk copy) loads
// One elected thread per CTA streams 16 KiB bulk copies (cp.async.bulk, completion on an mbarrier) into
// a ring of 8 shared-memory buffers (128 KiB), 8 copies in flight, as a GEMM producer warp does. The
// CTAs sweep the working set in 16 KiB chunks (chunk c of CTA b: (b + c x grid) mod chunks). The data
// is not read back from shared memory: the events are the global read path plus the shared-memory fill.
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n}\n" ::"r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  uint32_t b = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(d), "l"(src), "r"(bytes), "r"(b) : "memory");
}

__global__ void k_tma(Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ Stamp s;
  __shared__ __align__(8) uint64_t bars[8];
  const int CHUNK = 16384, NBUF = 8;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NBUF; ++i) mbar_init(&bars[i], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  stamp_begin(s);
  if (threadIdx.x == 0) {
    const long long nchunks = (p.ws_vec * 16) / CHUNK;
#ifdef POWER_BENCH_B200
    // gap2 > 0 (B200 "broadcast"): every CTA reads the same chunk sequence at about the same time, so the L1.5 (LRC)
    // serves repeats of a line within its SM group (the sweep pattern of gap2 = 0 has almost no L1.5 hits on B200)
    long long c = p.gap2 > 0 ? 0 : blockIdx.x % nchunks;
    const long long step = p.gap2 > 0 ? 1 % nchunks : gridDim.x % nchunks;
#else
    long long c = blockIdx.x % nchunks;
    const long long step = gridDim.x % nchunks;
#endif
    const uint8_t* base = reinterpret_cast<const uint8_t*>(p.buf);
    for (long long it = 0; it < p.iters; ++it) {
      int b = (int)(it & (NBUF - 1));
      if (it >= NBUF) mbar_wait(&bars[b], (uint32_t)(((it >> 3) - 1) & 1));
      mbar_expect_tx(&bars[b], CHUNK);
      bulk_g2s(smem + b * CHUNK, base + c * CHUNK, CHUNK, &bars[b]);
      c += step;
      if (c >= nchunks) c -= nchunks;
      if (p.gap && (it % p.chunk) == p.chunk - 1) spin_cycles(p.gap);
    }
    long long first = p.iters > NBUF ? p.iters - NBUF : 0;   // drain the copies still in flight
    for (long long it = first; it < p.iters; ++it) {
      int b = (int)(it & (NBUF - 1));
      mbar_wait(&bars[b], (uint32_t)((it >> 3) & 1));
    }
  }
  stamp_end(s, p);
}

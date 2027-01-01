// Power microbenchmarks of the H200 (sm_90a), built as libpowerbench_h200.so: the shared kernels of power_bench.cuh and the wgmma kernels below.
#include "power_bench.cuh"

#include "wgmma_ops.inc"

// ---------------------------------------------------------------- wgmma
// Shared memory: 16 slices x 12 KiB = 192 KiB of pool data; slice = A for warpgroup 0 (2 KiB),
// A for warpgroup 1 (2 KiB), B (8 KiB; the n128 variant reads the first 4 KiB). Both warpgroups
// read the same B, like a 128 x 256 CTA tile. Each wgmma reads a different slice than the previous
// one; the accumulators restart (scale-d = 0) every 64 wgmmas (K = 1024 for bf16).
// Descriptor: K-major, no swizzle; 8x16 B core matrices, K-adjacent at +128 B, M/N-adjacent at +256 B.
__device__ __forceinline__ uint64_t make_desc(const void* smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint64_t d = 0;
  d |= (uint64_t)((addr >> 4) & 0x3FFF);
  d |= (uint64_t)((128 >> 4) & 0x3FFF) << 16;   // leading-dimension byte offset
  d |= (uint64_t)((256 >> 4) & 0x3FFF) << 32;   // stride-dimension byte offset
  return d;
}

// One iteration = 4 wgmmas over 4 consecutive slices (a K = 64 block for bf16), one commit group,
// then wait until at most one group is pending (up to 8 wgmmas in flight per warpgroup).
// Optional loader warpgroup (blockDim.x == 384, ws_vec > 0): threads 256..383 stream ld.global.cg.v4
// over the working set (4 loads per step, gap2 spin cycles after each step) until the MMA warpgroups
// finish; the loader's step count is returned in Rec.pad (thread 256's count; every loader thread
// does the same number of steps up to one).
template <int KIND, bool GAP>
__global__ void __launch_bounds__(384, 1) k_wgmma(Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ Stamp s;
  __shared__ volatile int mma_done;
  __shared__ unsigned int ld_steps;
  // 16 operand slices (192 KiB); with the TMA loader 8 slices (96 KiB) and a ring of 8 x 16 KiB behind them
  const int SLICE = 12288;
  const int nslice = p.loader_tma ? 8 : 16;
  const int slice_mask = nslice - 1;
  uint8_t* ring = smem + 8 * SLICE;
  __shared__ __align__(8) uint64_t lbars[8];
  uint32_t* sw = reinterpret_cast<uint32_t*>(smem);
  const int nwords = SLICE * nslice / 4;
  long long off = ((long long)blockIdx.x * 49157) % p.pool_words;
  for (int i = threadIdx.x; i < nwords; i += blockDim.x) sw[i] = p.pool[(off + i) % p.pool_words];
  if (threadIdx.x == 0) {
    mma_done = 0;
    ld_steps = 0;
    for (int i = 0; i < 8; ++i) mbar_init(&lbars[i], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // generic-proxy writes -> async proxy
  // warp-uniform warpgroup index (as CUTLASS's canonical_warp_group_idx), so ptxas does not serialise
  // the wgmmas of a divergent path
  const int wg = __shfl_sync(0xffffffff, (int)(threadIdx.x / 128), 0);
  stamp_begin(s);
  if (wg < 2) {
    constexpr int NACC = (KIND == K_WGMMA128) ? 64 : 128;
    float d[NACC];
#pragma unroll
    for (int i = 0; i < NACC; ++i) d[i] = 0.f;
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    for (long long it = 0; it < p.iters; ++it) {
      int scale_d = (it & 15) != 0;                 // restart accumulators every 64 wgmmas
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint8_t* slice = smem + (((it << 2) + k) & slice_mask) * SLICE;
        uint64_t adesc = make_desc(slice + wg * 2048);
        uint64_t bdesc = make_desc(slice + 4096);
        int sd = k ? 1 : scale_d;
        if constexpr (KIND == K_WGMMA256) {
          wgmma_m64n256k16_bf16_ss(*reinterpret_cast<float(*)[128]>(d), adesc, bdesc, sd);
        } else if constexpr (KIND == K_WGMMA128) {
          wgmma_m64n128k16_bf16_ss(*reinterpret_cast<float(*)[64]>(d), adesc, bdesc, sd);
        } else if constexpr (KIND == K_WGMMA_F16) {
          wgmma_m64n256k16_f16_ss(*reinterpret_cast<float(*)[128]>(d), adesc, bdesc, sd);
        } else {
          wgmma_m64n256k32_e4m3_ss(*reinterpret_cast<float(*)[128]>(d), adesc, bdesc, sd);
        }
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if constexpr (GAP) {   // duty cycle: drain, then sleep ~gap ns (no branch between wgmmas)
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        __nanosleep(p.gap);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i += 8) acc += d[i];
    if (acc == 123.456f) p.sink[threadIdx.x] = acc;
    asm volatile("bar.sync 1, 256;\n" ::: "memory");   // both MMA warpgroups done
    if (threadIdx.x == 0) mma_done = 1;
  } else if (p.ws_vec > 0 && p.loader_tma) {
    // TMA loader: one thread streams 16 KiB bulk copies through the ring (8 in flight), like a GEMM producer
    if (threadIdx.x == 256) {
      const int CHUNK = 16384;
      const long long nchunks = (p.ws_vec * 16) / CHUNK;
      long long c = blockIdx.x % nchunks;
      const long long step = gridDim.x % nchunks;
      const uint8_t* base = reinterpret_cast<const uint8_t*>(p.buf);
      long long it = 0;
      while (!mma_done) {
        int b = (int)(it & 7);
        if (it >= 8) mbar_wait(&lbars[b], (uint32_t)(((it >> 3) - 1) & 1));
        mbar_expect_tx(&lbars[b], CHUNK);
        bulk_g2s(ring + b * CHUNK, base + c * CHUNK, CHUNK, &lbars[b]);
        c += step;
        if (c >= nchunks) c -= nchunks;
        ++it;
        spin_cycles(p.gap2);
      }
      for (long long j = (it > 8 ? it - 8 : 0); j < it; ++j) mbar_wait(&lbars[j & 7], (uint32_t)((j >> 3) & 1));
      ld_steps = (unsigned int)it;
    }
  } else if (p.ws_vec > 0) {
    const int lt = threadIdx.x - 256;
    const long long nthr = (long long)gridDim.x * 128;
    long long uoff[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) uoff[u] = ((long long)u * nthr) % p.ws_vec;
    const long long adv = (4 * nthr) % p.ws_vec;
    long long idx = ((long long)blockIdx.x * 128 + lt) % p.ws_vec;
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    unsigned int steps = 0;
    while (!mma_done) {
      uint4 v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        long long k = idx + uoff[u];
        if (k >= p.ws_vec) k -= p.ws_vec;
        v[u] = ld_cg(p.buf + k);
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        a0 ^= v[u].x;
        a1 ^= v[u].y;
        a2 ^= v[u].z;
        a3 ^= v[u].w;
      }
      idx += adv;
      if (idx >= p.ws_vec) idx -= p.ws_vec;
      ++steps;
      spin_cycles(p.gap2);
    }
    if (lt == 0) ld_steps = steps;
    if ((a0 ^ a1 ^ a2 ^ a3) == 0x12345678u) p.sink[threadIdx.x] = 1.f;
  }
  __syncthreads();
  if (threadIdx.x == 0) s_pad_store(ld_steps);
  stamp_end(s, p);
}

#include "power_bench_host.cuh"

#define WGMMA_KINDS(X) X(K_WGMMA256) X(K_WGMMA128) X(K_WGMMA_FP8) X(K_WGMMA_F16)

static int init_tensor(int big) {
#define WGMMA_ATTR(K)                                                                                    \
  CK((cudaFuncSetAttribute(k_wgmma<K, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, big)));       \
  CK((cudaFuncSetAttribute(k_wgmma<K, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, big)));
  WGMMA_KINDS(WGMMA_ATTR)
#undef WGMMA_ATTR
  return 0;
}

static int launch_tensor(int kind, int grid, int block, int smem, const Params& p) {
  switch (kind) {
#define WGMMA_CASE(K)                                            \
    case K:                                                      \
      if (p.gap) k_wgmma<K, true><<<grid, block, smem>>>(p);     \
      else k_wgmma<K, false><<<grid, block, smem>>>(p);          \
      return 0;
    WGMMA_KINDS(WGMMA_CASE)
#undef WGMMA_CASE
  }
  return 1;
}

// Power microbenchmarks of the B200 (sm_100a), built as libpowerbench_b200.so: the shared kernels of power_bench.cuh and the tcgen05 kernels below
// (one SM and two SMs).
#define POWER_BENCH_B200
#include "power_bench.cuh"

// ---------------------------------------------------------------- tcgen05 (B200, sm_100a)
// The tensor kinds of the B200 library (they replace the wgmma kinds of the H200 file). One elected thread of warp 0
// issues tcgen05.mma with both operands in SMEM (SWIZZLE_128B K-major tiles of 64 16-bit / 128 8-bit K elements per
// 128 B row, the CUTLASS SM100 layout) and the accumulator in TMEM. Per iteration: 4 MMAs over the 4 K slices of one
// operand set (a K = 64 block for 16-bit types, 128 for fp8), one commit, then wait for the commit of three iterations
// before (at most 16 MMAs in flight). Operand sets rotate every iteration (NSET distinct pool slices, so consecutive
// MMAs see different data); the accumulator restarts every 16 iterations (K = 1024 for 16-bit types).
//
// Template: DT 0 = f16, 1 = bf16, 2 = e4m3; ACC16 = fp16 accumulator (CUTLASS h-GEMM), else fp32; M, N the
// instruction shape (M = the whole pair's rows when CG = 2); CG = cta_group (2 = a 2-SM pair: a cluster of 2 CTAs,
// the even CTA issues, each CTA holds M/2 rows of A and N/2 rows of B, as CUTLASS 2SM kernels).
// Optional TMA loader (warp 1, ws_vec > 0, loader_tma): 16 KiB bulk copies through a ring of 8 (128 KiB), as the
// GEMM producer warp, until the MMAs are done. Rec.pad = the loader's copy count.
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

constexpr int TC_SMEM_NOLOADER = 192 * 1024;
constexpr int TC_SMEM_LOADER = 96 * 1024;    // operand sets; the ring (128 KiB) follows

__device__ __forceinline__ uint64_t tc_sdesc(uint32_t addr) {   // SWIZZLE_128B, version 1, LBO 1, SBO 8 x 128 B
  return (uint64_t)((addr >> 4) & 0x3fff) | ((uint64_t)1 << 16) | ((uint64_t)((8 * 128) >> 4) << 32) |
         ((uint64_t)1 << 46) | ((uint64_t)2 << 61);
}
__device__ __forceinline__ void tc_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
      ::"r"(bar), "r"(parity) : "memory");
}

template <int DT, int ACC16, int M, int N, int CG>
__device__ __forceinline__ void tc_mma(uint32_t tmem, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM100_ALL)
  if constexpr (DT == 2) {
    if constexpr (CG == 1)
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n}\n"
                   ::"r"(tmem), "l"(a), "l"(b), "r"(idesc), "r"(acc));
    else
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n}\n"
                   ::"r"(tmem), "l"(a), "l"(b), "r"(idesc), "r"(acc));
  } else {
    if constexpr (CG == 1)
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n"
                   ::"r"(tmem), "l"(a), "l"(b), "r"(idesc), "r"(acc));
    else
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n}\n"
                   ::"r"(tmem), "l"(a), "l"(b), "r"(idesc), "r"(acc));
  }
#endif
}

template <int DT, int ACC16, int M, int N, int CG, bool GAP>
__global__ void __launch_bounds__(64, 1) k_tc(Params p) {
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(128) uint8_t smem_raw[];
  // SWIZZLE_128B tiles need 1024 B alignment; the launch adds 1 KiB of slack
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  __shared__ Stamp s;
  __shared__ volatile int mma_done;
  __shared__ unsigned int ld_steps;
  __shared__ __align__(8) uint64_t lbars[8];
  __shared__ __align__(8) uint64_t mbars[4];
  __shared__ uint32_t tmem_slot;
  constexpr int ROWS_A = M / CG, ROWS_B = N / CG;
  constexpr int SET = (ROWS_A + ROWS_B) * 128;          // bytes of one operand set (K block of 128 B per row)
  const int region = p.loader_tma ? TC_SMEM_LOADER : TC_SMEM_NOLOADER;
  const int nset = region / SET < 8 ? region / SET : 8;
  uint8_t* ring = smem + TC_SMEM_LOADER;
  const uint32_t rank = CG == 2 ? cg::this_cluster().block_rank() : 0;
  // operand sets from the pool (the swizzle only permutes the data, its statistics are unchanged)
  uint32_t* sw = reinterpret_cast<uint32_t*>(smem);
  const int nwords = SET * nset / 4;
  long long off = ((long long)blockIdx.x * 49157) % p.pool_words;
  for (int i = threadIdx.x; i < nwords; i += blockDim.x) {
    // tile padding (valid_a / valid_b > 0): row r of A (B) of this CTA is row rank * ROWS_A + r of the pair's tile;
    // SWIZZLE_128B keeps a 128 B row in place (it permutes 16 B chunks inside the row)
    const int in_set = (i * 4) % SET, row = in_set / 128;
    const bool is_a = row < ROWS_A;
    const int grow = is_a ? (int)rank * ROWS_A + row : (int)rank * ROWS_B + (row - ROWS_A);
    const int valid = is_a ? p.valid_a : p.valid_b;
    sw[i] = (valid != 0 && grow >= (valid > 0 ? valid : 0)) ? 0u : p.pool[(off + i) % p.pool_words];
  }
  if (threadIdx.x == 0) {
    mma_done = 0;
    ld_steps = 0;
    for (int i = 0; i < 8; ++i) mbar_init(&lbars[i], 1);
    for (int i = 0; i < 4; ++i) mbar_init(&mbars[i], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  const uint32_t slot = (uint32_t)__cvta_generic_to_shared(&tmem_slot);
  if (threadIdx.x < 32) {
    if constexpr (CG == 1) {
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(slot));
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    } else {
      asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(slot));
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if constexpr (CG == 2) cg::this_cluster().sync();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const uint32_t tmem = tmem_slot;
  const int warp = __shfl_sync(0xffffffff, (int)(threadIdx.x / 32), 0);
  stamp_begin(s);
  if (warp == 0) {
    if (rank == 0 && threadIdx.x == 0) {
      // instruction descriptor: D format (F16 = 0, F32 = 1) at [4,6); A / B format at [7,10) / [10,13)
      // (kind::f16: F16 = 0, BF16 = 1; kind::f8f6f4: E4M3 = 0); K-major A and B; N >> 3 at [17,23); M >> 4 at [24,29)
      constexpr uint32_t fmt = DT == 1 ? 1u : 0u;
      constexpr uint32_t idesc = ((ACC16 ? 0u : 1u) << 4) | (fmt << 7) | (fmt << 10) | ((uint32_t)(N >> 3) << 17) |
                                 ((uint32_t)(M >> 4) << 24);
      const uint32_t base = (uint32_t)__cvta_generic_to_shared(smem);
      const uint32_t b0 = (uint32_t)__cvta_generic_to_shared(&mbars[0]);
      uint32_t set = base;
      const uint32_t set_end = base + (uint32_t)(nset * SET);
      for (long long it = 0; it < p.iters; ++it) {
        const uint64_t da = tc_sdesc(set), db = tc_sdesc(set + ROWS_A * 128);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t acc = (k == 0 && (it & 15) == 0) ? 0u : 1u;
          tc_mma<DT, ACC16, M, N, CG>(tmem, da + 2 * k, db + 2 * k, idesc, acc);   // +32 B per K slice
        }
        set += SET;
        if (set == set_end) set = base;
        const uint32_t bar = b0 + 8 * (uint32_t)(it & 3);
        if constexpr (CG == 1)
          asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar) : "memory");
        else
          asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                       ::"r"(bar), "h"((uint16_t)3) : "memory");
        if (it >= 3) tc_wait(b0 + 8 * (uint32_t)((it - 3) & 3), (uint32_t)(((it - 3) >> 2) & 1));
        if constexpr (GAP) {
          tc_wait(bar, (uint32_t)((it >> 2) & 1));
          __nanosleep(p.gap);
        }
      }
      for (long long j = (p.iters > 3 ? p.iters - 3 : 0); j < p.iters; ++j)   // drain the last commits
        tc_wait(b0 + 8 * (uint32_t)(j & 3), (uint32_t)((j >> 2) & 1));
      mma_done = 1;
      if constexpr (CG == 2) {   // tell the peer CTA's loader too
        volatile int* peer = cg::this_cluster().map_shared_rank(const_cast<int*>(&mma_done), 1);
        *peer = 1;
      }
    }
  } else if (warp == 1 && p.ws_vec > 0 && p.loader_tma) {
    if (threadIdx.x == 32) {
      const int CHUNK = 16384;
      const long long nchunks = (p.ws_vec * 16) / CHUNK;
      long long c = blockIdx.x % nchunks;
      const long long step = gridDim.x % nchunks;
      const uint8_t* gbase = reinterpret_cast<const uint8_t*>(p.buf);
      long long it = 0;
      while (!mma_done) {
        int b = (int)(it & 7);
        if (it >= 8) mbar_wait(&lbars[b], (uint32_t)(((it >> 3) - 1) & 1));
        mbar_expect_tx(&lbars[b], CHUNK);
        bulk_g2s(ring + b * CHUNK, gbase + c * CHUNK, CHUNK, &lbars[b]);
        c += step;
        if (c >= nchunks) c -= nchunks;
        ++it;
        spin_cycles(p.gap2);
      }
      for (long long j = (it > 8 ? it - 8 : 0); j < it; ++j) mbar_wait(&lbars[j & 7], (uint32_t)((j >> 3) & 1));
      ld_steps = (unsigned int)it;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) s_pad_store(ld_steps);
  stamp_end(s, p);
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  if constexpr (CG == 2) cg::this_cluster().sync();
  if (threadIdx.x < 32) {
    if constexpr (CG == 1) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(tmem));
    else asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" ::"r"(tmem));
  }
#endif
}

// kind -> (DT, ACC16, M, N, CG)
#define TC_KINDS(X)                     \
  X(K_TC_F16, 0, 0, 128, 256, 1)        \
  X(K_TC_BF16, 1, 0, 128, 256, 1)       \
  X(K_TC_F16H, 0, 1, 128, 256, 1)       \
  X(K_TC_FP8, 2, 0, 128, 256, 1)        \
  X(K_TC_F16H_N128, 0, 1, 128, 128, 1)  \
  X(K_TC_F16H_M64, 0, 1, 64, 128, 1)    \
  X(K_TC2_F16H, 0, 1, 256, 256, 2)      \
  X(K_TC2_F16H_M128, 0, 1, 128, 256, 2) \
  X(K_TC2_F16H_N128, 0, 1, 256, 128, 2) \
  X(K_TC2_F16H_SQ128, 0, 1, 128, 128, 2) \
  X(K_TC2_BF16, 1, 0, 256, 256, 2)      \
  X(K_TC2_FP8, 2, 0, 256, 256, 2)

// ---------------------------------------------------------------- GEMM-like tcgen05 kernels (kappa decomposition)
// The pipeline of a CUTLASS SM100 warp-specialised GEMM, built up
// from the tcgen05 kinds above, so the energy of each feature can be measured against the tier-1 model.
//   warp 0: TMA producer (one elected thread per CTA): per K block waits the stage's "empty" mbarrier, the leader CTA
//           arms the "full" mbarrier (arrive.expect_tx with the bytes of both CTAs), each CTA loads its A rows and B rows
//           (default: cp.async.bulk.tensor.2d with a SWIZZLE_128B tensor map, box 64 x rows, as CUTLASS;
//           gap2 & 2: 1-D cp.async.bulk of the same bytes from a linear address, no tensor map);
//   warp 1: MMA issuer (leader CTA): waits "full", 4 tcgen05.mma over the K block's slices, tcgen05.commit to the
//           stage's "empty" barrier of both CTAs; after the tile's last K block a commit to "acc_full" (epilogue on)
//   warps 2-5 (gap2 & 1, epilogue on): wait "acc_full", read the accumulator from TMEM (tcgen05.ld 32x32b.x32, one
//           lane = one row per thread), convert to fp16 and store the tile row to global memory, arrive "acc_empty";
//           two accumulator buffers in TMEM (as CUTLASS), the MMA waits "acc_empty" before reusing one.
// gap2 & 16: every pair loads its own rows (no operand shared between pairs); gap2 & 4: the MMA reads stage 0 only (the loads still fill every stage, same handshake); gap2 & 8: no loads at all
// (the producer arrives on "full" without bytes; the stages hold pool data): the pipeline control alone.
// Operands: A and B are [R x K] fp16 K-major in the global buffer (pool data), R = ws / (4 K), K = 64 x chunk; tiles are
// (M x N) of the pair, static persistent schedule (pair p: tiles p, p + pairs, ...), `iters` tiles per pair, the K loop
// over the whole K (the accumulator is cleared at a tile's first K block). Without the epilogue the accumulator buffer
// alternates per tile too. Rec.pad = K blocks loaded by the CTA.
#include <cudaTypedefs.h>

constexpr int GEMM_SMEM = 192 * 1024;

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int cg) {
  if (cg == 2)
    asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
                 ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1) : "memory");
  else
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
                 ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void bulk_load_1d(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cluster(uint32_t bar) {   // bar: shared::cluster address (maybe the peer's)
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_init_u(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

template <int M, int N, int CG>
__global__ void __launch_bounds__(192, 1) k_gemm(Params p, const __grid_constant__ CUtensorMap tmA,
                                                const __grid_constant__ CUtensorMap tmB) {
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  __shared__ Stamp s;
  __shared__ __align__(8) uint64_t full[8], empty[8], acc_full[2], acc_empty[2];
  __shared__ uint32_t tmem_slot;
  __shared__ unsigned int kb_loaded;
  constexpr int ROWS_A = M / CG, ROWS_B = N / CG;
  constexpr int SA = ROWS_A * 128, SB = ROWS_B * 128, SET = SA + SB;
  constexpr int NST = GEMM_SMEM / SET < 8 ? GEMM_SMEM / SET : 8;
  const bool epi = (p.gap2 & 1) != 0;
  const uint32_t rank = CG == 2 ? cg::this_cluster().block_rank() : 0;
  const int kblocks = p.chunk;
  const long long K = 64LL * kblocks;
  const long long R = (p.ws_vec * 16) / (4 * K);            // rows of A and of B
  const int tiles_m = (int)(R / M), tiles_n = (int)(R / N), tiles = tiles_m * tiles_n;
  const int pair = blockIdx.x / CG, pairs = gridDim.x / CG;
  if (threadIdx.x == 0) {
    const bool fwd = CG == 2 && (p.gap2 & 2) && !(p.gap2 & 8) && rank == 0;   // 1-D loads of a pair: the peer forwards its arrival
    for (int i = 0; i < NST; ++i) {
      mbar_init(&full[i], fwd ? 2 : 1);
      mbar_init(&empty[i], 1);
    }
    for (int i = 0; i < 2; ++i) {
      mbar_init(&acc_full[i], 1);
      mbar_init(&acc_empty[i], 4 * CG);
    }
    kb_loaded = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (threadIdx.x < 32) {
    const uint32_t slot = (uint32_t)__cvta_generic_to_shared(&tmem_slot);
    if constexpr (CG == 1) {
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(slot));
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    } else {
      asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(slot));
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if constexpr (CG == 2) cg::this_cluster().sync();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const uint32_t tmem = tmem_slot;
  const int warp = __shfl_sync(0xffffffff, (int)(threadIdx.x / 32), 0);
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t full0 = (uint32_t)__cvta_generic_to_shared(&full[0]);
  const uint32_t empty0 = (uint32_t)__cvta_generic_to_shared(&empty[0]);
  const uint32_t accf0 = (uint32_t)__cvta_generic_to_shared(&acc_full[0]);
  const uint32_t acce0 = (uint32_t)__cvta_generic_to_shared(&acc_empty[0]);
  if (p.gap2 & 8) {   // no loads: the operand stages hold pool data (as the tcgen05 kinds' resident sets)
    uint32_t* sw = reinterpret_cast<uint32_t*>(smem);
    const long long off = ((long long)blockIdx.x * 49157) % p.pool_words;
    for (int i = threadIdx.x; i < NST * SET / 4; i += blockDim.x) sw[i] = p.pool[(off + i) % p.pool_words];
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  stamp_begin(s);
  if (warp == 0) {
    // no loads (gap2 & 8): the peer's producer has nothing to do (it would fall phases behind the leader)
    if (threadIdx.x == 0 && !(CG == 2 && rank == 1 && (p.gap2 & 8))) {
      const uint8_t* gA = reinterpret_cast<const uint8_t*>(p.buf);
      const uint8_t* gB = gA + R * K * 2;
      long long it = 0;
      for (long long t = 0; t < p.iters; ++t) {
        const int tile = (int)((pair + t * pairs) % tiles);
        const int tm = tile % tiles_m, tn = tile / tiles_m;
        // gap2 & 16 ("private"): pair p always loads rows p M of A and p N of B (no operand shared between pairs:
        // no L1.5 hits, every line has one reader); needs R >= pairs x max(M, N)
        const int rowA = ((p.gap2 & 16) ? (pair * M) % (int)(R - M + 1) : tm * M) + (int)rank * ROWS_A;
        const int rowB = ((p.gap2 & 16) ? (pair * N) % (int)(R - N + 1) : tn * N) + (int)rank * ROWS_B;
        for (int kb = 0; kb < kblocks; ++kb, ++it) {
          const int st = (int)(it % NST);
          const uint32_t ph = (uint32_t)((it / NST) & 1);
          tc_wait(empty0 + 8 * st, ph ^ 1);
          const uint32_t fb = CG == 2 ? ((full0 + 8 * st) & 0xFEFFFFFFu) : (full0 + 8 * st);
          const uint32_t dA = sbase + st * SET, dB = dA + SA;
          if (p.gap2 & 8) {
            // no loads (pipeline control only): the leader's producer arrives on "full" without transaction bytes
            if (rank == 0) mbar_arrive_tx(full0 + 8 * st, 0u);
          } else if (p.gap2 & 2) {
            // 1-D bulk copies have no cta_group::2 form: each CTA completes on its own "full" barrier; the peer's
            // lane 1 forwards each completed phase to the leader's barrier (count 2 there)
            mbar_arrive_tx(full0 + 8 * st, (uint32_t)SET);
            const uint32_t fl = full0 + 8 * st;
            // 1-D bulk copies of the same bytes (rows of 128 B contiguous in a [R x 128 B] view of each K block)
            bulk_load_1d(dA, gA + ((long long)kb * R + rowA) * 128, SA, fl);
            bulk_load_1d(dB, gB + ((long long)kb * R + rowB) * 128, SB, fl);
          } else {
            if (rank == 0) mbar_arrive_tx(full0 + 8 * st, (uint32_t)(SET * CG));
            tma_load_2d(dA, &tmA, fb, kb * 64, rowA, CG);
            tma_load_2d(dB, &tmB, fb, kb * 64, rowB, CG);
          }
        }
      }
      kb_loaded = (unsigned int)it;
    }
  } else if (warp == 1) {
    if (CG == 2 && rank == 1 && threadIdx.x == 32 && (p.gap2 & 2) && !(p.gap2 & 8)) {
      // 1-D loads of a pair: forward each completed phase of the peer's "full" barrier to the leader's (in warp 1, idle
      // in the peer CTA: a waiting lane of the producer's warp would suspend the producer too)
      const long long total = p.iters * (long long)kblocks;
      for (long long it = 0; it < total; ++it) {
        const int st = (int)(it % NST);
        tc_wait(full0 + 8 * st, (uint32_t)((it / NST) & 1));
        mbar_arrive_cluster((full0 + 8 * st) & 0xFEFFFFFFu);
      }
    }
    if (rank == 0 && threadIdx.x == 32) {
      constexpr uint32_t idesc = (0u << 4) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);   // f16 x f16 -> f16
      long long it = 0;
      for (long long t = 0; t < p.iters; ++t) {
        const int ab = (int)(t & 1);
        if (epi) tc_wait(acce0 + 8 * ab, (uint32_t)(((t >> 1) & 1) ^ 1));
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const uint32_t d = tmem + (uint32_t)(ab * N);
        for (int kb = 0; kb < kblocks; ++kb, ++it) {
          const int st = (int)(it % NST);
          tc_wait(full0 + 8 * st, (uint32_t)((it / NST) & 1));
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
          const uint32_t a = sbase + ((p.gap2 & 4) ? 0 : st) * SET;   // gap2 & 4: the MMA always reads stage 0
          const uint64_t da = tc_sdesc(a), db = tc_sdesc(a + SA);
#pragma unroll
          for (int k = 0; k < 4; ++k)
            tc_mma<0, 1, M, N, CG>(d, da + 2 * k, db + 2 * k, idesc, (kb == 0 && k == 0) ? 0u : 1u);
          if constexpr (CG == 1)
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(empty0 + 8 * st) : "memory");
          else
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                         ::"r"(empty0 + 8 * st), "h"((uint16_t)3) : "memory");
        }
        if (epi) {
          if constexpr (CG == 1)
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(accf0 + 8 * ab) : "memory");
          else
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                         ::"r"(accf0 + 8 * ab), "h"((uint16_t)3) : "memory");
        }
      }
      // drain: the last NST stages' commits (every MMA finished before the CTA pair leaves)
      for (long long j = (it > NST ? it - NST : 0); j < it; ++j)
        tc_wait(empty0 + 8 * (int)(j % NST), (uint32_t)((j / NST) & 1));
    }
  } else if (epi) {   // warps 2..5: epilogue, TMEM lanes 32 (warp % 4) .. + 31
    const int q = warp & 3;
    const int row = q * 32 + (threadIdx.x & 31);
    __half* C = reinterpret_cast<__half*>(p.sink) + ((long long)blockIdx.x * 128 + row) * N;
    for (long long t = 0; t < p.iters; ++t) {
      const int ab = (int)(t & 1);
      tc_wait(accf0 + 8 * ab, (uint32_t)((t >> 1) & 1));
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll 1
      for (int c = 0; c < N; c += 32) {
        uint32_t r[32];
        const uint32_t ta = tmem + ((uint32_t)(q * 32) << 16) + (uint32_t)(ab * N + c);
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                     "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                       "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]),
                       "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]),
                       "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]),
                       "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
                     : "r"(ta));
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        uint32_t h[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {   // f16 accumulator in the low half of each 32-bit column: pack two
          h[j] = (r[2 * j] & 0xffffu) | (r[2 * j + 1] << 16);
        }
        uint4* dst = reinterpret_cast<uint4*>(C + c);
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[j] = make_uint4(h[4 * j], h[4 * j + 1], h[4 * j + 2], h[4 * j + 3]);
      }
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      __syncwarp();
      if ((threadIdx.x & 31) == 0) {
        if constexpr (CG == 1) mbar_arrive_cluster(acce0 + 8 * ab);
        else mbar_arrive_cluster((acce0 + 8 * ab) & 0xFEFFFFFFu);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) s_pad_store(kb_loaded);
  stamp_end(s, p);
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  if constexpr (CG == 2) cg::this_cluster().sync();
  if (threadIdx.x < 32) {
    if constexpr (CG == 1) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(tmem));
    else asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" ::"r"(tmem));
  }
#endif
}

#include "power_bench_host.cuh"

// kind -> (M, N, CG) of the GEMM-like kernels
#define GEMM_KINDS(X)              \
  X(K_GEMM2, 256, 256, 2)          \
  X(K_GEMM2_M128, 128, 256, 2)     \
  X(K_GEMM1, 128, 256, 1)

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

// K-major [rows x K] fp16 tensor at `base`, box 64 (K) x box_rows, SWIZZLE_128B (the CUTLASS SM100 operand layout)
static int make_map(CUtensorMap* map, void* base, long long rows, long long K, int box_rows) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    void* fn = nullptr;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q) != cudaSuccess || !fn) {
      snprintf(g_err, sizeof(g_err), "cuTensorMapEncodeTiled not found");
      return -1;
    }
    g_encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)(K * 2)};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, base, dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    snprintf(g_err, sizeof(g_err), "cuTensorMapEncodeTiled failed (%d): rows %lld K %lld box %d", (int)r, rows, K, box_rows);
    return -1;
  }
  return 0;
}

template <int M, int N, int G>
static int launch_gemm(int grid, const Params& p) {
  const long long K = 64LL * p.chunk;
  const long long R = (p.ws_vec * 16) / (4 * K);
  if (R < M || R < N) {
    snprintf(g_err, sizeof(g_err), "working set too small for one tile: R %lld", R);
    return -1;
  }
  CUtensorMap ma, mb;
  if (make_map(&ma, p.buf, R, K, M / G) || make_map(&mb, reinterpret_cast<uint8_t*>(p.buf) + R * K * 2, R, K, N / G))
    return -1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(192);
  cfg.dynamicSmemBytes = GEMM_SMEM + 1024;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = G;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, k_gemm<M, N, G>, p, ma, mb));
  return 0;
}

template <int DT, int AC, int M, int N, int G>
static cudaError_t launch_tc(int grid, int block, int smem, const Params& p) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = G;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (p.gap) return cudaLaunchKernelEx(&cfg, k_tc<DT, AC, M, N, G, true>, p);
  return cudaLaunchKernelEx(&cfg, k_tc<DT, AC, M, N, G, false>, p);
}

static int init_tensor(int big) {
#define TC_ATTR(K, DT, AC, M, N, G)                                                                       \
  CK((cudaFuncSetAttribute(k_tc<DT, AC, M, N, G, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, big))); \
  CK((cudaFuncSetAttribute(k_tc<DT, AC, M, N, G, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, big)));
  TC_KINDS(TC_ATTR)
#undef TC_ATTR
#define GEMM_ATTR(K, M, N, G) CK((cudaFuncSetAttribute(k_gemm<M, N, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, GEMM_SMEM + 1024)));
  GEMM_KINDS(GEMM_ATTR)
#undef GEMM_ATTR
  return 0;
}

static int launch_tensor(int kind, int grid, int block, int smem, const Params& p) {
  switch (kind) {
#define TC_CASE(K, DT, AC, M, N, G) \
    case K: CK((launch_tc<DT, AC, M, N, G>(grid, block, smem, p))); return 0;
    TC_KINDS(TC_CASE)
#undef TC_CASE
#define GEMM_CASE(K, M, N, G) \
    case K: return launch_gemm<M, N, G>(grid, p);
    GEMM_KINDS(GEMM_CASE)
#undef GEMM_CASE
  }
  return 1;
}

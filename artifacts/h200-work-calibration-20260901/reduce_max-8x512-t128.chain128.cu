#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <math_constants.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void kernel_kernel(const float* __restrict__ input_value, float* __restrict__ output);
extern "C" __global__ void __launch_bounds__(128, 1) kernel_kernel(const float* __restrict__ input_value, float* __restrict__ output) {
  float values[32];
  float reduced[1];
  float reduced_clear[8];
  extern __shared__ __align__(1024) float workspace[];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    *(float4*)(values + (i * 4)) = *(float4*)(input_value + (((((int)blockIdx.x) * 4096) + (i * 512)) + (((int)threadIdx.x) * 4)));
  }
  reduced[0] = -CUDART_INF_F;
  for (int __1 = 0; __1 < 128; ++__1) {
    __syncthreads();
    #pragma unroll
    for (int i_1 = 0; i_1 < 8; ++i_1) {
      reduced_clear[i_1] = -CUDART_INF_F;
      #pragma unroll
      for (int rv = 0; rv < 4; ++rv) {
        reduced_clear[i_1] = max(reduced_clear[i_1], values[((i_1 * 4) + rv)]);
      }
      reduced_clear[i_1] = tl::AllReduce<tl::MaxOp, 128, 1, 0, tl::NamedBarrier<128>>::run(reduced_clear[i_1], (&(workspace[0])));
      if ((((int)threadIdx.x) & 7) == i_1) {
        reduced[0] = max(reduced[0], reduced_clear[i_1]);
      }
    }
  }
  if ((((int)threadIdx.x) >> 3) == 0) {
    output[((((int)blockIdx.x) * 8) + (((int)threadIdx.x) & 7))] = reduced[0];
  }
}


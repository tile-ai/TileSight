#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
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
  float values[64];
  float reduced[16];
  float reduced_clear[16];
  extern __shared__ __align__(1024) float workspace[];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    *(float4*)(values + (i * 4)) = *(float4*)(input_value + (((((int)blockIdx.x) * 8192) + (i * 512)) + (((int)threadIdx.x) * 4)));
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 4; ++i_1) {
    float broadcast_var = 0x0p+0f/*0.000000e+00*/;
    *(float4*)(reduced + (i_1 * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  for (int __1 = 0; __1 < 128; ++__1) {
    __syncthreads();
    #pragma unroll
    for (int i_2 = 0; i_2 < 16; ++i_2) {
      reduced_clear[i_2] = 0x0p+0f/*0.000000e+00*/;
      #pragma unroll
      for (int rv = 0; rv < 4; ++rv) {
        reduced_clear[i_2] = (reduced_clear[i_2] + values[((i_2 * 4) + rv)]);
      }
      reduced_clear[i_2] = tl::AllReduce<tl::SumOp, 64, 1, 0, tl::NamedBarrier<128>>::run(reduced_clear[i_2], (&(workspace[0])));
      reduced[i_2] = (reduced[i_2] + reduced_clear[i_2]);
    }
  }
  if ((((int)threadIdx.x) % 64) == 0) {
    #pragma unroll
    for (int i_3 = 0; i_3 < 16; ++i_3) {
      output[(((((int)blockIdx.x) * 32) + (i_3 * 2)) + (((int)threadIdx.x) >> 6))] = reduced[i_3];
    }
  }
}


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
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    *(float4*)(values + (i * 4)) = *(float4*)(input_value + (((((int)blockIdx.x) * 8192) + (i * 512)) + (((int)threadIdx.x) * 4)));
  }
  for (int __1 = 0; __1 < 128; ++__1) {
    #pragma unroll
    for (int i_1 = 0; i_1 < 16; ++i_1) {
      for (int vec_s = 0; vec_s < 4; ++vec_s) {
        half_t converted = ((half_t)values[((i_1 * 4) + vec_s)]);
        float condval;
        if ((converted < half_t(0x0p+0f/*0.000000e+00*/))) {
          condval = ((float)(converted * half_t(-0x1p+0f/*-1.000000e+00*/)));
        } else {
          condval = ((float)converted);
        }
        values[((i_1 * 4) + vec_s)] = condval;
      }
    }
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 16; ++i_2) {
    *(float4*)(output + (((((int)blockIdx.x) * 8192) + (i_2 * 512)) + (((int)threadIdx.x) * 4))) = *(float4*)(values + (i_2 * 4));
  }
}


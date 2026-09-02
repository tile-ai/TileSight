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

extern "C" __global__ void stream_kernel_kernel(const float* __restrict__ input_value, float* __restrict__ output);
extern "C" __global__ void __launch_bounds__(128, 1) stream_kernel_kernel(const float* __restrict__ input_value, float* __restrict__ output) {
  float accumulator[64];
  extern __shared__ __align__(1024) float shared[];
  float values[64];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    float broadcast_var = 0x0p+0f/*0.000000e+00*/;
    *(float4*)(accumulator + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 64; ++i_1) {
    *(float4*)(shared + ((i_1 * 512) + (((int)threadIdx.x) * 4))) = *(float4*)(input_value + (((((int)blockIdx.x) * 32768) + (i_1 * 512)) + (((int)threadIdx.x) * 4)));
  }
  for (int stream_index = 0; stream_index < 128; ++stream_index) {
    #pragma unroll
    for (int i_2 = 0; i_2 < 16; ++i_2) {
      *(float4*)(values + (i_2 * 4)) = *(float4*)(shared + ((((stream_index & 3) * 8192) + (i_2 * 512)) + (((int)threadIdx.x) * 4)));
    }
    #pragma unroll
    for (int i_3 = 0; i_3 < 64; ++i_3) {
      accumulator[i_3] = (accumulator[i_3] + values[i_3]);
    }
  }
  #pragma unroll
  for (int i_4 = 0; i_4 < 16; ++i_4) {
    *(float4*)(output + (((((int)blockIdx.x) * 8192) + (i_4 * 512)) + (((int)threadIdx.x) * 4))) = *(float4*)(accumulator + (i_4 * 4));
  }
}


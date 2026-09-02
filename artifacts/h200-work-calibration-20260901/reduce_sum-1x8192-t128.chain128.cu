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
  float reduced[1];
  float reduced_clear[1];
  extern __shared__ __align__(1024) float workspace[];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    *(float4*)(values + (i * 4)) = *(float4*)(input_value + (((((int)blockIdx.x) * 8192) + (i * 512)) + (((int)threadIdx.x) * 4)));
  }
  reduced[0] = 0x0p+0f/*0.000000e+00*/;
  __syncthreads();
  for (int __1 = 0; __1 < 128; ++__1) {
    reduced_clear[0] = 0x0p+0f/*0.000000e+00*/;
    #pragma unroll
    for (int rv = 0; rv < 64; ++rv) {
      reduced_clear[0] = (reduced_clear[0] + values[(((rv & 15) * 4) + (rv >> 4))]);
    }
    reduced_clear[0] = tl::AllReduce<tl::SumOp, 128, 1, 0, tl::NamedBarrier<128>>::run(reduced_clear[0], (&(workspace[0])));
    reduced[0] = (reduced[0] + reduced_clear[0]);
  }
  if (((int)threadIdx.x) == 0) {
    output[((int)blockIdx.x)] = reduced[0];
  }
}


// NVLink switch (NVLS) probe on 8 GPUs: in-network reduction (ld_reduce) and multicast stores, with the 4-byte accesses, the block
// shape, and the shard layout of ThunderKittens kernels/parallel/all_reduce/all_reduce.cu.
//   kind 0  reduction only
//   kind 1  multicast only
//   kind 2  of 8 consecutive blocks, k reduce X and 8 - k multicast to Y: two independent loads at the same time
#include "kittens.cuh"
#include "pyutils/torchutils.cuh"
using namespace kittens;
static_assert(NDEV == 8);

__device__ __forceinline__ void check_finite(const bf16_2 &v) {
    const unsigned bits = *reinterpret_cast<const unsigned *>(&v);
    if ((bits & 0x7f80u) == 0x7f80u || (bits & 0x7f800000u) == 0x7f800000u)
        __trap();
}

namespace nvls {
struct config { static constexpr int CLUSTER_SIZE = 1, MIN_BLOCKS_PER_SM = 8, NUM_THREADS = 256, DYNAMIC_SHARED_MEMORY = 0; };
constexpr int PER_BLOCK = config::NUM_THREADS * 2;             // bf16 elements
struct globals {
    using layout = pgl<gl<bf16, -1, -1, -1, -1>, NDEV, true>;
    layout X, Y;
    const int dev_idx, k;
    __host__ inline dim3 grid() const { return dim3(X.numel() / PER_BLOCK / NDEV); }
};
template <int KIND>
__device__ inline void kernel(const globals &G) {
    const size_t units = G.X.numel() / PER_BLOCK;
    size_t tile = blockIdx.x;
    bool reduce = KIND == 0;
    if constexpr (KIND <= 1) {
        tile += size_t(G.dev_idx) * (units / NDEV);
    } else {
        const int lane = blockIdx.x % 8;
        reduce = lane < G.k;
        const int len = reduce ? G.k : 8 - G.k;
        tile = (G.dev_idx * (units / 64) + blockIdx.x / 8) * len + (reduce ? lane : lane - G.k);
    }
    const size_t idx = tile * PER_BLOCK + 2 * threadIdx.x;
    bf16_2 v{};
    if (reduce) {
        multimem<bf16_2>::ld_reduce<reduce_op::ADD>(v, reinterpret_cast<bf16_2 *>(&G.X.mc_ptr[idx]));
        check_finite(v);
    } else {
        multimem<bf16_2>::st(reinterpret_cast<bf16_2 *>(&G.Y.mc_ptr[idx]), v);
    }
}
} // namespace nvls

namespace nvls_barrier {
struct config { static constexpr int CLUSTER_SIZE = 1, NUM_BLOCKS = 1, NUM_THREADS = 1, DYNAMIC_SHARED_MEMORY = 0; };
struct globals { barrier_t<NDEV> barrier; const int dev_idx; };
__device__ inline void kernel(const globals &G) { barrier_all(G.barrier, {0}, G.dev_idx); }
} // namespace nvls_barrier

void entrypoint(kittens::py::TKParallelTensor &X, kittens::py::TKParallelTensor &Y, kittens::py::TKParallelTensor &barrier, int kind, int k) {
    using namespace nvls;
    TORCH_CHECK(X.data_.numel() == Y.data_.numel() && X.data_.numel() % (64 * PER_BLOCK) == 0, "shape");
    TORCH_CHECK(kind >= 0 && kind <= 2 && k >= 1 && k <= 7 + (kind < 2), "kind or k");
    globals G { .X = kittens::py::parallel_tensor_to_pgl<globals::layout>(X), .Y = kittens::py::parallel_tensor_to_pgl<globals::layout>(Y), .dev_idx = X.local_rank_, .k = k };
    nvls_barrier::globals B { .barrier = kittens::py::parallel_tensor_to_pgl<barrier_t<NDEV>>(barrier), .dev_idx = barrier.local_rank_ };
    auto fence = [&] { kittens::py::launch_kernel<nvls_barrier::config, nvls_barrier::globals, nvls_barrier::kernel>(B); };
    fence();
    if (kind == 0)      kittens::py::launch_kernel<config, globals, kernel<0>>(G);
    else if (kind == 1) kittens::py::launch_kernel<config, globals, kernel<1>>(G);
    else                kittens::py::launch_kernel<config, globals, kernel<2>>(G);
    fence();
}
#include <torch/csrc/utils/pybind.h>
PYBIND11_MODULE(_C, m) {
    BIND_TK_PARALLEL_TENSOR(m);
    m.def("nvls", &entrypoint);
}

// Point-to-point link probe on 2 GPUs: TMA stores or atomic adds of 16 KB tiles to the other GPU (local = 0) or to this GPU (local = 1).
// interval_ns paces every warp, so that the local and the remote run move the same bytes per second.
#include "kittens.cuh"
#include "pyutils/torchutils.cuh"
using namespace kittens;
#ifndef NDEV
#error "set -DNDEV"
#endif

namespace probe {
struct config {
    static constexpr int CLUSTER_SIZE = 1;
    static constexpr int NUM_THREADS = 256;
    static constexpr int SLOTS = 8;                       // one warp per slot
};
struct globals {
    using tile_t = st_bf<128, 64>;
    using layout = pgl<gl<bf16, 1, 1, -1, -1, tile_t>, NDEV, false>;
    layout C;
    const int dev_idx;
    const int num_sms;
    const int slots;
    const int local;
    const int interval_ns;
    __host__ inline dim3 grid() const { return dim3(num_sms); }
    __host__ inline int dynamic_shared_memory() const { return config::SLOTS * sizeof(tile_t) + 1024; }
};
template <bool ADD>
__device__ inline void kernel(const globals &G) {
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int*)&__shm[0]);
    globals::tile_t (&tiles)[config::SLOTS] = al.allocate<globals::tile_t, config::SLOTS>();
    const int warp = warp::groupid();
    // Deterministic, finite BF16 payload. Avoid a stream of zeroes.
    if (warp < G.slots) {
        unsigned *q = reinterpret_cast<unsigned*>(&tiles[warp]);
        for (int i=warp::laneid(); i<sizeof(globals::tile_t)/4; i+=32) {
            unsigned x= i + blockIdx.x*65537u + warp*42917u + G.dev_idx*19703u;
            x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
            q[i]=(x&0x81ff81ffu)|0x3c003c00u;
        }
    }
    __syncthreads();
    if (warp < G.slots && warp::laneid() == 0) {
        const int R = G.C.rows() / 128, Q = G.C.cols() / 64, P1 = 1;
        const int total = R * Q * P1, workers = gridDim.x * G.slots;
        unsigned long long deadline;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(deadline));
        for (int t = blockIdx.x * G.slots + warp; t < total; t += workers) {
            const int dst = G.local ? G.dev_idx : ((G.dev_idx + 1) % NDEV), k = t;
            if (G.interval_ns>0) {
                unsigned long long now;
                while (true) {
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                    if (now>=deadline) break;
                    if (deadline-now>600) __nanosleep(200);
                }
                deadline+=G.interval_ns;
            }
            if constexpr (ADD) tma::store_add_async(G.C[dst], tiles[warp], {k / Q, k % Q});
            else               tma::store_async(G.C[dst], tiles[warp], {k / Q, k % Q});
            tma::store_async_read_wait();
        }
        tma::store_async_wait();                          // all writes complete before the kernel ends
    }
}
} // namespace probe

namespace probe_barrier {
struct config {
    static constexpr int CLUSTER_SIZE = 1, NUM_BLOCKS = 1, NUM_THREADS = 1, DYNAMIC_SHARED_MEMORY = 0;
};
struct globals { barrier_t<NDEV> barrier; const int dev_idx; };
__device__ inline void kernel(const globals &G) { barrier_all(G.barrier, {0}, G.dev_idx); }
} // namespace probe_barrier

void entrypoint(kittens::py::TKParallelTensor &C, kittens::py::TKParallelTensor &barrier, bool add, int num_sms, int slots, int local, int interval_ns) {
    TORCH_CHECK(1 <= slots && slots <= probe::config::SLOTS, "slots must be 1..8");
    probe::globals G { .C = kittens::py::parallel_tensor_to_pgl<probe::globals::layout>(C), .dev_idx = C.local_rank_,
                       .num_sms = num_sms, .slots = slots, .local=local, .interval_ns=interval_ns };
    probe_barrier::globals B { .barrier = kittens::py::parallel_tensor_to_pgl<barrier_t<NDEV>>(barrier), .dev_idx = barrier.local_rank_ };
    kittens::py::launch_kernel<probe_barrier::config, probe_barrier::globals, probe_barrier::kernel>(B);
    if (add) kittens::py::launch_kernel<probe::config, probe::globals, probe::kernel<true>>(G);
    else     kittens::py::launch_kernel<probe::config, probe::globals, probe::kernel<false>>(G);
    kittens::py::launch_kernel<probe_barrier::config, probe_barrier::globals, probe_barrier::kernel>(B);
}
#include <torch/csrc/utils/pybind.h>
PYBIND11_MODULE(_C, m) {
    BIND_TK_PARALLEL_TENSOR(m);
    m.def("link_probe", &entrypoint);
}



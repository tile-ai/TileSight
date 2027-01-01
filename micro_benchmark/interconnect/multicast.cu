// Single-process multi-GPU calibration. All launches use native CUDA streams.
// Build with nvcc -std=c++17 -O3 -arch=sm_100a multicast.cu -lcuda -o multicast
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static void check(CUresult e, int line) {
    if (e == CUDA_SUCCESS) return;
    const char* msg = nullptr;
    cuGetErrorString(e, &msg);
    std::fprintf(stderr, "driver error at %d: %s (%d)\n", line, msg ? msg : "unknown", int(e));
    std::exit(1);
}
static void check(cudaError_t e, int line) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "runtime error at %d: %s\n", line, cudaGetErrorString(e));
    std::exit(1);
}
#define CUDA(x) check((x), __LINE__)

constexpr int tile = 256 * 128 * 2, workers = 3, warm = 5, iters = 20;
constexpr size_t data_bytes = 128u << 20;
constexpr int gate = 1024, timeout_flag = gate + 1, bad_words = gate + 2;
struct Trial { int m, k, c; bool relaxed; };

// 128-byte contiguous sectors, each 256 rows high. Two sectors make 64 KiB.
static CUtensorMap descriptor(CUdeviceptr ptr, int m, int k) {
    CUtensorMap t{};
    cuuint64_t shape[] = {64, unsigned(m), unsigned(k / 64)};
    cuuint64_t pitch[] = {unsigned(2 * k), 128};
    cuuint32_t box[] = {64, 256, 2}, step[] = {1, 1, 1};
    CUDA(cuTensorMapEncodeTiled(&t, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3,
        reinterpret_cast<void*>(ptr), shape, pitch, box, step,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return t;
}

// Three independent warps issue TMA loads and bulk stores. One block occupies
// one SM. No compute CTAs or receiver work are needed to observe backpressure.
template<bool Relaxed>
__global__ void produce(const __grid_constant__ CUtensorMap src,
                        const __grid_constant__ CUtensorMap dst,
                        int* counters, int row0, int rows, int cols, int c) {
    int producer = int(blockIdx.x) - (int(gridDim.x) - c);
    if (producer < 0) return;
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ unsigned long long state[workers];
    int w = threadIdx.x / 32;
    if (threadIdx.x % 32 != 0) return;
    unsigned bar = __cvta_generic_to_shared(&state[w]);
    unsigned buf = __cvta_generic_to_shared(data + w * tile);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                 "fence.proxy.async.shared::cta;" :: "r"(bar) : "memory");
    int stride = workers * c;
    unsigned phase = 0;
    for (int b = workers * producer + w; b < rows * cols; b += stride) {
        int row = row0 + b / cols, col = b % cols;
        asm volatile(
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 65536;\n"
            "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
            " [%1], [%2, {0,%3,%4}], [%0];\n"
            "{.reg .pred done;\n"
            "poll: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %5;\n"
            "@!done bra poll;}\n"
            "fence.proxy.async.shared::cta;\n"
            "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"
            " [%6, {0,%3,%4}], [%1];\n"
            "cp.async.bulk.commit_group;\n"
            "cp.async.bulk.wait_group 0;"
            :: "r"(bar), "r"(buf), "l"(&src), "r"(256 * row), "r"(2 * col),
               "r"(phase), "l"(&dst) : "memory");
        phase ^= 1;
        // Signal only the last contribution from this worker to this row.
        if (col + stride >= cols) {
            if constexpr (Relaxed)
                asm volatile("multimem.red.relaxed.sys.global.add.s32 [%0], 1;"
                             :: "l"(counters + row) : "memory");
            else
                asm volatile("multimem.red.release.sys.global.add.s32 [%0], 1;"
                             :: "l"(counters + row) : "memory");
        }
    }
}

__device__ inline unsigned long long tick() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Separate from row signals. A monotone gate avoids reusing a reset flag.
// Poll only local memory. Abort invalid windows instead of spinning forever.
__global__ void finish(int* mc, int* local, int target) {
    if (threadIdx.x) return;
    asm volatile("multimem.red.release.sys.global.add.s32 [%0], 1;\n"
                 "fence.proxy.alias;" :: "l"(mc + gate) : "memory");
    auto start = tick();
    for (;;) {
        int n;
        asm volatile("ld.acquire.sys.global.s32 %0, [%1];"
                     : "=r"(n) : "l"(local + gate) : "memory");
        if (n >= target) return;
        if (tick() - start > 1000000000ull) { local[timeout_flag] = 1; return; }
    }
}

// Every position has a deterministic pair of finite BF16 bit patterns.
// Each rank starts with zeros outside its shard. Verify all bytes after timing.
__device__ unsigned pattern(unsigned i) {
    unsigned x = (i + 37u) * 2654435761u;
    x ^= x >> 16;
    return (x & 0x83ff83ffu) | 0x3c003c00u;
}
template<bool Verify>
__global__ void payload(unsigned* ptr, unsigned words, int rank, int p, int* err) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += blockDim.x * gridDim.x) {
        if constexpr (Verify) {
            if (ptr[i] != pattern(i)) atomicAdd(err, 1);
        } else ptr[i] = (i / (words / p) == rank) ? pattern(i) : 0;
    }
}

struct Device {
    CUmemGenericAllocationHandle physical{};
    CUdeviceptr addr{};
    int* local{};
    cudaStream_t stream{};
    cudaEvent_t begin{}, end{};
    cudaDeviceProp prop{};
    CUtensorMap src{}, dst{};
};

static CUdeviceptr map_memory(CUmemGenericAllocationHandle handle, size_t bytes,
                              CUmemAccessDesc* access, size_t n) {
    CUdeviceptr ptr;
    CUDA(cuMemAddressReserve(&ptr, bytes, 0, 0, 0));
    CUDA(cuMemMap(ptr, bytes, 0, handle, 0));
    CUDA(cuMemSetAccess(ptr, bytes, access, n));
    return ptr;
}
static void unmap(CUdeviceptr ptr, size_t bytes) {
    CUDA(cuMemUnmap(ptr, bytes));
    CUDA(cuMemAddressFree(ptr, bytes));
}

int main(int argc, char** argv) {
    bool diag = false, compact = false;
    int cluster = 0;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--diagnostic") diag = true;
        else if (arg == "--compact") compact = true;
        else if (arg == "--cluster=1") cluster = 1;
        else if (arg == "--cluster=2") cluster = 2;
        else {
            std::fprintf(stderr,"usage: multicast [--diagnostic] [--compact] [--cluster=1|2]\n");
            return 2;
        }
    }
    CUDA(cuInit(0));
    int p;
    CUDA(cudaGetDeviceCount(&p));
    if (p != 2 && p != 4 && p != 8) {
        std::fprintf(stderr,"Expose exactly 2, 4 or 8 GPUs via CUDA_VISIBLE_DEVICES\n");
        return 2;
    }
    std::vector<Device> d(p);
    std::vector<CUmemAccessDesc> access(p);
    CUmulticastObjectProp team{};
    team.numDevices = p;
    team.size = data_bytes + 8192;
    size_t gran;
    CUDA(cuMulticastGetGranularity(&gran, &team, CU_MULTICAST_GRANULARITY_MINIMUM));
    std::vector<CUmemAllocationProp> backing(p);
    for (int r = 0; r < p; ++r) {
        CUDA(cudaSetDevice(r));
        Device& a = d[r];
        CUDA(cudaGetDeviceProperties(&a.prop, r));
        int supported = 0;
        CUDA(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, r));
        if (!supported || a.prop.multiProcessorCount < 64 ||
            a.prop.sharedMemPerBlockOptin < workers * tile ||
            std::string(a.prop.name) != d[0].prop.name) {
            std::fprintf(stderr,"rank %d incompatible with this multicast sweep\n",r);
            return 2;
        }
        CUDA(cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking));
        CUDA(cudaEventCreate(&a.begin));
        CUDA(cudaEventCreate(&a.end));
        CUDA(cudaFuncSetAttribute(produce<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, workers * tile));
        CUDA(cudaFuncSetAttribute(produce<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, workers * tile));
        cudaFuncAttributes attr;
        CUDA(cudaFuncGetAttributes(&attr, finish));
        backing[r].type = CU_MEM_ALLOCATION_TYPE_PINNED;
        backing[r].location = {CU_MEM_LOCATION_TYPE_DEVICE, r};
        access[r].location = backing[r].location;
        access[r].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        size_t g;
        CUDA(cuMemGetAllocationGranularity(&g, &backing[r], CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        gran = std::lcm(gran, g);
    }
    if (!cluster) cluster = (d[0].prop.major >= 10 ? 2 : 1);
    if (d[0].prop.multiProcessorCount % cluster) return 2;
    size_t bytes = team.size = (team.size + gran - 1) / gran * gran;
    CUmemGenericAllocationHandle group;
    CUDA(cuMulticastCreate(&group, &team));
    for (int r = 0; r < p; ++r) CUDA(cuMulticastAddDevice(group, r));
    for (int r = 0; r < p; ++r) {
        auto& a = d[r];
        CUDA(cudaSetDevice(r));
        CUDA(cuMemCreate(&a.physical, bytes, &backing[r], 0));
        CUDA(cuMulticastBindMem(group, 0, a.physical, 0, bytes, 0));
        a.addr = map_memory(a.physical, bytes, &access[r], 1);
        a.local = reinterpret_cast<int*>(a.addr + data_bytes);
    }
    auto alias = map_memory(group, bytes, access.data(), p);
    int* mc = reinterpret_cast<int*>(alias + data_bytes);
    auto sync = [&]() {
        for (int r = 0; r < p; ++r) {
            CUDA(cudaSetDevice(r));
            CUDA(cudaStreamSynchronize(d[r].stream));
        }
    };
    std::vector<Trial> plan;
    if (!diag) {
        for (int m : {8192,16384}) plan.push_back({m,4096,64,false});
        for (int c : {2,4,6,8,16,64}) plan.push_back({32768,2048,c,false});
    } else {
        for (int c : {4,6,8}) for (bool relax : {false,true})
            plan.push_back({32768,2048,c,relax});
    }
    std::puts("rep,M,K,c,ordering,P,rank,gpu,uuid,warmup,iters,l2_state,dtype,timing,us,bad_words,bad_rows,gate_count,timeout,cluster,grid_ctas");
    for (int rep = 1; rep <= 5; ++rep) {
        std::mt19937 rng(122800 + rep);
        std::shuffle(plan.begin(), plan.end(), rng);
        for (auto t : plan) {
            if (std::ifstream("STOP")) return 77;
            const int grid = compact ? t.c : d[0].prop.multiProcessorCount;
            const int rows = t.m / (256 * p), cols = t.k / 128;
            unsigned words = t.m * t.k / 2;
            for (int r = 0; r < p; ++r) {
                Device& a = d[r];
                CUDA(cudaSetDevice(r));
                a.src = descriptor(a.addr, t.m, t.k);
                a.dst = descriptor(alias, t.m, t.k);
                CUDA(cudaMemsetAsync(a.local, 0, 8192, a.stream));
                payload<false><<<512,256,0,a.stream>>>(reinterpret_cast<unsigned*>(a.addr), words, r, p, nullptr);
                CUDA(cudaGetLastError());
            }
            sync();
            for (int i = 0; i < warm + iters; ++i) {
                if (i == warm) {
                    sync();
                    for (int r = 0; r < p; ++r) {
                        CUDA(cudaSetDevice(r));
                        CUDA(cudaEventRecord(d[r].begin, d[r].stream));
                    }
                }
                for (int r = 0; r < p; ++r) {
                    Device& a = d[r];
                    CUDA(cudaSetDevice(r));
                    auto fn = t.relaxed ? produce<true> : produce<false>;
                    cudaLaunchConfig_t cfg{};
                    cudaLaunchAttribute attr{};
                    cfg.gridDim = dim3(grid);
                    cfg.blockDim = dim3(workers * 32);
                    cfg.dynamicSmemBytes = workers * tile;
                    cfg.stream = a.stream;
                    if (cluster > 1) {
                        attr.id = cudaLaunchAttributeClusterDimension;
                        attr.val.clusterDim = {unsigned(cluster),1,1};
                        cfg.attrs = &attr;
                        cfg.numAttrs = 1;
                    }
                    CUDA(cudaLaunchKernelEx(&cfg, fn, a.src, a.dst, mc, r*rows, rows, cols, t.c));
                    CUDA(cudaGetLastError());
                    finish<<<1,32,0,a.stream>>>(mc, a.local, (i+1)*p);
                    CUDA(cudaGetLastError());
                    if (i + 1 == warm + iters) CUDA(cudaEventRecord(a.end, a.stream));
                }
            }
            sync();
            bool failed = false;
            for (int r = 0; r < p; ++r) {
                Device& a = d[r];
                CUDA(cudaSetDevice(r));
                payload<true><<<512,256,0,a.stream>>>(reinterpret_cast<unsigned*>(a.addr), words, r, p, a.local+bad_words);
                CUDA(cudaGetLastError());
            }
            sync();
            for (int r = 0; r < p; ++r) {
                Device& a = d[r];
                CUDA(cudaSetDevice(r));
                float ms;
                CUDA(cudaEventElapsedTime(&ms, a.begin, a.end));
                int h[bad_words+1];
                CUDA(cudaMemcpy(h, a.local, sizeof(h), cudaMemcpyDeviceToHost));
                int bad = 0;
                for (int j = 0; j < rows * p; ++j)
                    bad += (h[j] != (warm + iters) * std::min(workers * t.c, cols));
                failed |= bad || h[bad_words] || h[timeout_flag] || h[gate] != p * (warm + iters);
                std::printf("%d,%d,%d,%d,%s,%d,%d,%s,GPU-",rep,t.m,t.k,t.c,
                            t.relaxed ? "relaxed" : "release",p,r,a.prop.name);
                for (int j = 0; j < 16; ++j) {
                    if (j == 4 || j == 6 || j == 8 || j == 10) std::putchar('-');
                    std::printf("%02x", static_cast<unsigned char>(a.prop.uuid.bytes[j]));
                }
                std::printf(",%d,%d,reuse,BF16,CUDA_event,%.8f,%d,%d,%d,%d,%d,%d\n",warm,iters,
                            1000.*ms/iters,h[bad_words],bad,h[gate],h[timeout_flag],cluster,grid);
            }
            std::fflush(stdout);
            if (failed) { std::fprintf(stderr,"data, counter or barrier check failed\n"); return 1; }
        }
    }
    unmap(alias, bytes);
    for (int r = 0; r < p; ++r) {
        CUDA(cudaSetDevice(r));
        CUDA(cuMulticastUnbind(group, r, 0, bytes));
        unmap(d[r].addr, bytes);
        CUDA(cuMemRelease(d[r].physical));
        CUDA(cudaEventDestroy(d[r].begin));
        CUDA(cudaEventDestroy(d[r].end));
        CUDA(cudaStreamDestroy(d[r].stream));
    }
    CUDA(cuMemRelease(group));
}

// Read bandwidth over a working set of a given size. The blocks read the whole set repeatedly, so the
// bandwidth falls when the set no longer fits in the L2. Arguments: one or more sizes in units of 128 KiB.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

constexpr int THREADS = 256, UNROLL = 16;
constexpr size_t LOADS = size_t(1) << 29;          // 4-byte loads per launch: 2 GiB
constexpr int WARMUP = 200, TIMED = 200;

__global__ void read_set(const int *x, int *sink, int n) {
    const int *p = x + int((size_t(THREADS) * UNROLL * blockIdx.x + threadIdx.x) % n);
    int sum = 0, r[UNROLL];
    #pragma unroll
    for (int i = 0; i < UNROLL; ++i)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
        asm volatile("ld.global.b32 %0, [%1];" : "=r"(r[i]) : "l"(p + THREADS * i));           // A100: ld.global.cg always goes to the side of the address
#else
        asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(r[i]) : "l"(p + THREADS * i));
#endif
    #pragma unroll
    for (int i = 0; i < UNROLL; ++i) sum += r[i];
    if (sum) *sink = sum;                           // keeps the loads, never true: the set is zero
}

int main(int argc, char **argv) {
    for (int a = 1; a < argc; ++a) {
        const long units = std::atol(argv[a]);
        if (units <= 0 || units > 8191) { std::fprintf(stderr, "bad size %s\n", argv[a]); return 1; }
        const int n = int(units << 17) / 4;
        int *x, *sink;
        CHECK(cudaMalloc(&x, size_t(n) * 4)); CHECK(cudaMalloc(&sink, 4)); CHECK(cudaMemset(x, 0, size_t(n) * 4));
        const int grid = int(LOADS / (THREADS * UNROLL));
        cudaEvent_t t0, t1;
        CHECK(cudaEventCreate(&t0)); CHECK(cudaEventCreate(&t1));
        for (int i = 0; i < WARMUP; ++i) read_set<<<grid, THREADS>>>(x, sink, n);
        CHECK(cudaEventRecord(t0));
        for (int i = 0; i < TIMED; ++i) read_set<<<grid, THREADS>>>(x, sink, n);
        CHECK(cudaEventRecord(t1)); CHECK(cudaEventSynchronize(t1)); CHECK(cudaGetLastError());
        float ms; CHECK(cudaEventElapsedTime(&ms, t0, t1));
        std::printf("%.4f,%.3f\n", units / 8.0, LOADS * 4.0 * TIMED / ms * 1e-6);
        std::fflush(stdout);
        CHECK(cudaFree(x)); CHECK(cudaFree(sink)); CHECK(cudaEventDestroy(t0)); CHECK(cudaEventDestroy(t1));
    }
}

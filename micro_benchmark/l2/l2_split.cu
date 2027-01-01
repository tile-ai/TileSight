// Two halves of an L2 (A100: 2 x 20 MiB): which SM is on which side, where a line is kept after a read, and how much fits.
// Only latencies, no hardware counters. One thread on one SM follows a pointer chain in random order (every line once) and records clock64 per hop.
//   1 sides     cold latency of the same lines from every SM: an SM is on the side of SM A if it finds the same lines fast
//   2 copies    after an L2 flush, one SM reads 1024 lines with one kind of load. Then another SM times them: is there a copy on its side?
//   3 capacity  after a flush, the SMs of side A, of side B, or of both read W MiB three times. Then SM A times 4096 random lines of the set.
// Kinds of load: 0 ld.global   1 ld.global.cg   2 cp.async.cg (CUTLASS on the A100).  Output: JSON lines, read by l2_split.py.
// usage: l2_split OUT.jsonl [--rep N] [--quick] [--force]      --force: go on without two sides (one L2, for a test of step 3)
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
typedef unsigned long long u64;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
constexpr int MAXHOP = 4096, SMEM = 96 * 1024, THREADS = 256;      // 96 KiB: more than half of an SM, so one CTA per SM
constexpr u64 PAGE = 2ull << 20, LINE = 128;

__device__ __forceinline__ unsigned smid() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
template <int L> __device__ __forceinline__ u64 load8(const char *p) {
    u64 v;
    if constexpr (L == 1) asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    else asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void cp16(void *smem, const void *p) {
    unsigned a = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(p) : "memory");
}
__device__ __forceinline__ void cpwait() { asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory"); }

__global__ void who(unsigned *out) { extern __shared__ unsigned char pad[]; if (threadIdx.x == 0) { pad[0] = 0; out[blockIdx.x] = smid(); } }
__global__ void set_chain(char *base, const u64 *order, int n) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) *(u64 *)(base + order[k]) = order[(k + 1) % n];
}
__global__ void flush_l2(const int4 *p, size_t n, int4 *out) {
    int4 a = make_int4(0, 0, 0, 0);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { int4 v = __ldcg(p + i); a.x ^= v.x; a.y ^= v.y; a.z ^= v.z; a.w ^= v.w; }
    if (a.x == 0x7fffffff && a.y == 0x7fffffff) out[0] = a;      // never true, keeps the loads
}
// one thread of SM target reads the given lines once, n times over
template <int L> __global__ void touch(const char *base, const u64 *offs, int n, int times, unsigned target, u64 *sink) {
    extern __shared__ __align__(16) unsigned char sm[];
    if (threadIdx.x != 0 || smid() != target) return;
    u64 s = 0;
    for (int t = 0; t < times; ++t)
        for (int i = 0; i < n; ++i) {
            if constexpr (L == 2) { cp16(sm + 16 * (i % 64), base + offs[i]); cpwait(); s += *(volatile u64 *)(sm + 16 * (i % 64)); }
            else s += load8<L>(base + offs[i]);
        }
    *sink = s;
}
// the SMs of the active sides read [0, bytes), every 16-byte word once per side and pass
template <int L> __global__ void stream(const char *base, size_t bytes, const int *side, const int *rank, const int *count, int active, int passes, u64 *sink) {
    extern __shared__ __align__(16) unsigned char sm[];
    unsigned id = smid(); int s = side[id];
    if (s < 0 || !((active >> s) & 1)) return;
    size_t step = (size_t)count[s] * blockDim.x * 16, first = ((size_t)rank[id] * blockDim.x + threadIdx.x) * 16;
    u64 a = 0;
    for (int p = 0; p < passes; ++p) {
        for (size_t o = first; o < bytes; o += step) {
            if constexpr (L == 2) { cp16(sm + 16 * threadIdx.x, base + o); cpwait(); a += *(volatile u64 *)(sm + 16 * threadIdx.x); }
            else if constexpr (L == 1) { uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(base + o) : "memory"); a += v.x ^ v.z; }
            else { uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(base + o) : "memory"); a += v.x ^ v.z; }
        }
        __syncthreads();
    }
    if (a == 0x123456789abcdefull) *sink = a;
}
template <int L> __global__ void chase(const char *base, u64 start, int n, unsigned target, int *lat, u64 *nxt, u64 *ok) {
    extern __shared__ u64 s_nxt[];
    int *s_lat = (int *)(s_nxt + MAXHOP);
    if (threadIdx.x != 0 || smid() != target) return;
    u64 off = start;
    for (int i = 0; i < n; ++i) {
        long long t0 = clock64();
        u64 v = load8<L>(base + off);
        s_nxt[i] = v;                                  // needs v, so the next clock read comes after the data
        long long t1 = clock64();
        s_lat[i] = (int)(t1 - t0); off = v;
    }
    for (int i = 0; i < n; ++i) { lat[i] = s_lat[i]; nxt[i] = s_nxt[i]; }
    *ok = 1;
}

static FILE *out;
static int nsm; static size_t probe_bytes, flush_bytes, l2;
static char *probe; static int4 *fl, *flout; static int *dlat; static u64 *dnxt, *dok, *doff, *dtlb, *dsink; static int *dside, *drank, *dcount;
static std::vector<unsigned> sms; static std::vector<u64> chain;
static void done() { CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); }
static void flush() { flush_l2<<<nsm * 4, 256>>>(fl, flush_bytes / 16, flout); done(); }
static void set(std::vector<u64> offs, unsigned seed) {
    std::mt19937_64 rng(seed); std::shuffle(offs.begin(), offs.end(), rng); chain = offs;
    CK(cudaMemcpy(doff, offs.data(), offs.size() * 8, cudaMemcpyHostToDevice));
    set_chain<<<((int)offs.size() + 255) / 256, 256>>>(probe, doff, (int)offs.size()); done();
}
static void tlb(unsigned sm) {                       // one line per 2 MiB page that is never in a chain
    u64 hi = *std::max_element(chain.begin(), chain.end()); std::vector<u64> p;
    for (u64 g = 0; g <= hi; g += PAGE) p.push_back(g + PAGE - LINE);
    CK(cudaMemcpy(dtlb, p.data(), p.size() * 8, cudaMemcpyHostToDevice));
    touch<1><<<nsm, 32, SMEM>>>(probe, dtlb, (int)p.size(), 1, sm, dsink); done();
}
static std::vector<int> timed(unsigned sm, int L) {
    int n = (int)chain.size(); CK(cudaMemset(dok, 0, 8));
    if (L == 1) chase<1><<<nsm, 32, SMEM>>>(probe, chain[0], n, sm, dlat, dnxt, dok); else chase<0><<<nsm, 32, SMEM>>>(probe, chain[0], n, sm, dlat, dnxt, dok);
    done();
    std::vector<int> lat(n); std::vector<u64> nxt(n); u64 ok;
    CK(cudaMemcpy(lat.data(), dlat, n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(nxt.data(), dnxt, n * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&ok, dok, 8, cudaMemcpyDeviceToHost));
    if (ok != 1) { fprintf(stderr, "SM %u did not run\n", sm); exit(3); }
    for (int i = 0; i < n; ++i) if (nxt[i] != chain[(i + 1) % n]) { fprintf(stderr, "wrong value at hop %d\n", i); exit(4); }
    return lat;
}
static void fill_lines(unsigned sm, int L, int times) {
    int n = (int)chain.size(); auto k = L == 0 ? touch<0> : L == 1 ? touch<1> : touch<2>;
    k<<<nsm, 32, SMEM>>>(probe, doff, n, times, sm, dsink); done();
}
static void fill_set(size_t bytes, int L, int active, int passes) {
    auto k = L == 0 ? stream<0> : L == 1 ? stream<1> : stream<2>;
    k<<<nsm, THREADS, SMEM>>>(probe, bytes, dside, drank, dcount, active, passes, dsink); done();
}
static void emit(const std::string &head, const std::vector<int> &v) {
    fprintf(out, "{%s,\"cycles\":[", head.c_str());
    for (size_t i = 0; i < v.size(); ++i) fprintf(out, "%s%d", i ? "," : "", v[i]);
    fprintf(out, "]}\n"); fflush(out);
}
template <class... A> static std::string fmt(const char *f, A... a) { char b[512]; snprintf(b, sizeof b, f, a...); return b; }
static std::vector<u64> sample(size_t bytes, int n, unsigned seed) {       // n different lines, never the last line of a page
    std::mt19937_64 rng(seed); std::vector<u64> v; std::vector<char> used(bytes / LINE, 0);
    while ((int)v.size() < n) { u64 i = rng() % (bytes / LINE); if (used[i] || i % (PAGE / LINE) == PAGE / LINE - 1) continue; used[i] = 1; v.push_back(i * LINE); }
    return v;
}
// two levels of cold latency: 2-means without the slowest 5%; returns the gap, and the threshold in thr
static double two_levels(std::vector<int> v, double &thr, double &frac) {
    std::sort(v.begin(), v.end()); v.resize(v.size() * 95 / 100);
    double a = v[v.size() / 10], b = v[v.size() * 9 / 10]; size_t na = 0;
    for (int it = 0; it < 50; ++it) { double t = (a + b) / 2, sa = 0, sb = 0; size_t nb = 0; na = 0; for (int x : v) if (x < t) { sa += x; ++na; } else { sb += x; ++nb; } if (!na || !nb) break; a = sa / na; b = sb / nb; }
    thr = (a + b) / 2; frac = double(na) / v.size(); return b - a;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: l2_split OUT.jsonl [--rep N] [--quick] [--force]\n"); return 2; }
    int rep = 3; bool quick = false, force = false;
    for (int i = 2; i < argc; ++i) { std::string s = argv[i]; if (s == "--quick") quick = true; else if (s == "--force") force = true; else if (s == "--rep" && i + 1 < argc) rep = atoi(argv[++i]); else return 2; }
    out = fopen(argv[1], "w"); if (!out) { perror(argv[1]); return 1; }
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); nsm = p.multiProcessorCount; l2 = p.l2CacheSize;
    probe_bytes = ((l2 * 7 / 4 + PAGE - 1) / PAGE) * PAGE; flush_bytes = std::max<size_t>(2ull << 30, l2 * 16);
    fprintf(out, "{\"kind\":\"device\",\"name\":\"%s\",\"sm_count\":%d,\"l2_bytes\":%zu,\"arch\":\"sm_%d%d\",\"rep\":%d}\n", p.name, nsm, l2, p.major, p.minor, rep);
    CK(cudaMalloc(&probe, probe_bytes)); CK(cudaMemset(probe, 0, probe_bytes)); CK(cudaMalloc(&fl, flush_bytes)); CK(cudaMemset(fl, 0, flush_bytes)); CK(cudaMalloc(&flout, 16));
    CK(cudaMalloc(&dlat, MAXHOP * 4)); CK(cudaMalloc(&dnxt, MAXHOP * 8)); CK(cudaMalloc(&dok, 8)); CK(cudaMalloc(&doff, MAXHOP * 8)); CK(cudaMalloc(&dtlb, MAXHOP * 8)); CK(cudaMalloc(&dsink, 8));
    CK(cudaMalloc(&dside, 4096 * 4)); CK(cudaMalloc(&drank, 4096 * 4)); CK(cudaMalloc(&dcount, 8));
    auto big = [](auto *k) { CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM)); };       // the default limit is 48 KiB
    big(who); big(touch<0>); big(touch<1>); big(touch<2>); big(stream<0>); big(stream<1>); big(stream<2>); big(chase<0>); big(chase<1>);
    unsigned *dw; CK(cudaMalloc(&dw, nsm * 4)); who<<<nsm, 32, SMEM>>>(dw); done();
    sms.resize(nsm); CK(cudaMemcpy(sms.data(), dw, nsm * 4, cudaMemcpyDeviceToHost)); std::sort(sms.begin(), sms.end());
    if (std::unique(sms.begin(), sms.end()) != sms.end()) { fprintf(stderr, "an SM got two CTAs\n"); return 5; }

    // 1 sides
    set(sample(8ull << 20, 512, 1), 11);
    std::vector<int> ref; double thr = 0, frac = 0, gap = 0; std::vector<unsigned> A, B; bool split = true;
    for (unsigned sm : sms) {
        flush(); tlb(sm); std::vector<int> v = timed(sm, 0); double t, f, g = two_levels(v, t, f);
        if (ref.empty()) { ref = v; thr = t; frac = f; gap = g; split = g > 60 && f > 0.25 && f < 0.75; }
        int same = 0; for (size_t i = 0; i < v.size(); ++i) same += (v[i] < t) == (ref[i] < thr);
        emit(fmt("\"kind\":\"side\",\"sm\":%u,\"threshold\":%.1f,\"gap\":%.1f,\"agree\":%d", sm, t, g, same), v);
        if (split) { if (same >= 410) A.push_back(sm); else if (same <= 102) B.push_back(sm); }
    }
    if (split && (B.size() < 8 || A.size() + B.size() != sms.size())) { fprintf(stderr, "sides not clear: %zu and %zu of %zu SMs\n", A.size(), B.size(), sms.size()); split = false; }
    if (!split) {
        fprintf(stderr, "no two sides (gap %.0f cycles, fast share %.2f)%s\n", gap, frac, force ? ", --force: SMs are split by parity" : "");
        if (!force) { fclose(out); return 6; }
        A.clear(); B.clear(); for (unsigned sm : sms) (sm & 1 ? B : A).push_back(sm);
    }
    fprintf(out, "{\"kind\":\"sides\",\"split\":%s,\"A\":[", split ? "true" : "false"); for (size_t i = 0; i < A.size(); ++i) fprintf(out, "%s%u", i ? "," : "", A[i]);
    fprintf(out, "],\"B\":["); for (size_t i = 0; i < B.size(); ++i) fprintf(out, "%s%u", i ? "," : "", B[i]); fprintf(out, "]}\n");
    fprintf(stderr, "sides: %zu and %zu SMs, gap %.0f cycles\n", A.size(), B.size(), gap);
    { std::vector<int> side(4096, -1), rank(4096, 0); int cnt[2] = {(int)A.size(), (int)B.size()};
      for (int i = 0; i < cnt[0]; ++i) { side[A[i]] = 0; rank[A[i]] = i; } for (int i = 0; i < cnt[1]; ++i) { side[B[i]] = 1; rank[B[i]] = i; }
      CK(cudaMemcpy(dside, side.data(), 4096 * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(drank, rank.data(), 4096 * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dcount, cnt, 8, cudaMemcpyHostToDevice)); }
    const unsigned a1 = A[0], a2 = A[A.size() / 2], b1 = B[0], b2 = B[B.size() / 2];

    // 2 copies
    for (int r = 0; r < rep; ++r) {
        set(sample(4ull << 20, 1024, 100 + r), 200 + r);
        for (unsigned s : {a2, b2}) { flush(); tlb(s); emit(fmt("\"kind\":\"copy_cold\",\"rep\":%d,\"side\":\"%s\",\"sm\":%u", r, s == a2 ? "A" : "B", s), timed(s, 0)); }
        for (int L = 0; L < 3; ++L) for (int times : {1, 4}) for (unsigned f : {a1, b1}) for (unsigned s : {a2, b2}) for (int T = 0; T < 2; ++T) {
            flush(); tlb(f); fill_lines(f, L, times); tlb(s);
            emit(fmt("\"kind\":\"copy\",\"rep\":%d,\"fill\":%d,\"times\":%d,\"fill_side\":\"%s\",\"side\":\"%s\",\"timed_with\":%d", r, L, times, f == a1 ? "A" : "B", s == a2 ? "A" : "B", T), timed(s, T));
        }
    }
    fprintf(stderr, "copies done\n");

    // 3 capacity, sizes in 1/40 of the L2 (MiB on the A100)
    std::vector<int> parts = quick ? std::vector<int>{10, 20, 30, 40, 50, 60} : std::vector<int>{4, 8, 12, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 48, 52, 56, 60, 66};
    for (int r = 0; r < (quick ? 1 : rep); ++r) for (int q : parts) {
        size_t bytes = l2 / 40 * q; bytes -= bytes % 65536;
        set(sample(bytes, MAXHOP, 1000 + q + 100 * r), 2000 + q + 100 * r);
        for (unsigned s : {a2, b2}) { flush(); tlb(s); emit(fmt("\"kind\":\"cap_cold\",\"rep\":%d,\"bytes\":%zu,\"side\":\"%s\"", r, bytes, s == a2 ? "A" : "B"), timed(s, 0)); }
        for (int L = 0; L < 3; ++L) for (int act : {1, 2, 3}) { flush(); tlb(a2); fill_set(bytes, L, act, 3); emit(fmt("\"kind\":\"cap\",\"rep\":%d,\"bytes\":%zu,\"fill\":%d,\"active\":\"%s\",\"side\":\"A\"", r, bytes, L, act == 1 ? "A" : act == 2 ? "B" : "AB"), timed(a2, 0)); }
    }
    fprintf(out, "{\"kind\":\"done\"}\n"); fclose(out); fprintf(stderr, "capacity done\n");
}

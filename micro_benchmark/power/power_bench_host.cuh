#pragma once
// Host side of the power microbenchmarks. The file that includes it defines the two functions below for its tensor kernels.
static int init_tensor(int big);                                                            // shared memory of the kernels, -1: error
struct Params;
static int launch_tensor(int kind, int grid, int block, int smem, const Params& p);         // -1: error, 1: unknown kind

static int g_sms = 0;
static uint32_t* g_pool = nullptr;
static long long g_pool_words = 0;
static uint4* g_buf = nullptr;
static long long g_buf_bytes = 0;
static float* g_sink = nullptr;
static Rec* g_rec = nullptr;
static long long g_rec_cap = 0;
static char g_err[512];
#ifdef POWER_BENCH_B200
static int g_valid_a = 0, g_valid_b = 0;

// tile padding of the tcgen05 kinds (Params.valid_a / valid_b) for the following pb_run calls; 0 = no padding
extern "C" int pb_set_pad(int valid_a, int valid_b) {
  g_valid_a = valid_a;
  g_valid_b = valid_b;
  return 0;
}
#endif

#define CK(x)                                                                        \
  do {                                                                               \
    cudaError_t e_ = (x);                                                            \
    if (e_ != cudaSuccess) {                                                         \
      snprintf(g_err, sizeof(g_err), "%s:%d %s", __FILE__, __LINE__, cudaGetErrorString(e_)); \
      return -1;                                                                     \
    }                                                                                \
  } while (0)

extern "C" const char* pb_error() { return g_err; }

extern "C" int pb_init(int dev) {
  CK(cudaSetDevice(dev));
  CK(cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, dev));
  CK(cudaMalloc(&g_sink, 16 << 20));   // also the C tiles of the GEMM-like kernels on the B200
  int optin = 0;   // opt-in maximum of shared memory per block (227 KiB on sm_90), minus room for static smem
  CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  const int big = optin - 2048;
  if (init_tensor(big)) return -1;
  CK(cudaFuncSetAttribute(k_lds, cudaFuncAttributeMaxDynamicSharedMemorySize, big));
  CK(cudaFuncSetAttribute(k_gmem, cudaFuncAttributeMaxDynamicSharedMemorySize, big));
  CK(cudaFuncSetAttribute(k_ffma, cudaFuncAttributeMaxDynamicSharedMemorySize, big));
  CK(cudaFuncSetAttribute(k_sfu, cudaFuncAttributeMaxDynamicSharedMemorySize, big));
  CK(cudaFuncSetAttribute(k_sleep, cudaFuncAttributeMaxDynamicSharedMemorySize, big));
  CK(cudaFuncSetAttribute(k_tma, cudaFuncAttributeMaxDynamicSharedMemorySize, big));
  CK(cudaFuncSetAttribute(k_cuda_ops, cudaFuncAttributeMaxDynamicSharedMemorySize, big));
  CK(cudaFuncSetAttribute(k_sts, cudaFuncAttributeMaxDynamicSharedMemorySize, big));
  return g_sms;
}

extern "C" int pb_set_pool(const void* host, long long bytes) {
  if (g_pool) CK(cudaFree(g_pool));
  CK(cudaMalloc(&g_pool, bytes));
  CK(cudaMemcpy(g_pool, host, bytes, cudaMemcpyHostToDevice));
  g_pool_words = bytes / 4;
  return 0;
}

// Global buffer of `bytes`, filled by tiling the current pool (so its content has the pool's distribution).
extern "C" int pb_alloc_buf(long long bytes) {
  if (g_buf && g_buf_bytes != bytes) {
    CK(cudaFree(g_buf));
    g_buf = nullptr;
  }
  if (!g_buf) CK(cudaMalloc(&g_buf, bytes));
  g_buf_bytes = bytes;
  long long pool_bytes = g_pool_words * 4;
  for (long long o = 0; o < bytes; o += pool_bytes) {
    long long n = (bytes - o < pool_bytes) ? (bytes - o) : pool_bytes;
    CK(cudaMemcpy(reinterpret_cast<char*>(g_buf) + o, g_pool, n, cudaMemcpyDeviceToDevice));
  }
  CK(cudaDeviceSynchronize());
  return 0;
}

static double host_now() {
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Launch n_launch kernels back to back on the default stream, then synchronise and copy the
// per-CTA records (n_launch x grid) to rec_out. times_out[0..1] = host time before the first launch
// and after the synchronisation (CLOCK_REALTIME, s).
extern "C" int pb_run(int kind, int grid, int block, int smem, long long iters, int gap, int chunk,
                      long long ws_bytes, int n_launch, void* rec_out, double* times_out, int gap2, int loader_tma) {
  long long need = (long long)n_launch * grid;
  if (need > g_rec_cap) {
    if (g_rec) CK(cudaFree(g_rec));
    CK(cudaMalloc(&g_rec, need * sizeof(Rec)));
    g_rec_cap = need;
  }
  Params p;
  p.kind = kind;
  p.iters = iters;
  p.gap = gap;
  p.gap2 = gap2;
  p.loader_tma = loader_tma;
  p.chunk = chunk > 0 ? chunk : 1;
  p.pool = g_pool;
  p.pool_words = g_pool_words;
  p.buf = g_buf;
  p.ws_vec = ws_bytes / 16;
  p.sink = g_sink;
  p.rec = g_rec;
#ifdef POWER_BENCH_B200
  p.valid_a = g_valid_a;
  p.valid_b = g_valid_b;
#endif
  times_out[0] = host_now();
  for (int l = 0; l < n_launch; ++l) {
    p.launch_idx = l;
    switch (kind) {
      case K_SLEEP:
      case K_SPIN: k_sleep<<<grid, block, smem>>>(p); break;
      case K_FFMA: k_ffma<<<grid, block, smem>>>(p); break;
      case K_SFU: k_sfu<<<grid, block, smem>>>(p); break;
      case K_LDS: k_lds<<<grid, block, smem>>>(p); break;
      case K_GLD:
      case K_GST:
      case K_GCOPY: k_gmem<<<grid, block, smem>>>(p); break;
      case K_TMA: k_tma<<<grid, block, smem>>>(p); break;
      case K_FADD:
      case K_FMNMX:
      case K_F2FP: k_cuda_ops<<<grid, block, smem>>>(p); break;
      case K_STS: k_sts<<<grid, block, smem>>>(p); break;
      default: {
        const int r = launch_tensor(kind, grid, block, smem, p);
        if (r == 1) snprintf(g_err, sizeof(g_err), "unknown kind %d", kind);
        if (r) return -1;
      }
    }
  }
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  times_out[1] = host_now();
  CK(cudaMemcpy(rec_out, g_rec, need * sizeof(Rec), cudaMemcpyDeviceToHost));
  return 0;
}

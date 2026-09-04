// CUPTI control for H200 direct-global-store workload calibration.
//
// The nonzero body is defined by the same semantic fields exported by the
// adapter: participating threads, semantic access width, total access count,
// and maximum accesses per thread.  CUDA events are intentionally forbidden;
// cudaProfilerStart/Stop only delimit the external CUPTI activity capture.

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(expr)                                                       \
  do {                                                                         \
    cudaError_t status_ = (expr);                                               \
    if (status_ != cudaSuccess) {                                               \
      throw std::runtime_error(std::string(#expr) + ": " +                    \
                               cudaGetErrorString(status_));                    \
    }                                                                          \
  } while (0)

extern "C" __global__ void h200_transfer_zero_work() {
  unsigned int sink;
  asm volatile("mov.u32 %0, %tid.x;" : "=r"(sink));
}

template <typename Vector>
__device__ __forceinline__ Vector make_value(std::uint32_t seed);

template <>
__device__ __forceinline__ std::uint32_t make_value<std::uint32_t>(
    std::uint32_t seed) {
  return seed;
}

template <>
__device__ __forceinline__ uint2 make_value<uint2>(std::uint32_t seed) {
  return make_uint2(seed, seed ^ 0x9e3779b9U);
}

template <>
__device__ __forceinline__ uint4 make_value<uint4>(std::uint32_t seed) {
  return make_uint4(seed, seed ^ 0x9e3779b9U, seed ^ 0x85ebca6bU,
                    seed ^ 0xc2b2ae35U);
}

template <typename Vector>
__device__ __forceinline__ void direct_store(Vector *output,
                                              std::size_t launch_base,
                                              int participating_threads,
                                              int total_access_count) {
  if (threadIdx.x >= participating_threads) {
    return;
  }
  for (int round = 0;; ++round) {
    int logical = round * participating_threads + threadIdx.x;
    if (logical >= total_access_count) {
      break;
    }
    std::size_t element = launch_base +
                          static_cast<std::size_t>(blockIdx.x) *
                              total_access_count +
                          logical;
    std::uint32_t seed =
        static_cast<std::uint32_t>(blockIdx.x) * 0x27d4eb2dU ^
        static_cast<std::uint32_t>(threadIdx.x) * 0x165667b1U ^
        static_cast<std::uint32_t>(round);
    output[element] = make_value<Vector>(seed);
  }
}

extern "C" __global__ void h200_transfer_store_4b(
    void *output, std::size_t launch_base, int participating_threads,
    int total_access_count) {
  direct_store(static_cast<std::uint32_t *>(output), launch_base,
               participating_threads, total_access_count);
}

extern "C" __global__ void h200_transfer_store_8b(
    void *output, std::size_t launch_base, int participating_threads,
    int total_access_count) {
  direct_store(static_cast<uint2 *>(output), launch_base, participating_threads,
               total_access_count);
}

extern "C" __global__ void h200_transfer_store_16b(
    void *output, std::size_t launch_base, int participating_threads,
    int total_access_count) {
  direct_store(static_cast<uint4 *>(output), launch_base, participating_threads,
               total_access_count);
}

struct Arguments {
  int grid_ctas = 0;
  int block_threads = 0;
  int participating_threads = 0;
  int total_access_count = 0;
  int semantic_access_bytes = 0;
  int requested_residency = 0;
  int warmup = 5;
  int repetitions = 20;
  std::size_t output_budget_bytes = 0;
  std::size_t free_memory_reserve_bytes = 0;
  std::string metadata_output;
};

static int parse_int(const char *value, const char *name) {
  char *end = nullptr;
  long parsed = std::strtol(value, &end, 10);
  if (end == value || *end != '\0' || parsed <= 0 ||
      parsed > 1'000'000'000L) {
    throw std::invalid_argument(std::string("invalid ") + name);
  }
  return static_cast<int>(parsed);
}

static std::size_t parse_size(const char *value, const char *name) {
  char *end = nullptr;
  unsigned long long parsed = std::strtoull(value, &end, 10);
  if (end == value || *end != '\0' || parsed == 0 ||
      parsed > std::numeric_limits<std::size_t>::max()) {
    throw std::invalid_argument(std::string("invalid ") + name);
  }
  return static_cast<std::size_t>(parsed);
}

static Arguments parse_arguments(int argc, char **argv) {
  Arguments result;
  for (int index = 1; index < argc; ++index) {
    std::string option(argv[index]);
    if (index + 1 >= argc) {
      throw std::invalid_argument("missing value for " + option);
    }
    const char *value = argv[++index];
    if (option == "--grid-ctas") {
      result.grid_ctas = parse_int(value, "grid-ctas");
    } else if (option == "--block-threads") {
      result.block_threads = parse_int(value, "block-threads");
    } else if (option == "--participating-threads") {
      result.participating_threads = parse_int(value, "participating-threads");
    } else if (option == "--total-access-count") {
      result.total_access_count = parse_int(value, "total-access-count");
    } else if (option == "--semantic-access-bytes") {
      result.semantic_access_bytes = parse_int(value, "semantic-access-bytes");
    } else if (option == "--requested-resident-ctas-per-sm") {
      result.requested_residency = parse_int(value, "residency");
    } else if (option == "--warmup") {
      result.warmup = parse_int(value, "warmup");
    } else if (option == "--repetitions") {
      result.repetitions = parse_int(value, "repetitions");
    } else if (option == "--output-budget-bytes") {
      result.output_budget_bytes = parse_size(value, "output-budget-bytes");
    } else if (option == "--free-memory-reserve-bytes") {
      result.free_memory_reserve_bytes =
          parse_size(value, "free-memory-reserve-bytes");
    } else if (option == "--metadata-output") {
      result.metadata_output = value;
    } else {
      throw std::invalid_argument("unknown option: " + option);
    }
  }
  if (result.grid_ctas <= 0 || result.block_threads <= 0 ||
      result.participating_threads <= 0 || result.total_access_count <= 0 ||
      result.requested_residency <= 0 || result.output_budget_bytes == 0 ||
      result.free_memory_reserve_bytes == 0 || result.metadata_output.empty()) {
    throw std::invalid_argument("required arguments are missing");
  }
  if (result.block_threads > 1024 ||
      result.participating_threads > result.block_threads ||
      result.total_access_count < result.participating_threads) {
    throw std::invalid_argument("invalid execution/access distribution");
  }
  if (result.semantic_access_bytes != 4 && result.semantic_access_bytes != 8 &&
      result.semantic_access_bytes != 16) {
    throw std::invalid_argument("unsupported semantic-access-bytes");
  }
  if (result.warmup != 5 || result.repetitions != 20) {
    throw std::invalid_argument("frozen capture counts are 5 and 20");
  }
  return result;
}

template <typename Kernel>
static int occupancy(Kernel kernel, int threads, int dynamic_shared_bytes) {
  int blocks = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks, kernel, threads, dynamic_shared_bytes));
  return blocks;
}

template <typename StoreKernel>
static int common_dynamic_shared_bytes(StoreKernel store, int threads,
                                       int requested, int maximum) {
  CUDA_CHECK(cudaFuncSetAttribute(h200_transfer_zero_work,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  maximum));
  CUDA_CHECK(cudaFuncSetAttribute(store,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  maximum));
  for (int bytes = 0; bytes <= maximum; bytes += 256) {
    int zero_blocks = occupancy(h200_transfer_zero_work, threads, bytes);
    int store_blocks = occupancy(store, threads, bytes);
    if (zero_blocks == requested && store_blocks == requested) {
      return bytes;
    }
    if (zero_blocks < requested || store_blocks < requested) {
      break;
    }
  }
  throw std::runtime_error("requested common residency is not realizable");
}

template <typename StoreKernel>
static int run(const Arguments &arguments, const cudaDeviceProp &properties,
               StoreKernel store, const char *symbol) {
  int dynamic_shared_bytes = common_dynamic_shared_bytes(
      store, arguments.block_threads, arguments.requested_residency,
      properties.sharedMemPerBlockOptin);
  int zero_residency = occupancy(h200_transfer_zero_work,
                                 arguments.block_threads, dynamic_shared_bytes);
  int store_residency = occupancy(store, arguments.block_threads,
                                  dynamic_shared_bytes);
  if (zero_residency != arguments.requested_residency ||
      store_residency != arguments.requested_residency) {
    throw std::runtime_error("common occupancy differs from requested");
  }

  std::size_t bytes_per_cta =
      static_cast<std::size_t>(arguments.total_access_count) *
      arguments.semantic_access_bytes;
  std::size_t bytes_per_launch =
      static_cast<std::size_t>(arguments.grid_ctas) * bytes_per_cta;
  std::size_t launch_pitch_bytes = (bytes_per_launch + 127) / 128 * 128;
  std::size_t store_launches = arguments.warmup + arguments.repetitions;
  if (launch_pitch_bytes >
      std::numeric_limits<std::size_t>::max() / store_launches) {
    throw std::overflow_error("output allocation overflow");
  }
  std::size_t allocation_bytes = launch_pitch_bytes * store_launches;
  if (allocation_bytes > arguments.output_budget_bytes) {
    throw std::runtime_error("resource_exhausted: output budget exceeded");
  }
  std::size_t free_before = 0;
  std::size_t total_before = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_before, &total_before));
  if (free_before < allocation_bytes + arguments.free_memory_reserve_bytes) {
    throw std::runtime_error("resource_exhausted: free-memory reserve failed");
  }

  void *output = nullptr;
  CUDA_CHECK(cudaMalloc(&output, allocation_bytes));
  std::vector<std::size_t> launch_offsets;
  auto launch_zero = [&]() {
    h200_transfer_zero_work<<<arguments.grid_ctas, arguments.block_threads,
                              dynamic_shared_bytes>>>();
    CUDA_CHECK(cudaGetLastError());
  };
  auto launch_store = [&](int store_index) {
    std::size_t base_bytes =
        static_cast<std::size_t>(store_index) * launch_pitch_bytes;
    if (base_bytes % 128 != 0) {
      throw std::runtime_error("launch base is not 128-byte aligned");
    }
    launch_offsets.push_back(base_bytes);
    std::size_t vector_base = base_bytes / arguments.semantic_access_bytes;
    store<<<arguments.grid_ctas, arguments.block_threads, dynamic_shared_bytes>>>(
        output, vector_base, arguments.participating_threads,
        arguments.total_access_count);
    CUDA_CHECK(cudaGetLastError());
  };

  for (int index = 0; index < arguments.warmup; ++index) {
    launch_zero();
    launch_store(index);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaProfilerStart());
  for (int repetition = 0; repetition < arguments.repetitions; ++repetition) {
    int store_index = arguments.warmup + repetition;
    if (repetition % 2 == 0) {
      launch_zero();
      launch_store(store_index);
    } else {
      launch_store(store_index);
      launch_zero();
    }
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaProfilerStop());
  CUDA_CHECK(cudaFree(output));
  std::size_t free_after = 0;
  std::size_t total_after = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_after, &total_after));

  std::ofstream metadata(arguments.metadata_output);
  if (!metadata) {
    throw std::runtime_error("cannot open metadata output");
  }
  metadata << "{\n"
           << "  \"schema_version\": \"h200-transfer-control/v1\",\n"
           << "  \"allocation_bytes\": " << allocation_bytes << ",\n"
           << "  \"block_threads\": " << arguments.block_threads << ",\n"
           << "  \"captured_launches_per_body\": " << arguments.repetitions
           << ",\n"
           << "  \"cuda_events_used\": false,\n"
           << "  \"dynamic_shared_bytes_per_cta\": " << dynamic_shared_bytes
           << ",\n"
           << "  \"free_memory_before_bytes\": " << free_before << ",\n"
           << "  \"free_memory_after_release_bytes\": " << free_after << ",\n"
           << "  \"free_memory_reserve_bytes\": "
           << arguments.free_memory_reserve_bytes << ",\n"
           << "  \"gpu_name\": \"" << properties.name << "\",\n"
           << "  \"grid_ctas\": " << arguments.grid_ctas << ",\n"
           << "  \"intervals_disjoint\": true,\n"
           << "  \"launch_base_alignment_bytes\": 128,\n"
           << "  \"launch_base_offsets_bytes\": [";
  for (std::size_t index = 0; index < launch_offsets.size(); ++index) {
    if (index != 0) {
      metadata << ", ";
    }
    metadata << launch_offsets[index];
  }
  metadata << "],\n"
           << "  \"launch_pitch_bytes\": " << launch_pitch_bytes << ",\n"
           << "  \"max_accesses_per_thread\": "
           << (arguments.total_access_count + arguments.participating_threads - 1) /
                  arguments.participating_threads
           << ",\n"
           << "  \"measurement_repetitions\": " << arguments.repetitions
           << ",\n"
           << "  \"observed_store_resident_ctas_per_sm\": "
           << store_residency << ",\n"
           << "  \"observed_zero_resident_ctas_per_sm\": "
           << zero_residency << ",\n"
           << "  \"output_budget_bytes\": " << arguments.output_budget_bytes
           << ",\n"
           << "  \"output_released\": true,\n"
           << "  \"participating_threads\": "
           << arguments.participating_threads << ",\n"
           << "  \"requested_resident_ctas_per_sm\": "
           << arguments.requested_residency << ",\n"
           << "  \"semantic_access_bytes\": "
           << arguments.semantic_access_bytes << ",\n"
           << "  \"sm_count\": " << properties.multiProcessorCount << ",\n"
           << "  \"store_symbol\": \"" << symbol << "\",\n"
           << "  \"timing_source\": \"external CUPTI activity\",\n"
           << "  \"total_access_count\": " << arguments.total_access_count
           << ",\n"
           << "  \"total_logical_bytes_per_cta\": " << bytes_per_cta
           << ",\n"
           << "  \"total_memory_bytes\": " << total_before << ",\n"
           << "  \"warmup_launches_per_body\": " << arguments.warmup
           << ",\n"
           << "  \"zero_symbol\": \"h200_transfer_zero_work\"\n"
           << "}\n";
  return 0;
}

int main(int argc, char **argv) {
  try {
    Arguments arguments = parse_arguments(argc, argv);
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    if (arguments.semantic_access_bytes == 4) {
      return run(arguments, properties, h200_transfer_store_4b,
                 "h200_transfer_store_4b");
    }
    if (arguments.semantic_access_bytes == 8) {
      return run(arguments, properties, h200_transfer_store_8b,
                 "h200_transfer_store_8b");
    }
    return run(arguments, properties, h200_transfer_store_16b,
               "h200_transfer_store_16b");
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
}

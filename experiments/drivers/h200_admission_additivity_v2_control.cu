// Paired CUPTI control for the reviewed H200 admission/body additivity v2 gate.
//
// One process launches zero semantic work and one all-thread lane-major
// coalesced store in a counterbalanced AB/BA order. CUDA events are forbidden;
// cudaProfilerStart/Stop delimit the external CUPTI activity capture only.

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

extern "C" __global__ void h200_additivity_v2_zero_semantic_work() {
  unsigned int sink;
  asm volatile("mov.u32 %0, %tid.x;" : "=r"(sink));
}

template <int PayloadBytes>
__device__ __forceinline__ void lane_major_store(int *output,
                                                  std::size_t launch_base) {
  constexpr std::size_t kElementsPerCta = PayloadBytes / sizeof(int);
  for (std::size_t i = 0;; ++i) {
    // This exact formula is part of the frozen manifest. Adjacent lanes access
    // adjacent int32 values for each i; the predicate handles partial tails.
    std::size_t linear = i * blockDim.x + threadIdx.x;
    if (linear >= kElementsPerCta) {
      break;
    }
    std::size_t element = launch_base +
                          static_cast<std::size_t>(blockIdx.x) * kElementsPerCta +
                          linear;
    output[element] = static_cast<int>(
        (static_cast<std::uint32_t>(blockIdx.x) * 0x9e3779b9U) ^
        (static_cast<std::uint32_t>(threadIdx.x) * 0x85ebca6bU) ^
        static_cast<std::uint32_t>(i));
  }
}

extern "C" __global__ void h200_additivity_v2_coalesced_store_2k(
    int *output, std::size_t launch_base) {
  lane_major_store<2048>(output, launch_base);
}

extern "C" __global__ void h200_additivity_v2_coalesced_store_16k(
    int *output, std::size_t launch_base) {
  lane_major_store<16384>(output, launch_base);
}

extern "C" __global__ void h200_additivity_v2_coalesced_store_64k(
    int *output, std::size_t launch_base) {
  lane_major_store<65536>(output, launch_base);
}

struct Arguments {
  int grid_ctas = 0;
  int threads = 0;
  int requested_residency = 0;
  int payload_bytes = 0;
  int warmup = 5;
  int repetitions = 20;
  std::size_t output_budget_bytes = 0;
  std::size_t free_memory_reserve_bytes = 0;
  std::string metadata_output;
};

static int parse_int(const char *value, const char *name) {
  char *end = nullptr;
  long parsed = std::strtol(value, &end, 10);
  if (end == value || *end != '\0' || parsed <= 0 || parsed > 1'000'000'000L) {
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
    } else if (option == "--threads") {
      result.threads = parse_int(value, "threads");
    } else if (option == "--requested-resident-ctas-per-sm") {
      result.requested_residency = parse_int(value, "residency");
    } else if (option == "--payload-bytes") {
      result.payload_bytes = parse_int(value, "payload-bytes");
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
  if (result.grid_ctas <= 0 || result.threads <= 0 ||
      result.requested_residency <= 0 || result.metadata_output.empty() ||
      result.output_budget_bytes == 0 || result.free_memory_reserve_bytes == 0) {
    throw std::invalid_argument("required arguments are missing");
  }
  if (result.payload_bytes != 2048 && result.payload_bytes != 16384 &&
      result.payload_bytes != 65536) {
    throw std::invalid_argument("unsupported payload-bytes");
  }
  if (result.warmup != 5 || result.repetitions != 20) {
    throw std::invalid_argument("frozen capture counts are 5 warmup and 20 repetitions");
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
static int find_common_dynamic_shared_bytes(StoreKernel store, int threads,
                                             int requested_residency,
                                             int max_dynamic_shared_bytes) {
  CUDA_CHECK(cudaFuncSetAttribute(
      h200_additivity_v2_zero_semantic_work,
      cudaFuncAttributeMaxDynamicSharedMemorySize, max_dynamic_shared_bytes));
  CUDA_CHECK(cudaFuncSetAttribute(store, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  max_dynamic_shared_bytes));
  for (int bytes = 0; bytes <= max_dynamic_shared_bytes; bytes += 256) {
    int zero_blocks = occupancy(h200_additivity_v2_zero_semantic_work, threads, bytes);
    int store_blocks = occupancy(store, threads, bytes);
    if (zero_blocks == requested_residency && store_blocks == requested_residency) {
      return bytes;
    }
    if (zero_blocks < requested_residency || store_blocks < requested_residency) {
      break;
    }
  }
  throw std::runtime_error("requested common residency cannot be realized exactly");
}

static std::string store_symbol(int payload_bytes) {
  if (payload_bytes == 2048) {
    return "h200_additivity_v2_coalesced_store_2k";
  }
  if (payload_bytes == 16384) {
    return "h200_additivity_v2_coalesced_store_16k";
  }
  return "h200_additivity_v2_coalesced_store_64k";
}

template <typename StoreKernel>
static int run(const Arguments &arguments, const cudaDeviceProp &properties,
               StoreKernel store) {
  int dynamic_shared_bytes = find_common_dynamic_shared_bytes(
      store, arguments.threads, arguments.requested_residency,
      properties.sharedMemPerBlockOptin);
  int zero_residency = occupancy(h200_additivity_v2_zero_semantic_work,
                                 arguments.threads, dynamic_shared_bytes);
  int store_residency = occupancy(store, arguments.threads, dynamic_shared_bytes);
  if (zero_residency != arguments.requested_residency ||
      store_residency != arguments.requested_residency) {
    throw std::runtime_error("actual common residency differs from requested");
  }

  std::size_t output_bytes_per_launch =
      static_cast<std::size_t>(arguments.grid_ctas) * arguments.payload_bytes;
  std::size_t store_launches = arguments.warmup + arguments.repetitions;
  if (output_bytes_per_launch >
      std::numeric_limits<std::size_t>::max() / store_launches) {
    throw std::overflow_error("output allocation size overflow");
  }
  std::size_t allocation_bytes = output_bytes_per_launch * store_launches;
  if (allocation_bytes > arguments.output_budget_bytes) {
    throw std::runtime_error("resource_exhausted: output budget exceeded");
  }
  std::size_t free_before = 0;
  std::size_t total_before = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_before, &total_before));
  if (allocation_bytes > std::numeric_limits<std::size_t>::max() -
                             arguments.free_memory_reserve_bytes ||
      free_before < allocation_bytes + arguments.free_memory_reserve_bytes) {
    throw std::runtime_error("resource_exhausted: free memory reserve not satisfied");
  }

  int *output = nullptr;
  CUDA_CHECK(cudaMalloc(&output, allocation_bytes));
  std::vector<std::size_t> launch_base_offsets_bytes;
  launch_base_offsets_bytes.reserve(store_launches);
  auto launch_zero = [&]() {
    h200_additivity_v2_zero_semantic_work<<<
        arguments.grid_ctas, arguments.threads, dynamic_shared_bytes>>>();
    CUDA_CHECK(cudaGetLastError());
  };
  auto launch_store = [&](int store_index) {
    std::size_t base_bytes =
        static_cast<std::size_t>(store_index) * output_bytes_per_launch;
    if (base_bytes % 128 != 0) {
      throw std::runtime_error("launch base is not 128-byte aligned");
    }
    launch_base_offsets_bytes.push_back(base_bytes);
    store<<<arguments.grid_ctas, arguments.threads, dynamic_shared_bytes>>>(
        output, base_bytes / sizeof(int));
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
  output = nullptr;
  std::size_t free_after_release = 0;
  std::size_t total_after_release = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_after_release, &total_after_release));

  std::ofstream metadata(arguments.metadata_output);
  if (!metadata) {
    throw std::runtime_error("cannot open metadata output");
  }
  metadata << "{\n"
           << "  \"schema_version\": \"h200-admission-additivity-control/v2\",\n"
           << "  \"allocation_bytes\": " << allocation_bytes << ",\n"
           << "  \"captured_launches_per_body\": " << arguments.repetitions
           << ",\n"
           << "  \"counterbalanced_order\": \"even:zero-store;odd:store-zero\",\n"
           << "  \"cuda_events_used\": false,\n"
           << "  \"dynamic_shared_bytes_per_cta\": " << dynamic_shared_bytes
           << ",\n"
           << "  \"free_memory_before_bytes\": " << free_before << ",\n"
           << "  \"free_memory_after_release_bytes\": " << free_after_release
           << ",\n"
           << "  \"free_memory_reserve_bytes\": "
           << arguments.free_memory_reserve_bytes << ",\n"
           << "  \"gpu_name\": \"" << properties.name << "\",\n"
           << "  \"grid_ctas\": " << arguments.grid_ctas << ",\n"
           << "  \"intervals_disjoint\": true,\n"
           << "  \"launch_base_alignment_bytes\": 128,\n"
           << "  \"launch_base_offsets_bytes\": [";
  for (std::size_t index = 0; index < launch_base_offsets_bytes.size(); ++index) {
    if (index != 0) {
      metadata << ", ";
    }
    metadata << launch_base_offsets_bytes[index];
  }
  metadata << "],\n"
           << "  \"measurement_repetitions\": " << arguments.repetitions
           << ",\n"
           << "  \"observed_store_resident_ctas_per_sm\": " << store_residency
           << ",\n"
           << "  \"observed_zero_resident_ctas_per_sm\": " << zero_residency
           << ",\n"
           << "  \"output_budget_bytes\": " << arguments.output_budget_bytes
           << ",\n"
           << "  \"output_released\": true,\n"
           << "  \"payload_bytes_per_cta\": " << arguments.payload_bytes
           << ",\n"
           << "  \"requested_resident_ctas_per_sm\": "
           << arguments.requested_residency << ",\n"
           << "  \"same_dynamic_shared_bytes\": true,\n"
           << "  \"sm_count\": " << properties.multiProcessorCount << ",\n"
           << "  \"store_symbol\": \"" << store_symbol(arguments.payload_bytes)
           << "\",\n"
           << "  \"threads_per_cta\": " << arguments.threads << ",\n"
           << "  \"timing_source\": \"external CUPTI activity\",\n"
           << "  \"total_memory_before_bytes\": " << total_before << ",\n"
           << "  \"total_memory_after_release_bytes\": " << total_after_release
           << ",\n"
           << "  \"warmup_launches_per_body\": " << arguments.warmup << ",\n"
           << "  \"zero_symbol\": \"h200_additivity_v2_zero_semantic_work\"\n"
           << "}\n";
  metadata.close();
  return 0;
}

int main(int argc, char **argv) {
  try {
    Arguments arguments = parse_arguments(argc, argv);
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
    if (arguments.payload_bytes == 2048) {
      return run(arguments, properties,
                 h200_additivity_v2_coalesced_store_2k);
    }
    if (arguments.payload_bytes == 16384) {
      return run(arguments, properties,
                 h200_additivity_v2_coalesced_store_16k);
    }
    return run(arguments, properties, h200_additivity_v2_coalesced_store_64k);
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
}

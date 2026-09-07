// H200 ordinary-global-store completion diagnostic.
//
// Duration is captured only by external CUPTI activity. Nsight Compute runs
// the same input separately for L2/DRAM traffic counters.

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define CUDA_CHECK(expr)                                                       \
  do {                                                                         \
    cudaError_t status_ = (expr);                                               \
    if (status_ != cudaSuccess) {                                               \
      throw std::runtime_error(std::string(#expr) + ": " +                    \
                               cudaGetErrorString(status_));                    \
    }                                                                          \
  } while (0)

extern "C" __global__ void h200_store_completion_zero() {
  unsigned int sink;
  asm volatile("mov.u32 %0, %tid.x;" : "=r"(sink));
}

extern "C" __global__ void h200_store_completion_store(
    std::uint32_t *output, std::size_t launch_base, int participating_threads,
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
    std::uint32_t value =
        static_cast<std::uint32_t>(blockIdx.x) * 0x27d4eb2dU ^
        static_cast<std::uint32_t>(threadIdx.x) * 0x165667b1U ^
        static_cast<std::uint32_t>(round);
    output[element] = value;
  }
}

extern "C" __global__ void h200_store_completion_drain(
    uint4 *output, std::size_t launch_base, std::size_t vector_count,
    const std::uint32_t *dependency_source, std::size_t dependency_index,
    std::uint32_t *dependency_sink) {
  std::uint32_t dependency = dependency_source[dependency_index];
  std::size_t global_thread =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t logical = global_thread; logical < vector_count;
       logical += stride) {
    std::uint32_t seed = static_cast<std::uint32_t>(logical) ^ dependency;
    output[launch_base + logical] =
        make_uint4(seed, seed ^ 0x9e3779b9U, seed ^ 0x85ebca6bU,
                   seed ^ 0xc2b2ae35U);
  }
  if (global_thread == 0) {
    atomicAdd(dependency_sink, dependency);
  }
}

extern "C" __global__ void h200_store_completion_clean_precondition(
    const uint4 *input, std::size_t vector_count) {
  std::size_t global_thread =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  std::uint32_t local = 0;
  const volatile uint4 *volatile_input = input;
  for (std::size_t logical = global_thread; logical < vector_count;
       logical += stride) {
    local += volatile_input[logical].x;
    local ^= volatile_input[logical].y;
    local += volatile_input[logical].z;
    local ^= volatile_input[logical].w;
  }
  asm volatile("" : : "r"(local));
}

struct Arguments {
  std::string control;
  int grid_ctas = 0;
  int block_threads = 0;
  int participating_threads = 0;
  int total_access_count = 0;
  int requested_residency = 0;
  int warmup = -1;
  int repetitions = 0;
  std::size_t drain_bytes = 0;
  std::size_t precondition_bytes = 0;
  int host_quiescence_ms = 0;
  std::size_t output_budget_bytes = 0;
  std::size_t free_memory_reserve_bytes = 0;
  std::string metadata_output;
};

static int parse_int(const char *value, const char *name, bool allow_zero) {
  char *end = nullptr;
  long parsed = std::strtol(value, &end, 10);
  long minimum = allow_zero ? 0 : 1;
  if (end == value || *end != '\0' || parsed < minimum ||
      parsed > 1'000'000'000L) {
    throw std::invalid_argument(std::string("invalid ") + name);
  }
  return static_cast<int>(parsed);
}

static std::size_t parse_size(const char *value, const char *name,
                              bool allow_zero) {
  char *end = nullptr;
  unsigned long long parsed = std::strtoull(value, &end, 10);
  if (end == value || *end != '\0' || (!allow_zero && parsed == 0) ||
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
    if (option == "--control") {
      result.control = value;
    } else if (option == "--grid-ctas") {
      result.grid_ctas = parse_int(value, "grid-ctas", false);
    } else if (option == "--block-threads") {
      result.block_threads = parse_int(value, "block-threads", false);
    } else if (option == "--participating-threads") {
      result.participating_threads =
          parse_int(value, "participating-threads", false);
    } else if (option == "--total-access-count") {
      result.total_access_count =
          parse_int(value, "total-access-count", false);
    } else if (option == "--requested-resident-ctas-per-sm") {
      result.requested_residency = parse_int(value, "residency", false);
    } else if (option == "--warmup") {
      result.warmup = parse_int(value, "warmup", true);
    } else if (option == "--repetitions") {
      result.repetitions = parse_int(value, "repetitions", false);
    } else if (option == "--drain-bytes") {
      result.drain_bytes = parse_size(value, "drain-bytes", true);
    } else if (option == "--precondition-bytes") {
      result.precondition_bytes =
          parse_size(value, "precondition-bytes", false);
    } else if (option == "--host-quiescence-ms") {
      result.host_quiescence_ms =
          parse_int(value, "host-quiescence-ms", false);
    } else if (option == "--output-budget-bytes") {
      result.output_budget_bytes =
          parse_size(value, "output-budget-bytes", false);
    } else if (option == "--free-memory-reserve-bytes") {
      result.free_memory_reserve_bytes =
          parse_size(value, "free-memory-reserve-bytes", false);
    } else if (option == "--metadata-output") {
      result.metadata_output = value;
    } else {
      throw std::invalid_argument("unknown option: " + option);
    }
  }
  if (result.control.empty() || result.grid_ctas <= 0 ||
      result.block_threads <= 0 || result.participating_threads <= 0 ||
      result.total_access_count <= 0 || result.requested_residency <= 0 ||
      result.warmup < 0 || result.repetitions <= 0 ||
      result.precondition_bytes == 0 ||
      result.host_quiescence_ms <= 0 ||
      result.output_budget_bytes == 0 ||
      result.free_memory_reserve_bytes == 0 || result.metadata_output.empty()) {
    throw std::invalid_argument("required arguments are missing");
  }
  if (result.control != "default-store" && result.control != "zero-store" &&
      result.control != "drain-only" &&
      result.control != "terminal-drain-proxy") {
    throw std::invalid_argument("unsupported control");
  }
  if (result.block_threads > 1024 ||
      result.participating_threads > result.block_threads ||
      result.total_access_count < result.participating_threads) {
    throw std::invalid_argument("invalid execution/access distribution");
  }
  bool has_drain = result.control == "drain-only" ||
                   result.control == "terminal-drain-proxy";
  if (has_drain != (result.drain_bytes > 0) || result.drain_bytes % 16 != 0) {
    throw std::invalid_argument("drain bytes do not match control");
  }
  if (result.precondition_bytes % 16 != 0) {
    throw std::invalid_argument("precondition bytes must be uint4 aligned");
  }
  if (result.warmup != 0) {
    throw std::invalid_argument(
        "target warmup is forbidden by the clean-state contract");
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

static int common_dynamic_shared_bytes(int threads, int requested,
                                       int maximum) {
  CUDA_CHECK(cudaFuncSetAttribute(h200_store_completion_store,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  maximum));
  CUDA_CHECK(cudaFuncSetAttribute(h200_store_completion_zero,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  maximum));
  CUDA_CHECK(cudaFuncSetAttribute(h200_store_completion_drain,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  maximum));
  CUDA_CHECK(cudaFuncSetAttribute(h200_store_completion_clean_precondition,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  maximum));
  for (int bytes = 0; bytes <= maximum; bytes += 256) {
    int store_blocks =
        occupancy(h200_store_completion_store, threads, bytes);
    int zero_blocks = occupancy(h200_store_completion_zero, threads, bytes);
    int drain_blocks =
        occupancy(h200_store_completion_drain, threads, bytes);
    int precondition_blocks = occupancy(
        h200_store_completion_clean_precondition, threads, bytes);
    if (store_blocks == requested && zero_blocks == requested &&
        drain_blocks == requested &&
        precondition_blocks == requested) {
      return bytes;
    }
    if (store_blocks < requested || zero_blocks < requested ||
        drain_blocks < requested ||
        precondition_blocks < requested) {
      break;
    }
  }
  throw std::runtime_error("requested common residency is not realizable");
}

static std::size_t checked_product(std::size_t left, std::size_t right,
                                   const char *name) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::overflow_error(std::string(name) + " allocation overflow");
  }
  return left * right;
}

static int run(const Arguments &arguments, const cudaDeviceProp &properties) {
  int dynamic_shared_bytes = common_dynamic_shared_bytes(
      arguments.block_threads, arguments.requested_residency,
      properties.sharedMemPerBlockOptin);
  int store_residency = occupancy(h200_store_completion_store,
                                  arguments.block_threads,
                                  dynamic_shared_bytes);
  int zero_residency = occupancy(h200_store_completion_zero,
                                 arguments.block_threads,
                                 dynamic_shared_bytes);
  int drain_residency = occupancy(h200_store_completion_drain,
                                  arguments.block_threads,
                                  dynamic_shared_bytes);
  int precondition_residency = occupancy(
      h200_store_completion_clean_precondition, arguments.block_threads,
      dynamic_shared_bytes);
  if (store_residency != arguments.requested_residency ||
      zero_residency != arguments.requested_residency ||
      drain_residency != arguments.requested_residency ||
      precondition_residency != arguments.requested_residency) {
    throw std::runtime_error("common occupancy differs from requested");
  }

  std::size_t bytes_per_cta =
      static_cast<std::size_t>(arguments.total_access_count) * sizeof(std::uint32_t);
  std::size_t store_pitch = checked_product(
      static_cast<std::size_t>(arguments.grid_ctas), bytes_per_cta,
      "store pitch");
  std::size_t launch_count =
      static_cast<std::size_t>(arguments.warmup + arguments.repetitions);
  std::size_t store_allocation =
      checked_product(store_pitch, launch_count, "store");
  std::size_t drain_pitch = arguments.drain_bytes;
  std::size_t drain_allocation =
      checked_product(drain_pitch, launch_count, "drain");
  std::size_t total_allocation =
      store_allocation + drain_allocation + arguments.precondition_bytes;
  if (total_allocation < store_allocation ||
      total_allocation > arguments.output_budget_bytes) {
    throw std::runtime_error("resource_exhausted: output budget exceeded");
  }
  std::size_t free_before = 0;
  std::size_t total_before = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_before, &total_before));
  if (free_before < total_allocation + arguments.free_memory_reserve_bytes) {
    throw std::runtime_error("resource_exhausted: free-memory reserve failed");
  }

  std::uint32_t *store_output = nullptr;
  uint4 *drain_output = nullptr;
  uint4 *precondition_input = nullptr;
  std::uint32_t *dependency_seed = nullptr;
  std::uint32_t *dependency_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&store_output, store_allocation));
  if (drain_allocation != 0) {
    CUDA_CHECK(cudaMalloc(&drain_output, drain_allocation));
  }
  CUDA_CHECK(cudaMalloc(&precondition_input, arguments.precondition_bytes));
  CUDA_CHECK(cudaMalloc(&dependency_seed, sizeof(std::uint32_t)));
  CUDA_CHECK(cudaMalloc(&dependency_sink, sizeof(std::uint32_t)));
  constexpr std::uint32_t kSeed = 0x165667b1U;
  CUDA_CHECK(cudaMemcpy(dependency_seed, &kSeed, sizeof(kSeed),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(dependency_sink, 0, sizeof(std::uint32_t)));
  CUDA_CHECK(cudaMemset(precondition_input, 0x5a, arguments.precondition_bytes));
  std::vector<unsigned char> precondition_roundtrip(arguments.precondition_bytes);
  CUDA_CHECK(cudaMemcpy(precondition_roundtrip.data(), precondition_input,
                        arguments.precondition_bytes, cudaMemcpyDeviceToHost));
  if (precondition_roundtrip.front() != 0x5a ||
      precondition_roundtrip.back() != 0x5a) {
    throw std::runtime_error("precondition host roundtrip failed");
  }

  constexpr int kDrainGrid = 132 * 16;
  std::vector<std::size_t> store_offsets;
  std::vector<std::size_t> drain_offsets;
  auto launch = [&](int launch_index) {
    h200_store_completion_clean_precondition<<<
        kDrainGrid, arguments.block_threads, dynamic_shared_bytes>>>(
        precondition_input, arguments.precondition_bytes / sizeof(uint4));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::this_thread::sleep_for(
        std::chrono::milliseconds(arguments.host_quiescence_ms));
    std::size_t store_base_bytes =
        static_cast<std::size_t>(launch_index) * store_pitch;
    std::size_t store_base = store_base_bytes / sizeof(std::uint32_t);
    std::size_t drain_base_bytes =
        static_cast<std::size_t>(launch_index) * drain_pitch;
    std::size_t drain_base = drain_base_bytes / sizeof(uint4);
    if (arguments.control == "default-store" ||
        arguments.control == "terminal-drain-proxy") {
      store_offsets.push_back(store_base_bytes);
      h200_store_completion_store<<<arguments.grid_ctas,
                                    arguments.block_threads,
                                    dynamic_shared_bytes>>>(
          store_output, store_base, arguments.participating_threads,
          arguments.total_access_count);
      CUDA_CHECK(cudaGetLastError());
    } else {
      h200_store_completion_zero<<<arguments.grid_ctas,
                                   arguments.block_threads,
                                   dynamic_shared_bytes>>>();
      CUDA_CHECK(cudaGetLastError());
    }
    if (arguments.control == "drain-only" ||
        arguments.control == "terminal-drain-proxy") {
      drain_offsets.push_back(drain_base_bytes);
      const std::uint32_t *source =
          arguments.control == "terminal-drain-proxy" ? store_output
                                                       : dependency_seed;
      std::size_t source_index =
          arguments.control == "terminal-drain-proxy" ? store_base + 1 : 0;
      h200_store_completion_drain<<<kDrainGrid, arguments.block_threads,
                                    dynamic_shared_bytes>>>(
          drain_output, drain_base, drain_pitch / sizeof(uint4), source,
          source_index, dependency_sink);
      CUDA_CHECK(cudaGetLastError());
    }
  };

  CUDA_CHECK(cudaMemset(dependency_sink, 0, sizeof(std::uint32_t)));
  CUDA_CHECK(cudaProfilerStart());
  for (int repetition = 0; repetition < arguments.repetitions; ++repetition) {
    launch(arguments.warmup + repetition);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaProfilerStop());

  bool dependency_verified = true;
  if (arguments.control == "default-store" ||
      arguments.control == "terminal-drain-proxy") {
    std::uint32_t observed = 0;
    std::size_t final_base =
        static_cast<std::size_t>(arguments.warmup + arguments.repetitions - 1) *
        store_pitch / sizeof(std::uint32_t);
    CUDA_CHECK(cudaMemcpy(&observed, store_output + final_base + 1,
                          sizeof(observed), cudaMemcpyDeviceToHost));
    dependency_verified = observed == kSeed;
  }
  if (arguments.control == "drain-only" ||
      arguments.control == "terminal-drain-proxy") {
    std::uint32_t observed_sink = 0;
    CUDA_CHECK(cudaMemcpy(&observed_sink, dependency_sink, sizeof(observed_sink),
                          cudaMemcpyDeviceToHost));
    dependency_verified = dependency_verified && observed_sink != 0;
  }
  if (!dependency_verified) {
    throw std::runtime_error("dependency verification failed");
  }

  CUDA_CHECK(cudaFree(dependency_sink));
  CUDA_CHECK(cudaFree(dependency_seed));
  CUDA_CHECK(cudaFree(precondition_input));
  if (drain_output != nullptr) {
    CUDA_CHECK(cudaFree(drain_output));
  }
  CUDA_CHECK(cudaFree(store_output));
  std::size_t free_after = 0;
  std::size_t total_after = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_after, &total_after));

  std::ofstream metadata(arguments.metadata_output);
  if (!metadata) {
    throw std::runtime_error("cannot open metadata output");
  }
  metadata << "{\n"
           << "  \"schema_version\": \"h200-store-completion-driver/v1\",\n"
           << "  \"allocation_bytes\": " << total_allocation << ",\n"
           << "  \"block_threads\": " << arguments.block_threads << ",\n"
           << "  \"control\": \"" << arguments.control << "\",\n"
           << "  \"cuda_events_used\": false,\n"
           << "  \"dependency_verified\": true,\n"
           << "  \"drain_allocation_bytes\": " << drain_allocation << ",\n"
           << "  \"drain_bytes_per_launch\": " << drain_pitch << ",\n"
           << "  \"drain_grid_ctas\": " << kDrainGrid << ",\n"
           << "  \"drain_resident_ctas_per_sm\": " << drain_residency << ",\n"
           << "  \"dynamic_shared_bytes_per_cta\": " << dynamic_shared_bytes
           << ",\n"
           << "  \"free_memory_after_release_bytes\": " << free_after << ",\n"
           << "  \"free_memory_before_bytes\": " << free_before << ",\n"
           << "  \"free_memory_reserve_bytes\": "
           << arguments.free_memory_reserve_bytes << ",\n"
           << "  \"gpu_name\": \"" << properties.name << "\",\n"
           << "  \"grid_ctas\": " << arguments.grid_ctas << ",\n"
           << "  \"intervals_disjoint\": true,\n"
           << "  \"measurement_repetitions\": " << arguments.repetitions
           << ",\n"
           << "  \"output_budget_bytes\": " << arguments.output_budget_bytes
           << ",\n"
           << "  \"output_released\": true,\n"
           << "  \"participating_threads\": "
           << arguments.participating_threads << ",\n"
           << "  \"precondition_bytes_per_observation\": "
           << arguments.precondition_bytes << ",\n"
           << "  \"precondition_host_roundtrip\": true,\n"
           << "  \"precondition_completion_fence\": \"cudaDeviceSynchronize\",\n"
           << "  \"host_quiescence_ms_per_observation\": "
           << arguments.host_quiescence_ms << ",\n"
           << "  \"precondition_resident_ctas_per_sm\": "
           << precondition_residency << ",\n"
           << "  \"requested_resident_ctas_per_sm\": "
           << arguments.requested_residency << ",\n"
           << "  \"sm_count\": " << properties.multiProcessorCount << ",\n"
           << "  \"store_allocation_bytes\": " << store_allocation << ",\n"
           << "  \"store_bytes_per_launch\": " << store_pitch << ",\n"
           << "  \"store_resident_ctas_per_sm\": " << store_residency << ",\n"
           << "  \"total_access_count\": " << arguments.total_access_count
           << ",\n"
           << "  \"total_memory_bytes\": " << total_before << ",\n"
           << "  \"warmup_repetitions\": " << arguments.warmup << ",\n"
           << "  \"zero_resident_ctas_per_sm\": " << zero_residency << "\n"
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
    return run(arguments, properties);
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
}

// CUPTI control for H200 device admission and paired observable-store checks.
//
// Dynamic shared memory is a launch resource only.  The zero-work kernel has
// no semantic memory work; its generated cubin/SASS must be retained as
// evidence.  The paired kernel adds one global store by thread 0 of each CTA.

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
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

extern "C" __global__ void h200_zero_semantic_work() {
  unsigned int sink;
  asm volatile("mov.u32 %0, %tid.x;" : "=r"(sink));
}

extern "C" __global__ void h200_observable_store(int *output) {
  if (threadIdx.x == 0) {
    output[blockIdx.x] = static_cast<int>(blockIdx.x);
  }
}

struct Arguments {
  int grid_ctas = 0;
  int threads = 0;
  int requested_residency = 0;
  int warmup = 5;
  int iterations = 20;
  std::string body;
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
    } else if (option == "--warmup") {
      result.warmup = parse_int(value, "warmup");
    } else if (option == "--iterations") {
      result.iterations = parse_int(value, "iterations");
    } else if (option == "--body") {
      result.body = value;
    } else if (option == "--metadata-output") {
      result.metadata_output = value;
    } else {
      throw std::invalid_argument("unknown option: " + option);
    }
  }
  if (result.grid_ctas <= 0 || result.threads <= 0 ||
      result.requested_residency <= 0 || result.body.empty() ||
      result.metadata_output.empty()) {
    throw std::invalid_argument("required arguments are missing");
  }
  if (result.body != "zero_semantic_work" && result.body != "observable_store") {
    throw std::invalid_argument("unsupported body");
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

template <typename Kernel>
static int find_dynamic_shared_bytes(Kernel kernel, int threads,
                                     int requested_residency,
                                     int max_dynamic_shared_bytes) {
  CUDA_CHECK(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      max_dynamic_shared_bytes));
  for (int bytes = 0; bytes <= max_dynamic_shared_bytes; bytes += 256) {
    int blocks = occupancy(kernel, threads, bytes);
    if (blocks == requested_residency) {
      return bytes;
    }
    if (blocks < requested_residency) {
      break;
    }
  }
  throw std::runtime_error("requested residency cannot be realized exactly");
}

static std::string json_escape(const std::string &value) {
  std::string escaped;
  for (char item : value) {
    if (item == '\\' || item == '"') {
      escaped.push_back('\\');
    }
    escaped.push_back(item);
  }
  return escaped;
}

int main(int argc, char **argv) {
  try {
    Arguments arguments = parse_arguments(argc, argv);
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
    int dynamic_shared_bytes = 0;
    int actual_residency = 0;
    std::string symbol;
    if (arguments.body == "zero_semantic_work") {
      dynamic_shared_bytes = find_dynamic_shared_bytes(
          h200_zero_semantic_work, arguments.threads,
          arguments.requested_residency, properties.sharedMemPerBlockOptin);
      actual_residency = occupancy(h200_zero_semantic_work, arguments.threads,
                                   dynamic_shared_bytes);
      symbol = "h200_zero_semantic_work";
    } else {
      dynamic_shared_bytes = find_dynamic_shared_bytes(
          h200_observable_store, arguments.threads,
          arguments.requested_residency, properties.sharedMemPerBlockOptin);
      actual_residency = occupancy(h200_observable_store, arguments.threads,
                                   dynamic_shared_bytes);
      symbol = "h200_observable_store";
    }
    if (actual_residency != arguments.requested_residency) {
      throw std::runtime_error("actual residency differs from requested residency");
    }

    int *output = nullptr;
    std::size_t values = static_cast<std::size_t>(arguments.grid_ctas) *
                         (arguments.warmup + arguments.iterations);
    if (arguments.body == "observable_store") {
      CUDA_CHECK(cudaMalloc(&output, values * sizeof(int)));
    }
    auto launch = [&](int index) {
      if (arguments.body == "zero_semantic_work") {
        h200_zero_semantic_work<<<arguments.grid_ctas, arguments.threads,
                                  dynamic_shared_bytes>>>();
      } else {
        int *offset = output + static_cast<std::size_t>(index) * arguments.grid_ctas;
        h200_observable_store<<<arguments.grid_ctas, arguments.threads,
                                dynamic_shared_bytes>>>(offset);
      }
      CUDA_CHECK(cudaGetLastError());
    };

    for (int index = 0; index < arguments.warmup; ++index) {
      launch(index);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaProfilerStart());
    for (int index = 0; index < arguments.iterations; ++index) {
      launch(arguments.warmup + index);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaProfilerStop());

    std::ofstream metadata(arguments.metadata_output);
    if (!metadata) {
      throw std::runtime_error("cannot open metadata output");
    }
    metadata << "{\n"
             << "  \"schema_version\": \"h200-admission-control-cupti/v1\",\n"
             << "  \"body\": \"" << json_escape(arguments.body) << "\",\n"
             << "  \"captured_launches\": " << arguments.iterations << ",\n"
             << "  \"disjoint_output_per_launch\": true,\n"
             << "  \"dynamic_shared_bytes_per_cta\": "
             << dynamic_shared_bytes << ",\n"
             << "  \"exact_kernel_symbol\": \"" << symbol << "\",\n"
             << "  \"gpu_name\": \"" << json_escape(properties.name) << "\",\n"
             << "  \"grid_ctas\": " << arguments.grid_ctas << ",\n"
             << "  \"observed_resident_ctas_per_sm\": " << actual_residency
             << ",\n"
             << "  \"requested_resident_ctas_per_sm\": "
             << arguments.requested_residency << ",\n"
             << "  \"sm_count\": " << properties.multiProcessorCount << ",\n"
             << "  \"threads_per_cta\": " << arguments.threads << ",\n"
             << "  \"timing_source\": \"external CUPTI activity\",\n"
             << "  \"uses_cuda_event\": false,\n"
             << "  \"warmup_launches\": " << arguments.warmup << "\n"
             << "}\n";
    metadata.close();
    if (output != nullptr) {
      CUDA_CHECK(cudaFree(output));
    }
    std::cout << "body=" << arguments.body << " grid=" << arguments.grid_ctas
              << " threads=" << arguments.threads
              << " residency=" << actual_residency
              << " dynamic_smem=" << dynamic_shared_bytes << std::endl;
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
}

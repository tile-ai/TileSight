# Microbenchmarks

These programs measure the hardware limits that the model takes as input. With them, you can
calibrate the model for your own GPU. They need an idle GPU and `nvcc`, and do not change the power limit.
Some runs in `power/` use `ncu`, which holds the GPU at its base clock during the run. The other programs leave the clock alone.

`ncu` needs permission to read the hardware counters. Cloud GPUs often do not give it, and `ncu` then stops with
`ERR_NVGPUCTRPERM`. [This NVIDIA page](https://developer.nvidia.com/ERR_NVGPUCTRPERM) explains how to enable it.

Two GPUs of the same model are not identical. Their power, clock, and temperature can differ, so small differences from our
results are normal. For example, two B200s that we measured differed by about 45 W when idle.

| Part | Measures |
|---|---|
| `run_nvidia.py` | compute, memory, and launch rates of one NVIDIA GPU |
| [`l2/`](l2/README.md) | L2 bandwidth, and how much data fits in the L2 |
| [`power/`](power/README.md) | energy per operation and the voltage curve, for dynamic voltage and frequency scaling (DVFS) |
| [`interconnect/`](interconnect/README.md) | NVLink bandwidth and energy, multicast, and reduction in the NVLink switch (NVLS) |
| `run_amd.py` | the same rates as `run_nvidia.py` on AMD GPUs |
| `run_p2p.py` | plain GPU-to-GPU copies, and wrappers for nccl-tests and NVSHMEM |
| `reference/` | our results |

## From a measurement to the model

```bash
python micro_benchmark/run_nvidia.py --gpu auto --device 0 --output my_gpu
python micro_benchmark/l2/l2_capacity.py --arch sm_90 --max-mb 100 --out my_l2.csv
python examples/calibrated_gpu.py H200 my_gpu/metrics.csv my_l2.csv
```

The last script puts the measured rates into the description of the GPU. Without files it uses our
results and needs no GPU:

```
H200                             built in     measured
HBM bandwidth, TB/s                   4.2          4.7
L2 bandwidth, TB/s                    9.2          9.2
L2 capacity, MiB                     40.0         39.9
FP16 tensor rate, TFLOP/s           971.6        971.5
...
```

The script then predicts two GEMMs with both descriptions, to show how much the new values change the result.

For a new GPU, copy the closest file in `refined/model/tilesight/arch/` and replace these values:

| Field of the description | Source |
|---|---|
| `sm_count` (streaming multiprocessors, SMs), `max_freq` | `device.json` of `run_nvidia.py`, or `nvidia-smi` |
| `ddr_bandwidth` | `run_nvidia.py --bench dram`, the best method and block count |
| `l2_bandwidth`, `l2_capacity` | [`l2/`](l2/README.md) |
| `fp16_tensor_flops` | `run_nvidia.py --bench wgmma` (H100, H200), `tcgen05` (B200), `tensor_gemm` (others) |
| `fp32_cuda_core_flops`, `sfu_flops` | `run_nvidia.py --bench fp32 sfu` |
| `tmem_throughput_per_cycle` | `run_nvidia.py --bench tmem_rw` (B200) |
| `smem_bandwidth` | specification: 128 bytes per cycle and SM |
| `kernel_launch_s` | `run_nvidia.py --bench launch` |
| power model | [`power/`](power/README.md) |
| link rates and NVLS coefficients | [`interconnect/`](interconnect/README.md) |

## AMD GPUs

`run_amd.py` needs `hipcc` from ROCm. It compiles the programs for the GPU that it finds:

```bash
python micro_benchmark/run_amd.py --device 0 --output my_amd
python micro_benchmark/run_amd.py --device 0 --bench rocblas_gemm --output my_amd_gemm        # needs rocBLAS
python micro_benchmark/run_amd.py --arch gfx90a --build-only                                  # MI210, compile without a GPU
```

## Options

- The `l2` benchmark of `run_nvidia.py` is a quick check and does not reach the full L2 bandwidth of the B200. Use `l2/` for the model.
- `run_nvidia.py --quick` is a short check, and its compute rates are too low. `--build-only` compiles without a GPU, `--dry-run` prints the
  commands, and `--list` shows the benchmarks.
- `--device` counts inside `CUDA_VISIBLE_DEVICES`. Partitions (MIG) are not supported.
- Results go to `--output` or to a new directory in `results/`: `metrics.csv`, `results.json`, and the logs.

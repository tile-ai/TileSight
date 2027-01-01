# Measurements

These scripts measure the kernels and build the input tables in `data/`. The measurements need the GPUs
and the software in [docs/data.md](../docs/data.md). Building the tables and predicting need only a CPU.
The `build_*` scripts compile kernels, and the `run_*` scripts measure them.
The L2 hit rates need `ncu` with [permission to read the hardware counters](https://developer.nvidia.com/ERR_NVGPUCTRPERM).
Small differences from our times are normal, also between two GPUs of the same model.

| File in `data/` | Script | Needs |
|---|---|---|
| `single_launch/gemm*.csv`, `sustained/gemm.csv` | `run_gemm.py`, with `--stream-k` for `gemm_stream_k.csv` | CUTLASS profiler, or ckProfiler for the MI210 |
| `single_launch/fa*.csv`, `sustained/fa*.csv` | `run_flash_attention.py` | FlashAttention-3 or -4 |
| `hardware_counters/l2_hit_rate.csv` | `l2_hit_rate/run_l2_hit_rate.py` | `ncu`, PyTorch, Triton |
| `sustained/distributed*.csv` | `distributed/build_distributed.py`, `distributed/run_distributed.py` | 8 GPUs, ThunderKittens, FlashAttention-4 |
| `sustained/pruning.csv`: ThunderKittens (TK), Triton-distributed (TD), and NCCL rows | `pruning/build_pruning.py`, `pruning/run_pruning.py` | 4 or 8 GPUs, ThunderKittens or Triton-distributed |
| `sustained/vllm.csv` | `vllm/run_vllm.py` | vLLM |
| `model_inputs/calibration/*.csv` | [`micro_benchmark/interconnect/`](../micro_benchmark/interconnect/README.md) | 2 and 8 GPUs, ThunderKittens |

## Short and sustained runs

| | Short run | Sustained run |
|---|---|---|
| GEMM | 5 warm-up and 10 timed launches | back-to-back launches for 1 s |
| FlashAttention | 1 s idle, then 5 warm-up and 10 timed launches | a graph of launches for 1 s |
| Distributed | 5 warm-up and 20 timed iterations | about 4 s of iterations |

A short run starts from an idle GPU, which can exceed its power limit for tens of milliseconds. In a sustained run,
the clock settles at the power limit.
`run_gemm.py`, `run_flash_attention.py`, and `distributed/run_distributed.py` take `--run short` or `--run sustained`:

```bash
# GEMM
python measurement/run_gemm.py H200 --profiler path/to/cutlass_profiler --run short     --out gemm_short.csv
python measurement/run_gemm.py H200 --profiler path/to/cutlass_profiler --run sustained --out gemm_sustained.csv
# FlashAttention
python measurement/run_flash_attention.py fa4 --run short     --out fa4_short.csv
python measurement/run_flash_attention.py fa4 --run sustained --out fa4_sustained.csv
# Collectives and fused kernels
cd measurement/distributed
TK_ROOT=path/to/ThunderKittens python build_distributed.py B200
torchrun --standalone --nproc_per_node=8 run_distributed.py B200 --run short     --out short.csv
torchrun --standalone --nproc_per_node=8 run_distributed.py B200 --run sustained --out sustained.csv
```

Each script explains its other options with `--help`.

## Build the input tables

`make_tables.py` builds the tables in `data/` from a list of cases and the outputs of the scripts above:

```bash
cd measurement
python make_tables.py check                         # generate the cases of every table and compare them with data/
python make_tables.py cases cases/                  # write these cases to CSV files
python run_gemm.py H200 --profiler path/to/cutlass_profiler --run short --search --shapes cases/gemm.csv --out gemm_short.csv
python make_tables.py merge gemm tables/ gemm_short.csv          # the same for fa3, fa4, distributed, pruning, l2_hit_rate, vllm
python predict.py gemm tables/single_launch/gemm.csv --run short   # predict every row and compare with the measured times
```

One row of a table is one case. Its columns come from these sources:

| Table | Shape | Kernel configuration | Measured time |
|---|---|---|---|
| GEMM, NVIDIA | layers of LLMs, over a sweep of M | tile, stages, cluster, order, and swizzle of the fastest kernel, from the CUTLASS profiler | the same run |
| GEMM, MI210 | the same | tile, stages, threads, and `mfma_shape` of the fastest kernel, from ckProfiler | the same run |
| FlashAttention | layers of LLMs, over batch size and length | FA3: none. FA4: `l2_section`, computed from the shape | `run_flash_attention.py` |
| L2 hit rate | 30 GEMM shapes | 13 tiles x 3 values of `group_m` | counters read by `ncu` |
| Distributed | tensor sizes and layers of LLMs | `comm_sms`, the SMs that send data | `distributed/run_distributed.py` |
| Pruning | 24 shapes on 8 GPUs, 12 on 4 GPUs | all tiles, stages, `group_m`, and `comm_sms` that the kernels support | `pruning/run_pruning.py` |
| vLLM | model, GPUs, batch size | none | `vllm/run_vllm.py` |

The model joins short and sustained times by `gpu` and `shape_id`. `merge` joins distributed runs by `gpu`, `case_id`, and `variant`.
The columns `note`, `in_paper`, `cohort`, and `sm_clock_mhz` are for grouping and for the record. They are not measured by these scripts.

## New cases

For a new GEMM, pass a CSV with the columns `M`, `N`, and `K` to `run_gemm.py --search --shapes`. The script runs every matching kernel with
two tile orders and four swizzle sizes, and keeps the fastest one. As in the paper, stream-K kernels are left out.
`--stream-k` measures only these kernels, on the H200 and the B200, and `examples/stream_k.py` predicts them.
For the B6000, we provide the measured stream-K times, but `run_gemm.py` cannot repeat them: they need a CUTLASS built for stream-K.
On the MI210, `run_gemm.py` measures short runs only. The sustained runs used `rocprofv3` ([docs/data.md](../docs/data.md)).
For a new attention shape, pass the columns `batch`, `heads`, `kv_heads`, `seq_len`, and `head_dim` to `run_flash_attention.py --shapes`.
`predict.py` takes the output of both scripts. Without the GPU, fill in the configuration by hand and leave `measured_us` empty.

## Inputs of the model

The model never reads a measured kernel time. The times are only compared with the predictions. Its inputs are:

- **The case**: the shape and the kernel configuration in each row of the table.
- **The GPU**: the rates from [`micro_benchmark/`](../micro_benchmark/README.md).
- **Expert routing**, for mixture-of-experts models: the expert IDs of each decode step. `vllm/record_routing.py`
  records such a trace from a running model, in the format of `data/model_inputs/routing_traces/`.

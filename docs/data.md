# Data and measurement setup

| Directory | Contents |
|---|---|
| `single_launch/` | kernel times in short runs from an idle GPU |
| `sustained/` | kernel times, back-to-back launches for 1 s or more, or a loop of iterations |
| `hardware_counters/` | L2 hit rates |
| `model_inputs/` | MoE routing traces and link microbenchmarks |
| `baselines/` | stored predictions of PipeWeave, NeuSight, GenZ, and Roofline |

## Shapes

| Experiment | Cases | File |
|---|---|---|
| Fig. 4, GEMM | 181 A100, 178 B200, 181 B6000, 163 H200, 215 MI210 | `single_launch/gemm.csv` |
| Fig. 5, FA3 and FA4 | 24 each | `single_launch/flash_attention_paper.csv` |
| Fig. 6, L2 hit rate | 1170 on each of 4 GPUs | `hardware_counters/l2_hit_rate.csv` |
| Figs. 7, 8, distributed | 152 collectives, 152 fused kernels | `sustained/distributed_paper.csv` |
| Figs. 9, 10, vLLM | 228 | `sustained/vllm.csv` |
| GEMM, sustained | 161 H200, 178 B200, 181 B6000, 181 A100, 215 MI210 | `sustained/gemm.csv` |
| GEMM, stream-K kernels | 110 H200, 134 B200, 177 B6000 | `single_launch/gemm_stream_k.csv` |
| GEMM, A100 measured again | 181 | `single_launch/gemm_a100.csv` |
| FA3, more shapes | 132 | `sustained/fa3_h200.csv`, `single_launch/fa3_h200_short.csv` (short run), `single_launch/fa3_h200.csv` (L2 flushed) |
| FA4, more shapes | 132 | `sustained/fa4_b200.csv`, `single_launch/fa4_b200_short.csv` (short run), `single_launch/fa4_b200.csv` (L2 flushed) |
| Pruning | 8,846 configurations in 190 search spaces | `sustained/pruning.csv` |
| Distributed, measured again | 304, and 40 Ulysses runs with the original output order | `sustained/distributed.csv` |

One B200 case of Fig. 6 (8192 x 1024 x 8192, tile 128 x 128 x 64, `group_m` 4) has a measured
hit rate of 0. This is a profiler error: the L2 read counter shows 0.7% of the bytes that the
kernel reads. As in the paper, the case counts in the MAE, but not in the MAPE.

## Measurement setup

| Times | Method | L2 state |
|---|---|---|
| GEMM, short run | CUTLASS profiler or ckProfiler, 5 warm-up and 10 timed launches, small-integer data | buffers rotate over more than 3x the L2 |
| GEMM, sustained | CUPTI, Gaussian data<br>MI210: rocprofv3, uniform data | same |
| FA3 and FA4, short run | CUDA events, 5 warm-up and 10 timed launches after 1 s idle, median of 5 runs | one set of inputs, reused |
| FA3 and FA4, L2 flushed | CUDA events, flush and kernel in turn without idle time<br>FA3 in Fig. 5: CPU wall-clock | flushed before every launch |
| FA3, sustained | CUDA events around a graph of launches | one set of inputs, reused |
| FA4, sustained | CUDA events around a graph of launches | up to 16 sets of inputs in turn |
| Distributed, `measured_ms` | ThunderKittens benchmarks, 5 warm-up and 20 timed iterations | ThunderKittens default: flushed for Ulysses only |
| Distributed, `sustained_ms` | CUDA events, about 4 s of iterations | not flushed |
| Pruning | CUDA events around 20 iterations after 5 warm-up iterations, median of five shuffled rounds | not flushed |
| vLLM | decode tokens/s, target input of 1024 tokens, 1024 tokens out | |

We measured the A100 again on an A100 80GB PCIe (300 W). All kernels that stay below the
rated power take 0.76 times as long as in Fig. 4. This is the ratio of the base clock
(1065 MHz) to the maximum clock (1410 MHz), so the A100 of Fig. 4 most likely ran at its
base clock. The refined results use the new measurements.

Main software versions: CUTLASS 4.8, FlashAttention-3 `2e53092`,
FlashAttention-4 `eaf806d` with `nvidia-cutlass-dsl` 4.4.2 and `quack-kernels` 0.4.0, ThunderKittens `4b0aa30d`, vLLM 0.20.1,
PyTorch 2.11.0, CUDA 13.2.

```bash
# GEMM, sustained
cutlass_profiler --operation=gemm --kernels=<kernel> --m=<M> --n=<N> --k=<K> \
  --A=f16:column --B=f16:row --C=f16:column --D=f16:column --providers=cutlass \
  --raster_order=<order> --swizzle_size=<size> --cluster_m=<m> --cluster_n=<n> \
  --llc-capacity=129024 --warmup-iterations=50 --profiling-iterations=0 \
  --profiling-duration=1000 --dist=gaussian,mean:0,stddev:1,scale:-1
# GEMM, single launch: replace the last two lines with
#   --llc-capacity=129024 --warmup-iterations=5 --profiling-iterations=10
# GEMM, MI210
ckProfiler gemm_universal 1 0 0 2 0 1 <M> <N> <K> <strides> 1 5 10 4096
```

The measurement scripts are in [`measurement/`](../measurement/README.md). The reproduction of the
paper does not need them.

## Columns

| File | Columns |
|---|---|
| `gemm*.csv` | `tile_*`, `stages`: tile and pipeline buffers<br>`cluster_*`, `raster_order`, `swizzle_size`: launch order<br>`kernel`: profiler name<br>`mfma_shape`: matrix instruction of the MI210<br>`gemm_stream_k.csv`: the fastest stream-K kernel of each shape. B6000: mean of two runs, with CUTLASS built for stream-K |
| `fa*.csv` | `l2_section`: section size of the FA4 tile order<br>`in_paper`: 1 for the shapes of Fig. 5 |
| `distributed.csv` | `measured_ms`: median of three rounds<br>`sustained_ms`: mean of a run of about 4 s<br>`variant`: `offset` is Ulysses with the rank-offset output order, used in the results |
| `distributed*.csv` | `N`: N x N tensor per GPU<br>`comm_sms`: streaming multiprocessors (SMs) for communication<br>`B`, `seq_len`, `H`, `D`: batch, sequence length, heads, head dimension |
| `pruning.csv` | `set`: test or development spaces<br>`framework`, `ranks`, `shape`: one search space<br>`group_m`: row grouping of the tiles |
| `vllm.csv` | `tp`, `pp`: tensor and pipeline parallelism<br>`measured_tps`: decode tokens/s |
| `l2_hit_rate.csv` | `group_m`: row grouping of the tiles |

`sm_clock_mhz` is the measured SM clock, kept for comparison with the predicted clock. In
`distributed_paper.csv`, the H200 all-to-all and Ulysses cases ran with batch
size 1. In `distributed.csv`, they run with batch size `B`.

The B200 all-to-all predictions of the paper use batch size 1, although the runs use `B`.
`python run.py paper` keeps this to reproduce Fig. 7, and also prints the result with the
batch size of the runs.

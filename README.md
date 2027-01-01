# TileSight

This repository is the artifact of the paper
**TileSight: Rethinking Tile-Centric Analytical GPU Performance Modeling from
Cores to Clusters**. It recomputes the modeling
results of the paper on a CPU and draws the figures.

## Overview

TileSight predicts how fast a GPU kernel runs, without running it. Modern GPU kernels split
their work into tiles. TileSight takes this tile program and a description of the GPU, and
works out which operations overlap, which data the caches reuse, and which resource is the
bottleneck. The same model covers one kernel, several GPUs that communicate, and LLM
serving.

<p align="center">
  <img src="docs/overview.png" width="100%" alt="TileSight design overview">
</p>

*Fig. 1 of the paper, for an all-gather followed by a GEMM. (a, b) The workload and the
schedule define a tile program. (c, d) The hardware and the relations between tiles
determine the costs. (e, f) The model derives the overlap and reports time, cache hit rates,
and utilization.*

## What the artifact provides

- The TileSight model for matrix multiplication (GEMM), FlashAttention-3/4 (FA3,
  FA4), collectives, fused computation-communication kernels, L2 hit rates, and
  vLLM throughput.
- Two model versions. `paper` is the model of the paper and reproduces its numbers.
  `refined` also models the GPU power limit (DVFS) and describes communication in more
  detail.
- Measurements on A100, H200, B200, RTX PRO 6000 (B6000), MI210, and MI325X.

## Quick start

Requirements: x86-64 Linux, Python 3.12 or newer, 32 GB of memory. No GPU.

```bash
./setup.sh
source venv/bin/activate
python run.py smoke      # installation check, about 15 s
python run.py            # all results, about 20 min
```

The times are for 32 worker processes (`--jobs N` to change). Both commands write tables
and CSV files to `results/`, compare the errors with `expected/`, and should end with
`Overall: PASS`. The second one also draws the figures.

The folders `micro_benchmark/` and `measurement/` are optional. Use them to calibrate the model for your own GPU,
or to measure new cases. The two commands above do not need them.

## Figure preview

<p align="center">
  <img src="prebuilt/figures/paper/fig04_gemm.png" width="98%" alt="GEMM, model of the paper">
</p>
<p align="center">
  <img src="prebuilt/figures/refined/gemm.png" width="56%" alt="GEMM, refined model">
  <img src="prebuilt/figures/refined/flash_attention.png" width="38%" alt="FlashAttention, refined model">
</p>

All figures are in [`prebuilt/figures/`](prebuilt/figures/) as PNG and PDF.

## Extend TileSight

TileSight is not limited to the kernels and GPUs in the paper. You can describe a new
kernel or change the hardware in a few lines, and get a prediction in seconds, without a
GPU.

**Write a kernel.** The syntax is close to
[TileLang](https://github.com/tile-ai/tilelang), with the same buffers, copies, and
pipelined loops:

```python
import tilesight as sight                      # with refined/model on the Python path

M, N, K = 8192, 8192, 8192
kb = sight.KernelBuilder("main", grid={"n": N // 128, "m": M // 128}, threads=384)
A, B, C = kb.tensor("A", (M, K), "bf16"), kb.tensor("B", (K, N), "bf16"), kb.tensor("C", (M, N), "bf16")
a, b = kb.shared("a", (128, 64), "bf16", stages=4), kb.shared("b", (64, 128), "bf16", stages=4)
acc, out = kb.fragment("acc", (128, 128), "fp32", carried=True), kb.fragment("out", (128, 128), "bf16")
with kb.loop("k", K // 64, stages=4) as loop:
    kb.copy(A["m", "k"], a)
    kb.copy(B["k", "n"], b)
    kb.gemm(a, b, acc)
    with loop.epilogue():                      # after the last iteration: C = relu(A @ B)
        kb.elementwise("relu", [acc], out, (("max", 1.0, "cuda"),))
        kb.copy(out, C["m", "n"])
program = kb.program()
```

**Change the hardware.** Start from a GPU and overwrite its parameters:

```python
from tilesight.arch.h200_sxm import H200_SXM

arch = H200_SXM().set_to_microbench()
arch.ddr_bandwidth *= 2                        # HBM bandwidth
arch.l2_capacity = 80 * 1024**2
result = sight.analyze(program, arch, options=sight.Options(cache="fast"))
print(result.launches["main"].kernel_body_s)
```

**Get a report.** The report lists the time, clock, power by source, cache hit rates, and
the cost of each operation. It also exports a timeline for
[Perfetto](https://ui.perfetto.dev). `python examples/report.py` writes this one for
FlashAttention-3 on the H200. It shows how the operations of one tile overlap on each
hardware resource:

<p align="center">
  <img src="prebuilt/report/fa3_h200_perfetto.png" width="100%" alt="FlashAttention-3 on the H200 in Perfetto">
</p>

| Example | Description |
|---|---|
| `python examples/report.py` | Report the performance of FlashAttention or a GEMM on the H200 or B200 |
| `python examples/custom_kernel.py` | Write a new kernel and print its report |
| `python examples/b200_kernel.py` | Write a B200 kernel with tensor memory, and compare fused and separate kernels |
| `python examples/multi_gpu_kernel.py` | Run this kernel on 8 GPUs, overlapped with an all-gather |
| `python examples/custom_hardware.py` | Change the SM count, HBM bandwidth, L2 capacity, or power limit |
| `python examples/schedule_search.py` | Search tile shapes, stages, and launch orders |
| `python examples/stream_k.py` | Predict GEMM kernels that split tiles between SMs (stream-K) |
| `python examples/calibrated_gpu.py` | Put your own microbenchmark results into the model |

Start with the [customization guide](docs/customization.md). The
[syntax reference](docs/syntax.md) lists all calls next to their TileLang form.

## Results of the paper

MAPE is the mean absolute percentage error, and wMAPE weights each case by its
measured time. MAE is the mean absolute error in percentage points (pp).

| Figure | Experiment | Metric | Paper | Artifact |
|---|---|---|---:|---:|
| Fig. 4 | GEMM | MAPE | 12.35% | 12.35% |
| Fig. 5 | FA3 on H200 | wMAPE | 15.89% | 15.89% |
| Fig. 5 | FA4 on B200 | wMAPE | 9.01% | 9.01% |
| Fig. 6 | L2 hit rate, A100 / H200 / B200 / B6000 | MAE (pp) | 1.46 / 0.86 / 1.04 / 0.78 | 1.46 / 0.88 / 1.05 / 0.78 |
| Fig. 7 | Collectives | wMAPE | 12.22% | 12.22% |
| Fig. 8 | Fused kernels | wMAPE | 14.83% | 14.92% |
| Figs. 9, 10 | vLLM throughput | wMAPE | 12.94% | 12.94% |

## Refined model

Errors of the paper's model and of the refined model on the same measurements. Short
runs start from an idle GPU. In sustained runs, the clock settles at the power limit.

| Figure | Experiment | Metric | Short runs: paper / refined | Sustained runs: paper / refined |
|---|---|---|---:|---:|
| Fig. 4 | GEMM on H200, B200, B6000, A100, 701 cases | MAPE | 14.80 / 6.19% | 15.64 / 6.11% |
| Fig. 5 | FA3 on H200, 132 shapes | wMAPE | 5.25 / 6.88% | 7.62 / 3.99% |
| Fig. 5 | FA4 on B200, 132 shapes | wMAPE | 8.48 / 4.06% | 10.31 / 2.60% |
| Fig. 7 | Collectives, 152 cases | wMAPE | 11.82 / 1.69% | 11.72 / 1.64% |
| Fig. 8 | Fused kernels, 152 cases | wMAPE | 25.76 / 9.64% | 23.38 / 9.39% |

The [result matrix](docs/result_matrix.md) lists the results per GPU, the DVFS
ablation, and the baselines.

## Repository layout

| Path | Contents |
|---|---|
| `run.py`, `plots.py` | workflow and plotting |
| `paper/` | model of the paper and its experiments |
| `refined/` | refined model and experiments |
| `data/` | measurements, baseline predictions, and model inputs |
| `expected/` | reference results |
| `examples/` | customization examples |
| `micro_benchmark/` | microbenchmarks to calibrate the model for a GPU |
| `measurement/` | scripts to repeat the measurements |
| `docs/` | result tables, model and data description |
| `prebuilt/` | figure previews and an example report |

## Documentation

- [Result matrix](docs/result_matrix.md)
- [Refined model](docs/features.md)
- [Customization guide](docs/customization.md)
- [Syntax reference](docs/syntax.md)
- [Data and measurement setup](docs/data.md)
- [Microbenchmarks](micro_benchmark/README.md)
- [Measurement scripts](measurement/README.md)

Released under the [MIT license](LICENSE).

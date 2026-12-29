# TileSight

TileSight is an analytical performance model for GPU kernels. It takes a tile program and a
hardware specification, and predicts execution time, cache hit rates, power, and clock frequency.
It supports single-GPU kernels and multi-GPU kernels with communication, and runs on a CPU.

<p align="center">
  <img src="docs/overview.png" width="100%" alt="TileSight design overview">
</p>

*Overview, for an all-gather followed by a GEMM. (a, b) Workload and schedule. (c, d) Hardware and
tile-level costs. (e, f) Overlap analysis and results.*

## Install

TileSight requires Python 3.10 or newer.

```bash
git clone https://github.com/tile-ai/TileSight.git
cd TileSight
python -m pip install -e .
```

## Quick start

The following program models `C = relu(A @ B)` on the H200. The syntax follows
[TileLang](https://github.com/tile-ai/tilelang).

```python
import tilesight as sight
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.power import predict

M, N, K = 8192, 8192, 8192
kb = sight.KernelBuilder("main", grid={"n": N // 128, "m": M // 128}, threads=384)
A, B, C = kb.tensor("A", (M, K), "bf16"), kb.tensor("B", (K, N), "bf16"), kb.tensor("C", (M, N), "bf16")
a, b = kb.shared("a", (128, 64), "bf16", stages=4), kb.shared("b", (64, 128), "bf16", stages=4)
acc, out = kb.fragment("acc", (128, 128), "fp32", carried=True), kb.fragment("out", (128, 128), "bf16")
with kb.loop("k", K // 64, stages=4) as loop:
    kb.copy(A["m", "k"], a)
    kb.copy(B["k", "n"], b)
    kb.gemm(a, b, acc)
    with loop.epilogue():                      # after the last iteration
        kb.elementwise("relu", [acc], out, (("max", 1.0, "cuda"),))
        kb.copy(out, C["m", "n"])
program = kb.program()

arch = H200_SXM().set_to_microbench()
options = sight.Options(cache="fast")
result = sight.analyze(program, arch, options=options)      # maximum clock
print(result.launches["main"].kernel_body_s)
p = predict(program, arch, options=options)                 # clock under the power limit
print(p.kernel_body_s, p.f_eff_hz, p.power_w)
```

`python examples/report.py` prints the time, clock, power, cache hit rates, and cost of each operation.
It also exports a [Perfetto](https://ui.perfetto.dev) trace. The trace below shows FlashAttention-3 on the H200.

<p align="center">
  <img src="docs/fa3_h200_perfetto.png" width="100%" alt="FlashAttention-3 on the H200 in Perfetto">
</p>

## Customization

### Kernel

A kernel is a grid of tiles with buffers, loops, and operations. The main loop of FlashAttention is:

```python
with kb.loop("kv", seq // BK, stages=2) as loop:
    kb.copy(K["head", tiles("kv"), :], k, window_offset=1)
    kb.gemm(q, k, s, transpose_b=True, actor="tensor", window_offset=1)
    kb.elementwise("softmax", [s, kb.row_state(state)], p, SOFTMAX, updates=[state],
                   actor="softmax", window_offset=1)
    kb.mul(o, kb.row_state(state), o, actor="softmax", window_offset=1)
    kb.copy(V["head", tiles("kv"), :], v)
    kb.gemm(p, v, o, actor="tensor")
```

Operations with different `actor` names run concurrently. `window_offset=1` overlaps an operation with
the previous iteration. The complete program is in [`examples/attention.py`](examples/attention.py), and the
[syntax reference](docs/syntax.md) lists all operations.

### Hardware

The specification of a GPU is a Python object. Its fields can be changed before the analysis:

```python
arch = H200_SXM().set_to_microbench()
arch.ddr_bandwidth *= 2                    # HBM bandwidth
arch.l2_capacity = 80 * 1024**2            # L2 capacity
sight.analyze(program, arch, options=options)
```

[`examples/custom_hardware.py`](examples/custom_hardware.py) also changes the number of SMs.

### Power limit

`predict` returns the time, clock, and power under sustained load. `predict_run` models a short run
that starts from an idle GPU. `power_limit_w` sets the board power limit for `predict`:

```python
from tilesight.power import predict, predict_run

arch = H200_SXM().set_to_microbench()
predict(program, arch, options=options)                      # 700 W, the default of the H200
predict(program, arch, options=options, power_limit_w=500)
predict_run(program, arch, options=options, launches=10, warmup=5)
```

[`examples/dvfs.py`](examples/dvfs.py) compares a GEMM on the H200 and B200:

```text
GEMM 8192 x 8192 x 8192, BF16, Gaussian data
H200_SXM
  maximum clock     1335.3 us   1730 MHz
  10 launches       1542.6 us
  sustained load    1758.3 us   1356 MHz    690 W, limited by: board
  largest terms    tensor_bf16_flop 313 W, tma_l2_byte 70 W, mem_static 61 W, tma_dram_byte 55 W
B200
  maximum clock      615.6 us   1800 MHz
  10 launches        751.1 us
  sustained load     942.2 us   1060 MHz    990 W, limited by: board
  largest terms    tensor_bf16_flop 378 W, leak 121 W, tma_l2_byte 91 W, tma_dram_byte 82 W
```

### Interconnect

`Node` models the GPUs behind one NVSwitch. The number of GPUs, the link bandwidth, and the engine that
moves the data can be changed:

```python
from dataclasses import replace
from tilesight.distributed import AllGather, B200_NVLINK, CopyEngine, Multicast, Node

link = replace(B200_NVLINK, link_gbs=378)               # half of the measured bandwidth
node = Node("b200", ranks=8, link=link)
node.predict(program, AllGather("A", dim=0, engine=CopyEngine()))

multicast = Multicast(sms=8, tile=(256, 128))           # 8 SMs send A
node.predict(program, AllGather("A", dim=0, engine=multicast))
```

The kernel and its communication overlap and share the L2 and HBM bandwidth. [`tilesight.examples.collectives`](tilesight/examples/collectives.py)
models standalone collectives. The all-reduce model includes the contention between in-switch reduction
and broadcast.

## Examples

| Example | Description |
|---|---|
| `python examples/gemm.py` | GEMM on the H200 |
| `python examples/attention.py` | FlashAttention on the H200 |
| `python examples/custom_kernel.py` | GEMM with bias and ReLU |
| `python examples/b200_kernel.py` | GEMM with bias and ReLU on the B200, fused and as separate kernels |
| `python examples/multi_gpu_kernel.py` | The B200 kernel on 8 GPUs with an all-gather |
| `python examples/dvfs.py` | Clock and power of a short run and under sustained load |
| `python examples/custom_hardware.py` | SM count, HBM bandwidth, L2 capacity, and power limit |
| `python examples/schedule_search.py` | Search over tile shapes, stages, and launch orders |
| `python examples/report.py` | Report and Perfetto trace of FlashAttention or a GEMM |
| `python -m tilesight.examples.distributed_gemm` | All-gather + GEMM and GEMM + reduce-scatter from ThunderKittens |
| `python -m tilesight.examples.ulysses` | Ulysses attention on 8 GPUs |
| `python -m tilesight.examples.collectives` | All-reduce, all-gather, reduce-scatter, and all-to-all |

[`tilesight/examples/`](tilesight/examples/README.md) contains more tile programs, including GEMM variants,
convolution, reductions, normalization, multi-head latent attention, and Mamba-2.
[`micro_benchmark/`](micro_benchmark/README.md) contains the benchmarks that measure a GPU.

## Layout

| Path | Content |
|---|---|
| `tilesight/program/` | Kernel builder, analysis, and results |
| `tilesight/examples/` | Tile programs |
| `tilesight/arch/` | Hardware specifications |
| `tilesight/power/` | Power model and DVFS |
| `tilesight/distributed/` | Multi-GPU kernels and collectives |
| `tilesight/core/` | Scheduling and cache models |
| `micro_benchmark/` | CUDA and HIP microbenchmarks |

## Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

[MIT license](LICENSE).

# Syntax reference

A kernel is a Python function that fills a `KernelBuilder` and returns `kb.program()`.

```python
import tilesight as sight

def scale(m, n, factor_ops=1):
    kb = sight.KernelBuilder("main", grid={"n": n // 256, "m": m // 64}, threads=256)   # one tile per block
    X, Y = kb.tensor("X", (m, n), "fp16"), kb.tensor("Y", (m, n), "fp16")            # global memory
    x, y = kb.fragment("x", (64, 256), "fp16"), kb.fragment("y", (64, 256), "fp16")  # registers
    kb.copy(X["m", "n"], x)                                                          # load a tile
    kb.elementwise("scale", [x], y, (("mul", factor_ops, "cuda"),))                  # compute
    kb.copy(y, Y["m", "n"])                                                          # store it
    return kb.program()
```

## From TileLang

| TileLang | TileSight |
|---|---|
| `with T.Kernel(ceildiv(N, bn), ceildiv(M, bm), threads=128) as (bx, by):` | `kb = sight.KernelBuilder("main", grid={"n": N // bn, "m": M // bm}, threads=128)` |
| `A: T.Tensor((M, K), dtype)` | `A = kb.tensor("A", (M, K), "bf16")` |
| `T.alloc_shared((bm, bk), dtype)` | `a = kb.shared("a", (bm, bk), "bf16", stages=3)` |
| `T.alloc_fragment((bm, bn), accum_dtype)` | `acc = kb.fragment("acc", (bm, bn), "fp32", carried=True)` |
| `for k in T.Pipelined(ceildiv(K, bk), num_stages=3):` | `with kb.loop("k", K // bk, stages=3) as loop:` |
| `T.copy(A[by * bm, k * bk], A_shared)` | `kb.copy(A["m", "k"], a)` |
| `T.gemm(A_shared, B_shared, C_local)` | `kb.gemm(a, b, acc)` |
| `T.copy(C_local, C[by * bm, bx * bn])` after the loop | `kb.copy(out, C["m", "n"])` in `with loop.epilogue():` |

## Kernel and launch order

`sight.KernelBuilder(name, grid=..., threads=..., cluster=(1, 1, 1), dispatch_order="linear_block_id", unit_pipeline=None)`

- `grid` names the tile axes and their number of tiles. The first axis is the fastest, as `blockIdx.x`.
- `dispatch_order` is the order in which tiles start. It changes the cache reuse, not the work:
  `"linear_block_id"`, `CutlassSm90(max_swizzle_size=8)`, `PanelSwizzle(row_panel, column_panel)`,
  or `ExplicitOrder(((0, 0), (0, 1), ...))` with any order. They are in
  `tilesight.program.contract`.
- `unit_pipeline=sight.UnitPipeline(producer_prefetch=True, accumulators=2)` describes a persistent
  kernel that loads the next tile while it computes the current one.

## Buffers

| Declaration | Storage |
|---|---|
| `kb.tensor(name, shape, dtype)` | global memory |
| `kb.shared(name, shape, dtype, stages=1)` | shared memory, `stages` copies for a pipelined loop |
| `kb.fragment(name, shape, dtype, carried=False)` | registers |
| `kb.tmem(name, shape, dtype, stages=1, carried=False)` | tensor memory (B200) |

`carried=True` keeps the value between loop iterations. Common data types are `bf16`, `fp16`,
`fp32`, `fp8_e4m3`, `int8`, and `int32`. A kernel that needs more shared or tensor memory than an SM has
is rejected with an error.

## Loops

`with kb.loop("k", trips, stages=4) as loop:` is a software pipeline with 4 stages. Without
`stages`, iterations run one after the other. `with loop.prologue():` and `with loop.epilogue():`
hold the work before and after the loop, once per tile.

## Copies and tensor slices

`kb.copy(src, dst, engine=None, name=None)` moves a tile between a tensor and a buffer, or between
two buffers. The engine is `"tma"` for shared memory and `"ldst"` for registers by default.
`"cp_async"` is the third choice. A copy does not change the data type: use `kb.cast`.

A slice has one entry per tensor dimension:

| Entry | Meaning |
|---|---|
| `A["m", "k"]` | tile along every dimension, where `"m"` and `"k"` are grid axes or loops |
| `tiles("m")` | tile along this dimension, if others are not tiled (`from tilesight.program.builder import tiles`) |
| `"batch"` or `("batch", "head")` | one index, selected by these axes |
| `:` | the whole dimension |

For example, `Q["batch", tiles("q"), "head", :]` is a tile of the queries of one head.

## Computation

| Call | Work |
|---|---|
| `kb.gemm(a, b, acc, transpose_b=False)` | `acc += a @ b` on the tensor cores |
| `kb.add(a, b, out)`, `sub`, `mul`, `div`, `maximum`, `minimum`, `fma(a, b, c, out)` | arithmetic |
| `kb.exp2(a, out)`, `kb.unary("rsqrt", a, out)` | `exp`, `exp2`, `log`, `log2`, `sqrt`, `rsqrt` on the special function units, and `neg`, `abs` |
| `kb.reduce_sum(x, out, axis=1)`, `kb.reduce_max(...)` | reduction along an axis |
| `kb.cast(a, out)` | data type conversion |
| `kb.elementwise(name, [inputs], out, ((operation, count, engine), ...))` | anything else: operations per output element, on `"cuda"` or `"sfu"` |

Each call takes `name=` for the reports and `actor=` for the group of threads that runs it. Actors
work concurrently, and one actor runs its operations in order.

## Prediction

```python
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.power import predict, predict_run

program, arch = scale(8192, 8192), H200_SXM().set_to_microbench()
options = sight.Options(cache="fast", ii_mode="periodic_best")
context = sight.Context(latency_model="arch")

fixed = sight.analyze(program, arch, options=options, context=context)                   # fixed clock
long = predict(program, arch, options=options, context=context)                       # sustained load
short = predict_run(program, arch, launches=10, warmup=5, options=options, context=context)   # from an idle GPU

print(fixed.launches["main"].kernel_body_s, long.kernel_body_s, short.mean_s)         # seconds
print(long.f_eff_hz, long.power_w, long.solution.limited_by)                          # clock and power
print(long.solution.power.terms())                                                    # power of each source, W
print(sight.format_op_table(sight.op_table(long.result)))                                   # time and traffic per operation
print(long.result.cache[0].per_access[0].l1_5_hit_rate)                               # cache hit rates per tensor access
sight.export_perfetto(long.result, "scale.trace.json")                                   # timeline
```

- `ii_mode="resource_ii"` is a fast bound from the resources. `"periodic_best"` also searches the
  order of the operations and is needed for a full timeline.
- `latency_model="arch"` adds the measured latencies of the GPU.
- `data=` of `predict` is the type of input data, such as `"gaussian"` or `"zero"`. It changes the power.

## Several GPUs

```python
from tilesight.distributed.node import AllGather, CopyEngine, Multicast, Node

node = Node("b200", ranks=8)                      # or "h200"
```

`link=replace(B200_NVLINK, link_gbs=378)` sets another link bandwidth, in GB/s per direction. It applies to
all communication, including all-reduce, whose contention ratios stay as measured.

`node.predict(program, communication)` predicts a kernel that overlaps with its communication:

| Communication | Meaning |
|---|---|
| `AllGather("A", dim=0, engine=Multicast(sms=8, tile=(256, 128)))` | input `A` is split over the GPUs along `dim`, and 8 SMs send it in blocks |
| `AllGather("A", dim=0, engine=CopyEngine())` | the same with copy engines, without SMs |
| `AllToAll("A", dim=0)` | every part of the input comes from another GPU |
| `ReduceScatter("C", dim=0)` | each tile of the output is added to the memory of its owner |

`node.sequence(Collective("all_gather", size), node.compute(program))` runs them one after the other.

## Hardware

A GPU is a Python object from `tilesight.arch` (`H200_SXM`, `B200`, `B6000`, `A100`, `MI210`, and others). Overwrite
its fields to model other hardware:

| Field | Meaning |
|---|---|
| `sm_count` | number of SMs |
| `fp16_tensor_flops` | tensor-core rate of the whole GPU |
| `sfu_flops` | rate of `exp2`, `rsqrt`, and similar operations, whole GPU |
| `fma_lanes_per_cycle`, `alu_lanes_per_cycle` (H200), `fp32_cuda_core_flops` (other GPUs) | scalar rate, per SM and cycle or for the whole GPU |
| `ddr_bandwidth`, `l2_bandwidth`, `l1_5_bandwidth`, `smem_bandwidth` | bandwidth of the whole GPU |
| `l2_capacity` | effective L2 capacity |
| `configurable_smem_capacity` | shared memory per SM. A program that needs more is rejected |

Most rates are for the whole GPU, so a change of `sm_count` must also scale the rates of the SMs, as in
[`examples/custom_hardware.py`](../examples/custom_hardware.py).

`predict(program, arch, power_limit_w=500)` sets the board power limit for sustained load, in W.

`sight.analyze(program, arch, context=sight.Context(clock_overrides={"sm": 1.2e9}))` fixes the clock, in Hz. This is the
clock of the SM domain only: tensor and CUDA cores, shared and tensor memory, and registers. HBM has its own clock
and keeps its bandwidth. The L2 also has its own clock on the H200 and B200, and follows the SM clock on the A100
and MI210.

# TileSight new API 独立调用与输入审计

本文只记录 TileSight new API 实际接受和产生的数据，不讨论如何修改
`KernelPlan`。目的是先固定下游事实，再据此设计上游抽象。

## 1. 已跑通链路

II 实验入口：`experiments/reproducers/run_tilesight_new_api_gemm.py`。

```text
手写 GEMM 语义
  -> GemmOpSpec
手写执行/流水描述
  -> KernelIR
  -> BoundGemmCostOracle
  -> PeriodicDAG
  -> schedule_periodic_dag
  -> best/worst ScheduleWitness
  -> GeneralGemmResult
```

整条链不导入 `tilesight_for_tilelang`，也不读取 `KernelPlan`。建模在 CPU
完成，GPU 只在以后与 CUPTI ground truth 对比时需要。

复现：

```powershell
..\TileSight_author\.venv\Scripts\python.exe `
  experiments\run_tilesight_new_api_gemm.py `
  --tilesight-python-path ..\TileSight_author `
  --arch h100_sxm `
  --sizes 4096 8192
```

## 2. 当前手写 GEMM

```text
shape             4096^3 / 8192^3
CTA tile          128x128x32
warp tile         64x64x32
logical threads   128
stages            3
dtype             FP16
accumulator       FP32
cluster           1x1x1
scheduler         static
K-loop phases     load_A, load_B, mma
```

资源顺序被手写为：

```text
tma:     load_A -> load_B -> next iteration load_A
tensor:  mma -> next iteration mma
```

A/B shared buffer 各有三个 slots；其 lifetime 从对应 TMA load start 延续到
MMA done。Accumulator 由 `mma(i) -> mma(i+1)` 的 distance-1 carry 表达。

## 3. 实际输入字段

以下是成功调用实际消费的字段集合。字段是否应该进入未来 `KernelPlan`，
需要在后续设计中另行判断。

### 3.1 语义算子 `GemmOpSpec`

| 类别 | 字段 |
| --- | --- |
| problem | `m`, `n`, `k`, `batch` |
| storage | `a_storage_dtype`, `b_storage_dtype`, `result_storage_dtype` |
| compute | `compute_dtype`, `accumulation_dtype`, `engine` |
| identity | `op_id`, optional attrs |

### 3.2 kernel 和 launch

| 类别 | 字段 |
| --- | --- |
| schedule params | `tile`, `warp_tile`, `mma_type` |
| memory/cache compatibility | `mem_levels` |
| traversal | `row_panel`, `column_panel`, `raster_axis` |
| launch identity | launch name、mainloop name |
| logical work | `work_grid` |
| physical launch | `physical_grid`, `threads`, `cluster` |
| scheduling policy | `scheduler`, `residency`, optional swizzle |

`general_gemm` 当前要求 non-clustered、static、one-CTA-per-work-tile，且
`threads == tile_M/warp_M * tile_N/warp_N * 32`。

### 3.3 periodic loop

| 类别 | 字段 |
| --- | --- |
| loop | name、iterations、stages |
| buffer | shape、dtype、scope、slots、execution scope |
| actor | name、execution scope/domain、optional serial resource |
| phase work | kind、bytes/FLOPs、engine、operation attrs |
| data flow | reads、writes、explicit event dependencies |
| cross-iteration | state carry distance/lag |
| storage reuse | acquire/release event、capacity、minimum residence |
| schedule window | phase occurrence 的 `window_offset` |
| arbitration | 每个 exclusive resource 的 cyclic phase order |

### 3.4 cost 和 search policy

| 类别 | 字段 |
| --- | --- |
| profile | `legacy_calibrated` 或 `native_periodic` |
| II selection | `resource_ii`, `periodic_best`, `periodic_worst` |
| cache | policy、sample budget、seed、optional histogram/jitter |
| search | exact/auto/beam、ordering budget、beam width、solver |
| throughput | dtype fallback policy |
| architecture | compute throughput、memory hierarchy、capacity、SM count、PTX primitive query |

## 4. 独立运行结果

H100 SXM microbenchmark profile：

| shape | resource/best/worst II | single-CTA K-loop boundary | legacy full-grid body |
| --- | ---: | ---: | ---: |
| 4096^3 | 198.868 ns | 25.643 us | 218.955 us |
| 8192^3 | 198.868 ns | 51.098 us | 1690.100 us |

两组的 `best == worst`，`orderings_explored == 1`，不是 scheduler 没有
best/worst 能力，而是当前输入已经固定 TMA 顺序，且 tensor resource 只有
一个 phase。这个三阶段 DAG 没有第二种仲裁顺序可供比较。

每个 witness 同时返回：

- II；
- 每个 phase 的 steady-state start offset；
- 每个 exclusive resource 的 cyclic order；
- search 是否完整及搜索/不可行/不支持候选数。

### 4.1 generic native executor 的 grid/wave 实验

`native_periodic` GEMM profile 不是 new API 的全部。独立的 generic
`model_native` executor 可以把 periodic region、residency、work grid 和一次
launch 组合成完整 kernel latency。实验入口：
`experiments/reproducers/run_tilesight_new_api_wave_scan.py`。

H100 PCIe 上保持单 CTA 工作量为 `128x128x8192`，只改变 grid CTA 数。每个
case 用 Nsight Systems CUPTI activity 捕获 20 次 kernel；实验驱动不创建 CUDA
event。物理执行已由 NCU 确认为 114 SM、1 CTA/SM。

早期未绑定 context 的 wave scan 保留在
`artifacts/tilesight-new-api-native-wave-scan*.json`，仅用于说明为什么需要
`WaveCostContext`，不再作为当前结果。adapter-side context wrapper 完成后，真实
TileLang TIR/CUDA → Plan → new API 的同形状结果为：

| grid CTA | new API waves | model kernel body | CUPTI | 误差 |
| ---: | ---: | ---: | ---: | ---: |
| 114 | 1 | 128.424 us | 163.689 us | -21.5% |
| 115 | 2 | 174.764 us | 233.633 us | -25.2% |

这次 residency 不是 `auto` 碰巧得到的 1。generated CUDA extractor 恢复 256
物理线程、producer `128×24 regs`、consumer `128×240 regs`；物理 resolver 得到
register-limited 1 CTA/SM，再通过
`NativeModelOptions(resident_ctas_per_sm=1)` 显式输入。因此 provenance 为：

```text
residency_source = explicit_option
tail_context_binding = bound       # 115 CTA case
```

grid/wave 结构已经正确，tail 也不再被当作完整 114-SM wave。114→115 的模型增量
为 46.34 us，CUPTI 增量为 69.94 us。剩余误差是 cost/具体实现差距：模型作为
achievable bound 对 full-wave II 和单 CTA tail 都更乐观，而不是 tail hook 没接上。

### 4.2 官方通用 DAG 示例已经跑通

作者仓库提供的首选通用 DAG 示例是：

```powershell
cd ..\TileSight_author
.\.venv\Scripts\python.exe `
  -m tilesight.tilesight_new_api.examples.native_nested_regions
```

它不调用 FA3/FA4 专用 adapter，而是完整经过：

```text
Kernel frontend
  -> KernelIR
  -> PeriodicLoopIR
  -> lower_periodic
  -> PeriodicDAG
  -> recursive RegionIR
  -> model_native
  -> II + first/steady/drain + residency/waves + grid latency
```

本地实际输出的关键结果是：

```text
inner K-loop iterations = 64
periodic best II        = 8 ns
per work-unit region    = 1.052 us
work units              = 8
resident CTAs/SM        = 2
waves                   = 2
kernel body             = 3.072 us
launch                  = 2.000 us
total                   = 5.072 us
```

这个示例使用合成 architecture 和显式 `Timing`，而且多 CTA 路径选择的是
`resource_bound_nonconstructive`。所以它是很好的接口 contract case，不是 GPU
准确率用例。我们应先把它纳入本仓库回归，再逐步用 TileLang 提取结果替换手写
phase、region 和 launch。

作者的 `examples.fa3` 也已跑通。它是更丰富的 DAG 语法参考，包含六个 phase、
三个 actor、两个 loop-carried state、两个 pipeline buffer 和三组固定 resource
order。其 lowered `PeriodicDAG` 得到：

```text
resource lower bound = 84 ns
periodic best/worst  = 84 / 84 ns
orderings explored   = 1
```

这里只有一个 ordering，是因为 TMA、Tensor 和 CUDA 顺序都由源码窗口显式固定。
FA3 示例的完整 kernel 结果随后交给专用 FA3 adapter；我们当前只把它作为 DAG
结构测试，不把专用空间模型作为第一优先级。

作者没有把“多个自由 resource order 得到不同 II”做成单独 example，但提供了
官方 scheduler 测试：

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests\test_periodic_schedule.py::test_best_and_worst_are_finite_work_conserving_order_envelope
```

该测试也已本地通过。同一个四-phase DAG 的 `resource_ii=4`、best II=4、worst
II=7，正好可作为我们下一条多-order contract case。它比 FA3 更适合验证
TileSight 是否搜索了不同合法顺序，以及固定 TileLang 实现顺序后会落在哪个 II。

### 4.3 DAG 接口的实际分层

new API 提供两层 DAG 接口：

```text
frontend/frozen IR
  Buffer / Actor / Phase / Event / Dependency / StateCarry /
  PipelineBuffer / ResourceSequenceIR / PeriodicLoopIR
          |
          | lower_periodic(kernel, loop, oracle)
          v
scheduler IR
  PeriodicDAG(
    Phase(Timing + ResourceUse + iteration_offset),
    Dependency(iteration_distance + min_delay),
    TokenBuffer(capacity),
    FixedResourceOrder,
  )
```

lowering 会机械生成以下约束：

- `Phase.reads/writes`：同一语义迭代的 producer-done → consumer-start；
- `Actor.sequence(...)`：actor 的循环 issue/completion 顺序；
- `StateCarry`：显式跨迭代 recurrence；
- `PipelineBuffer`：`acquire(i + capacity) >= release(i)` 的复用 credit；
- `ResourceSequenceIR`：必须覆盖某个独占资源的所有使用者，形成固定循环仲裁顺序。

若没有 `FixedResourceOrder`，`schedule_periodic_dag()` 会搜索合法 resource order，
返回 best/worst envelope 和 witness；若已有实现顺序，可以用
`evaluate_resource_ordering()` 直接验证一组具名 order，而不必重建 DAG。这个接口
正好对应我们的两个分析模式：自由搜索用于 achievable bound，提取到的固定顺序
用于 implementation-aware analysis。

## 5. 已暴露的下游边界

### 5.1 H100 PCIe architecture profile 尚不能原生绑定

作者仓库的 `H100_PCIE` 缺少 `general_gemm` 要求的
`get_tensor_core_minimum_ptx()`。原生调用会抛出明确的
`ModelingValidationError`。本实验没有注入 compatibility patch，而使用作者
示例也支持的 H100 SXM profile 跑通链路。

### 5.2 general-GEMM profile 与 generic native executor 是两层接口

`native_periodic` 返回 single-CTA periodic witness 和自然有限 K-loop boundary，
但 `kernel_body_s` 为 `None`；这只说明 `model_general_gemm(...,
profile="native_periodic")` 没有自行调用空间 executor。把同一个 `KernelIR`、
cost oracle 和递归 periodic region 交给 generic `model_native`，可以得到
residency、整数 waves、tail、kernel body 和 launch 在内的完整结果。

因此旧结论“完整 grid latency 只有 legacy profile 提供”不成立。准确的接口
边界是：

```text
model_general_gemm(native_periodic)
  -> GEMM cost binding + per-CTA periodic result

model_native(KernelIR, RegionIR, oracle)
  -> per-CTA periodic result + residency/waves/tail + full-grid latency
```

`general_gemm` v1 自己要求 `launch.residency="auto"`，其 footprint 中仍会按照
coarse register 公式估 occupancy；generic native executor 则另有
`resident_ctas_per_sm` policy。不能把前者的 occupancy 字段与后者的
`conservative_auto_fallback` 混为同一次推断。

### 5.3 coarse GEMM 不能区分复杂实现顺序

`general_gemm` v1 强制主循环正好有两个 load 和一个 MMA phase。它无法直接
表达多个 WGMMA issue/commit/wait、barrier、consumer-side 辅助指令或 epilogue
phase。因此它可以给出三阶段 GEMM 的 achievable II，但还不是 TileLang
lowered pipeline 的实现级描述。

### 5.4 tail context 接口已经存在；adapter-side GEMM 实现已验证

generic native executor 已经定义了：

```python
oracle.bind_context(WaveCostContext) -> bound_oracle
```

`WaveCostContext` 包含 `wave_kind`、物理 SM 数、active physical SM、logical
slots、tail work units、residency 和 launch topology。`model_native()` 会分别为
primary wave 与 tail wave 构造 context，并重新执行 region evaluation。

上游 `BoundGemmCostOracle` 只有 `resolve(phase)`，没有 `bind_context()`。本仓库已用
`ContextBoundGeneralGemmOracle` 装饰它：结论不是 native executor 缺少 tail 接口，
而是 general-GEMM cost oracle 需要消费该接口。

我们可以在 adapter 侧提供 context-bound wrapper：DDR/L2 等全局共享资源按
`active_physical_sms` 重新分摊，SMEM/Tensor 等 per-SM 资源保持单 SM service，
然后返回新的 phase `Timing`。115 CTA 的真实 TileLang case 已得到
`tail_context_binding=bound`，证明该接口链路可用。

## 6. 当前完成状态与下一步

通用 DAG 主线已经完成：

1. 官方 `native_nested_regions` 已固化为 new-API contract test；
2. 同一 DAG 的 best=4、worst=7、fixed replay=4/7 已固化；
3. adapter-owned actor/phase/dependency/carry/pipeline-buffer/resource-order 与递归
   region schema 已实现；
4. GEMM semantic plan → schedule plan → new API 已跑通；
5. physical block、非均匀寄存器和静态 occupancy resolver 已实现；
6. adapter-side `bind_context()` 已在 115 CTA tail 上跑通。

真实 H100 PCIe 结果如下，计时只使用 Nsight Systems CUPTI kernel activity：

| grid CTA | model body | CUPTI | wave/tail | 结论 |
| ---: | ---: | ---: | --- | --- |
| 114 | 128.424 µs | 163.689 µs | 1 / 0 | full-wave bound 低估 21.5% |
| 115 | 174.764 µs | 233.633 µs | 2 / 1 | tail 已 bind，总体低估 25.2% |

接下来的主线是把当前 GEMM 三阶段 schedule extractor 推广为 registry，覆盖更多
TileLang actor/resource-order pattern；同时接入 compiled-function occupancy 和动态
SMEM metadata。FA3/FA4 专用空间字段继续作为复杂 DAG/专用 adapter 的后续验证集。

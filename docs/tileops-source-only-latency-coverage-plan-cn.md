# TileOps 全仓 SourceDAG 与 TileSight latency 覆盖方案

> 状态：v0.4，三轮独立设计审阅通过（`DESIGN PASS`）；实施 gate 已通过，等待代码审阅  
> 输入：[全仓扫描报告](tileops-source-only-full-scan-report-cn.md)  
> 目标：让所有能够取得 PrimFunc 的 TileOps kernel 通过同一条 Python/TIR → DAG → TileSight 路径得到 latency  
> 限制：不读取 CUDA 及以下编译产物，不建立本项目自己的 cost model

## 1. 目标与验收分母

冻结扫描中有 191 个代表 kernel class：

- 172 个能够取得唯一 PrimFunc，是本轮 core adapter 的验收分母；
- 19 个没有通过 TileOps 入口暴露 PrimFunc，属于 TileOps 集成入口问题。

本轮核心目标是：

```text
172 个 source-accessible kernel
  → 172 个完整语义树
  → 172 个可审计 Work 投影
  → 172 个 TileSight 官方 cost 绑定
  → 172 个有限正数 kernel-body latency
```

19 个入口问题仍必须逐项出现在全仓报告中，但不能为了把分母写成 191 而从 `_compiled_fn`、generated
CUDA 或私有缓存反推 PrimFunc。若 TileOps 后续提供稳定的 builder/PrimFunc 合同，它们自动进入相同
core adapter 路径，不增加第二套解析器。

这里的“latency 支持”表示：每个可执行 semantic operation 都进入 Work，每个 Work 都使用 TileSight
正式仓库已有 H200 能力得到 Timing，完整区域树由 TileSight `model_native()` 求值。它不承诺本轮达到
CUPTI 误差阈值。

## 2. 不变的边界

### 2.1 允许使用

- Python kernel factory 的显式参数；
- PrimFunc/TIR 的 buffer、shape、dtype、loop、condition、call、load/store 和 launch binding；
- TileOps 测试调用中与 PrimFunc 参数一一对应的 tensor metadata；
- TileSight 正式仓库的 H200 throughput、bandwidth、cache、operation 和 native region API；
- 为适配两边名字而做的 dtype/opcode 规范化；
- 明确写进结果的理想执行假设和官方 fallback。

### 2.2 禁止使用

- generated CUDA、PTX、cubin、SASS；
- nvcc、ptxas、cuobjdump、NCU、CUPTI 或设备查询；
- 本项目旧 calibration、direct-store、admission 或其他本地 cost 数值；
- kernel class、文件名或 Op 名称决定语义、Work 或 cost 路由；
- 丢掉无法计时的 operation 后仍返回 `complete`；
- 隐藏的 serial、dtype alias 或零成本 fallback。

### 2.3 TileSight 与 adapter 的职责

adapter 负责回答：

```text
程序有哪些 phase？
phase 在哪些有限/周期循环和分支中？
phase 之间依赖什么？
每次 phase occurrence 做多少计算、搬多少数据？
哪一个循环轴由 Work、region、grid 或 persistent assignment 消费？
```

TileSight 负责回答：

```text
这些 Work 在 H200 tensor/CUDA/SFU/memory resource 上需要多少 service time？
同一 phase 的多种资源如何形成 Timing？
周期 DAG 的可行顺序和 II 是多少？
有限 region、grid wave 和 tail 合成后的 kernel-body latency 是多少？
```

## 3. 关键校正：periodic 不是建树前提

当前实现把三个不同问题混成了一个状态：

```text
树是否完整
是否存在可证明的周期区域
TileSight 是否能求出完整有限时间
```

新合同把它们分开：

```python
SourceDAGAssessment
  tree_status: complete | partial
  tree_blockers: ...

PeriodicReadiness
  status: complete | not_applicable | unsupported
  candidates: ...

NativeLatencyReadiness
  status: complete | unsupported
  schedule_mode: periodic | serialized_official_bound | persistent
```

没有周期区域时：

- `tree_status` 可以是 `complete`；
- `periodic.status` 是 `not_applicable`；
- 完整有限 latency 仍由 TileSight 普通 `LoopRegion(periodic_axis=None)` 或顺序 region 求出；
- 用户报告不显示 II，但必须显示 kernel-body latency。

这项修改预计直接解除 137 个 kernel 的错误前置阻塞，并让其中 106 个已闭合 Work/cost 的 kernel
进入区域执行。

## 4. 新的数据流

当前实现先计算 Work，再决定区域，容易让同一个 loop extent 同时乘入 Work 和 `LoopRegion`。新的顺序为：

```text
Python 参数 + PrimFunc + 可选调用 tensor metadata
  ↓
SemanticProgramTree + ResolvedScheduleGraph
  ↓
SourceBindingContext
  ↓
ExecutionRegionPlan + 现有 MultiplicityLedger
  ↓
在每个执行上下文中投影 Source Work
  ↓
TileSight 官方 operation/cache cost
  ↓
Phase Timing
  ↓
TileSight RegionIR + model_native()
  ↓
periodic II（若适用）+ kernel-body latency
```

区域计划在 Work 前建立，但不包含性能数字。它只决定结构、出现次数和变量绑定；Work interpreter
仍然是语义工作量的唯一 owner。这里不建立第二份轴归属表，而是扩展仓库已有的 frozen
`MultiplicityLedger`。

## 5. 输入绑定：`SourceBindingContext`

### 5.1 为什么需要统一绑定

扫描中的 FFT 输入 tensor 是 `[1, 64]`，但 kernel config 只有 `block_size=1024`、`threads=512`。
当前 Work 投影没有消费调用 tensor shape，导致部分逻辑 extent 变成 0。persistent kernel 则需要在具体
`loop_range` 和迭代编号下才能求出 pointwise Work。

因此，所有表达式求值必须消费同一对象：

```python
@dataclass(frozen=True)
class SourceBindingContext:
    scalar_parameters: tuple[Binding, ...]
    buffer_shapes: tuple[BufferShapeBinding, ...]
    buffer_dtypes: tuple[BufferDTypeBinding, ...]
    loop_variables: tuple[Binding, ...]
    branch_decisions: tuple[BranchDecision, ...]
    evidence_ids: tuple[str, ...]
```

### 5.2 来源优先级

绑定来源按可证明性排序：

1. PrimFunc 中的 literal；
2. 用户传入的 factory/specialization scalar；
3. 实际调用 tensor metadata 与 PrimFunc buffer parameter 的位置/名称匹配；
4. region executor 给出的有限 loop variable；
5. 由上述事实可求值的纯整数表达式。

两个来源给出冲突值时失败，不按优先级静默覆盖。所有绑定保存来源。不得执行任意 Python 表达式，
只使用已有受限整数表达式求值器。

### 5.3 变化的 Work

若 Work 不依赖 loop variable，只投影一次并由 `LoopRegion.trip_count` 重复。若 Work 随迭代变化，不能
只保存“每类多少次”，因为类别计数会丢掉执行顺序。使用有序段：

```python
@dataclass(frozen=True)
class IterationRange:
    start: int
    stop_exclusive: int
    step: int
    source_loop_id: str
    equivalence_proof_ids: tuple[str, ...]

    # cardinality = len(range(start, stop_exclusive, step))

@dataclass(frozen=True)
class ExecutionSegment:
    segment_id: str
    owner_axis_id: str
    parent_region_node_id: str
    predicate_expr_id: str | None
    iteration_domain: IterationRange
    trip_count: int
    binding_context: SourceBindingContext
    work_timing_key: str
    equivalence_proof_ids: tuple[str, ...]
    source_loop_id: str
```

`IterationRange.step` 不得为 0；其基数严格等于 Python 整数 `range` 的长度，且 proof 必须证明
`start + ordinal * step` 与原 TIR loop domain 等价。实际 segment 的基数必须大于 0；零次 loop 由
region 的 `trip_count=0` 和空 segment 列表表达。`ExecutionSegment.trip_count` 必须等于该基数，不能
独立填写另一个次数。

具体规则为：

- 对具体有限小循环，生成有序 occurrence；
- 只有连续且顺序相邻、Work/Timing key 相同的迭代才能压成一个 `ExecutionSegment`/`LoopRegion`；
- 对 steady/tail 分段表达式，生成有序 steady 与 tail segment；
- 周期变化必须证明有限 super-period，并把一个 super-period 构造成 joint DAG；
- 无法有限分组时返回明确不支持，不能取平均值。

一个 segment 只属于一个 loop axis；嵌套或多轴变化由递归 region/segment 表达，不能把多个
`source_loop_ids` 塞进一维 range。validator 必须证明：

- `trip_count == iteration_domain` 的基数；
- 同一 parent/axis 的 segments 按原迭代顺序无重叠地覆盖目标 domain；
- segment 中每个迭代 context 投影出相同 `work_timing_key`；
- `equivalence_proof_ids` 能追溯这一压缩结论。

existing persistent assignment 的 `loop_range` class 迁移到这套公共上下文，不另留 Attention 专用
Work binder。只有 persistent assignment 自身已经保存每个 CTA 的有序领取序列时，class count 才能
作为额外压缩信息；它不能代替顺序。

## 6. 完整区域计划：`ExecutionRegionPlan`

### 6.1 节点形式

```python
@dataclass(frozen=True)
class ExecutionRegionNode:
    id: str
    kind: Literal[
        "sequence", "phase", "finite_loop", "conditional", "periodic_loop"
    ]
    children: tuple[str, ...]
    trip_count_expr_id: str | None
    source_region_ids: tuple[str, ...]
    source_phase_id: str | None

@dataclass(frozen=True)
class ExecutionRegionPlan:
    root_region_id: str
    nodes: tuple[ExecutionRegionNode, ...]
    occurrences: tuple[PhaseOccurrence, ...]
    multiplicity_entry_ids: tuple[str, ...]
    segments: tuple[ExecutionSegment, ...]
    periodic_candidates: tuple[PeriodicCandidate, ...]
    scenarios: tuple[ExecutionScenario, ...]
    assumptions: tuple[str, ...]
```

它从 `SemanticProgramTree` 的 region/loop/control 层级和 `ResolvedScheduleGraph` 的 phase/dependency
关系共同得到。它不按 kernel family 分类。

TileSight 当前没有 conditional region。内部 `conditional` 节点不能直接丢给 TileSight。条件分三类：

- launch-invariant 且能由输入绑定求值：只保留实际分支；
- launch-invariant 但仍未绑定：生成多个 whole-kernel `ExecutionScenario`；
- loop-variant：由每次迭代的 binding context 形成上一节的有序 segment；
- per-element predicate：留在 pointwise Work 中，不膨胀成 scenario。

`ExecutionScenario` 的合同为：

```python
@dataclass(frozen=True)
class ExecutionScenario:
    scenario_id: str
    predicates: tuple[ScenarioPredicate, ...]
    active_region_ids: tuple[str, ...]
    active_operation_ids: tuple[str, ...]
    active_phase_ids: tuple[str, ...]
    binding_evidence_ids: tuple[str, ...]
    mutual_exclusion_proof_ids: tuple[str, ...]
    exhaustive_proof_ids: tuple[str, ...]
```

每个 scenario 构造自己的 active `KernelIR + RegionIR`，分别调用 `model_native()`。场景互斥且穷尽时，
结果为 `latency_lower_s=min(...)`、`latency_upper_s=max(...)`、
`estimate_kind=scenario_range`；不能声称一个单值 172/172 latency。冻结的具体测试参数原则上应把常见
shape-dependent 分支收敛为单一场景。

每个场景单独保存实际采用的求值方式：

```python
@dataclass(frozen=True)
class ScenarioLatencyResult:
    scenario_id: str
    latency_s: float
    schedule_mode: Literal[
        "periodic", "serialized_official_bound", "persistent"
    ]
    estimate_kind: str
    fidelity: str
    evidence_ids: tuple[str, ...]
```

顶层 scenario range 只保存 lower/upper、对应的极值 scenario ID 以及
`schedule_mode="scenario_set"`，不把不同场景伪装成同一种 schedule。只有 mutual-exclusion 与
exhaustiveness 都有证明时，聚合状态才是 `complete`；否则为 `projection_unsupported`。

### 6.2 phase 放在哪里

每个 phase 根据其直接 semantic operation 所在 region 定位：

1. 一个 operation 只属于一个 phase；
2. 一个 phase occurrence 只出现在一个最深公共执行 region；
3. phase 横跨互不相容的分支或 loop 边界时，按 operation 边界拆成多个 phase，并保留原 phase group ID；
4. control/synchronization phase 即使没有 compute Work，也必须保留依赖位置；
5. 最终执行树中的 phase occurrence 集合必须与 Timing ledger 完全相等。

### 6.3 哪些 loop 成为 RegionIR

loop 的归属由结构决定：

- `blockIdx.*`：`work_grid`；
- `threadIdx.*`：`non_work_mapping`；
- persistent 工作领取：`persistent_assignment`；
- 包含多个 phase、同步、carry、pipeline buffer 或 branch 边界的顺序 loop：`finite_region` 或
  `periodic_region`；
- 完全位于一个不可分 operation 内、没有上述边界的算术/vector/parallel domain：`work`。

同一个轴必须恰好有一个 owner。扩展既有 `MultiplicityLedgerEntry.applied_multiplier_owner`，允许：

```text
work
actor_instances
finite_region
periodic_iteration
persistent_assignment
work_grid
predicate
non_work_mapping
```

`ExecutionRegionPlan` 只引用 ledger entry ID；`AxisMultiplicityEvidence` 只是该 ledger 的只读报告视图，
不得成为另一份 owner。`Work` 只乘入 owner 为 `work` 的 extent；TileSight region 只重复 owner 为
`finite_region` 或 `periodic_iteration` 的 extent。

Work、ExecutionRegionPlan、grid、persistent assignment、cache，以及后续生成的官方 RegionIR 都必须
保存 `MultiplicityMirror`，并验证它们引用同一份 ledger digest。owner vocabulary 变化属于既有
schema 的显式升级，旧
`actor_instances` 数据必须迁移，不能直接改字面量后让旧 JSON 失效。

### 6.4 periodic 是可选优化标注

周期候选来自已经证明的 carry、pipeline credit 和跨迭代依赖。区域树先完整存在，再决定是否把某个
finite loop 标成 periodic。

投影策略：

1. 零个周期候选：普通 finite/sequence region；
2. 一个合法候选：使用当前 PeriodicDAG；
3. 多个互不嵌套候选：生成顺序的多个 periodic `LoopRegion`；
4. 周期父循环内部还有未展开子循环：只有在可以有限、无损展开为一个 joint DAG 时才周期化；
5. 无法无损展开：保留完整树，明确使用 `serialized_official_bound`，不输出 II；
6. 周期资源顺序无解：返回结构化原因；只有用户或产品默认合同显式选择该 policy 时，才运行
   `serialized_official_bound`，并记录选择原因。

`serialized_official_bound` 只表示模型内跨 phase overlap 采用源码顺序串行化，不宣称是最佳 II，
也不能称为实际 kernel latency 的上界，因为每个 phase 自身仍是 TileSight ideal bound。它仍使用
TileSight 官方 phase Timing 和 `model_native()`，不是本地 cost fallback。

### 6.5 `KernelIR` 与 `RegionIR` 的装配合同

TileSight `model_native()` 会同时验证两棵结构。普通 `LoopRegion` 并不足以完成调用：选中 launch 的
每个 KernelIR phase 必须在 RegionIR 中恰好出现一次；KernelIR 中 `iterations > 1` 的
`PeriodicLoopIR` 又必须由一个 `PeriodicAxisIR` 绑定。

本项目固定以下桥接方式：

1. 普通 finite/sequence phase 登记到 `iterations=1` 的 KernelIR structural container；
2. 真正的有限重复次数只存在于 RegionIR 的普通 `LoopRegion(periodic_axis=None)`；
3. 真正周期化的 phase 登记到 `iterations=N` 的 KernelIR periodic loop，并由对应 RegionIR
   `PeriodicAxisIR` 一一绑定；
4. 循环 prologue/epilogue 若不属于 periodic body，使用不占用该 loop owner 的 standalone Phase；
5. 每个 scenario 只装配 active phase，生成独立且 exact-cover 的 KernelIR/RegionIR slice；
6. `phase_regions(region)` 与 Timing ledger 的 `(owner, name)` 集合必须完全相等、无重复。

这样普通 finite loop 可以在 RegionIR 中重复 phase 的运行时间，同时不伪造 KernelIR periodic loop。

### 6.6 拓扑边的完整性

节点全覆盖仍不足以证明 DAG 没被改写。为每一条 active dependency、carry、pipeline buffer 和有 effect
的 control fact 建立唯一 disposition：

```python
@dataclass(frozen=True)
class TopologyDisposition:
    source_fact_id: str
    source_kind: Literal["dependency", "carry", "pipeline_buffer", "control"]
    disposition: Literal[
        "periodic_dependency",
        "periodic_token_or_lifetime",
        "region_source_order",
        "scenario_predicate",
        "segment_boundary",
        "structurally_redundant",
    ]
    target_ids: tuple[str, ...]
    iteration_distance: int | None
    source_event_kind: Literal["start", "done", "none"]
    target_event_kind: Literal["start", "done", "none"]
    capacity: int | None
    endpoint_ids: tuple[str, ...]
    proof_evidence_ids: tuple[str, ...]
```

`structurally_redundant` 必须有证明，例如同一 sequence 已经施加更强的 source-order edge；它不是“未
处理”的别名。每个 scenario 对自己的 active topology 做集合闭合检查，尤其不能丢掉跨迭代 distance、
pipeline capacity 或多个 endpoint。

## 7. Work 与 TileSight 官方 H200 cost

### 7.1 kernel 不分类，operation 需要有语义

通用 DAG 不判断 kernel 是 GEMM、Attention、FFT 还是 reduction。每个 semantic operation 分别投影为
TileSight 已定义的 operation 形式：

| semantic Work | TileSight 形式 | 需要的信息 |
|---|---|---|
| contraction | `GemmOpSpec` | M/N/K、A/B/result/compute/accumulate dtype |
| pointwise | `ElementwiseOpSpec` | typed expression histogram、logical elements |
| reduction | `ReduceOpSpec` | input/output shape、axis、reducer、dtype |
| transfer/access | official cache + memory resource | logical bytes、scope、direction、transport |

这不是 kernel family 路由。例如 Attention 的 QK/PV 与独立 GEMM 都是 contraction Work；softmax、
softcap、RoPE 等按自己的 pointwise/reduction/transfer operation 加入同一图。

### 7.2 统一 dtype 与 opcode 规范化

建立一份可审计的官方 capability 投影表，不保存吞吐数值。映射分成三个不同级别，不能都叫
“dtype normalization”：

1. lexical canonicalization：同一类型的名字转换，例如 `float8_e4m3fn → fp8_e4m3`；
2. TileSight-declared fallback：通过 TileSight `ThroughputFallbackPolicy` 明示的 alias 或
   dtype-agnostic SFU，并保留官方 provenance；
3. adapter operation-equivalent projection：把 TIR operation 转成等价的官方 Work。这是工作量假设，
   不是名字转换；必须保存 operation count、依据、fidelity，且不能提供任何本地 capacity 数值。

本方案明确允许第 3 类用于 TileSight 风格的理想性能上界，因为从 IR 到 TileSight Work 本身就需要
语义投影；但它只能描述可证明或明确声明的理想等价工作，不能假装成官方原生 dtype 支持。

完整路径为：

```text
TileLang dtype/opcode
  → canonical semantic dtype/op class
  → TileSight engine + dtype + op_class
  → TileSight bind_work_throughputs()
```

首批需要解决：

- `float8_e4m3fn → fp8_e4m3`；
- `bfloat16 → bf16`；若使用 FP16 CUDA 能力，必须是 TileSight-declared fallback 或明确的
  operation-equivalent ideal projection；
- bool/uint8 bitwise、compare 和 select 映射到可证明的 integer CUDA work；
- `tirx.sigmoid` 等 SFU opcode 不能继续标成普通 arithmetic；
- int64 操作只有在能分解为确定数量的官方 integer work 时才支持；否则报告上游能力缺失。

任何 alias 或等价投影都必须同时记录：级别、输入类型、输出类型、理由、等价工作量、TileSight
capability source 和 confidence。表中没有数值，实际 capacity 仍只从 TileSight H200 对象读取。
无法证明或明确声明的 operation-equivalent projection 使 Stage 4 失败，不能为满足 172 而偷换类型。

### 7.3 ideal-bound 语义

项目当前目标是 TileSight 风格的可实现性能上界。对普通 global LD/ST，按理想合并访存；对逻辑
atomic read-modify-write，如果 TileSight 没有原子争用模型，只允许报告：

```text
memory bytes + integer CUDA work
assumption = no atomic contention / ideal coalescing
fidelity = ideal_bound
```

这能够给出有限结果，但不能被表述成考虑了冲突的实际执行预测。若连逻辑读写量也不能证明，仍返回
不支持。

### 7.4 phase Timing

每个 phase 的计算和访存资源仍通过 TileSight 官方 `make_op_group()`/`Timing` 组合。同一个资源只能
有一个 owner。输出必须列出：

- semantic operation 与 Work 数量；
- 官方 operation/spec；
- engine、dtype、capacity source 与 fallback；
- tensor/CUDA/SFU/DDR/L2/L1.5/SMEM service time；
- phase completion 规则；
- 使用的 binding context；
- assumptions 与 fidelity。

control-only phase 可以是零 Work，但不能丢失其依赖。可执行 operation 没有 cost 时，整个相关 region
不能返回 `complete`。

## 8. 少量语义扩展

### 8.1 一元逻辑表达式

为表达式解释器加入通用 `logical_not`/`not` opcode，保留输入、dtype、region 和依赖。这一能力解决
`ArgreduceKernel`、`IsinfFwdKernel`、`NanToNumFwdKernel`，不引用 kernel 名称。

### 8.2 有返回值且有 effect 的调用

扩展现有 `PrimitiveCallOccurrence`/`PrimitiveCallPayload` 合同的使用与 selector，使一个调用可以同时
具有：

```text
result expression
memory read/write/atomic effect
resource/work hint
dependency edges
```

`tl.atomic_add_ret_elem_op` 通过注册的调用语义描述为 atomic read-modify-write 并返回旧值；使用已有
`result_expr_ids`、`effect_set` 和 primitive payload 保存返回值与 effect，不新增平行的 call fact 类型。
TopK 后续表达式依赖该返回值。未知的 expression-position call 继续 opaque，不能假装成纯函数。

### 8.3 Work interpreter 缺口

扫描中的 transfer/reduction/pointwise symbolic、atomic component unavailable 和 unsupported Work kind
必须从 facet diagnostic 出发修复。新增规则绑定 semantic operation kind/opcode，而不是 kernel 名称。

## 9. 分层 readiness 与扫描器

公共 API 继续 fail closed，但全仓扫描器必须分别运行并记录能够独立检查的层，避免第一个失败遮住后续
问题：

```python
KernelReadinessRecord(
    entry=...,
    semantic=...,
    topology=...,
    bindings=...,
    regions=...,
    work=...,
    official_cost=...,
    periodic=...,
    native_latency=...,
)
```

每层使用稳定 code、boundary、source fact IDs 和 digest。扫描器不得修改 registry 或生产对象，也不得
根据 kernel 名称过滤 diagnostic。

## 10. 正式用户结果

`profile_source_file()`/CLI 仍是唯一正式路径。CLI 只是 Python API 的入口。结果状态调整为：

- `complete`：完整树、所有必要 Work/cost 和 native latency 均闭合；
- `semantic_incomplete`：存在未解释的可执行语义；
- `projection_unsupported`：Work、官方 capability 或 region 投影不能完成；
- `tilesight_failed`：固定版本 TileSight 调用失败。

另提供不改变完成状态的字段：

```text
periodic.status = complete | not_applicable | unsupported
schedule_mode = periodic | serialized_official_bound | persistent | scenario_set
fidelity = official_bound | official_bound_with_assumptions
estimate_kind = achievable_schedule_bound | serialized_official_bound | scenario_range
```

`complete` 不再要求 static kernel 的 `periodic.status == complete`。报告必须能从 source phase 追溯到
TileSight Timing 和最终 region contribution。`serialized_official_bound` 虽然给出完整有限时间，但
不能写成 TileSight 找到的最佳可实现 II。

## 11. 实施阶段与 gate

### Stage 0：冻结扫描证据与合同

工作：

- 固定 191 个 kernel identity、代表测试、TileOps/TileLang/TileSight revision；
- 将本报告中的五层问题并集变成机器可读 baseline；
- 增加禁止 CUDA/本地 calibration/旧 cost 的调用 gate；
- 冻结 172 core + 19 integration 的分母定义。

Gate：统计可从原始记录复算；191 个 identity 无重复/缺失；生产代码无变化；禁止依赖探针通过。

### Stage 1：拆开 tree、periodic 与 latency readiness

工作：

- 从 `SourceDAGAssessment` 移除 `no_periodic_region` 的 tree blocker 身份；
- 新增独立 `PeriodicReadiness`；
- 修改 `SourceTileSightProfile.status`，不再要求 static kernel 必须有 II；
- 扫描器按层继续检查。

Gate：137 个 no-periodic case 不再因该原因 tree partial；原 GEMM/Attention periodic 结果不变；没有
新增 latency 假结果。

### Stage 2：统一 binding、region 与轴归属

工作：

- 实现 `SourceBindingContext`；
- 从 semantic tree/resolved graph 生成完整 `ExecutionRegionPlan`；
- 冻结每个 axis 的唯一 owner；
- 支持普通 finite loop、多个顺序 region、分支和 context-dependent work class；
- 将 existing persistent class binder 迁移到公共 binding context。

Gate：

- 合成测试覆盖零/一个/多个 periodic region、嵌套 finite loop、branch、steady/tail；
- phase occurrence 与 Timing ledger 一一对应；
- axis extent 不重算、不遗漏；
- Work、ExecutionRegionPlan、grid、persistent 和 cache 的 mirror 全部引用同一个
  `MultiplicityLedger` digest；
- 每个变化 Work 的 `ExecutionSegment` 顺序、总 occurrence 数和 Work/Timing key 可复算；
- FFT 的实际 input shape 能进入绑定；
- 106 个“no-periodic 且 cost 完整”的 case 均得到 `region_plan_complete`，并通过不依赖 TileSight
  对象的纯结构 validator。

### Stage 3：语义与 Work 闭合

工作：

- 支持一元 logical not；
- 支持有返回值的 effectful call 和 `atomic_add_ret` 语义；
- 解决扫描中 transfer/reduction/pointwise/atomic/unknown Work facet；
- 使用实际执行上下文重算 symbolic Work。

Gate：4 个 semantic-partial kernel 均 semantic complete；12 个 incomplete Work kernel 在有充分输入时
闭合；无法从输入证明的值返回同一公共 diagnostic，不新增 kernel-name 分支。

### Stage 4：TileSight 官方 capability 规范化

工作：

- 实现 dtype/opcode/engine 规范化表；
- 修复 FP8 名称、BF16/boolean/integer/SFU 查询；
- 对 ideal atomic/global access 明确 assumptions；
- 只调用 TileSight 官方 throughput/cache/memory API。

Gate：

- 6 个 FP8 kernel 使用 `H200_SXM.set_to_microbench().fp8_tensor_flops`，没有本地 FP8 数值；
- 28 个 throughput-gap kernel 全部得到官方 binding；`upstream_capability_missing` 只可作为本 Stage 的
  中间诊断，不能带入 Stage 5；若某项无法通过 lexical canonicalization、TileSight-declared fallback
  或已批准的 operation-equivalent ideal projection 闭合，应暂停实施并请求 TileSight 上游补充能力；
- 172 个 source-accessible kernel 的所有所需 compute/memory Work 均 cost closed 后才能进入 Stage 5；
- 每个 alias/decomposition 有结构化 evidence；
- 同一资源无重复 cost owner；
- 旧 calibration/direct-store provider 不会被自动选择。

### Stage 5：递归 TileSight region assembly

工作：

- 用 `ExecutionRegionPlan` 生成 TileSight `SequenceRegion`、`PhaseRegion`、普通/周期 `LoopRegion`；
- 支持多个互不嵌套周期 region；
- 实现 joint expansion 的有界条件和显式 serial policy；
- 传递 finite iterations；
- 表达多个 pipeline endpoint；
- 捕获 `NoFeasibleScheduleError` 并返回结构化结果或显式 serial 模式。

Gate：106 个“no-periodic 且 cost 完整”的 case 全部进入 TileSight native executor；扫描报告中的
8 个区域/调度 case 都进入稳定结果；无裸异常；serial 模式不输出伪造 II；
GEMM/Attention/GQA 大测例的现有 source-only latency 路径保持有效；每个 scenario 的 KernelIR phase、
RegionIR leaf 与 Timing `(owner, name)` 集合完全相等；普通 finite structural container 的
KernelIR iterations 固定为 1，真正 periodic loop 才允许 `iterations > 1` 且必须一一绑定
`PeriodicAxisIR`；生成的官方 RegionIR mirror 必须与 Stage 2 同一 `MultiplicityLedger` digest 和
entry ID 集合一致。

### Stage 6：全仓收口

工作：

- 在 183 锁频 H200 环境重跑 191 个代表 kernel；
- 构建 wheel 并在隔离环境运行扫描；
- 更新支持表、README 和用户报告字段；
- 保存逐 kernel 的 tree/work/cost/region/latency 记录。

Gate：

- 191/191 有明确 entry disposition，0 个 scanner exception；
- 172/172 source-accessible kernel 建树完整；
- 172/172 得到有限正数 latency 结果：单一已绑定 scenario 输出单值；多个互斥且穷尽 scenario 输出
  每个场景的有限正数和总体 `[latency_lower_s, latency_upper_s]`，不得伪装成单值；
- 中间阶段发现的 TileSight capability 缺口必须通过正式 capability、可审计的 dtype alias 或已批准的
  理想 workload 投影闭合，不能作为最终 gate 的例外；
- 每个 latency 的所有可执行 operation 都有 Work 和官方 Timing；
- 对每个 scenario，enabled `SemanticOperationFact` ID 集合必须与 phase、
  `WorkAccountingDisposition`、official Timing 或明确 `structural_zero` 的 ID 集合完全相等且无重复；
- 每个 semantic memory access 都有唯一 disposition；每个 multiplicity slice 都有唯一 ledger owner；
- 每个 active `ResolvedDependency`、carry、pipeline buffer 和 effectful `ControlFact` 都有唯一 topology
  disposition：只能落到 PeriodicDAG dependency/token/lifetime、RegionIR source-order edge、scenario
  predicate、segment boundary 或带证明的 `structurally_redundant`；
- topology disposition 集合与 active graph edge/fact 集合完全相等且无重复，并逐项保留跨迭代
  distance、source/target event kind、buffer capacity 与所有 endpoint；
- cost provenance 只允许固定 TileSight root/revision 下的 module；旧 provider 与 CUDA import/call trap
  计数全部为 0；
- 0 个 CUDA/编译产物依赖，0 个本地 calibration cost，0 个隐藏 fallback；
- 大 GEMM、Attention、GQA、FFT、conv、reduction、elementwise 均有正式结果；
- JSON 稳定往返与复算一致；
- 19 个 TileOps integration case 继续逐项列出，不能被计入 core adapter 失败或成功。

## 12. 独立审阅与实施纪律

实施前的独立 session 必须回答：

1. 172/191 的验收边界是否诚实，19 个入口问题是否需要纳入本轮实现；
2. region-before-Work 能否避免轴重复计数，并覆盖当前 persistent 路径；
3. `serialized_official_bound` 是否是可接受、明确标注的 TileSight 官方结果，而不是隐藏 fallback；
4. dtype alias/op decomposition 是否仍符合“只用 TileSight 自带 cost model”；
5. context-dependent Work 如何在不展开巨大循环的情况下有限分组；
6. TopK 的 effectful result call 是否同时保存值依赖和 memory effect；
7. Stage 6 是否可能被“忽略 operation”做绿；
8. 是否仍残留 kernel family/name 路由、旧 cost 或 CUDA artifact 依赖。

只有设计审阅结论为 `DESIGN PASS` 后才开始修改生产代码。实施过程中按 Stage gate 推进，不在全仓
扫描器内 hotfix。全部 Stage 完成后再开启新的独立 session 审阅代码、测试、全仓证据、官方 cost
ownership 和禁止依赖，持续修改到 `CODE PASS`。

## 13. 暂不处理

- CUPTI/NCU 数值误差；
- launch/admission 开销；
- CUDA 物理线程、寄存器、occupancy、spill 和 SASS 顺序；
- 多 kernel Op 的总时间；
- 19 个 TileOps class 的上游 builder 暴露改造；
- TileSight 官方确实没有 capability 时新增本地 microbenchmark/cost model。

这些项不允许被静默估计；它们进入报告的 assumptions、integration gap 或 upstream capability gap。

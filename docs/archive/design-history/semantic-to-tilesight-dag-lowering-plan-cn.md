# Semantic Fact IR 到 TileSight DAG 的薄 Lowering 计划

> 状态：v0.6 已通过设计验收；Stage 0–6 已完成实施、H200 gate 与独立验收；Stage 7 待实施
>
> 日期：2026-08-31
>
> 适用范围：vNext 后续 workload 解释、TileSight official new API 接入、公共路径切换与 legacy 退出
>
> 前置状态：vNext Phase 0–3、Maintainability Catalog Stage A/B 已完成
>
> 第一轮审计：DESIGN FAIL；本版逐项关闭 LaunchIR、动态控制、cost registry、actor authority、multiplicity、dependency event 和 TileOps specialization manifest 七个阻断项。
>
> 第二轮审计：DESIGN FAIL；本版继续关闭 periodic container、persistent executor、multi-writer、ledger mirror、真实 manifest、attention cost coverage、private boundary、resource authority 与状态总函数问题。
>
> 第三轮审计：DESIGN FAIL；本版继续关闭 projected IR 泄露、execution capability 状态、named periodic region、private allowlist 与 manifest fail-closed verification 问题。
>
> 第四轮审计：DESIGN FAIL；本版继续关闭 execution/launch 混轴、attention 非齐次 persistent work、非法 structural-only status 与 checker provenance/public-routing 问题。
>
> 第五轮审计：`DESIGN PASS`；无 blocking item。确认状态总函数、attention 齐次分类、analysis/lowering scope 分离、runtime provenance 与 public routing gate 均闭合。
>
> v0.6 修订与验收：不改变 semantic authority 或合法 scope；新增严格 `TileSightReadinessReport`，并把 reduce/conv 从 analysis-only 提升为 full-native `complete_except_cost` 目标。该版已通过设计验收；截至 `fdf4b3b`，Stage 0–4 已通过 clean-checkout H200 gate 与独立代码/证据审查。

## 1. 决策摘要

TileLang 高层 TIR 已经包含构造 TileSight semantic DAG 所需的大部分事实。adapter 不应先把它解释成编译后物理指令图，再反推 TileSight DAG；也不应长期维护一套与 TileSight `KernelIR/RegionIR` 平行的 graph schema。

新主路径是：

```text
TileLang kernel factory + concrete specialization
  -> PrimFunc / concrete semantic TIR
  -> versioned SemanticExtractor
  -> semantic KernelPlan                 # 唯一稳定事实接口
  -> SemanticInterpreter                 # operation -> Work
  -> StructuralDeriver                   # region/phase/dependency/carry/pipeline
  -> ModelingActorAssigner               # topology + Work -> logical actors
  -> WorkComponentSelector               # Work -> logical resource declaration
  -> ResourceOrderBinder                 # topology + declared resources -> order
  -> TileSightAssembler                  # private projection -> official IR
  -> KernelIR + RegionIR + Phase(timing=None)
  -> TileSightReadinessValidator         # static preflight + official probe gate
  -> Work-native CostOracle
  -> TileSight periodic/native model
  -> achievable bound / ProfileOutcome
```

必须坚持：

1. 原始 TileLang/TVM TIR 只允许 versioned extractor 读取；
2. semantic `KernelPlan` 是 TileLang 与 TileSight backend 间的权威事实接口；
3. `StructuralProjection` 只是 assembler 私有、不可序列化的临时记录，不成为第三套公共 IR；
4. `ResolvedScheduleGraph` 不再是新路径的输入或 fallback；
5. semantic、work、topology、launch 与 cost completeness 分开报告；
6. physical overlay、generated CUDA、binary metadata 不是 semantic DAG completeness 的前提；
7. TileSight official `Work/KernelIR/RegionIR/CostOracle/model_native` 是 backend 合同；
8. 输出表示可实现性能上界，不宣称精确复现某一编译后实现。

## 2. 范围与能力边界

### 2.1 两种 TileSight 消费范围

| scope | 所需信息 | 首轮用途 |
|---|---|---|
| `periodic_dag` | 一个 concrete periodic loop 的 phases、actors、dependencies、carries、pipeline buffers 与 Timing；pinned TileSight 仍要求它被合法 `KernelIR/LaunchIR` 容器承载 | GEMM/attention CTA 内稳态 II |
| `full_native` | 完整 `RegionIR`、完整 phase coverage、`LaunchIR`、grid/wave/residency 与 oracle context | 完整 kernel/grid latency |

`periodic_dag` 完整不等于 `full_native` 完整。pinned TileSight 没有接收裸 `PeriodicLoopIR` 的 public API，因此 adapter 内部为 periodic-only 分析构造一个显式的 `PeriodicLaunchContainer`：它使用 concrete semantic CTA grid/threads，并令容器 `work_grid=physical_grid=semantic_cta_grid`、`cluster=(1,)`、`residency="auto"`、`scheduler="adapter_periodic_container_v1"`、`swizzle=()`；这不声称 persistent logical work grid 等于 CTA grid，所有字段 provenance 都标成 `periodic_container_projection`。这些字段只满足内部调用 `KernelIR.lower_periodic()` 的容器验证，不声明 compiled physical launch。内部 `KernelIR/RegionIR` 立即 lower 后丢弃，不进入 public result、serialization 或 debug escape hatch；public `PeriodicArtifact` 只暴露已经 lower 完成的 `PeriodicDAG` 与不可执行 summary，因此调用者拿不到可误传给 `model_native` 的 projected IR。若 semantic grid/threads 不 concrete，则 periodic scope 为 launch partial，不能调用 official lowering。

五类 anchor 都先产生与 backend request 无关的 `SemanticAnalysisReport`，用于核对 semantic/work/structural coverage。它没有 request scope、launch/cost/execution status 或 TileSight artifact，不能进入 `lower_periodic/model_native`。随后单独生成严格的 `TileSightReadinessReport`：GEMM 与 attention 构造 `LoweringRequestTemplate(scope="periodic_dag", periodic_region_ids=...)`；reduce 与 conv 构造 `LoweringRequestTemplate(scope="full_native", root_region_id=...)`；FFT 因 unresolved extern 保持 `not_ready`。不得为 reduce/conv 伪造不存在或没有 II 意义的 periodic loop，也不得伪造 `structural_only`/`typed_incomplete` scope。

pinned `model_native` 在 `physical_grid < work_grid` 时直接拒绝，并不执行 persistent queue；`scheduler/swizzle` 只是 IR 字段，不会解锁 persistent execution。因此 persistent attention 的 `full_native` 在本轮明确为 `unsupported_by_pinned_tilesight`，不是“补一个 scheduler binding 即可”。本轮 attention numeric gate 只验证 periodic DAG/II；完整 persistent grid latency 留待 TileSight upstream 提供 executor 合同后再立项。

### 2.2 本轮目标

1. 为全 TileOps 单 PrimFunc kernel 建立可复现 specialization census；
2. 对 GEMM、persistent attention、reduce、conv2d 1x1、FFT C2C 五类 anchor 建立 semantic/work/topology 深度 gate；
3. 定义 operation 到 transfer、contraction、pointwise、reduction 四类基础 Work 的稳定解释；
4. 从 semantic facts 推导 phase、periodic region、dependency、carry 与 pipeline buffer；
5. GEMM 同时生成 periodic 与 full-native request template；attention 的 selected steady-middle regions 生成 periodic request template；reduce/conv 的完整一次性/有限 region 生成 full-native request template；四类算子的五个 request 必须达到 `complete_except_cost`；
6. 用无数值 static preflight 和仅限 gate 的 official probe 验证五个 request template 在补入 calibration 后能够进入 TileSight；probe 数值不得成为分析结果；
7. GEMM、attention、reduce 与 conv 接入数值 cost 并跑通各自合法的 official model；FFT 按真实 extern 事实稳定返回 typed opaque/topology-partial 与 `not_ready`，而不是为了过 gate 伪造完整；
8. 新路径 soak 后删除旧 graph/backend 生产路径。

### 2.3 非目标

- 不恢复单条 WGMMA/SASS 或实际 issue order；
- 不推断 producer/consumer warp 的物理编号；
- 不以寄存器分配作为 semantic DAG completeness 前提；
- 不依靠 kernel/function 名称分类 attention、GEMM、FFT 或 conv；
- 不处理多 kernel TileOps composition；
- 不把 `op.forward()` 中的 Torch 准备 kernel 纳入目标 kernel；
- 不为 unknown work 或 missing launch fact 填默认值；
- 不保留 vNext/legacy 双执行 fallback。

## 3. 权威对象与所有权

### 3.1 四层对象

| 对象 | owner | 是否稳定/可序列化 | 职责 |
|---|---|---:|---|
| TileLang semantic TIR | TileLang/TVM | 否 | compiler-facing source |
| semantic `KernelPlan` | adapter extractor | 是 | source-derived facts 与 evidence |
| `StructuralProjection` | lowering internals | 否 | assembler 所需临时 topology records |
| TileSight `KernelIR/RegionIR` | TileSight contract | 是 | backend-native modeling IR |

`StructuralProjection` 必须是 `lowering` package-private：不进入 public `__init__`，不注册 serialization codec，不写 artifact/report，package 外 production module 不得导入。package 内只允许 `topology.py`、`actors.py`、`dependencies.py`、`resource_order.py`、`assembler.py` 与 `postconditions.py` runtime import；`TYPE_CHECKING` import 单独审计。其余消费者只能读取更窄的 immutable `TopologyView` protocol。import-boundary test 按该 allowlist 扫描，不能误拒绝计划自己的数据流。

### 3.2 actor 的唯一权威

1. `SemanticExtractor` 只记录源码显式存在的 semantic actor hint/domain；
2. `StructuralDeriver` 只产生 phase topology 和 hint 引用，不生成 modeling actor；
3. `SemanticInterpreter` 产生 operation 的 `InterpretedWork`；
4. `ModelingActorAssigner` 同时消费 topology、Work family 与 explicit hints，是 modeling actor 的唯一 authority；
5. assembler 只机械构造 `ActorIR`，不得重新归类；
6. physical warp/warpgroup 只作为 optional evidence，不覆盖 modeling actor。

默认 family 映射是 transfer→logical transfer actor、contraction→logical tensor actor、pointwise→logical scalar actor、reduction→logical reduce actor。显式 hint 优先；冲突时 `topology_status=partial`。

## 4. KernelPlan 与 TileLang 的映射

### 4.1 已有直接事实

| TileLang/TIR 结构 | semantic fact |
|---|---|
| `PrimFunc.params/buffer_map` | `SemanticBufferFact` |
| `PrimFunc.attrs["tilelang_out_idx"]` | buffer input/output role；当前 extractor 不承诺消费其他任意 attrs |
| `For` | `SemanticAxisFact`、`SemanticLoopFact`、loop region |
| thread/block binding | `SemanticLaunchFact.grid/block` |
| loop `num_stages` annotation | periodic candidate stage count |
| `SeqStmt` | sequence region |
| `Block` | native region 与 allocated buffers |
| `IfThenElse` | branch region、predicate、`ControlFact` |
| `BufferLoad/BufferStore` | typed access + expression leaf/operation |
| scalar expression | `ValueExpressionFact` DAG |
| barrier/wait/fence | `ControlFact` |
| registered `tl.tileop.*` | typed `SemanticOperationFact` payload |

已有 handlers 覆盖 `copy`、`tma_copy`、`fill`、`gemm`、`wgmma_gemm`、`reduce`。新 primitive 通过 versioned registry/catalog 加入；未知 primitive 保留 opaque。

### 4.2 LaunchIR 字段合同

当前 `SemanticLaunchFact` 只有 `grid`、`block`、`cluster`，不足以独立构造 official `LaunchIR`。新增显式 `LaunchModelBinding`，不把 model choice 伪装成 semantic fact：

```python
@dataclass(frozen=True)
class LaunchModelBinding:
    work_grid: tuple[int | str, ...] | None
    physical_grid: tuple[int | str, ...] | None
    threads: int | None
    cluster: tuple[int, ...] | None
    residency: int | Literal["auto"] | None
    scheduler: str | None
    swizzle: tuple[tuple[str, object], ...] | None
    provenance: tuple[FieldProvenance, ...]
```

| LaunchIR field | 首选来源 | 显式 binding | 缺失结果 |
|---|---|---:|---|
| `work_grid` | semantic logical grid；persistent handler 可提供审计事实 | 允许 | full-native `partial`；periodic 使用 container 前仍需 concrete semantic grid |
| `physical_grid` | concrete block binding；persistent 时来自 handler/binding | 允许 | full-native `partial`；periodic container 投影为 work grid |
| `threads` | concrete semantic block dimensions 的乘积 | 允许 | `partial`；periodic/full-native 均不能调用 |
| `cluster` | semantic cluster binding；能证明非 cluster 时 `(1,)` | 允许 | full-native `partial`；periodic container 固定 `(1,)` 且只作容器 |
| `residency` | user/model binding；`auto` 是显式策略值，不是假装已知 occupancy | 允许 | full-native `partial`；periodic container 显式 `auto` |
| `scheduler` | registered semantic scheduler handler 或 versioned user ID | 允许 | full-native `partial/unsupported`；periodic 使用 container ID |
| `swizzle` | semantic annotation/registered scheduler payload；可证明 identity 时 `()` | 允许 | full-native `partial`；periodic container 使用空 projection |
| `periodic_loops` | Deriver + ActorAssigner | 不允许直接填 | `topology_status=partial` |

每个字段必须附 provenance：`semantic_fact`、`registered_semantic_rule`、`explicit_user_binding` 或 `model_policy`。禁止从旧 graph、CUDA 字符串或默认常量偷偷补齐。

```python
@dataclass(frozen=True)
class LoweringRequest:
    scope: Literal["periodic_dag", "full_native"]
    parameter_bindings: Mapping[str, int]
    periodic_region_ids: tuple[str, ...] = ()
    root_region_id: str | None = None
    launch_binding: LaunchModelBinding | None = None
    native_execution: NativeExecutionBinding | None = None
    extern_mode: Literal["audit", "strict"] = "strict"
```

`LoweringRequestTemplate` 与 `LoweringRequest` 字段同构，但允许 calibration-valued native options 尚未绑定；它是 readiness 的公开、不可执行输入。只有 `instantiate(calibration)` 成功后才成为上面的 `LoweringRequest`。

当 `scope="periodic_dag"` 时 `periodic_region_ids` 必须非空、`root_region_id` 必须为空，每个 ID 必须解析到一个 `PeriodicRegionDescriptor`；禁止 implicit first-loop。若 public router 能证明恰好一个 primary steady region，它可以替用户生成该 selector；零个返回 unsupported，多个返回 typed `AMBIGUOUS_PERIODIC_REGION` 并列出 candidates。result 以同样 ID 返回 mapping，official `lower_periodic(loop=name)` 的 `name` 由 descriptor 唯一绑定。

当 `scope="full_native"` 时 `root_region_id` 必须唯一解析到覆盖所选 launch 全部 phase 的 `RegionIR` root、`periodic_region_ids` 必须为空，并且必须提供 `LaunchModelBinding` 与 `NativeExecutionBinding`。一次性或 trip-count=1 的 temporal body 以 `PeriodicLoopIR(iterations=1)` 承载 phase ownership，并在 `RegionIR` 中不绑定 `PeriodicAxisIR`；不得为了获得 II 人工扩成重复 loop。trip-count>1 的真实 temporal loop才可绑定 periodic axis。

full-native 的执行策略不塞进 `LaunchIR`，而由 versioned `NativeExecutionBinding` 明确承载：

```python
@dataclass(frozen=True)
class NativeExecutionBinding:
    ii_mode: str
    unroll_threshold: int
    max_inline_iterations: int
    max_finite_iterations: int
    cost_source: str
    launch_name: str
    launch_topology: LaunchTopology
    multi_cta_policy: str
    resident_schedule: ResidentScheduleConfig | None
    resident_ctas_per_sm: int | None
    boundary_policy: str
    wave_policy: str
    liveness_policy: str
    small_tile: SmallTileLatencyConfig | None
    kernel_launch_s: float
    host_dispatch_s: float
    reject_proven_infeasible: bool
    provenance: tuple[FieldProvenance, ...]
```

这些字段与 pinned `NativeModelOptions` 一一对应；optional 仅表示 official policy 允许 `None`，不是 adapter 遗漏。adapter 有意比 official 默认更严格：`launch_topology` 在 full-native binding 中必须显式给出，即使 official 类型允许 None，以免 executor 静默推导。每个 concrete 值（包括 official-default-equivalent 值）都有 provenance。缺任一所选 topology/policy 要求的字段时，`LaunchIR` 若已完整仍保持 `launch_status=complete`，另记 `execution_status=partial` 并禁止 `model_native`；launch 轴只描述 `LaunchIR`，绝不承载 executor policy。cluster/cooperative path 缺 TileSight cluster-aware oracle declaration时是 `cost_status=unsupported`，不是 launch incomplete。`PeriodicLaunchContainer` 永远不带 `NativeExecutionBinding`，postcondition 明确拒绝把两者组合。

Launch provenance 按字段、按维度保存，并包含 `LaunchIR.name`。extractor 对缺失 x/y/z 维度形成的 `1` 必须区分 `proved_identity_dimension` 与 `unknown_default`；只有前者能进入 complete/projected launch。

### 4.3 structured control 与动态结构

official `RegionIR` 当前只有 `PhaseRegion`、`SequenceRegion` 和 concrete `LoopRegion`，没有通用 branch node，也不接受未知 trip count。因此：

- compile-time predicate：静态 specialize，只发射可达分支；
- runtime predicate 且两支完全等价：允许 guarded merge，proof 必须同时覆盖 Work、canonical reads/writes、alias group、side effects、state/carry、pipeline lifetime、successor control 和 actor domain；
- runtime predicate 且两支不等价：`topology_status=partial`，不生成 full RegionIR；
- symbolic extent 经 `parameter_bindings` 具体化：生成 concrete LoopRegion；否则 incomplete；
- persistent assignment：handler 可用于审计 logical work queue、exit、logical/physical grid，但 pinned `model_native` 不消费该 scheduler；periodic body可分析，full-native 一律 `unsupported_by_pinned_tilesight`。

五个 anchor 固定到 official API 当前可表达的 specialization。动态 branch/assignment mutation 是 failure-first gate，不能被悄悄线性化。

### 4.4 named periodic region

`PeriodicRegionDescriptor` 不是按 TIR 遇到的第一个 loop 命名，而是一个可审计的齐次 steady-state group：

```text
region_id
source_loop_ids
class_predicate                    # 例如 tile_m == 7 && loop_range == 8
source_iteration_predicate         # 例如 1 <= n_idx < loop_range - 1
phase_ids
actor_roles
fusion_evidence
boundary_evidence                  # prologue / steady / epilogue
iteration_semantics                # concrete 或 symbolic-not-consumed
occurrence_multiplicity
partition_proof                    # classes/boundaries 互斥且穷尽 source occurrences
tilesight_loop_name
```

多个 actor-domain loop 只有在以下证明同时成立时才能组成一个 descriptor：共享同一逻辑 iteration coordinate，存在显式 data/control/pipeline dependencies，边界分类后每次 occurrence 的 Work/dependency/resource order 相同，并且 actor phases 在一个 TileSight `PeriodicLoopIR` 中恰好覆盖一次。动态 persistent trip count 可以标 `symbolic_not_consumed_by_periodic_scheduler`，因为 periodic II 不需要 finite trip count；它不能进入 concrete `LoopRegion` 或 full-native。

GEMM 固定一个 `anchor.gemm.k_mainloop`，同时建立 `anchor.gemm.full_kernel` native root：`clear` prologue、32 次 K-loop body 和两步 output-copy epilogue；periodic request 用于审计 steady II，full-native request 用于组合 finite boundary 与 `(8,8,1)` grid/wave 后输出同 CUPTI 口径的 kernel duration。两者必须引用同一组 phase/Work facts，禁止维护两套独立 GEMM graph。attention 不能把三个 `T.Persistent` 外层直接称为一个齐次 periodic loop：固定 anchor 中 `tile_m=0..15`，`loop_range=tile_m+1`；每个 persistent assignment item 又执行两个 `sub_idx`，而 `n_idx==0`、中间迭代、最后迭代以及 loop 后 PV drain/normalize/store 的 phase 集不同。deriver 因而先建立 16 个 `PersistentWorkUnitClassDescriptor`：

```text
class_id = anchor.attention.tile_m_{0..15}.loop_range_{1..16}
source_actor_loops = producer, consumer_0, consumer_1
outer_assignment_multiplicity = proved from batch/head/pair/group domain
first_iteration_count = 1
steady_middle_count = max(loop_range - 2, 0)
last_iteration_count = 0 if loop_range == 1 else 1
drain_finalize_count = 1              # 每个 sub-work-item 都重复，不是 kernel epilogue
```

三个 actor loop 的融合 proof 只在同一个固定 `tile_m/loop_range` class 内成立，并要求相同 assignment coordinate、barrier/buffer dependencies 与 sub-index mapping。16 个 class predicate 必须互斥且穷尽 `pair_idx×sub_idx`，各自 multiplicity 的和必须等于 512 个 sub-work-items；每个 class 内 first/middle/last/finalize occurrence 数之和再与源码 loop/body 对齐。`n_idx==0` 及 `n_idx==loop_range-1` 按 predicate specialization 保存为 boundary regions；`v` drain、normalize 和 output store 保存在每个 class 的 repeated finalize region，禁止写成 one-time post-loop。只有 `loop_range>=3` 的 14 个 class 产生 `anchor.attention.tile_m_{i}.steady_middle` periodic descriptor；每个 descriptor 对 `1 <= n_idx < loop_range-1` 做证明，令 official `PeriodicLoopIR.iterations=loop_range-2`，才交给 `lower_periodic`。`loop_range=1/2` 以及所有 first/last/finalize 仍进入 semantic/work/structural coverage，但不冒充 steady-II DAG。

attention periodic request 必须显式选择这 14 个 region ID（或 manifest 中冻结的等价集合）；artifact 返回逐 ID DAG。Stage 6 要求 14 个 homogeneous DAG 均可定价，并验证它们在该 anchor 下给出相同 middle-iteration II；该结果只代表 KV middle steady II。有限 `waves + loop_break`、不同 CTA 获得的 work-unit 数和 repeated finalize 不进入该 II，也不据此合成 full kernel latency。任何 class、boundary multiplicity 或 actor fusion proof 不完整时，相关 descriptor topology partial，不能以 candidate count=1 回退。

### 4.5 reduce/conv 的 full-native root

不能为了让五类 anchor 看起来一致而给没有真实重复语义的 kernel 伪造 periodic region：

- `reduce_sum_4096x1024_fp16` 的源码 specialization 没有外显 temporal reduction loop；`T.reduce_sum` 是一次 typed reduction primitive。它生成 `anchor.reduce.full_kernel`：一个 trip-count=1 的 owner loop 承载 `load_x -> cast_fp32 -> reduce_sum -> cast_fp16 -> store_out` phases，native root 按该顺序完整覆盖，且没有 `PeriodicAxisIR`。launch 由 semantic `T.Kernel(ceildiv(4096,8), threads=128)` 得到 `work_grid=physical_grid=(512,1,1)`。
- `conv2d_1x1_n1_c128_h64_w64_o256_fp16` 确有 `T.Pipelined(ceildiv(c_in, block_k), num_stages=2)`，但固定 specialization 的 `c_in=block_k=128`，真实 trip count 恰为 1。它生成 `anchor.conv1x1.full_kernel`：`clear` prologue、trip-count=1 的 `load_weight + load_data + gemm` body、以及 bounds/cast/store epilogue；该 loop 同样不绑定 `PeriodicAxisIR`。launch 由 semantic grid 得到 `work_grid=physical_grid=(32,4,1)`、`threads=128`，显式 `T.use_swizzle(10, enable=True)` 经 versioned semantic scheduler handler 投影，不能靠函数名补齐。

二者都请求 `scope="full_native"`，使用 `LaunchTopology.single()` 与 kernel-only latency policy（`kernel_launch_s=host_dispatch_s=0`，provenance=`explicit_kernel_duration_scope`）。readiness gate 要求 root 对 selected launch 的每个 phase 恰好覆盖一次。将来 conv specialization 的真实 K trip count 大于 1 时，才按同一通用规则生成 periodic axis；这不改变当前 anchor 的事实。

## 5. 核心接口

### 5.1 SemanticInterpreter

逐个解释 semantic operation 的逻辑工作量，不决定 phase、actor 或 Timing。

```python
class SemanticInterpreter(Protocol):
    def interpret(self, *, operation, facts, parameter_bindings) -> InterpretedWork: ...

@dataclass(frozen=True)
class InterpretedWork:
    operation_id: str
    work: Work | None
    evidence: WorkEvidence
    status: Literal["complete", "symbolic", "opaque", "unsupported"]
    diagnostics: tuple[Diagnostic, ...] = ()
```

`Work.attrs` 使用 versioned namespace：`tl.work.schema`、`tl.work.dtype`、`tl.work.expression_signature`、`tl.work.reduction_kind`、`tl.work.source_operation_ids`。未知 attrs 不允许 cost component 静默解释。

### 5.2 StructuralDeriver

从 regions、loops、operations、accesses、controls 与 carries 推导 topology；不读取 calibration，不计算 Work，不生成 actor。

```python
class StructuralDeriver(Protocol):
    def derive(self, *, semantic: KernelPlan, parameter_bindings) -> StructuralProjection: ...
```

私有 projection 仅保存 phase partition、region records、phase↔operation、dependencies、carries、pipeline buffers、actor hints、resource-order evidence 和 diagnostics。

carry ownership：extractor 保存源码明确或 def-use 证明的 `SemanticStateCarryFact`；deriver 只投影为 TileSight `State/StateCarry`，不得在两处分别猜。

### 5.3 ModelingActorAssigner

```python
class ModelingActorAssigner(Protocol):
    def assign(self, *, topology, interpreted) -> ActorAssignment: ...
```

它只拥有 modeling actor 与 `ActorIR.sequence`；不拥有 `ResourceSequenceIR`，也不发明最终 Timing resource name。Work 缺失或 hint 冲突时返回 partial assignment。

### 5.4 WorkComponentSelector 与 ResourceOrderBinder

每个 Work component 在注册时先声明 architecture-independent logical resource namespace，例如 `tensor`、`scalar_cuda`、`sfu`、`tma`、`smem`。component selection 只依赖 versioned `Work.kind/attrs`，产生 immutable `CostBindingDescriptor(component_id, logical_resources, calibration_key_projection)`，不能读取 Timing。

`ResourceOrderBinder` 在 component selection 后消费 topology、actors 与这些 resource declarations，生成 `ResourceSequenceIR`。oracle 只能为已经声明的 resource 定价，不能新增/改名，从而消除 actor/topology ↔ cost 的反馈环。postcondition 要求每个 resource sequence 恰好覆盖最终 `Timing.resources` 中该 resource 的所有 phase users；冲突时 `cost_status=failed`，不得回头改 phase 或 actor。

若 Stage 3 已证明 staged buffer 的完整 consumer frontier，但不同 actor 间尚无 semantic completion order，则必须产生 `PipelineReleaseRequirement`，不得伪造 join event 或按词法顺序选择 release。Stage 4 component selection 必须证明候选 phase 属于要求的同一 Work family；`ResourceOrderBinder` 之后由 `resolve_pipeline_releases` 在共同 logical resource 的全序中选择唯一最后 consumer。不存在共同 resource、候选覆盖不全，或多个共同 resource 对最后 consumer 的结论不一致时，assembly 必须拒绝。只有 `PipelineReleaseBinding` 已产生，才可构造 TileSight 单值 `PipelineBuffer.release`。

### 5.5 TileSightAssembler

```python
def assemble_tilesight_ir(
    *, semantic, interpreted, topology, actors, cost_bindings, resource_orders, request
) -> _AssembledTileSightProgram: ...

def validate_tilesight_readiness(
    *, assembled, request_template, component_descriptors
) -> TileSightReadinessReport: ...

def lower_with_cost(
    *, assembled, request, oracle
) -> TileSightLoweringResult: ...
```

`_AssembledTileSightProgram` 是 package-private、不可序列化的 official IR holder，只能流向 readiness validator 或 `lower_with_cost`。所有 production phase 必须是 `Phase(..., timing=None)`。静态 Timing 只允许 official example/test 或显式 debug mode；TileSight 对 static timing 的优先级高于 oracle，production assembler 写 static timing 时 gate 必须拒绝。

进入 assembler 前可审计的前置结果固定为：

```python
@dataclass(frozen=True)
class SemanticAnalysisReport:
    semantic_status: Literal["complete", "partial", "failed"]
    work_status: Literal["complete", "partial", "symbolic", "opaque", "unsupported", "failed"]
    topology_status: Literal["complete", "partial", "unsupported", "failed"]
    interpreted_work: tuple[InterpretedWork, ...]
    topology_summary: TopologySummary
    evidence: LoweringEvidence
    diagnostics: tuple[Diagnostic, ...]
```

它只能证明事实解释与结构推导，不能声称 TileSight launch/cost/execution complete。manifest 的 `analysis_expected` 只由 analysis runner 比较。

在 analysis 与数值 lowering 之间增加严格的 readiness 合同：

```python
@dataclass(frozen=True)
class CalibrationRequirement:
    phase_id: str
    component_id: str
    calibration_key_fields: tuple[tuple[str, object], ...]
    logical_resources: tuple[str, ...]
    context_fields: tuple[str, ...]

@dataclass(frozen=True)
class TileSightReadinessReport:
    request_id: str
    readiness: Literal["complete_except_cost", "not_ready", "failed"]
    request_template: LoweringRequestTemplate | None
    requested_scope: Literal["periodic_dag", "full_native"] | None
    selected_region_ids: tuple[str, ...]
    static_assembly_status: Literal["passed", "not_run", "failed"]
    official_probe_status: Literal["passed", "not_run", "failed"]
    calibration_requirements: tuple[CalibrationRequirement, ...]
    non_executable_summary: NonExecutableIRSummary | None
    evidence: LoweringEvidence
    blockers: tuple[Diagnostic, ...]

@dataclass(frozen=True)
class TileSightReadinessSuite:
    case_id: str
    reports: Mapping[str, TileSightReadinessReport]
```

一个 case 可以有多个 request，但每个 `request_id` 只能对应一个 scope/report；suite 只是确定性 mapping，不合并状态。`complete_except_cost` 是强断言，不是“抽到了一些结构”的别名。它当且仅当同时满足：

1. semantic、Work、topology 均 complete；phase partition、dependencies、carries、pipeline、actors、resource declarations/order 与 multiplicity 全部闭合；
2. requested scope 唯一，periodic descriptors 或 full-native root 完整，所需 launch/execution policy 字段均有 provenance；
3. 每个 phase 已选择真实 component，能够投影完整 calibration key skeleton 和 context requirements；只允许 calibration payload/由 payload 得出的 `Timing` 缺失；
4. production private assembly 以 `Phase(timing=None)` 构造 official `KernelIR/RegionIR` 并通过 adapter 与 official dataclass 的全部静态后置条件；
5. test/gate-only `StructuralProbeOracle` 为已经声明的 logical resources 返回有限、正值的 sentinel `Timing`，实际调用 pinned official `lower_periodic()` 或 `model_native()` 成功；official 返回的所有数值和 artifact 立即丢弃，只保存 API 版本、结构 fingerprint、计数与 pass/fail；
6. public API、report、cache 和 serialization 都不能取得 probe oracle、sentinel Timing 或 probe 产生的 DAG/native result。

probe 只能验证“补入真实 calibration 后结构与接口可执行”，不能验证 latency 数值，也不能替缺失的 component、key projection、resource order、launch 或 execution binding 补洞。任何上述静态项缺失都必须是 `not_ready`，禁止调用 probe。`SemanticAnalysisReport`、`TileSightReadinessReport` 与真正的 `TileSightLoweringResult` 是三种不同报告，分别由 analysis、readiness 和 numeric runner 检查；readiness 不是第三种 lowering scope，也没有 `cost_status`、`execution_status` 或 public executable artifact。

manifest 的 `analysis_expected` 由 analysis runner 比较，`tilesight_readiness_expected` 由 readiness runner 比较，`periodic_lowering_expected`/`full_native_lowering_expected` 才由 assembler/model runner 比较。三套 schema 与 checker 分开。

结果采用正交状态轴与判别 artifact：

```python
@dataclass(frozen=True)
class PeriodicArtifact:
    periodic_dags: Mapping[str, PeriodicDAG]
    summaries: Mapping[str, NonExecutableIRSummary]
    # 不含 KernelIR / RegionIR / PeriodicLoopIR

@dataclass(frozen=True)
class FullNativeArtifact:
    kernel_ir: KernelIR
    region_ir: RegionIR
    execution_binding: NativeExecutionBinding

@dataclass(frozen=True)
class TileSightLoweringResult:
    request_scope: Literal["periodic_dag", "full_native"]
    executable_scope: Literal["none", "periodic", "full_native"]
    artifact: PeriodicArtifact | FullNativeArtifact | None
    semantic_status: Literal["complete", "partial", "failed"]
    work_status: Literal["complete", "partial", "symbolic", "opaque", "unsupported", "failed"]
    topology_status: Literal["complete", "partial", "unsupported", "failed"]
    launch_status: Literal["complete", "projected_periodic_container", "partial", "unsupported", "failed"]
    cost_status: Literal["complete", "partial", "unsupported", "not_requested", "failed"]
    execution_status: Literal["complete", "partial", "unsupported", "not_requested", "failed"]
    execution_reason: str | None
    overall_status: str
    error_code: str | None
    evidence: LoweringEvidence
    diagnostics: tuple[Diagnostic, ...]
```

每个轴是 total join：

```text
semantic: failed > partial > complete
work:     failed > unsupported > opaque > symbolic > partial > complete
topology: failed > unsupported > partial > complete
launch:   failed > unsupported > partial > projected_periodic_container > complete
cost:     failed > unsupported > partial > complete > not_requested
execution: failed > unsupported > partial > complete > not_requested
```

同一 kernel 出现 mixed symbolic/opaque/unsupported 时按对应 join 取唯一值，同时保留逐 operation 状态。`overall_status` 是纯函数：任一 failed→`failed`；否则 semantic partial→`semantic_incomplete`；否则 execution unsupported→`unsupported_execution`；否则 topology/launch unsupported→`unsupported_scope`；否则 topology/launch partial→`topology_or_launch_incomplete`；否则 work 非 complete→`work_incomplete_or_opaque`；否则 requested cost 非 complete→`cost_incomplete`；否则 requested execution partial→`execution_incomplete`；否则→`complete`。cost/execution `not_requested` 不降低 overall；`projected_periodic_container` 在 periodic scope 可视为容器完备，但在 full-native scope 是非法组合。persistent full-native 固定为 `launch_status=complete, execution_status=unsupported, execution_reason="pinned_tilesight_has_no_persistent_executor"`。full-native 缺 execution binding/policy 则是 `launch_status=complete, execution_status=partial`。

artifact availability 也是纯函数：semantic/work/topology 不是 complete、launch partial/unsupported、execution failed 时 `artifact=None, executable_scope=none`。periodic request 只有在每个 requested descriptor 都成功 lower 后返回 `PeriodicArtifact, executable_scope=periodic`；内部 projected IR 不可见。full-native 只有 launch/work/topology/cost/execution 全 complete 才返回 `FullNativeArtifact, executable_scope=full_native`。persistent full-native 即使 KernelIR/RegionIR 可在内部构造，也必须丢弃并返回 `artifact=None`。

构造时不变量：`PeriodicArtifact ⇒ request_scope=periodic_dag ∧ executable_scope=periodic ∧ launch_status=projected_periodic_container ∧ execution_status=not_requested`；`FullNativeArtifact ⇒ request_scope=full_native ∧ executable_scope=full_native ∧ execution_status=complete`；`execution_status in {partial,unsupported} ⇒ executable_scope=none ∧ artifact=None`；`semantic_status != complete ⇒ overall_status != complete ∧ executable_scope=none ∧ artifact=None`；`overall_status=complete ⇒ semantic/work/topology complete ∧ launch 对所选 scope 合法 ∧ 所有 requested cost/execution 轴 complete`。任何违反都是 `INTERNAL_CONTRACT`。

按 scope 的 artifact/调用决策：

| request / 最终状态 | public artifact | official call | core 返回 | strict wrapper / CLI |
|---|---:|---:|---|---|
| periodic，全部 requested regions lower 成功 | `PeriodicArtifact` | 内部逐 ID `lower_periodic`，返回前丢 IR | result | success / exit 0 |
| periodic，cost not requested | `None`（只返回 summaries/evidence） | 不调用 | result | success-without-estimate / exit 0 |
| periodic，selector 空/歧义 | None | 不调用 | incomplete result | `AnalysisIncompleteError` / exit 2 |
| periodic，semantic grid/threads 不 concrete | None | 不调用 | incomplete result | `AnalysisIncompleteError` / exit 2 |
| 任一 scope，semantic partial | None | 禁止 | incomplete result | `AnalysisIncompleteError` / exit 2 |
| full-native，所有轴及 execution complete | `FullNativeArtifact` | `model_native` | result | success / exit 0 |
| full-native，LaunchIR complete、execution binding/policy 缺失 | None | 禁止 | incomplete result | `AnalysisIncompleteError` / exit 2 |
| full-native，persistent on pinned TileSight | None | 禁止 | unsupported result | `AnalysisIncompleteError` / exit 2 |
| 任一 scope，work opaque/symbolic/unsupported | None | 禁止 cost/model | incomplete result | `AnalysisIncompleteError` / exit 2 |
| API misuse/contract violation | None | 禁止 | typed exception | report `USER_INPUT_INVALID`/`INTERNAL_INVARIANT_VIOLATION`，exit 3 |

上表与 join 不是两套手写逻辑：实现只有一个 `derive_result_state(request, observations) -> ResultDecision` 纯函数，输出所有 axis、overall、artifact kind、official call permission、error code 与 exit code。对有限状态笛卡尔积做 property test，保证函数 total、deterministic 且满足构造不变量。

core lowering 对预期的 incomplete/opaque 永不抛异常，始终返回 evidence-rich result。Python `strict` wrapper 在取得 result 后抛 `AnalysisIncompleteError`，异常对象携带 result；CLI worker 先写 `report.json` 再返回 exit 2。`audit` 直接返回 result。这样 strict 语义与既有 report-only 错误通道一致。

未知 statement extern：保存 occurrence，`work_status=opaque`、`topology_status=partial`；若影响 launch则 `launch_status=partial`；其 strict/audit 行为完全服从上表。

### 5.6 Work-native CostOracle

现有 calibration 不能整套复用。可复用的是 payload、key schema、serialization/digest/provenance 和已验证 composition 公式；必须替换依赖 `AnalysisFactView`、旧 physical groups/bindings、旧 `AnalysisPlanBundle` 的 matcher/binder，以及会回写 phase partition 的逻辑。

```python
class TileLangWorkloadCostOracle:
    def bind_context(self, context: WaveCostContext) -> "BoundWorkCostOracle": ...

class BoundWorkCostOracle:
    def resolve(self, phase: Phase) -> Timing: ...
```

`resolve` 消费 `Phase.work`、versioned attrs 和 immutable calibration；`bind_context` 消费 active SM、wave kind、effective residency 等 TileSight 空间上下文。与 wave 无关的 component 返回等价 immutable view。需要 context 而只跑 periodic DAG 时，必须标 estimate scope，不能假装已有 full-grid cost。

旧 key 到新事实的投影必须逐项登记，不得泛称“复用”：

| 旧 calibration/key 字段 | 新来源 | 结论 |
|---|---|---|
| dtype、tile/operation shape、request bytes、pipeline stages | versioned `Work.attrs` + semantic buffer/loop evidence | exact，可复用 payload |
| dependency pattern、wait group | topology/carry/pipeline evidence | 仅有 proof 时 projected；否则旧 entry 不可匹配 |
| operand mode、instruction shape | 不从高层 Work 猜 | 不可复用；除非用户选择显式 implementation-intent component |
| producer threads、consumer warpgroups、physical binding | 不属于 semantic DAG | 不可复用为默认 matcher |
| resource name | `WorkComponentDescriptor.logical_resources` | 新权威命名空间，旧字符串需显式 migration |
| wave_kind | `WaveCostContext.wave_kind` | exact |
| physical_sm_count | `WaveCostContext.physical_sm_count` | exact |
| logical_slot_count | `WaveCostContext.logical_slot_count` | exact；不得改名成 active CTAs |
| active_physical_sms | `WaveCostContext.active_physical_sms` | exact |
| active_logical_slots | `WaveCostContext.active_logical_slots` | exact |
| resident work units/slot | `WaveCostContext.resident_work_units_per_slot` | exact |
| work_units | `WaveCostContext.work_units` | exact |
| topology | typed `WaveCostContext.topology` | exact；不能字符串降级 |

每个 component descriptor 同时声明 `accepted_work_schema`、logical resources、required attrs、calibration key projector、context sensitivity、conflict/composition policy。pointwise/reduction/SFU 的首批 component 与 H200 calibration 是 Stage 5 的必做项，不再列为开放问题；在它们完成前 attention 的 cost gate 明确是 partial，而不是伪 complete。

## 6. Work 单位与 multiplicity 守恒

### 6.1 唯一计数单位

一个 `InterpretedWork` 默认表示：一个 logical CTA program，在一个 periodic iteration 中，该 phase occurrence 执行一次所完成的逻辑工作。非 periodic region 则是一个 logical CTA program 中该 phase occurrence 一次的工作。它不是整 grid、整 kernel、整 actor group或底层单指令。

### 6.2 逐轴 ownership ledger

每个 logical domain factor/slice 必须有且只有一个 `applied_multiplier_owner`：Work 数值、actor `instances_per_cta`、region/periodic iteration、`LaunchIR.work_grid`、predicate/non-work domain之一。ownership 以 factor/slice 为粒度，允许一个原始 axis 被 split/fuse/thread-map 后分别归属；不能把整 axis 粗暴标成一个 owner。

`MultiplicityLedger` 保存 `axis_fact_id`、slice/index map、concrete/symbolic extent、`applied_multiplier_owner`、typed `representational_mirrors` 和 proof。零 applied owner 是漏计，多 applied owner 是重复计数；mirror 不参与数值相乘，但必须与同一 expected-binding 表中的 target value、axis fact、owner 和 slice fields 全部相等。required mirror 集也必须由该表生成，禁止另维护仅检查 path presence 的清单。

同一 axis 的不同 slice 可以分别登记 ownership。当前实现只对 whole-axis ownership 做数值投影；若非 whole-axis slice 与 operation domain 相交，Work interpretation 必须 typed fail-closed。只有后续实现 slice 数值守恒和反例 gate 后，才能把该状态升级为 complete。

official full-native 要求同一 periodic trip count 同时出现在 `PeriodicLoopIR.iterations` 与 `LoopRegion.trip_count`，两者是 representational mirrors，不是两个 applied multipliers。ledger 将 applied owner 记为 `periodic_iteration`，并记录两字段相等；不把它误判成重复计数。

不能笼统“排除 thread/vector/unroll”：

- 若枚举不同 logical elements，属于 Work；
- 若只描述同一 work 的执行映射，属于 actor domain 或 non-work；
- periodic loop 的 applied owner 是 `periodic_iteration`，并镜像到 `PeriodicLoopIR.iterations/LoopRegion.trip_count`；
- grid axis 属于 `work_grid`；
- 归属必须由 domain/access/expression facts 证明。

### 6.3 四类基础 Work

| family | 计数依据 | TileSight 表达 |
|---|---|---|
| transfer | unique logical footprint × dtype bytes；读写分别计 | `Work.copy` 或明确 load/store kind |
| contraction | `2*M*N*K` per occurrence；M/N/K 来自 typed payload | `Work.mma` |
| pointwise | expression DAG typed histogram × logical output domain | `Work.pointwise` |
| reduction | reduced elements、combine/finalize count、reducer kind、dtype | `Work.reduce` |

pointwise histogram 至少区分 arithmetic、compare、conversion、SFU 和 select/predicate，作为 versioned attrs 由 cost component 消费。conv/attention 是四类 Work 的组合 DAG，不是新 family。FFT butterfly 首轮保存可解释的 pointwise facts，并把未注册 sync/extern 节点表示成 opaque；按 manifest 的 analysis report 返回 `work=opaque/topology=partial` 与稳定 diagnostic，`model_request=not_requested`，不得按名称识别或伪补 cost。

## 7. phase、依赖与 pipeline

### 7.1 phase 定义

phase 是 TileSight scheduler 的最小可定价节点。多个相邻 operation 仅在同一控制域/periodic occurrence、中间无同步/materialization/actor 切换、可由一个 component 合法定价且不隐藏 dependency/carry/lifetime 时合并。

强制边界：显式 tile-op、barrier/wait/fence、跨 storage materialization、loop/branch/control domain、actor hint、state carry、pipeline acquire/release、persistent assignment/exit。

### 7.2 dependency event 语义

| 语义 | TileSight 表达 |
|---|---|
| 单 writer RAW | canonical reads/writes 自动推导 `writer.done -> reader.start`；禁止重复 explicit edge |
| WAR | 对 SSA/versioned Buffer 添加 `reader.done -> later_writer.start` |
| WAW | 对 SSA/versioned Buffer 添加 `prior_writer.done -> later_writer.start` |
| control/program completion | `source.done -> target.start` |
| issue order | `ResourceSequenceIR`；确需跨资源 start order 时 `source.start -> target.start` |
| loop carry | `StateCarry(source.done, target.start, iteration_distance>0)` |

official lowering 对同一 `Buffer` 的两个 writer无条件拒绝，即使已有 WAW proof。因此 assembler 先做 semantic-storage SSA：每个 reaching definition 生成独立 versioned TileSight `Buffer`，共享 `alias_group` 保存物理/语义 storage identity；read 绑定唯一 reaching version，WAR/WAW 用显式 edge 连接版本。loop-carried in-place update 使用 `buffer_prev/buffer_next + StateCarry`，不在同一 Buffer 上制造双 writer。

同一 region 多个未排序 writer、无法求唯一 reaching definition，或 branch merge 不满足完全等价 proof 时，dependency unresolved，`topology_status=partial`。contract tests 必须覆盖 ordered two writers、read-then-overwrite 和 loop-carried in-place update；三者未通过前不能宣称 dependency contract complete。

### 7.3 pipeline buffer

对 `num_stages=S` 且关系可证明的 staged buffer：`Buffer.slots=S`、`PipelineBuffer.capacity=S`、`acquire=producer.start`、`release=last_consumer.done`。多 consumer 无法证明 completion order、且无法证明一个可由共同 resource 全序闭合的完整 frontier 时，`topology_status=partial`。若完整 frontier、共同 Work family 与后续解析义务均已证明，则 Stage 3 可携带 `PipelineReleaseRequirement`；这不是 release event，也不能直接进入 assembly。Stage 4/assembly 前必须按第 5.4 节得到唯一 `PipelineReleaseBinding`，否则 fail closed。barrier/wait/fence 只用于证明，不反推物理 barrier 展开。

### 7.4 RegionIR 完整覆盖

`model_native` 要求 selected launch 每个 phase 在 RegionIR 恰好出现一次，concrete trip count 匹配 specialization。assembler gate 验证 no missing/duplicate/foreign phase、trip count 相等、branch 合法 specialize/merge、periodic axis 指向同一 loop、所有 production phase `timing is None`。

## 8. external call 与 opaque 合同

external registry 精确 key 是 `(call_operator, callee_symbol, schema_version)`。handler 输出 typed accesses、side effects、domain、work family 与 control behavior。

- `audit`：保留 opaque occurrence、已知参数/拓扑和 diagnostic，继续 census；
- `strict`：core 同样返回 evidence-rich incomplete result；Python wrapper 随后抛携带 result 的 `AnalysisIncompleteError`，CLI 写 report 后 exit 2；不进入 complete model。

未注册 extern 必须保存 operator/symbol/typed scalar args、Buffer/BufferRegion fact refs、region/loop/occurrence ownership；在未知副作用范围建立 conservative opaque barrier；不丢后续节点，不填零 Work/Timing，并发稳定 code/boundary/evidence IDs。

五类 anchor 若主路径含 unresolved extern，可通过 census，但不能通过 work/topology complete gate。这就是 call extern kernel 的预期行为。

## 9. 可复现 anchor manifest

### 9.1 schema

新建 versioned `KernelSpecializationManifest`。每条包含 case ID、source revision、factory/import symbol、construction parameters、runtime input shapes/dtypes（若通过 Op 选择）、specialization kwargs、extraction method、expected PrimFunc count、selected kernel class、arch 与 `analysis_expected`。具备合法 request template 的条目必须有 `tilesight_readiness_expected`；进入数值模型的条目再按 scope 拥有 `periodic_lowering_expected` 或 `full_native_lowering_expected`。analysis-only 条目必须写 `model_request=not_requested`，不拥有 cost status。不支持原因保存在 readiness/analysis diagnostic。

manifest 是 repo fixture，不依赖隐含 autotune cache。factory/config 无法独立复现时 case 失败。正式基线是 [dag-lowering-anchor-manifest-v1.json](../../manifests/dag-lowering-anchor-manifest-v1.json)，不是下表中的自然语言摘要。

### 9.2 首批固定 anchor

| case | factory / selection | construction/input | specialization | 预期 |
|---|---|---|---|---|
| GEMM | `tests.test_gemm_vertical.build_kernel` | 1024³ fp16 | `128×128×32, stages=3, threads=128` | periodic II + full-native kernel duration complete |
| Attention | direct `_gqa_fwd_ws_persistent_causal_kernel`；另验 `GroupedQueryAttentionPrefillDenseFwdOp` 选择关系 | B=1,H=Hkv=32,S=2048,D=128,fp16 | `block_m=block_n=128` | 16 work-unit classes；14 homogeneous middle-periodic DAG cost complete；full-native unsupported |
| Reduce | direct `_simple_reduce_kernel`；另验 `SumFwdOp` 关系 | `(4096,1024)` fp16 sum | `block_m=8,threads=128` | full-native root readiness complete-except-cost；Stage 5 后 numeric |
| Conv | direct `_conv2d_1x1_kernel`；另验 `Conv2dFwdOp` 关系 | X=(1,128,64,64), W=(256,128,1,1), fp16 | `64×128×128, stages=2, threads=128, raster=true` | trip-count=1 full-native root readiness complete-except-cost；Stage 5 后 numeric |
| FFT | direct `_fft_c2c_kernel`；另验 `FFTC2COp` 关系 | batch=1024,n=1024,complex64 | `block_size=1024,threads=512` | analysis work opaque/topology partial + diagnostic；model not requested |

这些并非待补值。2026-08-31 已在 H200、TileLang 0.1.12 上用 pinned TileOps `95ba6cae` 直接重建五个 PrimFunc，均为一个 PrimFunc；manifest 已保存 global symbol、script SHA-256、TVM structural hash observation、完整 factory args/get_tir kwargs 和唯一 stage expectation。`experiments/reproducers/check_dag_plan_anchor_manifest.py` 只读该人工审阅基线，重新构造 PrimFunc 并 fail-closed 核对 manifest schema/case 集、四个源码 revision、TileLang 的 TVM gitlink revision、实际 imported module provenance、Python/Torch/CUDA/TileLang 环境、TVM runtime Python tree digest、TileLang native library digests、PrimFunc 数量、symbol 与规范 digest；它没有更新基线的模式。editable TileLang 若从另一目录加载，checker 要求其 runtime Python tree 与 revision-checked checkout 完全等价，并单独绑定实际加载的 TVM Python runtime 和 native artifacts。四个普通 case 的 TVM structural hash 也做严格比较。persistent attention 含 TVM free-object identity：在相同 revision、相同 canonical script SHA 下，2026-08-31 连续进程观察到不同 structural hash，因此该字段明确为 observation-only，绝不把最新随机值回写成期望值。

`experiments/reproducers/check_dag_plan_public_selection.py` 在 H200 上为 manifest 的真实 shapes/dtypes 创建 CUDA tensors，并执行 `public Op.__call__`。它只在 routing 之后 stub `Kernel.__call__`，因此 public device/shape/dtype validation、target resolution、selector parameter derivation 和 output reshape 都真实执行，但目标 kernel 本身不运行；gate 要求恰好一次预期 Kernel class 调用及 public output shape/dtype 一致。前者证明“被分析的规范 IR 与执行环境没漂移”，后者证明“真实用户入口仍选择该实现”；两者不得合并。

manifest 中的 `analysis_expected`、`tilesight_readiness_expected` 与 numeric lowering expectation 是后续 runner 的验收预言，不由上述 identity/selection checker 假装验证。Stage 4 依次生成 canonical `SemanticAnalysisReport` 与 `TileSightReadinessReport`，Stage 6 生成 `TileSightLoweringResult`；各自 checker 分别比较状态、diagnostic、graph/region counts、probe fingerprint 与（仅 Stage 6）numeric tolerance。未生成这些 report 时，不得把 manifest 标记为已通过该阶段。`model_request="not_requested"` 表示该 anchor 停在前置分析报告，不是第三种 lowering scope。

## 10. 全 TileOps census

Stage B inventory 只作为 discovery seed，不声称已提供所有 kernel instance。本轮新增 provider：

```text
TileOps op/factory discovery
  -> single-kernel eligibility
  -> parameter/config enumeration
  -> KernelSpecializationManifest
  -> get_tir / PrimFunc extraction
  -> semantic/work/topology lowering
```

只处理一个明确 TileLang PrimFunc 的 case；不分析 multi-kernel op，不把 Torch/CUDA 准备 kernel 当目标；不能复现 specialization 的条目标 `provider_incomplete`。

census 记录 revision、factory/parameters、PrimFunc digest、semantic surfaces、loop/control、extern、四类 Work 覆盖、五个状态轴、diagnostics 与 unsupported reason。广度扫描允许 partial；深度 anchor 才要求目标状态 complete。

## 11. 实施阶段与 Gate

### Stage 0：冻结合同与测例

pin revisions；复验已提交的五类 concrete manifest；用 `dag-lowering-contract-v1.json` 冻结 request、statuses、Launch/NativeExecution binding、adapter-owned error codes、开放 diagnostic namespace、production timing/probe policy 与 pinned TileSight signatures。

Gate：五个 case 在 fresh environment 从 manifest 重建预期 PrimFunc 数与 digest；contract test 匹配 pinned TileSight。

### Stage 1：SemanticExtractor 与 extern 加固

修复 statement extern、Buffer/BufferRegion 参数保真；补齐 launch/scheduler 可提取事实；建立 occurrence conservation。

Gate：unknown extern 在 audit/strict 产生规定状态；每个 occurrence 恰有 disposition；不读取旧 graph/CUDA artifact。

### Stage 2：冻结 lowering contracts

实现 WorkEvidence、private projection、ActorAssignment、WorkComponentSelector、ResourceOrderBinder、Launch/NativeExecution binding、`LoweringRequestTemplate`、`TileSightReadinessReport`、MultiplicityLedger、正交状态和 import/serialization 边界。

Gate：authority、status precedence、unknown propagation、static timing rejection、readiness 不变量与 probe 隔离全有 contract tests。property test 必须证明 `complete_except_cost` 只允许 calibration payload/Timing 缺失，其他任一字段缺失都会变成 `not_ready`。

### Stage 3：五类 anchor 结构推导

按 manifest 处理 GEMM、reduce、attention、conv、FFT；实现 phase、region、dependency、carry、pipeline 与 branch/persistent policy。

Gate：phase↔operation coverage；GEMM 与 attention requested periodic descriptors 满足 region coverage；reduce/conv 的 full-native root 对 selected launch phase 恰好覆盖一次；FFT 稳定 incomplete；event 与 pipeline 合同成立。显式 `loop_carried` 必须生成 carry 而不是普通 dependency；无序多写者必须 fail closed。多 consumer release 若尚未唯一化，必须带正式的 `PipelineReleaseRequirement`，并由共同 resource 全序的正反例证明 resolver 不采用词法顺序。attention 必须得到 16 个 work-unit classes、14 个 steady-middle descriptors，并保留每类 first/last/repeated-finalize，不能将有限 waves/loop-break 线性化。reduce/conv 必须按第 4.5 节保留真实 trip-count=1，禁止伪造 periodic II。

### Stage 4：五类 anchor Work 解释

Stage 3/4 接口分开、按 anchor 联合迭代：每个 anchor 先过结构，再过 Work/multiplicity，不等五类结构全写完才验证 Work。

Gate 分两层：先验证 bytes/FLOPs/histogram 与手工公式一致；unique-byte projection 只接受可证明注入的地址映射，无损 cast 正例与 mod/floordiv/乘零/narrowing cast 反例均冻结；每个 factor/slice 恰好一个 applied owner，official mirror 的 target value、axis、owner、slice binding 均有 equality proof；partial slice 未实现数值投影时必须 fail-closed；softcap mutation 只改变精确列出的相关 pointwise Work；attention 的 16 类分别核对 first/middle/last/finalize multiplicity，finalize 每个 sub-work-item 一次；conv/reduce/FFT 不靠名称。随后为四类基础 Work 登记 cost-free component descriptor（component ID、accepted Work schema、logical resources、required attrs、calibration-key projector 与 context requirements，但不含 calibration payload/Timing），生成 GEMM periodic、GEMM full-native、attention periodic、reduce full-native、conv full-native 五个 request template，完成 static assembly，并用 `StructuralProbeOracle` 通过各自 official API；五个 request readiness 必须为 `complete_except_cost`。FFT 必须为 `not_ready`，opaque 只形成 analysis/readiness diagnostic，不触发 probe 或 cost/model。

### Stage 5：Work-native CostOracle

在 Stage 4 已冻结的 descriptor/key projector 上实现数值解析：迁移 calibration payload/key/digest；按第 5.6 节映射表重写 Work-native matcher 的 payload lookup；实现 composition 与 `bind_context`；在锁频 H200 上补 pointwise arithmetic/compare/conversion、SFU chain 与 reduction calibration。Stage 5 不得改变 phase partition、Work attrs、component selection、logical resource declarations 或 key skeleton；若 calibration 暴露这些静态合同错误，必须回退修改 Stage 3/4 并重新过 readiness gate。production phase 始终保持 `timing=None`。

Gate 顺序：先让 GEMM cost complete；随后 pointwise/reduce/SFU components 各自通过 calibration key、composition 和 held-out shape test；再实例化 reduce/conv 的 full-native request 并要求所有 phase cost complete；最后才允许 attention 所有 requested periodic phase cost complete。FFT 没有 request，保持 `model_request=not_requested` 且不生成 `cost_status`。缺任一 component/payload 时相应 numeric lowering 的唯一合法结果是 `cost_status=partial`；readiness 仍可保持 `complete_except_cost`，因为它不消费 calibration payload。

### Stage 6：official API 与 H200 端到端

CPU gate：五类 semantic/work/topology round-trip；五个 ready request 与 FFT not-ready report 重放；GEMM 的 official periodic + full-native call、attention official periodic call与 reduce/conv official full-native call。probe gate 与 numeric gate 使用不同 oracle/type，测试必须证明 probe 结果无法进入 public report。本轮不要求 persistent attention full-native，只有 future upstream-compatible case 才验证 exact native region coverage。

H200 gate：GEMM 先以 `periodic_dag` 输出 K-mainloop II，再以 `full_native` 组合 finite K-loop 与 grid/wave，输出 kernel-duration estimate；persistent attention 以 `periodic_dag` 输出 steady-middle II；reduce 与 conv 以 `full_native` 输出 kernel-duration estimate。全部 fresh compile、无旧 adapter cache。CUPTI 只与 GEMM/reduce/conv 的 full-native kernel-duration 做同口径比较，不反推 phase ground truth；attention 不合成 persistent grid/launch latency。

Acceptance matrix：

| case | Stage 4 | official call | Stage 6 numeric | 容差/样本 |
|---|---|---|---|---|
| GEMM 1024³ | periodic descriptor + full-native root 均 complete | `lower_periodic` + `model_native` | 必须 | 同时报告 K-mainloop II 与 kernel duration；仅后者对 CUPTI ≥100 repeats，报告 median/p10/p90，误差只记录不作结构 gate |
| persistent attention | 14 个显式 homogeneous middle descriptors complete，projected container；full-native unsupported | 对 14 个 ID 分别 `lower_periodic` | components complete 后必须 | 各 DAG II 都报告并要求该 anchor 下相等；只称 KV middle steady II，不含 first/last/repeated finalize、persistent waves 或 grid latency |
| reduce | full-native root + launch/execution template；readiness complete-except-cost | `model_native` | 必须 | deterministic estimate；CUPTI ≥100 repeats，报告 median/p10/p90，误差记录不作结构 gate |
| conv1x1 | trip-count=1 full-native root + launch/execution template；readiness complete-except-cost | `model_native` | 必须 | deterministic estimate；CUPTI ≥100 repeats，报告 median/p10/p90，误差记录不作结构 gate |
| FFT | analysis work opaque、topology partial + diagnostic；model not requested | 不调用 model | 否 | exact diagnostic/status |

### Stage 7：全库复扫、切换与 legacy 删除

扫描 eligible single-kernel entries；发布 coverage；公共 API/CLI 切新路径；删除旧 graph/backend。

切换 gate：public Python/CLI input/result/diagnostic/exit code 等价或显式版本变更；历史 artifact 有 rejection/migration policy；repo reference scan 证明 legacy caller 为零；建立 rollback release point；新路径无 fallback soak；删除后 wheel/fresh-install、CPU、五类 structural 与 H200 numeric subset 通过。

## 12. 模块建议

```text
src/tilesight_for_tilelang/
  semantic_extractor.py
  vnext_schema.py
  lowering/
    request.py
    interpreter.py
    multiplicity.py
    topology.py
    _projection.py
    actors.py
    component_selection.py
    resource_order.py
    dependencies.py
    externs.py
    assembler.py
    readiness.py
    _structural_probe.py
    status.py
    postconditions.py
  tilesight_backend/
    oracle.py
    work_components.py
    calibration_bridge.py
  inventory/
    specialization_manifest.py
    tileops_provider.py
```

## 13. 测试预算与确定性

1. unit：formula、ledger、events、branch、status；
2. component：interpreter/deriver/actor/assembler/oracle 分开；
3. contract：package-private projection/probe allowlist、static timing、official signature、readiness total function、periodic container/native rejection；
4. anchors：五类 structural，四类 readiness，GEMM/attention periodic numeric，reduce/conv full-native numeric；
5. census：manifest reproducibility、unknown conservation；
6. H200 只在 Stage 6 fresh compile/numeric，其他阶段复用 pinned artifacts；
7. 禁止各阶段重复全库扫描；
8. failure-first 覆盖 alias、ordered/unordered multiple writers、read-overwrite、loop-carried in-place、dynamic branch、symbolic extent、extern 与 persistent full-native unsupported。

graph/phase/dependency counts、diagnostic codes/order、manifest digest 必须完全相等；仅 timing 浮点使用明确容差；timestamp/path 在 canonical digest 前移除。

## 14. 维护性与 legacy

Catalog 继续记录 `TileLang surface -> semantic fact -> lowering rule -> TileSight field/event -> tests`。legacy 只作历史对照和迁移清单读取，不为它新增 adapter、codec、fallback 或兼容 interface。新组件不能 import 旧 graph/backend；Stage 7 删除零 caller 实现。

## 15. 已冻结决定与开放问题

已冻结：actor authority、logical resource authority、Work unit/ledger mirror、SSA multi-writer、dependency endpoints、pipeline events/capacity、branch/persistent policy、periodic container、LaunchIR/NativeExecution 字段来源、calibration projection、analysis/readiness/numeric 三层 gate、extern key/mode/status、production `timing=None`、probe artifact 永不发布。

开放：FFT 专用 Work kind、full-native persistent scheduler upstream contract、cache/reuse 的额外 wave context、未来 multi-kernel composition。pointwise/reduce/SFU calibration 已是 Stage 5 必做项，不再是开放问题。开放问题不得 hotfix 已冻结 authority/守恒/incomplete 规则；改变需升版本。

## 16. v0.6 独立审计清单

1. projected periodic container 是否是 pinned official API 下诚实且可执行的最小边界？
2. `NativeExecutionBinding` 与 persistent full-native unsupported 是否匹配 `model_native`？
3. SSA/versioned Buffer 是否绕开 multi-writer rejection并保留 hazard/carry？
4. applied owner 与 representational mirror 是否符合 full-region equality contract？
5. tracked manifest 的五个 factory/digest/status 是否与当前代码和 H200 capture 一致，且 imported module provenance/public routing 是否真实？
6. attention complete 前的 pointwise/reduce/SFU 工作是否有明确 Stage 5 预算与 gate？
7. private projection allowlist 是否与实际数据流一致？
8. actor、logical resource、resource order 与 oracle authority 是否无反馈环？
9. scope×status×artifact 的返回/异常/exit code 是否成为总函数，execution partial 是否与 launch 正交？
10. branch/extern/cutover 规则是否仍可执行且可维护？
11. attention 是否按固定 tile_m/loop_range 分成齐次 work-unit class，并保留 repeated finalize？
12. `SemanticAnalysisReport` 与真正的 lowering scope/status 是否完全分离？
13. `complete_except_cost` 是否严格保证除 calibration payload/Timing 外所有 TileSight 输入均已闭合？
14. `StructuralProbeOracle` 是否只能在 gate 使用，且 sentinel 数值、DAG/native result 无任何 public/cache/serialization 出口？
15. reduce/conv 是否诚实保留 trip-count=1，并用 full-native root 而不是伪造 periodic II？
16. readiness checker 与 numeric checker 是否独立，manifest 三类 expectation 是否不会互相冒充通过？

## 17. 实施批准条件

v0.5 第五轮独立审计曾给出 `DESIGN PASS`。v0.6 新增 readiness 合同并扩大 reduce/conv scope，因此必须完成新一轮独立审计；在取得新的 `DESIGN PASS` 前，不开始受影响的 Stage 2–6 实施。通过 Stage 6/7 后，再将稳定结论合入正式架构文档。

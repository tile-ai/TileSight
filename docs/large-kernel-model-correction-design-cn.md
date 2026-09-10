# 大规模 Kernel 预测偏差的系统修改方案

> 状态：设计草案 v0.2，正在根据独立审阅收口
>
> 基线提交：`62201aad51c7bc5651879e8d7aad7e1d063a7bee`
>
> TileSight：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`
>
> 目标设备：锁频 NVIDIA H200
>
> 精度线：模型主预测相对 CUPTI Activity 中位数的绝对相对误差不超过 10%

## 1. 为什么需要这一轮修改

大规模实验已经证明，当前主要误差不是由一个需要调节的常数造成的。GEMM、MHA 和 GQA
首先在“工作做了多少次”和“哪些工作可以重叠”两处发生了结构性错误：

1. 一个 phase 已经包含完整并行 tile 的工作量，完整执行树又按并行轴重复乘了一次；
2. 软件流水的多个存储槽是互斥选择，当前却把每个选择都当成必然执行；
3. producer、consumer 和跨迭代依赖没有形成 TileSight 可以调度的周期图；
4. 周期 buffer 有多个消费端时，adapter 直接拒绝，而 TileSight 官方接口已经有等价表达方法；
5. 对大型 Add，结构基本正确，但固定使用 `1 CTA/SM` 和单 CTA 的串行完成时间，使官方
   H200 访存能力没有在完整 grid 中得到恰当表达。

因此，本轮不增加按 kernel 名称匹配的修正，也不根据 CUPTI 数字拟合系数。修改对象是所有
kernel 共用的五个合同：轴的执行含义、倍率归属、条件分支、周期依赖和空间并发。

实验事实和数值见
[大规模 Kernel 的 TileSight 预测与 CUPTI 对比结果](validation/large-kernel-cupti-comparison-20260909-cn.md)。

## 2. 本轮目标与非目标

### 2.1 目标

- 每个循环轴只在一个地方贡献执行次数；
- 并行轴进入 phase 工作量，但不再成为串行 `LoopRegion`；
- 串行、周期和 persistent 轴由相应的执行区域消费，不重复进入 phase 工作量；
- 能证明互斥且完整的循环内分支按真实选择次数计算；
- GEMM、MHA 和 GQA 的稳态循环生成通用 TileSight `PeriodicDAG`；
- 多消费端 pipeline buffer 使用 TileSight 官方可表达的多条 credit 约束；
- 普通 source-level kernel 使用明确、可审计的 H200 CTA 驻留策略；
- 所有计算、访存和 cache cost 继续来自固定版本的 TileSight 官方接口；
- 修改后重新执行冻结的 11 个大测例，并使用 10% 线验收。

### 2.2 非目标

- 不读取 generated CUDA、PTX、SASS、cubin 或 nvcc 元数据；
- 不新增本地 GEMM、Attention、访存或 Tensor Core cost model；
- 不把 CUPTI 时间回填到预测路径；
- 不按 `GemmKernel`、`GQAKernel` 等 Python 类名选择规则；
- 不修复 TileOps Unary/Neg kernel 的 builder 生命周期问题；
- 不在本轮解决任意数据相关分支、任意多 producer buffer 或未知外部调用；
- 不承诺从 source IR 精确恢复寄存器限制后的真实 occupancy。

## 3. 修改后的唯一数据流

```text
TileLang Python 参数 + 高层 TIR
  → SemanticProgramTree / ResolvedScheduleGraph
  → BranchPartitionProof
  → ExecutionMultiplicityPlan
  → Source Work + ExecutionRegionPlan
  → TileSight 官方 operation / memory / cache Timing
  → TileSight PeriodicDAG
  → TileSight RegionIR + H200 spatial policy
  → II、first/steady/drain、grid latency
```

其中：

- semantic tree 负责记录源码中发生了什么；
- branch proof 先证明条件域如何分区；
- execution multiplicity plan 再统一决定每个轴和 slice 的执行次数由谁拥有；
- Source Work 负责一次 phase 内的计算量和访存量；
- ExecutionRegionPlan 只负责 phase 之间的时间顺序和重复；
- TileSight 负责把工作量转换为官方 H200 cost，并分析资源竞争、依赖、buffer credit 和 grid wave；
- CUPTI 只负责最终验证，不进入上述任何预测步骤。

## 4. 核心合同一：轴的执行含义与倍率归属

### 4.1 当前问题

当前 `build_execution_region_plan()` 使用“一个 loop 下方是否有多个 phase”判断它是否应成为
`finite_loop`。这个条件没有区分 `T.Parallel` 和 `T.serial`。于是：

```python
for i, j in T.Parallel(128, 128):
    C[i, j] = C_local[i, j]
```

已经在 Work 中形成 16,384 个元素的 store，之后又被两个 `LoopRegion(128)` 重复执行。

### 4.2 唯一的数据结构

不新增一份与现有 `MultiplicityLedger` 并列的 axis plan。将 `MultiplicityLedger` 升级为唯一的
`ExecutionMultiplicityPlan`，保留现有 axis + slice 表达，并补充执行含义：

```python
@dataclass(frozen=True)
class ExecutionMultiplicityEntry:
    entry_id: str
    axis_id: str
    slice_spec: FrozenJsonMap
    axis_kind: str
    extent: int | str
    role: Literal[
        "grid_mapping",
        "thread_mapping",
        "phase_spatial_work",
        "finite_repetition",
        "periodic_repetition",
        "persistent_assignment",
        "predicate_enumeration",
    ]
    multiplier_owner: Literal[
        "grid",
        "non_work_mapping",
        "work",
        "finite_region",
        "periodic_dag",
        "persistent_composer",
        "none",
    ]
    affected_phase_ids: tuple[str, ...]
    branch_partition_proof_ids: tuple[str, ...]
    representational_mirrors: tuple[MultiplicityMirror, ...]
    evidence_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class ExecutionMultiplicityPlan:
    schema_version: str
    entries: tuple[ExecutionMultiplicityEntry, ...]
    branch_partition_digest: str
    semantic_digest: str
```

它不是第二棵语义树，而是原 `MultiplicityLedger` 的正式升级。`WorkDomainOwnership`、
`finite_region_axis_ids`、`periodic_axis_ids` 和报告中的 axis view 都只引用 entry ID，不再复制
axis、extent 或 owner。兼容编码如需保留旧 `MultiplicityLedger` 字段，只能是从该 plan 机械生成的
只读 serialization view，并且 digest 必须绑定 canonical plan。

因果顺序固定为：

```text
semantic axes / controls / resolved phases
  → BranchPartitionProof
  → ExecutionMultiplicityPlan
  → WorkDomainOwnership + ExecutionRegionPlan views
```

selector 证明不能在倍率 owner 之后补做。

### 4.3 分类规则

规则按以下优先级执行；命中前一项后不再继续，不按 kernel 类型决定：

| Semantic 事实 | role | 执行次数由谁拥有 |
|---|---|---|
| `blockIdx.*` | `grid_mapping` | grid |
| `threadIdx.*` | `thread_mapping` | 不作为额外工作量 |
| 被正式 periodic annotation 选中的 pipelined/serial 轴 | `periodic_repetition` | PeriodicDAG/PeriodicAxisIR |
| persistent work-assignment 轴 | `persistent_assignment` | persistent composer |
| 已由 `BranchPartitionProof` 证明只用于枚举互斥谓词的轴 | `predicate_enumeration` | 不直接乘工作量 |
| `parallel`、`vectorized` | `phase_spatial_work` | Work |
| `serial`、`unrolled`，满足 phase-local 判据 | `phase_spatial_work` | Work |
| 其余 `serial`、`unrolled` | `finite_repetition` | RegionIR |

表中的“spatial”表示它属于一次 phase 的完整工作域，并不表示硬件线程一定并行执行。
TileSight cost 看到的是该 phase 的总计算量或总访存量；phase 之外不能再乘一次。

`phase-local` 的冻结判据是：该 loop 之下所有 cost-bearing operation 恰好属于同一个 resolved phase，
且 loop 内没有 materialization boundary、同步、异步传输完成点、actor 切换或独立 carry。否则它是
region repetition。这样“单 operation”与“跨 phase”不会同时命中。

不能仅凭 `unrolled` 这个编译提示决定倍率归属。只有通过第 5 节证明为选择器枚举后，才可以令其
不贡献倍率。

### 4.4 必须成立的后置条件

1. 每个 semantic axis + slice 恰好有一个 canonical multiplicity entry；
2. `multiplier_owner` 恰好一个，不允许 Work 与 RegionIR 同时拥有；
3. `phase_spatial_work` 不能生成 `LoopRegion`；
4. `finite_repetition` 和 `periodic_repetition` 必须从对应 phase Work 中移除；
5. RegionIR、PeriodicDAG、grid 和 Work 的倍率镜像必须只引用同一份 plan 的 entry ID；
6. 对每个 phase 都能列出其 Work 已吸收的轴和外部仍会重复它的轴；
7. 手工台账和模型聚合工作量必须一致：GEMM 为 `2MNK`，Add 为实际读写字节数。

## 5. 核心合同二：条件分支不是默认串行相加

### 5.1 四类分支

先从现有 `ControlFact` 生成冻结的证明对象，再生成倍率计划：

```python
@dataclass(frozen=True)
class BranchAlternativeProof:
    alternative_region_id: str
    predicate_expr_id: str
    normalized_body_digest: str
    selected_iteration_count: int | None
    renamed_candidate_axis_ids: tuple[str, ...]
    renamed_slot_family_buffer_ids: tuple[str, ...]
    exact_cover_operation_ids: tuple[str, ...]
    exact_cover_access_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class SelectorCandidateCount:
    occurrence_id: str
    selector_binding: FrozenJsonMap
    selected_iteration_count: int
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class ParameterizedSelectorProof:
    source_template_region_id: str
    candidate_axis_id: str
    candidate_domain_start: int
    candidate_domain_extent: int
    selector_expr_id: str
    normalized_template_digest: str
    slot_family_buffer_ids: tuple[str, ...]
    source_template_operation_ids: tuple[str, ...]
    source_template_access_ids: tuple[str, ...]
    candidate_counts: tuple[SelectorCandidateCount, ...]
    total_selected_iteration_count: int
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class BranchPartitionProof:
    proof_id: str
    control_fact_id: str
    kind: Literal[
        "launch_scenario",
        "iteration_partition",
        "spatial_predicate",
        "runtime_data_predicate",
    ]
    selector_axis_ids: tuple[str, ...]
    enumeration_axis_ids: tuple[str, ...]
    alternatives: tuple[BranchAlternativeProof, ...]
    parameterized_selector: ParameterizedSelectorProof | None
    mutually_exclusive: bool
    exhaustive: bool
    total_iteration_count: int | None
    covered_iteration_count: int | None
    status: Literal["proved", "unsupported"]
    rejection_code: str | None
    evidence_ids: tuple[str, ...]
```

这里冻结两种互斥编码：真实存在多个 source branch 时使用 `alternatives`；源码只有一个参数化
`if stage == candidate: body(candidate)` 时使用 `parameterized_selector`，此时 `alternatives=()`。
不能把同一个 source region、operation 或 access 复制成 S 个伪 source branch。

`source_template_operation_ids` 和 `source_template_access_ids` 对原 semantic body 做一次且仅一次的
source-template exact cover；`candidate_counts` 描述动态选择 occurrence。每个 `occurrence_id` 由
`(source_template_region_id, selector_binding)` 确定，拥有选择次数，但不重新拥有 semantic
operation/access identity。因此 source ownership 与动态执行次数是两本互相可复算、但不会重复计数的
账。

四种 `kind` 的含义是：

1. `launch_scenario`：条件在整个 launch 中不变，true/false 分别形成完整场景；
2. `iteration_partition`：条件随一个有限或周期轴变化，但每次迭代只选择一个分支；
3. `spatial_predicate`：条件随 tile element、lane 或 thread 变化，工作量由谓词域计算；
4. `runtime_data_predicate`：条件依赖运行时内存数据，静态不能确定，保留明确的范围或报告不支持。

结构等价只允许 alpha-renaming 以下对象：候选枚举轴，以及已被 semantic buffer shape、scope、
slot count 和 producer/consumer access 证明属于同一个 slot family 的 buffer/slot index。其余内容
必须一致，包括 operation kind、access kind、transport、dtype、shape、actor、dependency、carry、
resource 和 completion semantics。

只要 alternative 含 opaque/effect call、runtime-data predicate、不同访存 footprint、不同 transport、
不同同步/依赖或无法归一化的表达式，就不能得到 `proved` 的结构等价结论。

### 5.2 GEMM 三槽 selector 的通用处理

目标形式是：

```python
stage = iteration % stage_count
for candidate in range(stage_count):
    if stage == candidate:
        body(candidate)
```

受限表达式解释器生成一个 `ParameterizedSelectorProof` 并证明：

- `candidate` 的取值域为 `[0, stage_count)`；
- 每个 iteration 恰好命中一个 candidate；
- 所有 candidate 的 body 除 buffer slot 下标外，operation、Work 和依赖结构同构；
- slot 下标只影响 staged storage identity，不改变一次迭代的工作量。

证明成立后，`candidate` 轴标记为 `predicate_enumeration`，多个分支折叠成一个可调度模板，原始
分支及同构证明仍保存在审计记录中。于是 K 循环执行 `k_iters` 次，而不是
`k_iters × stage_count` 次。

若总迭代数为 `Q`、slot 数为 `S`、候选值为 `c`，该 candidate occurrence 的精确选择次数为：

```text
count(c) = 0                              if c >= Q
count(c) = 1 + floor((Q - 1 - c) / S)    otherwise
```

必须把每个 `c` 冻结为 `selector_binding={candidate_axis_id: c}`，并验证
`sum(count(c), c=0..S-1) == Q`，因此 `Q % S != 0` 的 remainder 也不会丢失。

若分支不等价但能精确算出各自选择次数，则生成多个 `ExecutionSegment`；若互斥、完整覆盖或
选择次数任一项无法证明，返回 typed diagnostic，不允许继续把全部分支静默相加。

### 5.3 后置条件

- 每个 executable branch 必须落入上述四类之一；
- 被折叠的 alternative 必须有互斥、完整覆盖和结构等价三项证明；
- 被折叠前后的语义 operation 必须一一列入 accounting disposition；
- alternatives 的 operation/access exact cover 必须无重无漏，且选择次数之和等于原始迭代数；
- parameterized selector 的 source-template operation/access 必须各自只被拥有一次；每个 candidate
  occurrence 必须具有唯一 binding 和 occurrence ID，所有 selected count 之和等于原始迭代数；
- proof 经稳定 JSON 编解码后，仅凭 proof 和 source template workload 就能复算每个 candidate 的
  count、remainder、总 workload 和相同 digest；
- stage slot 数只能成为 buffer capacity，不能再成为 workload multiplier；
- GEMM 三槽测例中，每 CTA 的 WGMMA 次数必须等于 `K / block_k`。

## 6. 核心合同三：从真实依赖生成周期 DAG

### 6.1 phase 与依赖来源

周期图仍然使用通用 `ResolvedScheduleGraph`，不识别“这是 GEMM”或“这是 Attention”。

这里的“不识别”是严格边界：adapter 不建立 kernel-level 的 GEMM/Attention/family 标签，也不允许
用这类标签选择 actor、依赖、周期区间、驻留或流水规则。语义树可以保留单个 primitive 的 tensor
contraction workload，因为 TileSight 需要据此计算 tensor work；但这不把包含该 primitive 的 kernel
归类为 GEMM。执行结构只允许由通用事实证明，例如 thread-domain 分区、跨分区的 shared/tensor-memory
生产—消费流、状态 carry、同步和周期 selector。满足这些证据时，得到的是
`warp_specialized_partition`，而不是 `gemm_actor` 或 `attention_actor`。

- phase：periodic region 内的 resolved phase；
- 同迭代依赖：read-after-write、barrier、token 和必要的 actor 内 program order；
- 跨迭代依赖：carry 的 `iteration_distance`；
- 资源：TileSight 官方 Timing 中的 tensor、CUDA、SFU、DDR、L2、SMEM 等；
- 资源顺序：只在 TIR/semantic schedule 明确要求时固定，否则交给 TileSight 搜索；
- stage 数：pipeline annotation；
- first、steady、drain：由 TileSight `PeriodicAxisIR` 和 finite witness 计算。

源码的词法先后不自动等于跨 actor 的串行依赖。producer 与 consumer 之间只保留数据、barrier、
token、carry 或明确固定 resource order 所证明的边；同一 actor 内才保留必要的 program order。

每条提交边必须携带以下来源记录：

```python
@dataclass(frozen=True)
class SchedulingEdgeEvidence:
    edge_id: str
    source_phase_id: str
    target_phase_id: str
    dependency_kind: str
    source_actor_id: str
    target_actor_id: str
    ordering_source: Literal[
        "typed_data_hazard",
        "barrier",
        "token_data_ready",
        "loop_carry",
        "same_actor_program_order",
        "fixed_resource_order",
    ]
    iteration_distance: int
    event_kinds: tuple[str, str]
    evidence_ids: tuple[str, ...]
```

当前 `dependency_projector.py` 在 access owner 不唯一时会退回 action lexical order。本轮必须修改
这一行为：只有 source/target 已证明属于同一 actor，才允许使用有 semantic-region 证据的
`same_actor_program_order`；跨 actor 或 actor owner 不唯一时只能使用 typed RAW/WAR/WAW、barrier、
token、carry 等证据，否则产生 `CROSS_ACTOR_DEPENDENCY_UNRESOLVED`，不能使用 action index 决定方向。
`lowering/topology.py` 中生成或重写的边同样必须保留该 provenance。

### 6.2 多消费端 pipeline buffer

TileSight 的一个 `TokenBuffer` 只有一个 acquire 和一个 release，但官方 frontend 对一个 handoff
有多个 release 的做法，是生成多条共享 acquire、capacity 的 token credit 约束。adapter 对 credit
子集采用相同表达：

```text
buffer B: producer P; consumers C1, C2; capacity S

token B/consumer0: acquire=P, release=C1, capacity=S
token B/consumer1: acquire=P, release=C2, capacity=S
```

在以下冻结事件语义下，这等价于 buffer slot 只有在所有 consumer 都完成后才能复用：

```text
acquire event       = producer.start
acquire_offset      = 0
release event       = consumer.done
release_offset      = consumer Timing.latency（TileSight 中用 None 表示 completion）
minimum_residence   = 0，除非 semantic facts 明确给出更严格值
```

这只是与官方 handoff lowering 的 credit 部分等价，不等于完整 handoff lowering。每个 consumer 的
data-ready dependency 必须由 resolved dependency 单独提交并 exact-cover；token 不能替代数据依赖。
每条 token 和 data-ready edge 都引用同一个 semantic buffer 及各自 producer-consumer 证据。

首轮只接受一个已证明的 acquire producer。多个 producer 若不能从 buffer access 和 barrier 中
证明唯一 acquire frontier，则明确报告 `PERIODIC_BUFFER_ACQUIRE_FRONTIER_UNRESOLVED`。

### 6.3 周期图完整性 Gate

- annotation 中的每个 phase 恰好进入一次 DAG；
- 所有 periodic dependency、carry 和 buffer lifetime 都有唯一 disposition；
- 多消费端不再导致 `unsupported`；
- 每个 consumer 同时具有一条 data-ready edge 和一条 credit release 约束；
- acquire/release event kind、offset 和 minimum residence 与冻结合同一致；
- 无事实支持的跨 actor source-order edge 数量为零；
- `cross_actor + lexical_fallback` 的边数量必须为零；
- token capacity 与 `num_stages` 或显式 buffer capacity 一致；
- TileSight 搜索返回 finite positive best/worst II；
- 正式主预测要求 `search_complete=true`；若搜索预算不足，只报告 `SEARCH_INCOMPLETE`。

## 7. 核心合同四：Phase Timing 仍完全来自 TileSight

本轮不改变现有 cost 所有权：

```text
Source Work
  → TileSight operation cost
  → TileSight memory/cache cost
  → 同一 phase 的官方 OpGroup/Timing
  → PeriodicDAG / RegionIR
```

规则如下：

- arithmetic、MMA、SFU、reduction 的资源时间来自 TileSight architecture capability；
- TMA、普通 global access、L2、SMEM 的流量和资源时间来自 TileSight memory/cache API；
- 同一个资源在一个 phase 中只能有一个 owner；
- 一次 semantic operation 的普通 load、compute、store facets 默认属于同一个 phase；只有显式
  materialization、异步传输、同步或 actor 切换才拆 phase；
- phase 内不同资源的组合使用 TileSight 官方 `OpGroup`；
- phase 间是否重叠由 PeriodicDAG 决定，不能在 cost 层重复处理；
- 完整 grid 的 wave/tail 由 TileSight native executor 决定。

修改不得改变任何官方吞吐或带宽数值。每个提交给 TileSight 的 Timing 必须继续输出 operation
cost digest、memory cost digest、cache evidence、资源 service time 和 completion semantics。

## 8. 核心合同五：source-only 的 CTA 驻留策略

### 8.1 为什么不能继续固定为 1

当前 static source 路径在多个入口中写死 `resident_ctas_per_sm=1`。对于没有 shared-memory
压力、256 threads/CTA 的大型 Add，这会把单 CTA 的完成时间直接扩展到 grid，无法表达多个 CTA
共同填满官方 DDR 服务能力。

### 8.2 可得到的信息和得不到的信息

Python/TIR 可以提供：

- threads/CTA；
- TIR 中显式分配的 shared/dynamic-shared buffer 及其大小；
- cluster 和 grid；
- persistent、warp specialization 等显式 schedule 信息。

source-only 路径不能可靠提供 lowering 后的寄存器数和编译器最终 shared-memory reuse。因此本轮
定义的是“按源码可证明资源得到的可实现上界”，不是精确物理 occupancy。

### 8.3 正式策略

所有 kernel 调用同一个纯事实函数：

```python
derive_source_residency(
    semantic_launch,
    warp_specialized_partitions,
    semantic_allocations,
    semantic_lifetimes,
    h200_execution_limits,
) -> SourceResidencyPlan
```

这个函数没有 operation kind、kernel family、Python 类名或文件路径参数。Add、GEMM 和 Attention
只是输入事实不同，不是走不同规则。

执行限制由版本化 capability 提供：

```python
@dataclass(frozen=True)
class SourceArchitectureLimits:
    schema_version: str
    architecture: str
    max_threads_per_sm: int
    max_threads_per_cta: int
    max_resident_ctas_per_sm: int
    configurable_smem_bytes_per_sm: int
    cluster_limits: FrozenJsonMap
    field_sources: FrozenJsonMap
```

H200 首个冻结实例使用 `max_threads_per_sm=2048`、`max_threads_per_cta=1024`、
固定 TileSight revision 的 `Arch.max_blocks_per_sm=24` 和 `H200_SXM` 已公开的 `228 * 1024`
configurable shared-memory capacity。来源优先级冻结为：TileSight `Arch` 已公开字段优先；只有缺失字段
才使用 adapter 的版本化 target capability。两者若对同一字段同时给值且不一致，返回
`ARCHITECTURE_LIMIT_CONFLICT`，报告双方数值和 source digest，不静默任选其一。thread limits 由
adapter target capability 补充；block 与 shared-memory limits 直接消费 TileSight。它们都是设备执行
限制，不是 workload cost 或实测拟合参数。

新增 `SourceResidencyPlan`：

```python
@dataclass(frozen=True)
class SourceResidencyPlan:
    schema_version: str
    status: Literal["complete", "unsupported"]
    reason_code: str | None
    architecture_limits_digest: str
    lower_ctas_per_sm: int | None
    upper_ctas_per_sm: int | None
    selected_ctas_per_sm: int | None
    selection_policy: Literal["source_resource_upper_bound"] | None
    physical_threads_per_cta: int | None
    declared_shared_bytes_per_cta: int | None
    thread_limit_ctas_per_sm: int | None
    smem_limit_ctas_per_sm: int | None
    block_limit_ctas_per_sm: int
    limiting_source_facts: tuple[str, ...]
    unknown_limits: tuple[str, ...]
    evidence_ids: tuple[str, ...]
```

上界只由 H200 明确限制、semantic threads 和可证明的 shared-memory footprint 计算。首轮公式为：

```text
thread_limit = floor(H200.max_threads_per_sm / physical_threads_per_cta)
smem_limit   = floor(H200.configurable_smem_capacity / declared_peak_live_smem)
block_limit  = H200.max_resident_ctas_per_sm

source_residency_upper = min(thread_limit, smem_limit, block_limit)
```

当 `declared_peak_live_smem == 0` 时，shared memory 不构成限制，`smem_limit_ctas_per_sm=None`，
求最小值时忽略它；不能发生除零，也不能把零解释成未知。若 threads 超过
`max_threads_per_cta`、thread domain 无法证明、shared shape/dtype/lifetime 无法具体化，或 cluster
约束无法解释，则返回 `status="unsupported"` 和稳定 `reason_code`，不得猜一个 residency 后继续生成
正式主预测。`physical_threads_per_cta <= 0` 或任何已知限制使 `source_residency_upper < 1` 时同样
typed unsupported；绝不能把 0 传入要求 positive residency 的 TileSight API。

`physical_threads_per_cta` 对所有 kernel 使用同一规则：若 TIR 只有一个完整 launch thread domain，
使用它；若存在多个显式 actor/thread domain，计算同一 CTA 内这些 domain 的集合并集。角色名称
`producer`、`consumer` 不影响公式。如果 domain 不能证明互斥或完整，residency 计划不得猜测线程数。

`declared_peak_live_smem` 不是把所有 shared buffer 盲目相加，而是按 semantic allocation region 和
lifetime 计算任一执行点同时存活的最大值；staged buffer 的 slot 维度只计算一次。shape、dtype 或
lifetime 无法具体化时，不得声称已得到 shared-memory 限制。

寄存器未知必须写入 `unknown_limits`。它意味着结果不是编译后 occupancy，但不改变由已知限制得到
的 source-level upper bound。正式默认值遵守 TileSight“可实现性能上界”的定位，选择这个 upper
bound，并向 TileSight 使用 `multi_cta_policy="resource_bound"`。1 CTA/SM 只保留为诊断对照，
不参与正式主预测选择，也不把二者组成的区间伪装成统计置信区间。

H200 的线程、block 和 shared-memory capacity 属于 architecture execution limits，不是新增的
workload latency/cost model；数值必须集中在版本化的 H200 capability 中。shared-memory capacity
优先复用 TileSight `H200_SXM` 已公开的属性，TileSight 未公开的执行限制由 adapter 明确标注来源。

该策略必须在运行 CUPTI 之前由 source facts 决定，不能根据哪个值更接近实测而选择。任何 kernel
的 semantic schedule 如果明确声明更严格的 CTA 上限，都可以作为额外限制；同一个事实必须得到
同一个处理。不能从 kernel 名称、operation 类型或历史 CUPTI 数字推断。

### 8.4 驻留策略 Gate

- 每个 kernel 的 selected residency 都必须只由统一事实函数算出，不再固定为 1；
- 所有 kernel 的限制因素和未知寄存器限制必须出现在报告中；
- 所有 native executor 调用从同一个 `SourceResidencyPlan` 取得参数；
- 不得在 `native.py` 的不同分支内散落 residency 常数；
- selected policy 与 TileSight `NativeModelOptions`、最终报告完全一致。
- `KernelIR.launch.residency`、`NativeModelOptions.resident_ctas_per_sm` 和报告中的 selected
  value 必须来自同一 plan 且逐值相等；不允许任何下游重新计算；
- 零 shared-memory 输入必须得到不受 shared memory 限制的完整计划；
- TileSight 与 adapter 对同一 architecture limit 冲突时必须得到 `ARCHITECTURE_LIMIT_CONFLICT`；
- `physical_threads_per_cta <= 0` 或 upper bound 小于 1 时必须 typed unsupported；
- symbolic shape、无法证明的 actor union 或不完整 lifetime 必须返回 typed unsupported；
- peak-live shared 测试必须覆盖：嵌套重叠 allocation 求和、顺序不重叠 allocation 取最大值、staged
  slot 维度只计一次、零 shared-memory、symbolic shape/lifetime 不完整；
- 两份仅 kernel 名、文件路径或 operation 标签不同，其他 semantic facts 完全相同的输入，必须得到
  相同 residency plan；
- 只改变 threads、shared allocation/lifetime 或 cluster 的变形测试，必须按同一公式改变结果。

## 9. 结构化可解释性

每个冻结 case 必须额外输出以下记录：

```text
Axis decisions
  轴类型、extent、倍率 owner、影响的 phases、证据

Branch decisions
  条件、依赖轴、分支类型、互斥/覆盖/等价证明、选择次数

Periodic assembly
  phases、dependencies、carries、token constraints、resource orders

Phase timing
  Work、官方 cost callable、resources、latency、cache evidence

Spatial execution
  grid、threads、shared footprint、residency range、selected policy、waves/tail

Final result
  first、steady、drain、II、kernel body、best/worst order、所有 assumptions
```

这些内容来自实际提交对象，不从日志反向拼接。JSON 编解码后重新构造的摘要必须得到相同 digest。

## 10. 实施阶段与 Gate

### Stage 0：冻结设计输入与回归基线

工作：

- 保留当前 11 个 case 的模型、CUPTI、正确性和环境证据；
- 冻结当前 source DAG、Work、ExecutionRegionPlan、PeriodicProjection 和 NativeProjection 摘要；
- 为三个 confirmed 结构错误建立最小回归 fixture。
- 冻结不应受改动影响的 finite serial、unrolled、reduction、convolution、persistent 和 static
  pointwise 代表 fixture；
- 冻结 TileOps 全仓基线：191 个 kernel identity、172 个可捕获 source/TIR、137 个可输出 latency；
  同时保存各状态、semantic digest、work totals、region/phase counts 和 diagnostic code。

Gate：

- 生产代码仍为 `62201aad...`；
- 实验结果能由现有 manifest 重算；
- fixture 能在修改前稳定复现 parallel 多乘、stage selector 多乘和多 endpoint 拒绝。

### Stage 1：条件分区证明

实施记录（2026-09-09）：对 9 个大输入的阶段性验证见
[工作量与周期 DAG 验证](validation/large-kernel-structure-verification-20260909-cn.md)。
该验证还补充了通用整数范围证明：从 `For.min` 保存 `axis_min`，Work 与 DAG 共同排除
可证明不执行的整 tile/边界 alternative。未知范围保持未知。
目前大输入的工作量与图组装检查通过，但尚未通过后文要求的完整资源顺序搜索；不将其标成
Stage 1–3 全部验收完成。

工作：实现 typed `BranchPartitionProof`，先证明 selector/branch 的互斥、完整覆盖、选择次数与受限
alpha-renaming；此阶段不决定倍率 owner。

Gate：

- 所有现有 semantic/work 合同测试通过；
- 三槽 GEMM selector 得到一个 parameterized template proof；source body 只拥有一次 semantic
  operation/access，candidate count 之和等于真实 K 迭代数；
- 删除一个分支、改变谓词、改变访存 footprint/actor/dependency 或加入 opaque call 的反例必须拒绝；
- `Q % S != 0` 的 remainder 精确计数；
- 所有 executable branch 均得到 proved 或 typed unsupported disposition。

### Stage 2：唯一倍率归属与 Work/Region 投影

工作：把现有 `MultiplicityLedger` 升级为唯一 `ExecutionMultiplicityPlan`；Source Work、
`WorkDomainOwnership` 与 `ExecutionRegionPlan` 只能引用其 entry ID。

Gate：

- 每个 axis + slice 恰好一个 owner；
- GEMM epilogue 的两个 128 轴只进入 Work，不生成两个 `LoopRegion(128)`；
- MHA/GQA 的 64×64 tile 轴不再成为串行倍率；
- 每 CTA WGMMA/TMA 次数与 semantic loop 和 access 关系一致；
- GEMM、Attention、Add 的独立工作量台账与投影结果完全相等；
- 不出现按 kernel 名称判断；TileOps 静态全仓扫描不新增 semantic/work 不完整项。

### Stage 3：周期 DAG 与多消费端 credit

工作：修改 `dependency_projector.py` 和 `lowering/topology.py` 的依赖来源合同，按 TileSight 官方
handoff 的 credit 子集拆分多 release token，生成并搜索 GEMM、MHA、GQA 的周期 DAG。

Gate：

- GEMM、MHA、GQA 的 `periodic_projection.status=complete`；
- 不再出现 `pipeline buffer ... has multiple periodic endpoints`；
- 每个 DAG 的 phase/dependency/carry/token/resource-order exact cover 通过；
- best/worst II finite positive，正式 case 搜索完整；
- 每条 edge 都有 `SchedulingEdgeEvidence`；跨 actor lexical fallback 数量为零；
- 每个 consumer 的 data-ready dependency 与 credit release 分别 exact-cover；
- RegionIR 报告 first、steady 和 drain，并使用真实 periodic axis；
- 现有 GEMM/Attention DAG 合同测试和 TileSight capability 测试通过。

### Stage 4：统一 source residency 与完整 grid 组合

工作：实现唯一的 `derive_source_residency()` 和 `SourceResidencyPlan`，删除
static/persistent/scenario 路径中分散的硬编码 `resident_ctas_per_sm=1`，统一向 TileSight native
executor 传参。

Gate：

- Add、GEMM、Attention 作为不同事实形状的代表，均通过同一个入口输出 residency range、selected
  value 和未知限制；
- 多 CTA 使用 TileSight 官方 `resource_bound`，不新增本地 latency；
- selected source upper-bound 主场景与 1 CTA 诊断场景均可复算，正式结果只取前者；
- grid、wave、tail 与输入 launch 完全一致；
- convolution、reduction 和现有 persistent 测例不得退化。
- peak-live shared 的五类边界测试全部通过；unsupported 输入不能产生正式 latency；
- launch、TileSight options 和报告中的 selected residency 逐值一致。

### Stage 5：CPU、打包和全仓回归

Gate：

- 完整测试集通过；
- wheel 构建并在隔离环境安装；
- TileOps 全仓 semantic/work/topology/cost-readiness 扫描完成；
- 191/172/137 基线及全部非目标 fixture 做 before/after 对比：未受影响项的 semantic digest、work
  totals 和状态必须相等；预期变化项必须在 manifest 中逐项审计，不能只比较总数；
- 旧路径没有被重新自动选择；
- 无 generated CUDA/PTX/SASS/cubin 读取；
- 每个正式结果只使用固定 TileSight revision 的官方 cost callable。
- 静态边界检查确认：生产 `src/` 不导入 CUPTI 结果、实验 manifest 或文档；不存在 kernel 名称/类名
  路由；不存在本地修改 TileSight capability 的数值修正。

所有 periodic 搜索统一冻结并记录以下官方 `SearchConfig`：

```text
strategy="auto"
max_exact_orderings=50_000
beam_width=64
max_orders_per_resource=120
binary_search_steps=70
fixed_order_solver="auto"
```

报告必须保存完整 config 和 digest。搜索超过预算时返回 `SEARCH_INCOMPLETE`，不得强行选择固定
source order、不得把当前 best 当成正式主预测，也不得因 CUPTI 更接近某个 order 而选用它。

### Stage 6：锁频 H200 复测

使用与本轮相同的方法：fresh compile、CUPTI Activity、三个独立 session、每组 20 次、非重叠
输入地址，并重新验证正确性、kernel identity、clock 和 launch signature。

Gate：

- 重新采集 GEMM 8192³、GEMM 16384³、矩形 GEMM、MHA/GQA S=8192/16384、Add
  2²⁶/2²⁷；
- Neg 只有在 TileOps correctness 独立修复后才进入精度集合；
- 每个进入正式集合的 case 均 `search_complete=true`；
- 主预测绝对相对误差不超过 10%；
- 即使误差低于 10%，也逐项核对工作量和倍率，排除错误相互抵消。

若结构合同全部通过而某个 case 仍超过 10%，必须区分：

1. 官方 TileSight cost/capability 不足；
2. source-only 无法决定的 residency/寄存器限制；
3. adapter 仍有错误。

前两类不得通过本地拟合修正。应形成最小 TileSight 上游复现或明确的 source-only 适用域；在问题
解决前 Stage 6 不宣称通过。

### Stage 7：独立实现审计

独立 session 检查：

- 是否出现 kernel-family/name 特例；
- 倍率是否唯一；
- branch proof 是否充分；
- TileSight DAG 与 semantic dependency 是否一致；
- residency 是否在 CUPTI 之前决定；
- cost 是否全部来自官方 TileSight；
- 10% 结论是否可由原始数据复算；
- 旧路径和 fallback 是否仍可能被正式入口调用。

审计未通过前不提交最终完成状态。

## 11. 预期代码边界

| 文件/模块 | 允许的职责变化 |
|---|---|
| `source_work.py` | 消费统一 axis plan，不再自行决定倍率 owner |
| `source_regions.py` | 从 canonical multiplicity plan 构造无重复的 RegionIR 结构输入 |
| 新建窄模块 `branch_partition.py` | 生成 typed branch proof，不拥有 workload multiplier |
| 新建窄模块 `execution_multiplicity.py` | 升级并唯一拥有原 MultiplicityLedger 的倍率决定 |
| `schedule_resolver.py` | 只补充通用 phase/actor/dependency 事实，不识别 kernel family |
| `dependency_projector.py` | 生成有 provenance 的依赖边，禁止跨 actor lexical fallback |
| `lowering/topology.py` | 保持和校验依赖 provenance，不静默创造跨 actor 顺序 |
| `backends/tilesight_h200/periodic.py` | 多 release token、真实 DAG exact cover 与官方搜索 |
| `backends/tilesight_h200/native.py` | 消费执行计划、统一 residency、调用官方 RegionIR/native executor |
| 新建窄模块 `source_residency.py` | 唯一计算版本化 H200 source residency，不拥有 latency |
| `vnext_schema.py` | 冻结公共可审计数据合同 |
| tests | 合同反例、代表 kernel、全仓和 H200 gate |

不允许把修正放入 report renderer、CLI、case manifest 或某个 kernel 的参数 binder 中。

## 12. 旧行为退出清单

实施完成后，下列行为不得继续参与正式路由：

- “loop 下有多个 phase 就是 finite serial loop”的判断；
- 对无法解释的 conditional 直接把所有 child 顺序相加；
- 多 consumer pipeline buffer 直接 `unsupported`；
- 不同 native 分支各自硬编码 `resident_ctas_per_sm=1`；
- periodic 失败后仍返回一个没有清楚标注的固定 source-order 主预测；
- 通过修改官方 H200 capacity 或添加 CUPTI correction factor 缩小误差。

历史实验和旧输出可以保留用于审计，但不能被普通用户入口自动选择。

## 13. 开放问题

这些问题先记录，不阻塞 Stage 1–3；只有实际 gate 触发时才继续扩展：

1. 多 producer pipeline buffer 如何证明唯一 acquire frontier；
2. 不同 workload 的 modulo/分段 selector 如何有限展开而不导致图膨胀；
3. Tensor Core 官方整机能力与单 consumer warpgroup 实际可达吞吐的差异应由 TileSight 哪一层表达；
4. 16384³ 长时间运行时如何稳定维持 1500 MHz；
5. 任意 runtime-data predicate 的期望 cost 是否需要用户提供分布。

## 14. 设计验收问题

独立审阅必须明确回答：

1. `ExecutionMultiplicityPlan` 是否足以防止所有已知 parallel/serial 多乘，而不引入第二套事实来源？
2. stage selector 的证明是否通用、受限且不会把不等价分支折叠？
3. 多 release token 是否只在 credit 子集上与 TileSight 官方 handoff lowering 同义，并单独 exact-cover
   data-ready dependencies？
4. producer/consumer 的依赖和资源顺序是否有任何来自词法顺序的无依据限制？
5. source residency 的 selected policy 是否符合 TileSight“可实现上界”的定位，且没有使用 CUPTI 选值？
6. Stage 1–6 的 gate 是否能阻止为了达到 10% 而引入局部补丁或隐式拟合？
7. 修改是否仍保证 GEMM、Attention、elementwise、reduction、convolution 和 persistent 路径可用？

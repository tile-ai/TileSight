# 架构 vNext 提案：完整 Fact IR 与 Region Graph 重构

状态：`phase-3-complete / B6-H200-regression-pass / phase-4-next`

提案版本：`v0.36`。本版在 `v0.3` 的三层分离基础上，继续纳入 Phase 0 独立实现审计要求：冻结四项后置条件、
calibration projector 防护、order policy 迁移规则、conditional branch schema、typed expression class、
physical vocabulary、typed derived payload、compiled-constraint witness 和 candidate→accepted binding 守恒。完整设计审计记录见
[`architecture-vnext-audit-response-cn.md`](architecture-vnext-audit-response-cn.md)。

`v0.21` 是 Phase 1 由真实 FFT TIR 触发的最小 schema amendment：finite loop 允许静态 `trip_count=0`，以保留
zero-trip 顶层/native region；负数仍非法，且 multiplicity analyzer 不把 zero-trip region 声明为正工作量。这一修订不改变
三层依赖方向，也不引入特殊 FFT family 字段。

`v0.22` 由真实 persistent Attention TIR 触发：semantic buffer scope 增加 `barrier`，用于保存
`T.alloc_barrier`/`shared.barrier` 的源码事实；它与 Phase 2 的 physical barrier execution group 分层，不允许 semantic
scope 反向证明 lowering 后的参与线程或实现拓扑。

`v0.23` 为 semantic binding axis 增加 open-string `binding_tag`，保留 `blockIdx.x/threadIdx.x` 等 TIR 显式
identity；该 tag 供 region、launch 和兼容投影使用，但不替代 Phase 2 的 physical thread-group binding。

`v0.24` 将 TIRX `local.var` 表示为 semantic `scalar_state` buffer scope，并允许由同一 loop 内的 typed
read/write access 形成 state-carry fact；禁止按变量名识别控制状态。

`v0.25` 为 `ControlFact` 增加 open-string primitive identity，使稳定 control kind 与可扩展 backend/component
identity 分离；具体 barrier/wait/fence 不能靠 source text 或 whole-kernel family 恢复。

`v0.26` 为 `BufferAccessFact` 增加 observed `region_shape` 和 `enclosing_axis_ids`，使 staged slice footprint
可由 semantic TIR/TLOpBuilder 精确保存，而不由 legacy projector 或 cost component 从完整 buffer shape 猜测。
该信息仍不证明 lowering 后 transaction、vector width 或 lane mapping。

`v0.27` 响应 Phase 1 独立实现审计：carry 必须有同 buffer 的 write/read endpoints；persistent exit condition
与 work assignment 分离；actor 仅由 control/mode-expression 形成 symbolic evidence；未知 statement/call/handler
一律 fail closed；MMA 兼容字段只能来自 exact lowering-policy evidence，缺失时 graph/model 拒绝；stable ID 不依赖
preorder，并把 literal 纳入 expression identity。serialized schema 原冻结为 `1.23`，旧开发版本显式拒绝而不猜迁移；
Phase 2 Review 11 为拆分 source/binary/compiled-artifact identity 将其提升为 `1.24`。

`v0.28` 响应 Phase 2 independent review 08：host launch 证据必须局限在 owning function 和 stack
lifetime；array declaration 与 scalar access 必须由同一 declarator-aware census 区分；thread partition
只有在当前 compound level 可证时才可生成无条件 physical actor；尚未识别的执行 control/dataflow
必须由 typed control 或 unknown group 守恒。上述语义由 generated-CUDA extractor v4 实现，不改变
semantic tree、physical overlay 与 resolved graph 的三层边界。

`v0.29` 响应 Phase 2 independent review 09：physical artifact identity 必须由成功 checkpoint owner
证明，runtime query 必须绑定结构化 kernel/artifact identity；fingerprint group 的 occurrence aggregation 不等于
semantic→physical 唯一映射证据；actor candidate 不等于 compiled assignment。所有 operation binder 在没有
occurrence-level split/fusion proof 时只能接受全局一对一 join，其余关系保持 unresolved，留给 Phase 3
resolver。

`v0.30` 响应 Phase 2 independent review 10：host launch 常量必须是当前 stack lifetime 的无条件 direct
statement；compound assignment 必须进入 executable occurrence 守恒；runtime-only compiled identity 只能来自
结构化 occupancy query 所绑定的 artifact digest，CUDA occupancy extractor 不得接受其他 target。显式物理输入
按字段携带独立 `FactSource`；当一个 launch 混合 generated 与显式字段时，使用逐字段可审计的
`composed_physical` provenance，禁止把显式 grid/block/cluster/shared-memory 伪称为 generated CUDA 或
binary metadata。

`v0.31` 响应 Phase 2 independent review 11：目标 launch 自身必须是 direct call 或 TVM 的无条件
error-check guard，不能从 conditional/short-circuit/ternary 提升。显式物理字段由独立
`ExplicitPhysicalExtractor` 和逐字段消费后置条件守恒；binary-only launch、generated-only SMEM 也必须保留或
明确 unresolved。global complete 取决于完整 overlay 维度，而非各 checkpoint 自报状态。compiled kernel 将
source、binary 和 compiled-artifact identity 分字段保存，混合来源使用 composed provenance；runtime query
不得与 source hash 混同。checkpoint ownership backend-aware，非 CUDA binary owner 不依赖 CUDA source
extractor。上述公开字段变更将 serialized schema 升级为 `1.24`。

`v0.32` 响应 Phase 2 independent review 12：identity owner 只能来自 source-kind 匹配且非空的成功
`PhysicalCheckpoint`；失败/空 fragment 不贡献 identity，也不能否决其他独立 owner。global complete 由 builder 与
schema 共用的中央逐维 completeness 函数重算，不信任 extractor 自报；candidate action、actor、schedulable group、
transport/reduction topology、occupancy、allocation 和 unknown/uncovered 均进入守恒。schema 1.24 进一步冻结
generated/binary/runtime/composed identity matrix，mixed provenance 逐字段保存并核对 exact identity 与成功 checkpoint
owner，同时新增立即前版 1.23 的拒绝 fixture。

`v0.33` 响应 Phase 2 independent review 13：compiled occupancy 必须逐 evidence 匹配 runtime-query checkpoint
与 compiled function/artifact identity；candidate actor 和 physical leaf thread group 按集合逐项守恒。transport 由
semantic copy 的 read/write endpoints、buffer scope、physical group kind 和 exact instruction fingerprint 联合证明；
reduction 同时核对 semantic reducer、physical fingerprint 与 participant range。generated-code backend 必须提交 typed
occurrence coverage，builder 以独立 raw-CUDA census 核对 digest、总数和 signature multiset，schema 再验证每个
instruction/control/unknown group 的 partition，第三方 extractor 不能靠自报 complete 或伪造等量 group 绕过。
compiled identity 的 composed provenance 只允许合法的多 owner 矩阵，并逐字段绑定 exact checkpoint ID/source descriptor。
上述公开 coverage contract 将 serialized schema 升级为 `1.25`，并新增 schema 1.24 的 strict rejection fixture。

`v0.34` 响应 Phase 2 independent review 14：generated-code occurrence signature 只能由 instruction/control/unknown
typed group 字段规范化生成，不能信任 extractor 写入的自由格式 metadata；registry 选中的 extractor ID/version 必须与其
checkpoint owner 完全一致。嵌套 thread group 只有在 direct children 不相交且精确覆盖 parent 时才解除 parent actor
obligation。transport 第一版要求恰好一个 read、一个 write 与一个 physical instruction group；multi-group transport
留给未来 typed mapping contract。CTA all-reduce 要求唯一 fingerprint group，participant thread ranges 必须不相交并
精确组成 fingerprint 声明的参与范围。compiled occupancy 只接受 `None` 或正的 exact integer。composed identity 的
source ref 由完整 field provenance 规范化计算，source+binary 与 source+runtime 的 owner role 固定，且必须恰好由两个
checkpoint owner 组成。上述 exact contract 将 serialized schema 升级为 `1.26`，并新增 schema 1.25 的 strict rejection
fixture。

`v0.35` 响应 Phase 2 independent review 15：checkpoint owner 只由 checkpoint 自身的 direct source descriptor
产生，任意 nested metadata 都不能授予第二 owner。普通 fragment evidence 必须直接绑定 registry winner 所拥有的
checkpoint；composed evidence 的 child 则逐一解析到成功的 direct checkpoint。显式 grid/block/cluster/SMEM 输入按字段
生成 adapter-owned checkpoint，原始用户 assertion 保留为其可审计子来源而不直接取得 owner 权限。runtime occupancy
输入与 physical evidence 同样只接受正的 exact integer；occurrence total 只接受非负 exact integer，group 的
`source_occurrences` 只接受正的 exact integer，禁止利用 `True == 1` 或 `1.0 == 1` 绕过。上述是 schema 1.26
在 Phase 2 冻结前的守恒修复，不新增 public 字段。

`v0.36` 响应 Phase 2 independent review 16：所有 `composed_physical` source 都必须具有非空、结构合法的
`field_sources`，且 `source_ref` 必须等于这些完整字段来源的 canonical content digest；该规则统一覆盖 checkpoint、
launch、allocation、instruction/control/thread/unknown group、binding、transport/reduction、occupancy 与 compiled identity。
owner resolver 在任何 direct/composed 匹配前先验证这一内容寻址契约，因此不能保留 descriptor 而替换 details，也不能
用伪 source ref 跳过 child ownership。compiled constraint source 也必须匹配成功 direct checkpoint。adapter-owned
explicit per-field wrapper 可作为 direct checkpoint，但其自身仍须 canonical；原始 assertion child 只作审计上下文。

`v0.20` 进一步冻结这些因果边界：state carry 只能由 typed semantic carry 证明，并逐 endpoint 验证同 buffer 的
source write/target read；calibration match 只能消费 registry-owned snapshot；所有公共 JSON 出口拒绝非有限数和
非 JSON leaf；phase grouping 保留 dependency 的有向语义；`unknown` physical binding 或零置信度 accepted binding
不能被提升为 fusion。公共 report 必须在任何宽松 JSON 转换前验证原始对象图；stage/report 自有 JSON mapping
在构造期 defensive-freeze，不能靠构造后 mutation 绕过 strict-JSON boundary。所有 public-report 可达 mapping/
sequence 采用同一 trusted-container freezer 和 adapter-owned frozen mapping；内建 mapping proxy 与外部 collection
subclass 均不属于可信输入。自有 frozen mapping 构造时也必须 exact-type validate、defensive-copy 并递归 freeze，不能把
自有类型名称本身当成未经验证的 trust token。其构造器必须使用独立 strict-JSON freezer，拒绝 generator、arbitrary
object、primitive subclass 与 non-finite float；通用 dataclass freezer 与 JSON freezer 不共享“未知 leaf 原样保留”策略。
report validation 只接受从公共 report 类型标注递归注册的精确 dataclass
类型，并用一次递归
walk 同时验证及生成 canonical snapshot；JSON primitive 使用 exact-type 判断，任意 dataclass、Enum（包括 primitive
mixin Enum）或非 JSON leaf 均不能隐式转换；exact-type 规则同样适用于 vNext typed literal、codec leaf/object key、
calibration execution key 和所有 JSON mapping key。calibration `match`/`match_workload` 必须先构造 strict immutable key，
不能在 digest 前用 `dict(...)`、`str(key)` 或宽松 primitive `isinstance`。声明为 tuple/mapping 的字段只接受可信的精确容器输入；`UserList`、generator 等 sequence proxy
不能绕过 collection ownership，
不再交给会 stringify/coerce 的通用 converter 二次遍历。

本文描述下一轮架构大修的拟议设计与已通过 gate 的分阶段实现。Phase 0–3 已经完成并通过独立实现审计与
GEMM/persistent Attention H200 fresh-compile 非回归；实现记录见
[`vnext-phase0-implementation-report-cn.md`](internal/vnext-phase0-implementation-report-cn.md)、
[`vnext-phase1-implementation-report-cn.md`](internal/vnext-phase1-implementation-report-cn.md)、
[`vnext-phase2-implementation-report-cn.md`](internal/vnext-phase2-implementation-report-cn.md)、
[`vnext-phase3-implementation-report-cn.md`](internal/vnext-phase3-implementation-report-cn.md)和
[`Stage B B6 H200 非回归报告`](internal/maintainability-catalog-stage-b-b6-implementation-report-cn.md)。

本文仍只记录相对[`architecture-workflow-cn.md`](architecture-workflow-cn.md)的修改、补充、迁移和验收要求。
Phase 4–6 尚未把 workload cost、TileSight backend 和公共入口迁移到 vNext，因此本文尚不定义当前公共 API，
也不能把内部 Phase 0–3 能力写成生产 profiling 主路径已经切换。

生命周期约定：

1. 本文先接受独立设计审计；
2. 审计结论形成明确的 accepted/rejected/open decision；
3. 按本文的阶段和 gate 修改代码；
4. 实现审计通过后，把已经实现的内容合入正式架构文档；
5. 届时本文转入 `docs/archive/`，不得长期形成两份相互竞争的现行设计。

相关证据集中记录在
[`operator-scan-issue-register-cn.md`](operator-scan-issue-register-cn.md)。本文不重复保存完整实验日志，
也不使用目标 whole-kernel CUPTI latency 作为 cost 输入。

## 1. 结论摘要

现有架构的后半段可以保留：公共入口、semantic/physical 分层、`AnalysisFactView`、workload component、
calibration registry、cost composition、TileSight backend、result semantics 和 CLI worker 边界都与本提案
兼容。

需要重构的是下面这一段：

```text
KernelPlan
  -> Primitive Graph Builder
  -> SchedulePlan
```

根因不是 decoder 数量不够，而是当前表示会在构图前丢失或过早解释以下事实：

- 完整的嵌套、多顶层和 persistent region 结构；
- value expression 与 address expression 的边界；
- logical iteration domain 与 layout/thread mapping；
- typed control、synchronization、predicate 和 loop exit；
- semantic copy 与 realized physical transport 的区别；
- actor identity 与 producer/consumer role 的区别。

vNext 的核心链条为：

```text
Semantic TIR
  -> complete census
  -> KernelPlan vNext / Semantic Fact IR
  -> versioned semantic analyzers / DerivedEvidence
  -> complete SemanticProgramTree
  -> compilation + PhysicalExecutionOverlay
  -> ScheduleResolver
  -> ResolvedScheduleGraph
  -> AnalysisPlanBundle + AnalysisFactView
  -> WorkloadModelComponent candidates
  -> CostEvidence composition
  -> TileSight lowering/search/grid composition
  -> AdapterProfileReport
```

这里的 `complete` 只修饰 SemanticProgramTree：它不是“所有物理执行都已经恢复”，而是“semantic TIR 中
所有 executable structure 都被 typed fact、typed control 或显式 unknown 覆盖，并且没有因为选择主循环而
消失”。最终 schedule 的完整性单独由 semantic、physical binding 和 schedule resolution coverage 表达。

## 2. 本轮目标与非目标

### 2.1 目标

1. 形成一个 TileSight-independent、可序列化、可审计的 Semantic Fact IR；
2. 从同一 Fact IR 构造覆盖整个 semantic kernel 的 SemanticProgramTree；
3. 让 extract、graph、workload recognition 和 calibration key 使用同一组事实；
4. 把 lowering 后的 physical implementation 表达为独立 overlay，而不是覆盖 semantic intent；
5. 支持 finite、nested、pipelined、persistent、branch、actor 和 multi-native-region 结构；
6. 在不识别 whole-kernel family 的前提下表达 GEMM、elementwise、reduction、RNG、FFT 和 Attention；
7. 由 ScheduleResolver 在 semantic tree 与 physical overlay 之间建立可审计 binding，并允许 partial graph；
8. 让 unsupported graph、partial physical extraction 和 calibration miss 都返回结构化报告；
9. 保持现有公开 Python/CLI 入口不因内部 schema 大修而改变。

### 2.2 非目标

- 不在本轮设计中定义 Attention、Softmax、Conv、FFT 等 whole-kernel classifier；
- 不通过 kernel 名、buffer 名或变量后缀恢复语义；
- 不用完整 kernel latency 训练或反推 primitive cost；
- 不在 Fact IR 中存储 TileSight Python object；
- 不要求第一版立即精确建模所有 symbolic/non-affine address；
- 不把本轮结构重构与补齐所有 H200 microbenchmark 绑定为一次不可拆分提交；
- 暂不承诺 multi-kernel TileOps `Op` 的端到端总延迟，当前 gate 仍以单 TileOps kernel 为主。

## 3. 与现有架构的变更清单

### 3.1 保持不变

以下现有边界继续成立：

- `profile`、`profile_tilelang_kernel`、`profile_primfunc` 三层公共 API；
- CLI 只是 `profile(...)` 的隔离进程入口；
- semantic intent 与 physical realization 同时保留；
- unknown executable structure 不静默消失；
- graph dependency 不由 cost component 修改；
- component recognition 与 key construction 读取同一 facts snapshot；
- calibration evidence、capacity fallback 和最终 composition 分层；
- model-best 不冒充 realized order；
- structural completeness 与 cost fidelity 分开；
- TileSight backend 不反向解析 TileLang；
- `report.json`、adapter-owned error code 和开放 boundary namespace。

### 3.2 替换

以下当前设计将被替换：

| 当前设计 | vNext 设计 |
|---|---|
| 选择一个主 loop 作为 graph container | 先保存完整 SemanticProgramTree，再解析 ResolvedScheduleGraph |
| `PrimitiveGraphOptions.periodic_loop_id` 可以缩小分析范围 | hint 只能标注已有 region，不能过滤 executable structure |
| `PeriodicLoopPlan` 同时拥有 phase、actor、buffer 和 dependency | SemanticProgramTree 是程序结构源；ResolvedScheduleGraph 是执行拓扑源 |
| semantic graph provider 立即产生最终 phase | semantic operation 先形成 candidate action；physical split/fusion 后才产生 resolved phase |
| graph provider 根据 scope 选择 `tma/smem/cuda` engine | semantic fact 保留 requested transport；realized engine 由 physical overlay/component evidence 决定 |
| dependency/carry 中允许混入 `lag_s`、minimum residence 等 timing | ResolvedScheduleGraph 只保存拓扑/距离；timing constraint 进入 CostEvidence/backend binding |
| elementwise 使用 opcode list 与简单 loop extent 统计 | typed value DAG + logical domain + layout mapping |
| control call 被排除或统一变为 opaque barrier | typed control/sync/exit fact；未知 control 单独保留 |
| actor ID 基本等同于 producer/consumer role | actor identity、role 与 physical execution domain 分离 |
| `RealizedScheduleFacts` 可由编译产物恢复 | lowering 只产生 `CompiledScheduleConstraints`；`realized` 保留给未来 trace evidence |

### 3.3 补充

以下能力在现有原则上新增：

- `ValueExpressionFact`；
- `BufferAccessFact` 与 address map；
- `LogicalDomainFact` 与 logical-to-physical mapping；
- `ControlFact`；
-完整的 `SemanticRegionFact`；
- `PhysicalExecutionOverlay` 与 semantic ↔ physical binding；
- `ScheduleResolver` 与 `ResolvedScheduleGraph`；
- versioned derived evidence；
- graph coverage 的 executable-occurrence conservation 后置条件；
- backend capability negotiation；
- kernel body、Op preparation 与多-kernel Op 的计时 scope 区分。

## 4. 四类数据必须分开

系统中的信息分成四类，不能继续混放在任意 `attributes` 字典中。

### 4.1 Observed semantic facts

直接来自 semantic TIR node、attrs、registered op identity 和 buffer/loop structure：

```text
buffer declarations
loop and region nesting
value expressions
buffer accesses and indices
tile-op / intrinsic identity
explicit annotations
control and synchronization calls
logical launch intent
```

它们属于 `KernelPlan vNext`，不依赖 generated CUDA、GPU 或 TileSight。

### 4.2 Derived analysis evidence

通过版本化、可重复的分析从 observed facts 得到：

```text
affine access equivalence
logical element multiplicity
contraction free/reduction axes
cross-CTA reuse evidence
candidate actor partition
dependency and carry evidence
phase grouping evidence
```

derived evidence 必须保存 producer、输入 fact IDs、algorithm/version、confidence 和 diagnostic，并使用
schema-versioned typed payload。当前关闭的 payload union 覆盖 logical multiplicity、access canonicalization、
contraction domain、actor intent、dependency 与 completion；未知派生结果使用显式 unknown payload 并使后续
complete resolution 失败。每种 payload 还必须验证内部不变量，例如 concrete multiplicity、互斥 contraction axes、
dependency kind/distance 与 completion unknown 状态。除 unknown payload 外，声明的 input fact IDs 必须与 typed payload
实际引用的 facts 精确相等，不能填入未使用的 fact 作为后续 proof。禁止用 `kind + dict[str, Any]` 作为 analyzer 私有扩展通道。它可以重新生成，不应
伪装成原始 TIR 事实。

### 4.3 Physical execution evidence

来自 lowered TIR、generated CUDA、binary 和 runtime query：

```text
realized copy transport
physical block and thread groups
register allocation
instruction fingerprint
compiled occupancy
semantic-to-physical split/fusion binding
physically fixed synchronization/order constraint
```

physical evidence 不覆盖 semantic facts。即使已经 lowering，运行时 warp interleaving、cache/stall、dynamic work
assignment 和 achieved throughput 仍不属于静态 physical fact。

### 4.4 Resolved schedule 与 model evidence

`ResolvedScheduleGraph` 是 SemanticProgramTree、DerivedEvidence 与 PhysicalExecutionOverlay 的可重复派生结果：

```text
resolved phases
semantic ↔ physical bindings
actors and physical domains
data/control/carry dependencies
fixed/partial/free order constraints
unresolved schedule facts
```

calibration 和 TileSight 再产生：

```text
completion latency and resource service
legal/model-selected resource order
II and first/steady/drain timing
grid/wave/persistent composition
```

ResolvedScheduleGraph 不含测量得到的 ns；TileSight 结果不反填 physical overlay、compiled constraints 或
realized trace facts。

### 4.5 Schedule 信息的权威层级

“抓取 schedule”必须按最早可靠 checkpoint 分层，不能要求 semantic tree 回答所有问题：

| 信息 | 最早可靠来源 | vNext 归属 |
|---|---|---|
| lexical sequence、loop/branch nesting | semantic TIR | SemanticProgramTree |
| logical grid/thread binding、`num_stages`、显式 pipeline intent | semantic TIR | KernelPlan facts |
| value/data/control candidate dependency | semantic facts + analyzer | DerivedEvidence |
| candidate scheduling action | semantic facts + analyzer | DerivedEvidence |
| compiler split/fusion、physical actor、transport、instruction/control group | lowering/CUDA/binary | PhysicalExecutionOverlay |
| compiled maximum residency | runtime compiled-function query | OccupancyEstimate |
| resolved phase、actor、hard/partial/free constraint | semantic + physical | ResolvedScheduleGraph |
| completion latency、resource service | calibration/capacity | CostEvidence |
| legal/model-best/model-worst order、II | TileSight | model output |
|实际 runtime interleaving、cache/stall、achieved utilization |静态 lowering 仍不足 | trace/unknown，不进入 Fact IR |

其中 lexical sequence 只保存源码次序；只有 data/control/side-effect evidence 证明时才成为 must-happen-before。
lowering 后恢复的 order 也必须区分“编译产物固定约束”和“硬件运行时可能顺序”。

## 5. KernelPlan vNext：Semantic Fact IR

本提案保留 `KernelPlan` 作为概念名，避免无必要地增加一个并行顶层抽象；其序列化 schema 升级为
`vNext`。最终版本号在 Phase 0 schema review 中冻结。

拟议结构：

```python
KernelPlan(
    schema_version=...,
    kernel_id=...,
    provenance=...,
    launch=...,
    buffers=(...),
    axes=(...),
    loops=(...),
    regions=(...),
    root_region_id=...,
    expressions=(...),
    accesses=(...),
    operations=(...),
    controls=(...),
    explicit_dependencies=(...),
    coverage=...,
    diagnostics=(...),
)
```

### 5.1 Stable identity 与 source evidence

每个 fact 都必须具有稳定 ID 和来源：

```python
FactRef(
    id="access:...",
    stable_id="access:<structural-hash>",
    source_path="body.store[007].value.load[001]",
    source=FactSource(...),
)
```

稳定 ID 不依赖发现顺序、Python object identity 或展示名称。重复结构通过 parent stable IDs 和局部 occurrence
区分。diagnostic 文案不进入 facts digest，但 source、confidence、extractor version 和事实值进入 digest。

所有 owning ID、stable ID、producer/resolver ID、occurrence ID 及跨层 reference ID 都必须是非空且
whitespace-normalized 的字符串。空字符串即使在集合中“唯一”，也不是合法身份；公共 validator 与 codec 均拒绝。

所有标为 JSON-like 的 details/source/payload 以及 tagged codec 的 numeric leaf 必须是 strict JSON：float 仅允许
finite 值，NaN 与正负 Infinity 在构造、encode、decode 三个边界均拒绝。

### 5.2 ValueExpressionFact

value expression 与 address expression 必须使用不同 root：

```python
ValueExpressionFact(
    id=...,
    root_kind="value | address | predicate",
    opcode="add | multiply | exp | rsqrt | compare | select | cast | call | ...",
    dtype=...,
    expression_class="load | compute | literal | reference | cast | unknown",
    operand_ids=(expr_id, ...),
    access_leaf_id=None,
)
```

`BufferLoad` 是 value DAG 的叶节点，但其 index expression 只通过 `BufferAccessFact` 引用，不进入数值 FLOP
统计；`expression_class="load"` 与非空 `access_leaf_id` 必须同时成立，opcode 只保留原始 identity，不能单靠
字符串后缀猜测 load。`access_leaf_id` 把 load leaf typed-link 到具体 readable access。未知 call 的完整 call identity、arg refs 与
side-effect status 由 `SemanticOperationFact + PrimitiveCallPayload` 保存。semantic expression/operation 不提供可
承载语义的任意 `attributes` 字典；扩展 annotation 使用独立 typed fact。

### 5.3 BufferAccessFact

```python
BufferAccessFact(
    id=...,
    operation_id=...,
    buffer_id=...,
    mode="read | write | read_write",
    logical_region=...,
    index_expr_ids=(...),
    enclosing_axis_ids=(...),
    predicate_expr_id=None,
    requested_transport=None,
)
```

`requested_transport` 只有在 semantic intrinsic 合同明确承诺 transport 时才存在。普通 `T.copy` 或相同
source/destination scope 不足以证明 TMA、cp.async 或 vector LD/ST。

跨 CTA reuse、broadcast footprint 和 unique address count 是 derived evidence，不直接保存一个由 GEMM shape
猜出的 reuse factor。

### 5.4 LogicalDomainFact

```python
LogicalDomainFact(
    id=...,
    axis_ids=(...),
    shape=(...),
    mapping="identity | affine | symbolic | unknown",
    mapping_expr_ids=(...),
)

LayoutMappingFact(
    id=...,
    logical_domain_id=...,
    layout_kind="row_major | column_major | blocked | affine | swizzled | fragment | symbolic | unknown",
    layout_identity="backend/versioned open identity",
    tile_shape=...,
    mapping_expr_ids=(...),
)
```

它用于区分：

- logical element count；
-显式 loop iteration count；
- semantic layout 隐含的 vector work；
-与 physical thread/warp execution domain 建立关联所需的 logical identity。

`LogicalDomainFact` 与 `LayoutMappingFact` 都是 semantic facts：前者描述迭代/元素域，后者描述该域的
semantic layout。lane、thread、warp 或 warpgroup 的实际分配不进入二者，而由
`PhysicalLaneMappingEvidence` 引用 `LayoutMappingFact.id`。这样 lowering 改变 lane mapping 时，不需要改写
semantic facts。

Softmax 的 `block_m=16` 必须通过 domain/layout evidence 进入 `16×1024` 的 logical work，而不能只乘
打印出来的 parallel loop extent。

### 5.5 OperationFact

operation 描述语义动作并引用其他事实：

```python
OperationFact(
    id=...,
    kind="copy | fill | matmul | reduction | elementwise | rng | opaque | ...",
    region_id=...,
    domain_id=...,
    value_root_ids=(...),
    access_ids=(...),
    control_ids=(...),
    primitive_identity=...,
    call_identity=...,
    side_effect_status="pure | read | write | read_write | unknown",
    primitive_payload=PrimitiveCallPayload(...),
)
```

`PrimitiveCallPayload` 通过 schema ID 和 typed argument（name/role/value/fact/result refs）表达 extensible primitive，
不得重复保存与 access、domain、expression 相冲突的第二套事实。annotation key/value/target 使用
`SemanticAnnotationFact`，不能回退为 analyzer 私有 dict。

`explicit_dependencies` 只保存 IR/intrinsic 明确给出的 source-defined dependency；由 access/control 推导的
dependency 保存在后续 SchedulePlan，并引用对应 evidence，避免 KernelPlan 与 SchedulePlan 各自保存一套派生
拓扑。

Matmul primitive 允许保存 tile-local MMA shape；全局 M/N/K 由 direct shape fact 或通用 contraction-domain
evidence 提供。非 rank-2 buffer 不再自动得到 `(0,0,0)` 后继续进入 cost。

### 5.6 ControlFact

```python
ControlFact(
    id=...,
    kind=(
        "barrier_init | arrive | wait | storage_sync | proxy_fence | "
        "wgmma_commit | wgmma_wait | loop_break | predicate | conditional_branch | "
        "register_policy | unknown_control"
    ),
    region_id=...,
    token_expr_ids=(...),
    participant_domain_id=None,
    paired_control_ids=(...),
    condition_expr_id=None,
    true_region_id=None,
    false_region_id=None,
    side_effects_known=...,
)
```

control fact 是否具有非零 service cost 是后续 workload 问题；它首先必须形成 dependency、event、exit 或
physical policy，不能只被“排除出 cost op”。

`conditional_branch` 必须引用 condition expression，并分别引用 true/false region；没有显式 else 时
`false_region_id=None`，但仍表示可达的空分支。`predicate` 只表示单个 operation/access 的 predication，不能
代替结构化 branch。branch region 的父子结构仍只保存在 `SemanticProgramTree`，ControlFact 只引用 region
ID，不复制 children。

### 5.7 SemanticRegionFact

```python
SemanticRegionFact(
    id=...,
    kind="kernel | sequence | loop | branch | actor | native | operation",
    parent_id=...,
    child_ids=(...),
    loop_id=None,
    predicate_expr_id=None,
    actor_hint=None,
    operation_id=None,
)
```

region tree 来自完整 semantic TIR traversal。多个 sibling `blockIdx.x`/native region、nested serial loop、
producer/consumer branch 和 persistent break 都必须保留。未知 region semantics 不删除 children。

## 6. Census、decode 与 SemanticProgramTree 的新边界

### 6.1 Census

Census 仍是第一遍完整遍历，负责回答“树中出现了什么”。每个 executable occurrence 必须拥有 occurrence
ID，不要求 census 立即理解语义。

### 6.2 Fact decoding

第二遍 decoder 负责产生 expression、access、domain、operation、control 和 region facts。decoder 可以调用
TileLang 的 versioned builder helper，但不能把 helper object 存入序列化计划。

### 6.3 Conservation 后置条件

每个 census executable occurrence 必须恰好处于以下状态之一：

```text
decoded_operation
decoded_control
decoded_region_metadata
opaque_executable
explicitly_non_executable
```

必须满足：

```text
consumed + opaque + explicitly_non_executable == total_executable_occurrences
```

同一 occurrence 不得被两个 decoder 静默重复消费。无法满足时 semantic stage 为 partial/failed，不能只靠
`operations` 数量推断 completeness。

### 6.4 Derived analyzers

access canonicalization、logical multiplicity、contraction domain 和 actor candidates 是独立、版本化的
analyzer。它们读取同一 KernelPlan facts 并输出 typed derived evidence，不修改原始 facts；新增 analyzer 语义
必须扩展 payload union 并升级 schema，不能藏入 JSON 字典。

### 6.5 必须执行的后置条件

以下验证是 schema contract，不是调试期 assertion。它们在各自对象构造完成后、序列化或交给下一层前
执行；失败必须降低对应 coverage 并产生结构化 diagnostic，不能继续把结果标为 complete：

1. `validate_kernel_plan_purity()`：KernelPlan 中每个 observed fact 都有 census occurrence/source
   reference；不得引用 derived、physical、cost 或 backend evidence。
2. `validate_no_topology_duplication()`：semantic region 的 parent/child/lexical structure 只由
   SemanticProgramTree 持有；ResolvedScheduleGraph 只通过稳定 ID 引用 semantic region/control/operation，
   不复制 operation list 或 control subtree。
3. `validate_domain_layout_physical_separation()`：LogicalDomainFact 只引用 semantic value/access facts；
   LayoutMappingFact 必须引用 logical domain 且不得引用 physical evidence；PhysicalLaneMappingEvidence 必须
   引用 layout mapping，并只存在于 PhysicalExecutionOverlay。
4. `validate_graph_completeness()`：每个 executable semantic occurrence、candidate action 和影响调度的
   physical group，都必须被 resolved graph 消费，或以 unresolved/unknown diagnostic 保留；backend 不支持
   不能成为 frontend 丢弃结构的理由。

这四项分别保护“事实纯度、拓扑唯一源、logical/layout/physical 边界、完整图守恒”。它们不能合并成一个
简单的 `len(operations)` 检查，也不得推迟到公共 API/CLI 集成阶段才补。

## 7. 从 SemanticProgramTree 到 ResolvedScheduleGraph

本节明确两个不同的“完整”概念：

```text
SemanticProgramTree complete
    = semantic TIR 中的 executable structure 全部被保存

ResolvedScheduleGraph complete
    = semantic action、physical execution group、dependency、actor 和 order constraint
      已经达到 backend 所需的解析程度
```

前者可以只依赖 `get_tir()`；后者通常需要 lowering 后 evidence。二者必须分别报告 coverage。

### 7.1 SemanticProgramTree

SemanticProgramTree 是 KernelPlan 中 `SemanticRegionFact` 的单根视图。第一版至少支持：

```text
SequenceRegion
LoopRegion
BranchRegion
ActorIntentRegion
NativeIntentRegion
OperationRegion
ControlRegion
UnknownRegion
```

它保存 lexical child order，但 lexical order 本身不自动成为 data dependency 或 hardware resource order。
`LoopRegion` 保存 static/symbolic trip count、pipeline intent、exit predicate 和显式 carry intent。persistent loop
不是 `trip_count="unknown"` 的普通 finite loop，而是具有 work-assignment/exit facts 的显式语义；证据不足时
保持 unknown execution domain。

SemanticProgramTree 中的 actor/native 节点只表示 semantic intent。lowering 新增的 producer warpgroup、
consumer split 或 native region 不能伪造为 semantic tree 原本已有的节点。

### 7.2 CandidateScheduleAction

semantic operation/control 先形成候选调度动作，而不是最终 phase：

```python
CandidateScheduleAction(
    id=...,
    semantic_region_id=...,
    operation_ids=(...),
    access_ids=(...),
    control_ids=(...),
    requested_completion_semantics=...,
    candidate_actor_ids=(...),
    evidence=...,
)
```

这一层回答“semantic program 中可能独立 issue/complete 的动作是什么”，但不猜测 realized transport、
physical actor、instruction split/fusion 或 resource engine。

### 7.3 ScheduleResolver

ScheduleResolver 在 compilation/physical extraction 之后运行：

```text
SemanticProgramTree
+ CandidateScheduleAction
+ DerivedEvidence
+ PhysicalExecutionOverlay
+ accepted GraphConstructionHints
→ ResolvedScheduleGraph
```

它负责：

-把 semantic action 与 physical instruction/control group 建立 exact/split/fused/candidate/unknown binding；
-识别 lowering 新增的 physical-only barrier、actor 或 phase；
-解析 realized transport、physical actor domain 和静态可证明的 order constraint；
-根据 access/control/physical sync 形成 dependency、carry 和 pipeline buffer；
-保留 unresolved action/group，不能为了让 backend 可运行而删除；
-在完全没有 physical overlay 时生成 semantic-only partial schedule。

因此 `profile_primfunc(..., ir_only=True)` 仍能输出完整 SemanticProgramTree 和 partial
ResolvedScheduleGraph；它只是不能声明 physical schedule complete。

### 7.4 ResolvedScheduleGraph / SchedulePlan vNext

拟议结构：

```python
SchedulePlan(
    schema_version=...,
    launch_name=...,
    work_grid=...,
    root_region=...,
    phases=(...),
    actors=(...),
    buffers=(...),
    dependencies=(...),
    states=(...),
    carries=(...),
    periodic_regions=(...),
    resource_order_facts=(...),
    semantic_physical_bindings=(...),
    coverage=...,
)
```

`root_region` 是 resolved execution topology 的唯一结构源；phase、actor、dependency 不再重复嵌套在
`PeriodicLoopPlan` 中形成第二套拓扑。每个 resolved node 保存 semantic/physical origins，允许 one-to-many
split、many-to-one fusion 和 physical-only node。

`periodic_regions` 只引用 root 中的 loop region：

```python
PeriodicRegionAnnotation(
    resolved_region_id=...,
    semantic_loop_ids=(...),
    iterations=...,
    iterations_expr_id=None,
    stages=...,
    boundary_anchor_phase_id=...,
    selection_evidence_ids=(...),
)
```

一个 kernel 可以有零个、一个或多个 periodic region。finite region 不需要伪装成
`finite_cta_body(iterations=1)` 的 periodic loop。
complete annotation 的 iterations/expression 和 stages 必须与其引用的 authoritative semantic loop 完全一致；
缺少 semantic loop、stage、anchor 或 selection evidence 时只能是 partial。若未来需要 lowering override，必须先
增加独立 typed override evidence，不能用普通字典或任意 evidence ID 绕过一致性。

### 7.5 Resolved phase 边界

phase 是 solver 可调度的最小动作，不等同于每个 IR node，也不能由 calibration 决定。它在 physical
binding 之后、cost recognition 之前冻结：

```text
semantic operation/control
→ candidate action
→ physical split/fusion/binding
→ resolved phase
→ workload recognition and cost
```

默认规则：

- inline value computation、load 和 store 保持在同一 candidate action；
- semantic intrinsic 或 physical instruction/event 可以证明独立 issue/completion 时，拆出异步 copy、MMA、
  barrier 等 resolved phase；
- lowering 将一个 semantic action 拆成多个 completion event 时，形成多个 phase 并保留 split binding；
- lowering 融合多个 action 时，形成一个 phase 并保留 fused binding；
-多个 action 合并但没有 physical evidence 时，必须有 `PhaseGroupingEvidence`；
- aggregate calibration 可以覆盖多个既有 phase，但不能重写 topology。

拟议 phase：

```python
ResolvedPhase(
    id=...,
    region_id=...,
    actor_id=...,
    binding_ids=(...),
    grouping_evidence_ids=(...),
)
```

`PhaseGroupingEvidence` 是 candidate action 之后、resolved phase 之前的独立 typed evidence，保存 action IDs、
关联 semantic/derived/physical-binding proof、rationale、producer/version/provenance，并参与 consumed/unresolved 守恒。
derived support 只按 typed payload 实际引用的 fact 计算，不能把 record 中未使用的输入当作支持。validator 按
rationale 解释关系：explicit sequence 与 producer-consumer 必须由定向 dependency payload 连接 action；shared
iteration 必须引用所有 action iteration-fact 集合中的同一个共同 loop/axis；physical fusion 必须由至少一个
candidate 自身覆盖整组 action 并映射到单一共同 physical endpoint。explicit sequence/producer-consumer 的 proof
图必须连通整组 action，不能拼接多个互不相连的 pair。
仅共享共同祖先、各自 origin 或无 executable payload 的 root-only phantom action 不能证明 grouping。

`semantic_physical_bindings` 是 semantic ↔ physical mapping 的唯一事实源：

```python
SemanticPhysicalBinding(
    id=...,
    scope="action | access | control | actor | region",
    semantic_fact_ids=(...),
    physical_fact_ids=(...),
    binding_kind="exact | split | fused | candidate | unknown",
    evidence=...,
)
```

phase、actor 和 dependency 只引用 binding ID，不复制 mapping 字段。

当前 `WorkPlan.engine` 不再作为 semantic 默认字段。logical work 通过 fact refs 查询；requested transport、
realized resource 和 cost resource evidence 分开表示。

### 7.6 Dependency

dependency 来源必须可区分：

```text
data: RAW / WAR / WAW over access facts
control: barrier / wait / branch / program-order requirement
carry: loop-carried state and iteration distance
physical: lowering 后恢复的 synchronization/order
opaque: conservative unknown boundary
```

`ResolvedState` 必须由非空 owning phases、semantic facts 与 typed `StateDerivationEvidence`/semantic carry 建立，
且每个 phase 必须位于 state region 子树；semantic fact 不能自证 state。`ResolvedCarry` 必须引用匹配
state/endpoints/distance 的 semantic carry，逐 endpoint 证明 source write/target read 位于同一 buffer，并将其
semantic loop origin 对齐到同一 verified resolved loop；普通 loop-carried dependency 不能代替 state-carry origin。
`ResolvedPipelineBuffer` 必须对每个 phase×buffer 分别以 access evidence 证明 producer write/consumer read。
三者都不能作为无来源的 ghost artifact 注入 complete graph。

alias 或 region overlap 无法证明时保守保留 dependency。优化 analyzer 可以证明 disjoint 后删除候选边，但
必须保存 proof evidence。

resolved dependency 只保存 event kind、iteration distance、predicate/control refs 和 proof，不保存测量得到的
`lag_s`。pipeline buffer 的 acquire/release/capacity 属于执行结构；minimum residence、barrier service 等时间
进入 CostEvidence 或 backend timing binding。

dependency proof 不能只做“evidence ID 存在”检查：explicit/derived dependency 必须匹配 kind、semantic endpoints、
phase ownership 与 iteration distance；access proof 必须匹配同一 buffer 的 RAW/WAR/WAW roles；control/physical-sync
proof 必须匹配 control kind，并从 source phase 的 control 定向配对到 target phase。普通 access proof 只证明
distance 0；loop-carried distance 必须由 explicit/derived carry/dependency proof 给出。loop-carried edge 还必须位于共同且已证实的 resolved loop context 中；
loop-like resolved region 必须追溯到 `SemanticLoopFact.region_id`，或引用 compiled physical loop-control evidence，
且该 physical control 必须由该 region 的直接/后代 phase 消费；跨 sibling 借用无效。仅把 resolved kind 改成 loop
不能建立循环事实。

### 7.7 Actor

```python
ResolvedActor(
    id="actor:...",
    role="producer | consumer | mixed | unknown",
    binding_ids=(...),
)
```

多个 actor 可以拥有相同 role。`consumer_0/consumer_1` identity 来自 control flow、thread predicate、buffer
partition 或 physical group evidence，不根据变量后缀命名。只有 physical overlay 证明后，才声明其具体
thread/warpgroup execution domain。

### 7.8 Graph completeness

必须满足：

-每个 executable semantic operation/control/access 有且只有一个 candidate action classification；
-每个 candidate action 被 resolved phase 消费或由 unresolved diagnostic 解释；
-每个 PhaseGroupingEvidence 被唯一 phase 消费或显式 unresolved；
-每个影响调度的 physical instruction/control group 被 phase/actor/dependency 消费或显式保留为 unknown；
-没有因 periodic-region selection 丢弃 sibling、prologue、epilogue 或 native region；
-每个 phase 可追溯到 semantic 和/或 physical fact IDs；
-每条 dependency 可追溯到 access/control/physical/opaque evidence；
- unknown region、binding 或 physical control 分别降低对应 coverage；
- backend 不支持某种 region 时返回 `structure_only/incomplete`，不能在 frontend 删除它。

## 8. GraphConstructionHints：替代 PrimitiveGraphOptions 的选择语义

当前 `PrimitiveGraphOptions` 把“分析哪一个 loop”和“如何解释 program/schedule”混在一起。vNext 拟引入：

```python
GraphConstructionHints(
    periodic_region_ids=(...),
    actor_bindings=(...),
    phase_groupings=(...),
    boundary_anchors=(...),
    resource_order_hints=(...),
)
```

实际 schema `1.16` 将每项表示为 typed `GraphConstructionHint`：kind 只允许 periodic-region、actor-binding、
phase-grouping、boundary-anchor 和 resource-order；resource-order 额外携带 typed resource、`require/prefer` policy
与 ordered target IDs。hint 不再提供任意 `value` 字典。

约束：

1. hint 只能引用已存在的 facts/regions；
2. hint 不能改变 SemanticProgramTree 或 PhysicalExecutionOverlay 的 executable coverage；
3. hint 与 observed fact 冲突时拒绝，不能覆盖；
4.每个 accepted hint 进入 provenance 和 facts digest；
5.没有 hint 时 analyzer/resolver 可以产生候选，但 ambiguity 必须可观察；
6.旧 `PrimitiveGraphOptions` 在兼容期转换为 hint；如果转换会过滤其他 executable region，则返回明确的
   migration diagnostic，而不是保持旧行为。

## 9. PhysicalExecutionOverlay

现有 `PhysicalLaunchFacts` 和扩展后的 physical binding 由一个明确的 `PhysicalExecutionOverlay` 聚合，并把
binding 目标扩展到 operation/access/control/actor/region。`OccupancyEstimate` 与
`CompiledScheduleConstraints` 作为 bundle 中相邻、来源不同的事实。overlay 在 ScheduleResolver 之前形成，
不依赖 cost 或 TileSight。

拟议结构：

```python
PhysicalExecutionOverlay(
    schema_version=...,
    compiled_kernel_ids=(...),
    launch_facts=...,
    instruction_groups=(...),
    control_groups=(...),
    thread_groups=(...),
    lane_mappings=(...),
    transports=(...),
    reductions=(...),
    memory_allocations=(...),
    register_policies=(...),
    semantic_binding_candidates=(...),
    coverage=...,
    diagnostics=(...),
)
```

其中 physical lane mapping 的最小形式为：

```python
PhysicalLaneMappingEvidence(
    id=...,
    layout_mapping_id=...,
    thread_group_id=...,
    lanes_per_axis=...,
    vector_width=...,
    source=FactSource(...),
)
```

`lanes_per_axis` 中每个 axis ID 必须唯一并引用已有 semantic axis，每个 lane count 和 `vector_width` 必须为正；
悬空 axis、重复 axis 或非正 lane count 都使 physical overlay 失效。

它只能引用 semantic layout，不能反向写入或修正 LogicalDomainFact/LayoutMappingFact。

overlay 可以同时消费多个 checkpoint，且每个 fact 独立记录来源：

| 信息 | 首选 checkpoint |
|---|---|
| compiler split/fusion、lowered intrinsic | lowered TIR（若可稳定取得） |
| physical block、thread predicate、warp specialization | generated CUDA |
| TMA/cp.async/vector LDST、barrier、WGMMA SS/RS | generated CUDA/SASS |
|寄存器、shared memory、cluster、binary identity | compiler metadata/cubin |
| compiled maximum occupancy、device identity | runtime query |

generated CUDA pattern 不是通用 parser；无法建立精确 semantic mapping 时保存 candidate/unknown binding。

### 9.1 Transport evidence

```python
PhysicalTransportEvidence(
    access_or_operation_id=...,
    transport="tma | cp_async | vector_ldst | scalar_ldst | unknown",
    direction=...,
    instruction_fingerprint=...,
    source=FactSource(...),
)
```

transport、direction、reduction topology 以及 instruction/control/thread group kind 使用 schema-versioned runtime
vocabulary；无法归入当前词汇的产物进入 `PhysicalUnknownGroup` 并使 coverage partial。新增后端类别必须显式扩展
schema/codec/fixture，不能用拼写不同的自由字符串冒充已识别事实。

同一原则适用于 memory scope、register policy 和 occupancy limiting resource。semantic/resolved 中影响控制流或
scheduling 的 axis/buffer/dependency/completion/actor/region kind 也是关闭的 versioned vocabulary；call identity、
primitive identity、layout identity 等真正的身份字段保持开放。这样既拒绝 typo-as-known，又不把后端身份硬编码成
composite kernel 分类。

没有该 evidence 时，copy component 可以使用明确标记的 generic/capacity fallback，但 graph 本身不得根据
scope 宣布 `tma`。

### 9.2 Reduction evidence

```python
PhysicalReductionEvidence(
    operation_id=...,
    topology="warp_shuffle | cta_allreduce | shared_tree | multi_stage | unknown",
    participant_domain=...,
    barrier_fingerprint=...,
    source=...,
)
```

### 9.3 Region/actor binding

generated CUDA 中的 physical block、thread range、warpgroup、setmaxnreg、native region 和 compiled kernel
identity 通过 versioned pattern extractor 绑定到 semantic candidates。partial match 保留已知部分，不把多个
consumer 合并成一个顺序 actor。

physical-only sync 或 actor 可以没有 semantic operation origin，但必须有 lowering/binary provenance。反之，
semantic action 没有找到 physical group 时仍保留，并使 binding coverage partial。

### 9.4 Occupancy

compiled-function occupancy query 仍是优先 evidence；resource-limit estimate 次之。`__launch_bounds__(...,1)`
继续只解释为 compiler hint，不解释为 `1 CTA/SM`。

occupancy 表示编译资源约束下的最大 residency，不证明运行时 warp interleaving、resource utilization、cache
行为或 achieved throughput。

### 9.5 Compiled constraints 不是 runtime realized schedule

lowering/CUDA/binary 可以证明某些 must-happen-before、barrier pairing、actor partition 或固定 program order，
这些进入：

```python
CompiledScheduleConstraints(
    id=...,
    order_policy="fixed | best_effort",
    ordered_input_ids=(candidate_action_or_physical_group_id, ...),
    best_effort_input_ids=(candidate_action_or_physical_group_id, ...),
    semantic_dependency_ids=(...),
    control_fact_ids=(...),
    action_thread_group_assignments=((action_id, thread_group_id), ...),
    sources=(...),
)
```

compiled constraints 是 resolver 输入，禁止引用尚未产生的 resolved phase/actor/dependency；这些输入引用在
resolved graph 缺失时也必须验证。resolver 必须产生唯一 `ResolvedCompiledConstraintWitness`，记录 constraint ID、
投影后的 phase 顺序及 supporting dependency/binding；fixed order 必须逐项保持，best-effort 必须显式列出参与输入，
并由 selected witness 覆盖恰好同一组 projected phases；空 best-effort constraint 非法。runtime trace 则是 resolver
之后的对象，只能引用已有 phase ID，必须包含至少一个 observation、可重放 provenance 和 explicit partial/complete
coverage；complete trace 必须覆盖全部 resolved phases。

它不能证明 warp scheduler 实际选择的 interleaving、动态 arbitration 或 stall。vNext 将当前
`RealizedScheduleFacts` 的编译产物语义迁移为 `CompiledScheduleConstraints`：

- `fixed_schedule_estimate` 可以消费足够完整的 compiled constraints；
- `order_policy="realized"` 保留给未来 profiler/trace 直接观察到的顺序；
-没有 trace 时不创建伪造的 `RealizedScheduleTrace`；
- TileSight model-best/worst 永远不写回 compiled 或 realized facts。

Phase 0 必须完成旧 order policy 的来源审计和迁移：

| 旧记录的证据来源 | vNext 归类 | 处理 |
|---|---|---|
| lowering、generated CUDA、binary metadata | `fixed` 或 `best_effort` compiled constraint | 能证明唯一 program order 时为 `fixed`，否则为 `best_effort` |
| CUPTI/Nsight/明确的人工 trace annotation | `realized` trace | 保留 observation provenance 与时间戳 |
| TileSight best/worst search | model evidence | 不迁入 compiled/realized 类型 |
| 来源缺失或混合 | unknown + migration diagnostic | 禁止静默迁移为 `realized` |

迁移审计至少搜索源码、fixture、JSON schema 和 calibration metadata 中所有
`order_policy="realized"`/`RealizedScheduleFacts` 使用点。来自 lowering 的旧 `realized` 必须改为 `fixed`；不能
证明来源或固定顺序的记录不得猜测，必须拒绝该字段迁移或降级为 unknown。

## 10. AnalysisPlanBundle 与 AnalysisFactView

拟议 bundle：

```python
AnalysisPlanBundle(
    semantic=KernelPlan,
    derived_evidence=(...),
    physical=PhysicalExecutionOverlay | None,
    schedule=ResolvedScheduleGraph | None,
    occupancy=OccupancyEstimate | None,
    compiled_schedule=CompiledScheduleConstraints | None,
    realized_trace=RealizedScheduleTrace | None,
    diagnostics=(...),
)
```

SemanticProgramTree 是 `KernelPlan.regions + root_region_id` 的只读视图，不作为 bundle 中的重复序列化
字段，确保同一 semantic topology 只有一个事实源。`schedule` 是 resolver 的派生结果，可以重新生成，但
因为它直接改变 component/backend 输入，其内容、resolver version 和 accepted hint 都进入 `facts_digest`。
physical overlay 只保存 binding candidates；accepted `SemanticPhysicalBinding` 只保存在 ResolvedScheduleGraph。
旧的 bundle-level `PhasePhysicalBinding` 在兼容期作为 resolved bindings 的只读投影视图，不再成为独立事实源。

`facts_digest` 覆盖所有会改变 component/backend 输入的 observed/derived/physical/schedule fact 和 accepted
hint，不覆盖 diagnostic 文案、stage duration 或 model output。bundle 构造对 nested collection 做 defensive
copy/immutable freeze；持久化使用严格 tagged codec，decode 时重新计算 digest 并运行四项 postcondition。

`AnalysisFactView` 新增稳定查询：

```text
regions(...)
expressions(...)
accesses(...)
domains(...)
controls(...)
operations(...)
phases(...)
bindings(...)
evidence(...)
```

当前依赖 `phase.work.engine` 的 `phases(resource=...)`、`resource_sequence(...)` 查询需要迁移为：

```text
requested_resource(...)
realized_resource(...)
cost_resource_evidence(...)
```

三者不得混为一个字符串。

## 11. Workload component 与 cost composition

现有 component registry 和四步合同保留：

```text
facts
  -> candidate
  -> workload key
  -> calibration observation
  -> context-bound CostEvidence
```

### 11.1 Component 不再依赖 family 或 graph engine guess

component matcher 读取 operation、expression、access、domain、control 和 physical binding。例如：

- contraction component：primitive + free/reduction domain + tile/physical instruction；
- SFU component：typed expression DAG + dependency chain + logical multiplicity；
- reduction component：reducer/domain + physical topology；
- copy component：access bytes/domain + requested/realized transport；
- RNG component：init/generate/state dependency + algorithm fingerprint。

component 以 ResolvedScheduleGraph 的 phase 为 cost target，并通过 phase refs 查询 semantic/physical facts。
physical overlay 缺失时，resolver 产生 binding-unknown 的 partial phase；component 只能选择其 schema 明确允许的
semantic/capacity fallback，不能假装 realized transport 或 actor 已知。

### 11.2 一个 phase 的多资源 demand

inline elementwise phase可以同时获得：

```text
LD/ST service
CUDA-core service
SFU service
L2/DDR demand
completion latency
```

CostComposer 继续独立组合 evidence；component 不直接构造 TileSight object。相同 timing component 同优先级
冲突仍然 unresolved，不平均。

### 11.3 Aggregate workload

只有 calibration schema 明确定义 aggregate workload，且 target phase/region/dependency pattern 与 observation
完全匹配时，才允许一条 evidence 覆盖多个 phase。aggregate evidence 不改变 graph，也不能用于绕过未知
dependency。

### 11.4 Capacity fallback

capacity fallback 保留，但报告必须明确：

```text
structural_complete=True
cost_fidelity=capacity_only
physical_attainability_validated=False
```

该结果是 achievable resource bound，不是 realized implementation prediction。

## 12. TileSight backend

TileSight bridge 仍只消费 adapter-owned plan 与 cost evidence。vNext 需要显式声明 backend capability：

```python
BackendCapabilities(
    graph_schema=...,
    supported_regions=(...),
    supports_nested_periodic=...,
    supports_multi_native_region=...,
    supports_symbolic_trip_count=...,
    supports_persistent_work_assignment=...,
)
```

lowering 规则：

1. ResolvedScheduleGraph 不因 backend 限制而改写；
2.可以证明等价的 inline/unroll/macro lowering 保存 proof 和 ID mapping；
3.无法支持的 region 返回 stable unsupported diagnostic；
4.已经完成的 semantic/schedule/physical facts 随 report 返回；
5. best/worst/fixed/realized order policy 继续分开；
6. first/steady/drain 从 region structure 和 cost evidence 计算，不由 kernel family 名补齐；
7. grid/wave/persistent work assignment 与 CTA 内 graph 分层组合。

lowering 后仍未知的 warp scheduler interleaving、resource contention、cache/stall 和 achieved throughput 由
TileSight search、calibration 或 unknown 表达，不能重新包装成 PhysicalExecutionOverlay fact。

## 13. Status、coverage 与错误边界

### 13.1 Coverage 维度

vNext 至少报告：

```text
census coverage
semantic fact coverage
semantic tree coverage
physical overlay coverage
schedule resolution coverage
dependency/control coverage
physical binding coverage
backend lowering coverage
cost fidelity
```

总 `complete` 不得只依据 typed operation 数量。

### 13.2 Stage

建议 orchestration 显式区分：

```text
entry
semantic_census
semantic_facts
semantic_analysis
compilation
physical_overlay
schedule_resolution
calibration_binding
backend_lowering
model
```

是否把这些全部展示为 public stage，还是把部分作为现有 stage 的 substage，在 Phase 0 冻结；但错误
boundary 必须能定位到上述职责。

### 13.3 不允许的异常逃逸

普通 unsupported、external 或 internal failure 必须形成 `AdapterProfileReport`。至少覆盖：

```text
adapter.semantic_facts
adapter.semantic_analysis
tilelang.compile
adapter.physical_overlay
adapter.schedule_resolve
adapter.cost_resolve
tilesight.lower
tilesight.model
```

`KeyboardInterrupt`、进程终止等控制异常继续上抛。physical extraction 或 schedule resolution 失败不得像
当前 FFT 案例一样丢失已经完成的 census、KernelPlan 与 SemanticProgramTree。

## 14. Schema 与兼容策略

### 14.1 公共 API

公共函数名、文件/factory/specialization 入口、CLI request/report 通道保持不变。内部 schema 升级不要求普通
用户提供新字段。

### 14.2 Plan schema

`KernelPlan`、`SchedulePlan`、`AnalysisPlanBundle` 使用新的主 schema。旧序列化 artifact 不静默当作 vNext
输入：

-只用于展示/归档时可以保留旧 reader；
-需要参与模型时必须通过显式、可审计 migration；
-无法补全 access/domain/region/control 的旧 plan 不得被标为 vNext complete。

旧 `RealizedScheduleFacts` 必须按 provenance 迁移：来自 compiler/lowering 的记录进入
`CompiledScheduleConstraints`；只有明确的 profiler/trace observation 才能进入 `RealizedScheduleTrace`。来源不明
时拒绝迁移为 realized。

### 14.3 Component 与 calibration

component 声明可消费的 fact schema。已有 calibration pack：

- workload key 语义未变化且可以证明 projection 等价时，允许 versioned compatibility projector；
- key 中 work amount、transport、topology 或 context 语义变化时，必须升级 component/key schema；
-不允许只为继续命中旧 pack 而丢弃 vNext facts；
- migration/projection 进入 cost evidence provenance。

compatibility projector 在产生 exact calibration match 前必须经过三道防护：

1. schema major version 不同，直接拒绝；projector 不能跨越不兼容的 key 语义。
2. actual workload 的任何 required/discriminating feature 缺失，或与 projector 的显式假设不一致，直接拒绝；
   例如不能给未知 `dependency_depth` 填默认值后宣称等价。
3. projection confidence 低于注册项阈值（初始默认 `0.8`），禁止 exact match，降级到 capacity/unknown cost；
   该降级不是 calibration 命中。

每个 projector 注册项必须声明 source/target schema、适用假设、required feature validator、confidence 计算、
拒绝/降级原因和 deprecation timeline。strict component 可以声明 `compatibility_projector=None`，完全禁止旧
pack projection。旧 pack 到期后删除 projector，而不是无限维持隐式兼容。

calibration pack 注册边界同样属于 exact-match 契约：manifest entry 的 key/payload/validity/interpolation/projection
及所有 nested JSON 必须 defensive deep-freeze；registry 只接受 exact `CalibrationManifest`，从 `source_path`
重新加载后以 authoritative 对象而非 caller 对象生成 immutable snapshot，不调用不可信 subclass equality。
match 返回的 entry 不得暴露可变内部对象，否则 digest 不变而匹配语义漂移。

### 14.4 PrimitiveGraphOptions

兼容期保留 deprecated adapter，但转换后必须运行 executable coverage postcondition。会丢 region 的旧参数
组合直接拒绝，并提示迁移到 `GraphConstructionHints`。

## 15. 模块职责调整

| 职责 | 当前模块 | vNext 调整 |
|---|---|---|
| census | `census.py` | 保留；增加 occurrence conservation 数据 |
| semantic decode | `tilelang_decoder.py` | 拆分 expression/access/domain/control/operation visitor 或 registry |
| decoder registry | `decoder_registry.py` | 只注册真正的新 primitive semantics，不为普通 arithmetic 注册 family provider |
| semantic tree | `tilelang_decoder.py`、`primitive_graph.py` | KernelPlan 保存唯一完整 SemanticProgramTree |
| derived analysis | 当前分散 | 增加 versioned access/domain/contraction/actor analyzers |
| physical overlay | `physical_extractor.py` | 聚合 transport/reduction/region/actor/instruction evidence |
| schedule resolution | `primitive_graph.py`、`physical_binding.py` | 在 physical 后形成 resolved phase/actor/dependency；可在实施期拆出 `schedule_resolver.py` |
| models | `models.py` | schema vNext；避免继续扩大无约束 `attributes/extensions` |
| facts view | `facts.py` | 增加 typed queries，区分 requested/realized/cost resource |
| workload | `workload_models/` | matcher 改读 vNext facts；registry/composition 保留 |
| backend | `tilesight_new_api_bridge.py` | capability negotiation 与完整 region lowering |
| orchestration | `api.py` | semantic/physical/resolver boundary containment、stage artifact preservation |

是否拆新文件不作为架构 gate；职责和依赖方向才是 gate。禁止形成第二条 parallel adapter pipeline。

## 16. 实施阶段与 gate

### Phase 0：Schema 与 fixture 冻结（已完成）

工作：

-冻结 observed/derived/physical/resolved-schedule 四类信息边界；
-冻结 expression/access/domain/control/region/phase 最小 schema；
-冻结 semantic root、resolved root、hint，以及四项强制后置条件的函数契约；
-冻结 conditional branch 的 condition/true/false region 字段；
-冻结 calibration projector 的拒绝、降级与 deprecation contract；
-审计并分类迁移旧 `realized` order policy；
-为现有代表 kernel 保存 census/TIR/当前 plan 的审计 fixture。

Gate：

-本文中的所有 accepted decision 没有互相矛盾；
-每个字段有 producer、consumer、provenance、unknown 行为；
-不存在按 whole-kernel family 定义的必需字段；
-四项后置条件具有正例和故意破坏 invariant 的负例 fixture；
-projector 的 major mismatch、feature mismatch、low-confidence 三条路径分别被拒绝或降级；
-旧 order policy 使用点已有完整清单，不存在来源不明但被迁为 `realized` 的记录；
-两轮 Claude/人工设计审计已经通过，以上补充冻结后才进入 Phase 1 生产代码。

### Phase 1：Semantic Fact IR 与 SemanticProgramTree（已完成）

工作：

-实现完整 region、value DAG、access、domain、control extraction；
-构造 KernelPlan 中唯一的 SemanticProgramTree；
-实现 logical multiplicity、access canonicalization 和 contraction-domain 等 semantic analyzer；
-实现 occurrence conservation；
-输出 CandidateScheduleAction，但不形成最终 phase；
-旧 graph/model 暂不读取新 facts，避免同时改动所有层。

Gate：

-GEMM、broadcast Add、GELU、single/tiled Sum、RMSNorm、Softmax、1×1 Conv、Dropout、FFT、persistent
  Attention 都能输出可序列化 Fact IR；
-Softmax `subtract+exp` logical multiplicity 为 `16×1024/CTA`；
-Dropout RNG init/generate 均为 typed 或显式 unknown control/work fact；
-FFT 的多个顶层/native region 和 storage sync 不消失；
-tiled Sum 的 `Serial(2)` 与 Attention persistent/actor intent 均保留在 semantic tree；
-未识别 occurrence 进入 coverage，不裸丢失。

### Phase 2：PhysicalExecutionOverlay（已完成）

工作：

-聚合 lowered TIR（可用时）、generated CUDA、binary metadata 和 runtime query；
-增加 copy transport、reduction topology、instruction/control group、actor/region binding；
-保留 physical-only sync/actor 和 split/fusion candidates；
-从编译产物形成 `CompiledScheduleConstraints`，不形成 runtime realized trace；
-保留 compiled occupancy 路径；
-停止 scope-to-engine 默认猜测。

Gate：

-普通 vector LD/ST 不再标成 TMA；
-single Sum 的 CTA all-reduce topology 可审计；
-TileLang GEMM 的 SS/RS WGMMA binding 保持；
-FFT 的 physical kernel、sync/instruction groups 可以独立审计；
-Attention 的多 physical consumer group 不被二分 pattern 静默合并；
-证据不足的 transport/topology/binding 明确 unknown。

### Phase 3：ScheduleResolver 与 ResolvedScheduleGraph（已完成）

工作：

-结合 SemanticProgramTree、CandidateScheduleAction、DerivedEvidence、PhysicalExecutionOverlay 与
  CompiledScheduleConstraints；
-实现 semantic ↔ physical exact/split/fused/candidate/unknown binding；
-形成 resolved phase、actor、dependency、state/carry、pipeline buffer 和 order constraint；
-实现 nested finite loop、branch、persistent exit、multi-region 和多个 periodic annotation；
-停用选择单个 loop 后扁平化的默认路径；
-支持 physical overlay 缺失时的 semantic-only partial schedule。

Gate：

-tiled Sum 的 `Serial(2)` 保留为 resolved loop 或有等价 multiplicity proof；
-FFT 所有 semantic action 和 physical control group 均被 resolved graph 消费或显式 unresolved；
-Attention 两个 consumer actor 保持不同 identity，persistent break/work assignment 不变成 zero-cost op；
-1×1 Conv 在不使用 Conv family switch 的前提下恢复可证明的 global contraction shape；
-所有原有简单 GEMM/elementwise graph contract 仍通过；
-`ir_only` 可以返回 semantic-complete、physical/schedule-partial 的报告。

### Phase 4：Workload component 迁移（下一阶段）

工作：

-迁移 GEMM/TMA/WGMMA/capacity components；
-增加或预留 SFU chain、reduction、RNG 和 generic LD/ST component；
-迁移 `AnalysisFactView` 与 workload key；
-审计 aggregate workload 和 multi-resource composition。

Gate：

-component matcher、key、cost evidence 可以逐项审计 fact refs；
-现有 GEMM exact calibration 只在 schema 等价时继续命中；
-Softmax/RMSNorm 不再因为 logical work 丢失得到虚假的低 demand；
-Dropout 在 RNG cost 未标定时返回明确的 cost-incomplete，而不是 semantic opaque；
-capacity-only 继续被标为 bound。

### Phase 5：TileSight vNext lowering

工作：

-增加 backend capability contract；
-lower 完整 root region、多个 periodic region、nested finite region、actor、carry 和 control dependency；
-保留 ID mapping、witness、best/worst/fixed semantics；仅在未来有 trace evidence 时输出 realized；
-分层组合 CTA graph 与 grid/wave/persistent schedule。

Gate：

-官方 GEMM 端到端结果不回归；
-现有 Attention DAG contract 不回归；
-elementwise/reduction/FFT 至少得到正确结构结果；backend 不支持时返回 structure-only，而不是丢 region；
-model-best 仍不冒充 realized；
-first/steady/drain 可以追溯到 region boundary。

### Phase 6：公共入口、错误边界与迁移收口

工作：

-接入三层公共 API 和 CLI worker；
-把 Phase 0 已冻结的后置条件接入公共入口，并审计所有内部入口都不能绕过；
-提供旧 options/schema 的显式迁移 diagnostic；
-更新 user/architecture/calibration 文档。

Gate：

-普通失败不从公共 API 裸抛；
-失败前已完成的 facts/stages 不丢失；
-Python API 与 CLI report 结构等价；
-Linux 全测试、H200 结构 gate 和保留 CUPTI scope gate 通过；
-实现审计通过后才把本文合入正式架构文档。

### Phase 7：扩充 calibration 与全 TileOps 扫描

该阶段发生在架构重构稳定之后：

-按缺失 fidelity 扩充 SFU、reduction、LD/ST、RNG 等 microbenchmark；
-重新验证 RMSNorm、Softmax、Dropout 等数值；
-扫描完整 TileOps repo；
-最后再设计 multi-kernel Op 的 composition 和总延迟 scope。

Phase 7 不得反向改变 Phase 0–6 的事实边界；需要改变时必须重新进入 schema review。

## 17. 保留验证矩阵

| Case | Fact/Semantic tree gate | Resolved schedule gate | Physical gate | Cost/backend gate |
|---|---|---|---|---|
|官方/TileOps GEMM | access、matmul、loops | producer/consumer pipeline | WGMMA、transport、occupancy | exact calibration、II/grid |
| broadcast Add | value/access/broadcast | inline phase | vector LD/ST | multi-resource phase |
| GELU-erf | typed SFU expression | finite graph | LD/ST | SFU fidelity |
| Sum single | reduction domain | reduction dependency | CTA topology | reduction component |
| Sum tiled | nested serial domain | loop/carry | topology | trip count/grid |
| RMSNorm | rsqrt/reduction/access | multi-phase finite graph | transport/reduction | capacity/exact fidelity |
| Softmax | `block_m` logical multiplicity | reduce/SFU chain | transport/reduction | SFU/reduction evidence |
| 1×1 Conv | access/contraction axes | GEMM pipeline | WGMMA | generic contraction cost |
| Dropout | RNG state/generate | dependency-complete graph | LD/ST/RNG fingerprint | explicit incomplete或RNG cost |
| FFT | multi-region/control | full nested graph | single compiled kernel binding | RegionIR/structure-only |
| persistent Attention | control/actor/domain | dual actor/persistent loop | 3-way groups、SS/RS | DAG/grid/first-steady-drain |

数值 gate 始终比较相同 scope：CUPTI device kernel duration 对模型 `kernel_body`；Op preparation、host launch
和多-kernel total 单独报告。

## 18. 已决定事项

以下事项已经通过两轮设计审计，作为 Phase 0 的输入边界：

1. 不引入 whole-kernel classifier；
2. SemanticProgramTree 覆盖 semantic TIR 中完整 executable structure；
3. periodic 是 region annotation，不是筛选 graph 的入口；
4. semantic scope 不决定 realized copy transport；
5. value、address、domain 和 control 使用 typed facts；
6. observed fact、derived evidence、physical overlay、resolved schedule 和 model evidence 分层；
7. resolved phase topology 在 physical binding 之后、cost recognition 之前确定；
8. workload component 不修改 dependency；
9. actor identity 与 role 分离；
10. unsupported/unknown 保持可观察；
11.公共 API 不因内部 schema 升级而改变；
12.实现完成前不修改正式架构文档来宣称 vNext 已落地。
13. lowering 后仍未知的 runtime interleaving、cache/stall 和 achieved throughput 不伪装成 physical fact。
14. compiled constraints 与 runtime realized trace 使用不同类型和 order policy。

## 19. 设计审计结论

两轮审计逐项检查了事实纯度、拓扑唯一源、candidate → physical → resolved 的因果顺序、phase grouping、
domain/layout/lane 分层、transport/cost 解耦、control taxonomy、partial physical extraction、provenance、
calibration compatibility、backend capability、compiled/realized 用词与验证矩阵。结论为设计通过，可以进入
Phase 0；逐项论证保存在
[`architecture-vnext-audit-response-cn.md`](architecture-vnext-audit-response-cn.md)。

审计提出的四项实施前防护已经合入本文：

1. 四项强制后置条件在 Phase 0 冻结，并要求正反 fixture；
2. calibration projector 增加 major-version、workload-feature、confidence/deprecation 防护；
3. order policy 按 evidence provenance 迁移，`realized` 只保留给 trace；
4. ControlFact 增加 conditional branch 的 condition/true/false region 字段。

Phase 0 的字段命名、序列化细节和 validator API 已经由 schema contract、实现报告和独立审计冻结；Phase 1–3
在该合同上完成实现。后续 Phase 4–6 不得重新模糊已经验收的 semantic/physical/resolved 边界。

## 20. 合入正式设计文档的条件

当前进度为 Phase 0–3 已完成，Phase 4–6 待实施；因此以下合入条件尚未全部满足。

只有同时满足以下条件，才把本文内容合入 `architecture-workflow-cn.md`：

- Phase 0 的 schema decision 已审计并记录；
- Phase 1–6 的代码和 migration 已完成；
-保留验证矩阵中的结构 gate 全部通过；
-现有 GEMM/Attention 数值与 contract 没有无解释回归；
-公共 API/CLI/error contract 通过；
-实现审计确认文档字段、代码类型和序列化 schema 一致；
-未实现或延期能力明确留在 issue/roadmap，不写成当前能力。

合入后应执行：

1. 用实现中的最终名称和 schema 更新正式架构文档；
2. 更新用户指南中可观察的 coverage/fidelity/diagnostic；
3. 更新 calibration 指南中的 vNext workload key 与 compatibility；
4. 将本文移入 archive，并在开头链接最终合入 commit；
5. 保留问题台账作为证据索引，而不是第二份架构说明。

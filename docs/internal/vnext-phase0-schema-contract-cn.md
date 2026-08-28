# vNext Phase 0 Schema Contract

状态：`frozen / Phase-1-amendment-1.23-independent-review-03-passed`  
Schema：`1.23`

本文是 Phase 0 的代码契约索引。权威类型和 validator 位于
`tilesight_for_tilelang.vnext_schema`。它冻结 producer、consumer、provenance、unknown
语义及后置条件，但不表示 Phase 1–3 已经实现。

Phase 1 amendment（schema `1.17`）：真实 TileOps FFT semantic TIR 包含静态 `range(0)` 的第二顶层 native
region。finite loop 的 `trip_count` 因而允许零但仍禁止负数；zero-trip region 必须保留在完整 semantic tree 与
occurrence ledger 中，但 logical multiplicity analyzer 不为其生成正工作量 evidence。该修订按本文第 9 节流程先更新
schema、fixture 与正负例，再继续 producer 实现，不把 region 删除或伪装成 unknown。

Phase 1 amendment（schema `1.18`）：真实 persistent Attention 使用 `T.alloc_barrier`，在 semantic TIR 中表现为
`shared.barrier` buffer scope。`SemanticBufferScope` 增加 `barrier`，仅表示源码可观察的 barrier storage；它不预先声明
lowering 后的 physical barrier group，后者仍由 Phase 2 overlay 负责。

Phase 1 amendment（schema `1.19`）：`SemanticAxisFact` 增加 open-string `binding_tag`，保存 semantic TIR 显式的
`blockIdx.x/threadIdx.x` 等 binding identity。`kind` 仍表示分类，tag 不证明 lowering 后的 physical block/thread
allocation；非 binding axis 禁止携带该字段。

Phase 1 amendment（schema `1.20`）：semantic buffer scope 增加 `scalar_state`，对应 TIRX `local.var`，不再与
普通 local tensor 合并。同一 semantic loop 内该 scope 的可证明 read/write 可形成 `SemanticStateCarryFact`；规则按
scope/access/region 事实工作，不按 `gi_*` 等变量名工作。

Phase 1 amendment（schema `1.21`）：`ControlFact` 增加 open-string `control_identity`，保留
`tl.mbarrier_wait_parity`、`tl.named_barrier_arrive`、`tl.fence_proxy_async` 等原始 primitive identity；`kind`
继续提供稳定分类，component registry 使用 identity 扩展具体语义，不能从 source text 反推。

Phase 1 amendment（schema `1.22`）：`BufferAccessFact` 增加 observed `region_shape` 与
`enclosing_axis_ids`。前者区分 staged slice 与完整 buffer，后者保存 access 所在的 semantic logical
axes；两者都直接来自 semantic TIR/TLOpBuilder，不承载 lane/thread lowering 结论。该字段使兼容投影和
后续 cost projector 能在不猜测传输 footprint 的情况下工作。

Phase 1 amendment（schema `1.23`）：`SemanticStateCarryFact` 必须保存唯一 `state_buffer_id`、非空
`source_write_access_ids` 与 `target_read_access_ids`，validator 逐 endpoint 验证同 buffer、读写 mode 与 loop
包含关系；`ActorIntentEvidence` 保存产生候选角色的 control/mode-expression 证据并保持 `symbolic`，不把
`set_max_nreg` 伪装成 observed actor；`MmaLoweringPolicyEvidence` 保存版本化 TileLang lowering policy 对
instruction、warp tile、thread axes/count 的 exact 选择，供迁移投影消费，但仍等待 Phase 2 physical verification。
1.22 及更早的 serialized vNext payload 没有发布兼容承诺，公共 decoder 明确以
`VNEXT_SEMANTIC_SCHEMA_MISMATCH` 拒绝，而不是静默补默认值。

## 1. 唯一依赖方向

```text
Census occurrence
  → KernelPlan（observed semantic facts 的唯一 owner）
      └→ SemanticProgramTree（由 KernelPlan 派生的只读 region-tree view）
  → DerivedEvidence + CandidateScheduleAction
  → PhysicalExecutionOverlay + CompiledScheduleConstraints
  → ResolvedScheduleGraph
  → workload components / TileSight backend

Runtime trace → RealizedExecutionTrace（独立的未来输入）
```

cost、calibration 和 backend 不得反向改写 semantic、physical 或 resolved topology。
`AnalysisPlanBundle` 是最终 vNext 容器契约，不是一条与现有 pipeline 长期并行的新产品路径。

## 2. Semantic facts

所有 semantic fact 都只能来自 `semantic_tir`，持有 stable ID、source、source reference 和 census
occurrence ID。推导事实、lowering 事实和用户 hint 不得写入这一层。

| Schema | 主要信息 | Unknown/partial 规则 |
|---|---|---|
| `SemanticAxisFact` | extent、axis kind、parent axis | extent 可 symbolic；kind 可 unknown |
| `SemanticBufferFact` | shape、dtype、scope、role | role/scope 不确定时显式 unknown |
| `SemanticLaunchFact` | semantic grid/block | 只保存 TIR 显式 launch，不猜 lowering 后 block |
| `ValueExpressionFact` | value/address/predicate AST node、opcode、dtype、typed expression class、operands、typed BufferLoad access leaf | 未识别 opcode 仍保留 node，但 expression class 为 unknown 时不能声明 complete |
| `BufferAccessFact` | buffer、read/write、indices、value/predicate、requested transport | transport 未显式指定则为 `None` |
| `LogicalDomainFact` | axes、shape、logical mapping、semantic refs | 不保存 lane/thread/warp 信息 |
| `LayoutMappingFact` | logical domain、closed layout kind、open versioned identity、tile、mapping expression | kind unknown 时不得 complete；不引用 lowering evidence |
| `SemanticOperationFact` | typed call identity/side effects、region、domain、expression/access/control refs、`PrimitiveCallPayload` | kind 可 opaque，不能按 composite 名称分类；opaque call 必须保留 identity |
| `SemanticAnnotationFact` | annotation key、target facts、typed value expressions/literal | semantic 扩展不能塞入无类型 attributes dict |
| `ControlFact` | token、barrier、branch、break 等控制语义 | branch 必须有 predicate 和结构引用；persistent break 必须指向 loop |
| `SemanticRegionFact` | 单根 region tree、parent/children、operation/control ownership | 未识别 region 仍保留 children |
| `SemanticLoopFact` | axis、static count 或 dynamic count expression、pipeline stages、persistent/work assignment、exit controls | persistent loop 可由 work assignment/exit 定界；finite/pipelined count 必须明确 |
| `SemanticStateCarryFact` | loop-carried state 及 source/target/value | 不由 workload classifier 补写 |
| `ExplicitDependencyFact` | source/target semantic fact、kind、token expressions | 只记录 TIR 中可证明的显式依赖 |

`PrimitiveArgument/PrimitiveCallPayload` 用 name/role/value/fact/result refs 保存 extensible primitive 参数；
semantic operation/expression 不提供可承载语义的任意 `attributes` 字典。

`OccurrenceDisposition` 对每个 census occurrence 做且只做一次归类。fact 与 disposition 的引用必须双向一致；
unrecognized executable 使用 `opaque_executable`，不得静默丢弃。
`kind="opaque"` 的 operation 不能藏在 `decoded_operation` disposition 中。load 由
`expression_class="load"` 表达并强制引用 readable access leaf；opcode 仅保存 identity，不承担脆弱的分类职责。
expression operand 与 load→access-index 联合形成有向无环图；load 只能是 value root，access index/value/predicate
必须分别引用 address/value/predicate root。axis/buffer/dependency/control/region/operation kind 使用 schema-versioned
vocabulary，无法识别时进入显式 unknown/opaque 并使 coverage partial。

## 3. Derived、candidate 与 hint

- `DerivedEvidenceRecord`：版本化 analyzer 根据 input fact IDs 产生的 logical multiplicity、access canonicalization、
  contraction domain、actor intent、dependency/completion 等 typed payload，带 producer/version/confidence，但不能修改 KernelPlan。
- `CandidateScheduleAction`：semantic facts 的候选执行动作；它不是 phase。split/fusion 只能在拿到
  physical binding 后由 resolver 决定。
- `PhaseGroupingEvidence`：多个 candidate action 合并为一个 phase 的 typed proof，保存每个 action、semantic/derived
  support、rationale、producer/version/source，并参与 consumed/unresolved conservation。
- `GraphConstructionHint`：用户或前端给出的可审计建议。hint 必须经接受/拒绝流程进入
  `AcceptedGraphConstructionHints`；它不属于 observed semantic facts。
- `unresolved_semantic_fact_ids`：尚不能形成 action 的 executable semantic fact 必须在此显式保存。

hint kind 使用关闭词汇；resource-order hint 使用 typed resource、policy 和 ordered targets，其他 hint 不得携带这些
字段。Derived payload 使用关闭 union；除 unknown 外，record input facts 必须与 payload 实际引用的 fact refs 精确
相等，不能携带未使用的 padding input；unknown payload
不得进入 complete resolution；每个 payload 还验证 multiplicity、axis disjointness、dependency distance 与 completion
unknown 等内部不变量。diagnostic/source details、semantic literal、stage/report 与 codec numeric leaf 只允许 strict
JSON-like 数据；NaN/Infinity 在构造、report validation、encode、decode 和最终 JSON serialization 均拒绝。report
validation 必须以一次 walk 同时检查原始 dataclass/mapping/sequence graph 并生成 canonical JSON snapshot；strict
report 路径不得再调用宽松 converter。所有 public-report 可达 mapping/sequence 必须在各自构造期 defensive-copy/freeze，
只接受 plain trusted containers；set/object/non-string key 或行为不一致的 Mapping subclass 不得被转换成看似合法 JSON。
artifact hash 使用 `str -> str`，analysis provenance 使用 `stage -> artifact -> str` 的专门契约。公共 encoder 拒绝 bundle 或 nested
dataclass 子类，保证任一成功输出都能由同版本 decoder 重建。

## 4. Physical overlay

| Schema | Producer | 关键边界 |
|---|---|---|
| `PhysicalCheckpoint` | lowered TIR/CUDA/SASS/metadata extractor | 每个 checkpoint 独立声明 covered/uncovered semantic regions |
| `PhysicalLaneMappingEvidence` | versioned lowering/codegen extractor | 引用 semantic layout 和已有 semantic axes；axis 唯一，lane count/vector width 为正；不回写 layout |
| `SemanticPhysicalBinding` candidate | physical extractor/binder | overlay 中只保存 candidate/unknown；必须引用 semantic 与 physical IDs |
| `PhysicalExecutionOverlay` | checkpoint aggregator | instruction/control/thread/unknown group 共同参与 conservation；完整保存 transport/reduction/allocation/register/occupancy evidence |
| `CompiledScheduleConstraints` | lowering/codegen/binary analysis | stable ID；只允许 `fixed`/`best_effort`，且必须有 artifact/compiler provenance |
| `RealizedExecutionTrace` | runtime profiler | 非空 observation；只允许 `realized` + 可重放 provenance；时间戳 finite/non-negative/monotonic；显式 partial/complete coverage |

`PhysicalUnknownGroup` 表示“编译产物中确实存在、但 extractor 尚不能分类的 physical group”，并保存
compiled-kernel owner、reason 和 provenance。它不是忽略集合，仍必须被 resolved graph 的 unknown 集合接住，
且不能与其他 physical group 类别重名。thread group 也参与 conservation：必须通过 actor-scope accepted binding
进入 actor，或显式 unresolved。

instruction/control/thread kind、transport/direction 和 reduction topology 使用 schema-versioned vocabulary，并在
构造期验证。当前 vocabulary 不能表达的新后端事实先进入 `PhysicalUnknownGroup`/partial；扩展 vocabulary 时必须同步
升级 schema、codec 和正负 fixture。complete physical overlay 不得包含 unknown transport/direction/topology、
unknown allocation/register policy 或未决 occupancy。
complete physical overlay 还必须至少包含 compiled kernel、physical launch、schedulable execution group 和 thread
group；空 overlay 不能作为 complete sentinel。

binding 的两侧都不得为空，并按 `scope` 做目标类型检查：`action` 指向 candidate action，`access` 指向
buffer access，`control` 指向 control，`actor/region` 指向 semantic region；物理侧也必须落入对应的
instruction/control/thread/unknown group 集合。overlay candidate 与 accepted binding 使用不同 ID。accepted binding
必须引用一个或多个 candidate，且其 scope、semantic 端点和 physical 端点必须恰好等于这些 candidate 的合并结果；
每个 candidate 只能被一个 accepted binding 消费，或显式进入 unresolved 集合。只要 phase 同时含 action 与 physical
group，每个 action 都必须由 action-scope binding 映射，每个 physical group 也必须由该 phase 的 binding 覆盖。多个
action 无 fused physical binding 时必须引用覆盖恰好同一组 action 的 `PhaseGroupingEvidence`。derived grouping support
只来自 typed payload 实际引用字段；validator 按 rationale 要求 action 声明顺序有向可达或由唯一 producer root
有向覆盖整组 action、所有 action 共同拥有的同一个 loop/axis，或单个 candidate 自身覆盖整组 action并映射到
单一 physical endpoint。proof union、弱连通、共同祖先/origin 交集、padding input 和 root-only phantom action 均不是
relational proof。fusion 与 accepted binding 只接受正置信度 `candidate`；`unknown` candidate 不能被提升为已接受物理事实。

## 5. Resolved graph

`ResolvedScheduleGraph` 同时保存：

- 单根 `ResolvedExecutionRegion` tree；
- actor、phase 和 dependency；
- `PeriodicRegionAnnotation`（只作为 region annotation，不替代完整 root topology）；
- consumed/unresolved candidate action；
- consumed/unknown physical group。

resolved 对象只引用前层 stable IDs，不复制 semantic operation/control subtree。所有 owning fact/artifact ID 在 bundle
内全局唯一，且所有 owning/stable/producer/resolver/occurrence/reference ID 都必须非空、whitespace-normalized。每个 phase 必须属于且只属于
一个 resolved execution region；一个 physical group 不得被多个 phase 重复消费。
resolver 接受的 exact/split/fused `SemanticPhysicalBinding` 保存在 resolved graph，并引用 overlay candidate/input
evidence；overlay candidate 只能是 candidate/unknown，不能直接充当 accepted binding。binding 具有 typed scope，
并对 exact/split/fused 执行 cardinality 后置条件。每个 candidate 与 accepted binding 均需被唯一消费或显式 unresolved。

complete resolved graph 中的 `PeriodicRegionAnnotation` 必须引用真实 semantic loop，并提供正数 stage、位于目标
region 内的 boundary anchor phase，以及非空 selection evidence。动态 iteration count 必须引用整数 value
expression；iterations/expression 和 stages 必须与 authoritative semantic loop 完全一致。只把某个自由字符串
region kind 写成 `loop` 不能建立 periodic 语义。没有 complete physical overlay 时，resolved coverage 最高只能为 partial。

`CompiledScheduleConstraints` 是 resolver 输入，只能引用 candidate action、semantic dependency/control 和 physical
group/thread group，不得反向引用尚未产生的 resolved phase/actor/dependency。`RealizedExecutionTrace` 引用 resolved
phase，因此没有 resolved graph 时必须拒绝。
compiled constraint source 除合法 kind 外必须包含 artifact `source_ref` 与 `extractor_version`；每个 compiled constraint
必须产生唯一 `ResolvedCompiledConstraintWitness`，fixed 输入顺序必须精确投影为 phase 顺序；best-effort 必须记录 selected
outcome、显式列出非空参与输入并覆盖恰好同一组 projected phase，且 supporting dependency/binding 必须与输入相关。
resolved resource order 的 resource/policy 也使用关闭词汇，并要求非空且唯一的 phase/evidence。

resolved dependency 的 evidence 不是宽泛 ID bag：explicit/derived proof 必须匹配 kind、semantic endpoints、phase ownership
和 iteration distance；普通 access proof 只证明 distance-0 的同 buffer RAW/WAR/WAW；physical control 必须位于 source
phase，并定向 paired 到 target phase。loop-carried dependency 必须有 typed distance proof 且处于共同 verified loop；
physical loop-control 必须由目标 region 的直接/后代 phase 消费，不能跨 sibling 借用。

resolved state 必须含 owning phases、semantic facts 和 typed state-derivation/semantic-carry evidence，所有 phase
属于 state region 子树；semantic fact 不能自证。carry 只能由 typed `SemanticStateCarryFact` 证明，不能借用普通
dependency；endpoints 必须属于引用 state 的 owning phases，逐 endpoint 证明同 buffer 的 source write/target read，
可选 source/target control 也必须分别由对应 phase 持有，并把 semantic carry 的 loop origin 对齐到 endpoints 共同的
verified resolved loop；pipeline buffer 必须逐 producer/consumer phase×buffer 验证 write/read。空对象、union 中仅一个
owner 满足或任意 evidence ID 都不能建立这些 artifact。

## 6. `AnalysisPlanBundle` 与 digest

Bundle 包含 semantic、derived、candidate、accepted hints、physical、compiled constraints、resolved 和 optional
realized trace。Bundle 构造时对所有 nested mapping/sequence 做 defensive copy 与 immutable freeze；`facts_digest`
覆盖所有事实字段，但排除各层 diagnostics，因此同一事实集合不会因日志文字变化而换 identity，调用方也不能在
构造后通过修改 nested dict 让事实与 digest 漂移。

所有 owning 容器同时检查父字段的 dataclass member type；不能把 control group 塞入 instruction group tuple 后借助
tagged codec round trip 冒充合法对象。
公共 boundary 还递归检查全部 dataclass field annotation；嵌套 payload/source 不能靠替换成另一种 dataclass 绕过。
`CandidateScheduleAction` 至少有一个 semantic origin，`ResolvedPhase` 至少有 candidate-action 或 physical-group
origin，空 action/phase 不能注入 complete topology。

公共边界必须调用 `require_valid_vnext_bundle`；不能只返回 validator 报告后继续执行。
持久化使用 `vnext_codec` 的严格 tagged codec：类型和字段集合必须精确匹配，decode 会重新计算 digest，并默认运行
全部公共 postconditions。公共 encoder 同样在持久化前强制 postconditions；只有测试 fixture generator 的私有路径
可以故意编码负例。

## 7. 强制后置条件

1. `validate_kernel_plan_purity`：schema/source/provenance、全局 reference、单根结构和 census conservation。
2. `validate_no_topology_duplication`：semantic 与 resolved tree 的 reachability、single ownership、single phase owner。
3. `validate_domain_layout_physical_separation`：logical → layout → physical 的单向引用。
4. `validate_graph_completeness`：从 executable semantic fact 开始，逐层验证 candidate、physical、resolved
   均被 consumed 或显式 unresolved/unknown。

所有 Literal/coverage/order/binding/loop/periodic contract 都有运行时检查，不依赖 type checker。任何 error
diagnostic 或输入 stage 的 failed coverage 都使 bundle `valid=False/effective_coverage_state="failed"`；包含
opaque/unresolved/unknown 的层不得自称 complete。

输入各层已经携带的 diagnostics 与 validator 新生成的 diagnostics 使用同一公共拒绝路径；producer 写入的 error
不能被后续 validator 忽略。`FactSource.kind/confidence` 和 `Diagnostic.severity/category` 均在构造期做运行时检查。

## 8. Calibration projector

`WorkloadKeySchemaContract` 声明 schema ID 和全部 discriminating features；权威
`WorkloadKeySchemaRegistry` 将 registry identity/version/digest 绑定到 schema ID→feature-set 唯一映射。
`CompatibilityProjectorSpec` 必须声明 source/target schema、required features、结构化 assumptions、confidence
evidence inputs、阈值、expiry 以及权威 registry identity/version/digest。validator 会实际执行 assumptions，并从证据计算 confidence；调用方不能直接填一个
最终 confidence。

Schema identity 同时支持 `1.7` 与 `component_family/v1`。registry binding、family 或 major 不一致、任一 discriminating feature
未受 required-feature equality/assumption 约束、assumption 失败、证据缺失或过期时均拒绝 exact calibration。

manifest/entry 的 key、payload、validity、interpolation、projection 及 nested JSON 均 defensive deep-freeze。
registry `register()` 只接受 exact manifest type，从 `source_path` 重新加载，并只从 authoritative reload 保存
immutable snapshot；不得调用 caller/subclass equality 或复制 caller entries；
match 返回的 entry 不得允许调用方在 digest 不变时修改 exact-match 语义。

## 9. 唯一迁移路径

Phase 1 不新增第二套 decoder：现有 semantic stage 被替换为 `KernelPlan` 的唯一 producer。迁移期现有
`models.AnalysisPlanBundle` 只允许作为 read-only regression fixture 和兼容输入；公开 API 的兼容输出必须由新
`AnalysisPlanBundle` 单向投影得到，不能继续独立解码。Phase 2、3 只在同一个 bundle 上依次添加 overlay 与
resolved graph。完成兼容窗口后删除旧 producer。

冻结策略：Phase 1 若证明 schema 缺字段，必须先修改本文、schema version、正负序列化 fixture 与迁移审计，
再开始实现；不允许在 analyzer 内用无类型字典绕开契约。

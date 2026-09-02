# TileOps 全仓扫描后的系统整改计划

> 版本：v0.4（根据三轮独立设计审阅修订）
>
> 状态：独立设计审阅 `DESIGN PASS`；扫描基线冻结，允许从 Stage R0 开始系统实施
>
> 输入证据：TileOps revision `95ba6cae78856ec2f610535fde3d44df198d39e8`；226 个静态 kernel class；1901 条官方 smoke dispatch；191 个 production class IR-only report；231 行 specialization matrix
>
> 核心纪律：全仓扫描只观察、只记录，不在扫描过程中做任何 hotfix；问题并集稳定后再实施公共机制

## 1. 目标、范围和非目标

本轮整改以 concrete kernel specialization 为分析单位，不以 Op 为分析单位。目标不是分别修补 141 个 partial、23 个 failed 或 28 个 entry-unavailable case，而是从全仓证据中提炼最少且可审计的公共抽象，使 TileLang semantic facts 能稳定 lowering 为 TileSight official DAG request。

整改后的主因果链固定为：

```text
TileOps private integration provider（只负责发现具体 PrimFunc）
  → SemanticProgramTree
  → OperationFactBundle（Domain / Access / Demand / Histogram）
  → CandidateScheduleAction + typed dependency proofs
  → ResolvedScheduleGraph（phase / edge / periodic / order constraints）
  → PhaseWorkProjection + component/resource declarations
  → ResourceOrderConstraint + pipeline-release binding
  → LoweringRequest + calibration bindings
  → TileSight official API
  → model outcome + scheduler witness
```

非目标：

- 不按 kernel、Op、Python class、module、fixture 或 family 名称路由 production 语义；
- 不在扫描期间修改 production source、expected count 或 diagnostic 来“做绿”；
- 不用完整 kernel CUPTI 时间拟合 phase cost；
- 不把多 kernel Op 的第一个 kernel 时间当成 Op 总时间；
- 不在本轮提供 Op aggregate latency；
- 不为 unresolved `call_extern`、不可分离 compound entry 或未知表达式伪造 DAG/cost；
- 不从 lexical sequence 直接推导数据依赖；
- 不把 control guard 或互斥分支直接解释为 temporal edge；
- 不用默认零成本、默认 phase、默认 resource order 跨过缺失事实；
- 不复用 legacy GEMM/attention profile path 来补齐 official DAG request。

## 2. 冻结基线与扫描纪律

### 2.1 结果基线

| 结果 | 行数 |
|---|---:|
| numeric complete | 3 |
| IR-only complete | 1 |
| IR-only partial | 141 |
| IR-only failed | 23 |
| entry unavailable | 28 |
| not evaluated | 35 |

主要 class-level diagnostic incidence：Work incomplete 133、pointwise 非单射地址 81、structural policy unregistered 78、未知 expression effect 59、semantic incomplete 59、opaque Work 59。

扫描前 production freeze manifest 为 `docs/manifests/tileops-scan-production-freeze-stage7.json`，聚合 digest 为：

```text
e713de414ed5d617d9a50d83908bf083e1b180cdaf921483bfda1769f433cef4
```

在本设计通过独立审阅前，任何 production source 变化都使扫描证据无效。允许修改的只有扫描工具、manifest、观察报告和本计划。

### 2.2 扫描期间的唯一行为

扫描工具可以：

- 枚举 kernel class、Op 到 kernel 的发现关系和 concrete specialization；
- 捕获真实 dispatch、PrimFunc/TIR hash、entry surface 与环境身份；
- 对 concrete TIR 检查 unresolved `call_extern`；
- 运行现有 public adapter 并记录所有层级状态、diagnostic 和可用 numeric result；
- 对 numeric-complete specialization 做同 scope CUPTI 计时；
- 生成问题并集与复现索引。

扫描工具不可以：

- 修改 registry、catalog、decoder、topology、Work 或 cost 逻辑；
- 按 case 新增 selector、过滤器或 fallback；
- 变更 expected phase/edge/count；
- 用异常日志文本反向决定稳定 error code；
- 把 unavailable/not-evaluated 自动降格为 unsupported；
- 把 source grep 的 extern 候选当成 concrete TIR 已存在 extern。

任何扫描期间发现的潜在修法只写入 issue union，不进入 production code。系统修改从 Stage R0 后单独开始。

## 3. 统一事实、层次状态和守恒原则

### 3.1 单一事实来源

semantic extraction、schedule reasoning、Work projection 和 cost key 必须消费同一组 versioned facts：

```text
SemanticProgramTree
├── Region / Sequence / Loop / Branch / Actor
├── PrimitiveCallOccurrence + CallSurface + CallEffectSet
├── ValueExpression
├── Buffer + BufferAccess + AddressMap
├── LogicalIterationDomain
├── ExplicitDependency / Carry / Event / Barrier
└── Provenance
```

禁止 topology、Work、cost 各自维护第二套 AST matcher 或地址识别逻辑。后端组件只能投影这些事实，不能重新猜测源码语义。

### 3.2 分层失败，不允许状态洗白

```text
kernel entry unavailable
  → entry disposition，不进入 semantic

事实树可建但有未知 call/effect/expression/access
  → semantic partial + opaque fact

operation facts 完整，但调度动作、依赖或 periodic 证据不闭合
  → schedule partial

schedule 闭合，但 phase 所属 operation 的 exact Work 不完整
  → work partial

request 完整但 calibration 缺失
  → cost partial

工具崩溃、违反内部合同或不可序列化
  → failed
```

“能力暂不支持”必须是 `opaque`、`partial` 或显式 `unsupported` disposition，不得记为 `failed`；`failed` 只表示工具/合同失败。

### 3.3 守恒对象

每层都必须有机器可验证的守恒条件：

- 每个 semantic operation 恰好进入一个 candidate action，或带明确 unresolved/opaque disposition；
- 每个 resolved action 必须被 `ActionPhaseBinding` 覆盖；允许一个 action split 为多个 phase，也允许多个 action fusion 为一个 phase；
- action↔cost-bearing phase/event endpoint 是有证据的二部投影守恒，不以 operation ID 在 phase 间互斥作为守恒条件；每个 fragment 必须逐项映射为唯一 service Work owner 或 start/done/control event；
- dependency/carry/event/barrier proof 与 resolved edge 通过 `ProofEdgeProjection` 做 many-to-many 守恒；proof 被消解、合并或展开都必须有显式 projection/evidence；
- 每个 BufferAccess 恰好归属一个 operation；随后其 service Work 只归属于一个 action fragment；issue/completion/control 默认成为 endpoint/event，而不是空 Work phase；
- logical work、phase occurrence、periodic trip、actor multiplicity、grid multiplicity 各有且只有一个 multiplier owner；
- Work projector 不得二次乘入 loop/actor/grid multiplicity；TileSight/global composer 不得再次乘入已属于 phase 的 per-iteration work。

## 4. 核心数据合同

以下类型是设计合同；字段名可在实现审阅时微调，但语义和层间边界不可改变。

### 4.1 TileOps 私有入口协议

`KernelEntryProvider` 属于 package-private TileOps integration/scanner，不是公共 adapter API。公共核心继续只接受用户指定的 file+function 或显式 PrimFunc。TileOps 的 `_compiled_fn`、`_autotune_initial_kwargs` 等私有字段只能被 versioned provider 使用。

```python
@dataclass(frozen=True)
class KernelEntryCandidate:
    entry_id: str
    concrete_specialization_id: str
    kind: Literal["materialized_primfunc", "jit_builder"]
    prim_func: object | None
    builder: object | None
    builder_kwargs: JsonObject
    source_surface_id: str
    launch_group_id: str | None
    execution_ordinal: int | None
    evidence: tuple[EntryEvidence, ...]

@dataclass(frozen=True)
class KernelEntryResolution:
    status: Literal[
        "single",
        "multi_separable",
        "multi_inseparable",
        "opaque",
        "failed",
    ]
    candidates: tuple[KernelEntryCandidate, ...]
    diagnostics: tuple[Diagnostic, ...]
```

语义：

- `single`：一个 concrete PrimFunc，产生一行 specialization；
- `multi_separable`：多个可独立识别、独立编译和独立计时的 PrimFunc；每个 candidate 单独产生一行，保留相同 discovering Op 和 launch group，不报告 Op aggregate；
- `multi_inseparable`：无法建立具体 kernel 边界或单独输入，返回 `multi_kernel_aggregate_unsupported`，不挑选其中一个；
- `opaque`：无 PrimFunc 或版本化 provider 无法证明入口；
- `failed`：provider 合同破坏或工具错误。

### 4.2 可精确 round-trip 的 literal

浮点 literal 以 dtype、类别和 raw bits 表达：

```python
@dataclass(frozen=True)
class FloatLiteralFact:
    dtype: str
    category: Literal["finite", "positive_infinity", "negative_infinity", "nan"]
    raw_bits_hex: str
    display_value: str
```

`raw_bits_hex` 是权威值，覆盖 signed zero、NaN payload、不同精度的 infinity；`display_value` 仅供报告。codec 冻结为“按 dtype bit width 的大端规范化十六进制文本”，长度必须精确等于 dtype width，category 必须与 sign/exponent/mantissa 一致，并做 bitwise round-trip。若某一 TVM surface 无法提供 raw bits，必须标 `literal_fidelity="lossy"` 并使依赖精确 literal 的投影 partial，不能伪称 exact。

### 4.3 Call occurrence、surface 与正交 effect set

```python
@dataclass(frozen=True)
class PrimitiveCallOccurrence:
    occurrence_id: str
    call_surface_id: str | None
    callee_identity: str
    argument_expr_ids: tuple[str, ...]
    argument_fact_ids: tuple[str, ...]
    result_expr_ids: tuple[str, ...]
    effect_set: frozenset[Literal[
        "pure_arithmetic", "conversion", "sfu", "memory_read",
        "memory_write", "atomic", "control", "sync", "opaque"
    ]]
    provenance_ids: tuple[str, ...]
```

`CallEffect` 不是互斥枚举；一个 call 可同时 memory_read、memory_write 和 sync。内存中的集合可以是 `frozenset`，但 JSON/manifest 序列化必须按冻结的 effect rank 输出 canonical tuple，禁止集合遍历顺序进入 digest。call resolution 由 versioned canonical TileLang/TIR callee registry 完成，不以 Python class 名路由。每个 occurrence 必须满足以下之一：

1. 唯一匹配一个 call surface，并产生完整 effect set；
2. 保留完整 occurrence/args/results，effect set 含 `opaque`，相关 Work partial。

禁止未知 call 被当成 pure arithmetic 或零成本。

### 4.4 operation-level facts（先于 schedule/phase）

```python
@dataclass(frozen=True)
class AccessDemand:
    access_id: str                 # 引用权威 BufferAccess
    access_kind: Literal["read", "write", "read_write", "atomic"]
    buffer_id: str
    predicate_expr_id: str | None
    logical_domain_id: str
    buffer_scope: str
    requested_transport: str | None
    vector_width: int | SymbolicValue
    element_dtype: str
    bytes_per_request: ExactInt | SymbolicInt
    logical_request_count: ExactInt | BoundInt | SymbolicInt | Unknown
    unique_element_count: ExactInt | BoundInt | SymbolicInt | Unknown
    address_map_id: str
    alias_set_id: str
    memory_version_id: str
    reuse_proof_ids: tuple[str, ...]
    provenance_ids: tuple[str, ...]

@dataclass(frozen=True)
class OperationWorkFacts:
    operation_id: str
    domain_id: str
    operation_histogram: OperationHistogram
    access_demands: tuple[AccessDemand, ...]
    contraction_fact_ids: tuple[str, ...]
    reduction_fact_ids: tuple[str, ...]
    exactness: Literal["exact", "bounded", "symbolic", "opaque"]
    diagnostics: tuple[Diagnostic, ...]
```

AddressMap 是结构化表达式引用，不复制另一套 AST。Alias/version 用来区分同一 buffer 的更新版本、in-place read/write 和可证明不别名关系。

`Exact/Bound/Symbolic/Unknown` 只描述事实精度。现有 TileSight Work 接口只接受本计划 projection table 中要求为 exact 的字段；Bound/Unknown 不得直接塞入 exact Work。若未来要支持区间成本，应另立正式 `BoundedCostRequest` 合同，不能在本轮隐式实现。

### 4.5 candidate action、grouping 与 dependency proof

```python
@dataclass(frozen=True)
class CandidateScheduleAction:
    action_id: str
    operation_ids: tuple[str, ...]
    action_kind: Literal["primitive", "composite", "opaque"]
    actor_constraint_ids: tuple[str, ...]
    physical_resource_hint_ids: tuple[str, ...]
    grouping_proof_ids: tuple[str, ...]
    status: Literal["resolved", "unresolved", "opaque"]

@dataclass(frozen=True)
class DependencyProof:
    proof_id: str
    source_action_id: str
    target_action_id: str
    kind: Literal[
        "def_use", "raw", "war", "waw", "event", "barrier",
        "issue_order", "loop_carry", "control_boundary"
    ]
    iteration_distance: int
    guard_relation: Literal["always", "same_branch", "mutually_exclusive", "conditional"]
    source_fact_ids: tuple[str, ...]
    status: Literal["proved", "disproved", "unresolved"]

@dataclass(frozen=True)
class ActionPhaseBinding:
    binding_id: str
    kind: Literal["exact", "split", "fused"]
    action_ids: tuple[str, ...]
    phase_ids: tuple[str, ...]
    fragment_projection_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ActionFragmentProjection:
    projection_id: str
    action_id: str
    fragment_id: str
    role: Literal["service", "start_endpoint", "done_endpoint", "control_event"]
    resolved_phase_id: str | None
    resolved_event_id: str | None
    owns_service_work: bool
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ProofEdgeProjection:
    projection_id: str
    proof_ids: tuple[str, ...]
    resolved_edge_ids: tuple[str, ...]
    mode: Literal["exact", "expanded", "merged", "discharged"]
    evidence_ids: tuple[str, ...]
```

结构含义：

- lexical sequence 只给出 structural containment/order candidate，不自动成为 data edge；
- branch guard 只给出执行谓词与互斥关系；互斥分支之间不得造 temporal edge；
- RAW/WAR/WAW 必须由 buffer、alias/version、address overlap 与 reaching-definition proof 产生；
- event/barrier/token 必须由显式 semantic control fact 产生；
- loop carry 必须带 state、source、target、loop 与 iteration distance；
- split/fusion/grouping 必须有 typed evidence；它们是 action↔phase/event binding 的关系，不是 action kind；没有证据时 binding 保持 unresolved，不能默认为 resolved phase；
- 一个 action-level proof 可以因 physical split 展开成多条 resolved edge，多项 proof 也可以合并为同一条 edge，但必须由 `ProofEdgeProjection` 解释，禁止按数量一一对应。
- 每个 resolved action 必须恰有一个 `owns_service_work=True` 的 service projection；该项必须指向一个 cost-bearing phase。start/done/control projection 必须指向 event，且 phase/event 两个 target 字段恰有一个非空。

允许 singleton atomic action 的严格条件是：一个 semantic operation 本身由 canonical primitive surface 定义为不可再分的 scheduling unit，且不存在未解决的 split/fusion obligation、opaque side effect 或跨 actor 归属冲突。它仍必须携带 `atomic_surface` grouping proof，不能仅因“只有一个 operation”而默认成立。

### 4.6 resolved phase、modeling actor 与 resource-order contract

```python
@dataclass(frozen=True)
class ResolvedPhase:
    phase_id: str
    action_ids: tuple[str, ...]
    operation_ids: tuple[str, ...]
    modeling_actor_id: str
    semantic_actor_ids: tuple[str, ...]
    actor_binding_ids: tuple[str, ...]
    physical_resource_hint_ids: tuple[str, ...]
    grouping_proof_ids: tuple[str, ...]

@dataclass(frozen=True)
class ResolvedEvent:
    event_id: str
    event_kind: Literal["start", "done", "barrier", "control"]
    semantic_actor_ids: tuple[str, ...]
    source_fact_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class PhaseEndpointBinding:
    binding_id: str
    phase_id: str
    event_id: str
    endpoint: Literal["start", "done"]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ResourceOrderCandidate:
    candidate_id: str
    constraint_id: str
    logical_resource_id: str
    phase_order: tuple[str, ...]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ResourceOrderConstraint:
    order_id: str
    scope_id: str
    logical_resource_id: str
    exactly_covered_phase_ids: tuple[str, ...]
    mode: Literal["fixed", "candidate_set", "fixed_policy_bound"]
    candidate_ids: tuple[str, ...]
    completeness: Literal["exhaustive", "subset", "single_evidence_order"]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ResourceOrderCandidateBundle:
    bundle_id: str
    constraint_ids: tuple[str, ...]
    legal_combinations: tuple[tuple[str, ...], ...]  # ResourceOrderCandidate IDs
    completeness: Literal["exhaustive", "subset"]
    evidence_ids: tuple[str, ...]
```

official TileSight `Phase` 只接受一个 actor，且每个进入 official API 的 phase 都必须至少绑定一个 exact、可由 oracle 定价的 Work/component。因此多个 semantic/physical actor 必须先由 actor binding proof 融合为唯一 `modeling_actor_id`；无法唯一绑定时 topology partial。issue/completion/control 默认用 `ResolvedEvent + PhaseEndpointBinding + dependency` 表达，不建立空 Work phase。只有注册了明确 `ControlSyncWork` 和 cost component 时，control 才能成为独立 cost-bearing phase。

`physical_resource_hint_ids` 只保存 R4/physical overlay 的证据线索，合同明确禁止它直接成为 TileSight logical resource。TileSight logical resource 的唯一权威是 R4B `CostBindingDescriptor`/component declaration；R4 compiled evidence 只能在 R4B 确认映射后约束该 logical resource，不能自行命名资源。

Resource order 的因果边界是：R4 只产生 schedule evidence/compiled constraints；R4B 完成 Work component selection 并由 component 声明 logical resource 及 phase users；R4C 才生成 `ResourceOrderConstraint` 和 pipeline-release binding。责任边界是 adapter 表达合法 order，TileSight 对 adapter 提供的每个合法 order 做 scheduling/timing。

- `fixed`：IR/显式 schedule evidence 唯一确定 order；报告该 order 的 latency 和 witness；
- `candidate_set + exhaustive`：adapter 给出完备合法集合；TileSight 分别求解，才可报告 global best/worst；
- `candidate_set + subset`：只能报告“在已提供候选集中的 best/worst”；
- `fixed_policy_bound`：没有 candidate-set 接口或只执行固定策略时，只报告该策略的 bound，不称为 global achievable best。

每个 `ResourceOrderCandidate` 只属于一个 constraint/resource，并以 candidate ID 被 bundle 引用。bundle 的每个 legal combination 必须对每个相关 constraint 恰好选择一个 candidate。若不同 logical resource 的 order 互相关联，必须用 bundle 明确合法组合，不允许独立约束做盲目笛卡尔积。candidate set 必须有组合预算；超出预算时降为 `subset` 或 `fixed_policy_bound`，并保留截断 evidence。

禁止 lexical tie-break、字典序或隐藏默认 order 冒充 best。现有 `DefaultResourceOrderBinder` 必须迁移为上述显式模式，而不是继续隐含策略。

### 4.7 phase Work projection 与 multiplicity owner

OperationWorkFacts 在 schedule 之前产生；只有 ResolvedPhase 闭合后，projector 才按 phase ownership 组合 Work：

```python
@dataclass(frozen=True)
class PhaseWorkProjection:
    phase_id: str
    operation_ids: tuple[str, ...]
    action_binding_ids: tuple[str, ...]
    service_fragment_projection_ids: tuple[str, ...]
    work_items: tuple[TileSightWorkSpec, ...]
    component_binding_ids: tuple[str, ...]
    projection_evidence_ids: tuple[str, ...]
    status: Literal["complete", "partial", "opaque"]
```

字段级 projection table：

| TileSight Work | operation facts 输入 | 必须 exact 的字段 | 不允许的替代 |
|---|---|---|---|
| `TransferWork` | AccessDemand + buffer/transport | request count、bytes/request、方向、scope/transport；模型若消费 unique bytes，则 unique count 也必须 exact | 以 buffer 总大小代替请求量；把 Bound 当 exact |
| `TensorContractionWork` | canonical contraction payload + domain | M/N/K 或等价 tile shape、dtype、operand role/layout class、tensor FLOPs、accumulation semantics | 只给模糊总 FLOPs；从 CUDA/SASS 猜 tile |
| `PointwiseWork` | OperationHistogram + domain + relevant accesses | 各 op category count、dtype、vector width、dependency-chain class；如含 memory service，相关 AccessDemand exact | 未知 call 计为 0；按 expression 文本匹配 |
| `ReductionWork` | reduction fact + domain + histogram + accesses | reduction extent、output extent、operator/effect class、dtype、参与的 read/write demand | 用 pointwise op 数替代 reduction work |

Multiplicity ownership：

| 量 | 唯一 owner | Work projector 是否乘入 |
|---|---|---|
| operation logical domain 内的元素/请求/ops | OperationWorkFacts | 是，已经包含 |
| action 的 service Work 归属 | ActionFragmentProjection 的唯一 service owner | 只由 service fragment 聚合一次；start/done/control event 不携带 service Work |
| periodic iteration trip count | PeriodicRegion | 否 |
| persistent work-class occurrence | WorkUnitClass/partition | 否 |
| actor/warpgroup 并行副本 | Schedule/actor binding | 只有事实定义为每 actor work 时由 ledger 明确处理；不得隐式乘 |
| CTA/grid/wave multiplicity | Launch model | 否 |
| overlap、resource contention、II | TileSight scheduler | 否 |

每个 request 必须附 `MultiplicityLedger`，验证所有 multiplier 恰好消费一次。

## 5. 现有专用输出的迁移，不保留名字路由

现有 `SemanticStructuralDeriver` 通过 operation count/sequence 识别 `gemm`、`attention`、`reduce`、`conv1x1` 和 `fft_multilaunch`，再调用专用 anchor。这个做法在本轮整改后退出 production 路由；已有的正确语义不得丢失，而要迁移为 typed proof/provider。

| 现有输出/逻辑 | 当前来源 | vNext 归属 | 迁移后的证明 |
|---|---|---|---|
| one-operation initial phase | `_phases` 默认 | CandidateScheduleAction | canonical primitive 的 `atomic_surface` proof；无 proof 不 resolved |
| action split/fusion 与 issue/service/completion | phase/grouping + component context | ActionPhaseBinding + ActionFragmentProjection | service 映射到唯一 cost-bearing phase；issue/completion/control 映射到 endpoint/event；coverage proof |
| guarded parity equivalent merge | slot family + canonical signature | CandidateAction fusion | exact two-slot family、等价 domain/access/payload、mutually-exclusive guard、reconvergence proof |
| RAW/WAR/WAW | `_dependencies` | DependencyProof | alias/version/address-overlap + reaching-definition proof |
| explicit token/barrier/program order | semantic explicit dependency/control | DependencyProof | event/barrier/issue-order surface proof |
| non-clearing contraction accumulator carry | contraction payload + loop ancestry | Carry proof | canonical contraction `clear_accum=False` + accumulator version + loop distance |
| GEMM pre/mainloop/post partition | `_gemm_regions` | Generic loop-region partition | pipelined loop containment、boundary controls、action coverage conservation |
| GEMM K periodic descriptor | `_gemm_regions` | PeriodicRegion proof | loop extent + homogeneous action set + loop carry/credit proof |
| reduce single native root | `_single_native_regions` | Finite native region | launch-domain owner + action coverage + trip-count-one proof |
| conv1x1 single-K root | `_conv_regions` | Finite loop/native region | resolved loop trip count、action coverage，不依赖 `conv1x1` signature |
| attention actor fusion | `_attention_regions` | Actor/grouping proof | same assignment/iteration expressions + cross-actor dependency + barrier/shared-slot evidence |
| attention persistent class partition | `_prove_attention_partition` | WorkUnitClass partition proof | gap-free/exhaustive assignment predicate、class multiplicity conservation |
| attention first/middle/last/finalize | `_attention_regions` | Boundary-specialized Region | predicate equivalence、homogeneous middle body、coverage/disjointness proof |
| FFT multi-launch refusal | signature + launch axes | private entry + semantic launch facts | separable PrimFunc 分行；不可分 aggregate 明确 unsupported；不靠 FFT 名称 |
| branch policies（guarded/iteration/actor/persistent/non-executable） | `_branch_resolutions` | typed branch/control facts | guard variables的事实引用、region containment、side-effect proof，不以变量名字前缀作为最终证据 |
| resource order | `DefaultResourceOrderBinder` | R4 evidence → R4B resource declaration → R4C constraint | fixed evidence / explicit legal candidate set / fixed-policy label；关联 resource 用 candidate bundle |

迁移完成前不删除现有 anchor；新旧路径只在 test oracle/差异审计中并列，production request 不允许 fallback 回旧路径。迁移完成后按调用者和 gate 证据删除专用 signature router。

## 6. 实施阶段

### Stage R0：冻结 evidence、建立语义 delta gate

实现：

- 将 226-class inventory、191-class IR-only report、231-row matrix、CUPTI comparisons 固化为 immutable baseline；
- stable specialization ID 由 TileOps revision、provider/version、source surface、normalized construction/runtime selection parameters、specialization kwargs、global symbol/canonical script digest 组成；
- 原始 TVM structural hash 只保存为 observation/artifact fingerprint，因为 free-object identity 可能导致跨进程漂移；只有经过确定性规范化并通过跨进程 gate 的 canonical TIR hash 才能进入 stable identity；
- delta 工具逐层比较 entry、semantic、operation facts、actions、proofs、phases、edges、periodic、Work、request、numeric、diagnostic；
- 不把缺行当改进，不只比较最终 status；
- baseline 文件不可覆盖，新结果写新 manifest 并带 parent digest。

Gate：

- production freeze digest 通过；
- 所有基线 manifest 可重建且环境身份一致；
- graph/action/access/multiplicity conservation checker 对现有 complete case 通过；
- 原 3 个 numeric case 默认保持 field-level 相等；若公共事实修复合理改变字段，必须有 reviewed delta waiver，记录字段、旧值、新值、因果证据和数值影响，而不是强求 bit-for-bit。

### Stage R1：package-private TileOps entry provider

实现：

- 建立 versioned TileOps provider，集中管理 materialized PrimFunc 与 JIT builder surface；
- builder kwargs 由 signature 与 versioned surface projection 产生，禁止 try-kwargs 搜索；
- 识别 `single`、`multi_separable`、`multi_inseparable`、`opaque`；
- 每个 separable candidate 产生独立 matrix row，保留 discovering Op、launch group、ordinal；
- public `analyze(file, function)` / `analyze_primfunc(...)` 不暴露 TileOps 私有对象。

Gate：

- 191 个 observed class 都得到稳定 entry disposition；
- 28 个 unavailable 被重新解析为具体 disposition，每项有 evidence；
- Dropout/Rope `threads_arg`、Softmax/LogSumExp `tile_n` 不再因错误 kwargs 造成 provider failure；
- multi-separable 中每个具体 PrimFunc 可独立 round-trip；multi-inseparable 不进入 numeric 分母；
- provider 版本失配产生稳定 boundary diagnostic，不静默换入口。

### Stage R2：literal、call surface 和 effect completeness

实现：

- 新增 FloatLiteralFact bit-pattern codec；
- 建立 versioned canonical TileLang/TIR callee registry；
- 每个 call 保存 occurrence、args、results、surface resolution 与正交 effect set；
- unknown call 保留 opaque effect，并精准传播到相关 operation/Work；
- pipeline annotation 只作为 schedule evidence，不自动证明 periodic；
- loop kind、extent 与 annotation 解耦。

Gate：

- 11 个 non-finite case 不再因 JSON/合同错误 failed；bitwise round-trip 覆盖 signed zero、±Inf、至少两个 NaN payload；
- 两个 invalid-plan attention case 不再以 artifact-invalid 退出；
- unknown-effect 正反例可审计且不产生零成本；
- 同一个多 effect call 同时保留 memory/control/sync effect；
- codec 与 catalog completeness gate 通过。

### Stage R3A：operation-level Domain / Access / Demand / Histogram

这是 schedule 之前的事实提取，不创建 phase，也不创建 phase Work。

实现：

- 从 SemanticProgramTree 产生 OperationWorkFacts；
- Domain resolver 只消费 buffer shape、loop extent、predicate、specialization binding，不读变量名；
- AddressMap、alias/version、read/write/atomic、transport、scope、vector width 和 provenance 全部结构化；
- logical request 与 unique footprint 分离；reuse 只有 proof 才成立；
- expression histogram 只消费 R2 的 expression/call effects；
- Exact/Bound/Symbolic/Unknown 精度逐字段保留。

Gate：

- 非单射 pointwise、broadcast、reduction、softmax、contraction、FFT/symbolic 至少覆盖跨 family 正反例；
- 每个改善 case 同时验证 domain、histogram、request bytes、unique bytes/proof、alias/version 和 diagnostic；
- mutation address map、predicate、vector width、alias version 时，对应 demand/proof 必须变化；
- shape scaling 的 operation counts/request counts 按公式缩放，alpha-renaming 不改变结果；
- 此阶段不允许出现 PhaseWorkProjection 或 TileSight request。

### Stage R4：typed schedule actions、dependencies、periodic 与 compiled order evidence

实现顺序：

1. 每个 operation 产生 atomic/split/fusion obligation；
2. canonical primitive surface 提供 atomic scheduling-unit proof；
3. guarded alternatives、actor fusion、split/fusion provider 只产生 typed grouping proof；
4. 由 def-use、RAW/WAR/WAW、event、barrier、issue order、loop carry 分别产生 typed dependency proof；
5. lexical sequence 只限制候选拓扑，不直接成为 data edge；
6. control guard 保存 predicate 和 mutual exclusion，只在显式 boundary proof 下产生 control edge；
7. action、grouping和 edge 闭合后，通过 `ActionPhaseBinding`/`ActionFragmentProjection` 产生 cost-bearing ResolvedPhase 与 non-costed ResolvedEvent/endpoint；split/fusion 是 binding 关系；
8. 从 loop containment、homogeneity、carry/credit 和边界 coverage 产生 periodic/finite region；
9. 从 schedule evidence 产生 resource-order evidence/compiled constraints，但此时不生成正式 `ResourceOrderConstraint`；
10. physical overlay 只绑定 actor/resource/launch 约束，不重写 semantic dependency。

若任一 split/fusion/grouping obligation unresolved，则相关 action/phase/topology partial；不得用“一个 operation 一个 phase”兜底。

Gate：

- 原 78 个 `STRUCTURAL_POLICY_UNREGISTERED` 逐项变成 resolved graph 或具体缺失 proof diagnostic；
- 手写 warp-specialized GEMM 有 producer/consumer、唯一 modeling actor binding、loop、carry、event/barrier、compiled order evidence 的审计链；
- elementwise、reduce、conv、persistent attention、FFT/compound 反例证明算法不按 family 名路由；
- 现有 GEMM/attention anchor 的每一类输出均在迁移表中获得 typed proof 等价物；
- barrier 删除 mutation 会删除/改变对应 edge 或使 closure partial；carry distance mutation 会改变 recurrence；branch 互斥 mutation 不得产生伪 temporal edge；
- action↔phase/event 二部 binding、每 action 唯一 service owner、proof↔edge many-to-many projection、access/multiplicity conservation 全部通过；
- no-name-branch static gate：除 canonical callee registry 与 versioned private provider 外，production rule 不得读取 TileOps class/module/family/fixture ID；AST gate 检查字符串/name 分支；
- alpha-renaming、等价 AST 重排保持 graph 等价；shape scaling 只改变合法 extent/multiplicity；
- official TileSight phase 投影前，每个 ResolvedPhase 必须恰有一个 modeling actor；无法融合的 actor 保持 partial。
- `physical_resource_hint_ids` 不得被 assembler 当 logical resource；R4 不能创建 logical resource ID。

### Stage R4B：按 resolved phase 投影 Work

实现：

- 只消费 R3A OperationWorkFacts、R4 ResolvedPhase 和 projection table；
- 按 ActionFragmentProjection 投影：唯一 service fragment 携带 Work；start/done/control 只形成 endpoint/event/dependency，不生成空 Work phase；
- 按 Work 类型检查 exact 字段和 calibration-key 输入；
- Bound/Unknown 导致该 Work partial，不生成 exact TileSight Work；
- 完成 Work component selection；每个 component 声明 logical resource ID、phase users 和 pipeline-release requirements；
- 生成并验证 MultiplicityLedger。

Gate：

- 四种 Work 的每个正式字段均有 source fact、projector rule、exactness 和 provenance；
- 改变 phase fusion/split 时，只改变 ActionPhaseBinding、fragment/service ownership 与组合，不重新提取 AST；
- operation histogram/access demand 守恒，既不丢失也不重复；
- Work 不含 periodic、actor、grid 的重复乘数；
- 未知 call/地址/extent 不能跨 projection 变 complete。
- 每个进入 official TileSight 的 phase 至少有一个 exact Work 和 component binding；`work_items=()` 绝不能标 complete，也不能被解释为默认零成本；
- control 只有在注册 `ControlSyncWork`/component 后才允许成为 cost-bearing phase，否则只作为 event/edge。

### Stage R4C：resource order 与 pipeline-release binding

实现：

- 消费 R4 的 compiled order evidence，以及 R4B component selection 声明的 logical resources 和 exactly-covered phase users；
- 为每个 resource 生成 fixed/candidate-set/fixed-policy-bound constraint；
- 为每个合法 order 生成稳定 `ResourceOrderCandidate`，constraint 只引用 candidate IDs；
- 多 resource 相关 order 生成 `ResourceOrderCandidateBundle`，不做未经证明的笛卡尔积；
- 绑定 pipeline release 的 producer、all-consumer completion frontier、共同 resource 与 resource total order；
- candidate 组合超预算时显式降为 subset/fixed-policy，并产生 diagnostic/evidence。

Gate：

- 每个 constraint 的 phase-user coverage 与 component resource declaration 完全相等；
- 没有 resource 字段、遗漏 phase user 或重复 phase user均为合同错误；
- correlated resource mutation 会改变 candidate bundle，不会扩大成独立组合；
- bundle 每个 combination 对每个相关 constraint 恰好选择一个 candidate；candidate 的 constraint/resource/phase coverage 均一致；
- pipeline-release proof 依赖的 Work family、共同 resource 和 total order 均可追溯；
- R4C 只验证 candidate/bundle coverage、correlation、completeness、预算降级和允许的结果 scope；此阶段不得产生 selected order、II/latency 或 scheduler witness。

### Stage R5：official TileSight request、cost 与 witness 闭环

实现：

- 只有 schedule closure 与 selected phase Work 全部 complete 才生成 request；
- periodic request 只消费 proved periodic region；full-native request 绑定 finite launch/grid/wave；
- calibration key 完全由 phase Work facts 与明确 topology context 投影；
- ResourceOrderConstraint/Bundle 按 fixed/candidate_set/fixed_policy_bound 调 official TileSight scheduler；
- outcome 保存 official request 字段、permission/readiness receipt、每个求解 order、selected order、II/latency、best/worst 的 scope 和 scheduler witness；
- adapter 不实现第二套 scheduler，不用 legacy cost path 填洞。

Gate：

- GEMM、GQA、Conv、Reduce 各至少一个 concrete specialization 端到端 numeric；
- FFT、unresolved extern、multi-inseparable 诚实 partial/opaque；
- 官方 request 必填字段、permission、calibration binding、resource order mode、scheduler witness 全部经过后置条件验证；
- fixed-policy 结果不能标 global achievable；candidate subset 的 best/worst 必须注明范围；
- selected order、每个已求解 candidate/bundle combination 的 II/latency、best/worst 与 scheduler witness 只在本阶段出现；
- 原 numeric case 若变化，使用 R0 reviewed field-level delta，而非无条件修改 expected；
- numeric 完整性不能靠 fixture ID、family 名或完整 kernel CUPTI 常数。

### Stage R6：重建全矩阵、增量 CUPTI 与 Stage 7 收口

不是“原封不动重跑 231 行”。必须：

1. 用同一 TileOps revision 重新做静态 inventory 与真实 dispatch；
2. 重新建立 concrete specialization matrix；
3. 对可复现 baseline row 重跑并做 stable-ID delta；
4. 对原 35 个 not-evaluated 重新验证 disposition/missing reason，不能假装已重跑；
5. 对新增 numeric-complete 行补同 scope CUPTI；
6. periodic II 只能与同义 derived steady-II 比较，完整 kernel latency与 full-native total 比较；
7. 最终生成 replacement freeze manifest、package/wheel、public API/CLI 与 H200 fresh-compile evidence。

最终表每个 concrete specialization 至少包含：

- kernel specialization ID、kernel class/entry、discovering/owning Op、TileOps revision；
- 完整实验参数、dtype/shape/config、GPU UUID、锁频、软件版本；
- bound 类型和 scope；
- theoretical support、actual status、分层 completeness/fidelity；
- phase/edge/periodic/order summary；
- model time、CUPTI time、统计量、误差公式；
- extern/opaque/multi-kernel disposition；
- diagnostics 与 evidence links。

Gate：

- 所有 production inventory 行都有 disposition，矩阵无静默缺行；
- 新旧差异按 entry/semantic/facts/schedule/work/request/numeric 分层解释；
- 原 complete case 无无理由回归；每个新 complete 通过后置条件和 conservation；
- CUDA event 不作为 kernel timing；CUPTI 样本、warmup、统计量和同 scope 公式齐全；
- production freeze replacement、wheel install、公共 API/CLI、H200 fresh compile 全部通过；
- legacy signature router/cost path 只有在所有调用者迁移且 gate 证明后删除。

## 7. 规则登记、可维护性与禁止 hotfix 的 gate

每个 production rule 必须集中登记：

```text
rule_id
semantic/callee surface ids
input fact types
output fact/proof/work fields
fallback policy
covered scan issue families
positive/negative test ids
TileLang version compatibility
```

新增规则至少覆盖两个不同 kernel family 的正例，或一个正例加一个结构相近的反例。若只能解释一个 concrete case，先登记为 open issue，不得进 production。

自动 gate：

- AST/static no-name-branch：禁止 TileOps class/module/family/fixture/name 影响 semantic/schedule/work/cost 决策；审计目标是 data/control dependency，而不是粗暴禁止源码或报告中出现名称字符串；
- canonical callee registry 是唯一允许的语义字符串匹配点，且必须 versioned；
- private provider 是唯一允许读取 TileOps 私有属性的点，且不泄漏至公共 API；
- metamorphic：alpha-renaming、等价 AST 形态、shape scaling；graph 比较使用 canonical graph isomorphism，不比较不稳定内部 ID；
- mutation：barrier、event、address map、alias version、carry distance、branch predicate；
- conservation：operation/action/phase/edge/access/multiplicity；
- publication：只有零 error 且所有后置条件通过时发布 manifest；scanner failure 不得变空结果。

## 8. 实施和独立审阅顺序

```text
R0
 └─ R1（private entry provider）
     └─ R2（literal/call/effect）
         └─ R3A（operation facts）
             └─ R4（actions/dependencies/periodic/order evidence）
                 └─ R4B（phase Work/component/resource declarations）
                     └─ R4C（resource order/pipeline release）
                         └─ R5（official request/cost/witness）
                             └─ R6（matrix rebuild/CUPTI/Stage 7 close）
```

R1–R5（含 R3A/R4B/R4C）每阶段执行：

```text
实施
→ 本地 contract/metamorphic/mutation/conservation gate
→ H200 representative gate
→ 独立 session 代码审阅
→ 修正并复审至 PASS
→ 才进入下一阶段
```

扫描产生的问题并集在 R0 前冻结。实施中遇到新的单 case 不允许立即 hotfix：先加入新 evidence row 和 issue family，判断是否暴露公共合同缺口；只有公共规则设计、跨 family 正反例和独立审阅都通过后才实现。

## 9. 设计完成判据

本计划通过设计审阅必须同时满足：

- operation facts 与 phase Work 的因果顺序无倒置；
- generic schedule lowering 明确区分 structural order、data dependency、control guard、carry 和 barrier/event；
- split/fusion/phase boundary 不再是 open question；
- action↔cost-bearing phase/event endpoint 的 split/fusion 和 proof↔edge many-to-many 均有显式 binding/projection 守恒；
- 每个 official phase 恰有一个 modeling actor、至少一个 exact Work/component，禁止空 Work complete；
- 现有 GEMM/attention 专用输出都有 typed proof 迁移去向；
- resource-order 的 ownership、candidate set 和 best/worst 语义明确；
- resource order 在 component/resource declaration 之后生成，相关 resource 由 candidate bundle 约束；
- TileSight logical resource 只有 component declaration 一个权威源；R4 physical hints 不得直接进入 assembler；
- TileOps entry 是私有 integration，而公共 API 不受污染；
- multi-separable kernel 逐 kernel 分析，Op aggregate 保持非目标；
- literal、call effect、access demand、Work projection 和 multiplicity 字段足以审计；
- Bound/Unknown 不会被误投影为 exact TileSight Work；
- gate 能发现名字 hotfix、边/phase/Work 丢失、重复乘数和状态洗白；
- 全仓复扫仍是观察与验证，不在扫描脚本里承载 production 修复。

达到上述判据并取得独立 `DESIGN PASS` 后，才解除 production freeze，进入 Stage R0 实施。

# TileOps 单 Kernel 延迟覆盖闭环设计

> 状态：v0.9；v0.6 已获独立只读 `DESIGN PASS`，Stage 0 与 Stage A 均已完成实现并经独立只读复审获 `CODE PASS`；Stage F 已完成实现和本地/H200 gate，等待独立只读复审；实施顺序保持 `0 → A → F → B → P → C → D → E`
>
> 日期：2026-09-02
>
> 适用设备：NVIDIA H200（SM90a，锁频 calibration pack）
>
> 建模目标：TileSight achievable bound，而非复现任意编译产物的实际效率
>
> 相关文档：[`semantic-to-tilesight-dag-lowering-plan-cn.md`](semantic-to-tilesight-dag-lowering-plan-cn.md)、[`architecture-workflow-cn.md`](architecture-workflow-cn.md)、[`work-facet-w0-w1-implementation-report-cn.md`](internal/work-facet-w0-w1-implementation-report-cn.md)

## 1. 背景与目标

当前主路径已经能够把 TileLang semantic TIR 经由通用 DAG lowering 接入 TileSight official new API：

```text
concrete PrimFunc
  -> semantic KernelPlan
  -> InterpretedWork
  -> base phase/dependency/periodic topology
  -> ServicePhaseProjection / service ledger
  -> modeling actors / component bindings / resource order
  -> TileSight Work / RegionIR / KernelIR
  -> Work-native cost oracle
  -> TileSight DAG scheduling
  -> achievable II / latency
```

GEMM、persistent attention 以及五类代表性 kernel 已经证明这条路径成立。随后对 TileOps 全仓 191 个真实 kernel class 的扫描表明，剩余缺口不应再按 kernel family 修补，而应补齐以下通用能力：

1. 在 achievable-bound 目标下正确处理地址映射不确定性；
2. 按调用本身的语义扩充 expression/call effect 与 Work；
3. 表达同一 semantic operation 中的直接 global/SMEM 访问与计算；
4. 让 result state、diagnostic 和目标 capability 保持一致；
5. 只对真正新增的 workload/resource service 追加可迁移 microbenchmark；
6. 对本阶段不处理的入口、多 launch 和外部编译问题给出稳定、可审计的 disposition。

本文的目标是让当前 TileOps 中满足以下条件的 kernel 通过同一条通用路径得到 TileSight 延迟：

```text
可取得 concrete PrimFunc
+ 单一可解析 launch domain
+ semantic effect 完整
+ Work/phase/dependency 可投影
+ H200 cost component 已定标
```

### 1.1 非目标

本轮明确不做：

- 不从 `Op.forward()` 的全部 runtime 行为推断目标 kernel；
- 不处理一个 TileOps op 串行调用多个 kernel 的端到端延迟；
- 不按 GEMM、attention、FFT、elementwise 等 kernel family 选择后端；
- 不恢复 SASS 级 issue order、寄存器分配或真实 cache conflict；
- 不为通过扫描而降低未知语义、伪造 cost 或按 kernel 名称添加例外；
- 不在本轮比较模型延迟与 CUPTI kernel latency；CUPTI 列保留在最终矩阵中，但不是覆盖闭环 gate；
- 不处理 TileLang lowering 自身失败的 `BmmFp8Kernel`。

## 2. 扫描基线与责任边界

v0.1 混用了不同时间点的 `57/48/11/14` 等计数，不能形成可执行 gate。v0.2 只把这些数字保留为历史发现线索；Stage 0 必须从同一 TileOps revision、同一 specialization manifest 和同一 adapter revision 重新生成 occurrence-level 冻结基线。所有后续分母都由上游签名 manifest 计算，不由文档中的人工计数决定。

| 问题集合 | 已观察规模 | 本轮决策 | owner |
|---|---:|---|---|
| pre-call builder unavailable | 28 | 不计入 adapter/TileSight 能力缺口；单独保留 TileOps entry-provider 任务 | TileOps 扫描接入层 |
| pointwise 地址 injectivity 无法证明 | 扫描曾报告 57 个 kernel；W0/W1 保存了更广的 access evidence | Stage A 落地统一 capability/result 合同，Stage P/C 以正式 token 闭合 service 并解除 impact | adapter decision/access + service projection 层 |
| opaque/unknown call | 扫描曾报告 48 个 kernel | Stage B 按 call semantic surface 扩充 | semantic interpreter/catalog |
| unmodeled access service | W0/W1：85 个 class；其中 54 个含 direct-global non-transfer access | Stage C 对 Stage B 输出动态求全集；11 个仅是首批新暴露子集 | service projection + component registry |
| multi-launch domain | 旧 numeric summary 暴露 5 个；Stage-0 独立 TIR launch audit 完整识别 10 个 | 本阶段显式 `unsupported`，不误报为工具失败 | topology/readiness 层 |
| adapter-local hard failure | 13 | Stage F 在 A 后按 binder/codec/effect/policy 四类处理并发布 delta，随后统一进入 B/P/C | 对应系统组件 |
| TileLang lowering failure | 1（原 14 个 hard failure 中的 `BmmFp8Kernel`） | 外部失败，记录并排除 | TileLang |

### 2.1 不属于 adapter/TileSight 的 28 个入口问题

这 28 个对象的问题是扫描器已经找到 TileOps `Kernel`，但无法在调用前取得实际 builder 或 PrimFunc。它们不能用来判断 adapter 是否理解 TIR，也不能通过修改 semantic lowering 修复。

本轮只要求扫描报告稳定输出：

```text
disposition = entry_provider_unavailable
owner       = tileops_integration
adapter_attempted = false
```

后续若 TileOps 暴露正式 introspection seam，再将这些 kernel 纳入 adapter coverage denominator。禁止继续使用分散的 `getattr(kernel, "kernel")` 或执行 `forward()` 后猜测目标 launch。

### 2.2 本阶段显式不支持的 10 个 multi-launch kernel

当前单-kernel TileSight 合同是“一份 PrimFunc 分析结果对应一个 launch topology 和一个 root workload”。以下对象观察到多个 block-bound launch domain：

- `MLADecodeWsKernel`
- `GQADecodeKernel`
- `GQADecodePagedKernel`
- `MHADecodeKernel`
- `MHADecodePagedWsKernel`
- `Conv2dSymmetricKernel`
- `EngramGateConvBwdKernel`
- `EngramGateConvFwdKernel`
- `FFTC2CKernel`
- `MHCPreKernel`

旧 numeric summary 只暴露了前述集合中的 5 个，是因为另外 5 个在到达 topology gate 前已被 semantic/work failure 挡住。Stage 0 的 launch audit 直接从每个 concrete PrimFunc 的 block-binding 结构独立投影，不依赖 semantic/readiness 是否成功，因此以 [`tileops-launch-cardinality-stage0-review.json`](manifests/tileops-launch-cardinality-stage0-review.json) 中经人工审阅的 10 个精确 compiled occurrence 为首版 capability boundary。旧 5 个必须是该集合的子集；不能再把旧 summary 的 5 当成完整分母。

本轮不猜测它们是可分 region、persistent work assignment，还是扫描入口聚合错误。统一返回：

```text
support = unsupported
code    = MULTI_LAUNCH_DOMAIN_UNSUPPORTED
owner   = topology_contract
```

这是能力边界，不是 `failed`，也不应阻塞其他单-launch kernel 的覆盖闭环。未来只有在真实 tree 审计完成后，才单独设计 graph partition 或 multi-root assembly。

### 2.3 外部失败

`BmmFp8Kernel` 当前在 TileLang lowering 内部失败：

```text
ProducerConsumerWS: failed to replace pipeline loop
```

扫描报告必须保留原始 boundary、外部 exception type 和 provenance；本轮不修改 TileLang，也不将其降级为空 graph。

### 2.4 Entry attempt 与 compiled kernel 的两层身份

无 PrimFunc 的 entry failure 不能使用包含 `primfunc_digest` 的主键。所有 inventory 和 disposition 先绑定调用尝试；只有成功取得 concrete PrimFunc 后才附加编译身份：

```python
@dataclass(frozen=True)
class EntryAttemptKey:
    tileops_revision: str
    entry_surface_id: str
    kernel_class: str
    specialization_digest: str

@dataclass(frozen=True)
class CompiledKernelKey:
    entry_attempt: EntryAttemptKey
    primfunc_symbol: str
    primfunc_digest: str

@dataclass(frozen=True)
class LoweringRequestKey:
    kernel: CompiledKernelKey
    request_contract_id: str
    request_contract_version: str
    request_role: Literal["kernel_latency", "periodic_witness"]
    request_scope: Literal["full_native", "periodic_dag"]
    subject_selector_kind: Literal["canonical_native_root", "periodic_occurrence"]
    subject_selector_key: str              # native-root policy 或 periodic occurrence key
    selector_policy_contract_digest: str
    modeling_intent_digest: str
```

规则如下：

- `entry_provider_unavailable`、`adapter_entry_failed` 和 `external_lowering_failed` 绑定 `EntryAttemptKey`；只有成功取得 PrimFunc 的 `concrete_primfunc` 才附加 compiled key；
- semantic call/access/phase occurrence 绑定 `CompiledKernelKey`；
- entry disposition 以 attempt 为粒度形成互斥分区；同一个 class 的不同 specialization 可以分别成功或失败；
- class-level 状态只作为允许 `mixed` 的派生汇总，不能进入 gate 分母或缓存身份。
- `kernel_class` 必须是 fully-qualified Python symbol；`entry_surface_id` 必须是 maintainability catalog 中 versioned provider occurrence ID，不能使用展示名称或未版本化路径。

状态与 artifact 是 request-level，不是单纯 kernel-level。首版冻结一套 versioned request-obligation policy：

- `LoweringRequestKey` constructor从关闭的request-contract registry按`request_contract_id/version`执行合法组合矩阵：`request_role=kernel_latency`当且仅当`request_scope=full_native`且`subject_selector_kind=canonical_native_root`；`request_role=periodic_witness`当且仅当`request_scope=periodic_dag`且`subject_selector_kind=periodic_occurrence`。这里分开两层解析：kernel-latency key只要求`subject_selector_key`唯一解析到同kernel、同contract version的canonical native-root **selector policy contract**，并验证`selector_policy_contract_digest`，不要求当前actual root唯一；periodic-witness obligation本来由已选periodic occurrence产生，因此其key必须唯一解析到同kernel的actual periodic occurrence。foreign kernel、未知contract/version、policy零/多匹配以及role/scope/selector-kind交叉组合在key构造或codec decode时直接拒绝。完整矩阵、registry snapshot与policy-resolution evidence进入key digest和obligation projector；round-trip重验，不信任序列化字符串；
- 每个 concrete kernel（包括随后因 multi-launch 被判 unsupported 的对象）恰有一个 `request_role=kernel_latency, request_scope=full_native` 的产品 obligation key；`subject_selector_key` 使用 canonical native-root selector contract。它不保证已经能构造 executable request template：零/多 root 或 multi-launch 由 launch/topology 轴给出 typed disposition。最终 report 的 kernel latency只来自成功闭合的 product request；
- 每个被结构事实选中的 periodic region 另有一个 `periodic_witness` 请求，selector key 绑定稳定 periodic occurrence ID；同一 kernel 可以有零个、一个或多个，不得折叠；
- kernel-latency request key不把“当前actual root digest”写进身份，以免topology修复导致主键漂移。独立versioned `RequestSubjectResolution`绑定selector-policy digest并total记录actual root status：零subject→topology partial/unresolved；恰一subject→resolved root digest进入request content/evidence/cache；多subject或矛盾证据→topology failed，若且仅若同一证据被launch-cardinality projector命中已审阅multi boundary则走对应typed unsupported disposition。key和产品obligation始终保留。periodic request则重验其occurrence仍唯一存在，否则产生request-universe delta/stale failure，不把另一个occurrence静默换入；policy-resolution digest与actual subject-resolution digest分别进入manifest，不能互相替代；
- Stage 0 冻结 request obligation policy、当前 request-key baseline 与逐 kernel required-role 集合；B/P/C/F/D 改变结构后必须生成 exact request-universe delta，并证明每个 `kernel_latency` obligation 仍恰有一个 key；
- kernel-level 状态只从其 required request keys 派生。最终“kernel numeric”要求唯一 `kernel_latency` request numeric；periodic witness 作为 DAG/II 可审计回归单列，不能替代完整 kernel latency。
- mutation tests覆盖`kernel_latency+periodic_dag`、`periodic_witness+full_native`、selector kind交换、periodic selector指向foreign kernel、未知contract version与codec payload篡改；另覆盖保留同一product key时actual root 0/1/>1跃迁、把actual root digest塞进policy identity、替换policy digest却复用旧subject resolution。任何畸形key都不得进入preflight、artifact或Final role聚合，合法零/多actual root也不得让key从inventory消失。

### 2.5 Launch cardinality 的守恒分区

launch 数量不是构造 `A_C`、`S_D` 时可静默使用的过滤条件。对所有 concrete compiled kernel，versioned launch-cardinality projector 必须产生以下恰一 disposition：

```text
K_concrete
  = K_single
  ⊎ K_reviewed_multi_unsupported
  ⊎ K_launch_unresolved
  ⊎ K_launch_failed
```

- `K_single`：结构证据证明恰有一个 launch domain；
- `K_reviewed_multi_unsupported`：结构证据证明多 launch，且命中关闭、versioned、经独立审阅的 capability-boundary catalog；首版只包含 2.2 节的 10 个对象所对应的结构 occurrence，不按 class name 判断；
- `K_launch_unresolved`：零证据、unknown cardinality、多个 domain 但未命中已审阅边界，或证据不足以证明 single/multi；
- `K_launch_failed`：projector exception、互相矛盾的结构证据或 cardinality contract failure。

四集合两两不交且并集精确等于 `K_concrete`。每个 required `LoweringRequestKey` 从 owner kernel 机械继承同一 launch partition，形成同构的 request-level 四分；每个 guarded call/access/effect occurrence 同样按 owner 投影并保存 ledger。Stage 0 冻结 projector/version、证据和四分 baseline；Stage F 的 compiled delta 必须重算四分。只有 `single` 进入本轮 numeric lowering，已审阅 multi 保持 typed unsupported；`launch_unresolved` 与 `launch_failed` 任何非空都会使相应 Stage 失败，不能从 A/C/D/Final 分母消失。删除 launch evidence、把 cardinality 改成 0/unknown、制造矛盾证据以及加入未登记的第二 domain 的 mutation 均必须失败。

launch 四分之后还必须对每个 `R_single` request 运行唯一的、request-scope-aware `RequestSupportBoundaryProjector`，而不能用当前 status 交集隐式缩小 numeric 分母：

```text
R_single
  = R_target_supported
  ⊎ R_reviewed_true_extern_unsupported
  ⊎ R_support_unresolved
  ⊎ R_support_failed
```

`R_reviewed_true_extern_unsupported` 只能由 request selector 内的 typed call occurrence 精确命中关闭、versioned 的 call-boundary catalog而产生；该 catalog不是第二套语义 authority，只是当前 `CallSemanticDescriptor` registry snapshot中 `semantic_disposition=true_extern_unsupported` entries的closed projection。reviewed disposition当且仅当 selected occurrence唯一匹配该 extern descriptor，且 boundary entry逐项引用同一 descriptor ID/version、ABI/effect boundary与evidence digest；modeled/control descriptor、stale entry、ID/version/evidence不一致或catalog零/多匹配进入 `R_support_failed`，unknown/scope不足进入unresolved。普通 semantic partial不能进入 reviewed集合。同一 compiled kernel 的full-native与periodic request可以因selector覆盖occurrence不同而落入不同分区，因此disposition不得仅从class/kernel汇总继承。Stage B/F发布request→call-occurrence ledger与该四分；成功gate要求后两集合为空。`R_target_supported`才是后续service/topology/numeric闭环目标；reviewed true extern保留typed unsupported但仍在全部request inventory与Final全称量化中。删除extern occurrence、扩大selector、把modeled descriptor配stale boundary entry、替换catalog ID/version/evidence或把unknown call误放入reviewed集合的mutation必须失败。

request selector 的 phase/access 投影同样必须成为正式 identity，而不能退回 kernel-level “semantic-supported”集合：

```python
@dataclass(frozen=True)
class RequestPhaseMembershipKey:
    request: LoweringRequestKey
    semantic_phase_id: str

@dataclass(frozen=True)
class RequestCallMembershipKey:
    request: LoweringRequestKey
    call_key: GuardedCallOccurrenceKey

@dataclass(frozen=True)
class RequestAccessMembershipKey:
    request: LoweringRequestKey
    access_key: GuardedAccessOccurrenceKey

@dataclass(frozen=True)
class RequestServiceDemandMembershipKey:
    request: LoweringRequestKey
    demand_key: ServiceDemandKey

@dataclass(frozen=True)
class RequestTopologyIssueMembershipKey:
    request: LoweringRequestKey
    topology_issue_occurrence_id: str
```

versioned `RequestSelectorMembershipProjector` 对每个 request 发布 selector content/root-region digest、selected phase/call/access membership、结构传递闭包、排除的 occurrence及证据。`R_target_supported` 的 membership union 才是 P/C/D 输入；同一 compiled kernel 内 selector 外的 reviewed-extern region不得进入该 request 的 completeness。共享 phase/call/access/service/topology issue occurrence可以只生成一次 cost-free projection，但每个 target request都必须通过 membership ledger显式引用；support四分只消费该request的 `RequestCallMembershipKey`，其selected access派生的每个demand都恰有一个`RequestServiceDemandMembershipKey`，其selected phase/dependency/carry/actor/resource-order闭包中的每个structural issue都恰有一个`RequestTopologyIssueMembershipKey`。扩大/缩小selector、跨request替换call membership、漏掉selected occurrence或让excluded extern occurrence阻塞periodic request的mutation必须失败。

## 3. 设计原则

### 3.1 Kernel family 不参与语义或 cost 路由

GEMM、attention、FFT、conv 等名称只用于报告分组和人工阅读。生产路由只消费：

- TIR node kind；
- canonical call surface；
- typed access/effect；
- Work 数量与 dtype；
- region、dependency、carry 和 periodic facts；
- versioned calibration selector。

加入 softcap、bias、额外 pointwise transform 或新的 TileOps op，不应使整个 kernel 分类器失效。系统只需理解新增 primitive/call 的局部语义。

### 3.2 semantic fact、Work 和 cost 使用同一事实链

禁止维护两套独立枚举：一套决定“call 是什么”，另一套按函数名决定“该收多少钱”。正确的数据流是：

```text
canonical semantic fact
  -> typed effect / access / operation histogram
  -> canonical Work + component selector fields
  -> WorkloadModelComponent acceptance
  -> calibration selector
  -> Timing
```

同一 provenance 必须能反向回答：

1. 哪个 TIR/call 事实产生了该 Work；
2. 哪个 component 接受了该 Work；
3. 哪个 calibration payload 提供了参数；
4. 哪个 TileSight phase 消费了该 Timing。

### 3.3 achievable bound 与 implementation fidelity 分轴

TileSight 在本项目中的目标是预测优化良好实现可达到的性能上界。因此：

- 无法证明 pointwise 地址 injective，不等于无法计算 achievable memory service；
- 普通 global LD/ST 默认采用理想合并访存假设，但必须显式报告该假设；
- 已识别 atomic、reduction 或同步语义不能因该假设退化为普通 load/store；
- cache conflict、bank conflict、真实 transaction amplification 和实际 issue order 属于更高 fidelity，不阻塞 achievable latency；
- semantic effect、访问方向、逻辑访问量或资源类型未知时仍须 fail-closed。

### 3.4 扫描只发现问题，不承载修复

每个 stage 的顺序固定为：

```text
系统设计/实现
  -> contract tests
  -> 代表性 kernel gate
  -> 全仓 fresh scan
  -> 只生成 issue union 与 manifest
  -> 独立审阅
```

全仓扫描脚本不得按 kernel 名称过滤 diagnostic、修改 registry、扩大 validity 或生成 fallback cost。

## 4. 核心合同

以下名字是待实施的内部合同草案，不新增第二套公共 graph IR。稳定公共事实来源仍是 semantic `KernelPlan`；backend projection 仍是 package-private。

### 4.1 建模意图

公开 profile 请求需要冻结建模目标，避免同一个 diagnostic 在不同调用点含义不同：

```python
@dataclass(frozen=True)
class ModelingIntent:
    objective: Literal["achievable_bound"]
    direct_memory_policy: Literal["ideal_coalesced"]
    cache_policy: Literal["capacity_only"]
    multi_launch_policy: Literal["reject"]
    unknown_semantic_policy: Literal["opaque"]
```

首版只允许上面这一组值。它不是用户调优旋钮，而是结果含义的机器可读声明。

`ModelingIntent` 会改变“哪些事实足以产生结果”，因此必须进入：

- `LoweringRequest` 与公开 profile report；
- semantic/work/topology 之外单独的 capability provenance；
- structure/cache key 与完整 content digest；
- `CapabilityAssessment` 输入及最终 result evidence；
- manifest round-trip 与篡改拒绝测试。

任何缺失 intent、只在调用栈局部设置 policy，或 cache digest 未绑定 intent 的请求都必须拒绝。不同 intent 的结果不得共享缓存；首版也不得接受未注册的新字符串值。

### 4.2 Access service fact

W0/W1 已经将 compute 与 raw access 拆成独立 facet。当前 `AccessProjectionSet/WorkFacet` 合同明确规定：incomplete access 不能携带 exact footprint，complete facet 不能保留 unproved diagnostic。v0.6 不修改或伪造这份 raw proof；它在 lowering 私有层从 raw access、execution domain 和 `ModelingIntent` 派生独立的 modeled-service 事实：

```python
@dataclass(frozen=True)
class GuardStep:
    control_fact_id: str
    arm_id: str
    predicate_outcome: Literal["true", "false", "case"]

@dataclass(frozen=True)
class AlternativeOccurrenceKey:
    kernel: CompiledKernelKey
    operation_id: str
    guard_path: tuple[GuardStep, ...]       # unconditional 使用注册的 empty path

@dataclass(frozen=True)
class GuardedAccessOccurrenceKey:
    kernel: CompiledKernelKey
    semantic_access_id: str
    alternative_key: AlternativeOccurrenceKey

@dataclass(frozen=True)
class GuardedInterpretedWorkAlternative:
    alternative_key: AlternativeOccurrenceKey
    work: InterpretedWork
    work_digest: str

@dataclass(frozen=True)
class ServiceDemandKey:
    access_key: GuardedAccessOccurrenceKey
    scope_side_id: str                     # canonical source/target/value side
    direction: Literal["read", "write"]
    side_ordinal: int                      # 同一 access/direction 下稳定、从 semantic fact 派生

@dataclass(frozen=True)
class AccessServiceView:
    access_key: GuardedAccessOccurrenceKey
    demand_key: ServiceDemandKey
    direction: Literal["read", "write"]
    side_role: Literal["source", "target", "value"]
    side_scope: Literal["global", "shared", "fragment", "local", "scalar_state", "unknown"]
    source_scope: str | None
    target_scope: str | None
    logical_elements: int | SymbolicExpr | None
    logical_bytes: int | SymbolicExpr | None
    request_status: Literal["complete", "symbolic", "unresolved"]
    service_resource: Literal[
        "hbm_read",
        "hbm_write",
        "smem_read",
        "smem_write",
        "fragment_read",
        "fragment_write",
        "local_read",
        "local_write",
        "scalar_state_read",
        "scalar_state_write",
        "unresolved",
    ]
    transport: Literal[
        "tma",
        "cp_async",
        "vector_ldst",
        "scalar_ldst",
        "intra_actor",
        "not_applicable",
        "unresolved",
    ]
    address_mapping: Literal[
        "proved_injective",
        "proved_many_to_one",
        "unresolved",
    ]
    service_assumption: Literal[
        "exact_logical_request",
        "ideal_coalesced",
        "ideal_bank_conflict_free",
        "component_internal",
        "unresolved",
    ]
    assumption_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ModeledServiceAlternative:
    alternative_key: AlternativeOccurrenceKey
    demands: tuple[AccessServiceView, ...]
    service_work: LogicalWorkSpec
    service_work_digest: str

@dataclass(frozen=True)
class GuardedModeledServiceProjection:
    service_group_id: str
    placement: Literal["origin_phase", "synthetic_member"]
    composition: Literal["single_resource", "coupled_transfer"]
    required_resource_sides: tuple[tuple[str, str], ...]  # (scope_side_id, service_resource)
    coupling_validity_id: str | None
    coupling_validity_version: str | None
    alternatives: tuple[ModeledServiceAlternative, ...]
    canonical_service_work: LogicalWorkSpec
    canonical_service_work_digest: str
    planning_token_digest: str
    aggregation_policy_id: str
    startup_policy_id: str

@dataclass(frozen=True)
class ModeledServiceFacet:
    status: Literal["complete", "symbolic", "unsupported", "failed"]
    request: tuple[AccessServiceView, ...]
    value: GuardedModeledServiceProjection | None
    evidence_ids: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]
```

V2 `PhaseWorkProjection` 正式以 `guarded_alternatives: tuple[GuardedInterpretedWorkAlternative, ...]` 替换新路径中原来无 key 的 `tuple[InterpretedWork] alternatives`，并增加 `modeled_service: ModeledServiceFacet | None`。它不是第四份 semantic fact，也不覆盖 `InterpretedWork.access`：

- raw `AccessProjectionSet` 继续保存 exact/symbolic/unsupported proof 和原始 diagnostic；
- 对需要独立 service Work 的 residual/TMA demand，`modeled_service.request` 保存即使尚为 symbolic/unresolved 也可审计的服务请求；只有 `status=complete` 时 `value` 才非空并可供后端消费；
- `modeled_service=None` 只允许用于“没有 external service demand”或所有 local/fragment/scalar demand 已由 origin component 的 typed consumption declaration 接管的 phase；它不能表示 unresolved，也不能用来省略 residual demand；
- transfer `WorkComponentDescriptorV2` 可以要求 `compute + modeled_service`，不再要求把 unresolved raw access伪装成 complete；
- 显式 TMA/copy 也通过 `modeled_service(service_assumption="exact_logical_request", placement="origin_phase")` 进入同一 service component 合同；普通复合 phase 拆出的服务使用 `placement="synthetic_member"`；
- capability resolver 同时核对 raw diagnostic 与 modeled service ledger，只有对应 occurrence 全部闭合才解除 achievable blocking。

`PhaseWorkProjection` constructor 必须验证：所有 alternative key 唯一；key.kernel 等于 phase owner compiled kernel；`key.operation_id == work.operation_id`；work digest重算一致；其 key集合与该 phase的 guarded call/access alternative keys、`GuardedServiceGroupPlan` alternatives、所有 origin/service partitions精确全等。canonical Work 的 source identity由排序后的 `(AlternativeOccurrenceKey, work_digest)` payload与等价性 projector ID/version共同组成，不再只使用粗 `operation_id`；各分支canonical Work必须等价，但相同operation语义出现在不同 nested guard path时仍是两个独立key。交换两个相同 `operation_id` 但不同 `guard_path` 的 work、删除guard step、把branch-A access挂到branch-B work或退回无key alternatives tuple的 mutation必须失败。

相应地，`PhaseWorkProjection.complete_facets` 与 `WorkComponentDescriptorV2.required_facets` 的注册集合正式增加 `modeled_service`。只有 `ModeledServiceFacet.status=complete`、`value` 非空、每个 alternative external-service request 均 concrete、canonical Work 等价且 planning token 有效时，该 facet 才算 complete；raw `access` facet 的 status 不因此改变。`symbolic` 必须保留 request、diagnostic 与 evidence，但不得生成 canonical Work、planning token 或 component binding。`None` 不进入 complete facets，只有不要求该 facet 的 origin component 才能合法匹配。

关键规则：

1. `tl.copy/tma_copy` 等显式异步搬运事实才允许产生 `transport=tma`；普通 `BufferLoad/BufferStore` 按向量化证据产生 `vector_ldst` 或 `scalar_ldst`；没有证据时为 `unresolved`，不得默认成 TMA；
2. `ServiceDemandKey` 只绑定稳定的 scope-side identity，不绑定推导结果；`service_resource` 与 `transport` 是 view 中可 unresolved 的正交分类。前者回答在哪一级存储服务，后者回答如何搬运。global→shared TMA 至少产生 source-read 与 target-write 两个 key，其 view 分别分类为 `hbm_read` 与 `smem_write`，而不是用一个 transport 混写两个层级；
3. TMA 与普通 LD/ST 即使测得接近的 HBM 容量，也不能共享 transport 身份；global ordinary LD/ST 使用 `ideal_coalesced`，direct SMEM LD/ST 使用 `ideal_bank_conflict_free`；
3a. `side_scope × direction → service_resource` 由 versioned、total 的 `ScopeSideServiceClassificationTable` 唯一决定，不能由调用点填写：

   | normalized side scope | read | write |
   |---|---|---|
   | `global` | `hbm_read` | `hbm_write` |
   | `shared` | `smem_read` | `smem_write` |
   | `fragment` | `fragment_read` | `fragment_write` |
   | `local` | `local_read` | `local_write` |
   | `scalar_state` | `scalar_state_read` | `scalar_state_write` |
   | `unknown` | `unresolved` | `unresolved` |

   同一 registry 还冻结合法 transport/assumption 组合：ordinary global side 只能是 `vector_ldst|scalar_ldst + ideal_coalesced`；ordinary shared side只能是 `vector_ldst|scalar_ldst + ideal_bank_conflict_free`；fragment/local/scalar-state 只能是 `intra_actor|not_applicable + component_internal`；`unresolved` 只能与 unresolved resource/scope 成对。`tma|cp_async` 只允许出现在同一个 typed transfer occurrence 的 `source+read` 或 `target+write` side，并且必须满足该 transfer descriptor 的 source/target scope 与 coupling-validity 表；它不能给普通 access 或反向 role/direction 使用。classification table ID/version/digest、transport-validity table ID/version/digest 均进入 `AccessServiceView` universe digest、projector identity、planning token 与 manifest；
4. `address_mapping=unresolved` 或 `proved_many_to_one` 时，只要方向、scope 与逻辑 bytes 已知，普通非 atomic/reduction access 可在 achievable-bound intent 下产生上述理想 service；raw access status 与证明诊断保持原值。typed atomic/reduction 必须走专用 effect/component，未知 side effect 仍阻塞；
5. 这里的 bytes 是由执行 domain、每元素访问次数、dtype 和 vector width 推导的逻辑请求量，不依赖地址像集合基数；它假定理想 transaction 合并，不声称预测冲突后的真实 transaction 数；
6. 该路径必须附带 assumption ID/evidence，raw diagnostic 原样保留，不能把 unresolved 改写成 proved injective；
7. atomic/reduction/同步 side effect 必须先被 typed semantic effect 接管，不能进入普通 pointwise store 路径。
8. 对 external-service demand，`request_status != complete` 或 `logical_bytes` 仍为 symbolic/None 时必须得到 `ModeledServiceFacet(status="symbolic", value=None)`，不得进入 component binding、`complete_except_cost` 或 numeric latency；component-internal demand 适用第 12 条，不伪造 bytes；
9. `AlternativeOccurrenceKey.guard_path` 是从外到内的 canonical nested guard path；每一步都绑定 control fact、branch arm 与 predicate outcome。unconditional access 使用注册的 empty path，禁止再用字符串常量伪造 control ID；
10. Stage B、C、F 的 access universe、partition、ledger、diagnostic subject 与 supersession 一律使用 `GuardedAccessOccurrenceKey`；服务唯一消费则以 `ServiceDemandKey` 为粒度。禁止在不同环节退回 `(kernel, semantic_access_id)` 粗粒度主键。
11. `derive_service_demands()` 对每个 guarded access 都必须产生非空、稳定的 scope-side key 集合：`read_write` 拆为独立 read/write side；local/fragment/scalar state 生成对应 resource 并由 origin component 消费；unknown scope 生成 `service_resource=unresolved, transport=unresolved` 的 request，使 facet 保持 symbolic。禁止因为当前无法分类而返回空集，也禁止把 resource 写入 demand identity。
12. local/fragment/scalar demand 被 origin component 接管时使用 `service_assumption=component_internal`：它表示该访问已包含在 component workload/calibration 语义内，不单独生成 service Work 或计费。该 disposition 不要求伪造 raw footprint/地址证明，但必须有唯一 component descriptor、明确 consumed scope/effect、planning token 与 evidence；否则仍为 unresolved。logical bytes 可保留 symbolic/None，因为它不参与独立 service cost。
13. `coupled_transfer` 是“不同 resource 不合并”规则的唯一首版例外：同一个 typed semantic transfer occurrence（TMA 或已建模 cp.async）可由 descriptor 声明精确 resource-side set、单一 end-to-end canonical Work/Timing、多 logical-resource 占用与 coupling validity。每个 scope-side demand/view/ledger identity 仍独立存在，但都由同一个 origin transfer group 唯一消费；不得为各 side 再生成独立 cost phase或重复计费。普通 LD/ST demand、来自不同 semantic occurrence 的 demand 或缺 coupling validity 的多 resource组合仍禁止合并。

主键一致性由 constructor 后置条件而非调用约定保证：`AccessServiceView.access_key == demand_key.access_key` 且 `direction == demand_key.direction`；constructor 从 canonical scope side 重算 `side_role/side_scope/service_resource`，并用上述 validity table 拒绝非法 transport/assumption。`ModeledServiceAlternative`、`ServiceAlternativePlan` 与 `AlternativeDemandPartition` 内每个 demand 的 `access_key.alternative_key` 必须等于外层 alternative key；`DiagnosticOccurrence.kernel` 必须等于全部 subject access key 的 kernel；ledger entry、latest view、origin phase 与 owner 必须属于同一 compiled kernel/branch。把 branch-A view 与 branch-B demand 拼接、跨 kernel 引用 subject、替换外层 alternative、交换 source/target side、把 read 改写为 write 或构造 `global read → hbm_write` / `fragment read → local_write` 的 mutation test 必须失败。

`ModeledServiceFacet.status` 是 external-service request 的 total function：projector exception、多个合法 component candidate、token/合同破坏为 `failed`；命中已审阅 service-boundary catalog 才为 `unsupported`；任一 external request bytes/scope/transport/resource unresolved、零个 component candidate 或 token 尚不能形成时为 `symbolic`；仅当所有 external guarded demand concrete、origin/service candidate 各唯一、互斥分支 canonical Work 等价且 token/validity 完整时为 `complete`。四态都保留 request/evidence/diagnostics；只有 complete 携带 `value`。没有 external request 时按上一段严格条件使用 `None`，不构造零 Work。explicit TMA 的 modeled-service facet 固定放在原 transfer phase，synthetic placement 只用于从复合 semantic phase 拆出的 direct LD/ST demand。candidate ambiguity 使用稳定 `DAG_COMPONENT_AMBIGUOUS` 并进入 failed，而不是伪装成普通 coverage gap。

地址关系的 achievable policy 同样是 total function：ordinary global read/write 只要 logical bytes 可得，不论地址关系为 `proved_injective`、`unresolved` 还是 `proved_many_to_one`，均使用 `ideal_coalesced`；ordinary SMEM access 对应使用 `ideal_bank_conflict_free`。`exact_logical_request` 只表示显式 copy/TMA 的逻辑请求量由 semantic fact 精确给出，不表示实现性能完全精确。typed atomic、reduction 或 synchronization 交给其专用 effect/component；未知 side effect 为 service partial。这里不预测冲突惩罚，但绝不把 many-to-one 写改写成 injective，也不让 atomic 落入普通 store 路径。

### 4.3 Service closure 与 capability assessment

最新定标扫描暴露了一个状态矛盾：19 个 kernel 的 cost 已完整，central decision 判为 `complete`，但结果仍携带 error severity 的 `DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE`，最终被后置条件拒绝。独立审阅进一步确认：这 19 个 case 中未证明的主要是 local/fragment access；global→fragment service 已由独立 copy phase 消费。它们不能靠“把所有同 code 诊断统一降级”解决。

因此 capability impact 不是 diagnostic code 的静态属性，而是一次 lowering 中由完整 service-closure 事实解析出的结果：

```text
raw diagnostic occurrence
+ selected component declarations
+ per-demand service-consumption ledger
+ typed semantic effects
+ ModelingIntent
  -> CapabilityAssessment
```

核心内部合同为：

```python
@dataclass(frozen=True)
class DiagnosticOccurrence:
    occurrence_id: str
    kernel: CompiledKernelKey
    owner_axis: Literal[
        "semantic", "work", "service", "topology", "launch",
        "cost", "execution", "fidelity", "unknown",
    ]
    diagnostic: Diagnostic                 # 原始 code/severity/message/details
    origin_operation_ids: tuple[str, ...]
    origin_phase_ids: tuple[str, ...]
    subject_access_keys: tuple[GuardedAccessOccurrenceKey, ...]
    subject_effect_ids: tuple[str, ...]
    subject_topology_occurrence_ids: tuple[str, ...]
    subject_launch_ids: tuple[str, ...]
    subject_component_ids: tuple[str, ...]
    subject_cost_ids: tuple[str, ...]
    subject_execution_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ServiceConsumptionEntry:
    entry_id: str
    demand_key: ServiceDemandKey
    origin_phase_id: str
    status: Literal[
        "consumed_by_origin_component",
        "consumed_by_service_phase",
        "unresolved",
    ]
    owner_id: str | None
    owner_kind: Literal["origin_component", "service_phase", "unresolved"]
    logical_bytes: int | SymbolicExpr | None
    direction: Literal["read", "write"]
    source_scope: str | None
    target_scope: str | None
    service_resource: str
    transport: str
    assumption_ids: tuple[str, ...]
    planning_token_digest: str | None
    service_group_id: str | None
    aggregation_policy_id: str | None
    startup_policy_id: str | None
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ResolvedDiagnosticImpact:
    diagnostic_occurrence_id: str
    blocks: frozenset[Literal[
        "semantic_graph",
        "achievable_latency",
        "cache_fidelity",
        "implementation_fidelity",
    ]]
    resolution_rule_id: str
    service_entry_ids: tuple[str, ...]
    effect_owner_ids: tuple[str, ...]
    assumption_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class CapabilityAssessment:
    assessment_schema_version: str
    request_key: LoweringRequestKey
    selector_membership_projector_id: str
    selector_membership_projector_version: str
    request_membership_digest: str
    assessment_input_digest: str
    modeling_intent_digest: str
    diagnostic_occurrence_universe_digest: str
    service_demand_universe_digest: str
    access_service_view_universe_digest: str
    typed_effect_ownership_digest: str
    service_ledger_digest: str
    topology_issue_union_digest: str
    launch_observation_universe_digest: str
    cost_observation_universe_digest: str
    execution_observation_universe_digest: str
    diagnostic_resolution_catalog_digest: str
    demand_projector_id: str
    demand_projector_version: str
    resolved_impacts: tuple[ResolvedDiagnosticImpact, ...]
    achievable_latency_ready: bool
```

`ServiceConsumptionEntry` constructor必须从 `demand_key` 在当前 request-membership-bound view snapshot中唯一解析 latest `AccessServiceView`，并逐项验证所有镜像字段：`direction`、`logical_bytes`、`source_scope`、`target_scope`、`service_resource`、`transport`、`assumption_ids`完全相等。component-internal bytes允许None只因为对应latest view/internal policy本身为None，ledger不得自行补零或改值。status/owner组合冻结为：

| status | owner_kind / owner_id | planning token | group / aggregation / startup |
|---|---|---|---|
| `consumed_by_origin_component` | `origin_component` / 非空且等于唯一origin descriptor owner | 非空、等于coverage plan token | 全部None |
| `consumed_by_service_phase` | `service_phase` / 非空且等于expanded service phase | 非空、等于coverage plan token | 三者非空并逐项等于唯一 `GuardedServiceGroupPlan` |
| `unresolved` | `unresolved` / None | None | 全部None |

任何ledger entry重新合并read/write side、引用stale view、改变bytes/scope/resource/transport/assumption、让unresolved携带owner/token、交换owner kind，或令service group/aggregation/startup与plan不一致都是constructor/closure failure；即使调用者重算全部外层digest也不能通过。mutation tests覆盖上述每一列。

必须满足：

1. raw diagnostic、severity 和 evidence 永远保留；
2. 每个可能影响 readiness 的 raw diagnostic 都必须进入 `DiagnosticOccurrence`；occurrence ID 由 producer/rule、origin、subject IDs 和 evidence digest 稳定生成，不依赖 message 文本、tuple 位置或运行次序；
3. 未登记 occurrence、`owner_axis=unknown`、对应 owner axis 没有合法 subject IDs 或 subject 无法解析的 diagnostic 默认归入 semantic failure 并阻塞所有 capability；
4. resolver 对每个 `subject_access_key` 先通过同一 versioned demand projector 取得其完整 `ServiceDemandKey` 集合；只有这些 demand 全部于 ledger 中唯一闭合、`subject_effect_ids` 全部有 typed owner 时才可解除对应 blocking；只闭合一侧存储服务或一部分 subject 仍阻塞；
5. unknown semantic/effect、opaque、未建模 atomic 和 synchronization 始终阻塞 achievable latency；
6. local/fragment 地址证明不足，只有在所选 component 明确声明消费该 scope 且 ledger 唯一闭合时才不阻塞 achievable latency；
7. direct global/SMEM 地址证明不足，只有 Stage C 产生合法 service phase、bytes 已知且 ledger 唯一闭合时才不阻塞；
8. `ideal_coalesced` 只解析普通 direct LD/ST 的 implementation-fidelity 缺口，不能替代 semantic/service closure；
9. public result、central decision、postcondition 和 cache key 必须消费同一份 `CapabilityAssessment` digest；不得在调用点再次按 code/severity 判断；
10. 每个 `ServiceDemandKey` 必须满足“由 origin component 消费一次、由一个 service phase 消费一次、或显式 unresolved”三者恰一，禁止遗漏和重复计费；同一 guarded access 的不同 scope-side demand 分别闭合。

诊断 catalog 对每个 producer/rule 冻结 `owner_axis` 与所需 subject kind，不能由 scanner 按 message 猜测。semantic/work/service/fidelity occurrence 由 capability resolver 解析；topology/launch/cost/execution occurrence 经 subject 完整性验证后委托给对应轴的 status/issue union，不因“没有 access/effect subject”自动把 achievable assessment 置 false。cost-owned occurrence 必须使用 `subject_cost_ids`；`subject_component_ids` 只表达 component selection/binding subject，catalog 不得混用。未知 owner 仍 fail-closed。一个诊断若确实跨轴，producer 必须生成共享 evidence 的多个 typed occurrence，而不是在 resolver 中暗含多轴猜测。

`CapabilityAssessment` 是 request-scope object，不是 kernel 汇总。`request_membership_digest` 由 2.5 节 selector projector 的精确 phase/call/access/demand membership、selector content/root digest与 excluded-occurrence evidence重算；diagnostic occurrence、service-demand key、完整 `AccessServiceView`、typed effect ownership、service ledger、topology issue、launch/cost/execution observations都必须限制为该 request selector 的传递闭包。selector外 reviewed boundary、access或diagnostic不得阻塞该 request。`assessment_input_digest` 由 schema、`LoweringRequestKey`、membership projector ID/version/digest、`ModelingIntent`、上述 request-scoped universes、diagnostic-resolution catalog snapshot与demand-projector ID/version的 canonical payload重算，不能由调用者自由填写。view digest必须覆盖每个 key的 request status、resource、transport、scopes、logical amount/bytes、assumptions与evidence；稳定key不意味着分类payload可省略。`ResolvedDiagnosticImpact` 对service与effect resolution分别保存owner/evidence IDs。只有 request key与完整 membership digest均相同的 assessment才允许共享；同kernel不同request默认不可互换。

`CapabilityAssessment.achievable_latency_ready` 不是可独立填写的缓存布尔值；构造后置条件先核对上述 input digest，再强制它当且仅当：所有 occurrence 都有 typed owner/subject；semantic/work/service/fidelity-owned occurrence 的 demand/effect 全闭合且其 `ResolvedDiagnosticImpact.blocks` 不含 `achievable_latency`；其他 axis-owned occurrence 在对应 issue/status observation universe 中恰有一个 owner。删除委托 issue、重复挂入两个 owner、换轴或改变 subject 都会改变 digest并失败。新增/删除 raw diagnostic、demand、effect owner、axis owner 或 resolution rule，以及只改变 view 的 resource/transport/status/bytes/evidence，都会改变 input digest并使 stale assessment 拒绝；bool、impact、view、ledger、effect ownership或任一 snapshot 不一致均以合同失败处理。

versioned diagnostic catalog 只登记 raw code、默认阻塞集合和 resolution rule ID；真正的 per-occurrence impact 由 central resolver 结合 ledger 推导。任何 `status=complete` 与目标 capability assessment 不一致时，后置条件仍须拒绝。

### 4.4 Call semantic descriptor

Stage B 不建立“所有函数名列表”，而是对当前 TileOps 实际出现的 canonical call surface 建立 versioned descriptor：

```python
@dataclass(frozen=True)
class ExternBoundaryReview:
    contract_id: str
    contract_version: str
    abi_signature_digest: str
    effect_boundary_digest: str
    unsupported_reason_code: str
    review_evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class CallSemanticDescriptor:
    surface_id: str
    descriptor_version: str
    registry_schema_version: str
    matcher_id: str
    matcher_version: str
    effect_projector_id: str
    effect_projector_version: str
    result_semantics_id: str
    result_semantics_version: str
    operation_histogram_projector_id: str | None
    operation_histogram_projector_version: str | None
    semantic_disposition: Literal[
        "modeled",
        "control",
        "synchronization",
        "atomic",
        "true_extern_unsupported",
    ]
    extern_boundary_review: ExternBoundaryReview | None

@dataclass(frozen=True)
class GuardedCallOccurrenceKey:
    kernel: CompiledKernelKey
    semantic_call_id: str
    alternative_key: AlternativeOccurrenceKey

@dataclass(frozen=True)
class CallUniverseDelta:
    source_manifest_digest: str
    retained_keys: tuple[GuardedCallOccurrenceKey, ...]
    added_keys: tuple[GuardedCallOccurrenceKey, ...]
    superseded: tuple[
        tuple[GuardedCallOccurrenceKey, tuple[GuardedCallOccurrenceKey, ...]], ...
    ]
    rule_id: str
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class AccessUniverseDelta:
    kernel: CompiledKernelKey
    source_manifest_digest: str
    source_semantic_access_universe_content_digest: str
    source_call_semantic_snapshot_digest: str
    delta_projector_id: str
    delta_projector_version: str
    retained_raw_keys: tuple[GuardedAccessOccurrenceKey, ...]
    derived_guarded_keys: tuple[GuardedAccessOccurrenceKey, ...]
    superseded: tuple[
        tuple[GuardedAccessOccurrenceKey, tuple[GuardedAccessOccurrenceKey, ...]], ...
    ]
    rule_id: str
    reason_code: str
    evidence_ids: tuple[str, ...]
```

所有 guarded/request-membership key在各自 frozen dataclass constructor内立即验证owner等式，不能依赖后续view恰好再次检查：`GuardedAccessOccurrenceKey.kernel == alternative_key.kernel`，`GuardedCallOccurrenceKey.kernel == alternative_key.kernel`；`RequestPhaseMembershipKey.request.kernel`等于phase owner kernel，`RequestCallMembershipKey.request.kernel == call_key.kernel`，`RequestAccessMembershipKey.request.kernel == access_key.kernel`，`RequestServiceDemandMembershipKey.request.kernel == demand_key.access_key.kernel`，`RequestTopologyIssueMembershipKey.request.kernel`等于issue occurrence owner kernel。`AlternativeOccurrenceKey.guard_path`必须逐步命中同一registry snapshot中的canonical control fact/arm/predicate-outcome记录并保持外到内顺序；unconditional只能使用该snapshot注册的empty path。所有membership constructor还必须验证当前selector ledger含有exact alternative/phase/call/access/issue occurrence。只替换内层alternative kernel、guard arm/outcome、跨request复用call membership或把subject挂到同kernel但selector未选中的alternative，而保持外层kernel/request不变的mutation必须在key构造或membership构造时失败。

descriptor 只拥有 semantic authority：

- 参数和返回值的 typed semantic meaning；
- read/write/control/sync/atomic 等 effect；
- operation count 或 expression histogram 的计算方法；
- 无法解释的真实 extern boundary 及其 typed unsupported 原因。

它不得声明 `component_id`、resource、calibration selector 或 calibration requirement。canonical Work 由 semantic interpreter 根据 descriptor 输出；production component 与 calibration 仍完全由 `WorkComponentRegistry` 根据 `PhaseWorkProjection` 选择。maintainability catalog 可以保存 `surface → Work → component → calibration → test` 关系用于 completeness 和 impact query，但这些关系不得参与 production 路由。

`CallSemanticDescriptor` constructor强制 `extern_boundary_review is not None` 当且仅当 `semantic_disposition=true_extern_unsupported`；该review的contract ID/version、ABI signature digest、effect-boundary digest、稳定unsupported reason code与非空review evidence全部进入descriptor/registry snapshot。其他 disposition必须为None，不能携带潜在boundary后门。`true_extern_unsupported` 不是 unknown 的通用 fallback；support-boundary catalog entry必须是该唯一 descriptor snapshot entry及其`ExternBoundaryReview`的机械投影并逐项完全相同，不得独立枚举。未匹配 occurrence仍是opaque/partial并使Stage B gate失败。删减review字段、让modeled descriptor携带review或把catalog evidence与descriptor错配的mutation必须失败。

call-semantic registry snapshot 绑定完整 descriptor payload、matcher/projector implementation ID/version 与 schema，选择算法枚举全部 descriptor且与注册顺序无关：零个 matcher 命中→opaque/semantic partial；恰一个→执行唯一 descriptor；多个→semantic failed `DAG_CALL_SEMANTIC_AMBIGUOUS`。`true_extern_unsupported` 只有在唯一命中已审阅 boundary descriptor 时合法；它与 modeled/control 等 matcher 重叠同样是 ambiguity failure，不能按优先级逃生。Stage B 的 round-trip/mutation gates覆盖 registry 重排、增删 descriptor、implementation version变化与通用/特化 matcher重叠。

Stage B 的输入不是永久写死的 Stage-0 call set，而是：

```text
latest_observed_call_universe
  = Stage-0 guarded call universe
  + successful-entry CallUniverseDelta.added
  + semantic normalization replacements
  - proved superseded
```

`CallUniverseDelta` 与 access delta 一样要求 retained/superseded/added 互斥守恒、replacement/added 绑定新生成的 `CompiledKernelKey` 与完整 evidence。Stage 0 baseline 的 delta 为空；Stage F 将 adapter-entry-failed 修成 concrete 后必须发布新增 call delta，随后 Stage B 以 latest universe 做首次且全量的正式 closure。无理由消失、跨 kernel replacement 或只更新汇总计数均失败。

`AccessUniverseDelta` 是 call semantic 规范化修改 access universe 的唯一合法通道。每个 Stage-0 raw guarded key 必须恰好 retained 或 superseded；每个 replacement 与原 key 绑定同一个 `CompiledKernelKey`，且 rule/reason/evidence 完整。derived key 不能与 retained/replacement 重名。constructor在每次Stage B/F生成或重放时重算并核对source manifest、完整semantic-access universe content（含payload/guard/evidence，不只keys）、call-semantic registry snapshot与projector ID/version；任一变化使旧delta stale。Stage F发布entry/compiled增量，Stage B在其上生成/复用同一typed semantic delta，而不是从计数差猜测supersession。同keys但改raw payload、guard evidence、descriptor snapshot或projector version后复用旧delta的mutation必须失败。

### 4.5 ServicePhaseProjection

一个 semantic phase 可以同时包含直接访存和计算。强行把它压成一个模糊复合 cost，会丢失 load→compute→store 依赖；简单取 `max` 或 `sum` 也会替 TileSight 预先决定 overlap。另一方面，v0.1 的简化 `TileSightPhaseBundle` 缺少 actor、SSA、region、carry 和 multiplicity 重写合同，与现有 frozen lowering 不兼容。

v0.6 将该步骤定义为 actor assignment 和 component binding 之前的 package-private `ServicePhaseProjection`。为打破“先知道 component 才能拆 access、拆完 access 才能选择 component”的循环，`WorkComponentRegistry` 同时拥有 cost-free planning、key-skeleton binding 与 calibration-payload binding；三者共享同一个 versioned descriptor authority：

实现位置冻结为 `tilesight_for_tilelang.lowering.service_projection`；它是 lowering 内部 import allowlist 中唯一可定义 projector、expanded projection 与 substitution/ledger 合同的模块。公开 `tilesight_for_tilelang` API、公共 codec 与稳定 schema 不导出这些类型；import-boundary test 必须拒绝其他模块复制定义或公共 re-export。

```text
InterpretedWork + base StructuralProjection
  -> WorkComponentRegistry.plan_coverage()
       -> immutable ComponentCoveragePlan
  -> ServicePhaseProjector
  -> ExpandedServiceProjection
  -> ModelingActorAssigner                 # 仍是唯一 actor authority
  -> WorkComponentRegistry.bind_skeleton() # Stage C；无 numeric payload
  -> ServiceClosureResolver
  -> ResourceOrderBinder
  -> TileSightAssembler                    # 仍然只做机械映射
  -> WorkComponentRegistry.bind_payload()  # C/D/E 共用；存在 numeric payload 时唯一严格 validity 入口
```

Stage C 引入冻结的 `WorkComponentDescriptorV2`。planning 不读取 numeric calibration，但 descriptor payload 正式声明角色、planner/projector、access consumption、service recipe 和 aggregation/startup validity：

```python
@dataclass(frozen=True)
class WorkComponentDescriptorV2:
    component_id: str
    descriptor_version: str
    registry_schema_version: str
    roles: tuple[Literal["origin", "service"], ...]
    accepted_work_schema: str
    accepted_kinds: tuple[str, ...]
    required_attrs: tuple[str, ...]
    accepted_attrs: tuple[str, ...]
    required_attr_values: JsonFields
    required_facets: tuple[str, ...]
    consumed_access_scopes: tuple[str, ...]
    consumed_service_resources: tuple[str, ...]
    consumed_effect_kinds: tuple[str, ...]
    logical_resources: tuple[str, ...]
    calibration_key_attrs: tuple[str, ...]
    facet_calibration_key_fields: tuple[str, ...]
    context_fields: tuple[str, ...]
    topology_key_fields: tuple[str, ...]
    conflict_policy: Literal["exclusive_component"]
    composition_policy: Literal["calibrated_workload_timing"]
    planner_id: str
    planner_version: str
    service_projector_id: str | None
    service_projector_version: str | None
    grouping_policy_id: str
    grouping_policy_version: str
    startup_policy_id: str
    startup_policy_version: str
    validity_projector_id: str
    validity_projector_version: str

@dataclass(frozen=True)
class ServiceProjectionPrerequisites:
    issue_keys: tuple[str, ...]
    required_structural_fact_ids: tuple[str, ...]
    rule_snapshot_digest: str
    evidence_ids: tuple[str, ...]

    @property
    def digest(self) -> str: ...

@dataclass(frozen=True)
class CoveragePlanningContext:
    origin_phase_id: str
    origin_phase_work_digest: str
    work_domain_digest: str
    multiplicity_digest: str
    semantic_actor_hint_digest: str
    access_universe_digest: str
    service_projection_prerequisites_digest: str

@dataclass(frozen=True)
class ServiceAlternativePlan:
    alternative_key: AlternativeOccurrenceKey
    demand_keys: tuple[ServiceDemandKey, ...]
    service_work_digest: str
    logical_bytes: int | SymbolicExpr
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class GuardedServiceGroupPlan:
    group_id: str
    placement: Literal["origin_phase", "synthetic_member"]
    composition: Literal["single_resource", "coupled_transfer"]
    required_resource_sides: tuple[tuple[str, str], ...]
    coupling_validity_id: str | None
    coupling_validity_version: str | None
    alternatives: tuple[ServiceAlternativePlan, ...]
    canonical_service_work_digest: str
    service_component_descriptor_id: str
    service_component_descriptor_version: str
    aggregation_policy_id: str
    startup_policy_id: str
    validity_key: JsonFields
    actor_domain_plan_id: str | None

@dataclass(frozen=True)
class ActorDomainPlan:
    domain_plan_id: str
    origin_phase_id: str
    ordered_service_group_ids: tuple[str, ...]
    required_role_sequence: tuple[str, ...]  # 例：load_groups, origin, store_groups
    execution_scope: str
    semantic_actor_hint_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class AlternativeDemandPartition:
    alternative_key: AlternativeOccurrenceKey
    origin_consumed_demand_keys: tuple[ServiceDemandKey, ...]
    residual_demand_keys: tuple[ServiceDemandKey, ...]

@dataclass(frozen=True)
class ComponentCoveragePlan:
    plan_id: str
    origin_phase_id: str
    origin_phase_work_digest: str
    planning_context_digest: str
    origin_component_descriptor_id: str
    origin_component_descriptor_version: str
    demand_partitions: tuple[AlternativeDemandPartition, ...]
    guarded_service_groups: tuple[GuardedServiceGroupPlan, ...]
    actor_domain_plans: tuple[ActorDomainPlan, ...]
    registry_snapshot_digest: str
    evidence_ids: tuple[str, ...]
    token_digest: str
```

同一个 registry authority 下的 descriptor hooks 必须实现四个明确、cost-free 的子合同，不能复用当前要求完整 access closure 的单一 `accepts()` 来猜 planning：

```text
match_core_work(PhaseWorkProjection, CoveragePlanningContext)
plan_origin_access_consumption(...)
project_service_work(residual alternative access facts, ...)
declare_grouping_and_startup_validity(...)
```

`WorkComponentDescriptorV2` 不允许用开放 `JsonFields` 隐藏 production contract；它显式保留现有 descriptor 的 schema/kind/attrs/facets、access/effect consumption、resource、calibration key/context/topology key 与 conflict/composition policy，并增加有版本的 planning/projector/grouping/startup/validity hooks。registry snapshot digest 绑定上述全部字段与 hook 实现版本；遗漏任一字段、未知 facet/resource/effect 或 hook 版本变化都使旧 token 失效。

`CoveragePlanningContext` 只含 expansion 前后应保持不变的 semantic/work-domain/multiplicity/actor-hint/access-universe 事实，不复用 actor assignment 后才成立的 `PhaseTopologyCostContext`。它还必须绑定本轮 `ServiceProjectionPrerequisites.digest`；P 新增/删除 issue、structural rule snapshot 变化或 C 发现新 prerequisite 后，旧 coverage plan 一律失效。若零个 core Work/origin/service candidate，guarded alternatives 不能得到逐分支等价的 service Work，或 descriptor 没有声明 aggregation/startup validity，则 planning 返回 typed partial；若任一角色出现多个合法 candidate，则以 `DAG_COMPONENT_AMBIGUOUS` failed。projector 不得猜测。

候选算法由 registry 固定执行，而不是 descriptor 自证：registry 先枚举所有带 `origin` role 的 descriptor，要求 `match_core_work()` 唯一；再对每个 residual guarded group 枚举所有带 `service` role 的 descriptor，调用各自 versioned projector 生成 canonical recipe，要求合法 `(descriptor, recipe)` candidate 唯一。零个 candidate 返回 typed partial，多个 candidate 返回 failed `DAG_COMPONENT_AMBIGUOUS`；不能由“生成一种只有自己接受的 Work”直接胜出。

`placement=origin_phase` 不按上述两步独立选择：registry 必须枚举同时声明 `roles=(origin, service)`、`required_facets` 含 `modeled_service`、匹配 core Work、消费完整 resource-side set并声明 coupling validity 的联合 descriptor。唯一联合 candidate 同时写入 plan 的 origin/service descriptor ID/version，二者必须相等；只产生一个多-resource `CostBindingDescriptor` 与一个 Timing。零个联合 candidate 为 typed partial `DAG_COMPONENT_PLACEMENT_INCOMPATIBLE`，多个为 failed `DAG_COMPONENT_AMBIGUOUS`。只有 `placement=synthetic_member` 才允许 origin 与 service descriptor不同并生成独立 phase/binding。替换 origin group 的 service descriptor、删除双 role/facet/coupling validity 或生成第二 binding 的 mutation 必须失败。

`bind_skeleton()` 重新执行候选唯一性检查，并验证 planning-context invariant、registry snapshot digest、descriptor ID/version、expanded Work recipe、demand partition、service groups、actor-domain plan、logical resources 和 calibration key skeleton。base 与 expanded topology context 本来不同，不要求两个完整 topology digest 相等；但 registry 新增/删除 descriptor、产生新的 ambiguity 或改变 validity 时，snapshot digest 会使旧 token 失效；重放出现多个 candidate 同样 failed `DAG_COMPONENT_AMBIGUOUS`。`bind_payload()` 是 Stage C/D/E 共用的唯一 numeric payload binding入口：C 对19个预期集、GEMM/attention及其他已有 payload调用；D 在最终snapshot重验或重跑已有payload时调用；E生成缺失payload后调用。它始终严格验证 calibration payload、设备/时钟、descriptor/token snapshot与完整validity。缺 payload时 `bind_skeleton()` 仍可让 C/D 诚实达到 `complete_except_cost`，但任何阶段只要输出 numeric artifact就必须先通过同一个 `bind_payload()`，不得绕过或复制 validity逻辑。

guarded alternatives 的规则是：每个 alternative 独立计算 access 与 bytes，`GuardedServiceGroupPlan.alternatives` 与 origin `PhaseWorkProjection.alternatives` 按 `AlternativeOccurrenceKey` 一一对应；各 alternative 的 source-normalized service Work 必须等于 `canonical_service_work_digest`，否则 planning partial。互斥 alternatives 之间绝不求和：service phase 的 `PhaseWorkProjection` 保留对应 alternatives，TileSight Timing 只消费 canonical Work 一次；ledger 则逐个 access occurrence 闭合。必须有 mutation test 证明任一 alternative bytes 改变会使 planning partial，且两个互斥分支不会同时计费。

`ServicePhaseProjector` 不产生简化的新 topology 类型，而是输出一份使用现有 package-private 类型、通过其全部构造后置条件的完整 `StructuralProjection`，以及每个 expanded phase 的完整 `PhaseWorkProjection`：

```python
@dataclass(frozen=True)
class OriginPhaseSubstitution:
    origin_phase_id: str
    member_phase_ids: tuple[str, ...]
    entry_member_id: str
    completion_member_id: str
    planning_token_digest: str

@dataclass(frozen=True)
class StructuralOccurrenceSubstitution:
    kind: Literal[
        "dependency",
        "carry",
        "pipeline",
        "resource_order_hint",
        "multiplicity",
        "periodic_descriptor",
        "persistent_work_unit_class",
        "native_root",
        "branch_resolution",
        "slot_family",
        "persistent_partition",
        "region_child",
    ]
    origin_occurrence_id: str
    origin_subject_ids: tuple[str, ...]
    emitted_occurrence_ids: tuple[str, ...]
    member_phase_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ProjectedTransientStorage:
    storage_id: str
    origin_access_keys: tuple[GuardedAccessOccurrenceKey, ...]
    scope: Literal["local", "fragment"]
    shape: tuple[int | SymbolicExpr, ...]
    dtype: str
    producer_phase_id: str
    consumer_phase_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ActorDomainInput:
    domain_input_id: str
    domain_plan_id: str
    origin_phase_id: str
    member_phase_ids: tuple[str, ...]
    required_member_sequence: tuple[str, ...]
    member_actor_hint_ids: tuple[tuple[str, tuple[str, ...]], ...]
    execution_scope: str
    domain_policy: Literal["strict_colocation"]
    merge_policy: Literal["forbid_cross_domain_merge"]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ActorDomainBindingView:
    domain_plan_id: str
    actor_id: str
    member_phase_ids: tuple[str, ...]
    realized_member_sequence: tuple[str, ...]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ActorAssignmentResult:
    assignments: tuple[ActorAssignment, ...]
    domain_bindings: tuple[ActorDomainBindingView, ...]

@dataclass(frozen=True)
class DerivedStructuralOccurrence:
    occurrence_id: str
    kernel: CompiledKernelKey
    kind: Literal["dependency", "storage", "region_child", "resource_hint"]
    origin_access_keys: tuple[GuardedAccessOccurrenceKey, ...]
    derivation_rule_id: str
    emitted_subject_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ExpandedServiceProjection:
    topology: StructuralProjection
    phase_work: tuple[PhaseWorkProjection, ...]
    phase_substitutions: tuple[OriginPhaseSubstitution, ...]
    structural_substitutions: tuple[StructuralOccurrenceSubstitution, ...]
    derived_structural_occurrences: tuple[DerivedStructuralOccurrence, ...]
    transient_storages: tuple[ProjectedTransientStorage, ...]
    actor_domain_inputs: tuple[ActorDomainInput, ...]
    coverage_plans: tuple[ComponentCoveragePlan, ...]
    service_ledger: tuple[ServiceConsumptionEntry, ...]
    diagnostic_occurrences: tuple[DiagnosticOccurrence, ...]
```

这里的 `topology` 必须完整携带并重写现有 `StructuralProjection` 的全部字段：phases、regions、dependencies、carries、pipeline buffers、resource-order hints、multiplicity ledger、evidence/status/diagnostics、periodic descriptors、persistent work-unit classes、native roots、branch resolutions、slot families 和 persistent partitions。不得只复制常见字段后丢弃其余结构。

每个 expanded phase 的 `PhaseWorkProjection` 必须保留 canonical Work、全部 guarded `InterpretedWork` alternatives，以及各 alternative 的 compute/raw-access/synchronization facets；service member 另带 `modeled_service`。partition 以 alternative 为索引、结构同构但 demand keys 可以不同：origin compute member 的 ledger 只认各分支 `origin_consumed_demand_keys`，每个 service member 的 modeled-service alternative 只持有对应分支 group demand keys。各分支必须得到等价 canonical service Work 和相同 grouping/startup policy，互斥 demand keys 绝不跨分支求和；不能只投影第一条分支。

构造后置条件要求 `topology.phase_ids` 与 `phase_work.phase_id` 集合完全相等且均无重复；每个 transient storage 恰有一个 producer、至少一个 consumer，所有 owner 都属于 expanded phase 集合。`StructuralOccurrenceSubstitution.origin_subject_ids` 可引用 phase、region、pipeline、carry 或其他原 occurrence，因此不会强迫 native-root/region-only 记录伪造 origin phase。

新生成的 load→compute→store RAW/SSA edge、transient storage 和 region child 没有原 dependency ID，必须进入 `DerivedStructuralOccurrence`，绑定 origin access keys 与 versioned derivation rule；不得伪装成某个原 structural occurrence 的替换结果。

投影规则：

1. 显式 `tma_copy` 已经是 transfer phase，不重复拆分；其 source/target scope-side demands 由同一个 descriptor-reviewed `coupled_transfer` origin group消费，单一 Timing 同时声明相应 logical resources；
2. 未被 origin component 消费的表达式叶子 global/SMEM read 生成前置 service member；未被消费的输出 access 生成后置 service member；
3. planning 先按 origin phase 与完整 residual service-group set 生成 `ActorDomainPlan`；每个 direct LD/ST group 绑定其 plan ID。projector 必须一一实现该 plan，生成同 ID 的 typed `ActorDomainInput`，填入实际 service/origin member IDs，并保留 semantic hints、execution scope 和 `load→compute→store` required sequence；它无权自行新建、合并或拆分 domain。`ModelingActorAssigner` 是唯一消费者和最终 actor authority，必须把该 input 的全部 members 放进同一个 `ActorAssignment` 并按 required sequence 连续出现，不能再按 Work family 拆成 transfer/scalar 两个可并行 actor；显式 producer/TMA hint 使用不同 domain plan/input，仍可产生独立 actor；
4. 对 TIR 中没有显式中间 buffer 的 load→compute 或 compute→store 边，投影生成 package-private transient fragment/local storage，使 official TileSight SSA read/write owner 唯一；它不回写 semantic KernelPlan；
5. 原 region 中的 phase leaf 被 member sequence 原位替换；原入边重接到 substitution 的 entry member，原出边从 completion member发出；RAW、carry、pipeline acquire/release、resource hint、periodic/persistent membership 和 lifetime 分别按 read/write owner 与 event semantics 重锚定，不能默认全部接 first/last；
6. carry、pipeline 等重写以 occurrence 为单位记录，允许同一 origin phase 同时参加多个 carry/pipeline；每个原 occurrence 必须在 substitution ledger 中恰有一项且 emitted occurrence 全部存在，无法唯一重锚定则 projection partial；
7. origin multiplicity 对每个 member 保持同一迭代域；完整 `MultiplicityLedger` 被重建；总 Work 数量由 access/operation fact 独立计算，禁止再次乘 origin multiplicity；postcondition 同时检查未丢失和未重复放大；
8. 每个 expanded phase 都必须在后续恰有一个 actor assignment和一个 component key-skeleton binding；对每个 `(phase_id, declared_resource)`，对应 resource sequence 中必须恰出现一次。一个 CUDA+SFU phase合法地出现在两个不同 resource sequence，不能要求“所有 resource 合计只出现一次”；
9. 每个 semantic access 派生出的 `ServiceDemandKey` 必须在 service ledger 中恰有一个 disposition；origin component 和 service member 不能同时消费同一 demand；
10. 跨 iteration、跨 actor 的 overlap 仍由 TileSight DAG scheduler 求解；adapter 不在 cost 层预先取 `max` 或 `sum`；
11. 每个 official backend phase 和 witness 必须保留 `origin_phase_id`、access/operation evidence、planning token 与 substitution ID。

actor postcondition 不只检查“每 phase 恰有一个 owner”，还必须检查 `ActorDomainInput.member_phase_ids` 两两不交；每个含 direct LD/ST 的 `OriginPhaseSubstitution` 恰属于一个 strict domain；每个 domain plan 恰产生一个 `ActorDomainBindingView`，其 member set 与 required sequence 被同一 `ActorAssignment` 精确实现。domain 外 residual phase 不得出现在任何 binding 中。mutation test 删除成员、跨 domain 复用成员、把 service member 改回 family grouping 或改变 sequence 时都必须失败。

`StructuralProjection`、`ActorDomainInput` 与 expanded substitution 仍不得穿过公开 protocol。`service_projection.py` 先把它们机械投影为窄、只读的数据视图；公开 `ModelingActorAssigner` 只消费该 view：

```python
@dataclass(frozen=True)
class ActorDomainConstraintView:
    domain_plan_id: str
    member_phase_ids: tuple[str, ...]
    required_member_sequence: tuple[str, ...]
    member_actor_hint_ids: tuple[tuple[str, tuple[str, ...]], ...]
    execution_scope: str
    strict_colocation: bool
    forbid_cross_domain_merge: bool

@dataclass(frozen=True)
class ActorPhaseView:
    phase_id: str
    actor_hint_ids: tuple[str, ...]
    execution_scope: str
    periodic_source_loop_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ActorPhaseWorkView:
    phase_id: str
    assignment_classification_id: str
    assignment_classification_version: str
    work_family: WorkFamily                 # 复用现有关闭 Literal contract
    canonical_work_digest: str
    source_phase_work_projection_digest: str
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ActorHintView:
    hint_id: str
    role: str
    execution_scope: str
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ActorAssignmentRequestView:
    topology: TopologyView                 # 现有 public 窄 view，不是 StructuralProjection
    phase_work: tuple[ActorPhaseWorkView, ...]
    actor_phases: tuple[ActorPhaseView, ...]
    actor_hints: tuple[ActorHintView, ...]
    actor_hint_snapshot_digest: str
    domain_constraints: tuple[ActorDomainConstraintView, ...]

assign(
    *,
    request: ActorAssignmentRequestView,
) -> ActorAssignmentResult
```

`ActorPhaseView` 对所有 expanded phases（domain 内外均含）显式保存 assigner 实际需要的 hint IDs、execution scope、periodic source-loop 与 evidence。Work classification只从同key的public `ActorPhaseWorkView`读取；该view由versioned bridge projector从完整`PhaseWorkProjection`机械生成，只暴露assigner真正需要的assignment classification、现有关闭`WorkFamily`、canonical Work digest、opaque source projection digest与evidence，不暴露`ModeledServiceFacet`、guarded alternative payload、service plan/token、access/effect facet或calibration selector。view constructor从source projection和关闭classification registry重算family与classification ID/version，拒绝unknown family、ID/version不匹配或调用者自填default；对应mutation必须产生typed topology/contract failure。`ActorHintView`是本次请求内唯一hint-ID→role/scope/evidence authority，snapshot digest绑定完整registry。phase/domain中每个hint ID必须恰好解析一个view，phase scope、domain scope与hint scope必须兼容；零个或多个解析均失败。禁止继续duck-type读取concrete `topology.phases`、`periodic_descriptors`或private PhaseWorkProjection属性。三个phase-ID集合 `topology.phase_ids == phase_work.phase_ids == actor_phases.phase_ids`必须完全相等；domain constraints只能引用其中成员。

`ActorDomainConstraintView`、`ActorPhaseView`、`ActorPhaseWorkView`、`ActorHintView`与`ActorAssignmentRequestView`放在现有public protocol数据层，字段不含TileLang/TVM/TileSight或package-private topology/work对象；是否进入长期codec另由现有public-schema gate决定，首版不序列化projector中间态。机械bridge必须证明topology/phase-work/actor-phase set、每个public work view的phase ID/canonical digest/classification evidence与private `PhaseWorkProjection`一一对应，且hint registry/snapshot、execution scope、periodic loop identity与private domain input无损相等。assigner protocol的类型/import allowlist只允许这些public views，静态gate拒绝`PhaseWorkProjection/ModeledServiceFacet/ComponentCoveragePlan`。删除residual explicit-TMA/persistent hint、改变role/scope、替换privatefacet却伪造相同source digest、让assigner读取private facet/token或让bridge依赖额外duck attribute的mutation必须失败；不影响public classification的private实现替换不得改变actor结果。`StructuralProjection`的import allowlist只增加`lowering/service_projection.py`，`protocols.py`、public`__init__`与codec仍不得import/re-export它。

assigner 先处理 `strict_colocation` domain constraint：验证逐 member hints 兼容、scope 相同，把全部 members 放入一个 actor 并采用 required sequence，同时输出可审计 `ActorDomainBindingView`；首版禁止不同 strict domain 相互合并。随后才对不属于任何 domain 的 residual phases 使用现有 explicit-hint/family 规则。synthetic service phase的assignment classification由`ActorPhaseWorkView`明确传入，不允许assigner回读原`interpreted`或private projection后遗漏它。actor policy authority仍只有这一实现；private bridge只投影视图并执行等价性后置条件，不做assignment决策。

`ResourceOrderBinder` 遵循同一公开边界，不能继续从 `TopologyView` duck-type 读取 private `dependencies`：

```python
@dataclass(frozen=True)
class ZeroDistanceDependencyEdgeView:
    edge_id: str
    source_phase_id: str
    target_phase_id: str
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ResourceOrderHintView:
    hint_id: str
    resource: str
    ordered_phase_ids: tuple[str, ...]
    origin_occurrence_id: str
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ResourceOrderRequestView:
    phase_ids: tuple[str, ...]
    zero_distance_edges: tuple[ZeroDistanceDependencyEdgeView, ...]
    resource_order_hints: tuple[ResourceOrderHintView, ...]
    actors: tuple[ActorAssignment, ...]
    cost_bindings: tuple[CostBindingDescriptor, ...]
    source_topology_digest: str

bind(*, request: ResourceOrderRequestView) -> tuple[ResourceOrderBinding, ...]
```

private bridge 必须证明 `phase_ids` 与 expanded topology 完全相等，`zero_distance_edges` 恰等于全部 `iteration_distance=0` 且非 self-edge 的 dependency occurrence，`resource_order_hints` 恰等于 expanded topology 的完整 hint occurrence，edge/hint ID、origin 与 evidence 无丢失；actor sequence 与 cost binding 直接使用上游 frozen 输出。每个 resource sequence 必须是 zero-distance dependency、actor sequence 与该 resource 全部 hint 的共同线性扩展；hint 引用 foreign phase、与其他约束成环或互相冲突时返回 typed topology failure，不能忽略 hint。binder 只能读取 request 的声明字段。删除/增加一条 edge/hint、逆转 hint、改变 distance、引用 foreign phase 或依赖 concrete `topology.dependencies/resource_order_hints` 的 mutation 必须失败。`ResourceOrderRequestView` 与 actor request view 一样位于窄 public protocol 数据层，不携带或导出 `StructuralProjection`。

#### 4.5.1 Access grouping 与 startup 计数

多个 direct access 是否合并会改变 phase 数、startup 次数和 dependency，因而不再作为开放问题。首版采用保守、确定性的 grouping key。只有以下字段全部相同才允许进入一个 service member：

```text
origin_phase_id
+ direction
+ transport
+ source_scope / target_scope
+ actor_domain_plan_id
+ dependency frontier
+ pipeline/lifetime anchor set
+ iteration multiplicity
+ registry-issued service-group validity key
```

read 与 write、不同 `service_resource`、dependency frontier 或 pipeline/lifetime anchor 默认永不合并。唯一例外是 registry-issued `composition=coupled_transfer`：它必须绑定同一 semantic transfer occurrence、精确 `required_resource_sides` 与 versioned coupling validity，并生成单一 end-to-end Work/Timing；group 内各 demand 仍分别进入 ledger与 logical-resource declaration。这里使用 planning 阶段已冻结的 `actor_domain_plan_id`，而不是 projector 后才产生的 input ID。grouping key 与 aggregation/startup policy 完全来自 registry-issued `GuardedServiceGroupPlan`，projector 不读取 calibration 表或自行选择 component。每个 group 只计一次对应 calibration 的 startup；普通 single-resource group 的 bytes 是单个 alternative 内 demand logical bytes 之和；coupled-transfer bytes/shape 使用 descriptor 的 end-to-end recipe，禁止简单把 HBM 与 SMEM side bytes相加。互斥 alternatives 之间不相加，并要求其 source-normalized canonical Work 等价。descriptor 若没有声明 multi-demand/coupling aggregation validity，则即使其他字段相同也必须拆开或失败。grouping decision、每个 alternative 的 demand keys、resource sides、planning token 和 startup provenance 必须进入 ledger 与 digest；`bind_skeleton()` 验证 selector skeleton，`bind_payload()` 再验证实际 calibration payload 满足 token validity。

slot-family access 只有在 base `StructuralProjection.slot_families` 已携带 canonical family proof、各 alternative 指向同一逻辑 slot role 时才允许归入同一 guarded group；缺少该 proof 时 projection partial，不能仅按 buffer 名称或 shape 合并。

这仍不是新的公共 graph schema，而是 base structural facts 在 official TileSight assembly 前的私有、完整且可验证的 expanded projection。

### 4.6 Service/capability 状态总函数

`service_status` 正式加入 `ResultObservations`、`ResultDecision`、`TileSightLoweringResult` 和公开 codec，而不是只出现在报告表格：

```python
ServiceStatus = Literal["complete", "partial", "unsupported", "failed"]

@dataclass(frozen=True)
class AxisStatusObservation:
    axis: Literal[
        "semantic", "work", "service", "topology", "launch", "cost", "execution"
    ]
    status: str                           # 必须属于该 axis 的 versioned status registry
    reason_code: str                     # 开放但 versioned 的 diagnostic/boundary namespace
    occurrence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ReadinessReportEnvelopeV2:
    lowering_request_key: LoweringRequestKey
    canonical_request_id: str
    report_schema_version: str
    report_projector_id: str
    report_projector_version: str
    consumed_static_observation_digest: str
    report_payload_digest: str
    failure_error_code: str | None
    report: TileSightReadinessReport       # 现有 data-only report payload

@dataclass(frozen=True)
class ResultObservationsV2:
    request_key: LoweringRequestKey
    request_scope: LoweringScope
    axis_observations: tuple[AxisStatusObservation, ...]
    capability_assessment: CapabilityAssessment
    readiness_report: ReadinessReportEnvelopeV2
    readiness_report_digest: str
    readiness_postcondition: Literal["not_run", "passed", "failed"]
    readiness_postcondition_reason: str | None
    failure_error_code: str | None       # 仅 preflight axis failure；不承载未来 artifact failure
```

每个轴至少有一条 observation；join 使用该轴现有 `_STATUS_PRIORITY`，同优先级 occurrence 以 stable occurrence ID 排序选择 primary reason，而不是依赖输入 tuple 顺序。所有 reason/occurrence 仍完整保存。`ResultObservationsV2` constructor逐项强制：`request_scope == request_key.request_scope`、`capability_assessment.request_key == request_key`、`readiness_report.lowering_request_key == request_key`、`readiness_report_digest == canonical_digest(readiness_report)`；envelope的selector/static-observation digest还必须与当前request membership ledger及axis observations重算值一致。assessment的selector membership projector/digest同样与当前request ledger精确一致，每个axis observation subject都必须属于该membership闭包。`derive_preflight()`再次重算并验证这些等式，不只信任已构造observations。整体替换另一个request/scope的自洽envelope、只换envelope digest、跨request替换assessment、扩大/缩小selector后复用stale assessment或混入selector外diagnostic/demand的mutation必须失败。`failure_error_code`与“至少一个joined preflight axis为failed”严格iff：非failed axes全集时必须None；存在failed时必须是非空adapter `ERROR_CODES`，并逐项等于固定轴优先级选出的primary failed occurrence所携带typed code。多轴failed仍保留所有occurrence，但primary/code由固定轴序和stable occurrence ID唯一决定；删除code、换成次级轴code、重排tuple改变primary或调用点自选default的mutation必须失败。artifact contract failure只属于后续`OfficialCallOutcome/finalize_result()`，不得回写observations。现有`TileSightReadinessReport`本身只有request ID/template/scope/receipts，不假定它已经拥有adapter request key或projector元数据；`ReadinessReportEnvelopeV2`在adapter official-readiness boundary机械包装完整data-only report。其constructor始终重算并要求内层`request_id == canonical_request_id(lowering_request_key)`，再重算原report payload digest、consumed static observations digest和envelope digest；禁止为已有request key复用`lowering.unresolved`等通用ID。

template/scope校验按inner readiness state冻结：`complete_except_cost` 必须同时携带非空 request template与requested scope，且逐项匹配outer request key/content和`request_scope`；`not_ready|failed`允许二者为None，因为multi-launch/semantic partial可能尚无executable template，但若任一存在就必须完整匹配，不能部分或跨scope拼接。缺template/scope时必须有非空、typed blocker receipt/reason并进入envelope digest，outer scope只能来自`LoweringRequestKey`，不得从缺失inner字段猜测。`failure_error_code`仅在state=failed时非空且必须属于adapter `ERROR_CODES`，由closed typed blocker mapping产生：official static assembly/probe exception→`EXTERNAL_COMPONENT_FAILED`并保留boundary/provenance；schema/digest/postcondition合同破坏→`INTERNAL_INVARIANT_VIOLATION`；其他state必须None。每个已有request key（包括10个 reviewed multi）都由wrapper生成canonical nonready report。positive tests覆盖multi无template、semantic partial无template、probe exception外部码；跨specialization/request替换内层report、把通用unresolved ID复用给两个request、删除blocker receipt、把probe exception改成internal、payload tamper伪装external、改写receipt/static observation或仅替换digest的mutation必须失败。

V2 codec只编码/解码 envelope的规范 data-only payload并带显式 schema version；它不从全局 digest store查找 report，也不接受缺少 key/projector/static-observation fields 的 legacy observations。当前 in-memory `TileSightReadinessReport` 必须先经唯一 wrapper projector生成 envelope再进入 decision；历史 artifact只作审计输入，不建立双写兼容路径。

central decision 由显式 schema 与唯一总函数承载：

```python
@dataclass(frozen=True)
class PreflightDecisionV2:
    request_key: LoweringRequestKey
    request_scope: LoweringScope
    requested_capability: Literal["achievable_latency"]
    request_content_digest: str
    official_static_structure_digest: str
    execution_binding_digest: str
    artifact_context_projector_id: str
    artifact_context_projector_version: str
    artifact_context_digest: str
    decision_status: Literal[
        "ready", "failed", "semantic_incomplete",
        "work_incomplete_or_opaque", "service_incomplete",
        "capability_unresolved", "readiness_incomplete", "unsupported_execution",
        "unsupported_scope", "topology_or_launch_incomplete",
        "cost_incomplete", "execution_incomplete",
    ]
    semantic_status: SemanticStatus
    work_status: WorkStatus
    service_status: ServiceStatus
    topology_status: TopologyStatus
    launch_status: LaunchStatus
    cost_status: CostStatus
    execution_status: ExecutionStatus
    capability_assessment_digest: str
    blocking_occurrence_ids: tuple[str, ...]
    primary_reason_code: str
    readiness_report_digest: str
    readiness_state: Literal["complete_except_cost", "not_ready", "failed"]
    expected_artifact_kind: Literal["none", "periodic", "full_native"]
    official_call_allowed: bool
    error_code: str | None

@dataclass(frozen=True)
class OfficialArtifactMetadata:
    artifact_kind: Literal["periodic", "full_native"]
    artifact_digest: str
    artifact_digest_schema_version: str
    artifact_digest_projector_id: str
    artifact_digest_projector_version: str
    request_key: LoweringRequestKey
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class OfficialCallOutcome:
    request_key: LoweringRequestKey
    authorized_preflight_digest: str
    performed: bool
    status: Literal["not_run", "succeeded", "failed"]
    candidate_artifact: OfficialArtifactMetadata | None
    artifact_postcondition: Literal["not_run", "passed", "failed"]
    primary_reason_code: str
    error_code: str | None
    evidence_ids: tuple[str, ...]

@dataclass(frozen=True)
class ResultDecisionV2:
    preflight: PreflightDecisionV2
    preflight_digest: str
    outcome: OfficialCallOutcome
    overall_status: Literal[
        "complete", "failed", "semantic_incomplete",
        "work_incomplete_or_opaque", "service_incomplete",
        "capability_unresolved", "readiness_incomplete", "unsupported_execution",
        "unsupported_scope", "topology_or_launch_incomplete",
        "cost_incomplete", "execution_incomplete",
    ]
    artifact_kind: Literal["none", "periodic", "full_native"]
    artifact: OfficialArtifactMetadata | None
    official_call_performed: bool
    primary_reason_code: str
    error_code: str | None
    strict_exit_code: Literal[0, 2, 3]
```

`ResultDecisionV2` 通过嵌入完整 preflight 保留并公开 request key/scope、七轴 joined statuses、assessment digest/blockers、readiness、expected artifact、artifact-context commitments 与历史 `official_call_allowed`；不能只留 opaque digest。`request_scope` 必须等于 `request_key.request_scope`。`derive_preflight()` 从 observations、readiness envelope、selector/structural-closure ledger和execution binding机械重算 `request_content_digest`、`official_static_structure_digest`、`execution_binding_digest`，再由versioned projector生成 `artifact_context_digest`；这些字段全部进入preflight digest。periodic request也使用canonical `execution=not_requested` binding digest，不能留空。构造器从完整嵌入payload重算 `preflight_digest`，验证outcome/performed/final artifact metadata一致，并为公共result提供逐项只读forwarding。preflight允许后official call失败时，历史`official_call_allowed=True`、`official_call_performed=True`与final `artifact_kind=none`是合法且必须保留的事实，禁止再把授权等同于最终artifact existence。

live `PeriodicArtifact/FullNativeArtifact` 只由现有 `TileSightLoweringResult.artifact` 持有，绝不进入 data-only decision/codec。`OfficialArtifactMetadata` 只保存 kind、digest schema/projector identity、digest、request 与 evidence。versioned digest projector 的冻结输入为：preflight中已承诺的request content/static structure/execution binding/artifact-context digests、live official assembly的structural fingerprints（periodic DAG，或KernelIR/RegionIR）、typed numeric schedule/result summary与evidence；它读取live object生成规范摘要但不序列化live object或依赖`repr()`。projector/schema/version进入decision/cache digest。official call handler在内存中从preflight commitments+live artifact机械生成metadata；三参数 `finalize_result(preflight, outcome, live_artifact)` 不做全局lookup，而是从preflight取得全部content/binding commitments，从live object重算official structural/numeric摘要并验证与commitments和metadata digest一致。metadata kind当且仅当live runtime type/scope对应，metadata/request与preflight key精确相等。跨request、跨kernel、旧specialization、旧root/topology/binding、同数值不同official IR或替换live payload的mutation一律失败；不引入隐式artifact store。

Outcome 是以下三个互斥状态，不使用错误的字段级连锁 iff。三种状态（包括 candidate=None 的 `not_run/failed`）都必须携带 request key 与其授权/禁止调用的完整 preflight digest；唯一 official-call handler 从该 preflight 机械构造 outcome，`ResultDecisionV2` constructor验证 `outcome.request_key == preflight.request_key` 且 `authorized_preflight_digest == preflight_digest`，candidate存在时再验证 candidate key同样相等。把 request-A 的 failed/not-run outcome换给request-B、替换preflight后重算外层decision digest或复用旧授权digest的mutation必须失败：

| status | performed | candidate | artifact postcondition | outcome error |
|---|---:|---|---|---|
| `not_run` | false | None | `not_run` | None |
| `failed`（official call exception） | true | None | `not_run` | 非空 adapter-owned boundary code |
| `succeeded` | true | type/scope/request/digest metadata | `passed` 或 `failed` | None；postcondition failure 由 finalize 映射为 `ARTIFACT_INVALID` |

final complete 时 `ResultDecisionV2.artifact` 与 outcome candidate metadata 必须逐项相等，且 `TileSightLoweringResult.artifact` 的内存校验 digest相同；任何 failed/incomplete final result 的公开 live artifact 与 final metadata 必须为 None，但 invalid candidate metadata 可留在嵌入 outcome 供审计。字段组合本身畸形由 dataclass constructor 直接拒绝；合法的 call failure、live/metadata mismatch 或 postcondition failure由 `finalize_result()` 确定性转成 failed。data-only codec 只 round-trip preflight/outcome/decision metadata，明确拒绝遍历或编码 live TileSight artifact；`TileSightLoweringResult.request_id/key` 与 metadata逐项一致。

各轴保留现有强类型状态集合。调用 `derive_preflight()` 前先运行现有 static-readiness validator：request/scope、semantic/work/service/topology/launch 中被 report schema 明确声明消费的 static 字段或 report 自身合同若矛盾，validator 产生 `state=failed`、failed postcondition 和 typed reason；它不消费 execution axis。cost payload 加载失败、execution/official call runtime failure等后续状态不反向修改这份 static report。第一阶段 `derive_preflight()` 只消费 axes、assessment 与完整 readiness payload，不读取尚不存在的 artifact，也绝不覆盖 readiness state：

| Preflight 条件（从上到下首个命中） | decision | expected artifact / call | primary reason / error code |
|---|---|---|---|
| request scope × launch/execution 违反现有 scope invariant：full-native 携带 periodic-only projected binding，或 periodic request 的 execution 非 `not_requested` / launch 被标成 full-native `complete` | `failed` | `none / false` | `REQUEST_SCOPE_INVARIANT_VIOLATION / INTERNAL_INVARIANT_VIOLATION` |
| 任一 joined axis 为 failed | `failed` | `none / false` | 固定轴序 primary reason / observations 中 adapter-owned failure code |
| semantic 非 complete | `semantic_incomplete` | `none / false` | semantic reason / `None` |
| full-native execution 为 unsupported | `unsupported_execution` | `none / false` | execution reason / `UNSUPPORTED_STRUCTURE` |
| topology 或 launch 为 unsupported | `unsupported_scope` | `none / false` | 固定轴序 reason / `UNSUPPORTED_STRUCTURE` |
| topology 非 complete，或 launch 不满足 scope（periodic=projected container，full-native=complete） | `topology_or_launch_incomplete` | `none / false` | 固定轴序 reason / `None` |
| work 非 complete（含 symbolic/opaque/unsupported） | `work_incomplete_or_opaque` | `none / false` | work reason / `None` |
| service 非 complete（含 unsupported） | `service_incomplete` | `none / false` | service reason / `None` |
| assessment 对 achievable latency 仍 blocking | `capability_unresolved` | `none / false` | `CAPABILITY_UNRESOLVED / None` |
| readiness state 为 `failed`（合法组合要求 postcondition 同为 failed） | `failed` | `none / false` | report/postcondition reason / envelope 中closed typed blocker映射的adapter error code |
| readiness state 为 `not_ready`（合法组合要求 postcondition 为 passed） | `readiness_incomplete` | `none / false` | stable report blocker / `None` |
| cost 非 complete（partial/unsupported/not-requested） | `cost_incomplete` | `none / false` | cost reason / `None` |
| full-native execution 为 partial/not-requested；periodic 的非法组合由首行 scope invariant 拒绝 | `execution_incomplete` | `none / false` | execution reason / `None` |
| 以上均未命中，且 readiness=`complete_except_cost`、postcondition=`passed` | `ready` | scope 对应 `periodic|full_native / true` | `PREFLIGHT_READY / None` |

上表每一行的 `PreflightDecisionV2.readiness_state` 和 `readiness_report_digest` 都逐项复制嵌入 envelope 内的 `TileSightReadinessReport` 及其重算 digest，没有“按 decision 推导 readiness”的隐含列。尤其，static report 已为 `complete_except_cost` 后，即使 calibration loader 令 `cost_status=failed`，或后续 execution/official-call 失败，decision 会进入 `failed`，但 readiness 仍保持原值；只有 static-readiness validator 本身能够产出 failed readiness report。

`ResultObservationsV2` constructor 对 readiness state × postcondition 的 3×3 笛卡尔积执行 versioned legality matrix：首版只允许 `complete_except_cost+passed`、`not_ready+passed`、`failed+failed`；其余六种组合（包括任一 `not_run`）均在进入 `derive_preflight()` 前以 typed contract error拒绝。property tests遍历全部九种组合，证明合法三种分别只能进入继续判定、`readiness_incomplete`、`failed`；ready 的必要条件显式包含 `complete_except_cost+passed`。若未来需要保存 validator 尚未运行的中间态，必须使用独立 pre-observation 类型，不能把它传给 preflight。

第二阶段 `finalize_result(preflight, outcome, live_artifact)` 是另一张总函数；`live_artifact` 仅为 in-memory `PeriodicArtifact | FullNativeArtifact | None`，不进入 codec：

| 条件 | final result |
|---|---|
| preflight 不允许调用，outcome 为 `not_run` 且 live artifact=None | 结果复制 preflight incomplete/unsupported/failed 状态，无 artifact |
| preflight 不允许调用，但 outcome 表示 performed 或 live artifact 非空 | failed，无公开 artifact；保留 outcome审计，`OFFICIAL_CALL_FORBIDDEN / INTERNAL_INVARIANT_VIOLATION` |
| preflight 允许但 outcome 未执行 | failed，`OFFICIAL_CALL_NOT_RUN / INTERNAL_INVARIANT_VIOLATION` |
| official call 抛错 | failed，无 artifact；primary reason 保留 boundary，error 使用对应现有 adapter-owned code，默认 `EXTERNAL_COMPONENT_FAILED` |
| call succeeded，但 artifact kind 与 expected 不同或 postcondition failed/not-run | failed，无 artifact；`ARTIFACT_POSTCONDITION_FAILED / ARTIFACT_INVALID`（not-run 属 internal invariant） |
| call succeeded、kind 相符、postcondition passed | complete，保留对应 official artifact，error `None`、strict exit 0 |

`primary_reason_code` 属于开放、versioned diagnostic/boundary namespace；`error_code` 严格属于现有 adapter-owned `ERROR_CODES`。`complete_except_cost` 只是 preflight readiness，不是 artifact，也不允许 numeric call。`official_call_allowed` 仅属于 preflight；最终结果记录实际是否调用，不能再用 `artifact_kind` 倒推授权。preflight/outcome/result digest 与 public result 必须逐项一致，strict exit code延续现有 0/2/3 合同。property tests 覆盖“preflight ready→call→finalize”、所有合法不调用路径，以及 forbidden-preflight × performed-outcome/live-artifact 的 Cartesian 反例；禁止产物后置条件反向参与调用授权。

`readiness_state` 与 `readiness_report_digest` 原样转发现有 static `TileSightReadinessReport`，只回答“除 numeric cost payload 外能否合法 assembly/probe”，不随 cost/execution 后续完成而反向变成 not-ready。cost 决定 preflight 是否允许 official numeric call；它不改写已经通过的 static readiness。digest、状态或 public readiness report 任一不一致均由构造后置条件拒绝。

报告中的简化 `support` 也只能由 central disposition 派生，scanner 无权填写或覆写：

```python
SupportDisposition = Literal[
    "supported", "partial", "unsupported", "failed",
    "external_failed", "entry_unavailable",
]
```

固定优先级为：entry provider unavailable → `entry_unavailable`；TileLang/external lowering failure → `external_failed`；adapter entry failure、任一 axis/contract failure → `failed`；无 failed 且命中已审阅 unsupported axis/boundary → `unsupported`；decision complete 且 artifact 合法 → `supported`；其余 → `partial`。`DAG_COMPONENT_AMBIGUOUS` 因而只能是 failed，10 个 reviewed multi-launch 只能是 unsupported，均不能被 scanner 洗成 partial。

raw diagnostic severity 不再直接决定 complete 与否。结果后置条件遍历全部 `DiagnosticOccurrence`：未包装 occurrence、未解析 subject、或 resolved impact 仍阻塞 requested capability 时拒绝 complete；raw severity 为 error 但 resolved impact 对 achievable latency 不阻塞时允许保留。`overall_status/error_code/executable_scope/artifact` 全部由同一 `ResultDecision` 派生，调用点不得再次按 error 数量分支。

`service_status=complete` 要求最新 guarded semantic access universe 与派生 service-demand universe 已精确分区、unsupported 与 unresolved/failed 分区为空、每个 external residual demand 所属 `ModeledServiceFacet` 为 complete、每个 internal demand 在 origin-consumed partition 与 ledger 中有唯一 typed owner。`modeled_service=None` 仅在“无 external demand/全部 internal demand 已接管”且 demand partition、planning token、owner evidence 完整时合法；symbolic bytes、unresolved external service、planning ambiguity 或 ledger 漏项均使其 partial。该轴及 assessment digest 必须进入 report、cache/fingerprint、manifest 与 round-trip/mutation tests。

cache/content digest 至少绑定：`ModelingIntent`、diagnostic occurrence universe、`CapabilityAssessment`、typed effect ownership、guarded access 与 service-demand universe、service ledger、component registry snapshot、structural rule snapshot、planning/prerequisite token 和 decision schema version。Cartesian/property test 覆盖各轴的完整注册状态集合、两种 request scope、assessment ready/blocking 与 artifact postcondition，证明总函数完备、确定且 codec round-trip 不改变 decision。

## 5. 分阶段实施计划

### Stage 0：冻结基线与合同测试

工作：

- 固定 TileOps、TileLang、adapter、TileSight revision，191 个观察 class、specialization 参数和 H200 环境；
- 环境身份必须进一步绑定 adapter base tree、所有未提交但参与 capture 的脚本摘要、Python/Torch/CUDA/driver、GPU 架构与锁频；fresh capture 顶层携带该环境 digest，不能只由生成 baseline 的后处理工具声称环境；
- baseline 解释/生成代码使用独立 generator identity，绑定 contracts、projector 和两个 manifest builder 的实际文件 SHA-256；capture environment 与 generator identity 共享同一 adapter base，但不能用旧 HEAD tree 冒充未提交生成代码；
- entry attempt 的 surface 身份必须来自 versioned entry-provider snapshot 中的 `tke1` concrete entry 或 `tlg1` unresolved launch group；禁止按 class/attribute 名称动态拼接另一套 surface ID；
- 生成不依赖 compile/profile cache 的 fresh-compile baseline；
- 所有入口先生成 2.4 节 `EntryAttemptKey`；成功取得 PrimFunc 后再生成 `CompiledKernelKey`。pre-call/external failure 绑定 attempt key，call/access/phase occurrence 绑定 compiled key；
- 按 2.4 节 policy 冻结 `LoweringRequestKey` baseline：每个 concrete compiled kernel 恰有一个 full-native `kernel_latency` obligation，periodic descriptor 逐 occurrence 生成 `periodic_witness`；
- 每个 request 绑定冻结的 achievable-bound `ModelingIntent`。canonical product selector 与 periodic occurrence selector 都由 constructor 重算；subject resolution 同时保存实际 key 与由 request+key 重算的 digest；
- native/periodic region 先进入独立 `SubjectOccurrenceRecord` universe，request 与 resolution 都只能引用其中成员；occurrence 与 resolution evidence 分别可重算，禁止 request/resolution 循环自证一个不存在的 periodic selector；
- 顶层 entry disposition 冻结为 `concrete_primfunc`、`entry_provider_unavailable`、`adapter_entry_failed`、`external_lowering_failed` 四个互斥 attempt-key 集合，每个 attempt 恰属于一个；前 PrimFunc binder/signature specialization 等 adapter-local 失败进入第三类，不能冒充 integration unavailable 或 external failure。13 个 adapter-local hard-failure 中已取得 PrimFunc 的项仍属于 concrete，并以 compiled-key-bound codec/effect/policy failure occurrence 表示；class-level 只生成允许 mixed 的派生汇总；
- 分别冻结 observed call set、完整 eligible semantic access universe、unconsumed access set、launch 四分、13 个 adapter-local hard-failure set、19 个 cost-closed result-conflict 预期回归集及反例集；
- launch evidence 必须 complete、非空并严格分区；accepted review 逐 compiled key/PrimFunc 绑定。每个 request/call/access/effect occurrence 都发布恰一 launch-projection ledger 项，不允许只在 kernel 汇总层保存 cardinality；
- call/access/effect 必须另有可重算的 `SemanticOccurrenceOwnerRecord`，使 decoder 能验证每条 launch projection 的 compiled owner；opaque digest 集合本身不足以阻止跨 kernel 重挂；
- 13 个 hard failure 保存精确 stage、adapter boundary、subject、诊断、exception 与 evidence digest；semantic-stage 四项保留 compiled identity，不能退化为 class-level 计数；
- 为本文 4.1–4.6 的后置条件建立 failing contract tests；
- 对最新 global→fragment 普通 LD/ST calibration 做正式前置验收：CUPTI provenance、保留的 activity summary、锁频前后状态、audited generated CUDA、CTA/iteration 无复用地址式、payload/manifest digest、selector validity、rebuild determinism 和 loader 篡改拒绝均通过后，将其作为后续 Stage C 的已验收 cost 输入；Stage A 不以无 planning token 的方式提前消费它。

Gate：

- 基线可重复生成，所有 class/occurrence/guarded-access-key/request-key 集合及 digest 完全一致；
- entry 四个 attempt-key 集合互斥且并集等于观察全集；精确 28 个 integration unavailable 带 `adapter_attempted=false`，`BmmFp8Kernel` 单独 external failed，adapter entry failures 带 `adapter_attempted=true` 与 adapter-owned boundary；
- request obligation policy 可重放；每个 concrete compiled key 恰有一个 `kernel_latency` obligation，periodic request 与 occurrence 一一对应；旧 summary 的 5 个 multi-launch 必须保留为子集，fresh launch audit 审阅得到的 10 个 obligation 稳定停在 launch/topology typed unsupported，不从 request inventory 消失；
- scanner 只读，不修改 registry；
- 所有当前可产出 latency 的 kernel 结果保持不变；
- global→fragment calibration 从 candidate 变成经 Stage-0 gate 接受的 calibration-pack 输入；它只覆盖 ordinary coalesced read，不外推到 store、global↔SMEM 或 direct-SMEM；
- baseline manifest 记录内容来源、revision、schema 与 digest，后续 Stage 只允许从它或上游 Stage manifest 派生分母。

### Stage A：achievable address policy 与 result consistency

工作：

- raw access facet 只补齐自身可证明的 address/scope/effect facts并保持原 proof status；transport、service resource 与 assumption 由 4.2 节独立 modeled-service projector 派生，不回写 raw access；
- 让普通 global LD/ST 与 TMA 分流；
- 实现 4.3–4.6 的 occurrence identity、`CapabilityAssessment`、static readiness payload、preflight/outcome/final decision schema与守恒合同；在正式 V2 registry/prerequisite/service token 尚未由 P/C 生成时，assessment 必须如实保持 service blocking，不得构造临时 token；
- central decision、公开 result、cache digest 和结果后置条件改为消费同一 assessment；
- 删除所有依赖 diagnostic 文本或无条件 error 数量的 readiness 判断。

Gate：

- Stage-0 的 19 个 cost-closed result-conflict product-request 主键保持完全相等，并作为 Stage-C 必须恢复 numeric 的冻结预期集；Stage A 不调用 official numeric path，也不为它们建立 legacy/no-token 特例；
- local/fragment diagnostic 只有在正式 origin-component typed consumption、V2 descriptor、planning/prerequisite token 与 ledger 均存在时才不阻塞；Stage A 尚无这些输入时必须稳定报告 service incomplete。已经由 copy phase 消费的 global service 不得重复计费；
- 每个结果保留 raw `DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE` evidence、resolved impact 与 assessment digest；
- 每条解除 blocking 的 diagnostic occurrence 都必须以稳定 occurrence ID 关联完整 subject access keys/effect IDs；删除一个 subject、按 message/code 误关联或只闭合部分 subject 的 mutation 必须失败；
- atomic/reduction/unknown effect 反例继续拒绝；
- direct-global/SMEM 未闭合反例在 Stage C 前继续拒绝；
- 不新增 kernel-name rule；
- GEMM 与 attention 的既有 artifact 只作冻结回归证据；新版 central decision 在 P/C 完成前不伪造 numeric artifact。P/C 后必须通过同一新版链路恢复其 DAG 数值和 witness。

### Stage B：当前 TileOps call semantic closure

工作：

- 从 Stage-F upstream manifest 的 `latest_observed_call_universe = Stage-0 baseline + F typed delta` 导出所有 opaque/unknown call occurrence；不先运行一个注定因 `R_F_pending` 失败的 B0；
- 按 canonical symbol、signature、argument role、result use 和 effect 聚类；
- 为可解释 surface 注册 `CallSemanticDescriptor`；
- control/sync/atomic/RNG/SFU/math call 各自保留真实 effect；
- 只有具有已审阅 ABI/effect boundary 的真实 extern 才能标成 `true_extern_unsupported`；其他未解释 occurrence 保持 opaque，并使 Stage B 不通过；
- descriptor 只生成 semantic effect/result/histogram，不声明 component 或 calibration。
- call semantic（例如 `access_ptr`）若产生新的 derived access，必须输出 compiled-key-bound delta occurrence；原 access 若被规范化/替代，也必须有 supersession disposition，不能静默新增或消失。

Gate：

- latest observed call occurrence 集合必须逐项落入 typed semantic 或已审阅 true-extern-unsupported，且与 Stage-0 baseline + typed `CallUniverseDelta` 精确全等；
- 目标支持集合中的每个所属 kernel 至少达到 `semantic_complete`；不能通过批量 unsupported 消除 unknown；
- 不存在因 kernel family/name 获得 semantic completeness 的路径；
- 新 descriptor 产生的 canonical Work 可被 `WorkComponentRegistry` 独立选择；semantic descriptor 与 component registry 不存在重复 cost authority；
- maintainability catalog 中 surface→Work→component→calibration→test 反向追踪链可查询，但不参与 production routing；
- unknown call 不再被统一伪装成 arithmetic 或 barrier；
- semantic 完整并不自动宣告 cost 完整。
- 形成 `latest_semantic_access_universe = Stage-0 raw access universe + Stage-B derived delta - proved superseded occurrence`，并冻结精确集合/digest供后续 P/C 使用。

### Stage P：闭合 ServicePhaseProjection 的结构前提

Stage C 需要 dependency frontier、region owner、carry/pipeline/lifetime anchor、multiplicity、slot-family proof 和 semantic actor hints；这些前提不能留到 Stage D 才处理。Stage P 只闭合 service projection 所需的窄结构，不宣告完整 official topology：

```text
Stage-B R_target_supported request set
  -> request-selector phase/access membership ledger
  -> projection-prerequisite audit
  -> typed prerequisite issue union
  -> versioned structural prerequisite rule
  -> full Stage-P replay
  -> prerequisite-complete base StructuralProjection
```

每轮 prerequisite audit 产生冻结的 `ServiceProjectionPrerequisites`，其 stable issue key 由 compiled kernel、origin phase、缺失 fact kind、subject IDs 与 rule/evidence digest 构成，不依赖日志文本或扫描顺序。`CoveragePlanningContext`、planning token、P/C manifest 都绑定其 digest。

Gate：

- 每个 `R_target_supported` request 的 selector membership 与 request content/root digest一致；每个 selected origin phase 都有唯一 dependency frontier、region ownership、multiplicity、actor-hint domain，以及所有涉及 carry/pipeline/lifetime/slot-family 的 occurrence-level anchor；共享 phase可去重审计，但必须保留完整 request→phase membership；selector 外 phase不得参与该 request的 prerequisite complete 判定；
- issue 只能由 fact-driven structural rule 解决，禁止按 kernel family/name；共享 rule 变化必须完整重放 Stage P；
- Stage P 不生成 service phase、component binding、official artifact 或 latency；
- Stage C 若仍发现新的 typed prerequisite issue，必须回退 Stage P、更新 monotonic issue-history manifest 并完整重放 P/C，直到一次完整 C 扫描不再产生新 prerequisite issue；
- 每轮记录 input issue set、resolved/new/remaining set、structural-rule snapshot、component-registry snapshot 与 output projection digest。在相同两个 snapshot 下，若 remaining issue set 与前一轮相同且没有新 fact/evidence，即判定 deterministic no-progress failure；issue set 重复、振荡或超过冻结迭代上限同样失败。失败保持在 P/C，不得跳到 F/D，也不得靠重跑碰运气。

### Stage C：完整 ServicePhaseProjection 与 access service closure

工作：

- 从 Stage-B manifest 动态计算完整输入：

  ```text
  M_C = {
    RequestAccessMembershipKey(request, access_key)
    | request ∈ R_target_supported
    ∧ access_key is selected by request's frozen selector ledger
  }

  A_C = unique access_key projection of M_C

  M_all = M_C ⊎ M_reviewed_multi_unsupported
              ⊎ M_reviewed_true_extern_unsupported
              ⊎ M_launch_or_support_unresolved
              ⊎ M_launch_or_support_failed

  U_C = derive_service_demands(A_C)

  MU_C = {
    RequestServiceDemandMembershipKey(request, demand_key)
    | (request, access_key) ∈ M_C
    ∧ demand_key ∈ derive_service_demands(access_key)
  }

  U_C = origin-component-consumed
      ⊎ service-projected
      ⊎ typed-service-unsupported
      ⊎ unresolved-or-failed

  S_C = service-projected 对应的完整 ServiceDemandKey / kernel-instance 集合
  ```

- 实现 4.5 节完整、package-private 的 `ServicePhaseProjection`；
- 对普通 direct global load/store 使用 coalesced LD/ST memory component；
- 对 shared/dynamic-shared direct access 使用对应 SMEM service；
- 完整重写 expanded phase 的 Work、transient SSA、dependencies、regions、carry、pipeline/lifetime anchor 与 multiplicity；
- 保持 `ModelingActorAssigner` 为唯一 actor authority、`WorkComponentRegistry` 为唯一 component/cost authority；
- 建立 per-demand service-consumption ledger 并执行恰一消费后置条件。

Gate：

- `A_C` 必须来自“Stage-0 raw universe + Stage-B typed `AccessUniverseDelta`”的最新 guarded semantic access occurrence，而不是从 component 的 `consumed_access_scopes` 反推；扩大 consumed scope 不能让 access 从 universe 消失；每个 raw key 恰好 retained 或 superseded，replacement 不得跨 compiled kernel；
- `M_all` 必须按 2.5 节 request launch/support disposition 与 selector ledger 精确五分。Stage C 可以只对 `A_C` 去重建立 service projection，但必须发布所有 request membership 集合及证据；成功 gate 要求 unresolved/failed 为空，reviewed multi/true-extern 与各自冻结 catalog 精确相等；
- `M_C → A_C → U_C → MU_C` 每一步都是 versioned total projector：共享 access/demand可以去重，但每个 target request selected access及其全部 demand在 membership ledger 中恰一覆盖。selector外 occurrence不进入该 request的 service/capability completeness；同一 kernel full-native reviewed extern、periodic target-supported 的 mixed-scope正例必须通过，反向污染、漏 membership、跨 request替换和重复 demand membership必须失败；
- `derive_service_demands(A_C)` 是 versioned total projector：每个 access 按 scope side 派生一个或多个 `ServiceDemandKey`，不允许静默返回空集。四个 disposition 分区两两不交且并集精确等于 `U_C`。`unresolved-or-failed` 保存 unknown scope/transport、零 candidate、ambiguity/projector failure 等 typed 状态与 evidence，使失败扫描仍满足守恒；成功的 Stage-C gate 要求该分区为空；
- `typed-service-unsupported` 只能使用关闭、versioned、经独立设计审阅的 admissibility catalog；首版本 catalog 为空，因此成功 gate 同样要求该分区为空，本轮 `U_C` 最终必须全部落入 origin-component-consumed 或 service-projected；
- unknown scope/transport、当前尚未实现或 planning ambiguity 都不构成合法 unsupported reason，只能进入 `unresolved-or-failed` 并使 Stage C 失败。未来新增 admissible reason 必须是单独设计变更，scanner/projector 不得自动注册；
- W0/W1 的 85 个 unmodeled-access 和 54 个 direct-global 必须通过 access-ID 投影进入上述分区等式，不能只比较历史计数；11 个新暴露 class 只作首批 sole-blocker positive gate；
- `S_C` 中每个 demand key 都有唯一 service owner，删除或重复任一 member 都会触发 postcondition；
- 每个 expanded phase 恰有一个 actor、一个 component key-skeleton binding；每个 `(phase_id, declared_resource)` 在相应 resource sequence 中恰好出现一次；
- `ActorDomainInput.member_phase_ids` 两两不交；每个含 direct LD/ST 的 origin substitution 恰属于一个 domain；每个 domain plan 恰产生一个 `ActorDomainBindingView`，其 actor、member set 与 required load→compute→store sequence 精确匹配；family-based 分离、跨域成员复用和缺 binding 反例必须失败；
- origin edge/region/carry/pipeline/multiplicity substitution 全部通过守恒与无孤儿检查；若发现前提不完整，产生 typed prerequisite issue 并回退 P，而不是在 C 中临时猜测；
- 原 topology-ready 子集至少达到 official static assembly/probe passed 与 `complete_except_cost`；已有 calibration 的必须输出 numeric latency；
- Stage-0 冻结的 19 个 cost-closed result-conflict product requests 必须在同一 V2 registry、P/C prerequisite token、service ledger、central preflight 与 official TileSight 路径上全部恢复 numeric；其 request key 与 Stage-0 预期集精确相等。GEMM/attention 既有数值与 DAG witness 也在此处经新版路径恢复，禁止 A-stage 临时旁路；
- guarded service alternatives 必须与 origin alternatives 一一对应、canonical Work 等价且互斥不求和；修改任一 alternative bytes 或令两分支同时计费的 mutation 必须失败；
- raw access diagnostic/status 必须原样保留；service component 只消费 complete `modeled_service` facet。external-service symbolic/None bytes 必须停在 service partial；component-internal demand 只能凭 typed consumption declaration 闭合，二者都不得伪装 exact；
- planning token 必须绑定 `CoveragePlanningContext` 与完整 registry snapshot；新增 descriptor 导致 ambiguity、final recipe/partition/validity 不一致时 `bind_skeleton()` 必须失败；
- 所有新增 memory phase 的 bytes、scope、transport、grouping/startup、origin 与 transient SSA 均可审计；
- TMA 只来自显式 TMA surface；普通 fragment→global store 不得标成 TMA；
- global→SMEM TMA/cp.async coupled-transfer 正例必须以一个 origin group、两个 scope-side demand、单一 timing 和多 resource declaration 闭合；删除任一 side、把一侧另行计费、跨 occurrence coupling、缺 validity 或把 side bytes相加构造双份 Work 的 mutation 必须失败；
- direct LD/ST member 与 origin compute 不得因 family 分组被错误放到可并行 actor；
- TileSight official API 消费 expanded graph，adapter 不自行计算最终 overlap/II。

### Stage F：处理 13 个 adapter-local hard failure（执行顺序位于 A 与 B 之间）

按系统原因分组处理，而不是逐 kernel hotfix：

| 问题 | 处理位置 |
|---|---|
| RoPE/Dropout 缺 `threads_arg` | specialization binder 合同 |
| LogSumExp/Softmax 错传 `tile_n` | signature-aware parameter binding |
| 两个 FP8 GEMM 不支持 `float8_e4m3fn` literal | literal codec/type system |
| TopK 缺 reinterpret/bitwise/access_ptr effect | call semantic descriptor |
| Conv2d symmetric 被错误套用 rank-3 MMA policy | fact-driven MMA policy |

Gate：

- 13 个 class/occurrence 组成精确、versioned `R_F_pending`，绑定 Stage-0 manifest，不使用“14 个”模糊计数；这是唯一允许在 F 前仍为 adapter-local failed 的集合，不是 unsupported，也无 artifact；
- 对 `adapter_entry_failed` 子集，修复后必须生成 attempt-key-bound entry disposition delta；成功项由 `adapter_entry_failed → concrete_primfunc`，随后新增 `CompiledKernelKey`、request obligations、call/access/effect occurrence，全部通过 typed delta进入 B/P/C，禁止静默改变 Stage-0 分母。原本已 concrete 的 codec/effect/policy failures 不伪造 entry delta；
- 修复按 surface/signature/type/effect/policy 生效，每组包含正例、反例和 unrelated non-regression；
- 共享 binder、literal codec、call descriptor 或 MMA policy 修改完成后，以 entry/compiled/request/call/access/effect typed delta重建 `latest_observed_call_universe` 和 raw access universe；F 不宣告 semantic/work/service complete，也不生成 P/C token、topology、cost或artifact；
- `R_F_pending` 每项必须越过冻结的原始failure boundary，成功输出只有两种且由Stage-0 disposition决定：(a) `adapter_entry_failed → concrete_primfunc`并发布完整entry/compiled/request/call/access/effect delta；(b) already-concrete codec/effect/policy failure occurrence被消除并发布B可解释的typed facts/evidence，entry disposition不变。除此之外F即failed；不得把任一13项重标成既有integration/external catalog成员，也不得新增F-local unsupported。若证据表明Stage-0 entry分区错误，必须使baseline digest失效、回退Stage0并经独立设计/基线审阅，不能在F内重分类；true-extern只能由后续B的request-scoped projector决定。mutation test覆盖binder/codec仍失败却替换成28项integration unavailable或Bmm external reason的逃生尝试；
- F gate通过后才首次运行 Stage B；B/P/C消费包含全部F delta的完整universe并执行各自严格gate，不存在“先允许B失败再进入F”的隐藏路径；
- 不修改 expected count 做绿；
- `BmmFp8Kernel` 继续稳定返回 TileLang external failure，不进入 13 个本地集合。

### Stage D：结构闭环与明确的 topology 边界

工作：

- 从已包含 Stage-F delta 的 Stage-C manifest 动态计算：

  ```text
  R_D = all required LoweringRequestKey owned by concrete PrimFunc

  R_D = R_single
      ⊎ R_reviewed_multi_unsupported
      ⊎ R_launch_unresolved
      ⊎ R_launch_failed

  R_single = R_target_supported
           ⊎ R_reviewed_true_extern_unsupported
           ⊎ R_support_unresolved
           ⊎ R_support_failed

  S_D = R_target_supported
  ```

- 重跑 periodic region、dependency、carry、actor 和 resource-order 完整性审计；
- 验证 Stage B/C/F 新增 Work 不会丢失 schedule boundary；
- 从 `S_D` 的 request-selector membership ledger投影 request-scoped structural closure：selected phase及其 dependency、region、carry、periodic/persistent、actor、resource-order、launch/root所需的传递 occurrence；将闭包内每个 topology-partial occurrence变成 `RequestTopologyIssueMembershipKey` 并形成 typed issue union，按事实族聚类。共享底层 issue可去重求解，但每个 request membership必须守恒；selector外 issue只保留在其 reviewed/unsupported request审计中，不参与 target gate；
- 为 issue family 增加 versioned structural rule/component 与正反例合同，然后重跑完整 `S_D`；禁止按 kernel family/name 修复；
- 重复“issue union → 系统规则实现 → full Stage-D replay”，直到 `S_D` 每个 request topology complete；新 issue family 默认不能转成 unsupported；
- 单-launch kernel 继续使用一个 root workload；
- 本轮唯一预注册 structural unsupported boundary 是由 launch-domain cardinality 证明的 10 个 multi-launch kernel；它们进入 `R_reviewed_multi_unsupported`，不是 Stage-D issue 的逃生口；
- 不在本阶段设计 graph partition。

Gate：

- `R_D` 必须与 upstream concrete required-request inventory 精确相等并按 launch disposition 守恒四分；`R_single` 再按 2.5 节 support-boundary projector 守恒四分。成功 gate 要求 launch/support 两层 unresolved 与 failed 均为空，reviewed multi/true-extern 与各自冻结 catalog 精确相等。`S_D=R_target_supported`，不得再用 semantic/work/service/assessment predicate 隐式过滤成员；这些是 `S_D` 每个成员必须满足的前置后置条件，任一不满足都判为上游回归并使 Stage D 失败。typed topology-owned partial diagnostics 必须随 subject occurrence 进入 Stage-D issue union，不能把 request 排除在分母外。cache/implementation fidelity impact 原样保留，但不参与 achievable-bound gate。每个 request 都必须 selector 唯一、topology complete、通过对应 scope 的 official static assembly/probe，并至少达到 `complete_except_cost`；未解析 structural issue使 Stage D 失败；
- `S_D` 每个 request 的全部 non-cost axes 还必须满足 scope invariant：full-native 的 launch 与 execution 均 complete；periodic 的 launch 为 projected-container complete、execution 为 `not_requested`；semantic/work/service/topology complete，assessment ready，static readiness payload/postcondition有效。execution/launch partial、unsupported、failed或scope错配都使 D 失败并回退对应 axis owner，不能留给 E 或从 E predicate中消失；
- Stage D 在上述条件后发布唯一 cost disposition 二分：

  ```text
  S_D = N_D_valid ⊎ S_D_calibration_only
  ```

  `N_D_valid` 必须在最终 Stage-D structural-rule/component/topology snapshot 下拥有 request-key-bound、artifact-digest-current、postcondition-passed 的 official artifact。D 对所有已有 cost payload 的 request 重算 request content/structural fingerprint/artifact digest；C/F 或历史运行的 artifact 若因 D topology变化而 stale，D 必须用同一合法 cost binding重新执行 official path并通过 finalize 后才能进入 `N_D_valid`，不能仅因历史数值相同而沿用。重跑失败则 D 失败。后者的唯一 blocker必须是 typed calibration payload missing，component/key skeleton与全部 non-cost axes均完整。cost failed、component unresolved、unsupported selector或其他 partial都不属于任一合法分区并使 D 失败。Stage-D cost-axis-only manifest精确等于 `S_D_calibration_only`；它也是 Stage E 唯一输入，因而 `S_D - S_E` 必须精确等于 `N_D_valid`；
- 每轮 structural rule 变化都重跑完整 `S_D`，manifest 记录 resolved/new/remaining issue delta；不得只重放触发该规则的代表 kernel；
- supported single-launch kernel 的每个 Work 都有 phase owner；
- 每个 backend phase 都能追溯到 semantic phase/evidence；
- periodic carry、sync edge 和 resource declaration 无孤儿节点；
- 精确 10 个 multi-launch 由 launch-domain cardinality 判为 typed `unsupported`，不读取 class name，不返回 `failed` 或伪造 latency。
- mixed-scope 正例必须证明：同kernel full-native reviewed-extern selector外区域即使 topology partial，也不阻塞仅选择完整子图的 periodic target request；扩大periodic selector、把extern区 issue注入其 membership、漏掉selected dependency issue或跨request复用issue membership的mutation必须失败。

新增任何 structural unsupported disposition 都必须单独修改 versioned capability-boundary catalog、提供结构反例并通过独立设计审阅；Stage-D scanner、rule 或 issue resolver 无权注册。正文与验收矩阵均以“`S_D` 全部 complete；10 个 multi-launch 在 `S_D` 外 typed unsupported”为唯一首版合同。

### Stage E：对完整 cost-only 动态闭包补齐 H200 cost

工作：

- 从 Stage-D manifest 自动计算唯一输入分母：

  ```text
  S_E = S_D_calibration_only = {
    request ∈ S_D
    | readiness_state(request) = complete_except_cost
    ∧ readiness_report_digest matches Stage-D manifest
    ∧ all non-cost axes satisfy request-scope complete invariant
    ∧ CapabilityAssessment.achievable_latency_ready
    ∧ only cost/calibration axis is incomplete
  }
  ```

- `S_E` 包含 A/B/C/F/D 解锁后所有在最终 Stage-D snapshot 下实际达到 `complete_except_cost` 且唯一缺 calibration 的 request。历史 19 个 Stage-C numeric request 只是回归 seed，不是排除谓词：只有在 D 重算后进入 `N_D_valid` 才不进入 E；若 artifact stale 但 cost仍合法，由 D 重跑 official path恢复，否则 D 失败。已知17个 elementwise也只是 seed，不是范围上限；
- 同一 request 可以同时缺多个合法 calibration occurrence，只要没有 semantic/service/topology blocker，仍属于 `S_E`；同一 kernel 的 periodic/full-native request 分开记录状态，但可共享合法 calibration payload；
- 按 canonical Work/component/calibration selector 聚类 gap，只为真正缺少 workload/resource 参数的组建立 microbenchmark；
- 对每个 Stage-C/D key skeleton 调用同一 registry 的 `bind_payload()`，严格核对 planning token、descriptor snapshot、设备/时钟和 calibration validity；
- 补当前观察到的 bool/int CUDA arithmetic、`sin/cos` SFU、合法 operation mix，以及 B/C/F 新产生的 selector gap；
- 分别 census coalesced read、coalesced write、global↔SMEM、direct-SMEM 等 validity，不从 global→fragment read 外推；
- calibration pack 继续绑定 GPU/clock、CUPTI provenance、validity 与 payload digest。

Gate：

- `S_E` request-key 与 calibration-occurrence 集合必须由上面同一个 predicate 从 `S_D` 计算，并与 Stage-D cost-axis-only manifest 完全相等；work/semantic/service/topology/launch/execution scope invariant、assessment 与 static readiness digest 任一不满足都不得进入。发现错分必须退回对应前置 Stage，不能在 E 内补语义；
- `S_D - S_E` 必须与 Stage-D `N_D_valid` 精确相等并逐项具有最终 Stage-D snapshot下的合法 official artifact；任何第三种 complement 状态、stale历史artifact、成员无理由消失或 E 输入缩小都使 gate失败；
- calibration matcher 不读取 kernel name；
- 只有完整 `(component descriptor ID/version, canonical Work digest, calibration key skeleton, topology/context fields, target/device/clock, validity key)` 相同的 occurrence 才必须跨 kernel/request 复用同一 payload；canonical Work 相同但 selector/context/validity 不同不得强行复用。mutation tests 同时证明完整 key 相同却重复 payload 会失败、仅 Work 相同而 context 不同不会误合并；
- validity 不因扫描缺口而扩大；
- `S_E` 每个成员最终都经 official TileSight API 输出 numeric latency；不得 fallback 到相近但错误的表项；
- H200 CUPTI microbenchmark 使用锁频设备与 CUPTI activity 时间戳，不使用 CUDA event；
- GEMM、attention 和此前 numeric kernel 的 calibration、DAG witness 与数值不漂移。

## 6. 逐阶段 kernel-set × required-state 验收矩阵

每个 Stage artifact 都必须保存 `input_set`、`positive_set`、`negative_set`、`output_set`、逐 occurrence 状态、上游 manifest digest 和生成代码 revision。Gate 比较集合完全相等，不只比较数量；同一数量下的成员替换也必须失败。

| Stage | 冻结输入集合 | 必须达到的状态 | 必须保持的反例/边界 |
|---|---|---|---|
| 0 | 全部 `EntryAttemptKey`，成功项的 `CompiledKernelKey`、required `LoweringRequestKey`，以及全部 call/access/failure occurrence | entry 四分互斥完备；compiled identity 仅附于成功项；每个 concrete kernel（含 10 个 reviewed multi-launch）恰有一个 product obligation，periodic request 与 occurrence 一一对应；launch cardinality 对全部 concrete kernel/request/occurrence 守恒四分，unresolved/failed 为空；集合、revision、schema、digest 可重放；global→fragment read calibration 正式验收 | 28 个 entry unavailable、adapter-entry-failed 子集与 `BmmFp8Kernel` external failure互斥；multi-launch obligation 有 key 但无 executable template/artifact；删除/unknown/矛盾 launch evidence 必须失败；class 汇总允许 mixed |
| A | Stage-0 精确 19 个 cost-closed result-conflict product requests及全部 decision/diagnostic contract 反例 | 完整 data-only readiness payload、assessment、preflight/outcome/final schema与总函数落地；19 个 key 保持为 C-stage numeric 预期集，但在正式 P/C token 前稳定 service-incomplete、无新版 artifact | 禁止 legacy/no-token numeric 特例；direct-global-unclosed、opaque、atomic、sync 继续无 artifact；cost/execution failure不得改写 static readiness |
| F | Stage-0 精确 `R_F_pending` 13个adapter-local hard-failure occurrences与A-stage合同 | 每项越过原binder/codec/effect/policy boundary；entry项形成concrete compiled/request/call/access/effect delta，已concrete项形成B可解释的typed occurrence；发布latest call/raw-access universe，未宣告semantic/work/service/topology/cost/artifact | `BmmFp8Kernel`不进入本地集合；禁止F-local unsupported、expected-count修改、遗漏delta、旧成员无理由消失或unrelated漂移；F不过不得运行B |
| B | Stage-F upstream `latest_observed_call_universe = Stage-0 baseline + F typed delta`，按 guarded call key/surface/signature/result-use/effect 冻结 | 每个 occurrence 为 typed semantic 或已审阅 true-extern-unsupported；输入集合与 baseline+delta精确全等；`R_single` 按 request selector 守恒四分为 target-supported/reviewed-extern/unresolved/failed，后两者为空；目标支持 request 达到 `semantic_complete` | 所有F新 concrete entry call不得遗漏；unknown不能批量标unsupported；kernel name不参与completeness；不存在允许R_F_pending失败的B0；full-native/periodic selector不得错误继承kernel-level extern汇总 |
| P | Stage-B `R_target_supported` 与其 request→phase/access selector membership ledger | 每个 target request 的 selected origin phase拥有 dependency frontier、region、multiplicity、actor hint、carry/pipeline/lifetime/slot-family anchor；共享 phase可去重但逐request membership守恒；完整 C 扫描不再产生新 prerequisite issue | selector外 reviewed-extern region不得阻塞合法 periodic request；不生成 component/artifact/latency；新 prerequisite issue必须回退 P并全量重放 P/C |
| C | 从 Stage-B manifest 的 `R_target_supported` selector投影得到完整 `M_C` request-access membership、去重 `A_C`、service-demand `U_C`、request-demand membership `MU_C` 及 `S_C` 分区；11 个只作 sole-blocker positive seed；Stage-0 的 19 个 numeric 预期 requests | request→access→demand投影 total且逐request守恒；共享 occurrence可去重；demand universe精确四分，失败扫描也守恒；成功 gate要求 unsupported 与 unresolved/failed为空、其余 demand唯一消费；完整 `StructuralProjection/PhaseWorkProjection` 通过 actor/component/dependency/region/carry/pipeline/multiplicity postcondition；guarded alternatives不求和；actor-domain binding有精确共址证明；每个 `(phase, resource)` 恰被相应 sequence覆盖一次；19 个预期 requests与GEMM/attention经同一新版 token/decision/official路径恢复 numeric/witness；其余原 topology-ready子集达到 official assembly + `complete_except_cost`，已有 cost则 numeric | full-native reviewed extern + periodic target-supported mixed-scope反例必须通过且互不污染；TMA/LDST身份、registry ambiguity、alternative double-count、重复/漏service、跨request membership、错误actor并行和错误startup合并必须失败；不得出现A-stage临时token |
| D | 已包含Stage-F delta的Stage-C输出全部concrete required-request `R_D`、launch/support四分；`S_D=R_target_supported`及其request→selected structural-closure/issue membership，reviewed multi/true-extern分别保留 | 两层分区和request issue ledger均守恒；只闭合每个target selector内topology issue；`S_D`成员semantic/work/service/topology complete、assessment ready、static report有效并满足scope launch/execution invariant；最终D snapshot下重算/必要时重跑已有cost artifact后精确二分 `N_D_valid ⊎ S_D_calibration_only` | selector外extern/topology partial不得污染合法periodic target；任一selected issue遗漏、跨request污染、上游partial、scope不完整、cost failed、stale artifact重跑失败或未审阅boundary都使stage失败；不得伪造root workload；共享规则必须全量重放 |
| E | Stage-D 精确 `S_E=S_D_calibration_only` request keys与其全部calibration occurrences；同时携带 complement `N_D_valid` | 每个E request的全部缺失calibration occurrence绑定严格validity的H200 payload并经official TileSight API输出numeric；`S_D-S_E=N_D_valid`逐项保持最终D snapshot合法artifact | work/semantic/service/topology/launch/execution partial或stale/blocking assessment/readiness不得混入；历史19个仅作seed，不参与排除谓词；不得近似fallback做绿；不得存在第三种S_D complement状态 |
| Final | 全部 entry attempt、concrete compiled key、required request `R_D`、launch 四分与 single-request support 四分；`eligible_numeric_request_set = S_D=R_target_supported` | 两层分区守恒且 unresolved/failed 为空；`S_D` 全部 numeric；每个 target-supported `kernel_latency` request 有完整 kernel latency，每个 target-supported required periodic request 有独立 DAG/II witness；reviewed boundary按 request role单列；随后全称量化派生 kernel 汇总 | periodic 结果不得冒充 kernel latency；entry unavailable、reviewed multi-launch、request-scoped true extern、external lowering failure不得从总 inventory 消失；unknown launch/semantic boundary不能逃出分母 |

允许的状态跃迁也必须显式检查：

```text
Stage F: R_F_pending adapter-local failure
      -> typed entry/compiled/request/call/access/effect delta awaiting B

Stage B: opaque semantic
      -> semantic_complete | true_extern_unsupported

Stage C: semantic_complete + service_partial
      -> service_complete + topology_partial/complete

Stage D: service_complete + topology_partial
      -> complete_except_cost

Stage E: complete_except_cost
      -> numeric_complete
```

禁止跨级跃迁，例如 Stage F不能宣称semantic/service complete，Stage B不能直接宣称numeric complete，Stage E也不能修复semantic effect。若Stage E census发现某成员并非cost-only，必须回退到产生错误分类的前置Stage，修复并重新生成下游manifest。

## 7. H200 global→fragment 定标给出的新证据

并行完成的定标候选已经验证了 Stage C 的 transport 决策：

| 项目 | 结果 |
|---|---:|
| 设备 | 锁频 H200，SM 1500 MHz，HBM 3201 MHz |
| 计时 | CUPTI activity timestamp |
| workload | 132 CTA，无地址复用的 global→fragment stream |
| 生成代码 | 每线程每轮 16 条 `float4` 普通 global load，无 TMA |
| 有效带宽 | 4.219659545 TB/s |
| TileSight H200 DDR capacity | 4.200000000 TB/s |
| 相对差异 | 0.4681% |
| 六点线性拟合 | R² = 0.999852998 |

这说明：

1. 普通合并 global load 可以在 achievable-bound 模型中按 HBM capacity service 建模；
2. 它仍必须使用独立的 `copy/global-to-fragment/vector_ldst/hbm_read` 身份，不能标成 TMA；
3. 原 36 个目标 kernel 的 62 个 `DAG_COST_CALIBRATION_MISSING` occurrence 已全部消失；
4. 其中 19 个现在只被 result/diagnostic 一致性挡住；Stage A 将其登记为统一 assessment/decision 合同的冻结预期集，Stage P/C 再用正式 V2 descriptor 与 prerequisite/planning token 闭合并恢复 numeric；
5. 另 17 个仍缺 bool/int、SFU 或 operation-mix cost，属于 Stage E，而不是地址模型失败。

详细证据见：

- [`h200-elementwise-global-fragment-calibration-cn.md`](validation/h200-elementwise-global-fragment-calibration-cn.md)
- [`tileops-global-fragment-calibration-summary.json`](manifests/tileops-global-fragment-calibration-summary.json)

上述文件在本设计审阅时仍属于待提交 candidate；v0.6 将其正式验收提前为 Stage 0 gate。Stage 0 未通过时不得登记这 19 个预期 request；即使 Stage 0 通过，Stage A 也只冻结 identity 与 fail-closed decision，必须到 Stage P/C 正式 token 完成后才恢复 numeric。

## 8. 最终用户结果与扫描矩阵

每个 kernel 的最终记录至少包含：

| 字段 | 含义 |
|---|---|
| `entry_attempt_key` | revision、entry surface、kernel class 与 specialization 的稳定调用身份 |
| `compiled_kernel_key` | 成功取得 PrimFunc 时附加 symbol/digest；失败项为空 |
| `kernel_class` | 被分析的 TileOps kernel，而非 op.forward 中其他 Torch kernel |
| `source_op_classes` | 哪些 TileOps op 可选择该 kernel，仅用于 provenance |
| `specialization` | shape、dtype、layout、threads/stages 等实际参数 |
| `modeling_intent` | achievable-bound、direct-memory 和 cache policy；进入 cache/digest |
| `entry_disposition` | 是否取得 concrete PrimFunc |
| `semantic_status` | effect/access/Work 是否完整 |
| `service_status` | 每个 `ServiceDemandKey` 是否有唯一 component/service owner |
| `topology_status` | phase/dependency/periodic/launch 是否完整 |
| `cost_status` | component/calibration 是否完整 |
| `support` | central derived `supported / partial / unsupported / failed / external_failed / entry_unavailable`；scanner 不可覆写 |
| `bound_type` | TileSight 求得的 compute/memory/dependency/credit 等主导 bound；不是路由输入 |
| `model_latency` | supported 时的 achievable latency/II |
| `assumptions` | ideal coalescing、capacity-only cache 等显式假设 |
| `diagnostics` | raw diagnostic、resolved capability impact 和 evidence |
| `service_ledger_digest` | access ownership 与 grouping/startup 决策的内容摘要 |
| `cupti_latency` | 可选，由后续 runtime/CUPTI 工作包填充 |
| `relative_error` | 仅在 CUPTI 数据存在时计算，不属于本轮 gate |

用户侧仍只需要指定文件和函数/PrimFunc 名称；TileOps 全仓 scanner 是验证工具，不成为产品 API。

## 9. 全局验收标准

全部 stage 完成后，必须同时满足：

1. 当前可取得 PrimFunc 的单-launch TileOps kernel 都有稳定、可审计的 request universe 与 disposition；每个目标 kernel 恰有一个 full-native product request，periodic witness 按 occurrence 独立存在；
2. semantic 支持不依赖 kernel family 或 kernel 名称；
3. 所有 supported product requests 都通过 official TileSight DAG/Region/Cost 接口得到完整 kernel 数值；periodic requests 通过同一 official 路径得到 II/witness，不存在 adapter 自己计算最终 II 的旁路；
4. Work、expanded phase、dependency、resource 与 calibration 均可追溯到同一 semantic evidence；
5. 每个 `ServiceDemandKey` 有且仅有一个 service owner，region/edge/carry/pipeline/multiplicity substitution 守恒；
6. 每个 expanded phase 恰有一个 modeling actor、一个 component binding；每个 `(phase_id, declared_resource)` 在相应 resource sequence 中恰好出现一次；
7. 普通 LD/ST、TMA、SMEM、CUDA、SFU、tensor 和 reduction service 不混淆身份；
8. achievable-bound assumption 不被伪装成 exact proof；每条影响 readiness 的 diagnostic 都有稳定 occurrence→subject→evidence 关系，`ModelingIntent` 进入 report/cache/digest/provenance；
9. unknown semantic、missing service、missing cost、unsupported topology 与 external failure 不互相洗白；
10. 全仓扫描中发现的新问题只进入 issue union，不在 scanner 内 hotfix；
11. 每个 Stage 的 input/output 精确集合和状态跃迁均与上游 manifest 一致，不以计数或人工名单替代；
12. GEMM 与 persistent attention 的已验证 DAG witness 和数值保持回归稳定；
13. wheel 安装、CPU contract tests、H200 fresh-compile gate 和 calibration digest gate 全部通过。

## 10. 与现有设计文档的关系

本文是对现有主架构的“覆盖闭环补充提案”，不是替代 semantic fact tree 或 TileSight DAG lowering：

- `architecture-workflow-cn.md` 仍定义用户流程与组件总边界；
- `semantic-to-tilesight-dag-lowering-plan-cn.md` 仍定义 semantic fact 到 official TileSight IR 的主链；
- W0/W1 的 compute/access/synchronization facet 合同继续有效；
- 本文新增的是 achievable address policy、service-based capability assessment、call semantic closure 和完整 `ServicePhaseProjection` 的具体设计；
- 本文实施并通过全局 gate 后，再把稳定部分合入主架构文档，并归档本提案与阶段审阅材料。

## 11. 待审阅的非阻断问题

1. direct-SMEM access 的 calibration 是否可以直接复用 TileSight H200 SMEM capacity 表；需先核对 workload validity，不能只因 resource 名称相同就复用。
2. observed call catalog 的 schema 具体放入 maintainability catalog 的哪个 module；架构决策已经冻结为“并入同一 catalog，并提供 surface→Work→component→calibration→test 反向 impact query”，这里只剩文件布局问题。
3. multi-launch 支持何时重新立项；本轮验收不以此为条件。

这些问题不改变 Stage 0/A/F/B/P/C/D/E 的依赖关系：

```text
Stage 0
  -> Stage A
  -> Stage F
  -> Stage B
  -> Stage P
  -> Stage C
  -> Stage D
  -> Stage E
  -> full-repository closure review
```

Stage A先冻结capability/result合同；Stage F紧接着关闭唯一允许的13项adapter-local pending并发布typed universe delta，但不越权宣告semantic/work/service complete；Stage B/P/C随后只对包含F增量的完整universe运行一轮正式闭包，其中P/C仍按有终止gate的fixed point收敛。Stage D/E再依次收紧完整topology与动态cost closure。任何stage未通过自身gate，都不得通过扩大fallback、修改scanner expected set或运行一个“允许失败的B0”进入下一阶段。

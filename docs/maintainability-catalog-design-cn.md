# 可维护性目录设计：Hardening Rules、TileLang Surface 与编译产物指令关联

状态：`design-v0.3 / stage-a-b-complete / stage-c-d-pending`

Stage A 与 Stage B 已经完成实现、H200 非回归和独立审计。正式 compatibility manifest 绑定 adapter
`958446d04790e0ae5e724dd922d918a70bdfa41f` 与 TileLang
`2d63708c8ad57196051c4636a1167c5453c73a48`；人工可读视图由
[`tilelang-surface-matrix-cn.md`](generated/tilelang-surface-matrix-cn.md)和
[`hardening-rule-catalog-cn.md`](generated/hardening-rule-catalog-cn.md)生成。Stage B 闭环证据见
[`B5 Gate 报告`](internal/maintainability-catalog-stage-b-b5-gate-report-cn.md)与
[`B6 H200 非回归报告`](internal/maintainability-catalog-stage-b-b6-implementation-report-cn.md)。Stage C
升级演练与 Stage D refactor migration manifest 尚未实施。

## 1. 目标

本设计解决的不是新的 profiling 功能，而是现有 Phase 0–3 规则的可维护性问题。当前规则已经比较严格，
但分散在 schema、extractor、projector、validator、diagnostic、测试和历次审计报告中。TileLang 升级时，
我们难以直接回答：

1. 哪个 TileLang Python API、TIR call 或 lowering 实现发生了变化；
2. 它原来会产生哪些 semantic facts；
3. 它原来会 lower 成哪些 generated-CUDA/PTX 指令或控制结构；
4. 哪些 physical facts、schedule rules、cost components 和 tests 依赖这些结构；
5. 新版本不再匹配时，系统应当 partial、unresolved 还是拒绝。

因此需要建立一条可双向查询的追踪链：

```text
TileLang Python API / implementation symbol
  <-> semantic TIR call identity / TLOpBuilder contract
  <-> lowering implementation / compilation checkpoint
  <-> generated CUDA / inline PTX / binary metadata / runtime-query surface
  <-> canonical semantic/physical/schedule facts
  <-> hardening rule / diagnostic / fallback policy
  <-> permanent negative test / real-kernel gate
```

中心化的是规则目录、关系和覆盖证明，不是把所有逻辑重新写成一个巨大 switch。

### 1.1 核心术语

| 术语 | 本文中的唯一含义 |
|---|---|
| Surface | TileLang 或编译产物中稳定、可由 adapter 识别的一段外部表面 |
| Selector | 匹配 surface 的可执行模式，例如 TIR call identity、结构化 registration 或 generated-CUDA pattern |
| Fingerprint | 从匹配产物中提取的规范化标识，不等于原始源码文本 |
| Authority | 定义 surface、relation 或 rule 的上游/本仓库源码 symbol；行号仅用于展示 |
| Semantic snapshot | `get_tir` 后作为 semantic fact 来源的 TIR 快照；不称为 physical checkpoint |
| Checkpoint | generated CUDA、inline PTX、binary metadata、runtime query 等具有独立产物身份的物理观察点 |
| Component | Catalog 中有稳定 ID、明确 consumes/emits 的 decoder、extractor、projector、validator 或 cost component |
| Provider | 提供一个或一组可执行 selector 的实现；不泛指普通 component |
| Projector | 只消费 canonical facts、产生规范投影的纯函数 |
| Validator | 检查不变量并产生 rule-owned diagnostic 的逻辑 |
| Coupling class | 一个 surface/component/rule 对 TileLang、CUDA artifact、TileSight 或 legacy contract 的耦合分类 |

## 2. 非目标

本轮不做以下工作：

- 不修改 Phase 0–3 已冻结的事实语义；
- 不改变 schema 1.34 的 serialized contract；
- 不移动或重写 extractor/projector/validator；
- 不删除 legacy 路径；
- 不增加 SASS parser；
- 不把 kernel case 名称作为规则选择条件；
- 不用 Markdown 取代可执行 postcondition。

完成目录和完整性 gate 后，下一轮才根据目录拆分大文件并清理旧路径。

## 3. 核心目录对象

### 3.0 Catalog schema 自身的版本

Catalog 的序列化契约与被描述的 TileLang surface 是两套独立版本轴：

```text
catalog_schema_version = "1.0"  # manifest/descriptor JSON 的形状
surface ID suffix V1/V2         # 一个被识别表面的语义版本
catalog_snapshot_digest         # 当前全部 descriptor/relation/rule 内容身份
TileLang revision/tag           # 上游兼容 profile 身份
```

版本规则：

- catalog schema 使用 `major.minor`；新增可选字段是 minor，删除/改义/修改必填字段是 major；
- loader 必须显式支持旧 minor 到当前 minor 的纯数据 migration，未知 major 一律拒绝；
- 已发布 manifest 永远按其原始 schema 可读，不能要求维护者先手工编辑旧 JSON；
- surface selector、payload 或 fallback 语义发生不兼容变化时注册新的 surface ID，例如 `V1 -> V2`；
- 普通源码移动只改变 authority/implementation locator 和 snapshot digest，不改变 surface ID；
- v1 catalog metadata 禁止浮点字段；未来若加入 performance hint，先定义单位、规范化和 schema migration，
  不允许通过无类型 `extensions` 绕过版本约束。

Manifest 通过现有 `canonical_json`/`content_digest` 生成：UTF-8、对象 key 排序、紧凑分隔符、
禁止 NaN/Infinity，digest 为 SHA-256。volatile envelope 字段不进入 canonical payload。

### 3.1 `TileLangSurface`

描述 adapter 依赖的一个上游表面，而不是复制 TileLang 源码：

```python
TileLangSurface(
    id="TL.SEM.GEMM.V1",
    stage="semantic_tir",
    upstream_revision="2d63708c8ad57196051c4636a1167c5453c73a48",
    python_symbols=(
        "tilelang.language.gemm_op.gemm",
        "tilelang.language.gemm_op.wgmma_gemm",
    ),
    source_symbols=(
        "src/op/gemm.cc:TIR_REGISTER_TL_TILE_OP(Gemm, gemm)",
        "src/op/gemm.cc:TVM_REGISTER_OP(tl.tileop.wgmma_gemm)",
    ),
    selectors=(
        "tir_call:tl.tileop.gemm",
        "tir_call:tl.tileop.wgmma_gemm",
        "op_attr:TLOpBuilder",
    ),
    emitted_fact_kinds=("contraction", "buffer_access", "logical_domain"),
    producer_component_ids=("SEM.DECODER.TILEOP.GEMM.V1",),
    fallback=FallbackPolicy.SEMANTIC_OPAQUE_PARTIAL,
)
```

关键要求：

- source locator 以 repository-relative path + 稳定 symbol/registration identity 为主，行号只能作为展示信息；
- 必须记录经过验证的 upstream revision/tag；
- `selectors` 是 adapter 实际匹配的稳定表面；
- 必须声明失配后的 fail-closed 行为；
- 一个 surface 可以对应多个 Python wrapper，但不能把 wrapper 名称当作 semantic truth。

### 3.2 `ArtifactInstructionSurface`

描述 compilation checkpoint 中真正被识别的结构或指令族：

```python
ArtifactInstructionSurface(
    id="TL.PHY.HOPPER.WGMMA.V1",
    architecture="sm_90a",
    artifact_level="generated_cuda_inline_ptx",
    checkpoint_kind="generated_cuda",
    upstream_symbols=(
        "tilelang.cuda.op.gemm.gemm_wgmma.GemmWGMMA",
        "src/cuda/op/gemm.cc",
    ),
    selectors=(
        "tl::wgmma_ss<dtype,dtype,acc,m,n,k,...>",
        "tl::wgmma_rs<dtype,dtype,acc,m,n,k,...>",
    ),
    canonical_fingerprints=(
        "wgmma.ss:{a}:{b}:{acc}:{m}:{n}:{k}",
        "wgmma.rs:{a}:{b}:{acc}:{m}:{n}:{k}",
    ),
    emitted_physical_kinds=("tensor_core",),
    extractor_component_ids=("PHY.EXTRACTOR.TILELANG_CUDA.V5",),
    fallback=FallbackPolicy.PHYSICAL_UNKNOWN_PARTIAL,
)
```

`artifact_level` 必须严格区分：

- `lowered_tir`；
- `generated_cuda`；
- `generated_cuda_inline_ptx`；
- `ptx`；
- `binary_metadata`；
- `runtime_query`；
- `sass`。

当前 H200 路径主要识别 generated CUDA、其中的 TileLang C++ template/inline PTX 名称、binary metadata 和
runtime query。当前没有通用 PTX/SASS decoder，因此 catalog 不得把 generated-CUDA fingerprint 误写成
“已验证 SASS 指令”。未来增加 SASS extractor 时必须注册新的 surface ID。

### 3.3 `HardeningRule`

描述一个当前有效的不变量：

```python
HardeningRule(
    id="SEM.ACTION_ORIGIN.001",
    layer="semantic_to_schedule",
    statement="candidate action region equals typed fact-owner projection",
    authority_fact_kinds=("operation", "access", "control", "region"),
    producer_component_ids=("SEM.ACTION_CLASSIFIER.V1",),
    projector_component_ids=("SCH.PROJECTOR.PHASE_ORIGIN.V1",),
    validator_component_ids=("CONTRACT.VNEXT.ACTION_ORIGIN.V1",),
    diagnostic_codes=("VNEXT_ACTION_SEMANTIC_ORIGIN_MISMATCH",),
    failure_policy="reject",
    tilelang_surface_ids=(),
    artifact_surface_ids=(),
    test_ids=("TEST.SCH.ACTION_ORIGIN.001",),
)
```

Hardening rule 可以不直接依赖 TileLang，例如 action origin、dependency conservation、state/carry projection；
它们属于稳定 core。依赖具体 TileLang 表面的规则则必须填写 surface IDs。

### 3.4 `SurfaceRelation`

TileLang API、semantic TIR 和编译产物之间不是一一对应，也不是永远线性的。例如 `T.copy` 可能
lower 成普通 LD/ST、`cp.async` 或 TMA；`set_max_nreg` 既可能来自用户显式调用，也可能由 lowering pass
注入。目录必须把这些关系作为独立对象保存，不能把它们压进某个 surface 的字符串字段：

```python
SurfaceRelation(
    id="REL.TL.GEMM.WGMMA.HOPPER.V1",
    source_ids=("TL.SEM.GEMM.V1",),
    target_ids=("TL.PHY.HOPPER.WGMMA.V1",),
    relation_kind="may_lower_to",
    origin_kind="lowering_selected",
    condition=AllOf(
        predicates=(
            RelationPredicate(
                field="analysis.target_arch",
                operator="eq",
                value="sm_90a",
                evidence_stage="analysis_input",
            ),
            RelationPredicate(
                field="semantic.mma_lowering_policy",
                operator="in",
                value=("wgmma_ss", "wgmma_rs"),
                evidence_stage="semantic_derived",
            ),
        ),
    ),
    authority_symbols=(
        "src/cuda/op/gemm.cc",
        "src/cuda/codegen/codegen_cuda.cc:tl::ptx_wgmma_ss",
        "src/cuda/codegen/codegen_cuda.cc:tl::ptx_wgmma_rs",
    ),
    evidence_gate_ids=("GATE.H200.GEMM", "GATE.H200.ATTENTION"),
)
```

`relation_kind` 至少区分：

- `emits`：Python/API 直接构造一个 semantic call；
- `decoded_as`：semantic selector 被 adapter 解码为 canonical fact；
- `may_lower_to`：由配置、shape、scope 或架构决定的多选 lowering；
- `introduced_by_pass`：编译 pass 新引入，不能归因成用户显式语义；
- `rendered_as`：codegen 将 lowered builtin 渲染成 generated-CUDA/inline-PTX surface；
- `bound_as_evidence`：semantic 与 physical surface 共同证明一个 binding；
- `validated_by`：事实或 binding 受某条 hardening rule 约束。

`origin_kind` 至少区分 `user_explicit`、`semantic_builder`、`lowering_selected`、
`lowering_introduced`、`codegen_rendered`、`binary_reported` 和 `runtime_reported`。这使我们可以明确回答：
一个物理事实是从 TileLang 源码直接读取的，还是编译过程后来产生的。

#### 3.4.1 Relation condition 的有限语法

Condition 不是 Python 表达式，也不允许 `eval` 字符串。v1 只允许以下冻结节点：

```text
Condition := Always | AllOf(Condition...) | AnyOf(Condition...) | Not(Condition)
           | RelationPredicate(field, operator, value, evidence_stage)

operator  := eq | ne | in | exists
stage     := analysis_input | semantic_fact | semantic_derived |
             lowered_tir | generated_artifact | binary_metadata | runtime_query
```

`field` 必须来自 versioned field registry；`value` 只能是 canonical JSON 中的标量或同类型 tuple。
Catalog validator 检查字段、operator、value type 和 stage 的合法组合。不得在 relation condition 中表达任意算术、
正则匹配或 Python 调用；复杂判定应由有 ID 的 projector 先产生 canonical evidence fact。

Field registry 是 catalog schema payload 的一部分，但 field ID 有自己的 `Vn` 语义版本。新增互不影响的 field
属于 catalog minor 扩展；改变已有 field 的 value type、允许 operator 或 evidence stage 时必须新建 field ID。
若 loader 的必填结构因此发生不兼容变化，则同时提升 catalog schema major，不能原地改写旧 field descriptor。

Condition 的解析结果是 `proved / disproved / unresolved`，不是二值默认值：

- 静态或编译产物证据足够时得到 proved/disproved；
- 依赖尚未提供的 binary/runtime evidence 时保持 unresolved；
- unresolved relation 不得被当作 false，也不得产生 exact binding；
- shape-dependent lowering 若 shape 已 specialization，则属于 semantic/analysis-input 证据；真正运行时变化只能由
  runtime-query evidence 解决。

#### 3.4.2 集中的 fallback policy

所有 surface 只能引用以下 policy enum，不允许自由字符串：

| Policy | 当前层结果 | 对 schedule/cost 的影响 |
|---|---|---|
| `REJECT` | 输入违反已支持契约，终止该 kernel 分析 | 不生成可消费 graph/cost |
| `SEMANTIC_OPAQUE_PARTIAL` | 保存 typed opaque operation、已知 access/control 和 diagnostic；semantic completeness 为 partial | 可继续 census/physical capture，但未知 semantic endpoint 不得形成 exact binding，resolved graph 为 partial |
| `PHYSICAL_UNKNOWN_PARTIAL` | 保存已知 semantic facts、`PhysicalUnknownGroup`、checkpoint coverage 和 diagnostic | 已证明 phase 可保留；受影响 binding/phase physical fidelity 为 partial，相关 cost unavailable |
| `SCHEDULE_UNRESOLVED_PARTIAL` | 保存全部上游事实和 unresolved IDs/原因 | graph 可审计但 completeness 为 partial，不得宣称完整 II |
| `COST_UNAVAILABLE` | graph 仍可 complete，但没有适用 workload component/calibration | 返回结构分析，profiling outcome 明确 incomplete |

不定义“semantic 未知但 physical 正常”的 policy：缺少 semantic endpoint 时，physical occurrence 可以被完整捕获，
但 joint binding 和 resolved schedule 不可能同时为 complete。`typed_opaque_and_partial`、
`physical_unknown_and_partial` 等旧提案字符串分别规范化为上表 enum。

### 3.5 `RuleFamily`

当前 schema 1.34 有上百个 diagnostic code。把每个 code 都当成互不相关的“组件”会制造另一份难维护的清单；
只登记几个大 validator 又无法定位变化。因此采用两级粒度：

```text
RuleFamily                         HardeningRule
semantic.purity                    semantic fact 不得包含 derived/physical 字段
semantic.coverage                  每个 census occurrence 必须有唯一 disposition
topology.region                    root/parent/child/loop ownership 与可达性
physical.provenance                checkpoint、source、occurrence coverage 闭包
binding.joint_evidence             semantic endpoint 与 physical fingerprint 联合证明
schedule.phase_origin              action/phase 使用同一 canonical owner projection
schedule.dependency                typed dependency 守恒、唯一投影、无非法 cycle
schedule.state_carry               state/carry endpoint、distance 与 loop scope
schedule.periodic                  periodic region/iteration/stage/backlink 一致
schedule.completeness              action/binding/group/phase 全覆盖且不重复消费
```

`RuleFamily` 用于人工阅读、升级影响聚合和模块拆分；`HardeningRule` 仍是可测试、可拒绝或可降级的最小不变量。
一个 rule 可以拥有一组同一机制的 diagnostic codes，但每个 error diagnostic 必须恰有一个 rule owner。

## 4. 组件目录

除上述三类，还需要轻量的 `ComponentDescriptor`：

```python
ComponentDescriptor(
    id="SEM.DECODER.TILEOP.GEMM.V1",
    kind="semantic_decoder",
    entrypoint_symbol="tilesight_for_tilelang.semantic_extractor._decode_builtin_tileop",
    implementation_symbols=(
        "tilesight_for_tilelang.semantic_extractor._SemanticExtractor._decode_builtin_tileop",
    ),
    version="1",
    consumes=("TL.SEM.GEMM.V1",),
    emits=("semantic.operation.contraction", "semantic.access"),
)
```

组件目录只记录实现位置和 I/O，不复制实现逻辑。它用于发现：

- surface 有声明但没有 producer；
- producer 已注册但没有 surface；
- validator 与 resolver 使用了不同 canonical projector；
- refactor 后 symbol 已移动但 catalog 没更新。

### 4.1 单一事实来源，而不是平行 metadata

Catalog 不能再复制一份 `_WGMMA` regex、`_CONTROL_CALLS` 或 handler 名单。可执行 selector 与其 metadata
必须是同一个对象，中心 registry 只聚合它们：

```python
WGMMA_PATTERN = ArtifactPattern(
    surface_id="TL.PHY.HOPPER.WGMMA.V1",
    pattern=re.compile(...),
    fingerprint_builder=build_wgmma_fingerprint,
    fallback=FallbackPolicy.PHYSICAL_UNKNOWN_PARTIAL,
)

@register_semantic_tileop_handler(
    "tl.tileop.gemm",
    surface_ids=("TL.SEM.GEMM.V1",),
    component_id="SEM.DECODER.TILEOP.GEMM.V1",
)
def decode_gemm(...): ...
```

同理，validator 产生 diagnostic 时引用 `rule_id`，而不是让 catalog 通过错误消息猜测 owner：

```python
ACTION_ORIGIN = HardeningRule(
    id="SEM.ACTION_ORIGIN.001",
    diagnostic_codes=("VNEXT_ACTION_SEMANTIC_ORIGIN_MISMATCH",),
    ...,
)

diagnostics.append(rule_error(ACTION_ORIGIN, ...))
```

短期内大 validator 尚未拆分时，允许 `RuleBinding` 将 rule 锚定到函数 symbol 和 diagnostic code；
完成后续 refactor 时再把声明移到规则实现旁。无论处于哪一阶段，中心 registry 生成的 snapshot 都是唯一总表。

### 4.2 入口代码盘点与当前权威

本设计最初按提交 `f82dd24` 对实际代码做过一次人工 inventory，而不是只按理想架构推演。该表保留为 Stage A
入口基线；Stage B 完成后，当前代码事实的权威来源已经切换为 executable catalog、正式 compatibility manifest
及其 generated docs，不再靠维护者手工更新本表计数：

| 层 | Stage A 入口实现事实 | Catalog 必须解决的问题 |
|---|---|---|
| semantic handler | 6 个 call identity：copy、tma_copy、fill、gemm、wgmma_gemm、reduce；当前共用 `_decode_builtin_tileop` | handler identity、surface 和 fact kinds 必须分别可查，不能因为共用函数而合并成一个组件 |
| generic semantic | `For`、BufferLoad/Store、expression、control call、persistent break 由 `_SemanticExtractor` 单次遍历产生 | 普通结构规则属于 core surface，不依赖 tile-op family 分类 |
| physical checkpoint | `ExplicitPhysicalExtractor`、`GeneratedCudaExtractor`、`BinaryMetadataExtractor`、`RuntimeOccupancyExtractor` | 每个 extractor 的 authority checkpoint、已知 surface 和 partial policy 必须显式登记 |
| generated CUDA | WGMMA、AllReduce、TMA、cp.async、vector/scalar LDST、SFU、arithmetic、control、thread partition、setmaxnreg 等 pattern 集中在 `tilelang_cuda.py` | pattern 本身必须成为带 owner 的可执行 surface，不能另抄 selector 字符串 |
| schedule projection | phase origin、actor、dependency、pipeline buffer、state/carry、periodic 分散在独立 projector 中 | resolver 与 validator 必须引用同一 projector component ID |
| contracts | `vnext_schema.py` 同时保存 schema 类型和大量后置条件 | 先建立 rule ownership/coverage，再允许拆文件；不能先拆再人工寻找遗漏 |
| cost/backend | 现有 `WorkloadModelComponent` registry 已管理 WGMMA/TMA/capacity component，多个 oracle/bridge 仍消费 legacy schedule | catalog 引用既有 component schema ID，不复制 cost registration；Phase 4/5 迁移时补充 consumes/emits relation |
| legacy | `legacy_projector.py`、旧 `KernelPlan`/primitive graph bridge 仍被兼容路径和测试引用 | catalog 标为 `legacy_compatibility`，逐个证明替代关系后才能删除 |

该盘点也暴露一个必须修正的措辞：当前不是“每个 TileLang op 一个 Python decoder 函数”，而是“每个 call identity
一个注册项，若干注册项可共享实现”。Catalog 的 component identity 以注册项和 I/O contract 为准，不以函数对象是否相同为准。

## 5. 关系模型

目录形成以下有向关系：

```text
TileLangSurface
    -> ComponentDescriptor(semantic decoder)
    -> Semantic Fact Kinds
    -> HardeningRule

TileLangSurface
    -> lowering source symbols
    -> ArtifactInstructionSurface
    -> ComponentDescriptor(physical extractor)
    -> Physical Fact Kinds
    -> HardeningRule

HardeningRule
    -> projector / validator / diagnostic
    -> TestDescriptor
    -> KernelGateDescriptor
```

关系图保存的是可验证边，不是假定的家族分类。特别是：

- 一个 Python wrapper 可 emit 多个 call identity；
- 一个 semantic call 可根据条件 may-lower-to 多类 artifact；
- 一个 artifact surface 可服务多个 semantic op，例如 vector LD/ST；
- lowering-introduced launch/thread/register surface 可以没有唯一 Python API owner；
- Attention 只是一组 gate 覆盖的 surface/region/dependency 组合，不是 catalog 中的万能 classifier。

所有关系同时建立反向索引。给定任意一端都能查询：

- 给定 `tl.tileop.gemm`：列出 decoder、lowering surfaces、WGMMA/TMA facts、相关规则和测试；
- 给定 `wgmma.rs:*`：列出可能的 TileLang API、physical extractor、semantic binding 和 Attention gate；
- 给定 diagnostic：列出违反的规则、权威事实和受影响 upstream surface；
- 给定 projector：列出 resolver/validator 的所有消费者和永久反例；
- 给定 TileLang 新版本 diff：列出必须重放的 rules/tests/gates。

## 6. 规则分层与升级敏感度

每条 surface、component 和 rule 都标记 coupling class：

| Coupling class | 含义 | TileLang 升级时默认动作 |
|---|---|---|
| `core_contract` | fact ownership、conservation、codec、complete/partial | 原则上不改，运行全局 contract gate |
| `tilelang_python_api` | `T.gemm`、`T.copy` 等 Python wrapper | 比较 symbol/signature 与产生的 call identity |
| `tilelang_semantic_tir` | `tl.tileop.*`、TLOpBuilder payload、TIRX node | 重跑 semantic surface census 和 handler gate |
| `tilelang_lowering` | policy、pass、generated wrapper/thread partition | 重跑 lowering surface diff 与 physical gate |
| `cuda_artifact` | WGMMA/TMA/control/CUDA lexical fingerprints | 重跑 occurrence census 与 instruction gates |
| `binary_runtime` | metadata、compiled identity、occupancy query | 重跑 checkpoint/provenance gates |
| `tilesight_backend` | graph lowering、cost/backend capability | TileSight 升级时单独审计 |
| `legacy_compatibility` | 旧 plan/bridge 投影 | refactor 时优先删除或隔离 |

该字段是 TileLang 升级影响分析的第一层过滤器。

## 7. 当前 H200 示例链

### 7.1 GEMM semantic 到 WGMMA

当前验证基线：TileLang `v0.1.12`，revision
`2d63708c8ad57196051c4636a1167c5453c73a48`。

```text
tilelang/language/gemm_op.py
  gemm / wgmma_gemm
    -> tl.tileop.gemm / tl.tileop.wgmma_gemm

src/op/gemm.cc
  TIR_REGISTER_TL_TILE_OP(Gemm, gemm)
  TVM_REGISTER_OP("tl.tileop.wgmma_gemm")
  TLOpBuilder -> Gemm(args, annotations)

semantic_handler_registry
  -> SEM.DECODER.TILEOP.GEMM.V1
  -> contraction + A/B/C accesses + M/N/K domain

TileLang CUDA GEMM lowering
  -> tl::wgmma_ss<...> | tl::wgmma_rs<...>

GeneratedCudaExtractor
  -> tensor_core PhysicalInstructionGroup
  -> wgmma.ss:* | wgmma.rs:* canonical fingerprint

physical candidate binding
  -> semantic contraction/access facts

ScheduleResolver
  -> phase/dependency/pipeline/periodic graph
```

这条链中 Python wrapper、TIR call、TLOpBuilder、lowering implementation 和产物 fingerprint 必须是不同对象；
不能用一个模糊的“GEMM component”代替全部层次。

### 7.2 Copy/TMA

```text
TileLang copy/tma_copy Python API
  -> tl.tileop.copy / tl.tileop.tma_copy
  -> semantic copy + read/write access + requested transport intent
  -> generated tl::tma_load / tl::tma_store 或普通 LD/ST/cp.async
  -> physical transport candidate
```

semantic scope 或 requested intent 不能单独证明最终 TMA；只有 artifact fingerprint 与 semantic access direction
共同满足时才形成 transport evidence。

### 7.3 Reduction

```text
TileLang reduce API
  -> tl.tileop.reduce
  -> semantic reduction operation/domain
  -> tl::AllReduce<Op,width,vector,offset,NamedBarrier<participants>>::run
  -> typed CTA reduction topology
```

fingerprint、operator、participant range 和 semantic reduction 必须共同匹配。

### 7.4 Attention

Attention 不注册一个 family classifier。它通过多个 surface 的组合覆盖：

- `tl.tileop.gemm` / `tl.tileop.wgmma_gemm`；
- SS 与 RS WGMMA artifact surfaces；
- TMA/LDST/control surfaces；
- `set_max_nreg` 和 nested thread partition；
- persistent loop、state carry、dependency 和 periodic rules。

因此增加 softcap 等 elementwise operation 不会使“Attention decoder”整体失效。

### 7.5 已核对的 TileLang v0.1.12 source anchors

Catalog 的首个 compatibility profile 固定 revision
`2d63708c8ad57196051c4636a1167c5453c73a48`（tag `v0.1.12`），至少包含以下结构化 anchors：

| Surface | Python/API anchor | semantic/lowering anchor | artifact/codegen anchor |
|---|---|---|---|
| GEMM | `tilelang/language/gemm_op.py::{gemm,wgmma_gemm}` | `src/op/gemm.cc::{TIR_REGISTER_TL_TILE_OP(Gemm, gemm), tl.tileop.wgmma_gemm/TLOpBuilder}` | `src/cuda/codegen/codegen_cuda.cc::{ptx_wgmma_ss,ptx_wgmma_rs}` → `tl::wgmma_{ss,rs}` |
| Copy/TMA | `tilelang/language/copy_op.py::{copy,tma_copy}` | `src/op/copy.cc::{tl.tileop.copy,tl.tileop.tma_copy/TLOpBuilder}`；`src/cuda/op/copy.cc` | codegen `tma_load/tma_store`、generated `tl::tma_*`、普通 LD/ST 或 cp.async |
| Reduction | `tilelang/language/reduce_op.py::reduce` 及 typed wrappers | `src/op/reduce.cc::tl.tileop.reduce/TLOpBuilder`；`src/backend/common/op/reduce.h` | `src/cuda/op/reduce.cc` → `tl::AllReduce<...>::run` |
| Register policy | `tilelang/language/builtin.py::{set_max_nreg,no_set_max_nreg}` | `src/cuda/transform/annotate_warp_group_reg_alloc.cc` | codegen → `tl::warpgroup_reg_{alloc,dealloc}` |
| Launch bounds | kernel annotation/API | lowering/codegen launch configuration | `codegen_cuda.cc` → `__launch_bounds__(threads,min_blocks)`；binary/runtime occupancy evidence |

这里保存 symbol 和 relation，不把行号作为 identity。manifest 可以记录当次验证行号方便阅读，但升级比较只以
repository-relative path、symbol/registration、selector payload 和内容 digest 为准。

### 7.6 升级破坏 surface 的失败案例

假设未来 TileLang 将 `tl.tileop.gemm` 改为 `tl.tileop.matmul`：

```text
capture(new revision)
  removed selector: tir_call:tl.tileop.gemm
  added selector:   tir_call:tl.tileop.matmul

manifest diff
  affected surface:   TL.SEM.GEMM.V1
  affected component: SEM.DECODER.TILEOP.GEMM.V1
  affected relations: REL.TL.GEMM.WGMMA.HOPPER.V1, ...
  affected gates:     GATE.H200.GEMM, GATE.H200.ATTENTION
```

系统在新 selector 尚未得到支持时必须执行 `SEMANTIC_OPAQUE_PARTIAL` 或 compatibility profile 声明的
`REJECT`，不能继续把新 call 猜成 contraction。维护者随后有两个显式选择：

1. 新建 `TL.SEM.GEMM.V2` 并在迁移期让 component 支持 V1/V2；
2. 提升 adapter 的最低 TileLang 版本，并将 V1 profile 保留为只读历史 manifest。

两种选择都必须重放 GEMM 和 Attention gate，并验证旧 v0.1.12 profile 的行为没有被新 selector 悄悄改变。

## 8. 可执行目录的建议布局

```text
src/tilesight_for_tilelang/catalog/
  types.py                    # frozen metadata contracts
  registry.py                 # ID registry + reverse indexes
  rule_families.py            # backend-neutral family index
  rule_bindings.py            # 尚未拆分 validator 的过渡 owner 映射
  components.py               # adapter component descriptors/aggregation
  tilelang/
    v0_1_12.py                # pinned upstream surface profile
  artifacts/
    hopper_generated_cuda.py  # H200 artifact/instruction surfaces

tests/
  test_catalog_contracts.py
  fixtures/compatibility/
    tilelang-v0.1.12-surface-manifest.json

tools or experiments/reproducers/
  capture_tilelang_surface_manifest.py
  diff_tilelang_surface_manifests.py

docs/generated/
  hardening-rule-catalog-cn.md
  tilelang-surface-matrix-cn.md
  tilelang-v0.1.12-compatibility-report-cn.md
```

Markdown 从可执行 catalog 生成。人工可以补充 rationale，但 ID、symbol、selector、diagnostic、test 和 gate 映射
不能只存在于手写文档。

实现时允许 descriptor 与执行逻辑共置：semantic decorator、artifact pattern provider 和 hardening rule
可分别定义在其实现模块附近；`catalog/registry.py` 负责加载和生成唯一 snapshot。建议布局中的 catalog 文件夹
是中心索引与 compatibility profile，不要求把所有规则重新搬进一个巨型文件。

### 8.1 Compatibility manifest 格式

Manifest 分成可复现 payload 和非身份 envelope：

```json
{
  "catalog_schema_version": "1.0",
  "manifest_digest": "sha256:<digest-of-payload>",
  "payload": {
    "adapter_revision": "f82dd24...",
    "profile_id": "tilelang-v0.1.12-sm90a-v1",
    "surfaces": [
      {
        "id": "TL.SEM.GEMM.V1",
        "selector_digest": "sha256:<selector-payload>",
        "selectors": ["tir_call:tl.tileop.gemm"]
      }
    ],
    "tilelang_revision": "2d63708c8ad57196051c4636a1167c5453c73a48",
    "tilelang_version": "v0.1.12"
  },
  "provenance_envelope": {
    "captured_at": "2026-08-29T10:00:00Z",
    "capture_tool_version": "1"
  }
}
```

规范要求：

- `manifest_digest` 只覆盖 `payload`，不覆盖 timestamp、主机名或临时路径；
- JSON 使用现有 `canonical_json`，digest 使用现有 SHA-256 `content_digest`；
- 数组顺序必须由稳定 ID/selector 排序，不能依赖 registry import 顺序；
- v1 payload 不允许 float；未来若引入，必须先通过 catalog schema 升级定义单位与 canonicalization；
- `captured_at` 使用 UTC ISO 8601，但它只是审计展示信息，同 revision 重复 capture 的 payload digest 必须相同；
- loader 先验证 schema/version，再重算 payload 和 selector digest，最后才建立 reverse indexes。

## 9. Catalog 完整性 gate

### 9.1 注册闭包

- 每个 semantic tile-op handler 必须引用至少一个 `TileLangSurface`；
- 每个 physical extractor 必须引用 checkpoint surface；
- 每个被当作 known 的 physical fingerprint 必须属于一个 `ArtifactInstructionSurface`；
- 每个 catalog component 的 Python symbol 必须可 import，或明确标记为 upstream source symbol；
- 所有引用 ID 必须存在且唯一。
- 每个 relation 的 source/target/authority/gate 引用必须闭合；
- 同一可执行 selector 只能有一个 authority declaration，禁止 catalog 与 extractor 各持一份 pattern。

### 9.2 规则闭包

- 每条 scheduling-critical rule 必须有 authority、projector/validator 和 failure policy；
- resolver 与 validator 若声明共享 projection，必须引用同一个 projector component ID；
- 每条 reject/partial rule 必须至少有一个 permanent negative test；
- 一个 diagnostic 可以属于一条规则或同一机制的一组规则，但不得没有 owner；
- informational diagnostics 可单独进入 diagnostic inventory，不强制一对一 hardening rule。
- 每个 error diagnostic 必须恰有一个 `HardeningRule` owner；
- 每个 rule 必须属于一个 `RuleFamily`；
- declared projector symbol 必须可 import，且 resolver/validator 的引用通过静态 inventory 或显式 registration 可证明。

### 9.3 TileLang 兼容闭包

- 每个 TileLang-sensitive surface 必须带 revision/tag；
- source symbol、TIR selector、artifact selector 不能混为一个字段；
- 每个 selector 必须声明不匹配时的 fallback；
- 已知 surface 的 capture manifest 必须固定 digest；
- 新 TileLang 版本出现新增/消失/改变 selector 时必须生成 impact report。
- `may_lower_to` 关系必须声明条件或明确为 open-world；不得把一次测例观察冒充唯一 lowering；
- lowering-introduced surface 不得错误标记为 user-explicit。

### 9.4 Gate 闭包

- 每条 TileLang-sensitive surface 至少由一个 synthetic test 或 real-kernel gate 覆盖；
- kernel gate 只引用 surface/rule IDs，不定义规则；
- GEMM、Sum、FFT、Attention 继续验证交叉组合；
- catalog 建设前后的 schema、bundle digest 语义、H200 graph counts 和 public API 不得变化。

### 9.5 Permanent test coverage 的组织

测试覆盖声明放在测试方法上，不让生产包反向 import tests：

```python
from tests.catalog_coverage import covers_catalog_rules

class TestActionOriginRule(unittest.TestCase):
    @covers_catalog_rules(
        test_id="TEST.SCH.ACTION_ORIGIN.001",
        rule_ids=("SEM.ACTION_ORIGIN.001",),
        expected_policy="REJECT",
        evidence_kind="synthetic_negative",
    )
    def test_region_mismatch_rejects(self) -> None:
        ...
```

`covers_catalog_rules` 只附加不可变 metadata，不改变测试执行。Catalog coverage gate 使用标准 unittest discovery
枚举真实 test IDs，读取 metadata，并验证：

- rule ID 存在；
- reject/partial rule 至少有一个相应 expected policy 的 negative test；
- 声明覆盖的测试实际被 suite 收集且通过，而不是 manifest 中的悬空字符串；
- 同一测试可以覆盖同一机制的一组 rules，但必须逐个列出 ID；
- H200/real-kernel gate 由 `KernelGateDescriptor` 单独登记，不能替代最小 contract negative test；
- fixture 只保存输入和 expected diagnostic/rule ID，不在 fixture 内重新定义规则语义。

Test ID 由 decorator 显式声明，不从 module/class/method 名自动生成；重命名测试实现不会改变长期覆盖身份。
Catalog 另存当前 unittest symbol，并由 gate 验证该 symbol 与 decorator 上的 test ID 相互一致。

对于无法安全 import 的外部 GPU reproducer，登记可执行 `KernelGateDescriptor` 及其 runner symbol；本地 catalog
完整性 gate 只验证 descriptor 闭包，H200 gate 才验证实际运行结果。这样测试注册不会迫使普通安装导入 TileLang、
CUDA 或远端环境。

## 10. TileLang 升级流程

```text
1. pin 新 TileLang revision
2. capture semantic/lowering/artifact surface manifest
3. 与当前 compatibility profile diff
4. surface diff -> affected component IDs
5. component IDs -> affected hardening rules
6. affected rules -> negative tests + real-kernel gates
7. 更新 versioned handler/pattern provider
8. unknown surface 继续 fail closed
9. 通过完整性 gate 后发布新 compatibility profile
```

升级报告至少输出：

```text
added surfaces
removed surfaces
changed selectors/payloads/fingerprints
affected facts and rules
required provider changes
fallback behavior before support lands
tests and H200 gates replayed
```

## 11. 本轮实施阶段

依赖关系与交付物如下：

```text
Stage A 目录契约与人工基线
  output: frozen metadata types、ID convention、fallback/predicate vocabulary
  gate:   ID/reference 闭合，生产路径零变化
    |
    v
Stage B 自动 inventory 与 manifest
  output: deterministic surface manifest、unregistered-item report、coverage report
  gate:   handler/extractor/pattern/rule/test owner 闭合
    | \
    |  +----------------------+
    v                         v
Stage C 升级演练           Stage D refactor migration manifest
  output: diff/impact         output: move/delete checklist
  gate: deterministic        gate: every target has catalog ID
        + accurate impact
```

Stage C 和 D 都依赖 A+B；两者可以并行，但 R1/R2 重构必须同时等待 C、D 通过。

工具优先级：

| 顺序 | 工具 | 优先级 | 原因 |
|---|---|---|---|
| B1 | `validate_catalog_completeness.py` | critical | 先证明人工 entries 和引用闭合 |
| B2 | `capture_tilelang_surface_manifest.py` | critical | 固定 v0.1.12 可复现基线 |
| B3 | `diff_tilelang_surface_manifests.py` | critical | 为升级影响分析提供事实 diff |
| C1 | `analyze_upgrade_impact.py` | critical | 从 surface diff 反查 component/rule/test/gate |
| B4 | `generate_catalog_docs.py` | recommended | 消除人工表格与可执行 registry 漂移 |
| future | relation graph visualization | optional | 不阻塞完整性、升级或重构 gate |

全量完整性验证始终是发布 gate。增量验证只能在规模确实造成耗时问题后作为本地加速层加入，且必须周期性与全量
结果对照；v1 不实现 `skip_unchanged`，避免在依赖反向索引尚未稳定时漏检跨 surface 影响。

### Stage A：目录契约与人工基线（已完成）

- 冻结 catalog metadata dataclass 和稳定 ID 命名；
- 登记 Phase 0–3 当前实际参与 GEMM/Attention 链路的 adapter components；
- 登记 TileLang v0.1.12 六个 builtin semantic surfaces；
- 首批登记 H200 generated-CUDA 的 WGMMA、TMA、AllReduce、register policy 和
  launch-bounds surfaces；binary metadata/runtime extractor 先登记 component，细分 surface 延后到 Stage B inventory；
- 建立 GEMM 与 persistent Attention 的 coverage mapping；Sum/FFT 的 kernel coverage mapping 延后到
  Stage B，在自动 inventory 能证明其全部 surface 后补入；
- 建立 relation kinds、origin kinds、十个核心 rule families 和第一批 hardening rules；完整 legacy inventory
  属于 Stage B/D，不以不完整人工表冒充完成；
- executable artifact pattern provider 自带 surface ID、fallback、fingerprint family 和 emitted fact kinds；
  catalog descriptor 从同一对象构建，并对 provider authority 做唯一性验证；
- surface、component 与 rule 使用同一版 canonical fact-kind vocabulary，并由完整性 gate 验证输出、消费和
  authority closure；每个已登记 surface 必须由 permanent tested rule 或 real-kernel gate 覆盖。

Gate：所有 ID/reference/provider/fact/coverage 闭合；GEMM/Attention Phase 0–3 基线不变；不改变分析路由和
生产输出。上述延后项必须在完整性报告中保留为明确 Stage B scope，不能据此宣称全 repo inventory 已完成。

### Stage B：自动 inventory 与文档生成（已完成）

- 对 semantic handler registry、physical extractor registry、diagnostic code 和测试方法做 inventory；
- 生成未登记项报告；
- 从 catalog 生成两份人类可读 Markdown；
- 固定 v0.1.12 surface manifest digest；
- 自动扫描 handler registration、可执行 artifact patterns、diagnostic codes、projector symbols 和 legacy references；

Gate：已注册 handler/extractor/known fingerprint 100% 有 owner；关键 diagnostic/rule/test 闭合。

### Stage C：升级演练（待实施）

- 对同一 v0.1.12 checkout 重复 capture，要求 manifest deterministic；
- 人工改变一个 call identity、TLOpBuilder field、WGMMA selector 和 launch wrapper fixture；
- 验证 diff 能定位到对应 component/rule/test；
- 重跑本地 contract 与 H200 Phase 1–3 gate，结果保持不变。

Gate：能够生成可审计 impact report，而不是要求维护者全仓搜索。

### Stage D：形成 refactor migration manifest（待实施）

- 按 rule family 给 `vnext_schema.py` 的每条 error diagnostic 分配唯一 owner；
- 按 artifact surface 给 `tilelang_cuda.py` 的 executable selector 分配唯一 owner；
- 标记所有 `legacy_compatibility` entry 的调用者、替代路径和删除前置条件；
- 输出拟拆分模块、迁移 rule/surface IDs 和预期不变的 snapshot。

Gate：每个待移动或待删除实现都有 catalog ID；没有 owner 的代码不得进入大规模 refactor。

## 12. 后续 refactor 的进入条件

只有以下条件全部满足，才开始拆分和删除旧路径：

1. core rules、TileLang surfaces、artifact surfaces 和 components 均已进入 catalog；
2. catalog 完整性测试通过；
3. v0.1.12 compatibility manifest 已固定；
4. 至少一次 synthetic upgrade diff 能准确定位影响面；
5. Phase 0–3 全量 gate 不回归。

后续 refactor 使用 catalog 作为迁移清单：

- 拆分 `vnext_schema.py` 时，每条 rule owner 必须迁移但不能丢失；
- 拆分 `physical_extractors/tilelang_cuda.py` 时，每个 artifact surface 必须迁移到唯一 provider；
- 删除 legacy decoder/projector 时，所有 `legacy_compatibility` component 必须显式关闭或替换；
- refactor 前后生成的 catalog snapshot 必须仅允许 implementation symbol 变化，surface、rule、fallback 和 gate
  coverage 不得意外变化。

这样可以把“清理旧代码”从人工判断变为可核对的迁移过程。

### 12.1 不能立即删除的旧路径边界

当前公共分析路径仍包含以下桥接：

```text
vNext semantic/physical/resolved facts
  -> project_vnext_bundle_to_legacy
  -> legacy models.KernelPlan
  -> primitive_graph / gemm_schedule
  -> current TileSight cost bridge
```

因此，catalog 完成后可以立即做的是模块拆分、规则共置、selector provider 化和死代码证明；不能仅因为
Phase 3 graph 已经生成，就直接删除 `legacy_projector.py`、旧 `models.KernelPlan` 或 `primitive_graph.py`。
它们的删除还需要 Phase 4/5 的 phase-cost 主链改为直接消费 `ResolvedScheduleGraph`，并证明以下替代关系：

| Legacy responsibility | vNext replacement evidence |
|---|---|
| legacy semantic op vocabulary | canonical semantic operation/access/control facts |
| region/options inference | resolved execution regions + accepted hints/constraints |
| primitive phase construction | resolved phases + bindings + dependencies |
| GEMM special schedule bridge | workload component 从 canonical contraction/physical facts 解析 cost subject |
| old completeness diagnostics | vNext postconditions + catalog-owned rules |

当前调用者已按 `f82dd24` 仓库盘点，退出 metric 不使用估计数字：

| Legacy component | 当前生产消费者 | 当前测试/兼容证据 | 量化退出条件 | 目标阶段 |
|---|---|---|---|---|
| `tilelang_decoder.py` + `decoder_registry.py` | 未发现生产调用者 | Phase 1 测试显式证明 vNext 路径不得调用旧 decoder | catalog 证明 public/export/production refs 为 0；防回归测试改为验证模块已不存在 | R5，可作为首个删除候选 |
| `project_vnext_bundle_to_legacy` / `legacy_projector.py` | `api.analyze_primfunc` | Phase 1 migration/projection tests | 公共入口切换 vNext；production refs=0；仅显式 compat API 可在一个 deprecation window 内保留 | R4→R5 |
| legacy `models.KernelPlan` vocabulary | `gemm_input`、`gemm_schedule`、`primitive_graph`、legacy validation/bridge | 旧 graph、GEMM、error contract tests | cost/graph production type refs=0；公开导出移除或完成 deprecation；serialized vNext schema 不变 | R3→R5 |
| `primitive_graph.py` | `api` 两处 bundle build、`gemm_schedule`、package public exports | primitive graph 与 Phase 1 compatibility tests | phase-cost 直接消费 `ResolvedScheduleGraph`；production callers/public exports=0；替代 gate 等价 | R3→R5 |
| `gemm_schedule.py` special bridge | GEMM modeling path | GEMM vertical/cost tests | workload component 直接解析 canonical contraction + physical facts，结果与 H200 GEMM gate 等价 | R3/R4 |

退出 gate 同时执行反向引用扫描和 import/public-surface 测试；“文件没有被主路径碰巧调用”不等于可以删除。

### 12.2 推荐的重构顺序

```text
R0  catalog + compatibility manifest + ownership gates
R1  按 RuleFamily 拆分 vnext_schema.py；纯搬迁，不改 serialized schema
R2  按 ArtifactInstructionSurface 拆分 tilelang_cuda.py；纯搬迁，不改 fingerprints
R3  phase-cost 主链直接消费 ResolvedScheduleGraph
R4  公共入口停止生成 legacy plan，保留显式 compatibility API
R5  删除无调用者的 legacy decoder/projector/provider，并运行全仓反向引用 gate
```

每一步都比较 schema 1.34 roundtrip、catalog snapshot、GEMM/Sum/tiled-Sum/FFT/Attention graph counts、
diagnostic ownership 和 H200 gate。R1/R2 是结构重构；R3/R4 是功能迁移；R5 才是真正删除。这样不会把
“清理文件”误当成“旧职责已经被替代”。

## 附录 A：关键设计决策

### A.1 为什么 selector 与 metadata 必须是同一对象

若 extractor 内保存真实 regex，而 catalog 另抄一份描述字符串，两者可以独立变化，catalog 会在最需要升级
定位时失真。Executable provider 同时携带 surface ID、fallback 和 fingerprint builder，使 registry snapshot
直接来自实际匹配逻辑。

### A.2 为什么 source locator 不以行号为 identity

格式化和注释调整就会改变行号；repository-relative path 加 registration/function/class symbol 才表达代码职责。
行号可以在 capture report 中作为一次性导航信息，但不参与兼容 identity 或 digest。

### A.3 为什么采用 RuleFamily + HardeningRule 两级结构

当前 `vnext_schema.py` 中已有数百个 `VNEXT_*` diagnostic identity。只登记大 validator 无法定位具体不变量；
把每个 diagnostic 平铺成人工目录又无法阅读。Family 用于模块、人工审阅和影响聚合，rule 是 failure policy、
test coverage 与 owner 闭合的最小单位。

### A.4 为什么 relation condition 不使用字符串 DSL

自由字符串最终会要求 parser/eval，并允许无法验证的隐式知识进入升级决策。有限 predicate 只引用 canonical
field registry；复杂推断留在有版本的 projector 中，从而维持“分析事实与 cost/规则消费基于同一套事实”。

### A.5 为什么 visualization 和增量验证不阻塞 v1

DOT 图有助于人工浏览，但不提高 reference closure 的正确性；增量 gate 在反向依赖索引不成熟时反而可能漏检。
两者都可以从稳定 catalog snapshot 后续派生，不能先于 deterministic manifest、完整性 gate 和 impact analysis。

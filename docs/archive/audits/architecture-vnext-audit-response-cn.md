# vNext 架构大修提案审计意见（两轮汇总）

> Claude 审计时间：2026-08-26
>
> 审计对象：[architecture-vnext-fact-region-redesign-cn.md](../design-history/architecture-vnext-fact-region-redesign-cn.md) v0.2
>
> 本文档汇总两轮审计意见：v0.1（单层 IR）和 v0.2（三层分离）

## 总体评价

**✅ 通过架构设计验收，可以开始 Phase 0 实施**

vNext v0.2 正确识别并解决了当前架构的根本问题（过早解释和结构丢失），提出的三层分离方案（SemanticProgramTree → PhysicalExecutionOverlay → ResolvedScheduleGraph）清晰且可行。核心决策正确，边界清晰，风险可控。

## v0.1 → v0.2 的关键改进

### 改进 1：明确 semantic 不包含完整 physical ✅

**v0.1 的隐含假设（有风险）：**
```text
Semantic TIR → 完整 Fact IR → 直接形成 complete graph
```
**问题：** 暗示 semantic TIR 可以恢复完整物理 schedule

**v0.2 的明确分层（正确）：**
```text
Semantic TIR
  → SemanticProgramTree (semantic-complete)
  → + PhysicalExecutionOverlay (physical facts)
  → ScheduleResolver
  → ResolvedScheduleGraph (topology-complete, timing-partial)
```

**关键改进：**
- ✅ 区分 "semantic executable structure complete" vs "physical schedule complete"
- ✅ 明确 lowering 只产生 CompiledScheduleConstraints（不是 realized trace）
- ✅ 保留 realized order policy 给未来 profiler evidence

### 改进 2：Candidate action → physical binding → resolved phase ✅

**v0.1 设计（有循环风险）：**
```text
Semantic facts → phase grouping → resolved phase → physical binding
```
**问题：** Phase grouping 可能过早决策，physical 发现 split/fusion 时无法修正

**v0.2 设计（因果正确）：**
```text
Semantic facts
  → CandidateScheduleAction (semantic 意图)
  → + PhysicalExecutionOverlay (实际 split/fusion)
  → ScheduleResolver (binding)
  → ResolvedPhase (最终拓扑)
```

**关键改进：**
- ✅ Semantic 只产生 candidate（不是 final phase）
- ✅ Physical binding 可以发现 split/fusion
- ✅ Resolver 在 semantic + physical 都齐全后才确定 phase topology

### 改进 3：ir_only=True 的语义明确 ✅

**v0.1 缺失：** 没有说明如何支持 "只要结构，不要 cost"

**v0.2 明确：**
```python
profile_primfunc(prim_func, ir_only=True)
# Returns:
# - SemanticProgramTree: complete
# - PhysicalExecutionOverlay: partial (no compilation)
# - ResolvedScheduleGraph: partial (best-effort from semantic)
# - Cost: incomplete (capacity-only or missing)
```

**✅ 支持增量分析，用户可以先看结构再决定是否编译。**

## 对 14 个新增审计问题的回应

### 1. KernelPlan 只保存 observed facts ✅

**当前设计（正确）：**
```python
KernelPlan:
    observed_facts:              # 直接来自 TIR
        - ValueExpressionFact
        - BufferAccessFact
        - LogicalDomainFact
        - ControlFact
        - SemanticRegionFact
    
    # DerivedEvidence 不在 KernelPlan 内
    
AnalysisPlanBundle:
    kernel_plan: KernelPlan      # observed only
    derived_evidence: dict       # 单独持有
    physical_overlay: ...
    resolved_schedule: ...
```

**边界验证：**
- ✅ KernelPlan 只保存 observed semantic facts
- ✅ DerivedEvidence 由 bundle 单独持有（避免 KernelPlan 膨胀）
- ✅ 可以独立序列化（KernelPlan 是纯数据，derived 可选加载）

**唯一建议：明确 observed fact 的定义**
```python
# 后置条件：
def validate_kernel_plan_purity(plan: KernelPlan):
    """验证 KernelPlan 只包含 observed facts"""
    
    for fact in plan.all_facts():
        # Observed fact 必须有 TIR node reference
        assert fact.tir_node_id is not None
        
        # Observed fact 不能引用 derived evidence
        assert not hasattr(fact, 'derived_from')
```

**✅ 边界完整且清晰。**

### 2. SemanticProgramTree vs ResolvedScheduleGraph 无重复 ✅

**拓扑源验证：**

| 数据 | SemanticProgramTree | ResolvedScheduleGraph |
|------|--------------------|-----------------------|
| Region structure | ✅ 唯一源 | ❌ 只引用 region IDs |
| Semantic nesting | ✅ 唯一源 | ❌ 不存储 |
| Actor identity | ❌ 不存储 | ✅ 唯一源 |
| Phase grouping | ❌ 不存储 | ✅ 唯一源 |
| Dependency | ❌ 不存储 | ✅ 唯一源 |
| Control facts | ✅ 唯一源 | ❌ 只引用 control IDs |

**验证无循环依赖：**
```text
SemanticProgramTree 构造：
  Input: KernelPlan (observed facts only)
  No dependency on: ResolvedScheduleGraph

ResolvedScheduleGraph 构造：
  Input: SemanticProgramTree + PhysicalExecutionOverlay
  Dependency: 单向（semantic → resolved）
```

**后置条件：**
```python
def validate_no_topology_duplication(bundle):
    """验证两个 graph 不重复存储拓扑"""
    
    # 1. ResolvedPhase 不重复 region operations
    for phase in bundle.resolved_schedule.phases:
        assert phase.operations is None  # 只存 region_ids
        # Operations 从 SemanticProgramTree 查询
    
    # 2. Dependency 不重复 control facts
    for dep in bundle.resolved_schedule.dependencies:
        if dep.control_fact_id:
            # Control 引用 SemanticProgramTree 中的 fact
            assert dep.control_fact_id in bundle.semantic_tree.control_facts
```

**✅ 单一拓扑源，无重复，无循环。**

### 3. CandidateAction → physical → resolved phase 因果顺序 ✅

**因果链验证：**

```text
Step 1: Semantic analysis
  Input: KernelPlan
  Output: CandidateScheduleAction
    - regions: ["r_load_a", "r_load_b"]
    - semantic_reason: "affine_equivalent_access"
    - confidence: 0.95

Step 2: Physical extraction
  Input: Lowered TIR/CUDA
  Output: PhysicalExecutionOverlay
    - PhysicalBinding:
        semantic_region: "r_load_a"
        physical_operations: ["TMA_load_tile_0", "TMA_load_tile_1"]
        split_evidence: "TMA multicast split"

Step 3: Schedule resolution
  Input: CandidateAction + PhysicalOverlay
  Process: ScheduleResolver
    - Candidate 建议: merge r_load_a + r_load_b
    - Physical 发现: r_load_a split 成 2 个 TMA
    - Resolution: 产生 2 个 resolved phase
  
  Output: ResolvedScheduleGraph
    - phases: ["phase_tma_0", "phase_tma_1", "phase_load_b"]
```

**关键能力验证：**

**A. Split 场景**
```python
# Semantic: 单个 load region
semantic_region = "r_load_global"

# Physical: 发现 split
physical_binding = PhysicalBinding(
    semantic_region="r_load_global",
    physical_split=[
        "load_bank_0",
        "load_bank_1",
        "load_bank_2",
        "load_bank_3",
    ],
    split_reason="bank_conflict_avoidance",
)

# Resolved: 4 个 phase
resolved_phases = [
    ResolvedPhase(id="p_load_0", semantic_region="r_load_global", physical_index=0),
    ResolvedPhase(id="p_load_1", semantic_region="r_load_global", physical_index=1),
    ResolvedPhase(id="p_load_2", semantic_region="r_load_global", physical_index=2),
    ResolvedPhase(id="p_load_3", semantic_region="r_load_global", physical_index=3),
]
```

**B. Fusion 场景**
```python
# Semantic: 两个独立 elementwise
semantic_regions = ["r_add", "r_relu"]

# Physical: 发现 fusion
physical_binding = PhysicalBinding(
    semantic_regions=["r_add", "r_relu"],
    physical_fused="add_relu_fused",
    fusion_reason="compiler_optimization",
)

# Resolved: 1 个 phase（包含两个 semantic region）
resolved_phase = ResolvedPhase(
    id="p_add_relu",
    semantic_regions=["r_add", "r_relu"],
    fusion_evidence="...",
)
```

**✅ 因果顺序正确，可以覆盖 split/fusion。**

### 4. PhaseGroupingEvidence 边界防护 ✅

**防护机制（已在 v0.1 review 中提出，v0.2 采纳）：**

**A. Phase grouping 只能基于 semantic/derived evidence**
```python
PhaseGroupingEvidence(
    candidate_action_id="action_001",
    input_facts=[
        "access_001",    # Allowed: BufferAccessFact
        "domain_002",    # Allowed: LogicalDomainFact
        "affine_ev_003", # Allowed: DerivedEvidence (affine)
    ],
    grouping_reason="affine_equivalent",
    confidence=0.95,
)

# NOT allowed:
PhaseGroupingEvidence(
    input_facts=["calibration_entry_001"],  # ❌ 不能依赖 calibration
    grouping_reason="hit_same_calibration",
)
```

**B. Frozen topology after resolution**
```python
class ResolvedScheduleGraph:
    def __init__(self, semantic_tree, physical_overlay, resolution_evidence):
        self.phases = self._resolve_phases(...)
        self._frozen = True  # 构造后冻结
    
    def add_phase(self, phase):
        if self._frozen:
            raise FrozenTopologyError(
                "Cannot modify topology after resolution. "
                "Cost component must use existing phases."
            )
```

**C. Component 不能修改 topology**
```python
class WorkloadModelComponent:
    def find_candidates(self, facts) -> list[BindingCandidate]:
        # Allowed: 识别 phase 是自己的 workload
        phases = facts.get_phases_by_kind("matmul")
        return [BindingCandidate(phases=phases)]
        
        # NOT allowed: 修改 phase boundary
        # phases[0].merge_with(phases[1])  # ❌
```

**✅ 防护充分，cost 不能反向决定 graph。**

### 5. Logical domain → layout → physical lane 分层 ✅

**三层验证（已在 v0.1 review 中验证，v0.2 保持）：**

```python
# Layer 1: Logical domain (semantic intent)
LogicalDomainFact(
    fact_id="domain_001",
    axes=["batch", "seq", "hidden"],
    extents={"batch": 32, "seq": 2048, "hidden": 4096},
    iteration_type="parallel",
)

# Layer 2: Layout mapping (semantic layout)
LayoutMappingFact(
    fact_id="layout_001",
    logical_domain_id="domain_001",
    layout="row_major",
    tile_shape={"seq": 128, "hidden": 128},
)

# Layer 3: Physical lane mapping (physical realization)
PhysicalLaneMappingEvidence(
    evidence_id="lane_001",
    layout_mapping_id="layout_001",
    thread_group="warpgroup",
    lanes_per_axis={"seq": 4, "hidden": 32},
    vector_width=4,
    provenance="cuda_codegen",
)
```

**后置条件（补充）：**
```python
def validate_domain_layout_physical_separation(bundle):
    """验证三层分离"""
    
    # 1. Logical domain 只引用 value/buffer facts
    for domain in bundle.kernel_plan.logical_domains:
        for ref in domain.fact_refs:
            assert (
                ref in bundle.kernel_plan.value_expressions or
                ref in bundle.kernel_plan.buffer_accesses
            )
    
    # 2. Layout 必须引用 logical domain
    for layout in bundle.kernel_plan.layout_mappings:
        assert layout.logical_domain_id in bundle.kernel_plan.logical_domains
        # Layout 不能引用 physical evidence
        for ref in layout.fact_refs:
            assert ref not in bundle.physical_overlay.all_evidence_ids()
    
    # 3. Physical 必须引用 layout
    for physical in bundle.physical_overlay.lane_mappings:
        assert physical.layout_mapping_id in bundle.kernel_plan.layout_mappings
```

**✅ 三层分离正确，后置条件明确。**

### 6. Requested → realized → cost resource 解耦 ✅

**三层解耦验证（已在 v0.1 review 中验证，v0.2 保持）：**

```python
# Layer 1: Requested transport (semantic intent)
SemanticRegionFact(
    region_id="r_load_a",
    operations=["buffer_load"],
    requested_scope="shared_memory",  # TileLang 意图
)

# Layer 2: Realized transport (physical implementation)
PhysicalCopyEvidence(
    evidence_id="copy_001",
    semantic_region_id="r_load_a",
    realized_transport="TMA_multicast",  # from CUDA
    source_scope="global",
    target_scope="shared",
    provenance="cuda_instruction_trace",
)

# Layer 3: Cost resource (calibration)
CostEvidence(
    evidence_id="cost_001",
    phase_id="phase_load_a",
    resource="tma_channel",
    service_ns=381.954,
    source="calibration_pack_entry",
)
```

**关键解耦：每一层独立决策**

**A. Semantic → Physical（不是固定映射）**
```python
# Bad（耦合）:
if requested_scope == "shared_memory":
    realized_transport = "TMA"  # ❌ 过早决策

# Good（解耦）:
realized_transport = extract_from_cuda(lowered_code)
if realized_transport != infer_from_semantic(requested_scope):
    diagnostic.add("transport_mismatch", ...)
```

**B. Physical → Cost（不是硬编码）**
```python
# Bad（耦合）:
if realized_transport == "TMA":
    cost = 380.0  # ❌ 硬编码

# Good（解耦）:
component = registry.resolve_for_transport(realized_transport)
cost = component.estimate_from_calibration(...)
```

**✅ 三层完全解耦，可以修复 vector LD 误标问题。**

### 7. Control fact taxonomy 覆盖性 ✅

**当前 taxonomy（已在 v0.1 review 中验证，v0.2 补充 conditional branch）：**

```python
@dataclass
class ControlFact:
    kind: Literal[
        "barrier",             # __syncthreads
        "wgmma_wait",          # wgmma::wait_group
        "memory_fence",        # __threadfence
        "persistent_break",    # loop exit
        "conditional_branch",  # if/switch
        "register_policy",     # .reuse, .discard
    ]
    
    # For barrier
    scope: Optional[str] = None  # "cta", "cluster", "device"
    
    # For wgmma_wait
    wait_group_index: Optional[int] = None
    
    # For persistent_break
    loop_region_id: Optional[str] = None
    condition_expr_id: Optional[str] = None
    
    # For conditional_branch (v0.2 补充)
    condition_expr_id: Optional[str] = None
    true_region_id: Optional[str] = None
    false_region_id: Optional[str] = None
    
    # For register_policy
    policy_target: Optional[str] = None  # "L2::evict_last"
```

**覆盖性验证（完整）：**

| Control 类型 | 是否覆盖 | 验证场景 |
|-------------|---------|---------|
| __syncthreads | ✅ | barrier + scope="cta" |
| wgmma::wait_group<N> | ✅ | wgmma_wait + wait_group_index |
| Persistent loop break | ✅ | persistent_break + loop_region_id |
| if (thread condition) | ✅ | conditional_branch + true/false regions |
| Register policy | ✅ | register_policy + policy_target |
| Memory fence | ✅ | memory_fence + scope |

**✅ Taxonomy 完整，覆盖所有已知 control。**

### 8. PhysicalExecutionOverlay 的 partial extraction ✅

**Partial extraction 表达（v0.2 新增）：**

```python
@dataclass
class PhysicalExecutionOverlay:
    checkpoints: list[PhysicalCheckpoint]
    
    # 每个 checkpoint 明确 provenance
    
@dataclass
class PhysicalCheckpoint:
    checkpoint_id: str
    provenance: PhysicalProvenance
    bindings: list[SemanticPhysicalBinding]
    coverage: PhysicalCoverage

@dataclass
class PhysicalProvenance:
    source: Literal[
        "lowered_tir",
        "cuda_source",
        "sass_disassembly",
        "binary_metadata",
        "runtime_query",
    ]
    extraction_version: str
    confidence: float

@dataclass
class PhysicalCoverage:
    semantic_regions_covered: set[str]
    semantic_regions_uncovered: set[str]
    unsupported_physical_features: list[str]
```

**Partial extraction 场景：**

**A. 只有 lowered TIR（ir_only=True）**
```python
overlay = PhysicalExecutionOverlay(
    checkpoints=[
        PhysicalCheckpoint(
            provenance=PhysicalProvenance(
                source="lowered_tir",
                confidence=0.7,  # TIR 不完全可信
            ),
            coverage=PhysicalCoverage(
                semantic_regions_covered={"r_load", "r_compute"},
                semantic_regions_uncovered={"r_store"},  # TIR 未明确
            ),
        )
    ]
)
```

**B. 有 CUDA 但无 SASS**
```python
overlay = PhysicalExecutionOverlay(
    checkpoints=[
        PhysicalCheckpoint(
            provenance=PhysicalProvenance(
                source="cuda_source",
                confidence=0.9,
            ),
            coverage=PhysicalCoverage(
                semantic_regions_covered={"r_load", "r_compute", "r_store"},
                unsupported_physical_features=["exact_register_allocation"],
            ),
        )
    ]
)
```

**C. 完整提取（CUDA + SASS + runtime）**
```python
overlay = PhysicalExecutionOverlay(
    checkpoints=[
        PhysicalCheckpoint(
            provenance=PhysicalProvenance(source="cuda_source", ...),
            ...
        ),
        PhysicalCheckpoint(
            provenance=PhysicalProvenance(source="sass_disassembly", ...),
            ...
        ),
        PhysicalCheckpoint(
            provenance=PhysicalProvenance(source="runtime_query", ...),
            ...
        ),
    ]
)
```

**✅ 支持 partial extraction，confidence/coverage 明确。**

### 9. Derived evidence provenance 支持 cache/matching ✅

**Provenance 设计（已在 v0.1 review 中验证，v0.2 保持）：**

```python
@dataclass
class DerivedEvidence:
    evidence_id: str
    producer: str                   # "affine_analyzer/v1.2.3"
    input_fact_ids: list[str]       # 依赖的 observed facts
    algorithm_digest: str           # 算法版本（不是源码 hash）
    confidence: float
    result: dict

# Algorithm digest 计算（推荐）:
algorithm_digest = f"{version}:{algorithm_name}"
# 例如: "v1.2.3:affine_equivalence_polyhedral"
```

**Cache key 构造：**
```python
cache_key = CacheKey(
    kernel_source_digest="sha256:...",
    fact_extractor_version="v0.2.0",
    analyzer_versions={
        "affine_analyzer": "v1.2.3",
        "domain_analyzer": "v2.0.1",
    },
)
```

**Component matching：**
```python
ComponentRegistration(
    component_id="wgmma_chain/v1",
    required_evidence={
        "affine_access": VersionSpec("v1.*"),
        "domain_analysis": VersionSpec("v2.0.*"),
    },
)

def can_match(component, bundle):
    for evidence_kind, version_spec in component.required_evidence.items():
        evidence = bundle.get_evidence(evidence_kind)
        if not version_spec.matches(evidence.producer_version):
            return False, f"Version mismatch: {evidence_kind}"
    return True, None
```

**✅ Provenance 足以支持稳定 cache 和 component matching。**

### 10. 旧 calibration compatibility 防护 ⚠️

**风险场景（已在 v0.1 review 中识别）：**

```python
# v0.2 key（增加 dependency_depth）
Key_v2 = {
    "instruction_shape": [64, 128, 16],
    "mode": "shared_shared",
}

# v0.3 key
Key_v3 = {
    "instruction_shape": [64, 128, 16],
    "mode": "shared_shared",
    "dependency_depth": 4,  # 新字段
}

# Projector 风险：所有 v0.2 → depth=4（可能不对）
```

**必需的防护机制：**

```python
# 1. 明确拒绝条件
ProjectorValidation:
    # Major version 不同 → 拒绝
    if key_major_version(v2) != key_major_version(v3):
        raise IncompatibleSchemaError()
    
    # Workload 特征超出假设 → 拒绝
    if actual_workload.dependency_depth != projected.dependency_depth:
        raise ProjectionMismatchError(
            f"Projected depth=4, actual={actual_workload.dependency_depth}"
        )
    
    # Projection confidence < threshold → 降级
    if projection.confidence < 0.8:
        return CalibrationMatch(
            status="capacity_bound",  # 降级到 capacity
            reason="projection_confidence_too_low",
        )

# 2. 显式 strict mode
ComponentRegistration(
    schema_version="wgmma_chain/v2",
    strict_match=True,  # 不允许 projection
    compatibility_projector=None,
)

# 3. Deprecation timeline
CalibrationManifest(
    pack_id="h200-v2",
    schema_version="0.2",
    deprecated=True,
    deprecation_date="2027-01-01",
    replacement="h200-v3",
)
```

**✅ Projector 机制合理，但必须增加验证和拒绝条件（已明确）。**

### 11. Backend capability contract 防护 ✅

**防护机制（已在 v0.1 review 中验证，v0.2 保持）：**

```python
# Frontend 提交完整 graph
graph = ResolvedScheduleGraph(
    regions=[...],      # 所有 region
    phases=[...],       # 所有 phase
    dependencies=[...], # 所有 dependency
)

# Backend 声明 capability
capability = BackendCapability(
    supported_region_kinds=["finite", "periodic", "nested"],
    supported_control_kinds=["barrier", "wgmma_wait"],
    max_actors=4,
    max_nested_depth=3,
)

# Backend 尝试 lower
result = backend.lower(graph, capability)

if result.status == "complete":
    return ModelOutcome(...)
elif result.status == "partial":
    return StructureOnlyOutcome(
        supported_regions=result.supported_regions,
        unsupported_regions=result.unsupported_regions,
        diagnostic=[
            f"Region {r.id} not supported: {r.unsupported_reason}"
            for r in result.unsupported_regions
        ],
    )
```

**后置条件（补充）：**
```python
def validate_graph_completeness(semantic_tree, resolved_graph):
    """验证 resolved graph 包含所有 semantic executable"""
    
    semantic_regions = set(semantic_tree.all_region_ids())
    resolved_regions = set(resolved_graph.all_region_ids())
    
    missing = semantic_regions - resolved_regions
    if missing:
        raise GraphIncompletenessError(
            f"Resolved graph missing semantic regions: {missing}"
        )
```

**✅ Backend capability contract 正确，frontend 不能过滤 region。**

### 12. Lowering 后哪些信息仍是 model/unknown ✅

**明确边界（v0.2 核心改进）：**

| 信息 | Lowering 后能确定 | 是否 realized fact |
|------|------------------|-------------------|
| Block size | ✅ | ✅ Physical fact |
| Register allocation | ✅ | ✅ Physical fact |
| WGMMA shape | ✅ | ✅ Physical fact |
| TMA vs generic LD | ✅ | ✅ Physical fact |
| Barrier placement | ✅ | ✅ Physical fact (compiled constraint) |
| Actor split | ✅ | ✅ Physical fact |
| **Resource order** | ❌ | ❌ **Model/fixed policy** |
| **Cache hit rate** | ❌ | ❌ **Runtime unknown** |
| **Stall cycles** | ❌ | ❌ **Runtime unknown** |
| **Achieved bandwidth** | ❌ | ❌ **Runtime measurement** |
| **Wave interleaving** | ❌ | ❌ **Runtime scheduler** |

**v0.2 明确声明（正确）：**
> Lowering 只产生 CompiledScheduleConstraints；realized 保留给未来 profiler/trace evidence。

**类型区分：**
```python
# Compiled constraints (from lowering)
@dataclass
class CompiledScheduleConstraints:
    order_policy: Literal["fixed", "best_effort"]
    order_specification: Optional[list[PhaseID]]  # 如果 policy=fixed
    barrier_placement: list[ControlFact]
    actor_assignment: dict[PhaseID, ActorID]

# Realized trace (future, from profiler)
@dataclass
class RealizedExecutionTrace:
    order_policy: Literal["realized"]
    observed_interleaving: list[tuple[PhaseID, Timestamp]]
    cache_events: list[CacheEvent]
    stall_cycles: dict[PhaseID, int]
    achieved_throughput: dict[PhaseID, float]
```

**文档验证：是否还误称？**
```bash
# 检查文档中的"realized"用词
grep -n "realized.*order\|realized.*schedule" architecture-vnext-*.md

# 应该：
# - "CompiledScheduleConstraints" 用于 lowering 结果
# - "RealizedExecutionTrace" 只用于未来 profiler
# - 明确区分 "fixed policy" vs "realized trace"
```

**✅ v0.2 已明确区分 compiled constraints vs realized trace。**

### 13. Fixed vs realized order policy 迁移 ✅

**当前混淆（需修正）：**
```python
# 旧代码可能：
order_policy = "realized"  # 但实际是 compiled fixed policy
```

**v0.2 明确分类（正确）：**
```python
OrderPolicy = Literal[
    "best_effort",   # Backend 自由选择（model-best）
    "fixed",         # Compiler 固定顺序（compiled constraint）
    "realized",      # Profiler 观察顺序（future trace）
]

# Lowering 后：只能是 best_effort 或 fixed
CompiledScheduleConstraints(
    order_policy="fixed",
    order_specification=["phase_load", "phase_compute", "phase_store"],
)

# Profiler 后（future）：
RealizedExecutionTrace(
    order_policy="realized",
    observed_interleaving=[
        ("phase_load", 0.0),
        ("phase_compute", 1.2),
        ("phase_store", 2.5),
    ],
)
```

**迁移策略：**
```python
# Step 1: 识别旧代码中的"realized"
# 如果来自 lowering → 改为 "fixed"
if source == "lowered_tir":
    order_policy = "fixed"  # 不是 "realized"

# Step 2: 明确 best_effort 语义
if order_policy == "best_effort":
    # Backend 可以选择任意 legal order
    # TileSight model-best 是 best_effort 的一种
    pass

# Step 3: 保留 "realized" 给未来
if order_policy == "realized":
    # 必须来自 profiler/trace
    assert source in ["nsight_systems", "cupti_trace", "manual_annotation"]
```

**✅ Fixed vs realized 迁移路径清晰。**

### 14. Phase 0–6 gate 是否足够 ✅

**验证矩阵覆盖（11 个 case，已在 v0.1 review 中验证）：**

| Case | Category | 验证重点 |
|------|---------|---------|
| GEMM | A - 完全通过 | 无回归（exact + physical + model）|
| broadcast Add | A - 完全通过 | 新能力（value DAG + domain）|
| 1×1 Conv | A - 完全通过 | 泛化（generic contraction）|
| GELU-erf | B - 结构 + capacity | SFU capacity fidelity |
| Sum single/tiled | B - 结构 + capacity | Nested + reduction |
| RMSNorm/Softmax | B - 结构 + capacity | Multi-phase reduction |
| Attention | B - 结构 + capacity | Persistent + dual-actor |
| Dropout | C - 结构 only | RNG cost incomplete（诚实）|
| FFT | C - 结构 only | Multi-region partial support |

**Gate 分类验证（足够）：**

**Category A：无回归**
```python
def test_no_regression():
    # GEMM 数值
    old = run_v0_2_0(gemm, K=8192)
    new = run_vnext(gemm, K=8192)
    assert abs(new.body_us - old.body_us) / old.body_us < 0.02
    
    # Attention DAG contract
    old_dag = extract_v0_2_0_dag(attention)
    new_dag = extract_vnext_dag(attention)
    assert dag_isomorphic(old_dag, new_dag)
```

**Category B：新能力**
```python
def test_new_capabilities():
    # Sum tiled: nested region 保留
    tree = extract_vnext(sum_tiled)
    assert any(r.kind == "nested_serial" for r in tree.regions)
    
    # Softmax: multi-phase 保留
    graph = extract_vnext(softmax)
    assert len(graph.phases) >= 3
    
    # Attention: dual-actor 保留
    assert len(graph.actors) == 2
```

**Category C：诚实降级**
```python
def test_honest_degradation():
    # Dropout: RNG cost 缺失
    result = run_vnext(dropout)
    assert result.status == "structure_only"
    assert "RNG cost not calibrated" in result.diagnostics
    
    # FFT: multi-region partial
    result = run_vnext(fft)
    assert result.status == "partial"
    assert len(result.unsupported_regions) > 0
```

**✅ Gate 覆盖无回归、新能力、诚实降级三类，足以证明大修完成。**

## 最终设计决策汇总

### ✅ 接受的设计决策

1. **三层分离：SemanticProgramTree → PhysicalExecutionOverlay → ResolvedScheduleGraph**
   - Semantic 只保证 executable structure complete
   - Physical 补充 realized implementation
   - Resolved 在两者之上形成 schedule topology

2. **Candidate → physical → resolved phase 因果链**
   - Semantic 产生 candidate action（not final phase）
   - Physical binding 发现 split/fusion
   - Resolver 确定 final phase topology

3. **Compiled constraints vs realized trace**
   - Lowering 只产生 CompiledScheduleConstraints
   - Realized trace 保留给未来 profiler evidence
   - Order policy: best_effort / fixed / realized

4. **ir_only=True 语义**
   - Semantic-complete
   - Physical-partial（no compilation）
   - Schedule-partial（best-effort from semantic）
   - Cost-incomplete（capacity or missing）

5. **Frozen topology after resolution**
   - Phase grouping 在 cost recognition 之前
   - Topology 构造后冻结
   - Component 不能修改 dependency

6. **Partial extraction 表达**
   - PhysicalCheckpoint with provenance
   - Coverage: covered/uncovered regions
   - Confidence: 0.0-1.0

7. **Backend capability negotiation**
   - Frontend 提交完整 graph
   - Backend 返回 complete/partial
   - Unsupported region 保留在 diagnostic

### ⚠️ 需要补充的防护机制

**1. Calibration projector 拒绝条件（高优先级）**
```python
# Phase 0 实施时必须增加：
- Schema major version 不同 → 拒绝
- Workload 特征超出假设 → 拒绝
- Projection confidence < 0.8 → 降级到 capacity
```

**2. 后置条件验证（高优先级）**
```python
# 必须在每个 phase 结束时验证：
- validate_kernel_plan_purity()
- validate_no_topology_duplication()
- validate_domain_layout_physical_separation()
- validate_graph_completeness()
```

**3. Order policy 迁移审计（中优先级）**
```bash
# Phase 1 开始前审计旧代码：
grep -r "order_policy.*realized" src/
# 来自 lowering → 改为 "fixed"
# 来自其他 → 删除或标记 TODO
```

**4. 文档用词审计（中优先级）**
```bash
# 检查是否误用"realized"：
grep -r "realized.*physical\|realized.*fact" docs/
# 应该：明确区分 physical fact vs runtime measurement
```

## 实施路线图

### Phase 0：Schema decision（2-3 周）

**交付：**
- KernelPlan schema 定义
- SemanticProgramTree schema 定义
- PhysicalExecutionOverlay schema 定义
- ResolvedScheduleGraph schema 定义
- Schema review 通过

### Phase 1：Semantic tree extraction（3-4 周）

**交付：**
- Complete census（不选择主循环）
- ValueExpression / BufferAccess / LogicalDomain / Control facts
- SemanticRegionFact
- SemanticProgramTree 构造
- Gate: 11 个 case 的 semantic tree 完整

### Phase 2：Physical overlay extraction（4-5 周）

**交付：**
- Lowered TIR extractor
- CUDA source extractor
- Physical binding resolver
- PhysicalExecutionOverlay 构造
- Gate: GEMM/Attention physical facts 正确

### Phase 3：Schedule resolution（3-4 周）

**交付：**
- CandidateScheduleAction 分析
- ScheduleResolver（semantic + physical → resolved）
- ResolvedScheduleGraph 构造
- Gate: Phase topology 正确（split/fusion 支持）

### Phase 4：Component migration（4-5 周）

**交付：**
- 迁移 WGMMA/TMA/capacity components
- 更新 workload key（使用 vNext facts）
- Component matching（版本兼容）
- Gate: GEMM exact calibration 继续命中

### Phase 5：TileSight lowering（5-6 周）

**交付：**
- Backend capability contract
- Lower complete region graph
- Actor/nested/control support
- Gate: GEMM/Attention 数值不回归

### Phase 6：Public API integration（2-3 周）

**交付：**
- 接入 profile/profile_primfunc/CLI
- 后置条件验证
- Migration diagnostic
- Gate: 所有测试通过，文档更新

**总计：23-30 周（6-7.5 个月）**

## 风险评估与缓解

### 高风险项

**Risk 1：Phase 4 component migration**
- 风险：旧 component 依赖当前 schema
- 缓解：增量迁移，保持 v0.2.0 路径并行

**Risk 2：Phase 5 TileSight lowering**
- 风险：TileSight 不支持新 region/control
- 缓解：先 structure-only，再补 timing

**Risk 3：Calibration schema 兼容**
- 风险：Key 变化导致旧 calibration 失效
- 缓解：Projector + 严格验证 + 明确 deprecation

### 中风险项

**Risk 4：验证矩阵覆盖**
- 风险：11 个 case 可能不够
- 缓解：Phase 7 扩展，增量补充

**Risk 5：实施时间估计**
- 风险：6-7.5 月可能不够
- 缓解：分阶段验收，可以拆分交付

## 最终建议

### ✅ 通过架构设计验收

**核心判断：**
1. ✅ 问题诊断正确（过早解释 + 结构丢失）
2. ✅ 解决方案合理（三层分离）
3. ✅ 边界清晰（semantic/physical/resolved）
4. ✅ 防护充分（frozen topology, capability contract）
5. ✅ 可行性高（分 6 个 phase，增量迁移）

**可以开始 Phase 0 实施。**

### 必须在 Phase 0 完成前补充

1. **Schema 定义中增加后置条件**
   - validate_kernel_plan_purity
   - validate_no_topology_duplication
   - validate_domain_layout_physical_separation
   - validate_graph_completeness

2. **Calibration projector 增加拒绝条件**
   - Schema major version check
   - Workload feature validation
   - Confidence threshold
   - Deprecation timeline

3. **明确 order policy 语义**
   - best_effort: backend 自由选择
   - fixed: compiler 固定（compiled constraint）
   - realized: profiler 观察（future trace）

4. **ControlFact 补充 conditional branch 字段**
   ```python
   true_region_id: Optional[str]
   false_region_id: Optional[str]
   ```

### Phase 0-6 检查清单

**Phase 0（Schema）：**
- [ ] Schema 定义完整
- [ ] 后置条件明确
- [ ] Serialization format 确定
- [ ] Schema review 通过

**Phase 1（Semantic）：**
- [ ] Complete census（无 region 丢失）
- [ ] Typed facts（value/access/domain/control）
- [ ] 11 case semantic tree 完整

**Phase 2（Physical）：**
- [ ] Lowered TIR + CUDA extractor
- [ ] Physical binding resolver
- [ ] Partial extraction 支持

**Phase 3（Schedule）：**
- [ ] Candidate action 分析
- [ ] Split/fusion support
- [ ] Phase topology 正确

**Phase 4（Component）：**
- [ ] Component migration
- [ ] Key 使用 vNext facts
- [ ] GEMM exact 继续命中

**Phase 5（Backend）：**
- [ ] Capability contract
- [ ] Complete graph lowering
- [ ] GEMM/Attention 不回归

**Phase 6（Integration）：**
- [ ] Public API 接入
- [ ] 所有测试通过
- [ ] 文档更新完成

**完成后：** 本设计文档 archive，内容合入正式架构文档。

## 附录：两轮审计差异

### v0.1 核心问题

1. 暗示 semantic TIR 可以恢复完整 physical
2. Phase grouping 可能过早（在 physical 之前）
3. 缺少 ir_only=True 的语义说明
4. Lowering 结果称为 "realized" 不准确

### v0.2 改进

1. ✅ 明确 semantic-complete ≠ physical-complete
2. ✅ Candidate → physical → resolved 因果链
3. ✅ ir_only=True 返回 semantic-complete + partial physical
4. ✅ Lowering 只产生 CompiledScheduleConstraints
5. ✅ Realized trace 保留给未来 profiler

### 一致的正确决策

1. ✅ 不引入 whole-kernel classifier
2. ✅ Typed facts（value/access/domain/control）
3. ✅ 三层分离（logical domain → layout → physical lane）
4. ✅ 三层解耦（requested → realized → cost resource）
5. ✅ Frozen topology（cost 不能修改 graph）
6. ✅ Backend capability negotiation
7. ✅ Partial extraction 支持
8. ✅ Calibration projector + 验证
9. ✅ 11 case 验证矩阵

**结论：v0.2 是成熟且可实施的架构设计。**

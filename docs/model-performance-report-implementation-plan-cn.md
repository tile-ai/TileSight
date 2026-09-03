# 模型侧统一性能报告实施计划

> 状态：v0.5，M1–M6 已实施，最终独立代码复审通过（CODE PASS）
> 日期：2026-09-03
> 实施范围：NVIDIA H200、单个 TileLang kernel、仅模型分析
> 前置状态：TileLang 事实提取、阶段划分、工作量计算、TileSight 调度、阶段成本和分层内存成本已经进入正式分析路径

## 1. 这一步要解决什么问题

现在的公开结果已经能给出完整 kernel 的模型时间、周期流水的 II 和缓存分析，但它还不是一份完整的性能分析报告：

- 详细阶段成本存在于内部 `PhaseCostEvidence`，公开结果只给出阶段成本数量；
- 阶段、资源服务时间、依赖、TileSight 调度位置和缓存证据还没有汇总到同一个公开对象；
- 六类性能问题还没有统一的结论格式；
- 命令行只能输出简短文本或原始 JSON，没有适合人工阅读的表格报告和 HTML 报告；
- 将来接入 NCU/CUPTI 时，目前没有稳定的位置保存实测值以及模型与实测的比较结论。

本轮直接建立最终报告的模型侧结构。运行时字段先保留为空，不建立以后需要废弃的临时报告。

```text
现有正式分析入口 profile(...)
  -> SemanticProgramTree
  -> ResolvedScheduleGraph
  -> phase cost + memory cost
  -> TileSight schedule / latency
  -> ModelPerformanceReport
       -> 表格报告
       -> 独立 HTML 报告
```

## 2. 本轮目标与非目标

### 2.1 目标

1. 每个模型结论都能追溯到阶段、语义操作、TileSight 结果、定标数据或缓存证据。
2. 完整公开每个阶段的模型延迟和分资源服务时间。
3. 在仅模型模式下输出五类可以判断的性能问题；“模型预测偏差”明确返回尚未评估。
4. 提供表格和 HTML 两条报告路径，两者使用完全相同的数据与诊断结果。
5. 保持现有 `profile()` 正式入口、错误边界、缓存回退和 137 个已支持 kernel 的 latency 路径有效。
6. 为将来的 runtime observation 和 compare 模式保留清晰、但不虚构数据的扩展位置。

### 2.2 非目标

本轮不做：

- 自动运行 NCU 或 CUPTI；
- 读取 `.ncu-rep`；
- 把阶段自动映射到 SASS、PC 或单条硬件指令；
- 把模型阶段时间称为实测阶段时间；
- 根据报告需要重新解释 TIR 或重新计算 TileSight；
- 为某个 kernel 名称增加报告特例；
- 修复全仓扫描发现的旧有语义、入口或成本覆盖问题；
- 重新设计现有缓存模型、定标模型或 TileSight 调度算法；
- 合并一个算子启动的多个 kernel；
- 分析一个 PrimFunc 中多个独立 GPU 执行入口。

## 3. 名词和数值含义

### 3.1 阶段

“阶段”指当前 `ResolvedScheduleGraph` 中已经确定的执行阶段。它由 TileLang 高层 TIR 的语义操作、循环、同步、数据依赖和执行区域共同决定，不是 SASS 指令区间。

### 3.2 阶段延迟与资源服务时间

- `modeled_latency_s`：阶段从开始到完成的模型时间；
- `service_time_s`：阶段占用某种资源的服务时间；
- `offset_s`：该资源服务相对于阶段开始的位置；
- 一个阶段可以同时使用多种资源；
- 资源服务区间必须完全落在阶段完成区间内。

### 3.3 三种证据来源

最终报告从一开始就冻结下面三个名称：

| 名称 | 含义 | 本轮是否产生 |
|---|---|---|
| `modeled` | 模型直接计算的值 | 是 |
| `measured_kernel` | NCU/CUPTI 对完整 kernel 的直接测量 | 否 |
| `allocated_from_kernel_measurement` | 根据模型比例从完整 kernel 实测值分配得到 | 否 |

没有 runtime observation 时，诊断中的 `observed_values` 和所有 allocated metric 必须为空，不能用模型值占位。

### 3.4 诊断状态

每条诊断只能使用以下状态：

- `detected`：现有证据满足该问题的判定规则；
- `not_detected`：现有证据完整，且不满足判定规则；
- `inconclusive`：该诊断需要的模型证据不完整；
- `not_evaluated`：当前模式不执行这类诊断，例如模型模式下的模型预测偏差。

`partial` 是整份报告或请求的完整性状态，不代替以上诊断状态。

### 3.5 分析范围

报告使用有限且明确的范围名称：

- `phase`：一个模型阶段；
- `periodic_region`：一个重复流水区域；
- `cta`：一个 CTA 的工作；
- `sm_wave`：同一波次在 SM 上运行的一组 CTA；
- `kernel`：完整 kernel。

本轮不声称给出 cluster 级动态执行还原。存在明确 cluster 静态信息时可以保存为元数据，但不据此生成负载不均结论。

## 4. 总体架构决定

### 4.1 现有 `profile()` 仍是唯一分析入口

报告层不建立第二条 TileLang 分析路径。现有入口仍负责：

```text
文件和函数
  -> PrimFunc
  -> 语义事实
  -> 调度图
  -> 工作量与阶段成本
  -> TileSight
  -> AdapterProfileReport
```

本轮在同一次运行中增加 `model_performance` 字段。它必须从仍在内存中的类型化事实和 `TileSightLoweringResult` 构造，禁止把已序列化的 `semantic_plan` 文本或字典重新解析一遍。

这样可以保证：

- 现有用户入口不变；
- 现有错误处理、worker 隔离和正式缓存路径不变；
- 报告层只消费上游事实，不成为新的语义解释器；
- TileLang 或 TileSight 升级时，变化仍集中在已有边界。

### 4.2 最终报告作为现有运行报告的组成部分

顶层仍使用 `AdapterProfileReport` 保存一次分析运行的入口、编译、设备、定标、阶段状态和原始数值结果，新增：

```python
model_performance: ModelPerformanceReport | None
```

`ModelPerformanceReport` 只保存性能报告所需的稳定事实，不复制整个 semantic tree、编译产物或原始日志。两者通过稳定 ID 和摘要关联。

`AdapterProfileReport` 的 schema 需要从当前 `1.2` 升级。旧 schema 的读取策略必须在 M1 中明确：要么只接受新版本，要么提供一次明确的结构迁移；不能静默把缺失字段补成“完整报告”。

### 4.3 报告生成分为三层

```text
类型化分析事实
  -> Report Projector：只投影，不重新分析
  -> Diagnosis Engine：只解释报告证据
  -> Renderer：只展示，不产生新结论
```

三层职责如下：

| 层 | 输入 | 输出 | 禁止事项 |
|---|---|---|---|
| Report Projector | bundle、lowering result、TileSight result | 阶段、资源、依赖、内存和调度报告 | 重新解析 TIR、重新计算成本 |
| Diagnosis Engine | 已投影的模型证据 | 结构化诊断 | kernel 名称特例、读取 HTML/CSV |
| Renderer | 同一份模型报告 | 表格或 HTML | 修改状态、重新判断问题 |

### 4.4 表格与 HTML 共用一个展示数据层

CLI controller 从 worker 取得的是经过验证的 canonical JSON payload，不是重新构造的 dataclass。因此增加一个只消费已验证 payload 的纯函数：

```python
build_report_view(validated_payload: Mapping[str, Any]) -> ReportViewModel
```

`ReportViewModel` 同时包含规范化 tables 和 timeline。CSV 与 HTML 都只消费它；不得为 CLI 增加不完整的 payload→dataclass decoder，HTML 也不得绕过 view model 读取原始报告后独立计算结论。

## 5. 公开数据结构草案

下面是字段方向，不要求实现时机械照抄类名，但字段语义和关系必须在 M1 gate 前冻结。

### 5.1 模型性能报告

```python
@dataclass(frozen=True)
class ModelPerformanceReport:
    schema_version: str
    mode: Literal["model"]
    status: Literal["complete", "partial"]
    request_reports: tuple[ModelRequestReport, ...]
    diagnoses: tuple[PerformanceDiagnosis, ...]
    diagnosis_policy: DiagnosisPolicySnapshot
    evidence_inventory: tuple[EvidenceRecord, ...]
    model_evidence_digest: str
    report_digest: str
    diagnostics: tuple[Diagnostic, ...]
```

规则：

- 每个公开 numeric request 必须有且只有一个 `ModelRequestReport`；
- request ID 必须完全一致；
- 顶层诊断只能引用本报告内存在的证据；
- `model_evidence_digest` 不包含诊断阈值和诊断文字；
- `report_digest` 包含诊断 policy 和结构化诊断；
- 摘要由规范化字段计算，不能依赖对象内存地址或字典插入顺序。

未来的 runtime 数据不放入 `ModelPerformanceReport`。届时在顶层形成并列关系：

```text
AdapterProfileReport
├─ model_performance
├─ runtime_observations       # future sibling
└─ comparison                 # future sibling
```

本轮只在诊断类型中保留空的 `observed_values`，不提前冻结尚未设计的 runtime payload。

### 5.2 请求报告

```python
@dataclass(frozen=True)
class ModelRequestReport:
    request_id: str
    request_scope: Literal["periodic_dag", "full_native"]
    executable_scope: Literal["none", "periodic", "full_native"]
    numeric_scope: str | None
    status: Literal["complete", "partial", "failed"]
    error_code: str | None
    official_graph: OfficialRequestGraphSummary | None
    cost_contexts: tuple[ModelCostContextReport, ...]
    phases: tuple[PhasePerformanceReport, ...]
    periodic_regions: tuple[PeriodicRegionReport, ...]
    whole_kernel: WholeKernelModelReport | None
    memory: RequestMemoryAnalysis
    diagnosis_ids: tuple[str, ...]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]
```

同一个 phase 可以同时进入不同 numeric request。phase 身份只能保证 request 内唯一，所以所有主键和引用必须使用：

```text
(request_id, phase_id)
(request_id, phase_id, context_digest)  # timing
```

### 5.3 阶段报告

```python
@dataclass(frozen=True)
class PhasePerformanceReport:
    phase_id: str
    region_id: str
    actor_id: str | None
    placement: Literal["pre_loop", "inner", "post_loop", "finite", "unknown"]
    semantic_operation_ids: tuple[str, ...]
    semantic_operation_kinds: tuple[str, ...]
    work_kinds: tuple[str, ...]
    timings: tuple[PhaseTimingReport, ...]
    cost_status: Literal["complete", "partial", "failed"]
    assumptions: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]
```

`semantic_operation_kinds` 原样保存 SemanticOperationFact 的类别；`work_kinds` 原样保存正式 Work 描述的类别；资源类别只出现在 timing 的 resource services 中。三者不能混成一套枚举，也不把整个 kernel 猜成 GEMM、Attention、FFT 或 Conv。

phase 只保存结构身份。一个 full-native request 会针对 full wave、tail wave 等不同上下文多次计算同一个 phase，因此时间必须单独表示：

```python
@dataclass(frozen=True)
class PhaseTimingReport:
    phase_id: str
    context_digest: str
    modeled_latency_s: float
    resources: tuple[PhaseResourceServiceReport, ...]
    calibration_refs: tuple[EvidenceReference, ...]
    memory_evidence_refs: tuple[EvidenceReference, ...]
```

`PhaseTimingReport` 与 `PhaseCostResolution` 一一对应。没有正式 multiplicity 证据时，不在报告层自行添加 `occurrence_count`。

context 在 request 内只保存一次：

```python
@dataclass(frozen=True)
class ModelCostContextReport:
    context_digest: str
    wave_kind: str
    physical_sm_count: int
    logical_slot_count: int
    active_physical_sms: int
    active_logical_slots: int
    resident_work_units_per_slot: int
    work_units: int
    topology: tuple[tuple[str, JsonValue], ...]
    estimate_scope: str
```

公开 context payload 必须使用与 `WorkCostContext` 相同的 canonical codec 重算摘要，并且等于 `PhaseCostEvidence.context_digest`。每个 timing 只引用同 request 中存在的 context。

### 5.4 资源服务报告

```python
@dataclass(frozen=True)
class PhaseResourceServiceReport:
    resource: str
    service_time_s: float
    offset_s: float
    source: Literal["modeled"] = "modeled"
```

后置条件：

```text
offset_s >= 0
service_time_s > 0
offset_s + service_time_s <= modeled_latency_s
```

### 5.5 依赖报告

```python
@dataclass(frozen=True)
class PhaseDependencyReport:
    source_phase_id: str
    source_event: Literal["start", "done"]
    target_phase_id: str
    target_event: Literal["start", "done"]
    kind: str
    iteration_distance: int
    evidence_refs: tuple[EvidenceReference, ...]
```

依赖来自实际送入 TileSight 的 lowering projection，而不是只使用较粗的 `ResolvedScheduleGraph` dependency。报告层不根据 buffer 名或阶段名称重新猜测依赖。

### 5.6 TileSight 请求图摘要

lowering 必须在 live TileSight 对象之外保存一份 adapter-owned、data-only 的实际请求图摘要：

```python
@dataclass(frozen=True)
class OfficialRequestGraphSummary:
    request_id: str
    selected_phase_ids: tuple[str, ...]
    phase_operation_bindings: tuple[tuple[str, tuple[str, ...]], ...]
    phase_work_bindings: tuple[PhaseWorkBindingReport, ...]
    actor_ownership: tuple[tuple[str, str], ...]
    actor_sequences: tuple[tuple[str, tuple[str, ...]], ...]
    region_memberships: tuple[RegionMembershipReport, ...]
    dependencies: tuple[PhaseDependencyReport, ...]
    carries: tuple[CarryReport, ...]
    pipeline_buffers: tuple[PipelineBufferReport, ...]
    resource_orders: tuple[ResourceOrderReport, ...]
    static_structure_digest: str
    producer_request_digest: str
    result_artifact_digest: str | None
```

`PhaseWorkBindingReport` 保存实际送入 TileSight 的 work kind、schema、digest 和规范化 workload 字段，不根据 semantic operation kind 重新归类。

`_AssembledTileSightProgram` 必须保留实际选中的 dependency projection、carry projection、pipeline-buffer projection、region tree 和 phase Work；不能只保留它们的 ID。摘要在 assembly 成功后立即生成并进入 lowering result，因此即使后续 official numeric call 失败也能审计已组装的请求。只有 assembly 本身失败才允许 `official_graph=None`。

`static_structure_digest` 与 `producer_request_digest` 在 assembly 边界产生；`result_artifact_digest` 只有 official numeric result 成功后才绑定。它不能被解释成 live Python 对象的序列化摘要。

Report Projector 只读这份摘要：不得重新执行 `_assemble()`，不得遍历 live TileSight DAG，也不得从序列化后的 semantic tree 反推 event-level 依赖。`ModelRequestReport` 不再重复保存 dependency payload；表格和诊断统一读取 `official_graph.dependencies`。

phase 的 placement 由摘要中明确的 region membership 和 periodic membership 得出；无法证明时使用 `unknown`。

### 5.7 证据引用与清单

```python
@dataclass(frozen=True)
class EvidenceReference:
    kind: str
    evidence_id: str
    digest: str
    locality: Literal["local", "external"]

@dataclass(frozen=True)
class EvidenceRecord:
    kind: str
    evidence_id: str
    digest: str
    locality: Literal["local", "external"]
```

`evidence_inventory` 是报告内所有证据引用的清单。local 引用必须在清单中唯一闭合；external 引用必须带来源摘要，但不要求把外部 calibration payload 复制进报告。

### 5.8 周期流水报告

```python
@dataclass(frozen=True)
class PeriodicRegionReport:
    region_id: str
    selected_ii_s: float
    best_ii_s: float
    worst_ii_s: float
    resource_ii_s: float
    recurrence_ii_s: float
    credit_ii_s: float
    search_complete: bool
    endpoint_scope: Literal["model_exhaustive", "searched"]
    orderings_explored: int | None
    phase_starts: tuple[tuple[str, float], ...]
    resource_orders: tuple[tuple[str, tuple[str, ...]], ...]
```

模型必须区分：

- `resource_ii_s` 是必要资源下界，不一定有可执行顺序作为证明；
- `best_ii_s` 和 `worst_ii_s` 的含义受 `search_complete` 与 `endpoint_scope` 限制；
- `selected_ii_s` 是本次报告实际采用的模型值；
- `phase_starts` 和 `resource_orders` 属于 selected schedule witness；当前 selected witness 是 constructive best，必须明确记录该语义；
- 不能把 best II 称为当前 TileLang kernel 的实际 II。

### 5.9 完整 kernel 报告

已有 `NativeEstimate` 继续作为完整 kernel 时间的数值来源。模型性能报告只增加解释字段和证据引用，不再计算第二个 total：

```python
@dataclass(frozen=True)
class WholeKernelModelReport:
    kernel_body_s: float
    launch_s: float
    host_dispatch_s: float
    total_s: float
    per_work_unit_s: float
    resident_group_s: float
    sm_count: int
    work_units: int
    physical_programs: int
    active_work_units: int
    active_physical_ctas: int
    resident_ctas_per_sm: int
    effective_resident_ctas_per_sm: int
    wave_capacity: int
    waves: int
    full_waves: int
    tail_work_units: int
    tail_factor: float
    tail_wave_s: float
    evidence_refs: tuple[EvidenceReference, ...]
```

字段来源必须逐项固定：

- `NativeModelResult`：`kernel_body_s`、`launch_s`、`host_dispatch_s`、`total_s`、`per_work_unit_s`、`resident_group_s`、`tail_wave_s`、`resident_ctas_per_sm`、`effective_resident_ctas_per_sm`、`sm_count`；
- `NativeGridResult`：`work_units`、`physical_programs`、`active_work_units`、`active_physical_ctas`、`waves`、`full_waves`、`tail_work_units`、`tail_factor`；
- official native provenance：`wave_capacity_work_units`，数据化为 `wave_capacity`。

Report Projector 不从 total、tail 或 waves 等少数字段反算无法唯一确定的值。`FullNativeArtifact` 必须在 official model boundary 增加上述 data-only 字段，不能要求公开 codec 遍历 live `NativeModelResult`。

同一个 request 的 `WholeKernelModelReport`、`NumericRequestResult.native` 与 `FullNativeArtifact` 中重叠字段必须严格相等。`PeriodicRegionReport` 与现有 `PeriodicEstimate` 的重叠字段也必须严格相等，避免产生第二套 latency 或 II 数值来源。

### 5.10 诊断报告

诊断策略必须随报告保存：

```python
@dataclass(frozen=True)
class DiagnosisPolicySnapshot:
    policy_id: str
    policy_version: str
    thresholds: tuple[tuple[str, float, str], ...]  # name, value, unit
    resource_taxonomy_version: str
    digest: str

@dataclass(frozen=True)
class NamedMetric:
    name: str
    value: float
    unit: str
    source: Literal[
        "modeled",
        "measured_kernel",
        "allocated_from_kernel_measurement",
    ]
```

单位使用冻结 registry，例如 `s`、`bytes`、`ratio`、`count`。本轮所有 `NamedMetric.source` 只能为 `modeled`；`observed_values` 必须为空。

```python
@dataclass(frozen=True)
class PerformanceDiagnosis:
    diagnosis_id: str
    request_id: str
    kind: Literal[
        "pipeline_bottleneck",
        "transfer_anomaly",
        "cache_utilization",
        "compute_io_overlap",
        "load_imbalance",
        "model_deviation",
    ]
    status: Literal[
        "detected", "not_detected", "inconclusive", "not_evaluated"
    ]
    severity: Literal["info", "warning", "critical"]
    scope_kind: Literal["phase", "periodic_region", "cta", "sm_wave", "kernel"]
    scope_id: str
    summary: str
    modeled_values: tuple[NamedMetric, ...]
    observed_values: tuple[NamedMetric, ...]
    derived_values: tuple[NamedMetric, ...]
    evidence_refs: tuple[EvidenceReference, ...]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
```

本轮 `observed_values` 必须为空。模型偏差诊断必须是：

```text
status = not_evaluated
limitation = runtime observation is not available in model mode
```

诊断对象只在 `ModelPerformanceReport.diagnoses` 保存一次；request report 只保存 `diagnosis_ids`，避免复制后发生漂移。

`diagnosis_id` 在整份 model report 内唯一。每个 request 的 `diagnosis_ids` 必须只引用 `request_id` 与自己相同的诊断。policy snapshot 进入 `report_digest`，但不进入 `model_evidence_digest`。

## 6. 模型侧诊断规则

诊断规则必须是集中、版本化、可单元测试的策略对象，不能散落在 HTML 模板或命令行渲染器里。

```python
ModelDiagnosisPolicy(
    bound_tie_relative_tolerance=...,
    l2_request_amplification_ratio_threshold=...,
    ddr_traffic_amplification_ratio_threshold=...,
    transaction_amplification_bytes_threshold=...,
    overlap_ratio_threshold=...,
    tail_utilization_threshold=...,
)
```

cache hit-rate 阈值不在这里重复定义。缓存诊断直接消费已经由正式入口生成的 `CacheUtilizationFinding.l2_hit_rate_threshold`。同一 request 的 finding 阈值不一致时拒绝报告。

其余阈值必须带单位并进入报告的假设和摘要。用户修改阈值不会改变 `model_evidence_digest`，只会改变诊断与 `report_digest`。

### 6.1 Pipeline 瓶颈

对周期区域比较：

```text
resource_ii
recurrence_ii
credit_ii
```

最大项决定约束类别；在相对容差内并列时必须报告多个约束，不能任意选择一个。

当 resource bound 最大时，还需要说明最可能限制的资源。实施优先级为：

1. 如果 TileSight 正式结果能直接给出逐资源下界，原样保存；
2. 否则根据本次送入 TileSight 的逐阶段 resource service demand 计算逐资源必要下界，并验证其最大值与 TileSight `resource_ii_s` 在容差内一致；
3. 如果无法闭合，只报告 `resource_bound`，资源名称标记为未知，不能通过最长阶段猜测。

完整 kernel 没有周期 II 时，只在目标执行 region 有限、无环、dependency 完整且所有 multiplicity 已知时，才使用依赖图和对应 context 的阶段 latency 计算模型关键路径。循环、未解析分支、未知 occurrence、缺失 dependency 或无法选择唯一 context 时返回 `inconclusive`。它即使可算，也只是静态模型关键路径，不是实测关键路径。

### 6.2 跨层级搬运异常

直接消费已有 `MemoryTrafficReport`：

- payload read/write；
- L1.5/L2/DDR 请求和流量；
- transaction amplification bytes；
- L2 request amplification ratio；
- DDR traffic amplification ratio。

三者分别使用带单位的版本化阈值，不能用一个数混合比较。超过对应阈值时报告 `detected`。证据不足或 cache fallback 时返回 `inconclusive`，不能拿旧 latency 路径补造分层流量。

### 6.3 缓存利用异常

复用现有 `CacheUtilizationFinding` 的判定结果，不建立第二套 hit-rate 判断。

报告同时展示：

- 聚合 L2 hit rate；
- 每个访问的 L2 hit rate；
- 对应 L2 请求字节数；
- 当前阈值；
- cache model 的近似假设。

### 6.4 计算与 IO 重叠

只报告模型允许或模型选择的重叠，不使用“实际重叠”一词。

对于有 phase start witness 的周期区域：

1. 使用 `phase_start + resource offset` 得到每个资源服务区间；
2. compute resource 集合固定为 `tensor/scalar_cuda/sfu`，IO resource 集合固定为 `tma/memory_copy/ldst` 和 `memory.*`；shared-memory 当前通过独立内存证据报告，不重复计入 phase resource 区间；这套分类由 M1 冻结，不能按 kernel 改变；
3. 以半开区间表示服务时间；跨越周期边界的区间按 II 切分并折回一个周期；phase latency 大于 II 时，根据周期副本展开到覆盖一个稳定周期；
4. 同一集合内多资源重叠先做区间并集，避免重复计时，再计算 compute 并集与 IO 并集的交集；
5. 同时输出 `overlap_time_s`、`compute_covered_ratio` 和 `io_covered_ratio`，不使用一个含义不明的统一比例；
6. 列出与未重叠区间相连的依赖和固定资源顺序，称为“相关约束”，不声称它们一定阻止了进一步重叠。

对于只有 `resource_ii` 下界、没有 schedule witness 的结果，只能报告 overlap opportunity，不能生成 overlap ratio。

resource taxonomy 是 `DiagnosisPolicySnapshot` 的一部分。遇到本版本未分类、但有正服务时间的 resource 时，overlap 诊断返回 `inconclusive`，不能静默忽略该资源。

### 6.5 负载不均

本轮对两个范围分别处理：

1. 当前 `ControlFact` 只有条件和真假 region，没有 active-lane 数量与各线程路径成本。本轮不让 diagnosis engine 重新遍历 semantic tree，因此 CTA divergence 一律返回 `inconclusive`；可以列出“存在 conditional branch”这一事实，但不能判断它是否数据相关或负载不均程度。未来如要支持，必须新增独立、可审计的 `CtaDivergenceEvidence` 生产边界；
2. 有 `work_units`、`sm_count`、resident CTA、wave capacity、full waves、tail work units、tail factor 和 tail wave time 时，报告 SM 空闲和尾波利用率。

尾波诊断只消费 `WholeKernelModelReport`。其字段按第 5.9 节分别来自 `NativeModelResult`、`NativeGridResult` 和 official native provenance：`tail_wave_s`、resident CTA 与 `sm_count` 来自 `NativeModelResult`；`work_units`、waves、tail work units 与 `tail_factor` 来自 `NativeGridResult`；`wave_capacity` 来自 provenance 的 `wave_capacity_work_units`。报告层不得反推；缺少任何必要字段时返回 `inconclusive`。

### 6.6 模型预测偏差

本轮固定生成一条 `not_evaluated` 诊断，为 runtime 契约留下稳定位置，不接受目标 kernel 实测时间作为模型定标输入。

## 7. 两条报告输出路径

### 7.1 表格报告

“表格报告”定义为一个目录中的 UTF-8 CSV 表和一份索引 JSON。CSV 可以直接由 Excel、数据库或数据分析工具打开，不给核心包增加电子表格库依赖。

```text
report-directory/
  report.json
  index.json
  summary.csv
  requests.csv
  phases.csv
  phase_timings.csv
  resources.csv
  actors.csv
  regions.csv
  dependencies.csv
  carries.csv
  pipeline_buffers.csv
  resource_orders.csv
  periodic_regions.csv
  native_grid.csv
  memory_traffic.csv
  cache_accesses.csv
  diagnoses.csv
  diagnosis_metrics.csv
  evidence.csv
  assumptions.csv
  diagnostics.csv
```

规则：

- 所有 CSV 使用 UTF-8 with BOM，便于常用表格软件直接显示中文；
- 时间统一保存为秒，列名使用 `_s`；显示单位不进入数据列；
- 字节数统一使用 `_bytes`；比例统一使用 `[0, 1]`；
- 每张表必须含稳定主键或外键；
- 空值为空字段，不使用 `unknown`、`N/A` 等字符串污染数值列；
- 行顺序固定，不能依赖集合或字典遍历顺序；
- `index.json` 记录 schema、文件名、行数、列定义和 SHA-256；
- 面向 Excel 的用户可控文本若以 `= + - @`、制表符或回车开头，CSV renderer 必须增加防公式执行的前缀；未经修改的原始值仍保存在 `report.json`；
- 默认拒绝已经存在的目标目录；只有显式 `--overwrite-report` 才允许替换；
- staging 目录必须建在目标的同一父目录，所有文件和 index 完成后才能发布；
- Windows 下不假定可以原子替换已有非空目录。覆盖时先验证精确目标，再采用受控备份、发布和失败恢复流程；
- staging、备份和最终目录命名不得使用未解析环境变量或宽泛路径；
- 同一目标的并发写入通过独占 lock 文件拒绝，不能互相覆盖；
- 失败时不能留下看似完整的半份报告，成功后不得遗留 staging 或备份。

后续如确实需要 `.xlsx`，可以在相同 `ReportViewModel.tables` 上增加可选 renderer，不改变报告和诊断契约。本轮 gate 以无额外依赖的 CSV 表格包为准。

### 7.2 独立 HTML 报告

HTML 是单个文件：

- CSS 和少量交互脚本内嵌；
- 不加载 CDN、字体、图片或其他网络资源；
- 离线打开即可阅读；
- 所有用户源码路径、诊断消息和操作名称必须进行 HTML 转义；
- 不允许字符串拼接未转义的 `<script>` 内容；
- 不在 HTML 中执行表达式、源码或诊断文本；
- incomplete/failed 报告也必须能安全生成，并清楚显示缺失内容。

页面至少包含：

1. kernel、设备、定标、状态和模型含义摘要；
2. 完整 kernel latency 或周期 II；
3. 六类问题卡片；
4. 阶段表；
5. 资源服务表；
6. pipeline 时间线；
7. 分层内存与缓存表；
8. 假设、限制和 diagnostics；
9. 报告 schema 与 evidence digest。

时间线使用已经给出的 phase start、phase latency、resource offset 和 service time 绘制。renderer 不得为缺少 start witness 的阶段自行安排位置。

HTML 安全测试必须覆盖 `<script>`、`</script>`、`& < > " '`、U+2028、U+2029 和嵌入源码路径。HTML 增加禁止网络资源的 CSP meta、基本可访问性标签和打印样式。

### 7.3 命令行形式

保留现有 `human` 和 `json`，增加明确的报告输出选项。具体参数名在 M4 冻结，建议形式：

```text
tilesight-tilelang profile FILE:FUNCTION ... --report-tables DIR
tilesight-tilelang profile FILE:FUNCTION ... --report-html REPORT.html
```

一次分析可以同时写 JSON、表格目录和 HTML。worker 仍只通过 `report.json` 传递数据；表格和 HTML 由主进程在验证 `report.json` 后生成，第三方库日志不能进入输出文件。

所有 JSON 文件、CSV 目录和 HTML 路径在写入前必须解析为绝对路径并检查两两冲突；文件不得与目录互为父子覆盖目标。

## 8. 完整性与失败处理

### 8.1 报告不能掩盖上游 partial

- 上游请求 partial，模型请求报告不得标记 complete；
- 某个 phase 缺 cost 时，保留 phase 和诊断，cost 为空；
- cache fallback 时，保留 latency，并将缓存、搬运相关诊断标为 inconclusive；
- 没有 periodic witness 时，保留 II 下界，不绘制虚构时间线；
- HTML 和表格生成失败属于 renderer 错误，不能改变已经生成的模型分析结论。

### 8.2 后置条件

至少检查：

1. numeric request 与 model request 一一对应；
2. 每个 request 内 phase ID 唯一；
3. dependency 两端 phase 存在；
4. periodic phase start 引用的 phase 存在；
5. complete phase timing 与内部 `PhaseCostResolution` 按 `(request_id, phase_id, context_digest)` 一一对应；
6. resource interval 不超过 phase latency；
7. memory phase binding 引用存在；
8. diagnosis 的 scope 和 evidence 引用存在；
9. model report 不含 runtime payload，所有 `observed_values` 为空；
10. 两条 renderer 不得改变报告 digest。

### 8.3 错误边界

沿用现有 adapter-owned error code 和开放的 `Diagnostic.boundary`。新增边界建议集中为：

```text
report.project
report.diagnose
report.tables
report.html
```

`model` 阶段成功后增加独立 `model_report` stage：

```text
model 成功
  -> numeric_results 保留
  -> model_report projector + diagnosis
```

若 projector 或 diagnosis 发生未能局部化的失败：

- 不改写 `tilesight.official_model` 状态；
- 不丢弃已经验证的 numeric results；
- `model_report` stage 标为 failed；
- 顶层报告为 partial；
- `model_performance=None`，避免发布半验证对象。

可预期的单项证据不足不是异常，应生成 `inconclusive` 诊断。第三方电子表格库本轮不进入核心路径。HTML 使用标准库和受控模板函数。

renderer 位于 CLI controller。它抛出 adapter-owned `ReportRenderError(code, boundary)`，由 CLI 映射到稳定的输出/协议错误 exit code；renderer 失败不能修改 worker 已经产生并验证的报告，也不能通过捕获日志文本判断错误类型。

### 8.4 `model_report` 阶段状态矩阵

| 条件 | requested | stage status | model_performance | 对原 overall status 的影响 |
|---|---:|---|---|---|
| `ir_only=True` 或 model 未请求 | false | skipped | `None` | 不改变原有状态 |
| model 有 complete numeric result | true | complete 或 partial | 生成；由证据完整性决定状态 | 按正常 stage 规则汇总 |
| model 有 partial/failed numeric result，但至少存在一个 numeric result | true | partial | 生成 partial model report | 顶层至少 partial |
| model 没有产生任何 numeric result | true | partial | `None` | 顶层 partial，保留 model diagnostics |
| projector/diagnosis 意外失败 | true | failed | `None` | 顶层 partial，numeric results 保留 |

`model_report` 的失败不能把 entry 或 semantic 改成 failed；只有原有 entry/semantic 边界失败时，才沿用当前顶层 failed 规则。

## 9. 实施阶段与 gate

### M0：设计与独立审阅

工作：

- 冻结本文的目标、数据流和非目标；
- 审阅现有 public contract、worker 边界、TileSight witness 和 cache report；
- 独立 session 检查是否存在重复分析、接口因果倒置或无法验证的诊断。

Gate：

- 评审结论为 DESIGN PASS；
- 所有必须修改项写入本文；
- 表格与 HTML 的唯一数据来源得到确认；
- phase cost、resource bound 和 overlap 无 witness 时的处理明确；
- 不开始写生产代码。

### M1：冻结报告契约

工作：

- 新增模型报告、请求报告、phase、resource、dependency、diagnosis 和 metric 类型；
- 新增 `OfficialRequestGraphSummary`、phase × context timing、证据清单和引用类型；
- 新增 `ModelCostContextReport`、`DiagnosisPolicySnapshot`、`NamedMetric`、metric unit registry 和 resource taxonomy version；
- 更新 JSON schema 版本与严格校验；
- 建立 round-trip 和错误反例；
- schema 升级为新的严格版本；旧 `1.2` payload 默认拒绝。如确需读取历史文件，另做显式离线迁移器，validator 不静默补字段。

Gate：

- 所有公开类型使用 frozen dataclass；
- 所有状态、scope 和单位有封闭定义；
- JSON 无 NaN/Inf，顺序稳定；
- 错误引用、重复 ID、越界 resource interval、model mode 下非空 `observed_values` 都会被拒绝；
- `(request_id, phase_id, context_digest)` timing 身份唯一；
- policy snapshot 可重算 digest，model mode 的 metric source 只能为 modeled；
- diagnosis ID 全局唯一，request 只能引用自己的诊断；
- local evidence 全部闭合，external evidence 均有 digest；
- 现有 CPU tests 全部通过。

### M2：投影详细阶段证据

工作：

- 从同一次分析中的 `AnalysisPlanBundle`、`TileSightLoweringResult` 和 cost resolution 投影报告；
- 扩充 `_AssembledTileSightProgram`，保留实际选中的 region tree、phase Work、event dependency、carry、pipeline buffer 和 resource order projection；
- 在 assembly 成功边界保存实际送入 TileSight 的 data-only request graph summary；即使后续 numeric call 失败仍保留；
- 在 official native result 边界保存完整 native model、grid 和 `wave_capacity_work_units` provenance 字段；
- 公开 phase cost、resource service、依赖、periodic witness、whole-kernel estimate 和 memory evidence 引用；
- 不解析序列化后的 `semantic_plan`。

Gate：

- complete `PhaseCostResolution` 与公开 `PhaseTimingReport` 一一对应；同一 phase 的多个 wave context 不得合并或覆盖；
- request summary 完整保存 selected phases、event-level dependencies、actor sequence、carries、pipeline buffers 和最终 resource orders；
- phase work bindings 的 schema、payload 与 digest 可独立审计；
- 公开 `ModelCostContextReport` 重算摘要等于内部 `WorkCostContext`/cost evidence context digest；
- GEMM 的 load、tensor compute、store 等阶段可追踪；
- Attention 的 QK、softmax、PV、搬运和循环依赖可追踪；
- phase、resource、dependency、memory 的引用闭合；
- 现有 GEMM/Attention latency 数值逐位或在既有容差内保持不变；
- 原有 cache fallback 行为保持不变。
- whole-kernel 与 periodic 报告的重叠数值严格等于原有 numeric result 和 official artifact。

### M3：模型诊断

工作：

- 实现 pipeline、搬运、缓存、overlap、负载五类模型诊断；
- 模型预测偏差返回 `not_evaluated`；
- 所有阈值进入统一 policy；
- 增加并列瓶颈、缺少 witness、cache fallback、未知 tail 等反例。

Gate：

- 同一份证据和 policy 总是产生相同诊断；
- 诊断不读取 kernel family 或 kernel 名称；
- 诊断不重新调用 TileSight；
- 缺失证据返回 inconclusive/not_evaluated，不返回无依据的 not_detected；
- GEMM、Attention、elementwise、reduce 的冻结真实 fixture 至少各有一个可审计报告；CTA divergence 在没有专用证据时必须 inconclusive；
- overlap 的区间折回、重复副本、资源集合、分母和去重均有边界测试；
- cache finding 是 hit-rate 阈值的唯一来源；三种搬运阈值单位不会混用；
- 所有诊断都能反向找到证据 ID。

### M4：正式入口、表格和 HTML

工作：

- 将模型报告接入现有 `profile()` 的正式结果；
- 实现统一的 `ReportViewModel`（tables + timeline）；
- 实现 CSV 表格目录；
- 实现独立 HTML；
- 增加 Python renderer API 和 CLI 参数；
- 更新用户文档和示例。

Gate：

- Python dataclass 与 CLI validated payload 表示同一份 canonical report；
- 同一报告的 JSON、CSV 和 HTML 中 request/phase/diagnosis 数量一致；
- HTML 无网络依赖，CSP、恶意文本转义和 U+2028/U+2029 测试通过；
- incomplete 和 failed 报告可渲染；
- CSV 列、类型、复合主外键、公式注入防护和摘要通过检查；
- 已存在目标、覆盖恢复、并发写入和输出路径冲突测试通过；
- renderer 失败不覆盖有效 `report.json`；
- wheel 安装后用一个真实 kernel 能生成 JSON、CSV 和 HTML；
- 现有 CLI exit code 语义不变。

### M5：TileOps 全仓模型报告扫描

工作：

- 对当前有官方参数的 TileOps kernel 运行正式报告入口；
- 统计 report complete/partial/failed；
- 统计六类诊断的 complete/inconclusive/not_evaluated；
- 核对历史 137 个 latency kernel 不退步；
- 汇总新发现的问题，但不在扫描过程中增加单 kernel 修复。

Gate：

- 137/137 历史 latency 结果仍存在；
- 原 136 个消费 memory cost 的 kernel 不退步；
- 每个成功 numeric request 都有模型请求报告；
- 每个有效报告的表格和 HTML renderer error 均为 0；稳定 renderer error 只用于故意构造的错误测试；
- 0 个静默丢失 phase、diagnosis 或 evidence 引用；
- 生成环境、源码 revision、TileSight revision、输入参数和摘要完整的扫描报告；
- 将剩余问题按共同原因分组，不在 production code 中添加 kernel 名特例。

### M6：最终独立代码审阅

工作：

- 开启未参与实现的独立 session；
- 审阅数据契约、证据闭包、诊断规则、renderer 安全和全仓扫描结果；
- 对必须修改项逐项修复并复审。

Gate：

- CODE PASS；
- 工作树变更全部有明确归属；
- 文档、测试、代码和扫描统计一致；
- 完成后再提交和 push。

## 10. 测试组织与去重

测试分四层，避免每个小 gate 重复全仓扫描：

1. 契约单元测试：每次修改运行；
2. projector/diagnosis 单元测试：使用冻结的最小事实 fixture；
3. GEMM、Attention 深度 H200 gate 与 wheel 真实入口：只在 M2/M4 的对应边界运行；模型诊断优先使用这些 gate 冻结下来的真实 fixture 做 CPU 测试；
4. TileOps 全仓扫描：只在 M5 运行一次。只有 M5 之后修改了 production logic，才重跑受影响分组并进行一次最终收口扫描。

H200 只用于需要真实 TileLang 编译、TileSight H200 配置或已有 GPU gate 的测试。纯报告契约、CSV 和 HTML 测试必须能在无 GPU 环境运行。

阶段测试矩阵固定为：

| 阶段 | 必跑 gate |
|---|---|
| M1 | CPU contract、codec、validator 反例 |
| M2 | CPU projector + GEMM/Attention H200 深度 gate |
| M3 | 冻结真实 fixture 的 CPU diagnosis tests |
| M4 | renderer 安全测试、wheel 安装、一个真实 kernel |
| M5 | 一次 TileOps 全仓扫描；production logic 修改后才进行最终收口扫描 |

## 11. 需要保留的兼容性

本轮不得破坏：

- `profile()`、`profile_primfunc()`、`profile_tilelang_kernel()`；
- worker 的 `report.json` 唯一数据通道；
- 现有 human/json 输出；
- adapter-owned error code 与 boundary；
- `ir_only=True` 的 partial 语义；
- cache complete/approximate/fallback/failed 状态；
- 现有 calibration pack 选择和 evidence digest；
- TileSight best/selected/worst II 的原始含义；
- 已有 137 个完整 latency kernel 的数值路径。

## 12. 本轮完成后的产品状态

用户可以运行一次正式分析，同时得到：

```text
原始 JSON 报告
结构化 CSV 表格目录
独立 HTML 性能报告
```

报告可以回答：

- 模型认为 kernel 或周期流水需要多长时间；
- 每个阶段做什么、依赖谁、占用什么资源以及耗时多少；
- 哪个约束决定模型瓶颈；
- 预测的跨层级搬运量、缓存命中率和流量放大；
- 模型选择的 compute/IO 重叠情况；
- CTA 分支或 SM 尾波是否显示负载不均风险；
- 哪些结论因证据不足而无法判断；
- 所有数值来自哪个定标、TileSight 结果或缓存证据。

报告此时仍不会声称知道目标 kernel 的真实运行时间。下一步根据报告中明确为空的 observed fields，冻结 runtime observation 契约并给测量同事发布采集清单。

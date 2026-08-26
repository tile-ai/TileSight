# TileSight for TileLang：架构、工作流程与边界

> 文档定位：面向人工设计审阅和后续维护者，解释系统如何工作、各组件为什么存在、接口边界
> 在哪里。本文不记录开发排期和阶段验收；实施顺序见
> [`user-entry-compilation-calibration-plan-cn.md`](user-entry-compilation-calibration-plan-cn.md)。
>
> 状态（2026-08-26）：Phase 0–6 已实现。统一 facts、workload component registry、
> calibration binding、cost composition、TileSight backend bridge、公共错误合同和 file:function CLI
> 已进入公共路径；CLI/vertical gate 证据见
> [`phase6-implementation-audit-cn.md`](phase6-implementation-audit-cn.md)。

## 1. 系统要解决什么问题

用户只提供 TileLang kernel 文件、函数名和参数：

```python
report = profile(
    file="attention.py",
    function="flash_attention",
    compile_args={...},
    gpu="h200",
)
```

系统负责完成：

1. 加载并唯一解析用户指定的 TileLang 入口；
2. 获得 semantic TIR、generated CUDA、binary metadata 和设备属性；
3. 把不同编译层的观察统一成可审计的程序事实；
4. 从事实图构造 TileSight 调度 DAG；
5. 识别能与 microbenchmark 对齐的 workload，并匹配 calibration；
6. 将不同来源的 cost evidence 组装成每个 phase 的 `Timing`；
7. 由 TileSight 分析依赖、资源竞争、overlap、II、region 和 grid latency；
8. 输出数值、适用范围、缺失信息和完整 provenance。

系统不要求先把整个 kernel 分类为 GEMM、Attention 或某种固定模板。GEMM、TMA streaming、
online-softmax chain 等名称描述的是局部、可定标的 workload schema，不是 whole-kernel family。

## 2. 三条核心原则

### 2.1 唯一事实源

DAG lowering 和 calibration binding 必须读取同一个 `AnalysisPlanBundle`，并记录相同的 facts
digest。禁止为 cost model 再写一套 TileLang/TIR/CUDA parser。

### 2.2 cost 只提供局部证据，调度只由模型后端完成

Workload component 可以提供 completion latency、某个资源的 service time 或显式 projection，
但不能自行计算跨 phase overlap。`CostComposer` 只组装单 phase `Timing`；TileSight 才负责依赖
调度、资源排序、II 和跨 phase overlap。

### 2.3 事实、测量与推断分层

```text
编译事实       AnalysisPlanBundle
派生 workload  BindingCandidate + WorkloadExecutionKey
实测 observation Calibration pack + raw CUPTI payload
匹配后证据     CostEvidence
模型推断       TileSight schedule / II / latency
```

例如，`wgmma_ss` 是编译事实；“四条 accumulator-carried WGMMA 构成一个可定标 chain”是
component 派生；`206.592 ns` 是某个适用条件下的 observation；把它绑定成某个 phase 的
completion latency 是 evidence；最终 `II=381.954 ns` 是 TileSight 推断。审计报告不得把这些
层次混写成同一种“已知信息”。

## 3. 完整工作流程

```text
UserRequest(file, function, args, gpu)
                 |
                 v
       EntryLoader / PrimFuncResolver
                 |
                 v
          TileLangCompiler
     semantic TIR / CUDA / cubin / device facts
                 |
                 v
       Frontend Fact Extractors
                 |
                 v
          AnalysisPlanBundle
          facts digest = F
          /             \
         v               v
 ExecutionDAGLowerer   WorkloadModelRegistry snapshot
         |               |
         |        WorkloadModelComponent(s)
         |               |
         |         CostBindingPlan
         |               |
         |          CostEvidence
         |               |
         |        CostComposer / Oracle
         |               |
         +-------+-------+
                 v
          ModelBackendBridge
           (TileSight first)
                 |
                 v
        ProfileOutcome + audit trail
```

两条分支只在模型后端处重新汇合：左边描述“程序允许怎样执行”，右边描述“各 phase 占用资源
和完成需要多少 cost”。两边都引用 facts digest `F`，因此不会出现 DAG 分析了一组 phase、cost
却绑定到另一套解释的情况。

## 4. 数据层次与所有权

| 数据 | 谁产生 | 谁消费 | 它不表示什么 |
| --- | --- | --- | --- |
| raw TIR/CUDA/cubin | TileLang compiler | frontend extractors | 稳定的跨版本公共接口 |
| `AnalysisPlanBundle` | frontend extractors | DAG lowerer、workload components | calibration 或预测值 |
| `BindingCandidate` | workload component | 同一 component 的 key/binding 逻辑 | 新的程序事实 |
| `WorkloadExecutionKey` | workload component | calibration matcher | GPU 运行环境或当前 grid |
| `CalibrationObservation` | benchmark pack | workload component | 对所有架构/上下文都成立的常量 |
| `CostEvidence` | workload component | composer/backend bridge | 跨 phase 调度结果 |
| phase `Timing` | composer/oracle | TileSight | 整个 kernel latency |
| `ProfileOutcome` | model backend | 用户 | CUPTI ground truth |

## 5. 组件职责、边界与接口

### 5.0 CLI Controller 与 Worker

职责：把 `FILE:FUNCTION` 和 JSON 参数转换为公开 `profile(...)` 调用；在短生命周期 worker 中隔离
TileLang/TVM FFI 状态；通过 versioned request、原子 `report.json` 和私有 `failure.json` 传递结果；
保证 human/JSON stdout、退出码和 bounded log 的稳定合同。

边界：CLI 不解析 TIR/CUDA、不构造 graph、不匹配 calibration，也不读取日志文本推断错误。worker 是
进程状态隔离而非权限沙箱。Python API 与 CLI 共用同一个 `AdapterProfileReport` schema；CLI 没有第二套
分析实现。

主要输入/输出：`CliProfileRequest/1.0 -> profile(...) -> AdapterProfileReport/0.3`。

### 5.1 用户入口：EntryLoader 与 PrimFuncResolver

职责：

- 在隔离 namespace 中加载用户文件；
- 绑定 compile/runtime 参数；
- 根据用户给出的函数名解析唯一入口；
- 保存文件、符号、参数和加载诊断。

边界：它不识别 GEMM/Attention，不解析 TIR，也不调用 TileSight。文件中存在多个 PrimFunc 时不
猜测，必须使用用户指定的函数名消除歧义。

主要输出：`ResolvedKernelEntry`。

### 5.2 TileLangCompiler

职责：

- 调用 TileLang 的正式 Python 编译入口；
- 尽可能收集 semantic TIR、generated CUDA、cubin 和 function attributes；
- 保存 TileLang/CUDA/toolchain 版本以及 artifact digest；
- 将缺少 GPU、binary 或 CUDA source 表达成 coverage/diagnostic。

边界：compiler 只产生编译产物，不把 CUDA pattern 解释成 workload，不构建 cost。

主要输出：`CompilationBundle`。

### 5.3 Frontend Fact Extractors

职责：分别从 semantic TIR、CUDA 和 binary/device metadata 提取事实：

- semantic op、shape、dtype、buffer 和 data dependency；
- phase、actor、periodic loop、carry、resource order 和 buffer lifetime；
- physical block、thread group、SS/RS、instruction fingerprint、register、SMEM；
- occupancy/residency 及其来源；
- semantic phase 到 physical instruction/thread group 的证据关联。

Raw syntax 差异属于这一层。TileLang lowering 或 CUDA 模板升级时，应增加或版本化 extractor，
而不是修改 workload component 去解析新字符串。

边界：extractor 可以记录未知节点及其拓扑关系，但不能因当前没有 calibration 就删除节点；也不
能把 microbenchmark cost 写入程序事实。

主要输出：`AnalysisPlanBundle`。

### 5.4 AnalysisPlanBundle：唯一事实源

概念结构：

```python
@dataclass(frozen=True)
class AnalysisPlanBundle:
    schema_version: str
    semantic: KernelPlan
    schedule: SchedulePlan | None
    physical: PhysicalLaunchFacts | None
    occupancy: OccupancyEstimate | None
    realized_schedule: RealizedScheduleFacts | None
    phase_bindings: tuple[PhasePhysicalBinding, ...]
    diagnostics: tuple[Diagnostic, ...]
    extensions: dict[str, Any]
    facts_digest: str = field(init=False)
```

其中：

- `KernelPlan`：semantic operations、buffers、shapes 和 dependencies；
- `SchedulePlan`：phases、actors、regions、carry、resource orders；
- `PhysicalLaunchFacts`：block、thread groups、instruction fingerprints、register、SMEM；
- `PhasePhysicalBinding`：semantic/schedule phase 与 physical entity 的关联证据；
- `OccupancyEstimate`：residency 以及 runtime query/static estimate 来源。

`PhasePhysicalBinding` 至少应表达：

```python
PhasePhysicalBinding(
    phase_id=...,
    physical_op_ids=(...),
    actor_domain=ActorDomain(
        execution_scope="warpgroup",   # warp / warpgroup / CTA / cluster
        actor_count=2,
        roles=("consumer_0", "consumer_1"),
        partition_kind="dual_consumer",
    ),
    evidence=(SourceRef(...), ...),     # TIR/CUDA/binary provenance
    confidence="exact",                # exact / partial / ambiguous
)
```

`SourceRef` 使用 artifact digest、symbol 和可序列化 span；不能把临时 TIR object identity 当作
长期 provenance。两个 phase 是否可复用同一 calibration 不写成 physical equivalence class，
而由 component 生成相同 `WorkloadExecutionKey` 表达；这样“物理相邻”和“定标等价”不会混淆。

一个删去非关键字段、但层次完整的 GEMM 实例是：

```python
AnalysisPlanBundle(
    schema_version="0.3",
    semantic=KernelPlan(
        kernel_id="matmul",
        operations=(MatmulOp(id="op_002", m=128, n=128, k=32, ...),),
        dependencies=(...),
        ...,
    ),
    schedule=SchedulePlan(
        work_grid=(132, 1, 1),
        periodic_loops=(PeriodicLoopPlan(
            id="ko",
            iterations=256,
            stages=3,
            actors=(producer, consumer),
            phases=(load_A, load_B, mma),
            carries=(accumulator_carry,),
            fixed_resource_orders=(tma_load_order, tensor_order),
            ...,
        ),),
        root_region=LoopRegionPlan(...),
        ...,
    ),
    physical=PhysicalLaunchFacts(
        physical_grid=(1, 132, 1),
        physical_block=(256, 1, 1),
        thread_groups=(producer_128t_24r, consumer_128t_240r),
        instruction_groups=(wgmma_ss_m64n128k16,),
        dynamic_smem_bytes=49152,
        ...,
    ),
    occupancy=OccupancyEstimate(resident_ctas_per_sm=1, ...),
    realized_schedule=RealizedScheduleFacts(resource_orders=(...), ...),
    phase_bindings=(
        PhasePhysicalBinding("load_A", ("thread_group:producer",), ...),
        PhasePhysicalBinding("load_B", ("thread_group:producer",), ...),
        PhasePhysicalBinding("mma", ("instruction:wgmma_ss:0",), ...),
    ),
)
```

构造后自动得到 `facts_digest`。另一次独立编译/抽取若产生完全相同的序列化事实，digest 必须
相同；shape、schedule、physical binding 或 occupancy 任一事实改变，digest 必须改变。Diagnostic
措辞不参与 digest，避免仅修改提示文字就破坏可重放身份。

### 5.5 AnalysisFactView：component 的稳定读取接口

Workload component 不直接依赖 `AnalysisPlanBundle` 的内部容器和 ID 编码，而只读取版本化的
只读 view：

```python
class AnalysisFactView(Protocol):
    schema_version: str
    facts_digest: str

    def phases(self, *, region=None, actor=None, resource=None): ...
    def operations(self, *, phase=None, opcode=None): ...
    def dependencies(self, *, src=None, dst=None, kind=None): ...
    def buffers(self, *, producer=None, consumer=None): ...
    def actors(self, *, role=None, scope=None): ...
    def physical_bindings(self, *, phase=None): ...
    def periodic_region(self, phase_id): ...
    def resource_sequence(self, *, actor=None, region=None): ...
    def provenance(self, fact_ref): ...
```

公共接口返回稳定的 value objects/fact references，不暴露 `_internal_buffer_map`、TVM node
pointer 或 CUDA parser 的私有对象。新增底层表示时可以改 view 的实现；改变公共查询语义时必须
升级 fact schema。

Cross-phase context 也从这里读取。例如“两条 TMA request 位于同一 periodic iteration、同一
producer actor 的 resource sequence”属于 graph facts，应进入 `BindingCandidate`；它不属于
描述空间 wave 的 `WaveExecutionContext`。

### 5.6 ExecutionDAGLowerer

职责：将统一事实转换为 TileSight 可消费的 operation、dependency、resource order、periodic
region、carry 和 boundary region。

边界：

- 不查询 calibration；
- 不按 kernel family 选择 parser；
- 不给 phase 填固定 ns；
- 不通过删边来模拟 overlap。

主要输出：`ExecutionDAGPlan`，并保留 `phase_id -> DAG node` 映射和 facts digest。

### 5.7 WorkloadModelComponent

一个 component 管理一个版本化 workload schema 的四项强相关逻辑：

1. 从 `AnalysisFactView` 识别候选 workload；
2. 从候选事实构造稳定 calibration key；
3. 解码该 schema 的 calibration observation；
4. 在当前适用条件下产生局部 cost proposal/evidence。

```python
class WorkloadModelComponent(Protocol):
    component_id: str
    schema_version: str

    def find_candidates(
        self, facts: AnalysisFactView
    ) -> tuple[BindingCandidate, ...]: ...

    def build_key(
        self, candidate: BindingCandidate
    ) -> WorkloadExecutionKey: ...

    def decode_calibration(
        self, entry: CalibrationEntry
    ) -> CalibrationObservation: ...

    def resolve(
        self,
        candidate: BindingCandidate,
        observation: CalibrationObservation,
        wave: WaveExecutionContext,
    ) -> CostProposal: ...
```

`BindingCandidate` 可以引用一个或多个既有 phase。例如 TMA aggregate candidate 可以引用
`load_A + load_B`；这是一条 calibration binding 候选，不会向程序图伪造一个新 phase。

Component 不拥有：

- raw TIR/CUDA parsing；
- whole-kernel family classification；
- pack discovery policy；
- 单 phase evidence 的全局冲突政策；
- 跨 phase overlap 和 II scheduling。

首批 schema 包括 `wgmma_dependency_chain/v1`、`tma_periodic_resource_bundle/v1` 和
`resource_capacity/v1`。之后可以独立加入 `online_softmax_chain/v1`、TCGEN05 或 MFMA，而不
修改现有组件。

### 5.8 WorkloadModelCatalog 与 Registry

Catalog 是构建期可变对象，registry 是一次 profile 使用的不可变 snapshot：

```python
catalog = WorkloadModelCatalog()
catalog.register(ComponentRegistration(...))
catalog.index_entry_points()
registry = catalog.freeze(target=TargetCapabilities(...))
```

支持三种扩展方式：

- `catalog.register(...)`：测试、嵌入或用户显式注入；
- entry point `tilesight_for_tilelang.workload_models`：第三方 package；
- `profile(..., workload_registry=...)`：高级调用覆盖。

Entry point 首先只索引 distribution metadata，真正 resolve 某个 schema 时才 import factory。
注册项保存 schema、implementation、fact/calibration/evidence schema、target capability、package
版本和显式 priority。

确定性解析顺序是：

1. 用户显式选择的 `implementation_id`；
2. hard capabilities 全部兼容；
3. capability specificity 更高者；
4. registration 中显式、稳定的整数 `priority` 更高者；
5. 仍并列则报告 `AmbiguousComponentError`。

所有实现的默认 priority 均为 `0`。不根据“内置/第三方”来源设置不同隐式默认值，否则 package
来源会成为隐藏语义；需要覆盖时由用户显式选择或由 registration 明确声明。禁止 import-order、
last-registration-wins 和用实现 ID 字典序静默打破平局。

Snapshot 保存 registration metadata digest，使一次分析可重现，也避免并发任务被随后发生的
动态注册污染。

### 5.9 Workload key、measurement applicability 与 wave context

三者必须分开：

```text
WorkloadExecutionKey
  被测 workload/实现的身份；决定“测的是不是同一件事”

CalibrationApplicability
  observation 成立的设备和测量条件；决定“这条测量能不能用”

WaveExecutionContext
  当前模型正在求解的空间 wave；决定“此刻应用哪条证据或 fallback”
```

`WorkloadExecutionKey` 可以包含 instruction shape/count、dtype、operand mode、dependency
pattern 和 execution scope，但不包含 kernel 名、phase ID、文件路径或总 grid CTA 数。

例如 GEMM、Attention QK 或其他 graph 中的同一条依赖 WGMMA workload 都生成：

```python
WorkloadExecutionKey(
    schema_version="1",
    subject_kind="wgmma_dependency_chain",
    workload={
        "instruction_shape": (64, 128, 16),
        "instructions_per_iteration": 4,
        "input_dtype": "float16",
        "accumulator_dtype": "float32",
        "dependency_pattern": "accumulator_carried",
        "wait_group": 0,
    },
    implementation={
        "operand_mode": "shared_shared",
        "execution_scope": "warpgroup",
        "consumer_warpgroups_per_cta": 1,
    },
)
```

明确不进入 key 的字段包括 `kernel_id="attention"`、`phase_id="qk"`、源文件路径、K-loop
总迭代数和 `grid_ctas=132`。这些字段分别属于程序身份、graph topology 或 wave context。
如果 SS 变成 RS、指令条数或依赖模式改变，则 workload identity 确实改变，必须产生不同 key。

`CalibrationApplicability` 不使用含糊的 `operating_point` 字符串，而使用结构化字段：

```python
CalibrationApplicability(
    target_arch="sm_90a",
    sm_clock_mhz=1500,
    sm_clock_tolerance_mhz=0,
    memory_clock_mhz=...,
    clock_lock_state="locked",
    power_limit_w=...,
    residency=...,
    wave_kind="full",
    active_ctas=132,
)
```

CUDA、TileLang、adapter 和 component 版本属于独立 `CompatibilityConstraints`；温度、driver、
设备 UUID 等完整环境保存在 measurement provenance。只有 manifest 明确声明某字段参与 validity
判断时才把它作为 applicability gate，避免把“记录环境”与“已证明影响可迁移性”混为一谈。

`WaveExecutionContext` 保存当前 wave index、active CTAs/SMs、residency、full/tail kind 等空间
上下文，不重复保存 graph 邻域。Full wave 可以 exact match；tail/underfilled wave 没有 manifest
transfer rule 时默认退回 capacity evidence，不对实测值做隐式线性缩放。

### 5.10 Calibration Pack 与 Registry

Calibration pack 是可复用的设备/workload 定标资产，不是每次分析 kernel 时运行的自测。它由
三部分组成：

```text
raw payload
  CUPTI 数据、workload 参数、设备状态、toolchain、重复样本

manifest entry
  component schema + workload key + applicability + observation schema

provenance
  payload digest + benchmark source/version + measurement environment
```

Pack entry 可以声明 aggregate-to-phase projection 或经过验证的 transfer rule；component 只执行
manifest 已声明的规则，不能从一个 full-wave 数字自行猜 tail 行为。

Pack 采用不可变版本：H200 v2 不就地改写 v1 payload/digest，并显式声明：

```python
replaces="h200-sm90a-1500mhz-v1"
compatibility=CompatibilityConstraints(...)
```

高层 `gpu="h200"` 选择最新 compatible pack；显式 pack ID 始终可重放旧结果。

### 5.11 CostEvidence、CostComposer 与 Oracle

Component 输出的是局部且带来源的 evidence，例如：

```text
WGMMA chain measurement  -> completion_latency = 206.592 ns
tensor capacity          -> tensor service      = 185.955 ns
TMA aggregate            -> tma service         = 381.954 ns
```

`CostProposal` 包含一组 `CostEvidence`、consumed fact refs、calibration entry、applicability
match、projection 和 diagnostics。Evidence 至少标明：

- 目标 phase/component；
- timing field 或 resource kind；
- value/unit；
- measured、projected、capacity 或 user override 来源；
- key/applicability/payload digest；
- uncertainty（若 manifest 提供）。

`CostComposer` 是 `ContextualCompositeCostOracle` 内部的纯函数政策层，只把同一 phase 的局部
evidence 组装为合法 `Timing`：

```text
user override
  > exact measured evidence
  > manifest-declared projection/transfer
  > measured resource capacity
  > TileSight architecture capacity fallback
```

同优先级冲突必须报告，不取平均、最快或最慢。Composer 不计算 TMA/WGMMA overlap，不搜索
resource order，也不计算 II；这些属于 model backend。

这种拆分允许一个 phase 同时使用不同来源：WGMMA completion latency 来自 dependency-chain
microbenchmark，tensor service 来自整机 capacity；报告仍能分别追溯二者，而无需伪造一条
“完整 phase 定标”。

### 5.12 ModelBackendBridge

Backend bridge 把 `ExecutionDAGPlan + ResolvedPhaseTiming` 转成具体求解器接口：

```python
backend = ModelBackendRegistry(...).resolve("tilesight")
outcome = backend.evaluate(
    graph=execution_dag,
    timings=resolved_phase_timings,
    evidence_extensions=(),
    spatial_context=...,
)
```

TileSight bridge 负责构建/调用 PeriodicDAG、RegionIR、CostOracle 和 grid model，并将 TileSight
结果转为统一 `ProfileOutcome`。若以后加入其他 scheduler，只注册
`tilesight_for_tilelang.model_backends` 下的新 bridge；workload recognition、calibration key 和
pack 不随之重写。

Backend 必须声明支持的 graph/timing schema。标准 cost 先由 composer 归一成
`ResolvedPhaseTiming`；只有标准 `Timing` 无法表达的新模型信息才进入版本化
`evidence_extensions`。Backend 必须逐项声明扩展 schema capability，遇到不支持的扩展时返回
capability gap，不能丢弃证据后继续给出貌似完整的结果。

### 5.13 ProfileOutcome 与审计产物

用户看到的不只是一个 latency：

```text
ProfileOutcome
  estimate_scope
  latency / II / body / launch
  completeness
  fidelity
  coverage
  diagnostics
  provenance roots
```

`completeness` 表示是否所有必要 phase 都有 cost；`fidelity` 表示 cost 是 measured、mixed、
capacity-bound 还是 incomplete。`complete + capacity_bound` 是合法组合，但不能冒充 measured。

内部审计链至少包含：

```text
AnalysisPlanBundle
ComponentAnalysisRecord
CostBindingPlan
CalibrationMatchReport
CostCompositionReport
ResolvedPhaseTimingReport
BackendScheduleReport
WaveResolutionReport
```

任何最终数字都应能沿下面路径反查：

```text
TileSight result
  -> phase Timing
  -> CostEvidence
  -> component implementation/snapshot
  -> calibration entry
  -> raw CUPTI payload digest
```

## 6. GEMM 示例：两条分支如何汇合

以 Hopper GEMM 的一个 K-tile iteration 为例，统一事实中存在：

```text
load_A ----\
            +--> WGMMA --> accumulator carry
load_B ----/
```

并记录 producer/consumer actor、TMA resource sequence、WGMMA SS/RS fingerprint 和 periodic
region。

DAG 分支：

1. `load_A`、`load_B` 和 `WGMMA` lower 为 phase nodes；
2. data/carry dependencies 和 resource order lower 为 edges/constraints；
3. 不写入任何定标 ns。

Cost 分支：

1. TMA component 发现同一 producer/iteration 的双 request aggregate；
2. WGMMA component 发现 accumulator-carried instruction chain；
3. 两者构造 workload key 并 exact-match H200 pack；
4. resource-capacity component 为 WGMMA phase 提供 tensor service；
5. composer 形成每个 phase 的 `Timing`。

TileSight 最后根据 DAG 和 Timing 判断哪些执行可 overlap，并求 steady II。已验证 gate 是：模型
`381.954 ns/K-tile`，锁频 H200 CUPTI slope `387.409 ns/K-tile`，误差 `1.41%`。这个 gate 验证
的是完整接口链，不意味着所有边界成本、tail wave 和其他 workload 已自动解决。

## 7. Microbenchmark 为什么可维护

### 7.1 定标粒度跟随 workload schema

Microbenchmark 不强制“一条指令一个数字”，也不测完整 kernel 固定 latency。粒度由真实可迁移
机制决定：

- WGMMA dependency chain：测依赖 latency；
- TMA streaming bundle：测同一 pipeline 中 request aggregate service；
- tensor/CUDA/SFU capacity：测资源 service；
- online-softmax chain：可按 dependency/vectorization/actor-domain 定义 workload。

这与 TileSight 需要的 `Timing` 粒度相容，也避免把某个 kernel 的 phase 固定 ns 当作通用知识。

### 7.2 benchmark、解释器和模型各自版本化

```text
benchmark source/version
        -> immutable raw payload
        -> manifest/schema
        -> WorkloadModelComponent decoder
        -> CostEvidence
        -> backend
```

测量 harness 改变不会静默覆盖旧 payload；component schema 改变不要求重跑无关 benchmark；
TileSight API 改变只更新 backend bridge。每层都有独立版本和 compatibility gate。

### 7.3 新增定标的标准步骤

1. 明确要解释的 workload schema 和影响 identity 的字段；
2. 设计 CUPTI benchmark，保存 raw samples 与设备/时钟 provenance；
3. 注册 component 或为已有 component 增加兼容 calibration schema；
4. 新建不可变 pack version；
5. 用正例验证 exact match，用反例验证 required field 变化后不会误命中；
6. 用 end-to-end kernel 验证迁移性，但不把完整 kernel latency写回 calibration；
7. 发布 component/pack/backend snapshot digest。

每项新定标进入默认 pack 前至少通过以下验收：

- **Schema 正例：** component 从统一 facts 找到预期 candidate，构造的 key 与 manifest 完全一致；
- **Identity 反例：** 逐一改变 dtype、instruction shape/count、SS/RS、dependency pattern、actor
  domain 等 required field，验证不会误报 exact；
- **名称不变量：** 改 kernel、phase、semantic op ID 或文件路径不改变 workload key；
- **Applicability 反例：** 改 architecture、锁频点、residency、full/tail wave 或 compatibility
  version，验证 observation 被拒绝或诚实降级；
- **Aggregate 约束：** 多 phase measurement 必须由 manifest 声明显式 projection，比例数量、归一性
  和目标 phase 都接受测试；
- **Provenance：** entry、manifest、payload、benchmark source 和 CUPTI timing source 的 digest/版本
  均能从最终 evidence 反查；
- **Composition：** latency 与各 resource service 独立组合，同优先级冲突不取平均，缺失 evidence
  在 strict/fallback 策略下行为明确；
- **端到端迁移：** 至少一个未用于拟合完整 kernel latency 的 case 通过 CUPTI gate；测得的完整
  kernel latency只作为验收结果，不写回 calibration payload。

因此 benchmark 表可以随 Elementwise、Reduction、Attention 等测例逐步扩充；新增一类 cost 不会
迫使重测已经稳定的 WGMMA/TMA 数据。

## 8. 解耦和扩展的实际收益

### 8.1 TileLang 升级的影响被限制在 frontend

如果 TileLang 改变 TIR op 参数、lowering 模板、warp-specialization CUDA 结构或 binary metadata：

- 更新对应 extractor/pattern version；
- 仍输出相同语义的 `AnalysisPlanBundle` 时，下游无需改变；
- 事实 schema 必须改变时，用显式 schema migration，而不是让 component 猜版本。

Workload component 不导入 TileLang，也不解析 CUDA 文本，因此 TileLang 升级不会扩散到每套
cost model。

### 8.2 TileSight 升级的影响被限制在 backend bridge

如果 TileSight 修改 DAG node、`Timing`、RegionIR 或 solver API：

- 更新 TileSight backend bridge；
- 统一事实、workload recognition、calibration pack 和 evidence provenance 保持不变；
- 旧/new backend 可以针对同一 graph/evidence 做对照。

### 8.3 不同 cost 信息可以独立扩展

Latency、tensor service、TMA service、SFU service、capacity fallback 和未来的 contention model
不必来自同一个巨型 oracle。新增 evidence producer 时：

- 不修改 TileLang parser；
- 不修改已有 workload key；
- 不要求 component 伪造完整 phase cost；
- composer 用显式优先级和冲突规则组合；
- backend 明确声明是否能消费该 evidence schema。

### 8.4 统一事实消除两套解释漂移

过去最危险的设计是 DAG parser 和 cost parser 分别识别一次 kernel。softcap、新 tile-op 或
lowering 变化可能只更新其中一边，产生“拓扑看到了新 op，cost 仍按旧 Attention 模板”的静默
错误。现在两边引用同一 phase、edge、actor、physical binding 和 facts digest；未知信息保留并
报告 coverage，不能被另一条路径悄悄补成默认值。

### 8.5 审计与故障定位更直接

误差出现时可以沿层次定位：

```text
事实错了？       -> extractor / PhasePhysicalBinding
workload 认错了？ -> ComponentAnalysisRecord
定标不适用？     -> key/applicability match
cost 冲突？       -> CostCompositionReport
overlap 错了？    -> backend schedule report
grid 错了？       -> WaveResolutionReport
```

不再需要通过修改一个最终系数同时掩盖多个层次的问题。

## 9. 扩展场景应改哪里

| 需求 | 新增/修改的位置 | 不应修改的位置 |
| --- | --- | --- |
| TileLang 新 TIR/CUDA 写法 | frontend extractor | workload component 的 raw parser |
| 新 WGMMA/TCGEN05/MFMA workload | component + calibration pack | whole-kernel family router |
| 新 GPU/锁频点 | applicability + pack + target capability | kernel 名称规则 |
| 新 cost evidence | component/capacity provider + evidence schema | DAG topology |
| 新求解器 | model backend bridge | workload recognition/key |
| 新 projection/transfer | versioned manifest rule | composer 中的隐式经验公式 |
| 新 tail-wave 实测 | applicability + pack entry | full-wave payload |

## 10. 失败、降级与禁止行为

系统应显式失败或降级，而不是猜：

- 多个入口匹配：要求用户指定函数；
- physical binding 不唯一：保留 candidates，标记 ambiguous；
- required fact 未知：component 不生成 exact key；
- component 并列：报 ambiguity；
- calibration applicability 不匹配：missing 或按用户政策使用 capacity；
- tail 无 transfer rule：fallback，不缩放 full-wave observation；
- backend 不支持 evidence：capability gap；
- 部分 phase 无 cost：`partial/incomplete`，不跳过 phase 后报告 complete。

禁止：

- 根据函数名、文件名或 `gemm=True` 决定主分析路径；
- component 重新解析 raw TIR/CUDA；
- 用 calibration availability 决定图中是否存在某个 op；
- composer 计算跨 phase overlap；
- import-order/last-registration-wins；
- 把 capacity bound 标为 measured；
- 修改旧 pack payload 而保留原 pack ID/digest。

## 11. 人工审阅清单

每次改变组件或接口时，至少回答：

1. 这项信息是编译事实、派生 workload、measurement、evidence 还是模型推断？
2. DAG 和 cost 是否仍消费相同 facts digest？
3. 是否有人在 `AnalysisFactView` 之外依赖 bundle 私有表示？
4. `PhasePhysicalBinding` 是否保留 actor domain 和可序列化 source provenance？
5. Workload key 是否混入了文件名、phase ID、整个 grid 或测量环境？
6. Applicability 是否明确 clock、residency、wave 和 compatibility，而不是含糊字符串？
7. 新 component 的选择是否确定性；并列实现是否会明确报错？
8. Aggregate/projection/transfer 是否由 manifest 显式声明？
9. Composer 是否只组装单 phase，跨 phase overlap 是否仍由 backend 求解？
10. 新 evidence/backend 不支持时，coverage 和 fidelity 是否诚实降级？
11. 最终数字能否反查到 component snapshot、pack entry 和 raw payload digest？
12. 变更是否要求无关 microbenchmark 重跑；如果要求，耦合是否真的必要？

## 12. 文档维护规则

- 本文维护稳定架构、职责和接口，不记录周计划、完成百分比或临时实验命令；
- 实施阶段和验收结果维护在实施计划/交付审计文档；
- 测量方法和数据维护在 microbenchmark/validation 文档与 calibration pack；
- 任何跨层职责变化、公共接口变化或 provenance 断链都必须同步更新本文；
- 仅实现细节重构且不改变上述合同，无需改写本文；
- 每个已实现阶段都应链接具体 schema、测试与可复核 artifact；设计状态改变时同步更新本文页首。

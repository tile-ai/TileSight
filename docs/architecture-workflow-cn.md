# 架构与扩展指南

本文是 `tilesight-for-tilelang` 的当前架构说明。它回答四个问题：事实从哪里来、graph 如何形成、cost
如何绑定、TileSight 如何消费。用户命令和报告字段见[用户指南](cli-user-guide-cn.md)，microbenchmark
与 calibration pack 见[Calibration 指南](calibration-guide-cn.md)。

当前生产 profiling 主路径仍以本文为准。vNext 的 SemanticProgramTree、PhysicalExecutionOverlay 与
ResolvedScheduleGraph 已完成 Phase 0–3，但尚未在 Phase 4–6 中取代 legacy cost/backend/public orchestration；
已实现边界与后续迁移条件见
[`architecture-vnext-fact-region-redesign-cn.md`](architecture-vnext-fact-region-redesign-cn.md)。在迁移闭环前，
不能把内部 vNext gate 误读为本文章节 5–11 已经全部换用新类型。

## 1. 系统边界

adapter 的输入不是 kernel family 标签，也不是手写 TileSight phase。公共入口只接受用户明确点名的
TileLang 文件、factory 和 specialization：

```text
FILE:FUNCTION + factory_args + specialization
```

adapter 负责把 TileLang/TVM/编译产物中的事实转为 TileSight-independent plan，再由 backend bridge
调用 TileSight：

```text
User entry
  -> semantic extraction
  -> schedule graph construction
  -> physical enrichment
  -> workload recognition and cost composition
  -> TileSight lowering/search
  -> AdapterProfileReport
```

不属于 adapter 的职责：

- 不通过文件名或 op 组合把 whole kernel 分类成 GEMM/Attention；
- 不从完整 kernel 实测 latency 反推 primitive cost；
- 不把 TileSight model-best 自动声明为当前实现的 realized order；
- 不在未知操作处填零成本；
- 不复制 TileSight scheduler 或 TileLang compiler。

## 2. 六条架构原则

### 2.1 先记录事实，再选择模型

semantic operation、dependency、physical thread group 和 calibration evidence 都先进入可序列化结构。模型
后端只消费这些事实，不参与 TileLang 解析。

### 2.2 Semantic 与 physical 分层

`threads=128` 是 TileLang semantic launch intent；lowering 后的 `__launch_bounds__(256, 1)`、producer/
consumer warpgroup 和 `setmaxnreg` 是 physical facts。后者不能覆盖前者，两者必须同时保留。

### 2.3 未知结构不能消失

TIR census 遍历完整树。已注册结构 decode 为 typed operation；未知 executable call 变为 `OpaqueOp`，
保留 source path、buffer reference 和 side-effect 摘要。graph 在 opaque 节点两侧加入保守 barrier。

### 2.4 Graph 描述程序，component 描述 cost

graph 只表达 phase、actor、dependency、buffer lifetime、carry 和 resource-order fact。GEMM、TMA、softmax
等 workload component 负责识别局部候选并生成 cost evidence，不能偷偷改 dependency。

### 2.5 同一套事实驱动识别和 cost

`WorkloadModelComponent.find_candidates` 与 `build_key` 都读取同一个 `AnalysisFactView`。不允许先用一套
规则抽取“subject”，再用另一套事实解释它的 cost。

### 2.6 所有降级都可观察

unknown、partial physical extraction、calibration miss、capacity fallback 和 unconstrained order 都必须
进入 coverage/diagnostic。`complete` 与 cost fidelity 分开呈现。

## 3. 端到端组件图

```text
CLI Controller
  │ request.json / report.json
  ▼
Short-lived Worker
  │ calls exactly one public API
  ▼
profile(file, function, ...)
  │
  ├─ EntryLoader / PrimFuncResolver
  ├─ Semantic Census + Decoder Registry
  ├─ Primitive Graph Builder
  ├─ TileLang Compiler
  ├─ Physical Extractor + Device Query
  ├─ AnalysisPlanBundle
  ├─ AnalysisFactView
  ├─ WorkloadModelRegistry
  ├─ CalibrationRegistry
  ├─ CostComposer / Contextual Oracle
  ├─ ModelBackendRegistry
  └─ TileSight new-API bridge
        ▼
  AdapterProfileReport
```

生产模块对应关系：

| 职责 | 主要模块 |
|---|---|
| 文件入口与 PrimFunc 选择 | `entry.py` |
| semantic census/decoder | `census.py`、`tilelang_decoder.py`、`decoder_registry.py` |
| primitive graph | `primitive_graph.py` |
| 编译与 cache | `compiler.py` |
| physical facts | `physical_extractor.py`、`physical_binding.py`、`device.py` |
| 统一数据类型 | `models.py` |
| facts read model | `facts.py` |
| workload components | `workload_models/` |
| calibration packs | `calibration_registry.py`、`calibration.py` |
| cost composition | `workload_models/composition.py`、`costs.py` |
| backend registry | `model_backends.py` |
| TileSight lowering | `tilesight_new_api_bridge.py`、`outcome.py` |
| 公共入口与 stage orchestration | `api.py` |
| CLI isolation | `cli.py`、`cli_worker.py`、`cli_contracts.py` |

## 4. 公共调用层次

包根目录是稳定 facade，不是内部符号汇总文件。其 `__all__` 只包含：

```text
profile, profile_tilelang_kernel, profile_primfunc
KernelEntry, AdapterProfileReport, ProfileOutcome, Diagnostic
```

这条边界让用户入口不随 decoder、calibration 或 TileSight backend 的增加而变化。CLI 只是文件级
`profile(...)` 的隔离进程入口，不拥有另一套分析逻辑。

### 4.1 文件级主入口

```python
profile(
    file=...,
    function=...,
    factory_args=...,
    specialization=...,
    prim_func=...,
    gpu=...,
)
```

它拥有 entry identity、内部编译、GPU profile、calibration selection 和最终 provenance。

### 4.2 已有 TileLang kernel

```python
profile_tilelang_kernel(kernel, gpu=..., specialization=...)
```

用于调用方已经构造 kernel object 的库内集成。

### 4.3 已有 PrimFunc

```python
profile_primfunc(prim_func, ...)
```

这是 extractor/backend 开发入口。调用方必须显式提供缺失的 compilation、physical 或 cost context；普通
用户不应从 CUDA 文本手工拼装这些参数。

### 4.4 扩展接口与兼容边界

扩展代码从职责对应的命名模块导入，而不经过包根目录：

| 扩展职责 | 模块 |
|---|---|
| semantic analysis orchestration | `tilesight_for_tilelang.api` |
| primitive graph 构建 | `tilesight_for_tilelang.primitive_graph` |
| 统一 facts 只读视图 | `tilesight_for_tilelang.facts` |
| workload component | `tilesight_for_tilelang.workload_models` |
| cost contracts/oracles | `tilesight_for_tilelang.costs` |
| calibration 数据类型与绑定 | `tilesight_for_tilelang.calibration` |
| calibration pack registry | `tilesight_for_tilelang.calibration_registry` |
| model backend registry | `tilesight_for_tilelang.model_backends` |

“稳定 facade”与“可扩展模块”不是两套执行路径。三类入口最终仍进入 `api.py` 的同一 stage orchestration；
命名模块只是明确依赖边界。`0.2.x` 以前的低层顶层导出通过惰性兼容别名继续工作并发出
`DeprecationWarning`，到 `0.3.0` 只移除这些别名，不删除对应命名模块能力。

## 5. 数据模型

### 5.1 `KernelPlan`：semantic truth

`KernelPlan` 只保存从 semantic TIR 得到或直接 decode 的事实：

```text
kernel identity
launch intent
loops and annotations
buffers and scopes
typed operations
opaque operations
semantic dependencies
source/provenance
```

operation ID 是稳定结构身份，不使用展示名称充当拓扑 key。elementwise op 保存 expression tree，使
`divide -> tanh -> multiply` 等局部变化自然出现在 graph 中，而不是破坏 whole-kernel classifier。

### 5.2 `SchedulePlan`：TileSight-independent temporal graph

`SchedulePlan` 描述执行时间结构：

```text
work grid
actors and execution domains
phases and WorkPlan
event dependencies
pipeline buffers
state carries
fixed/partial/free resource orders
finite/periodic RegionTree
coverage
```

`WorkPlan` 描述架构无关工作量和 engine hint，不包含测量得到的 ns。source program order 和 hardware
resource order 分开：actor sequence 不会自动变成固定 tensor/TMA arbitration order。

### 5.3 `PhysicalLaunchFacts`

只保存 lowering/编译后才能确认的事实：

```text
physical grid/block
thread groups and roles
register allocation
instruction-family fingerprint
static/dynamic shared memory
cluster
source evidence
```

`PhysicalInstructionGroupPlan` 是编译产物 fingerprint，不是额外 graph phase。semantic matmul phase 通过
`PhasePhysicalBinding` 关联到 SS/RS WGMMA 等 physical operation。

### 5.4 `OccupancyEstimate` 与 `RealizedScheduleFacts`

occupancy 可以来自 compiled-function query 或 physical resource limit；source 必须记录。realized schedule
只保存确实从编译产物恢复的 resource order 和 synchronization，不用 TileSight 搜索结果反填。

### 5.5 `AnalysisPlanBundle`

```python
AnalysisPlanBundle(
    semantic=KernelPlan,
    schedule=SchedulePlan,
    physical=PhysicalLaunchFacts | None,
    occupancy=OccupancyEstimate | None,
    realized_schedule=RealizedScheduleFacts | None,
    phase_bindings=(...),
)
```

这是 frontend 与 component/backend 的唯一事实边界。`facts_digest` 覆盖事实，不覆盖 diagnostic 文案，
因此修复提示文字不会改变模型输入身份。

## 6. Semantic extraction

### 6.1 为什么解析 TIR

Python DSL 包含控制流、helper 和元编程；编译后的 CUDA 又丢失高层 buffer/loop 语义。semantic TIR 位于
两者之间：树结构完备，节点类型稳定，buffer/loop/call 都可访问，且仍保留 TileLang tile-op。

入口通过 `kernel.get_tir(**specialization)` 获得 concrete PrimFunc。adapter 不逐行解析打印文本，而是
访问 TIR node、attrs 和 registered op identity。

### 6.2 Census 与 decode 分开

第一遍 census 记录所有 executable structure；第二遍 registry decoder 将已知结构转为 typed operation。
这样新增 decoder 不会改变“树中究竟出现过什么”的事实。

```text
complete TIR tree
  -> census entries
  -> known decoder: CopyOp / FillOp / MatmulOp / ReductionOp / ElementwiseOp
  -> unknown decoder: OpaqueOp
```

decoder 输出至少包含 stable ID、source path、loop ancestry、buffer reads/writes 和 operation attributes。

### 6.3 Elementwise 不做 composite classification

`BufferStore` 的 value expression 被递归保留为 scalar/SFU expression tree。softcap 只是 graph 中新增
divide/tanh/multiply，不需要先识别“这是某种 Attention”。

## 7. Primitive graph construction

每种 typed operation 通过 provider 产生 `PrimitivePhaseSpec`。graph builder 统一完成：

- phase 和 actor 创建；
- buffer version/alias 处理；
- RAW、WAR、WAW dependency；
- opaque barrier；
- pipeline buffer acquire/release；
- loop-carried state；
- finite/periodic region。

### 7.1 Region selection

v1 自动规则只处理无歧义情况：

- 恰好一个带 `num_stages` 的有效软件流水 loop → periodic region；
- 没有软件流水且有唯一 `blockIdx.x` container → finite CTA body；
- 多个候选 pipeline → 返回需要显式 `PrimitiveGraphOptions` 的错误，不猜测主循环。

### 7.2 Dependency 的保守边界

当前主要使用 buffer ID/alias 做 RAW/WAR/WAW。尚未证明 region 不重叠时不会删除 dependency。更精细的
slice/region analysis 可以增强 graph，但不能破坏 unknown preservation。

## 8. Physical extraction

semantic TIR 之后，adapter 调用 TileLang 编译并保存 generated source、binary hash、function attributes
和工具链 provenance。物理 extractor 使用版本化结构 pattern，例如：

```text
__launch_bounds__(256, 1)       -> physical block
threadIdx.x partition           -> producer/consumer thread groups
warpgroup_reg_dealloc<24>       -> producer register policy
warpgroup_reg_alloc<240>        -> consumer register policy
WGMMA operand form              -> shared_shared / register_shared fingerprint
```

它不是通用 CUDA parser。只识别一部分时保留已知事实并返回 partial diagnostic，不把 semantic thread 数
当成 physical block fallback。

边界归属：

| 信息 | 权威来源 |
|---|---|
| shape、dtype、tile-op、logical loop/stage | semantic TIR |
| physical block、warp specialization、setmaxnreg、instruction mode | generated CUDA/binary |
| SM count、device identity、compiled occupancy | runtime query |
| phase latency/resource service | calibration/capacity evidence |
| legal order、II、grid composition | TileSight model |

## 9. Workload component 与 calibration

### 9.1 `AnalysisFactView`

component 不依赖 TileLang/TVM runtime object，只通过 stable read model 查询 bundle。它可以读取 semantic
work、schedule phase、physical binding、GPU capability 和 facts digest。

### 9.2 `WorkloadModelComponent`

扩展合同：

```python
class WorkloadModelComponent(Protocol):
    component_id: str
    schema_version: str

    def find_candidates(self, facts): ...
    def build_key(self, candidate): ...
    def decode_calibration(self, entry): ...
    def resolve(self, candidate, observation, wave): ...
```

四步因果顺序是：

```text
facts
  -> candidate
  -> workload execution key
  -> matching calibration observation
  -> wave-context cost proposal
```

一个 component 可以覆盖一个 phase，也可以覆盖 calibration 明确定义的 aggregate workload；不能为了
复用一条测量任意把多个 phase 拼成 subject。

### 9.3 Registry

`WorkloadModelRegistry` 以 schema/implementation/priority 注册 component，并支持 entry point 扩展。
新增后端或 workload 不修改中央 family switch。

### 9.4 Calibration matching

匹配同时检查：

```text
component schema
workload key
target arch
GPU/clock state
resident CTA and wave context
TileLang/CUDA/component compatibility
payload digest
```

没有 exact match 时，strict 保持 unresolved；capacity 模式可以调用显式 fallback component。

## 10. Cost composition

component 产生 `CostEvidence`，而不是直接写 TileSight `PhaseCost`。evidence 说明：

```text
target phase IDs
completion latency
resource service / offset
source kind and priority
workload/calibration/payload digest
```

`CostComposer` 按 timing component/resource 和优先级确定性选择 evidence：

```text
user override > measured > projected > capacity > fallback
```

同优先级冲突不会平均，phase 变为 unresolved 并生成 diagnostic。选中的 completion latency 与各资源
service/offset 组合成 `PhaseCost`；这一层存在的意义是让 latency、tensor service、TMA service 等证据
可以独立扩展，同时避免 component 直接耦合 TileSight 内部类型。

`ContextualCompositeCostOracle` 在 TileSight 提供 full/tail wave context 后完成最终 binding，因此 public
cost coverage 必须来自 model 后的 audit sink，而不是模型运行前的候选数量。

## 11. TileSight backend

`ModelBackendRegistry` 把 graph/cost 与具体 solver 解耦。内置 backend：

```text
backend_id       tilesight
graph_schema     analysis-plan-bundle/0.3
timing_schema    phase-cost/v1
implementation  builtin.tilesight_new_api/v1
```

bridge 的职责：

1. 将 `SchedulePlan` lower 为 TileSight phase、actor、dependency、buffer、carry 和 region；
2. 在每个 execution context 请求 phase cost；
3. 运行 PeriodicDAG/RegionIR 与 grid composition；
4. 将 order、II、witness、lower bound 和 estimate 转回 adapter-owned result；
5. 保存 plan ID ↔ TileSight object 的映射和 backend provenance。

bridge 不重新识别 TileLang operation，也不改变 frontend dependency。

### 11.1 受支持的上游基线

内置 backend 当前验证的正式上游是
[`tile-ai/TileSight@c8be8db`](https://github.com/tile-ai/TileSight/commit/c8be8db3e0230cb739effeae01fc65a5fd981561)。
adapter 不在运行时代码中硬编码仓库地址或 commit，也不因一次上游迁址改变
`implementation_id`；兼容性由 graph/timing schema、导入符号和 backend contract tests 定义。

此前开发使用的 `Hamerlate/TileSight@48e4158` 与该正式 snapshot 没有共同 Git ancestor，但迁移审计确认
其整个 `tilesight/` tree、全部 Python 源码和 packaging metadata 逐文件一致。两者的 commit hash 不能
互换用于 provenance；新的安装与验证使用正式 commit，旧实验继续记录实际使用的旧 commit。

## 12. 结果语义

`ProfileOutcome` 区分：

```text
model_feasible_order_envelope
fixed_schedule_estimate
structure_only
```

estimate 还带 scope 和 order policy：

```text
scope: kernel_body | kernel_total | ...
order: model_best | model_worst | fixed | realized
```

`physical_attainability_validated` 只有获得 realized schedule 证据时才可为 true。模型搜索出的合法 order
不会自动写入 `RealizedScheduleFacts`。

## 13. Status、diagnostic 与失败传播

每个 stage 独立记录：

```text
requested
status: complete | partial | skipped | failed
coverage
diagnostics
duration
artifact hashes
```

`overall_status` 从 stages 重算。已经验证的 semantic/physical facts 不因后续 device/calibration/model
失败而丢失。

错误由 adapter-owned code 和开放 boundary 表达，例如：

```text
USER_INPUT_INVALID @adapter.profile.request
EXTERNAL_COMPONENT_FAILED @tilelang.compile
DEVICE_QUERY_FAILED @cuda.device_query
ARTIFACT_INVALID @adapter.cost_resolve
```

第三方 exception message 只作为 evidence，不控制 category/status。

## 14. CLI/worker 边界

controller 只负责参数、临时文件、worker 生命周期、report validation、renderer 和退出码。它不导入
TileLang、TileSight、compiler、graph 或 calibration 模块。

```text
controller -> request.json -> worker
controller <- report.json  <- worker
controller <- failure.json <- worker  # 仅无法形成 report
controller <- bounded bytes log
```

`report.json` 是唯一成功数据通道。report 与 failure 同时存在、损坏 JSON、schema 后置条件失败都属于
protocol error。

## 15. 如何扩展

### 新 TileLang tile-op

1. census 确认节点和 attrs；
2. 增加 typed semantic operation/decoder；
3. 注册 primitive graph provider；
4. 添加最小 TIR fixture、unknown-preservation 和 dependency test；
5. 若需要 timing，再单独增加 workload component。

### 新 workload calibration

1. 定义 component schema 和 candidate；
2. 由相同 facts 生成 workload key；
3. 设计可分离 latency/service 的 microbenchmark；
4. 生成带 applicability/provenance 的 pack entry；
5. 测 strict match、capacity fallback、conflict 和 cross-wave fidelity。

### 新 GPU

1. 注册 GPU profile 和 physical limits；
2. 验证 TileSight architecture binding；
3. 建立独立 calibration pack，不修改旧 pack；
4. 记录 clock、target、device identity 和 compatibility。

### 新 model backend

实现 `ModelBackend`，声明可消费的 graph/timing schema，通过 registry 注册。backend 不得要求 frontend
添加 family-specific 字段；需要的通用事实应先进入 versioned plan。

## 16. 必须长期保持的不变量

- CLI 与 Python API 使用同一条 `profile(...)` 路径；
- semantic facts 不被 physical/model estimate 覆盖；
- unknown executable structure 不被丢弃；
- graph dependency 不由 cost component 修改；
- component recognition 与 key construction 读取同一 facts snapshot；
- calibration 不使用目标 whole-kernel latency；
- conflict 不平均，missing 不填零；
- model-best 不冒充 realized；
- 所有结果都可追溯到 facts、component、calibration 和 backend digest。

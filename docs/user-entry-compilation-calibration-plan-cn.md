# 用户入口、自动编译与 Calibration Registry 实施计划

> 状态（2026-08-26）：Phase 0–5 已实现；统一事实源、workload component、calibration
> binding、component-level cost composition 和 TileSight backend bridge 已通过 GEMM 与
> Attention generic-DAG gate。Phase 0–4 证据见
> [`phase0-4-implementation-audit-cn.md`](phase0-4-implementation-audit-cn.md)，Phase 5 证据见
> [`phase5-implementation-audit-cn.md`](phase5-implementation-audit-cn.md)。
> 面向人工审阅的稳定工作流程、组件职责和接口边界另见
> [`architecture-workflow-cn.md`](architecture-workflow-cn.md)；后续职责变更以该文档同步审阅，
> 本文继续维护实施阶段与验收。
>
> 目标：让普通用户只提供 TileLang Python 文件、函数和必要参数，由 adapter 自动完成
> PrimFunc 获取、CUDA 编译、物理事实抽取、calibration 匹配和 TileSight 分析。

## 1. 已确定的产品决策

1. 普通用户不为每个 kernel 重新运行 microbenchmark；calibration 作为按 GPU/编译环境
   版本化的标准数据包分发。
2. 普通用户不手工调用 `get_tir`、`tilelang.compile` 或导出 `.cu`；这些步骤进入高层
   adapter。
3. 主分析路径不要求 `gemm=True`、`attention=True` 等 whole-kernel 分类。DAG
   lowering 和 cost binding 并列消费同一份 `AnalysisPlanBundle`；版本化
   workload component 根据 semantic/schedule/physical facts 识别可定标 workload，不根据
   kernel family、phase ID 或文件名路由。
4. 外部 PrimFunc、generated CUDA、cubin 和 occupancy 输入继续保留，作为编译器集成、
   固定产物重放和诊断接口，而不是普通用户必填项。
5. 用户界面不暴露 `semantic_only/compile/runtime` 这类内部 mode。默认执行 IR 分析与
   CUDA 编译；`ir_only=True` 表示不编译；`device=<id>` 表示进一步加载并查询 GPU。
6. 编译、物理抽取或 calibration 匹配失败时不得静默伪装成完整预测；已恢复的 Plan
   继续返回，同时用 coverage、assumption 和 diagnostic 表达缺口。

## 2. 当前实现与后续覆盖差距

当前公共入口已经支持用户只提供文件和函数：

```python
report = profile(
    file="kernels/gemm.py",
    function="matmul",
    gpu="h200",
)
```

该路径已完成 entry resolution、semantic TIR、内部 CUDA 编译、physical facts、occupancy、
component discovery、calibration matching、cost composition、TileSight lowering 和
`ProfileOutcome`。仍待后续扩展的不是入口骨架，而是覆盖面：自动 Attention 路径尚未从
编译产物完整恢复双 consumer-WG realized actor/order；v2 pack 目前只覆盖首批 GEMM
WGMMA/TMA/capacity workload；GEMM 固定边界约数微秒的缺口按既定决策只记录、不注入经验 patch。

## 3. 目标用户接口

### 3.1 Python 主入口

最小调用：

```python
from tilesight_for_tilelang import profile

report = profile(
    file="kernels/gemm.py",
    function="matmul",
    gpu="h200",
)
```

带参数调用：

```python
report = profile(
    file="kernels/gemm.py",
    function="matmul",
    factory_args={"m": 4096, "n": 4096, "k": 4096},
    specialization={
        "block_M": 128,
        "block_N": 128,
        "block_K": 32,
        "num_stages": 3,
        "thread_num": 128,
    },
    gpu="h200",
)
```

完整拟议签名：

```python
def profile(
    *,
    file: str | Path,
    function: str,
    factory_args: Mapping[str, Any] | None = None,
    specialization: Mapping[str, Any] | None = None,
    prim_func: str | None = None,
    gpu: str,
    target: str | None = None,
    ir_only: bool = False,
    device: int | None = None,
    calibration: str | Path | CalibrationRegistry = "auto",
    fallback_policy: Literal["capacity", "strict"] = "capacity",
    source_root: str | Path | None = None,
    artifact_dir: str | Path | None = None,
) -> AdapterProfileReport:
    ...
```

约束：

- `target=None` 时根据 `gpu` 选择默认 target，例如 H200 -> `sm_90a`；显式 target 优先；
- `ir_only=True` 与 `device is not None` 互斥；
- `prim_func` 是 IRModule 内的 GlobalVar 名字；入口产生多个 PrimFunc 时必须显式提供，
  不按出现顺序或“看起来像 main”猜测；
- `factory_args` 只传给 Python factory，`specialization` 只传给 `get_tir`；它们是两个
  独立命名空间。同名 key 允许在两个字典中分别出现（例如
  `factory_args={"n": 4096}` 与 `specialization={"n": 128}`），adapter 分别传递，不
  合并、覆盖或自动路由；
- 缺省参数遵循对应 Python callable 的原生默认值；缺少必选参数时，在调用前通过签名
  检查生成 `ENTRY_ARGUMENT_MISSING`，不猜默认值；
- `source_root` 决定本地模块 import root；默认取 `file` 所在项目根或显式工作目录。
- `artifact_dir=None` 时不持久化 binary；指定目录时使用 content-addressed 文件名保存。

### 3.2 CLI

```bash
# 默认：IR 分析 + CUDA 编译 + 静态物理抽取
tilesight-tilelang profile kernels/gemm.py:matmul --gpu h200

# 参数来自 JSON
tilesight-tilelang profile kernels/gemm.py:matmul \
  --gpu h200 \
  --factory-args case.json \
  --specialization schedule.json

# 只分析 IR
tilesight-tilelang profile kernels/gemm.py:matmul --gpu h200 --ir-only

# 编译、加载并查询 GPU 0 的实际 function attributes/occupancy
tilesight-tilelang profile kernels/gemm.py:matmul --gpu h200 --device 0
```

CLI 与 Python API 必须走同一实现，不复制入口解析或 profiling 逻辑。

### 3.3 GPURegistry

`gpu="h200"` 不在 `profile()` 内部展开成硬编码分支，也不从 calibration pack 反向推断。
独立 `GPURegistry` 负责 GPU metadata，Calibration Registry 只负责 timing data：

```python
GPUProfile(
    canonical_name="h200",
    aliases=("h200_sxm",),
    default_compile_target="sm_90a",
    tilesight_arch_factory="tilesight.arch:H200_SXM",
    physical_limits=...,
    default_calibration_pack="h200-sm90a-1500mhz-v1",
)
```

`GPURegistry.resolve()` 返回 lazy factory/metadata，不在 import registry 时实例化 TileSight
对象。第三方可以注册新 profile；显式 `target` 和 `calibration` 分别覆盖默认 compile
target 与 pack，但覆盖关系必须进入 provenance。即使没有 calibration pack，GPUProfile
仍可用于 `ir_only`、编译和 TileSight capacity fallback。

`gpu` 表示期望的架构/模型身份，`device` 表示当前 CUDA runtime ordinal，两者不是同一个
命名空间。`device=0` 时必须查询实际 device name/compute capability/UUID 并与 GPUProfile
校验；不匹配时返回 `DEVICE_PROFILE_MISMATCH`，不能在多 GPU 机器上悄悄用 H100 运行
H200 profile。`gpu="auto"` 是否加入，等 device-query 原型验证别名与 MIG 场景后决定。

## 4. 三层公共 API

```text
profile(file, function, ...)
    ↓
profile_tilelang_kernel(kernel_object, ...)
    ↓
profile_primfunc(prim_func, ...)
```

| 层 | 使用者 | 职责 |
| --- | --- | --- |
| `profile` | 普通用户、CLI | 加载文件、解析 symbol、调用 factory、自动编译 |
| `profile_tilelang_kernel` | 已在 Python 中持有 TileLang kernel 的用户 | 调 `get_tir`，随后自动编译 |
| `profile_primfunc` | 编译器集成、测试、固定 IR 重放 | 从 concrete PrimFunc 开始，可接受外部编译产物 |

迁移策略：

1. 将当前 `profile_tilelang_kernel(prim_func, ...)` 实现重命名为 `profile_primfunc`；
2. v0.2.x 保留旧名字兼容 wrapper，并给出包含替代 API 和移除版本的 warning；
3. v0.3.0 才移除 `profile_tilelang_kernel(PrimFunc, ...)`，此时该名字只接受 kernel object；
4. 增加 migration guide，给出旧用法到 `profile_primfunc`/`profile` 的逐项替换；
5. 所有 examples/experiments 明确选择其实际需要的层，不绕过公共 outcome contract。

## 5. EntryLoader 与 PrimFuncResolver

### 5.1 加载流程

```text
resolve(file, function)
  -> import module from an absolute canonical path
  -> resolve dotted symbol
  -> call factory(**factory_args), when applicable
  -> normalize returned object
  -> resolve the named PrimFunc when the result is an IRModule
```

支持的对象按确定顺序识别：

1. 直接返回的 `PrimFunc`；
2. 具有 `get_tir(**specialization)` 的 TileLang JIT kernel；
3. 具有 `prim_func` 属性的 kernel object；
4. 包含 PrimFunc 的 IRModule，并由用户显式提供 `prim_func=<GlobalVar name>`；
5. 为兼容简单 factory，IRModule 只有一个 PrimFunc 时可以省略名字，但 report 必须记录
   `selection=implicit_singleton`；多个时缺少名字必定报 `ENTRY_PRIMFUNC_NAME_REQUIRED`。

禁止行为：

- 不扫描文件中所有函数并猜测哪个是 kernel；
- 不在多个 PrimFunc 中按出现顺序选择；
- 不把 factory 参数猜作 schedule specialization；
- 不捕获任意异常后换另一种调用签名重试，从而掩盖用户代码错误。

参数边界的确定规则：

- factory 自己负责把参数传给嵌套 factory；adapter 不理解或重写嵌套调用；
- factory 与 `get_tir` 都需要 `num_stages` 时，用户可以在两个字典中各写一次；即使值
  相同也不做隐式共享，以保证调用可预测；
- adapter 可以用 `inspect.signature` 做缺失/多余参数诊断，但不能把一个未归类的
  `arguments` 字典自动拆给两个 callable；
- 阶段 2 必须先在 5–10 个真实 TileOps/官方 kernel 上验证这条边界，再冻结 CLI 配置。

### 5.2 入口身份与 provenance

每次分析保存：

```text
canonical file path（结果中可选择相对 source_root 保存）
file content hash
module/function qualified name
canonical factory_args hash
canonical specialization hash
PrimFunc structural hash
TileLang version/commit
```

Python 文件加载会执行模块顶层代码。v1 明确只支持用户信任的本地仓库；不声称提供
不可信代码沙箱。模块名包含 `(canonical_path_hash, content_hash)`，避免两个同名文件
碰撞。`SystemExit` 转换为 entry diagnostic；`KeyboardInterrupt` 保持用户中断语义，
不捕获。

不在同一主进程上调用 `resource.setrlimit`，因为它会限制 adapter 自身且难以恢复；也不
把 `sys.modules` 增量当作隔离保证。批量 census 优先让“整个 profile worker”运行在
子进程并只返回可序列化 report，从而无需序列化 PrimFunc。交互式 Python API 的隔离
worker 是否进入 v1，待 EntryLoader 原型验证 TileLang 初始化成本后决定。

## 6. TileLangCompiler

### 6.1 编译请求与产物

```python
CompilationRequest(
    prim_func=...,
    target={"kind": "cuda", "arch": "sm_90a"},
    device=None,
)

CompilationArtifact(
    generated_device_source=...,
    source_hash=...,
    binary_hash=None,
    binary_storage="none",  # none / external
    binary_path=None,       # 只有 external 时是持久路径
    function_attributes=None,
    compile_log=...,
    tilelang_version=...,
    cuda_version=...,
)
```

第一版可以通过 `tilelang.compile` 和 `compiled.export_sources` 写入临时目录，再把 CUDA
source 读回内存。临时路径只存在于 compiler 内部，不写入最终 report。`artifact_dir=None`
时清理 binary 并只保存 hash；指定 `artifact_dir` 时把 binary 原子写入持久目录，report
保存相对/绝对可验证路径与 hash。v1 不把 binary bytes/base64 嵌进 JSON；如未来需要
跨机器打包，另定义 archive container，而不是膨胀主 report schema。

`artifact_dir` 是用户管理的持久 content-addressed store：adapter 不因后续 profile 自动
删除旧 binary，也不根据“当前目录里未引用”自行 GC。v0.2 只保证原子写入、hash 校验
和重复 key 复用；按 report 引用/年龄清理的 `clean-artifacts` 以及跨机器 archive 延后到
v0.3。在此之前，删除 `artifact_dir` 内容是显式的用户操作。

若 TileLang 后续提供直接获取 source/binary 的 API，只替换 compiler backend，不改变
公共接口。`AdapterProfileReport` 始终不保存 `tvm.runtime.Module` 等运行时对象；需要执行
时通过一个独立 `load_compilation(artifact, device=...)` helper 加载持久 binary。

### 6.2 三种用户可见行为

| 调用 | 编译 | GPU 必需 | 结果 |
| --- | --- | --- | --- |
| 默认 | 是 | 否，取决于 TileLang/CUDA compiler 环境 | semantic + static physical facts |
| `ir_only=True` | 否 | 否 | semantic/schedule；physical coverage 明确为空 |
| `device=0` | 是并加载 | 是 | 再补充 function attributes、真实 SMEM/register/occupancy query |

这里不使用无诊断的 `auto` 降级。默认编译失败后 semantic Plan 仍然返回，但请求的
compiled/physical stage 标为 `failed`，整体 report 为 `partial`；只有用户显式
`ir_only=True` 时 compilation=`skipped`、缺少 physical facts 才是预期行为。

失败原因分开编码：环境缺少 toolkit/driver 是 `environment` diagnostic，IR/codegen 错误
是 `compilation` diagnostic。两者都不会丢掉 semantic 结果，但也不会把整体状态标成
complete。模型是否还能给出 semantic-only capacity bound 由 model stage 独立决定，
且结果必须带 `physical_facts_missing` assumption；不能用一个布尔 `ir_only` 在失败后
重写用户原始请求。

CLI summary 必须区分两类失败：

```text
⚠ Compilation unavailable: CUDA toolkit was not found
  Semantic analysis: complete
  Physical analysis: unavailable
  Hint: use --ir-only to skip the requested compilation stage

✗ Compilation failed: TileLang/CUDA codegen rejected the PrimFunc
  Semantic analysis: complete
  Physical analysis: unavailable
  See COMPILATION_CODEGEN_FAILED for details
```

前者不是把 stage 改成 `skipped`；它仍是用户默认请求未完成的 `failed/environment`。

### 6.3 外部产物入口

`profile_primfunc` 继续接受：

```python
generated_device_source=...
compiled_binary=...
compiled_resident_ctas_per_sm=...
```

自动编译产物与外部产物使用同一个 `CompilationArtifact` schema。若同时提供自动编译和
外部产物，默认拒绝歧义；只有显式 replay API 才允许比较两份产物。

## 7. Calibration Pack 与 Registry

### 7.1 Calibration 不是每个 kernel 的自测

Microbenchmark 是 adapter/架构维护者的离线流程：

```text
locked GPU + canonical workload examples
  -> CUPTI activity measurements
  -> fitted primitive/workload curves
  -> versioned calibration pack
  -> review + publish
```

普通 profiling 只消费 pack。一个 pack 至少包含：

```python
CalibrationManifest(
    schema_version=...,
    pack_id="h200-sm90a-1500mhz-v1",
    architecture="h200",
    target="sm_90a",
    gpu_name=...,
    sm_clock_mhz=1500,
    tilelang_versions=...,
    cuda_versions=...,
    measurement_tool="CUPTI activity",
    manifest_digest=...,
    entries=...,
)
```

初始 H200 pack 复用已经完成的：

- TMA tile-stream profile；
- WGMMA SS/RS dependency-latency profile；
- online-softmax/dual-WG chain profile；
- pack provenance 和 validity domain。

Report 不嵌入整份 pack，但必须保存 `pack_id + manifest_digest + entry_id + entry_digest`。
同名 pack 内容变化会得到不同 digest，因此不能靠可变字符串 ID 冒充可复现性。

初始 H200 pack 对测量所用 TileLang commit/CUDA toolkit 采用保守 exact validity；只有在
另一版本上重新生成相同 primitive/execution fingerprint 并完成对照后，才扩展为版本
范围。不能预设“minor 版本兼容、major 版本失效”；真正的 gate 是 manifest validity、
编译器身份和 lowered fingerprint 的共同匹配。

### 7.2 唯一事实源与因果边界

Cost binding 不得在 calibration 之前再运行一个 `CostSubjectExtractor`。多 phase
workload 的边界可能取决于 calibration 实验粒度；若把它冒充为程序事实抽取，
会导致 graph extraction 和 cost classification 各维护一套识别逻辑。唯一允许的因果顺序是：

```text
TileLang TIR + lowering checkpoints + generated CUDA/binary
                            |
                            v
                    fact extraction
                            |
                            v
                   AnalysisPlanBundle
                   /                \
                  v                  v
        TileSight DAG lowering   calibration binding
```

`AnalysisPlanBundle` 是两条路径的唯一事实源：

- `KernelPlan` 保存 semantic operation、buffer 和 dependency；
- `SchedulePlan` 保存 phase、actor、periodic loop、carry、resource order 和 buffer lifetime；
- `PhysicalLaunchFacts` 保存 block/thread-group、SS/RS、instruction fingerprint 和 SMEM；
- `PhasePhysicalBinding` 把 schedule phase 与编译后 instruction/thread group 用证据关联；
- `OccupancyEstimate` 保存 residency 数值与它是 runtime query 还是 static estimate 的来源。

DAG lowerer 和 workload component 只能消费这些 schema，不得重新解析 TIR/CUDA、从
phase 名称补语义，或各自重算 instruction count。可以建立只读 `AnalysisFactIndex`
做索引，但它不能增加新语义。

### 7.3 Workload model component 库

将“基于统一事实识别 workload”、“构建 calibration key”和“解释该 workload 的
measurement”放在同一个版本化 component 中管理；底层 TileLang/CUDA 语法解析仍属于
frontend fact extractor，不与 cost model 混成一个类。

```python
class WorkloadModelComponent(Protocol):
    component_id: str
    schema_version: str

    def find_candidates(
        self,
        facts: AnalysisFactView,
    ) -> tuple[BindingCandidate, ...]: ...

    def build_key(
        self,
        candidate: BindingCandidate,
    ) -> KeyBuildResult: ...

    def decode_calibration(
        self,
        entry: CalibrationManifestEntry,
    ) -> CalibrationObservation: ...

    def resolve(
        self,
        candidate: BindingCandidate,
        observation: CalibrationObservation,
        wave: WaveExecutionContext,
    ) -> CostProposal: ...
```

初始组件库：

```text
wgmma_dependency_chain/v1
tma_periodic_resource_bundle/v1
online_softmax_chain/v1
resource_capacity/v1
```

组件库是可扩展插件边界，不是一个由 import 顺序决定的全局 decorator 字典。注册记录至少
包含：

```python
ComponentRegistration(
    schema_id="wgmma_dependency_chain/v1",
    implementation_id="builtin.cuda.sm90.wgmma/v1",
    factory=...,
    supported_fact_schemas=("analysis-plan/0.3",),
    target_kinds=("cuda",),
    target_arches=("sm_90a",),
    calibration_schemas=("h200-wgmma-chain/v1",),
    model_evidence_schema="cost-evidence/v1",
    distribution="tilesight-for-tilelang",
    distribution_version=...,
)
```

核心包同时支持：

1. `registry.register(registration)` 显式注入，用于测试、嵌入和定制环境；
2. Python package entry point `tilesight_for_tilelang.workload_models` 用于第三方分发；
3. `profile(..., workload_registry=...)` 的高级显式覆盖/组合入口，不要求修改核心源码。

Registry 本身拆成 catalog 和 resolver，而不是可变的进程级单例：

```python
catalog = WorkloadModelCatalog()
catalog.register(ComponentRegistration(...))
catalog.index_entry_points()  # 只索引 distribution metadata，不 import 实现

registry = catalog.freeze(target=TargetCapabilities(...))
component = registry.resolve(
    schema_id="wgmma_dependency_chain/v1",
    required_facts=...,
    calibration_schema=...,
)
```

`ComponentRegistration` 保存 factory 和纯 metadata，不在注册时实例化 GPU runtime 或求解器；
`freeze()` 产生本次 profile 使用的不可变快照，报告记录 snapshot digest。这样测试可以构造局部
catalog，服务进程可以缓存 discovery 结果，并发分析也不会被运行中的动态注册污染。

Entry-point discovery 延迟到某个 `schema_id` 真正被 manifest/facts 请求时，不在 import
adapter 时实例化 TileSight、GPU runtime 或第三方组件。相同 `(schema_id,
implementation_id)` 重复注册直接报错；多个实现同时兼容时，按显式用户选择、exact
target/fact/calibration capability 特异性和稳定 priority 解决，仍然并列时返回 ambiguity，禁止
last-registration-wins。报告保存最终 `implementation_id` 及 distribution/version，保证第三方
backend 也可重现。

扩展维度分开表达：

- TileLang CUDA/ROCm 等 raw syntax 差异属于 frontend fact extractor plugin；
- Hopper/Blackwell 上同一 workload schema 的不同实现属于 component implementation capability；
- WGMMA、TCGEN05、MFMA 语义本身不同时使用不同 workload schema；
- workload component 只输出统一 `CostEvidence`，composer 将标准部分归一成
  `ResolvedPhaseTiming`；TileSight bridge 消费 timing 和显式声明的 evidence extensions。若以后
  增加其他求解后端，只增加 evidence-to-backend bridge，不要求 workload component 重新解析
  TileLang。

因此 model backend bridge 使用独立 entry-point group
`tilesight_for_tilelang.model_backends`，不混入 workload component registry。一个 component
可以被多个 backend bridge 消费；一个 backend 不支持某类 evidence 时必须显式报告 capability
gap，不能通过注册优先级悄悄替换其语义。插件身份使用
`(distribution, component_id, schema_version, implementation_id)`，schema identity 与 Python
类名/模块路径解耦，允许实现包重构而不破坏 calibration manifest。

```python
backend = ModelBackendRegistry(...).resolve("tilesight")
result = backend.evaluate(
    graph=execution_dag,
    timings=resolved_phase_timings,
    evidence_extensions=(),
)
```

`profile(..., model_backend="tilesight")` 选择的是这层 bridge，而不是 workload component
实现；因此新增求解后端不参与 workload recognition/key matching，也不会改变 calibration 命中。

Manifest entry 通过 `component_schema` 指向组件，不声明 GEMM/Attention family。Registry
只根据 schema ID 找 component；component 在统一事实图上查询候选 workload。无 calibration
时不预先创造多 phase cost subject。

WGMMA component 例如消费 tensor work、instruction shape/count、SS/RS、dtype、wait
group 和 accumulator carry；TMA component 例如查询同一 periodic iteration 中 producer
actor 的 TMA resource sequence。`load_A + load_B` 只在 TMA entry 声明的双 request
schema 与事实完整匹配后才形成 `CalibrationBinding`；它不是 calibration 之前抽出的
新程序事实。

Component 输出可审计记录：

```python
ComponentAnalysisRecord(
    component_id=...,
    schema_version=...,
    candidates=...,
    consumed_facts=...,
    built_keys=...,
    calibration_matches=...,
    cost_proposals=...,
    diagnostics=...,
)
```

它保证 recognition/key/cost 的局部一致，同时保留 frontend 与 model 的升级解耦。

### 7.4 WorkloadExecutionKey 与 applicability

定标对象不一定是单条 primitive，因此正式 key 命名为 `WorkloadExecutionKey`：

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
    },
)
```

Key 只保存改变被测 workload/实现的身份字段。Architecture、operating point、full/tail
wave 和 residency 等测量适用条件保存在独立 `CalibrationApplicability`；当前求解的空间
wave 保存在 TileSight 传入的 `WaveExecutionContext`。总 grid CTA 数不写死在 workload
identity；`active_ctas=132` 要解释为测量时的 full-wave context，不要求目标整个
grid 只有 132 CTA。

匹配默认 exact；required fact 未知时不填默认值猜测。Manifest 未明确声明参数化
domain、transfer/projection rule 和 uncertainty 时，不插值、不外推。Kernel/phase/semantic
op ID、文件名和 source path 只用于诊断引用，不进入 key digest。

### 7.5 Calibration binding 与 component-level cost composition

Calibration 选择后才建立 binding：

```text
AnalysisPlanBundle + CalibrationManifest
                   |
                   v
       WorkloadModelComponent registry
                   |
                   v
             CostBindingPlan
```

`CostBindingPlan` 保存 facts/manifest digest、命中的 phase IDs、消费的 fact path/source、key、
applicability、projection 和 diagnostic。DAG lowering 引用的 phase 和 binding 引用的 phase
必须来自同一 facts digest。

Component 输出局部 `CostEvidence`，不强迫一个 component 伪造完整 `Timing`。例如：

```text
WGMMA dependency-chain calibration -> latency
locked-H200 tensor capacity         -> tensor resource service

single-WG softmax sweep             -> dependent latency
dual-WG contention sweep            -> shared consumer-compute service
```

`CostComposer` 是 `ContextualCompositeCostOracle` 内部的纯函数/政策边界，不是第三套
识别库，也不做 DAG scheduling。它只按 timing component 组装单个 phase：

```text
user override
  > measured direct
  > manifest-declared projection/transfer
  > measured resource capacity
  > TileSight architecture capacity fallback
```

同优先级 evidence 冲突时报 diagnostic，不取平均、最快或最慢值。Composer 还统一
验证 latency/resource/offset 的 TileSight `Timing` 不变式。之后 TileSight 才使用这些
phase timing 计算 overlap、II、first/drain 和 grid waves。

Completeness 与 fidelity 分开：

```text
completeness = complete | partial | missing
fidelity     = measured | mixed | capacity_bound | incomplete
```

`fallback_policy="strict"` 下必要 component 缺失即 partial；`capacity` 可以给出 complete
数值，但必须标为 mixed/bound，不能冒充全部 measured。

### 7.6 H200 pack v2 与首个 gate

当前 v1 pack 保留原始 payload/digest；Phase 5 新建 `h200-sm90a-1500mhz-v2`，不就地改写
v1 身份。v2 为每个 entry 声明 component schema、identity projection、applicability、
observed timing component 和 phase projection rule，并加入 GEMM vertical slice 已使用但 v1 未打包的
locked-H200 `744.329 TFLOP/s` FP16 tensor capacity。

官方 GEMM 首个端到端 gate：

```text
TMA aggregate measured service   = 381.954 ns/K-tile
WGMMA measured latency           = 206.592 ns/K-tile
measured tensor service          = 185.955 ns/K-tile
TileSight steady II              = 381.954 ns/K-tile
CUPTI steady slope               = 387.409 ns/K-tile
steady error                     = 1.41%
```

Full wave 允许 exact match；更大 grid 的多个 full wave 重复使用同一 calibration。Tail/
underfilled wave 初版默认转 capacity fallback；只有 manifest 声明实测 transfer rule 才放宽。

### 7.7 审计产物

每一层输出都可序列化：

```text
AnalysisPlanBundle
ComponentAnalysisRecord
CostBindingPlan
CalibrationMatchReport
ComponentProposalReport
CostCompositionReport
ResolvedPhaseTimingReport
WaveResolutionReport
```

任一最终数字必须能沿 `TileSight II -> phase timing -> component evidence -> pack entry ->
CUPTI payload digest` 反查。编译失败、physical binding ambiguity、applicability mismatch、
projection 不可用或 evidence 冲突都保留已知事实并生成 diagnostic，不跳过 phase。

## 8. 输出契约扩展

`AdapterProfileReport` 增加但不混淆以下 coverage：

```text
entry coverage       是否成功加载并唯一解析 PrimFunc
semantic coverage    census/decoder/dependency
compilation coverage source/binary/function attributes
physical coverage    block/WG/register/SMEM/occupancy/order
calibration coverage exact/interpolated/fallback/missing
lowering coverage    Plan node -> TileSight phase
model coverage       II/body/total 是否完成
```

建议增加：

```python
report.entry
report.compilation
report.calibration
```

原有 `report.plan`、`report.outcome` 和 `report.lowering_summary` 保持。`complete` 只表示
所请求层级的模型已经求解；不等于物理可达性已验证。`physical_attainability_validated`
仍由独立 replay/证据设置，不能因自动编译成功而自动变为 `True`。

### 8.1 分层状态

顶层不复用 `ProfileOutcome.status` 表达所有阶段：

```python
AdapterProfileReport(
    overall_status="complete" | "partial" | "failed",
    entry=StageResult(...),
    semantic=StageResult(...),
    compilation=StageResult(...),
    physical=StageResult(...),
    calibration=StageResult(...),
    model=StageResult(...),
    plan=...,
    outcome=...,
)
```

每个 stage 使用 `complete/partial/skipped/failed`。`overall_status` 是确定性派生值：入口或
semantic 失败为 `failed`；用户请求的后续 stage 失败而前序结果可用为 `partial`；所有
请求 stage 完成为 `complete`。因此可能出现“model outcome 在 fallback 假设下 complete，
但 compilation failed，report overall partial”，CLI 必须同时展示这两个事实。

### 8.2 Diagnostic 规范

沿用稳定、可读的 namespaced code，而不是难维护的纯数字：

```python
Diagnostic(
    code="ENTRY_SYMBOL_NOT_FOUND",
    severity="error",
    category="user" | "environment" | "compilation" | "unsupported" | "internal",
    stage="entry",
    message=...,
    source_path=...,
    details={...},
    suggestion=...,
)
```

预期的用户/环境/unsupported 问题进入 report；违反 Plan invariant 等内部错误既生成
`internal` diagnostic，也在测试/严格模式抛出，不能被宽泛 `except Exception` 永久吞掉。
`KeyboardInterrupt` 不转换为 diagnostic。

### 8.3 Provenance 规范

不建立一份复制所有事实的巨型 provenance。顶层 `AnalysisProvenance` 保存运行身份和
各 stage artifact hash；每个 semantic/physical/calibration fact 继续保存自己的局部
`FactSource`：

```text
entry file/function/args/specialization/hash
TileLang/TVM/CUDA/TileSight version and commit
compile target + generated source/binary hash
calibration pack/entry/key/match level
analysis timestamp/duration and adapter version
```

这样既能重现一次报告，又不把 physical fact 的来源压扁成一个全局字符串。

## 9. 分阶段实现与验收

### 阶段 0：横切 contract 与测量基线

执行清单见 [`user-entry-phase0-checklist-cn.md`](user-entry-phase0-checklist-cn.md)。

- 冻结 stage status、diagnostic taxonomy 和 provenance schema；
- 建立 EntryLoader、IR analysis、compile 和 end-to-end 的计时 instrumentation；
- 定义阶段依赖图和各阶段消费/产生的 schema，不假设 Calibration Registry 与 compiler
  可以在共享 execution-fact schema 未冻结前完全并行；
- 定义 compilation cache key：

```python
CompilationCacheKey(
    prim_func_structural_hash=...,
    target_kind="cuda",
    target_arch="sm_90a",       # 先规范化，显式/默认同值时命中同一 key
    tilelang_version=...,
    tilelang_commit=...,
    tvm_version=...,
    cuda_toolkit_version=...,    # 编译器身份，不是运行机器的 driver version
    normalized_compile_options=(),
)
```

- v0.2 没有公开 compile options 时该 tuple 为空；以后每增加一个影响 codegen 的选项，
  必须同时加入规范化和 cache-key 测试；PTX driver JIT 若进入路径，再单独把 driver/JIT
  identity 纳入对应 artifact key；
- 确定 quickstart、migration、troubleshooting 和 API reference 的文档位置。

阶段依赖先按下图执行；Phase 4 可以提前完成 pack 容器和 digest 验证，但
workload key、applicability 和 cost binding 的最终冻结必须消费阶段 3 的真实 physical facts：

```text
0 contracts
├─> 1 schema/API ─> 2 entry ─> 3 compile/physical ─┐
└─> 4 pack manifest/loader ────────────────├─> 5 component/binding/composition
                                                     │
                                                     v
                                                6 CLI/E2E ─> 7 corpus
```

验收：同一错误在 Python/CLI 产生相同 code；report 可序列化 round-trip；性能基线报告
记录分布而不是先拍脑袋规定 `<100 ms`/`<5 s`。有基线后再为 corpus scan 制定预算。

### 阶段 1：冻结接口与 schema

- 定义 `KernelEntry`、`ResolvedPrimFunc`、`CompilationArtifact`、`CalibrationManifest`；
- 将当前低层入口重命名为 `profile_primfunc`；
- 明确 backward compatibility 和 diagnostic code。

验收：schema round-trip；旧 API wrapper 结果与 `profile_primfunc` 完全一致；Plan 不因
入口重构改变 structural hash。

### 阶段 2：EntryLoader / PrimFuncResolver

- 实现 `file:function` 加载；
- 支持 PrimFunc、JIT kernel、factory、`prim_func` 属性和 IRModule；
- 分开 factory args 与 specialization；
- 保存入口 provenance。

验收：为五种支持对象各建 fixture；多个 PrimFunc 无名字时明确失败；用户函数内部
异常原样进入 diagnostic，不被错误 fallback 掩盖；另选 5–10 个真实 TileOps/官方
kernel 覆盖 factory-only、specialization-only、同名双命名空间和直接 JIT kernel。
阶段通过不代表参数模式穷尽；`*args/**kwargs`、nested factory 等未覆盖模式进入显式
backlog，阶段 7 发现新模式时回到 EntryLoader contract 增量扩展。

### 阶段 3：自动 TileLang 编译

- 实现临时 source export 和 artifact hashing；
- 实现按完整 compiler identity 命中的 compilation cache；
- 把 generated CUDA 交给现有 physical extractor；
- 加入 `ir_only` 和 `device` 行为；
- device 路径补 function attributes/occupancy query。

验收：CPU `ir_only`；有 CUDA toolkit 的 compile-only；183 锁频 H200 的 device query；
同一个 PrimFunc 的外部 source 与自动 source 得到等价 physical facts。

### 阶段 4：Calibration Registry

- 定义 pack manifest、loader、key compatibility 和优先级；
- 将现有 H200 TMA/WGMMA/softmax profiles 打包；
- outcome 输出 exact/interpolation/fallback/missing coverage。

验收：相同 key 在 GEMM/QK/PV 中命中同一 entry；改变 SS/RS、dtype、shape、WG 数或
TileLang validity domain 时不能误命中；不同 instruction shape 默认不得插值；fallback
有明确来源，所有 interpolation 都包含 domain 与 uncertainty。

### 阶段 5：Workload component、calibration binding 与 cost composition

状态：已完成。完整交付证据见
[`phase5-implementation-audit-cn.md`](phase5-implementation-audit-cn.md)。以下小节保留为
实现合同与回归要求，不再表示待办。

#### 5.0 Packaging gate

- 构建 wheel 并在隔离 venv 安装；
- 验证 share-directory 中的默认 H200 pack 能被 resolve；
- packaging integration test 不在每次快速 unit suite 中重建 venv。

#### 5.1 冻结唯一事实源和组件协议

- 定义 `PhasePhysicalBinding`、只读 `AnalysisFactView` 和 facts digest contract；
- 定义 `WorkloadModelComponent`、`BindingCandidate`、`WorkloadExecutionKey`、
  `CalibrationApplicability`、`CostEvidence` 和 `ComponentAnalysisRecord`；
- 实现可显式注入、entry-point 延迟发现的 `WorkloadModelRegistry`，冻结 capability
  specificity、priority、collision 和 ambiguity 规则；
- 禁止 component 重新解析 raw TIR/CUDA 或依赖 kernel/phase 名称。

验收：schema JSON round-trip；修改 kernel/phase/semantic ID 不改变 key；第三方 dummy
component 无需修改核心包即可注册/发现；同能力实现冲突确定性报 ambiguity。

#### 5.2 GEMM 首批 component 与 physical association

- 实现 `wgmma_dependency_chain/v1`、`tma_periodic_resource_bundle/v1` 和
  `resource_capacity/v1`；
- WGMMA 根据 semantic shape/scope 与 physical instruction fingerprint 建立 phase binding；
- TMA 根据已有 loop/actor/resource-sequence/buffer facts 匹配 aggregate workload，不增加
  calibration-before subject extraction；
- 异构 physical candidates 无法唯一关联时明确 missing，不猜。

验收：官方 GEMM 自动形成一条双 request TMA binding 和一条 WGMMA binding；
binding 与 TileSight DAG 引用同一 facts digest/phase IDs。

#### 5.3 H200 pack v2 与 component evidence

- 保留 v1 raw payload/digest，新建带 component schema/applicability/projection 声明的 v2 manifest；
- 加入 `744.329 TFLOP/s` locked-H200 FP16 tensor capacity；
- WGMMA 输出 dependency latency evidence，tensor-capacity component 输出 service evidence；
- TMA 只使用 manifest 声明的 aggregate-to-phase projection，不应用 benchmark intercept。

验收：payload 与 entry provenance 完整；context/key 任一 required field 不同即不误命中；
v1/v2 身份和 digest 不混淆。

#### 5.4 Contextual oracle 与 component-level composition

- 实现 `CostBindingPlan`、`ContextualCompositeCostOracle` 和内部纯函数 `CostComposer`；
- 按 timing component 合并 measured latency、measured service、显式 projection 和 capacity fallback；
- 保存 completeness/fidelity、冲突、missing 和逐 wave provenance；
- full wave exact；tail 初版 fallback，不隐式线性缩放。

验收：WGMMA latency 与 tensor service 来自不同 evidence 仍能形成合法 `Timing`；同优先
级冲突不取平均；strict/capacity 完整性和 fidelity 区分正确。

#### 5.5 GEMM 端到端 gate

- 通过 `profile(file=..., function=..., gpu="h200")` 自动选 pack、bind cost 并交给 generic
  TileSight DAG；
- 默认路径不调用 kernel-family router 或 general-GEMM specialized binder；
- 旧 binder 暂作数值参考/显式高级路径，generic 路径对齐后再决定 deprecate。

验收：复现 `381.954 ns/K-tile` steady II，与 `387.409 ns/K-tile` CUPTI slope 差
`1.41%`；K=8192 body 为 `99.437 us`，CUPTI 为 `105.019 us`，误差 `5.32%`；所有数字
可反查到 component/entry/payload digest。

#### 5.6 反例和迁移性

- 改名 phase/kernel 不改变 binding key；
- 同一 WGMMA workload 置于非 GEMM graph 仍使用同 component；
- Attention QK/PV 根据 SS/RS 和 physical facts 区分，不因 Attention 名称路由；
- 新增 softcap phase 不改变未变的 QK/PV key；
- grid=264 的两个 full wave 可命中，tail 不冒充 full-wave exact。

本阶段不要求完成 softmax 多 phase 自动 aggregate、tail 专用 calibration、GEMM 约 `4.565 us`
固定边界缺口、interpolation/uncertainty range、ROCm raw frontend 或全仓 corpus。这些保留为
后续 component/backend/corpus 扩展，不污染首个 GEMM gate。

### 阶段 6：CLI 与三类端到端回归

- 实现 `tilesight-tilelang profile file.py:function`；
- GEMM、elementwise/reduction、softcap Attention 都从文件入口运行；
- 输出 JSON 与简洁人类可读摘要；
- 支持 `--output-file`、`--verbose`；进度只在交互式 TTY 输出，不污染 JSON/stdout；
- 同步提供 quickstart、migration 和 troubleshooting。

验收：本地 `ir_only` 回归、远端 compile/device 回归、三类 outcome provenance 完整；
Attention 自动路径仍如实标注双 consumer-WG realized actor/order 的 extractor coverage。

### 阶段 7：接入 TileOps 全仓 census

- manifest 改为复用 `KernelEntry`；
- 对 official tests/examples 和 TileOps 全仓逐 concrete specialization 扫描；
- 汇总 entry/semantic/physical/calibration/lowering coverage backlog；
- calibration registry 在进程内只加载一次；批量扫描使用 worker process 隔离文件入口。

验收：失败 case 不被跳过；每条记录都有入口、参数、IR/source hash 和 diagnostic；完成
后才能声明 TileOps-complete，而不是仅凭三个 vertical slice。先记录 IR-only 与 compiled
scan 的每 kernel latency `p50/p95/p99`、total throughput、cache hit rate 与失败分类，再
确定并行度和性能 gate，不使用未经测量的“1000 kernel/10 分钟”。

## 10. 非目标

- 不在用户 profiling 时自动运行 microbenchmark；
- 不从函数名或文件路径猜 kernel family；
- 不将 Python source AST 作为 semantic graph 的权威来源；
- 不在 v1 执行不可信 Python 文件；
- 不因自动编译成功就声称 model-best order 物理可达；
- 不把编译失败、calibration missing 或 physical unknown 吞掉后只返回一个 latency。

## 11. Review 后的决议记录

已采纳：

- 独立 `GPURegistry`，分开 GPU metadata 和 calibration timing data；
- 顶层 `overall_status` 与逐 stage completeness；
- 统一 diagnostic taxonomy、provenance contract 和阶段 0；
- report 永远可序列化，不包含 compiled runtime module；
- 真实 TileOps 参数边界样本、workload component 反例、缓存/批处理和 CLI 文档计划；
- v0.2.x deprecation、v0.3.0 removal 的版本化迁移策略；
- 第二轮进一步明确 CLI environment/codegen 摘要、artifact GC 责任、确定性 cache key、
  calibration pack/entry digest、多 GPU device 校验和阶段依赖图。

收紧后采纳：

- `factory_args`/`specialization` 保持两个显式命名空间；同名 key 不是歧义，允许分别
  传值，不采用自动路由；
- compile failure 保留 semantic/model 子结果，但整体为 `partial`，不是把用户请求偷偷
  改成 `ir_only`；
- binary 默认只存 hash，只有显式 `artifact_dir` 才保存持久路径；不把 bytes 塞进 JSON；
- interpolation exact-by-default，只允许 manifest 声明的同 entry 参数化曲线。
- `AnalysisPlanBundle` 是 DAG lowering 与 cost binding 的唯一事实源，不建立
  calibration-before `CostSubjectExtractor`；
- recognition/key/calibration decoding/cost proposal 统一进入版本化
  `WorkloadModelComponent`，raw TIR/CUDA parsing 仍保持独立；
- component registry 支持显式注入和 entry-point 延迟发现，多 backend 冲突不按
  import order 覆盖；
- component 输出局部 cost evidence，oracle 内部确定性 composer 只负责组装单 phase
  `Timing`，跨 phase overlap/II 仍只由 TileSight 求解。

不采纳：

- 不默认跨 WGMMA instruction shape、WG configuration 或 pipeline stages 插值；
- 不在同一 adapter 主进程使用 `resource.setrlimit`；
- 不捕获 `KeyboardInterrupt`；
- 不保存清理后必然失效的临时 binary path；
- 不在缺乏测量前承诺固定的毫秒级或“1000 kernel/10 分钟”性能数字；
- 不以任意单元测试覆盖率百分比替代真实 corpus/golden-case 验收。

## 12. 下一轮 review/原型问题

### 12.1 请优先审计 Phase 5 设计

1. `AnalysisPlanBundle` 作为 DAG lowering 和 calibration binding 唯一事实源是否足够；
   `PhasePhysicalBinding` 是否还缺 source span、actor domain 或 equivalence-class 信息；
2. 取消 calibration-before `CostSubjectExtractor`、改由 entry/component 在事实图上建立
   `CalibrationBinding` 后，是否已消除 graph extraction 与 cost classification 的双重逻辑；
3. `WorkloadModelComponent` 同时拥有 candidate recognition、key building、calibration decoding
   和 cost proposal，但不拥有 raw TIR/CUDA parsing，这个内聚/解耦边界是否合理；
4. Component registry 的 catalog/resolver/snapshot、显式注入 + entry-point 延迟发现、
   capability specificity、稳定 priority 和 ambiguity 规则，是否足以支持大量第三方实现且不依赖
   import order；workload component 与 model-backend bridge 分成两个 registry 是否是正确边界；
5. `WorkloadExecutionKey` identity、`CalibrationApplicability` 和 `WaveExecutionContext`
   的三分法是否把 active-SM/residency/operating-point 放在了正确边界；
6. Component 输出局部 `CostEvidence`、oracle 内部 composer 按 component 组装单 phase
   `Timing`，再由 TileSight 调度跨 phase DAG，是否会重复计算 latency/service/overlap；
7. TMA aggregate-to-phase projection 由 manifest 明确声明、WGMMA latency 与 tensor service 由
   不同 evidence 组合，这两个首批 binding 是否足以验证 component contract；
8. H200 v2 保留 v1 raw payload/digest 且新增 744.329 TFLOP/s tensor capacity 的迁移方案，
   是否还需要 pack replacement/compatibility 声明或更细 operating-point validity；
9. `completeness` 与 `fidelity` 分开、full wave exact 而 tail 默认 fallback 的首版政策
   是否足够保守且可用。

### 12.2 可以延后回答

1. 5–10 个真实 TileOps/官方入口能否证明双参数命名空间足够，是否还需要 positional args；
2. 交互式 Python `profile(file=...)` 是否默认 worker 隔离，还是仅 CLI/batch 默认隔离；
3. TileLang compile-only 在无 GPU、不同 CUDA toolkit 环境下的实际能力矩阵；
4. device query 能稳定得到哪些 attributes，哪些仍必须从 cubin/SASS 恢复；
5. H200 v2 在更多 TileLang/CUDA 版本上的 fingerprint 兼容域如何通过实验扩展；
6. semantic-only capacity result 是否默认生成，还是需要用户显式允许 model fallback；
7. `artifact_dir` 的跨机器 archive 格式是否应放到 v0.3；
8. general-GEMM specialized binder 在 generic component 路径对齐后是 deprecate，还是保留为
   显式高级/对照后端；
9. 是否需要 `gpu="auto"`，以及 CUDA MIG、同型号多卡和远端 device ordinal 如何稳定标识。

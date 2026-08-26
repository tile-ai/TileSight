# Graph-first TileLang → TileSight 适配器设计（implementation contract v0.4）

> 状态：这是 adapter v1 的历史设计快照，不再定义当前 contract。当前边界以
> [架构与工作流程](../../architecture-workflow-cn.md)为准；更早的 `adapter-design-cn.md` 已从
> 工作树删除，可从 Git 历史恢复。
>
> 核心决策：**适配器先忠实恢复 primitive graph，再把 graph 降成 TileSight
> DAG；把整个 kernel 分类成 GEMM、Attention、FA3 或 FA4，不是通用分析的前置
> 条件。** 复合语义识别只作为可选 view 和专用模型的优化路径。

## 1. 问题与目标

我们希望从一个具体化后的 TileLang kernel 得到两类结果：

1. 在已知工作量、依赖、资源约束和架构 cost 下，求模型约束内的最短调度周期
   （II，Initiation Interval）和乐观性能界；
2. 在边界区间、物理驻留和 grid 调度信息足够时，进一步组合成整次 kernel 的
   latency。

这里最危险的设计是先猜“这是 attention”，再按一个固定 FA3 模板抽取字段。
例如给 score 增加 softcap：

```text
score
  -> scale
  -> divide_by_softcap
  -> tanh
  -> multiply_by_softcap
  -> causal_mask
  -> online_softmax
```

如果 attention 分类器没有预见这个变体，整条分析会失效。实际上 TileSight 的
periodic scheduler 并不需要先知道这是 attention；它需要的是 phase、dependency、
loop carry、buffer credit、resource use 和 cost。因此主路径应建立在 graph 上。

本设计的目标是：

- graph 抽取不依赖 whole-kernel 分类，未知节点也不能破坏拓扑；
- TileLang 与 TileSight 的版本敏感对象不进入公共数据结构；
- “程序事实”“编译后物理事实”“模型假设”和“搜索结果”严格分层；
- generic DAG 是保底路径，composite/specialized model 是可选增强；
- 同一份 graph 可以更换 cost oracle、调度策略和空间模型；
- softcap、bias、额外 normalize 等局部变化只增加或替换局部节点，不要求重写
  attention 解析器。

非目标：

- 第一版不追求识别所有高层算法名称；
- 不把 TileSight 的 model-feasible optimistic bound 伪装成已编译实现的可达或精确
  latency；
- 不从一次 NCU 测量反填当前 kernel 的有效吞吐，从而形成循环论证；
- 不要求第一版 generic path 立即覆盖 FA3/FA4 的全部专用空间策略。

## 2. 四个必须分开的对象

后续接口统一使用以下术语：

| 对象 | 表达什么 | 不表达什么 |
| --- | --- | --- |
| `ProgramGraph` | kernel 的 primitive operations、values、regions 和语义依赖 | 具体开始时间和最优顺序 |
| `ExecutionDAGPlan` | 某个周期区间内可供 scheduler 消费的 phase、carry、credit 和资源约束 | TileSight 求出的最优解 |
| `ScheduleWitness` | TileSight 对给定 DAG 求出的 phase offsets、resource orders 和 II | 编译器必然采用的真实顺序 |
| `ModelResult` | 指定 cost/空间/launch 模型下的 II 或整核结果、范围、假设和诊断 | 无来源的“真实延迟”断言 |

其中 `ScheduleWitness` 是模型输出，不能写回 `ProgramGraph` 伪装成程序事实。
如果编译后指令或 barrier 分析恢复了真实顺序，应把它作为
`RealizedScheduleFacts` 单独输入，并把对应 resource order 固定后重新求解。

## 3. 总体架构

```text
                         TileLang kernel specialization
                                      |
                         kernel.get_tir(...) / TIRX
                                      |
                 +--------------------+--------------------+
                 |                                         |
           full-tree census                         semantic decoders
                 |                                         |
                 +--------------> ProgramGraph <------------+
                                      |
                         ScheduleIntent / constraints
                                      |
                         graph-to-DAG lowering
                                      |
                            ExecutionDAGPlan
                                      |
              +-----------------------+----------------------+
              |                                              |
       primitive cost binding                       optional view matching
              |                                              |
       TileSight PeriodicDAG                   GEMM/Attention/FA3/... View
              |                                              |
       periodic schedule search                    specialized adapter
              |                                              |
       inner II / witness                          specialized result
              |
       generic Region + Grid composition
              |
       prologue / steady / epilogue / full latency

lowered CUDA / cubin
        |
PhysicalFacts + RealizedScheduleFacts
        |
occupancy / persistent-grid context ----> generic or specialized spatial model
```

主干是左侧的 generic DAG 路径。右侧分类路径满足两个约束：

1. view 匹配失败不能阻止 generic DAG 运行；
2. view 只是对 graph 的引用和解释，不能复制后再替代原 graph。

## 4. `AnalysisPlanBundle` v1 数据契约

`KernelPlan` 不是一张冻结的巨型 dataclass。稳定的是各层表达的事实类别、节点身份、
来源和降级行为；具体字段允许通过 schema version 和 namespaced extension 增量演进。

整个 bundle 分成三层输入事实和一层派生结果：

| 层 | 内容 | 是否必选 | 稳定性 |
| --- | --- | --- | --- |
| `ProgramGraph` | primitive、value、region、数学/程序依赖 | 必选 | v1 核心 contract |
| `ScheduleIntent` | 源程序明示的 actor、周期、carry、credit 和顺序约束 | 必选，可含 unknown | v1 核心 contract |
| `PhysicalFacts` / `RealizedScheduleFacts` | lowering、CUDA、binary 才能确认的物理执行事实 | 可选增量 enrichment | 按 extractor/version 扩展 |
| timed DAG / witness / result | cost binding 和 TileSight 求解所得 | 不是 Plan 输入 | 每次分析派生 |

Plan 中禁止保存 phase 的固定纳秒数、TileSight `Phase` 对象、搜索出的 resource order
或最终 latency。这些信息属于 calibration binding 或求解结果；否则 Plan 会同时耦合
TileLang、GPU profile 和 TileSight 三个版本。

```python
@dataclass(frozen=True)
class AnalysisPlanBundle:
    schema_version: str
    program: ProgramGraph
    schedule_intent: ScheduleIntent
    physical: PhysicalFacts | None
    realized_schedule: RealizedScheduleFacts | None
    views: tuple[CompositeView, ...]
    coverage: CoverageReport
    diagnostics: tuple[Diagnostic, ...]
    provenance: Provenance
    extensions: Mapping[str, object]
```

所有可争议事实使用等价于下面的包裹结构保存来源，而不是裸值覆盖：

```python
@dataclass(frozen=True)
class Fact(Generic[T]):
    value: T | None
    status: Literal["known", "unknown", "conflict"]
    source_kind: Literal[
        "semantic_tir", "lowering_checkpoint", "generated_cuda",
        "binary_metadata", "runtime_query", "user_override"
    ]
    source_ref: SourceRef
    extractor_version: str
    confidence: Literal["exact", "conservative", "heuristic"]
```

`extensions` 的 key 必须带命名空间，例如 `tilelang.sm90a.setmaxnreg_groups`；实验性
字段先进入 extension，经过多个 kernel 验证后再晋升为核心字段。这保证 Plan 不被
一次性冻结，也不会因任意字典失去可验证性。

### 4.1 身份、表达式与不变量

节点的 canonical `stable_id` 不能依赖 visitor 的偶然遍历序号。v1 使用
`kernel specialization + region path + structural fingerprint + output index` 构造；
`op_003` 一类短 `id` 只作为人类可读的当前快照编号，不作为跨 pass/版本 join key；
规范化、phase grouping 和 TileSight lowering 只能保存旧 id 的映射，不能悄悄换掉
身份。

shape、extent、offset 和 work 可以是符号表达式。Plan 至少保留规范化文本、dtype、
free variables 和原始 source ref；不能因为暂时无法求值就用 `None` 丢弃表达式。

v1 必须满足以下不变量：

1. 每个 executable IR node 恰好对应 decoded primitive、graph fragment 或 opaque node；
2. 每个 edge 的两端存在，跨迭代边显式携带 distance；
3. opaque node 保留已知输入、输出、副作用和 region 拓扑；
4. `fixed` order 必须有程序或 lowering 证据，遍历顺序不构成证据；
5. semantic 与 physical fact 冲突时两者都保留并生成 diagnostic；只有消费物理启动
   参数时才选择 physical fact；
6. 缺少 topology 必需事实时不调用 scheduler；缺少 timing 时可返回结构结果，但不得
   返回伪精确时间。

### 4.2 `ProgramGraph`

```python
@dataclass(frozen=True)
class ProgramGraph:
    values: tuple[Value, ...]
    operations: tuple[PrimitiveOp, ...]
    edges: tuple[GraphEdge, ...]
    regions: tuple[Region, ...]
    entry_region: str
```

`Value` 采用 buffer-SSA 风格的版本标识，而不只是 buffer 名称：

```python
Value(
    id="scores@kv",
    storage="scores",
    version="kv",
    shape=(128, 128),
    dtype="fp32",
    scope="fragment",
    slice=...,                 # 可选的逻辑 region
    source_ref=...,
)
```

`PrimitiveOp` 不要求归入某个 whole-kernel family：

```python
PrimitiveOp(
    id="score_softcap_tanh",
    opcode="tir.tanh",        # 稳定 canonical name；未知时保留原 op name
    category="sfu",           # 可空；是 cost 路由提示，不是算法分类
    inputs=("score_scaled",),
    outputs=("score_tanh",),
    region="kv",
    work=SymbolicWork(...),
    attrs={...},
    source_ref=...,
    decode_status="decoded",
)
```

`GraphEdge.kind` 至少覆盖：

- `data`：value producer → consumer；
- `control`：显式程序顺序、barrier 或事件依赖；
- `carry`：跨迭代状态依赖，带 `distance`；
- `alias` / `effect`：无法安全 SSA 化的别名和副作用顺序；
- `acquire_release`：pipeline slot/token 的占用区间。

`Region.kind` 至少覆盖 `sequence`、`parallel`、`periodic`、`conditional` 和
`opaque`，允许递归嵌套。periodic region 记录 loop extent、pipeline stages、
迭代变量和边界条件，但不提前存 TileSight 对象。

### 4.3 未知节点的处理

IR 树是可完整遍历的，但“能捕获一个节点”不等于“已经知道它的 cost”。遇到
未知 op 时：

1. 保留 stable id、原始 op 名、输入输出、所在 region、控制和数据边；
2. `decode_status="opaque"`，记录版本和 source reference；
3. topology coverage 仍可为完整；
4. 如果没有 cost provider，则 timing coverage 不完整，禁止给出伪精确 latency；
5. 允许用户或后续 decoder 注册该 op，再增量重跑，而不是重建全套 schema。

这使“没识别 softcap 中某个新 intrinsic”退化成一个明确的 cost 缺口，而不是把
整个 attention graph 判为无效。

### 4.4 `ScheduleIntent`

它只记录源码/TIR 明示的约束和自由度：

```python
ScheduleIntent(
    actors=(...),
    periodic_regions=(...),
    phase_occurrences=(...),       # iteration/window offsets
    resource_orders=(
        ResourceOrder("tma", phases=(...), mode="fixed"),
        ResourceOrder("tensor", phases=(...), mode="free"),
    ),
    pipeline_buffers=(...),
    state_carries=(...),
)
```

`mode` 应区分 `fixed`、`partial` 和 `free`。没有证据时不能把当前遍历顺序当成
编译后的固定 resource order；否则 best/worst II 搜索会被无意关闭。

### 4.5 `PhysicalFacts` 与 `RealizedScheduleFacts`

`PhysicalFacts` 保存 lowering 后才能确认的事实：

- physical threads / warps / cluster；
- static/dynamic shared memory；
- 每个 thread group 的寄存器分配；
- occupancy 上限及限制来源；
- persistent physical grid；
- binary/source/checkpoint provenance。

`RealizedScheduleFacts` 保存编译结果暴露的真实顺序和同步模式，例如 TMA issue
次序、WGMMA wait/commit group、barrier producer/consumer 关系。它与模型搜索出的
`ScheduleWitness` 不是同一个对象。

## 5. 从 TileLang 抽取 graph

### 5.1 解析边界

第一来源是 `kernel.get_tir(...)` 得到的高层 TIRX `PrimFunc`：

- `Evaluate(Call)` 和 TileLang `TLOpBuilder` 恢复 GEMM、copy、reduce、fill 等
  tile-op；
- `For + BufferStore/BufferLoad + expression tree` 恢复 elementwise、cast、
  exp/tanh、比较、select 和索引变换；
- loop、block 和 annotation 恢复 region、并行结构和 schedule intent；
- buffer allocations/scopes/regions 恢复 value 和 storage relation。

实现不是逐行读取 `PrimFunc.script()`，而是对真实 IR node 做完整 visitor，再由
版本化 decoder registry 识别特定结构。`script()` 只用于 snapshot 和诊断。

第二来源是 lowering checkpoint、generated CUDA 和 cubin metadata，只负责高层
TIR 无法保证的物理事实。例如 TileLang Hopper lowering 可能把逻辑 128 threads
改成 256-thread producer/consumer warp specialization，并引入非均匀
`setmaxnreg`；这种事实不应从高层参数猜测。

v1 的正式边界如下。判断标准不是“哪个地方更方便解析”，而是“哪个 checkpoint
第一次把该事实变成编译器承诺”。

| 信息 | 权威来源 | v1 行为 |
| --- | --- | --- |
| buffer、shape、dtype、scope、逻辑 grid/thread intent | semantic TIR | 直接建图并保留符号表达式 |
| loop/region、显式 pipeline stages、tile-op、标量表达式、数学依赖 | semantic TIR | structure/dataflow 两遍抽取 |
| TIR 中显式的 barrier/event/顺序 annotation | semantic TIR | 作为 schedule constraint，附 source ref |
| lowering 新增的 physical block、producer/consumer 分组 | lowering checkpoint / generated CUDA | 版本化 pattern extractor enrichment |
| 每组 `setmaxnreg`、WGMMA SS/RS、commit/wait、lowered barrier 顺序 | generated CUDA / SASS | 作为 physical 或 realized schedule fact |
| 最终 static/dynamic SMEM、binary register metadata、cluster 属性 | binary metadata / runtime query | 作为最终物理资源事实 |
| resident CTA/SM | 由最终资源事实和设备限制推导 | 单独的 derived occupancy，记录限制来源 |
| primitive latency、throughput、memory service | architecture calibration | 只在 cost binding 时使用，不进入 Plan |
| best/worst order、II、phase offset | TileSight solver | 只进入 witness/result，不反写 Plan |

三个边界规则需要特别强调：

1. semantic TIR 中的 `threads=128` 是逻辑 launch intent；如果 lowering 生成 384-thread
   CTA，二者不是互相覆盖的同一字段；
2. generated CUDA 的 pattern extractor 可以部分成功。已识别事实照常保留，未识别
   部分产生 diagnostic；不能因一个 pattern 变化丢掉整份 Plan；
3. 动态 warp issue、shared scheduler 仲裁和某个 model-best order 的物理可达性，若
   编译产物没有证据，就保持 unknown。adapter 不通过一次目标 kernel 测量反填它。

冲突选择规则是：语义问题消费 semantic fact，物理 occupancy/launch 问题消费最终
physical fact；报告同时展示冲突链。`user_override` 不静默覆盖事实，只新增最高优先级
的显式假设并进入结果 provenance。

### 5.2 两遍构图

建议采用两遍而不是边遍历边猜 whole-kernel 模式：

1. **structure pass**：创建 regions、operations、buffer accesses、effects 和
   source refs；所有节点包括 unknown 都进入 census；
2. **dataflow pass**：按 region/loop 规则做 value versioning，生成 data、carry、
   alias/effect、control 和 acquire/release edges。

decoder registry 的输出单位是 primitive node 或局部 graph fragment：

```python
decoder_registry.register("tl.tileop.gemm", decode_gemm_call)
decoder_registry.register("tl.tileop.copy", decode_copy_call)
expression_registry.register("tir.tanh", decode_tanh)
expression_registry.register("tir.Select", decode_select)
```

不建立 `decode_attention_kernel()` 作为必经入口。

## 6. 从 `ProgramGraph` 到 TileSight DAG

`GraphToDAGLowerer` 针对每个 periodic region 执行机械转换：

| `ProgramGraph` | TileSight scheduler IR |
| --- | --- |
| schedulable primitive/group | `Phase` |
| data/control/carry edge | `Dependency` + iteration distance |
| acquire/release + capacity | `TokenBuffer` |
| fixed/partial/free order | fixed order 或搜索空间 |
| work descriptor | cost request |

并不是每个标量表达式都必须成为独立 phase。phase formation 是一个显式、可替换
的 grouping pass：只有需要独立资源、依赖或 overlap 边界的 primitive 才拆开；
其余相邻 pointwise op 可以形成一个 fused phase，但原始 primitive graph 仍保留，
便于换 grouping policy。

### 6.1 cost binding，不是 per-oracle parser

我们不为 TileSight 每个 oracle 重写一套 TileLang 解析器，也不在 calibration 前
增加独立 `CostSubjectExtractor`。`AnalysisPlanBundle` 是 DAG lowering 和 cost binding 的
唯一事实源：

```text
TileLang/CUDA fact extractors -> AnalysisPlanBundle
                                  /          \
                                 v            v
                       TileSight DAG     workload components
                                              |
                                      CostBindingPlan
                                              |
                                  component CostEvidence
                                              |
                               per-phase cost composition
                                              |
                                      TileSight CostOracle
```

Workload component 把基于统一事实的 recognition、key building、calibration decoding 和
cost proposal 放在同一个版本化组件中：

- `wgmma_dependency_chain/v1`；
- `tma_periodic_resource_bundle/v1`；
- `online_softmax_chain/v1`；
- `resource_capacity/v1`。

多 phase workload 只是 calibration component 对既有 graph facts 的 binding，不是新的程序事实。
Component 产生 latency/resource service 等局部 evidence；oracle 内部的确定性 composer
组装单 phase `Timing`，TileSight 随后才计算跨 phase overlap 和 II。全图上下文可用于
cache reuse、producer/consumer 重叠和 active-SM context，但它不要求 graph 先被命名为
attention。

Component registry 支持显式注入和 Python entry-point 延迟发现，并按 schema、fact
version、target capability 和稳定 priority 确定性解析；重复/并列实现不使用 import
order 覆盖。Registry 由可变 catalog 冻结成本次分析的不可变 snapshot；workload component
与 evidence-to-model backend bridge 使用不同的 entry-point group，因此增加求解后端不要求
component 重新解析 graph。当前数据类型、冲突规则和扩展方式见
[架构与工作流程](../../architecture-workflow-cn.md)，校准约束见[校准指南](../../calibration-guide-cn.md)。

## 7. softcap attention 如何被消费

对带 softcap 的 kernel，generic 路径可以直接得到：

```text
load_K ───────────────┐
                      v
QK_MMA -> scale -> divide -> tanh -> multiply -> mask -> online_reduce
                                                          |
load_V ───────────────────────────────────────────────────┤
                                                          v
                                                rescale_O -> PV_MMA
```

其中循环状态仍由 carry 表达：

```text
online_reduce(i).done -> online_reduce(i+1).start
PV_MMA(i).done        -> rescale_O(i+1).start
```

消费过程如下：

1. graph lowerer 把 QK/PV 绑定到 tensor phase；
2. scale/divide/multiply/mask 绑定到 CUDA-core phase；
3. tanh 绑定到 SFU phase；
4. data/carry edges 和 pipeline buffer 变成 DAG 约束；
5. TileSight 搜索合法 resource order 和最短 II；
6. 若有 boundary/grid 信息，再组合整核 latency。

这条链完全不要求输出 `AttentionForwardView`。新增 softcap 后，graph 只多出几个
primitive 和相应 cost；原有 QK、online state、PV 的拓扑保持有效。

## 8. 可选 composite view 和 specialized adapter

复合语义仍然有价值，但角色必须收窄：

- 生成可读报告；
- 选择更精细的 cache/reuse policy；
- 判断是否满足作者 FA3/FA4 专用 adapter 的精确模板；
- 在证据充分时提供领域特定 shape/causal/GQA 参数。

建议的 view 是对 graph id 的引用：

```python
AttentionLikeView(
    qk_op="op_qk",
    score_path=("scale", "divide", "tanh", "multiply", "mask"),
    normalization_region="online_reduce",
    pv_op="op_pv",
    state_carries=("running_max", "running_sum", "output_accumulator"),
    evidence=(...),
    confidence=...,
)
```

它不应宣称完成了普适的 attention 分类学。多个 matcher 可以产生重叠 view；
specialized adapter 必须做严格 eligibility validation。模板不匹配时返回
`not_applicable`，然后继续走 generic DAG，而不是报整个 kernel 不支持。

## 9. DAG 与 FA3 的受控比较

### 9.1 测例

使用作者仓库官方 `tilesight.tilesight_new_api.examples.fa3`：

```text
shape          B=1, H=32, S=2048, D=128, causal
tile           128 x 128
KV stages      2
work grid      16 x 32 x 1 = 512 work tiles
physical grid  132 persistent CTAs on H200_SXM microbench profile
threads        256
```

复现实验：

```powershell
..\TileSight_author\.venv\Scripts\python.exe `
  experiments\compare_fa3_generic_dag.py `
  --tilesight-python-path ..\TileSight_author `
  --output artifacts\fa3-generic-dag-comparison.json
```

### 9.2 三种结果不能混为一个数字

| 路径 | cost 来源 | 结果范围 | 结果 |
| --- | --- | --- | ---: |
| 官方 frontend → generic DAG | example 中手填的说明性 `Timing` | 一个 steady KV iteration 的 II | 84.000 ns |
| FA3 primitive costs → periodic DAG | H200 microbench + 工作量模型 | 同一 steady KV iteration 的 II | 1404.145 ns |
| FA3 专用整核 adapter | 同一组 FA3 primitive costs + boundary + persistent scheduler | kernel body / 含 launch total | 63.792 / 65.792 µs |

`84 ns` 与 `65.792 µs` 的巨大差别不是“DAG 比 FA3 错了约 783 倍”：

- 前者是一个内层迭代的 II，后者是完整 grid latency；
- 官方 example 明确把 phase timings 写成说明性常量；
- 专用 FA3 adapter 不消费这些常量，而是从 shape、tile、work 和 architecture
  重新建立 cost。

### 9.3 对齐 cost 和范围后的结果

使用 FA3 审计模型生成的同一组 primitive cost 后：

```text
periodic DAG best II       = 1404.1453635845912 ns
periodic DAG worst II      = 1404.1453635845912 ns
FA3 selected inner II      = 1404.1453635845912 ns
差异                        = 0 ns / 0%

resource lower bound       = 1404.1453635845912 ns
recurrence lower bound     =  753.5046359861219 ns
credit lower bound         =  753.5046359861219 ns
orderings explored         = 2
```

这说明 generic periodic DAG 足以承担 FA3 的 CTA 内 steady-state scheduling；
“先识别为 attention”不是求 II 的必要条件。

专用 FA3 adapter 另外完成了：

```text
critical path              = 4 work tiles / 34 KV iterations
prologue                   = 16.820904 µs
steady                     = 42.124361 µs
epilogue                   =  4.846360 µs
kernel body                = 63.791625 µs
launch                     =  2.000000 µs
total                      = 65.791625 µs
scheduler                  = dynamic_persistent_sectioned_lpt
```

当前 TileSight generic `model_native` 在 `physical_grid < work_grid` 时不会自行推断
persistent scheduler，所以**现在还没有一个可与 65.792 µs 直接比较的 generic
full-latency 数字**。这不是 DAG 表达能力缺口，而是通用 region/grid composer
尚未接入以下信息：

- Q load、首次串行 fill 和 normalize/store 等边界 region；
- 每个 q-block 的 KV iteration 数；
- persistent work tile 到物理 CTA 的分配；
- critical-SM makespan 和 causal swizzle。

如果直接复用 FA3 专用 composer，当然会得到相同结果，但这不能证明通用设计。
下一阶段的有效验收是：只从 `ProgramGraph + ExecutionDAGPlan + PhysicalFacts`
构造通用边界与 persistent grid，在不调用 FA3 adapter 的情况下复现该结果。

## 10. 建模范围和结果标签

每个 `ModelResult` 必须带 `estimate_scope`：

| scope | 含义 |
| --- | --- |
| `periodic_inner_ii` | 单个 periodic region 的 steady-state II |
| `work_unit_region` | 一个 CTA work unit 的 first/steady/drain |
| `grid_model_optimistic_bound` | 给定 occupancy/grid policy 的整核模型乐观界；不自动声称物理可达 |
| `compiled_schedule_estimate` | 加入 realized schedule/physical facts 后的实现估计 |
| `measured` | CUPTI ground truth |

同时记录：

- cost profile 和版本；
- resource order 是 fixed、searched best、searched worst 还是 realized；
- occupancy 来源；
- generic 或 specialized adapter；
- missing/assumed facts；
- topology、timing 和 full-latency 三种 coverage。

这样不会再把内部 II、单 CTA latency、full-grid body 和含 launch total 放在同一列
直接比较。

## 11. v1 七阶段实施与阶段验证

本轮目标是先完成三个代表 case 的纵向闭环。所谓“稳定 lowering”在 v1 只表示通过
这些 contract case，**不表示已经覆盖 TileOps 全仓**。真正的 corpus-complete
decoder/lowering 稳定性必须在下一轮全仓 census 后才能声明。

### 11.1 当前实现状态（2026-08-25）

| 阶段 | 状态 | 已有证据 | 尚未越过的边界 |
| --- | --- | --- | --- |
| 1 Plan 形式 | 完成 v1 contract | stable identity、provenance、extension、validation tests | schema 仍允许增量演进，不承诺字段永久冻结 |
| 2 抽取边界 | 完成 v1 contract | semantic/physical 分源、partial coverage、冲突诊断 | 更深的 cubin/SASS realized-order 恢复按需增加 |
| 3 graph/cost | 完成三个切片 | unknown 保留、依赖/carry、exact/fallback/missing cost | calibration corpus 尚不完备 |
| 4 TileSight lowering | 完成三个切片 | id 双向映射、finite/periodic、4/7 order contract | 尚未通过 TileOps 全仓 lowering census |
| 5 公共入口 | 已实现 | `profile_tilelang_kernel` + structured incomplete/outcome | persistent full-grid composer 仍需更多通用 case |
| 6 纵向闭环 | 已完成结构闭环，数值闭环范围见下文 | GEMM、elementwise/reduction、softcap Attention 均走公共入口 | Attention 双-WG actor/order 仍使用显式审计事实，未全自动恢复 |
| 7 交付审计 | 完成 v1 | 本地 33 tests（4 个真实 TileLang case skip）、远端真实环境 33/33、文档与 cleanup ledger | 全仓 corpus 是下一阶段，不在 v1 冒充完成 |

“Attention 已闭环”需要分成两句话理解：自动路径已经从真实 TIR 恢复 softcap graph、
选择 periodic region、lower 并求解；锁频 H200 的双 consumer-WG 数值实验则已经用本地
calibration 和同一 DAG scheduler 验证 order envelope，但 actor 分工是从编译产物人工
审计后显式提供的。v1 不把这两条证据拼接成“已全自动准确预测”。下一阶段 extractor
要把这项显式事实变成可版本化、可诊断的自动输入。

### 阶段 1：定稿 Plan 形式

- 落实 `ProgramGraph + ScheduleIntent + optional physical enrichment` 的分层 schema；
- 实现 stable id、symbolic expression、`Fact` provenance、unknown/extension 和版本字段；
- 明确 timing、TileSight object、solver witness 不进入 Plan。

阶段验证：schema round-trip；节点重排不改变 stable identity；unknown op 的输入输出、
region 和边仍完整；非法 dangling edge、无证据 fixed order 和事实冲突均能诊断。

### 阶段 2：定稿并实现抽取边界

- semantic TIR 只负责程序语义与显式 schedule intent；
- lowering/CUDA/binary extractor 只补充第一次在该层确定的物理/实现事实；
- occupancy 是带来源的派生结果；partial extraction 不阻断 semantic graph。

阶段验证：以现有 Hopper GEMM 为 golden case，同时保存 logical 128 threads 与
lowered physical block，恢复 warp specialization、非均匀寄存器和 occupancy；删去任一
CUDA pattern 时只产生局部 unknown，不破坏其余 Plan。

### 阶段 3：完善 primitive graph 与 cost resolution

- structure/dataflow 两遍构图；
- buffer SSA、RAW/WAR/WAW、carry、effect、token/credit；
- workload component 在同一 graph/physical facts 上建立 calibration binding，missing required
  fact/key 显式 incomplete。

阶段验证：GEMM、elementwise/reduction、softcap Attention 都不需要 whole-kernel
family；softcap 只增加局部 primitive/edge；相同 WGMMA workload 在 GEMM/QK/PV 中
复用同一 component/key schema。

### 阶段 4：稳定 lower 到 TileSight new API

- 显式 phase formation；
- dependency、iteration distance、buffer credit 和 fixed/partial/free order 转换；
- 输出正反向 id map，使 schedule witness 能追溯到 Plan node。

阶段验证：先以阶段 6 的三个 case 和 synthetic 4/7 order case 作为 v1 contract；
TileOps 全仓扫描、decoder 并集和大规模 lowering coverage 放到下一阶段。完成后只能
声称“v1 vertical slice stable”，不能声称“TileOps-complete”。

### 阶段 5：统一用户入口与结果语义

- 用户只提供 concrete TileLang kernel、参数和 architecture；可选提供 override；
- 串联 census、decode、enrich、validate、cost bind、lower、solve；
- `ProfileOutcome` 返回 scope、order envelope/fixed estimate、witness、coverage、
  assumptions、diagnostics 和 provenance。

阶段验证：默认结果不取 best/worst 中点；未证明物理可达时使用
`model_optimistic_bound` 标签；缺少 cost 或 topology 时返回结构化 incomplete，而非
异常退出或伪造数字。

### 阶段 6：三个纵向 case 闭环

- GEMM：真实 TIR + physical enrichment + workload calibration + TileSight DAG + CUPTI；
- elementwise/reduction：验证非 GEMM primitive、effect/carry 与 incomplete cost 路径；
- Attention 自动路径：验证 softcap、carry、periodic region 和 generic DAG lowering；
- Attention 数值控制实验：用显式审计的双 consumer-WG facts 验证 fixed tensor order、
  free compute order 和 persistent composition。

阶段验证：三类 semantic case 均从同一公共入口运行并输出可追溯 outcome；双-WG
Attention 数值控制实验复用同一 Plan/lowering/outcome contract，但 physical actor facts
当前是显式输入。已有数值结果进入回归，Attention 的 best order 只标作模型乐观界。
它的物理可达性需要修改 kernel 做受控 replay，是独立 open question，不阻塞 adapter v1。

### 阶段 7：交付审计与下一轮 corpus 扩展

- 清除 whole-kernel legacy bridge、固定 phase-ns fallback 和误导性死代码；
- 更新文档、CLI、示例、测试和 provenance；
- 固化下一阶段 TileLang official tests/examples + TileOps 全仓 census 流程。

阶段验证：本地 CPU tests 与远端真实 TileLang vertical tests 全部通过；生成
decoder/primitive/calibration/lowering coverage 报告和 backlog。下一阶段再按出现频率与
critical-path 优先级扩展，而不是在 v1 前置穷举全仓。

下一阶段的 full-repo census 必须逐 concrete specialization 运行，而不是只对 Python
文件做文本检索。每条 manifest case 至少记录：factory/参数/target、TIR 与 generated
CUDA hash、census op 并集、decoder coverage、opaque signature、cost-key coverage、
physical extractor coverage、lowering/solve 状态和 diagnostic。聚合报告输出四张 backlog：

1. 未识别 semantic component；
2. 已识别但无法形成依赖/region 的 component；
3. graph 可 lower 但缺 cost calibration 的 primitive key；
4. semantic graph 完整但缺 physical/realized schedule 的 pattern。

准入顺序按“出现频率 × 是否在 critical path × 是否阻断 lowering”排序。任何新 decoder
都先加入最小 reproducer 和 unknown-preservation 回归，再扩大扫描；不能通过跳过失败
case 来提高 coverage 数字。

## 12. 验收标准

1. 调 generic DAG 不需要 `kernel_family="attention"` 或 `gemm`；
2. TIR 中每个 executable node 都进入 census，unknown 不会从拓扑消失；
3. 加入 softcap 不修改已有 QK/PV/online-softmax decoder；
4. 同 cost 下 generic DAG 与 FA3 inner II 数值一致；
5. generic persistent composer 能独立表达 Attention full-latency 组成，并明确标注仍
   使用的 boundary fallback；
6. best/worst schedule 与编译后 realized schedule 能同时保存而不互相覆盖；
7. 每个数字都有单位、scope、cost/occupancy provenance 和 coverage；
8. specialized matcher 失败时自动退回 generic，不丢失分析结果。

## 13. 建议 review 重点

希望 review 优先挑战以下问题：

1. buffer-SSA、alias/effect 和跨迭代 carry 是否足以无损表达 TileLang TIR；
2. phase grouping 应属于 graph normalization 还是 DAG lowering；
3. `fixed/partial/free` resource order 是否还缺少更一般的偏序约束；
4. workload component 只消费统一 facts 时，是否仍可能通过过宽 graph pattern 重新引入
   隐式 whole-kernel 分类；
5. generic persistent-grid composer 的最小输入是否足够，并且没有偷用 FA3 模板；
6. `ProgramGraph`、physical facts、model assumptions 和 witness 的边界是否清晰；
7. composite view 的 evidence/confidence/eligibility 是否能保证 generic fallback；
8. 当前 FA3 parity 实验还需要哪些独立 case，才能排除“同一实现路径自比较”。

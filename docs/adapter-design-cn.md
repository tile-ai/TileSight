# TileSight × TileLang 分析适配器设计方案（v0.2 草案）

> **文档定位（2026-08-25）：** 本文保留已经实现的 GEMM 纵向链路和历史设计依据；
> 新的规范性架构改为 graph-first，见
> [Graph-first TileLang → TileSight 适配器设计](graph-first-adapter-design-cn.md)。
> 两者冲突时，以 v0.4 implementation contract 为准：`ProgramGraph` 是必需事实层，generic DAG 是
> 默认分析路径，GEMM/Attention/FA3 等 composite view 和专用 adapter 均为可选层。

> 状态：首条真实 GEMM 已完成 TIR → Plan Bundle → new API → H100 CUPTI 纵向验证；
> schema v0.2 仍允许在扩展 TileOps corpus 时演进，不承诺冻结公开 API。
>
> 基线：TileLang `v0.1.12`（commit
> `2d63708c8ad57196051c4636a1167c5453c73a48`）；DeepStack `ae` 中的归档
> TileSight；作者新版 TileSight commit `48e4158`。
>
> 目标：把具体化后的 TileLang kernel 转换成稳定、可检查、允许增量 enrichment
> 的分析计划，再调用 TileSight periodic/native 或专用模型，得到带分析语义、
> 覆盖率、假设和来源记录的 `ProfileOutcome`。

本文先确定架构边界和最小数据契约，再以官方 GEMM 为第一条纵向链路。文中的
接口均为草案；真正实现时允许调整命名，但不应破坏以下核心约束：

1. 以 `kernel.get_tir(...)` 生成的高层语义 TIRX 为主要解析对象；
2. `KernelPlan` 保存前端中立的语义事实；周期调度和物理执行事实以独立可选层
   追加，不把三者设计成一个不可扩展的巨型固定对象；
3. TileLang 内部对象和 TileSight API 对象分别止步于两端的 compatibility
   boundary，不能进入公共 schema；
4. 必须区分“最短可实现 II/性能上界”和“已编译实现的 latency 估计”；
5. 未识别信息必须进入诊断与覆盖率，不能静默丢弃，也不能用 fallback 值
   伪装成已推断的物理事实。

参考资料：

- [TileSight 论文](https://arxiv.org/pdf/2607.22432)
- [DeepStack 中公开的 TileSight 源码快照](https://github.com/tile-ai/DeepStack/tree/ae/src/tilesight)
- [TileSight 作者新版仓库](https://github.com/Hamerlate/TileSight)
- [TileSight new API](https://github.com/Hamerlate/TileSight/tree/main/tilesight/tilesight_new_api)
- [TileLang v0.1.12](https://github.com/tile-ai/tilelang/tree/v0.1.12)
- [TileLang 官方 GEMM analyze 示例](https://github.com/tile-ai/tilelang/blob/v0.1.12/examples/analyze/example_gemm_analyze.py)
- [本仓库：TileSight new API 输入与 occupancy 审计](tilesight-new-api-input-audit-cn.md)
- [本仓库：H200 GEMM workload-DAG 验证](h200-gemm-workload-dag-validation-cn.md)

## 第一章：TileLang 编译流程与解析层选择

### 1.1 从 Python kernel 到设备代码

TileLang kernel 的 Python 写法不是最终执行程序，而是一段用来构造、具体化编译器 IR 的 DSL/元程序。一个简化后的 CUDA 编译路径如下：

```text
TileLang Python kernel factory
    │  specialization: shape、tile size、num_stages、threads、dtype ...
    ▼
kernel.get_tir(**specialization)
    ▼
高层 TIRX PrimFunc / IRModule
    │  仍保留 tl.tileop.gemm、copy、reduce 等语义
    ▼
BindTarget / MaterializeKernelLaunch / Simplify / PipelinePlanning
    ▼
InjectSoftwarePipeline / LayoutInference
    ▼
LowerTileOp
    │  高层 tile-op 被展开为硬件相关 intrinsic
    ▼
后续合法化、向量化、存储重写、线程同步、Host/Device 拆分
    ▼
CUDA / HIP 源码与二进制
```

TileLang 的 CUDA pass pipeline 明确在 `PipelinePlanning`、`InjectSoftwarePipeline` 和 `LayoutInference` 之后执行 `LowerTileOp`。因此，`LowerTileOp` 是一个重要分界点：它之前仍能看到 GEMM、copy、reduce 等高层语义；它之后看到的更多是 `ptx_mma`、`cp.async`、`ldmatrix`、barrier 等硬件指令。具体顺序可见 [TileLang CUDA pipeline](https://github.com/tile-ai/tilelang/blob/v0.1.12/tilelang/cuda/pipeline.py)。

`get_tir(...)` 在这里承担“展开并具体化 kernel”的作用。它会执行必要的 Python 元编程，根据传入配置生成一个有类型、有作用域、有控制流结构的 `tvm.tirx.PrimFunc`。它不是完整的设备代码生成步骤，但已经把“如何构造 kernel”的 Python 程序变成了“这个特定 kernel 是什么”的编译器数据结构。

### 1.2 `PrimFunc` 在 TVM/TileLang 中的作用

`PrimFunc` 是张量程序的函数级 IR 单元。对适配器有用的内容主要包括：

- 函数参数和 `buffer_map`：输入输出 buffer、shape、dtype；
- `body`：由 `For`、`IfThenElse`、`SeqStmt`、`BufferStore`、`Evaluate(Call)` 等节点组成的完整语法树；
- buffer 分配：shape、dtype、memory scope；
- 循环属性：串行、并行、线程绑定、范围和 annotations；
- 高层 TileLang 调用：如 `tl.tileop.gemm`、`tl.tileop.copy`、`tl.tileop.reduce`；
- 普通算术表达式：如 `Add`、`Div`、`Max`、`Min` 和 `BufferLoad`；
- 函数、block、loop 和 op annotations。

因此，我们不是解析 `PrimFunc.script()` 打印出来的字符串，也不是“逐行读代码”。实现应遍历真实节点类型和字段；`script()` 只用于人类查看、测试快照和失败诊断。

### 1.3 官方 GEMM 的真实高层 IR 形态

在 TileLang v0.1.12 中，对官方 analyze GEMM 调用：

```python
kernel.get_tir(
    block_M=128,
    block_N=128,
    block_K=32,
    num_stages=3,
    thread_num=128,
    enable_rasteration=True,
)
```

得到的高层 TIRX 具有以下关键结构：

```text
PrimFunc
└── blockIdx.x: thread-binding loop, extent = 8
    └── blockIdx.y: thread-binding loop, extent = 8
        └── threadIdx.x: thread-binding loop, extent = 128
            └── root SBlock
                ├── alloc A_shared[128, 32]  float16  shared.dyn
                ├── alloc B_shared[128, 32]  float16  shared.dyn
                ├── alloc C_local [128,128]  float32  local.fragment
                ├── alloc C_shared[128,128]  float16  shared.dyn
                ├── rasterization annotation
                ├── tl.tileop.fill(C_local)
                ├── serial K-loop, extent = 32, num_stages = 3
                │   ├── tl.tileop.copy(A region → A_shared)
                │   ├── tl.tileop.copy(B region → B_shared)
                │   └── tl.tileop.gemm(
                │           A_shared, B_shared, C_local,
                │           M=128, N=128, K=32, transpose_B=True)
                ├── tl.tileop.copy(C_local → C_shared)
                └── tl.tileop.copy(C_shared → C region)
```

这里的 tile-op 以 `Evaluate(Call)` 的形式存在，op 名是 `tl.tileop.*`。普通 elementwise 则不一定有同名 tile-op；例如 cast/clip/divide 常表现为 parallel `For`、`BufferStore` 和算术表达式节点的组合。也就是说，decoder 至少需要两类路径：

```text
Evaluate(Call) + TileLang tile-op builder
    → Matmul / Copy / Reduce / Fill / Atomic / ...

For + BufferStore / BufferLoad + expression tree
    → Elementwise / scalar / index-compute group
```

TileLang 给 `tl.tileop.*` 注册了 `TLOpBuilder` 属性。它可以把通用 `Call` 的位置参数和 annotations 还原成具体的 `TileOperator` 对象。注册方式见 [`TIR_REGISTER_TL_TILE_OP`](https://github.com/tile-ai/tilelang/blob/v0.1.12/src/op/operator.h)。`TLOpBuilder` 很适合在某个 TileLang 版本的 decoder 内复用，但它是 TileLang 内部接口，不应泄漏到 `KernelPlan`。

这也给出了一个直接的维护性证据：v0.1.12 自带的旧 [`Analyzer.py`](https://github.com/tile-ai/tilelang/blob/v0.1.12/tilelang/tools/Analyzer.py) 仍匹配 `tl.copy`、`tl.gemm` 和 `AttrStmt(thread_extent)`，而上述官方样例的实际高层 IR 已经使用 `tl.tileop.copy`、`tl.tileop.gemm` 和 `For(kind=THREAD_BINDING)`。如果解析规则只依赖一组手写名称而没有 census、版本边界和回归用例，接口演进很容易表现为“分析成功但统计值为零”。本设计要求未知结构显式进入 coverage，正是为了避免这种静默失配。

### 1.4 为什么选择高层 IR，而不是 Python 源码或最终 CUDA

| 候选解析层 | 优点 | 主要问题 | 结论 |
| --- | --- | --- | --- |
| TileLang Python 源码/AST | 保留用户命名、辅助函数和原始配置 | kernel 是元程序；别名、闭包、Python `if/for`、helper、autotune config 都可能改变最终程序。只做 AST 分析相当于重新实现部分 Python 执行和 TileLang elaboration | 仅保留为 provenance，不作为主事实源 |
| `get_tir` 后的高层 TIRX | 已具体化；有类型、shape、buffer scope、循环树、tile-op 语义和 annotations | 某些布局/硬件选择尚未产生；仍可能有符号表达式 | **主要解析对象** |
| `LayoutInference` 后、`LowerTileOp` 前 | 能补充 layout、warp mapping 等信息，同时仍接近高层语义 | 需要接入编译 pass checkpoint；版本敏感度高于 `get_tir` | 后续可选 enrichment snapshot |
| `LowerTileOp` 后的低层 TIR | 硬件 intrinsic、barrier、实际访存细节更清晰 | 高层 GEMM/reduce/copy 语义已被拆散，重建成本高且易错 | 只做硬件细节校验或补充 |
| 最终 CUDA/HIP 文本 | 能看到物理线程、warp specialization、`setmaxnreg`、launch bounds | 版本敏感，且高层语义已经丢失 | 不作为语义入口；作为物理事实 enrichment |
| cubin / `CUfunction` metadata | 最接近实际资源配置；可查询 registers、SMEM 和 occupancy | 必须先完成编译，且与目标 GPU/工具链绑定 | implementation-aware 模式的高置信物理来源 |

高层 IR 的优势不是“格式更整齐”，而是它已经完成了语义展开和类型化。解析器能按节点种类和字段遍历，能够知道一个 op 位于哪个循环、读写哪些 buffer、受到哪些 annotation 约束，而不必从缩进、变量名或源代码风格中猜测。

### 1.5 主快照、补充快照与编译产物

语义解析和物理 enrichment 使用不同 checkpoint；第一阶段只强制生成第一个：

| checkpoint | 用途 | v0 要求 |
| --- | --- | --- |
| `semantic_tir` | `get_tir` 直接得到的高层语义 IR；用于 census、语义 decode 和主 `KernelPlan` | 必需 |
| `pre_lower_tileop` | `LayoutInference` 后、`LowerTileOp` 前；补充 layout、warp mapping 等 | 可选，后续接入 |
| `lowered_tir` | 硬件 intrinsic、barrier、线程/访存细节 | 可选，进入物理 extractor，不进入语义组件并集 |
| `generated_device_source` | CUDA/HIP 中的 launch bounds、warp specialization、显式 register allocation | implementation-aware 模式可选 |
| `binary_metadata` | cubin/hsaco 的 registers、static/dynamic SMEM、cluster 等 | implementation-aware 模式可选 |
| `compiled_function` | 通过 CUDA/driver occupancy API 查询最终 residency | 有 GPU/runtime 时的最高优先级校验来源 |

不同 checkpoint 的节点并集必须分别统计。否则 `tl.tileop.gemm` 与它 lowering
后的一组 PTX intrinsic 会被误认为同一层的两个独立组件。后层只能追加
`PhysicalLaunchFacts`，不能覆盖前层已经确认的数学语义和数据依赖。

## 第二章：两端的信息契约

### 2.1 IR 能提供什么，以及以什么形式提供

| 信息 | IR 中的形式 | 例子或用途 |
| --- | --- | --- |
| 函数签名 | `PrimFunc.params`、`buffer_map`、function attrs | 输入输出角色、全局 shape、dtype |
| buffer | `Buffer`、`MatchBufferRegion`、alloc buffers | shape、dtype、scope、strides、offset |
| 控制拓扑 | `SeqStmt`、`For`、`IfThenElse`、block 嵌套 | 顺序、循环层次、条件和包含关系 |
| launch | `For(kind=THREAD_BINDING)` 及 thread tag | `blockIdx.x/y/z`、`threadIdx.x/y/z` 的 extent |
| 软件流水线 | loop annotations | `num_stages`、pipeline 顺序等 |
| TileLang 高层 op | `Evaluate(Call(op="tl.tileop.*"))` | GEMM、copy、reduce、fill、atomic、transpose 等 |
| elementwise 语义 | `BufferStore` 的 value expression tree | add、mul、cast、max、min、exp、除法等 |
| 访存区域 | `BufferLoad`、`BufferStore`、`BufferRegion` 或 `TileOperator.GetAccessRegions()` | 构造 read/write 集合和依赖边 |
| 数据布局线索 | buffer shape/scope、region、layout annotations | tile shape、memory path、复用关系 |
| 调度线索 | block/loop/op annotations | rasterization、swizzle、cluster、async、MMA policy |
| 未知结构 | 节点类型、op 名、IR path、原始字段摘要 | 仍能保留它在完整树中的位置和邻接关系 |

IR 中的数值不总是普通 Python `int`。shape、extent、index 和 annotation value 可能是 `IntImm`，也可能是含 `Var` 的 `PrimExpr`。因此 adapter 应先保留表达式，再尝试在 specialization 环境中求值：

```text
IR value
    → normalized expression
    → optional constant value
    → model boundary 要求常量时再校验
```

这里还有一个重要区分：IR 树的**包含关系和语句顺序**总是可遍历的，但精确的**数据依赖关系**需要 read/write region。若某个未知 op 的访问区域和副作用都无法判断，它仍会保留在原位置，不过依赖分析只能把它当成保守的顺序屏障，不能宣称完整 DAG 已经恢复。

### 2.2 TileSight 的两代接口与 new API 分层

TileSight 仍不是一个“传入任意 TIR 即可自动分析”的完整前端。adapter 需要把
TileLang 事实转换成 TileSight 声明的数据结构。当前需要同时认识两代接口：

| 路径 | 输入 | 输出与语义 |
| --- | --- | --- |
| DeepStack legacy 单 op | `op_shape/tb_shape/wp_shape/stage/mem_levels/raster/arch` | `PipelineResult`，内部同时估 footprint、occupancy、wave 和 latency |
| new API `model_general_gemm(native_periodic)` | `GemmOpSpec + KernelIR + arch + options` | cost binding、PeriodicDAG、II envelope/witness、单 CTA 自然边界；不自行给完整 grid body |
| new API generic `model_native` | `KernelIR + RegionIR + arch + cost oracle + native options` | 递归 region、residency、整数 waves、tail、kernel body、一次 launch 和完整结果 |
| new API 专用 adapter | 经过严格模板校验的 `KernelIR`，例如 FA3/FA4 | 把 periodic II 代入源码特定的 prologue/steady/epilogue 与空间调度模型 |

new API 的重要概念不是一个更长的 GEMM 参数表，而是四种对象的分工：

```text
OpSpec
  数学问题：shape、dtype、算子语义

KernelIR
  launch、actor、phase、buffer、event dependency、carry、resource order

RegionIR
  prologue/body/epilogue、有限循环、周期轴和递归组合

CostOracle
  把 phase 的 bytes/FLOPs/engine 绑定为目标架构上的 Timing
```

`KernelIR.lower_periodic(...)` 产生 `PeriodicDAG`。scheduler 在合法的资源循环
顺序中选择 `periodic_best`、`periodic_worst` 或仅使用 `resource_ii`，并返回带
phase start 和 resource order 的 witness。generic `model_native` 再把单 work
unit 的 region cost 与 launch topology、residency 和 grid 组合。

FA3 的完整结果不是由通用 DAG 自动推出。作者另外实现了源码特定的空间模型：
先计算每个 Q block 的时间，再按 persistent scheduler 把 work item 分配给固定
SM workers，取 critical SM makespan。这个事实要求我们的公共抽象同时容纳
通用 region 和专用模型所需的扩展字段，不能把所有 kernel 强制压进一个固定
GEMM schema。

legacy `mem_levels` 和 new API 的具体 Python 类均属于 TileSight 版本边界，不应
原样进入公共 `KernelPlan`。公共层记录可读的数据流、执行域和依赖；bridge 再
生成当前版本需要的对象。

### 2.3 TileSight 所需信息与首选来源

| 信息 | 首选来源 | 置信度 | 处理原则 |
| --- | --- | --- | --- |
| 数学 shape/dtype/layout | semantic TIR 的签名、buffer、tile-op region | 高 | 多来源交叉校验 |
| CTA tile、K iterations、stage | tile-op 与 loop annotations | 高 | 无流水 annotation 时可用语义默认 `stage=1` |
| logical work grid | thread-binding loop 与全局/tile shape | 高 | 两种来源必须一致 |
| actor/phase | tile-op、copy、barrier、控制区间 | 中到高 | producer/consumer 角色需要保持 |
| phase work | access bytes、FLOPs、engine | 中到高 | 未知 intrinsic 不计为已知 work |
| dependency/carry | read/write region、event、barrier、循环距离 | 中到高 | 不从 AST 邻接猜 overlap |
| buffer lifetime/slots | allocation、pipeline annotations、acquire/release | 中 | 无法证明时保守，不虚构 capacity |
| resource order | 明确的软件顺序、barrier、lowered schedule | 中 | 未约束顺序在 achievable-bound 模式允许搜索 |
| logical warp tile / MMA family | TileLang policy resolver、layout checkpoint、target | 中到高 | 版本敏感逻辑隔离在 compatibility 层 |
| physical threads/warp groups | lowered TIR、generated CUDA | 高 | 不能用 semantic `threadIdx.x` 覆盖 |
| registers / thread group | 显式 `warpgroup_reg_alloc/dealloc`、binary metadata | 高 | 支持非均匀 producer/consumer 分配 |
| static/dynamic SMEM | allocations、generated source、binary metadata | 高 | 语义值和编译值分别保存并校验 |
| resident CTAs/SM | compiled function occupancy API；否则物理资源 resolver | 高到中 | 显式输入给 `model_native`，同时保存限制资源和来源 |
| scheduler/topology | source annotations、physical/work grid、cluster metadata | 中到高 | 区分 static、persistent、cluster/cooperative |
| target architecture | profile request 与 compiler target | 高 | 必须显式提供或从可信 target 读取 |

kernel 类型不要求用户显式指定。bridge 根据语义 op、region 和 launch pattern
选择 general GEMM、elementwise/reduce、generic native DAG 或专用 adapter。
用户必须提供 specialization 和 target；实现级分析还需要编译 checkpoint 或
明确选择 fallback policy。

### 2.4 Occupancy 不是一个统一的 new API 推断

当前 TileSight 有三类 occupancy 来源，必须在结果中区分：

1. `general_gemm` 根据估算的 SMEM、registers/thread 和 logical warps 调用
   `compute_occupancy`。作者新版对当前 GEMM 估为 2 CTA/SM；归档 legacy 公式
   曾估为 3 CTA/SM；
2. generic `model_native` 优先使用 `NativeModelOptions`，其次读取整数
   `LaunchIR.residency`；两者都没有时采用 1 CTA/SM，并明确标记
   `conservative_auto_fallback`；
3. FA3 等专用 adapter 可基于已经审计的源码模板固定 residency。

实际 TileLang Hopper GEMM lowering 产生 256 个物理线程，以及显式的
producer `24 registers/thread`、consumer `240 registers/thread`。由非均匀
register group 和 H100 容量可静态推出 1 CTA/SM；NCU 也确认限制资源是
register。这个信息不在 semantic TIR 的 logical 128-thread launch 中，所以
应由我们自己的 `PhysicalFactExtractor + OccupancyResolver` 提供，而不是要求
TileSight 从不完整的语义参数猜中。

推荐 fallback 链及 provenance 为：

```text
compiled_fact       (compiled function occupancy query)
  > enriched_fact   (explicit non-uniform register groups + arch limits)
  > compiled_fact   (uniform compiler register/SMEM metadata + arch limits)
  > model_estimate  (TileSight general footprint estimator)
  > conservative_fallback (model_native conservative value)
```

后两层可以用于上界或探索，但不能标记成“已编译实现的真实 occupancy”。

### 2.5 两种分析语义

同一个 kernel 至少需要两种明确命名的请求模式：

| 模式 | 允许的行为 | 结果含义 |
| --- | --- | --- |
| `achievable_bound` | 搜索合法 resource order 的最短 II；occupancy policy 独立记录 | periodic/CTA 范围内的最短时间界，不承诺复现某个已编译 kernel；若要声称 full-grid bound，必须另行证明 residency 假设 |
| `implementation_aware` | 固定已提取的软件顺序、物理 launch 和 residency；缺失关键事实则 partial/unsupported | 对这个编译实现的静态 latency 估计 |

不能用目标 kernel 的 NCU utilization 回填再声称预测；NCU/CUPTI 用于验证和
建立可迁移规则。编译 metadata 与 occupancy API 不是性能测量，可以作为
implementation-aware 输入。

## 第三章：以可扩展 Plan Bundle 为中心的设计

### 3.1 KernelPlan 是核心，但不是一个冻结的巨型 schema

`KernelPlan` 仍是最重要的可读抽象，但应被理解成一个版本化 envelope：核心只
保存跨前后端稳定的语义和拓扑，周期调度与物理执行是可选、可独立演进的扩展。
它不保存原始 TileLang `Call`、`TLOpBuilder` 对象或 TileSight Python 对象。

```text
SemanticKernelPlan                         必需
  math op / buffers / loop tree / RAW-WAR-WAW DAG
                  │
                  ├── SchedulePlan 可选
                  │     periodic loops / actors / phases / carries /
                  │     lifetimes / orders / recursive regions
                  │
                  └── PhysicalLaunchFacts  可选
                        physical threads / warp groups / registers / SMEM /
                        cluster / scheduler / occupancy
                                  │
                                  ▼
                       AnalysisPlanBundle
                         ┌────────┴────────┐
                         ▼                 ▼
                 TileSight lowerer    其他分析器/可视化/测试
```

三层记录之间只允许“追加和交叉校验”，不允许后层覆盖前层。例如 semantic launch
可以是 128 个逻辑线程，而 physical launch 是 lowering 后的 256 个线程；两个值
同时成立，代表不同层次。

边界按稳定性分为五层：

| 层 | 可依赖的对象 | 变化策略 |
| --- | --- | --- |
| TileLang frontend adapter | TIRX 节点、`tl.tileop.*` 名称、`TLOpBuilder`、特定 annotations | 随 TileLang 版本升级；通过 decoder capability 和兼容测试隔离 |
| semantic plan core | buffer、loop、operation、dependency、diagnostic、provenance | 最稳定；schema 升级需要 migration 或兼容读取 |
| schedule/physical enrichers | lowering checkpoint、CUDA/cubin metadata、TileLang policy | 插件化、按 compiler/target capability 版本化 |
| occupancy / policy resolvers | 物理 facts 与 arch limits | 纯计算层；输出必须含来源、限制资源和置信度 |
| TileSight lowerer/runner | `OpSpec/KernelIR/RegionIR/Options` 或 legacy 参数 | 随 TileSight 升级；不反向污染 decoder 与公共 plan |

公共 envelope 允许 `extensions: Mapping[str, VersionedSection]`。只有被两个以上后端
稳定消费的字段才提升到 core；TileSight 某个版本的临时字段保留在 lowerer 内，
避免为了追随 new API 演进而频繁冻结错误抽象。

### 3.2 这样做的收益

1. **形成可读的抽象层。** 人可以直接检查一个 kernel 被识别成哪些 buffer、loop、op 和依赖，不必阅读冗长 TIR 或 TileSight 参数数组。
2. **解耦两个仓库的升级。** TileLang 改 `Call` 参数或 builder 时，修改对应 decoder；TileSight 改函数签名或模型分类时，修改 bridge。两边不直接互相依赖内部对象。
3. **让错误可定位。** 问题可被划分为 semantic decode、periodic lowering、cost
   binding、occupancy resolution、grid makespan 或 model invocation，而不是都
   表现成一个错误 latency。
4. **支持增量扩展。** 新增 tile-op decoder、expression decoder 或 model adapter 不要求重写总流程。
5. **支持多种分析后端。** 同一 `KernelPlan` 可用于 TileSight、静态 FLOPs/bytes 统计、可视化、模型对比或未来的校准器。
6. **便于 golden test 和回归。** 可以分别固定 semantic、periodic、physical、
   TileSight input/witness 和 profile，准确判断升级改变了哪一层。
7. **支持缓存和复现。** 只要 kernel specialization、compiler commit、target 和 plan schema 相同，就能基于 structural hash 复用中间产物。
8. **保留未知信息。** 不能 decode 的节点仍以 `OpaqueOp`、未消费 annotation 或 census 记录存在，避免“程序能跑但结果不可信”。
9. **为组合 kernel/DAG 留出空间。** 单 GEMM 模型和多 op overlap 模型可以消费同一份 loop tree 与 dependency graph，不需要第二套前端。

### 3.3 Fact、estimate 与 fallback 必须可区分

所有会影响模型的值都应带 `source_kind`，至少区分：

```text
decoded_fact
enriched_fact
compiled_fact
user_assertion
model_estimate
conservative_fallback
```

resolver 返回的不只是一个整数，而是值、来源、限制条件、置信度和诊断。以
occupancy 为例，`resident_ctas_per_sm=1` 如果来自 compiled function query，和
来自 `model_native` 的保守默认值，数值相同但语义完全不同。structural hash 也
必须包含实际消费的 fact source 和 policy version。

### 3.4 解析原则

#### 全树 census，按结构 decode

adapter 不逐行解析，也不只搜索几个字符串。`IRCensus` 先完整遍历 IR，记录所有节点类型、call op、annotations、memory scopes 和上下文 pattern；`DecoderRegistry` 再按节点结构和 op name 分派具体 decoder。这样既能建立当前 corpus 中所有组件的并集，又不会把统计结果误当成语义解析结果。

#### 已知结构精确解析，未知结构显式保留

每个 decoder 只处理自己声明支持的结构，并返回带来源路径的强类型 operation。不能识别的 `tl.tileop.*`、annotation 或带副作用语句必须进入 `OpaqueOp`、coverage 或 diagnostics，不能静默跳过。未知纯表达式可以保留文本和拓扑位置；未知副作用节点在 DAG 中按保守 barrier 处理。

#### 不从遍历顺序猜依赖

operation 的 read/write region、loop scope 和 buffer identity 是依赖分析的事实来源。对同一 buffer 的 RAW、WAR 和 WAW 关系显式建边；只有缺少 region 信息时才退化为保守的程序顺序。这样得到的 DAG 才能继续用于融合与 overlap 分析。

#### 版本敏感逻辑集中隔离

`TLOpBuilder`、TileLang target-dependent instruction selection 和 warp partition policy 都属于版本敏感接口，只能出现在 TileLang compatibility/decoder 层。`KernelPlan` 不保存这些对象，只保存解析后的 `mma_type`、tile shape、region 和 provenance。

#### 语义解析与物理解析使用不同 registry

generated CUDA 不是逐行估算性能，而是按版本化结构 pattern 提取有限事实，例如
`__launch_bounds__`、producer/consumer 分支和
`warpgroup_reg_alloc/dealloc<N>`。pattern 只命中一部分时，已命中的事实与未命中
字段分别记录；不能因为一个新 intrinsic 未识别就丢掉它在物理控制拓扑中的位置。
若 `CUfunction`/binary metadata 可用，register、SMEM 和 occupancy 优先从结构化
runtime/metadata API 读取，源码 extractor 主要负责非均匀 thread-group 角色。每个
extractor 都以 compiler commit、target 和 pattern version 为兼容边界。

## 第四章：具体实现与暂定接口

### 4.1 第一条纵向链路

```text
官方 GEMM kernel
→ kernel.get_tir(specialization)
→ semantic IRSnapshot
→ census
→ decode
→ SemanticKernelPlan
→ periodic schedule enrichment
→ SchedulePlan + PeriodicLoopPlan + RegionTreePlan
→ optional lowering / CUDA / cubin extraction
→ PhysicalLaunchFacts + OccupancyEstimate
→ AnalysisPlanBundle validation
→ TileSight OpSpec + KernelIR + RegionIR + CostOracle
→ periodic II / witness
→ generic model_native（或明确选择的专用 adapter）
→ ProfileOutcome
```

在 `achievable_bound` 模式，physical enrichment 可以缺省，TileSight 可以搜索
最短合法 II；此时默认只对 periodic/CTA 范围作 bound 声明。若进一步输出 grid
makespan，必须把 occupancy policy 写入结果。在 `implementation_aware` 模式，
实际 order、physical launch 和 residency 是强约束，关键事实缺失时只能返回
partial/unsupported。

每一段都产生可单独检查的产物。模型失败不能抹掉已经完成的 census 和 plan；
coverage 不完整也不能伪装成成功的 latency。

### 4.2 组件接口

下面是边界示意，不要求实现逐字采用这些类名：

```python
class IRProvider(Protocol):
    def elaborate(self, case: "KernelCase") -> "IRSnapshot": ...

class CensusEngine(Protocol):
    def scan(self, snapshot: "IRSnapshot") -> "CensusReport": ...

class PlanGenerator(Protocol):
    def decode(
        self,
        snapshot: "IRSnapshot",
        census: "CensusReport",
        request: "ProfileRequest",
    ) -> "KernelPlan": ...

class PlanValidator(Protocol):
    def validate(
        self,
        plan: "KernelPlan",
        request: "ProfileRequest",
    ) -> "ValidationReport": ...

class PhysicalFactExtractor(Protocol):
    extractor_id: str

    def supports(self, artifacts: "CompilationArtifacts") -> bool: ...
    def extract(
        self,
        artifacts: "CompilationArtifacts",
        semantic_plan: "KernelPlan",
    ) -> "PhysicalLaunchFacts": ...

class OccupancyResolver(Protocol):
    def resolve(
        self,
        semantic_plan: "KernelPlan",
        physical: "PhysicalLaunchFacts | None",
        request: "ProfileRequest",
    ) -> "OccupancyEstimate": ...

class TileSightBridge(Protocol):
    def profile(
        self,
        bundle: "AnalysisPlanBundle",
        request: "ProfileRequest",
    ) -> "ProfileOutcome": ...
```

### 4.3 输入与 IR 快照

下面的类型用于说明字段边界，具体实现可用 dataclass、Pydantic 或等价 schema 工具。

```python
@dataclass(frozen=True)
class KernelCase:
    case_id: str
    kernel: object
    specialization: Mapping[str, object]
    target: str | None
    pass_config: Mapping[str, object]
    source_ref: str | None

@dataclass(frozen=True)
class Provenance:
    tilelang_version: str
    tilelang_commit: str | None
    target: str | None
    checkpoint: Literal[
        "semantic_tir", "pre_lower_tileop", "lowered_tir"
    ]
    specialization: Mapping[str, object]
    structural_hash: str

@dataclass(frozen=True)
class IRSnapshot:
    module: object          # in-memory IRModule/PrimFunc，不进入 JSON
    entry_name: str
    provenance: Provenance
    script: str             # 仅供快照、诊断和人工检查

@dataclass(frozen=True)
class CompilationArtifacts:
    semantic_tir: IRSnapshot
    pre_lower_tileop: IRSnapshot | None = None
    lowered_tir: IRSnapshot | None = None
    generated_device_source: str | None = None
    binary_metadata: Mapping[str, object] | None = None
    compiled_function: object | None = None   # 不序列化，仅供 occupancy query
```

`kernel` Python 对象、内存 IR 和 compiled function 不要求直接序列化。持久化时
保存可重建的 case manifest、各 checkpoint script/hash、设备源码摘要、可公开
的 binary metadata 和 provenance。任何 extractor 都必须声明自己消费了哪个
checkpoint；不能在 generated CUDA 缺失时伪称解析到物理 warp group。

### 4.4 Census 与 decoder 接口

```python
@dataclass(frozen=True)
class IRPath:
    value: str              # 稳定的结构路径，不使用进程内 object id

@dataclass
class CensusReport:
    schema_version: str
    node_type_counts: dict[str, int]
    call_op_counts: dict[str, int]
    annotation_key_counts: dict[str, int]
    memory_scope_counts: dict[str, int]
    context_patterns: list[str]
    occurrences: list["IRComponentOccurrence"]

@dataclass
class IRComponentOccurrence:
    ir_path: IRPath
    node_type: str
    op_name: str | None
    enclosing_loops: tuple[IRPath, ...]
    field_summary: Mapping[str, object]
```

每类 decoder 通过 registry 注册：

```python
class NodeDecoder(Protocol):
    decoder_id: str
    priority: int

    def supports(self, node: object, ctx: "DecodeContext") -> bool: ...
    def decode(self, node: object, ctx: "DecodeContext") -> "DecodeResult": ...

@dataclass
class DecodeContext:
    provenance: Provenance
    ir_path: IRPath
    loop_stack: tuple["DecodedLoop", ...]
    block_stack: tuple[str, ...]
    buffers: Mapping[str, "BufferPlan"]

@dataclass
class DecodeResult:
    facts: list["DecodedFact"]
    consumed_fields: set[str]
    diagnostics: list["Diagnostic"]
    status: Literal["decoded", "partial", "opaque", "unsupported"]
```

v0 registry 至少分成以下扩展点：

- `TileOpDecoder`：`gemm`、`copy`、`reduce`、`fill`、atomic 等；
- `LoopDecoder`：serial/parallel/thread-binding 和 pipeline annotations；
- `BufferDecoder`：buffer、scope、region、dtype、stride；
- `ElementwiseExprDecoder`：算术表达式、cast、intrinsic；
- `AnnotationDecoder`：raster、swizzle、cluster、layout、async 等；
- `ControlFlowDecoder`：if/select、barrier、顺序边界。

同一个节点若被多个 decoder 匹配，registry 按 priority 和显式 ownership 规则解决；无法唯一决定时应产生冲突诊断，不能任意选择。

物理 extractor 使用独立 registry，不能混入 semantic census 的组件计数。首批
实现包括：

- `CudaLaunchBoundsExtractor`：物理 block 与 launch bounds；
- `WarpSpecializationExtractor`：producer/consumer group 与角色；
- `WarpgroupRegisterExtractor`：`warpgroup_reg_alloc/dealloc<N>`；
- `SharedMemoryMetadataExtractor`：static/dynamic SMEM；
- `CompiledOccupancyExtractor`：对 `CUfunction` 做非 profiling occupancy query。

源码/metadata pattern 不匹配时返回 unsupported fact，而不是退化为不受版本约束
的正则猜测。fallback 由后续 resolver 统一选择并记录。

### 4.5 Plan Bundle 暂定数据类型

表达式采用“规范化文本 + 可选常量值 + 来源”的形式，既能保留符号信息，也方便模型边界检查：

```python
@dataclass(frozen=True)
class PlanExpr:
    text: str
    const_int: int | None = None
    source_path: IRPath | None = None

@dataclass
class BufferPlan:
    id: str
    shape: tuple[PlanExpr, ...]
    dtype: str
    scope: str
    strides: tuple[PlanExpr, ...] | None
    role: Literal["input", "output", "workspace", "unknown"]

@dataclass
class LaunchPlan:
    grid: tuple[PlanExpr, PlanExpr, PlanExpr]
    block: tuple[PlanExpr, PlanExpr, PlanExpr]
    cluster: tuple[PlanExpr, PlanExpr, PlanExpr] | None

@dataclass
class LoopPlan:
    id: str
    parent_id: str | None
    kind: Literal["serial", "parallel", "thread_binding", "opaque"]
    extent: PlanExpr
    thread_tag: str | None
    annotations: Mapping[str, object]

@dataclass(frozen=True)
class AccessRegionPlan:
    buffer_id: str
    ranges: tuple[tuple[PlanExpr, PlanExpr], ...]
    mode: Literal["read", "write", "read_write", "unknown"]
```

operation 使用前端中立的 tagged union：

```python
@dataclass
class OpPlan:
    id: str
    kind: str
    source_path: IRPath
    loop_ids: tuple[str, ...]
    accesses: tuple[AccessRegionPlan, ...]
    attributes: Mapping[str, object]

@dataclass
class MatmulOp(OpPlan):
    m: PlanExpr
    n: PlanExpr
    k: PlanExpr
    tile_m: PlanExpr
    tile_n: PlanExpr
    tile_k: PlanExpr
    lhs: str
    rhs: str
    accumulator: str
    transpose_a: bool
    transpose_b: bool
    mma_kind: str | None

@dataclass
class ElementwiseOp(OpPlan):
    expression: "ExprPlan"
    input_ids: tuple[str, ...]
    output_id: str
    scalar_op_counts: Mapping[str, int]
    broadcast_axes: Mapping[str, tuple[int, ...]]

@dataclass
class ReduceOp(OpPlan):
    reducer: str
    input_ids: tuple[str, ...]
    output_id: str
    spatial_axes: tuple["AxisPlan", ...]
    reduction_axes: tuple["AxisPlan", ...]
    inter_thread: bool

@dataclass
class OpaqueOp(OpPlan):
    original_node_type: str
    original_op_name: str | None
    side_effects_known: bool
    raw_summary: Mapping[str, object]
```

顶层 plan 同时保存语法层次和依赖图：

```python
@dataclass
class DependencyEdge:
    src_op_id: str
    dst_op_id: str
    reason: Literal[
        "raw", "war", "waw", "control", "sync", "opaque_barrier"
    ]
    buffer_id: str | None

@dataclass
class CoverageReport:
    total_components: int
    decoded_components: int
    partial_components: int
    opaque_components: int
    unsupported_components: int
    unknown_op_names: tuple[str, ...]
    unconsumed_annotations: tuple[str, ...]
    semantic_complete: bool
    dependency_complete: bool

@dataclass
class KernelPlan:
    schema_version: str
    kernel_id: str
    provenance: Provenance
    signature: "KernelSignature"
    launch: LaunchPlan
    buffers: list[BufferPlan]
    loops: list[LoopPlan]
    operations: list[OpPlan]
    dependencies: list[DependencyEdge]
    regions: list["RegionPlan"]
    coverage: CoverageReport
    diagnostics: list["Diagnostic"]
    extensions: Mapping[str, "VersionedSection"]
```

`operations` 的顺序用于可读性和原始控制顺序；真正的 dataflow 由
`dependencies` 表达。`regions` 是对 loop tree 的递归可执行视图，用于表达
prologue/body/epilogue 和 periodic axis；它引用已有 operation，不复制语义。

周期调度层只保存 TileSight-independent 的事实：

```python
@dataclass(frozen=True)
class ScheduleActorPlan:
    id: str
    role: str                         # producer / consumer / generic
    execution_scope: str              # cta / warpgroup / warp / thread

@dataclass(frozen=True)
class SchedulePhasePlan:
    id: str
    actor_id: str
    op_ids: tuple[str, ...]
    work: "WorkPlan"                  # bytes/FLOPs/engine，不是 TileSight Timing
    reads: tuple[str, ...]
    writes: tuple[str, ...]

@dataclass(frozen=True)
class StateCarryPlan:
    state_id: str
    source: "EventRefPlan"
    target: "EventRefPlan"
    iteration_distance: int
    min_delay: "PlanExpr | None"

@dataclass(frozen=True)
class PipelineBufferPlan:
    buffer_id: str
    acquire: "EventRefPlan"
    release: "EventRefPlan"
    capacity: int

@dataclass
class PeriodicLoopPlan:
    id: str
    semantic_loop_id: str | None
    iterations: int
    stages: int
    actors: list[ScheduleActorPlan]
    phases: list[SchedulePhasePlan]
    dependencies: list["EventDependencyPlan"]
    carries: list[StateCarryPlan]
    pipeline_buffers: list[PipelineBufferPlan]
    fixed_resource_orders: list["ResourceOrderPlan"]

@dataclass
class SchedulePlan:
    launch_name: str
    work_grid: tuple[int, int, int]
    periodic_loops: list[PeriodicLoopPlan]
    root_region: "RegionTreePlan"       # Phase/Sequence/Loop 递归树
    coverage: "ScheduleCoverageReport"
```

物理层保留原始事实和导出结果：

```python
@dataclass(frozen=True)
class FactSource:
    source_kind: Literal[
        "decoded_fact", "enriched_fact", "compiled_fact",
        "user_assertion", "model_estimate", "conservative_fallback",
    ]
    extractor_id: str
    checkpoint: str | None
    confidence: Literal["exact", "high", "medium", "low"]

@dataclass(frozen=True)
class PhysicalThreadGroup:
    role: str
    threads: int
    warps: int
    registers_per_thread: int | None
    register_allocation_kind: Literal["uniform", "setmaxnreg", "unknown"]
    source: FactSource

@dataclass
class PhysicalLaunchFacts:
    physical_grid: tuple[int, int, int] | None
    physical_block: tuple[int, int, int] | None
    thread_groups: list[PhysicalThreadGroup]
    static_smem_bytes: int | None
    dynamic_smem_bytes: int | None
    cluster: tuple[int, int, int] | None
    scheduler: str | None
    sources: list[FactSource]
    diagnostics: list["Diagnostic"]

@dataclass(frozen=True)
class OccupancyEstimate:
    resident_ctas_per_sm: int
    limiting_resources: tuple[str, ...]
    resource_limits: Mapping[str, int]
    source: FactSource

@dataclass
class AnalysisPlanBundle:
    semantic: KernelPlan
    schedule: SchedulePlan | None
    physical: PhysicalLaunchFacts | None
    occupancy: OccupancyEstimate | None
```

当前 GEMM 的物理层示例是：

```yaml
physical_block: [256, 1, 1]
thread_groups:
  - {role: producer, threads: 128, warps: 4, registers_per_thread: 24,
     register_allocation_kind: setmaxnreg}
  - {role: consumer, threads: 128, warps: 4, registers_per_thread: 240,
     register_allocation_kind: setmaxnreg}
dynamic_smem_bytes: 49152
occupancy:
  resident_ctas_per_sm: 1
  limiting_resources: [registers]
  source: model_estimate              # 显式物理资源的静态 resolver
  validation: separately_confirmed_by_ncu
```

### 4.6 TileSight bridge 与 ProfileOutcome

bridge 负责把 Plan Bundle 降到 TileSight new API，而不是重新解释 TileLang
IR。它要同时声明“使用哪个模型”和“结果代表什么”：

```python
AnalysisMode = Literal[
    "achievable_bound",       # 在依赖/资源约束下搜索最短合法 II
    "implementation_aware",   # 固定已知执行顺序与物理资源事实
]

@dataclass(frozen=True)
class ProfileRequest:
    arch: object
    analysis_mode: AnalysisMode = "achievable_bound"
    ii_policy: Literal["search_minimum", "fixed_resource_orders"] = "search_minimum"
    occupancy_policy: Literal[
        "auto", "require_compiled", "allow_estimate", "conservative"
    ] = "auto"
    strict: bool = True
    hints: "AnalysisHints | None" = None

@dataclass(frozen=True)
class TileSightProgram:
    model_family: Literal[
        "native", "general_gemm", "fa3", "fa4", "legacy_compat"
    ]
    op_specs: tuple[object, ...]       # TileSight OpSpec
    kernel_ir: object                 # TileSight KernelIR
    region_ir: object | None          # TileSight RegionIR；periodic-only 时可缺省
    cost_oracle: object | None
    native_options: object | None
    input_summary: Mapping[str, object]

class TileSightModelAdapter(Protocol):
    model_id: str

    def supports(
        self,
        bundle: AnalysisPlanBundle,
        request: ProfileRequest,
    ) -> "SupportReport": ...
    def lower(
        self,
        bundle: AnalysisPlanBundle,
        request: ProfileRequest,
    ) -> TileSightProgram: ...
    def invoke(self, program: TileSightProgram, arch: object) -> object: ...
```

`implementation_aware + fixed_resource_orders` 必须能为影响 II 的资源顺序逐项给出
来源；只解析到 occupancy、却没有实际软件顺序时，可以继续生成 grid capacity，
但周期部分必须标成 order-unknown/partial，不能自动偷换成 best-II。

new API 的核心映射如下：

```text
Matmul/Copy/Elementwise/Reduce 等语义工作量
    → OpSpec

actor、phase、依赖、跨迭代 carry、buffer slot/lifetime
    → KernelIR

prologue / periodic body / epilogue / 嵌套区域
    → RegionIR

架构标定值和 op cost
    → CostOracle

resident_ctas_per_sm 等已解析物理约束
    → NativeModelOptions
```

模型选择按“最具体且语义匹配”进行：

```text
识别为 FA3/FA4 且专用 adapter 的前置条件全部满足
    → 专用空间模型

需要完整 grid makespan，且能构造通用 RegionIR
    → model_native

只验证 GEMM CTA 内部周期调度
    → model_general_gemm(native_periodic)

只做历史结果复现或回归比较
    → legacy compatibility adapter
```

legacy 单 op 模型不再是默认路径。它仍可保留为兼容和基线，但不能替代 new API
对执行依赖、资源顺序和周期调度的表达。

缺失字段统一经过 resolver。对于 occupancy，优先级为：

```text
compiled CUfunction occupancy / binary fact
    > 显式物理 thread-group + register/SMEM 推导
    > compiler metadata
    > TileSight resource estimator
    > 明确标记的 conservative fallback
```

对于其他字段，`decoded_fact/enriched_fact/compiled_fact/user_assertion` 与
`model_estimate/conservative_fallback` 必须在结果中区分。语义默认值只用于确有
语言定义的情况，例如没有 software-pipeline annotation 时的 `stage_num=1`；
不能用默认值凭空猜 `wp_shape`、未知 MMA family、依赖边或实现顺序。

```python
@dataclass
class Diagnostic:
    code: str
    severity: Literal["info", "warning", "error"]
    message: str
    source_path: IRPath | None = None
    details: Mapping[str, object] = field(default_factory=dict)

@dataclass
class ProfileOutcome:
    schema_version: str
    status: Literal["complete", "partial", "unsupported", "failed"]
    kernel_id: str
    analysis_mode: AnalysisMode
    result_semantics: Literal[
        "minimum_periodic_ii_bound",
        "policy_conditioned_grid_estimate",
        "implementation_aware_estimate",
        "structural_only",
    ]
    model_id: str | None
    model_inputs: Mapping[str, object] | None
    metrics: Mapping[str, object] | None
    witnesses: Mapping[str, object] | None
    semantic_coverage: CoverageReport
    schedule_coverage: Mapping[str, object] | None
    physical_coverage: Mapping[str, object] | None
    assumptions: list[Mapping[str, object]]
    fallbacks: list[Mapping[str, object]]
    diagnostics: list[Diagnostic]
    provenance: Mapping[str, object]
```

状态语义如下：

- `complete`：在 `result_semantics` 声明的范围内，strict validation 通过且必需
  输入有来源；它不自动表示“准确预测了这个已编译实现”；
- `partial`：产生了部分模型或资源信息，但存在已声明缺口，不应与 complete 结果等价使用；
- `unsupported`：IR 成功解析，但当前没有安全的模型映射或关键字段不可得；
- `failed`：elaboration、遍历、schema 或模型执行发生异常。

`metrics` 至少分开保存三层量，禁止只返回一个来源不明的 latency：

```text
periodic: best/fixed II、resource order、critical cycle
cta: prologue、steady-state、epilogue、single-CTA estimate
grid: resident_ctas_per_sm、wave count、tail context、makespan
```

同一个语义 plan 可以产生多个合法 outcome：TileSight 搜索得到的
`minimum_periodic_ii_bound`、附带 occupancy policy 的
`policy_conditioned_grid_estimate`，以及在已知 order、物理 block 和 residency
约束下的 `implementation_aware_estimate`。三者不能覆盖写入同一结果字段。

### 4.7 官方 GEMM 的预期 KernelPlan 摘要

第一条用例的 plan 已能表达以下内容。`warp_tile` 不再依赖 case hint：decoder 通过 compatibility 层调用 TileLang 与 lowering 相同的目标相关 GEMM instruction selection 和 warp partition policy。

```yaml
schema_version: "0.2"
kernel_id: "tilelang.example_gemm.m1024_n1024_k1024"
provenance:
  target_arch: sm_90a
  checkpoint: semantic_tir
launch:
  grid: [8, 8, 1]
  block: [128, 1, 1]
buffers:
  - {id: A, shape: [1024, 1024], dtype: float16, scope: global, role: input}
  - {id: B, shape: [1024, 1024], dtype: float16, scope: global, role: input}
  - {id: C, shape: [1024, 1024], dtype: float16, scope: global, role: output}
  - {id: A_shared, shape: [128, 32], dtype: float16, scope: shared.dyn}
  - {id: B_shared, shape: [128, 32], dtype: float16, scope: shared.dyn}
  - {id: C_local, shape: [128, 128], dtype: float32, scope: local.fragment}
loops:
  - {id: k_loop, kind: serial, extent: 32, annotations: {num_stages: 3}}
operations:
  - {id: clear_c, kind: fill}
  - {id: load_a, kind: copy, loop_ids: [k_loop]}
  - {id: load_b, kind: copy, loop_ids: [k_loop]}
  - id: mma
    kind: matmul
    loop_ids: [k_loop]
    m: 1024
    n: 1024
    k: 1024
    tile: [128, 128, 32]
    warp_tile: [32, 128, 32]
    stage_num: 3
    mma_type: wgmma
    transpose_a: false
    transpose_b: true
  - {id: epilogue_copy, kind: copy}
dependencies:
  - {src: load_a, dst: mma, reason: raw, buffer: A_shared}
  - {src: load_b, dst: mma, reason: raw, buffer: B_shared}
  - {src: mma, dst: epilogue_copy, reason: raw, buffer: C_local}
coverage:
  semantic_complete: true
  dependency_complete: true
```

这里的 `launch.block=[128,1,1]` 是 semantic TIR 中的逻辑 launch。TileLang 的
Hopper lowering 会再引入 producer warp group，最终 CUDA `launch_bounds` 为 256；
二者不能互相覆盖。我们已经能从生成代码中的显式
`warpgroup_reg_alloc/dealloc<N>` 恢复如下物理事实：

```text
producer: 128 threads × 24 registers/thread
consumer: 128 threads × 240 registers/thread
dynamic shared memory: 49,152 bytes
physical block: 256 threads
```

这些事实足以让 `OccupancyResolver` 在 H100 上得到 1 CTA/SM，并由 NCU 实测确认。
若代码中没有这种非均匀寄存器分配，resolver 再回退到 compiled metadata、TileSight
resource estimator 或保守 fallback；不能把“未解析到”写成“没有 warp
specialization”。

同一份语义信息在不同 TileSight 路径下得到的 residency 说明了为什么必须保留来源：

| 路径 | resident CTA/SM | 来源与含义 |
| --- | ---: | --- |
| 当前作者版 `general_gemm`，正确 `warp_tile=(32,128,32)` | 2 | 平均寄存器资源估算 |
| 归档 legacy GEMM | 3 | 旧资源估算 |
| 通用 `model_native(auto)` | 1 | `conservative_auto_fallback`，数值碰巧正确 |
| `model_native(resident_ctas_per_sm=1)` | 1 | adapter 显式传入已解析物理约束 |
| 编译产物 + NCU 验证 | 1 | 目标实现事实 |

因此，我们不是重做 TileSight 的 II/overlap 模型；我们补足的是模型输入参数表不能
从语义 shape 唯一推出的编译后物理资源分配，并通过 new API 已有的
`NativeModelOptions` 传入。

`model_native` 已经可以给出完整 grid makespan。完成 adapter-side active-SM
context binding 后，对 114-SM H100 的真实 TileLang GEMM（每 CTA 256 个 K tile）得到：

| grid CTA | new API kernel body (µs) | CUPTI (µs) | 误差 | wave/tail |
| ---: | ---: | ---: | ---: | --- |
| 114 | 128.424 | 163.689 | -21.5% | 1 wave，无 tail |
| 115 | 174.764 | 233.633 | -25.2% | 2 waves，1 CTA tail |

wave 边界与 wave 数对上，且 115 CTA 的 provenance 已显示
`tail_context_binding=bound`。单个 tail CTA 的模型增量为 46.34 µs，CUPTI 增量为
69.94 µs。也就是说 active-SM 接口和定价路径已经工作，但 achievable-bound cost
对这个已编译 TileLang 实现仍偏乐观：full wave 低估 21.5%，tail 增量低估 33.7%。
这不是再加一个实测利用率 patch 的理由，而是应继续细化实际 phase/order 或明确
保持性能上界语义。原始模型、CUPTI metadata 与统计见 `artifacts/e2e/`。

这一摘要的目的不是把 YAML 定为实现格式，而是规定可读性和信息边界。真实 JSON 应保存 provenance 和 diagnostics，不能只保存裸整数。当前真实 GPU 验证记录见 [`h200-gemm-workload-dag-validation-cn.md`](h200-gemm-workload-dag-validation-cn.md)。

### 4.8 产物目录

每个 corpus case 建议保存以下可比较产物：

```text
artifacts/<case_id>/
├── case.json
├── semantic.tir
├── pre_lower_tileop.tir             # optional
├── lowered.tir                      # optional
├── device.cu                        # optional
├── binary-metadata.json             # optional
├── census.json
├── semantic-plan.json
├── periodic-plan.json               # zero or more periodic regions
├── physical-facts.json              # optional, never overwrites semantic plan
├── occupancy.json                   # fact/estimate/fallback source included
├── tilesight-input.json
├── ii-witness.json
├── profile.json
└── diagnostics.json
```

缺省产物不存在时不创建空的伪事实。所有 JSON 都包含 schema version；所有结果都能
回溯到 compiler/model commit、target、specialization、checkpoint 和 analysis mode。
`tilesight-input.json` 保存实际送入 new API 的规范化摘要，`ii-witness.json` 保存
资源 order、依赖满足情况和 critical cycle，使模型结果能被独立复查。

## 第五章：从 GEMM 纵向跑通到覆盖 TileOps kernel 库

### 5.1 阶段 0：冻结 TileSight new API 的实际契约

这一阶段独立于最终 `KernelPlan` 设计。首先运行作者仓库中的
`native_nested_regions` 和 general GEMM，固定通用 DAG/native 契约；FA3/FA4
只作为更复杂 DAG 语法和后续专用 adapter 的验证集。记录：

- `OpSpec/KernelIR/RegionIR/CostOracle` 的实际构造方式；
- actor、phase、dependency、carry、buffer lifetime 与 resource order 的形式；
- `model_general_gemm(native_periodic)` 与 `model_native` 的输出边界；
- 专用 FA3/FA4 adapter 额外需要的空间调度信息；
- occupancy、tail context、underfilled wave 的 options 与 provenance；
- best II、固定 order II、CTA latency 和 grid makespan 各自位于哪个结果字段。

验收标准不是“示例能打印数字”，而是形成版本化的 input/output snapshot 和最小调用
测试。TileSight 升级时，先在这一层发现契约变化，再决定 compatibility bridge 如何
适配。

### 5.2 阶段 1：官方 GEMM 的语义链路

以官方 `examples/analyze/example_gemm_analyze.py` 为第一条 golden case：

1. 调用 `get_tir`，保存 `semantic.tir`；
2. census 捕获全树节点、`tl.tileop.fill/copy/gemm`、annotations 和 scopes；
3. decode launch、buffer、loop、copy、fill、GEMM 与 read/write regions；
4. 使用 TileLang 自己的 target-dependent instruction selection 和 warp partition
   policy 解析 `mma_type/wp_shape`，版本敏感调用只出现在 compatibility 层；
5. 生成 `KernelPlan`、依赖边、coverage 和 diagnostics；
6. 从 K-loop 形成最小 `SchedulePlan + PeriodicLoopPlan`；
7. 降到 new API，分别保存可实现上界和实现感知请求的模型输入。

完成条件包括：

- 6/6 executable components 被消费或明确分类，没有静默 unknown；
- `M/N/K`、tile、grid、stage、dtype 与原 specialization 交叉验证；
- 修改 specialization 能产生可解释的 semantic/schedule plan diff；
- target 相关字段无法解析时返回明确缺口，不进行无来源猜测；
- TileSight 的原始输入、II witness 与结构化 outcome 可重复生成。

### 5.3 阶段 2：物理 enrichment、occupancy 与 GPU 验证

对已经编译的 GEMM 增加独立的物理 extractor registry：

1. 保存 `pre_lower_tileop`、`lowered_tir`、generated CUDA 与 binary metadata；
2. 提取 `launch_bounds`、物理 block、warp specialization、
   `warpgroup_reg_alloc/dealloc<N>` 和 SMEM；
3. 优先通过 compiled function 或显式资源事实求 residency；
4. 未出现非均匀分配时，按有 provenance 的 fallback 链回退；
5. 将 occupancy 通过 new API 的 native options 传入，不修改 TileSight 的内部公式；
6. 使用 CUPTI 测量足够大的 grid，并用 NCU 只做资源/瓶颈诊断。

验收要分成三层，不能用一个总误差掩盖原因：

| 层 | 验证内容 |
| --- | --- |
| CTA 内部 | best/fixed II、prologue/body/epilogue cost |
| residency/wave | CTA/SM、wave 边界与 wave 数 |
| grid tail | active SM context、underfilled wave、最终 makespan |

当前 GEMM 已验证 1 CTA/SM 和 wave 边界。adapter 已消费 native executor 的
`bind_context(WaveCostContext)` hook：DDR/L2 按 active SM 数重绑定，SMEM/Tensor
保持 per-SM service，并已通过 115 CTA 的真实 tail case。下一步是扩大 tile/stage/
order 覆盖和提取更细的实际 phase，而不是修改 WGMMA 峰值作为经验 patch。

### 5.4 阶段 3：建立组件 census 联合目录

扫描对象分成三类：

| corpus | 目的 |
| --- | --- |
| TileLang 官方 examples/tests | 观察实际 kernel 写法、控制流和组合 pattern |
| TileLang `src/op` / tile-op 注册表 | 建立可能出现的 `tl.tileop.*` 与 builder 字段目录 |
| TileOps 生产 kernel | 验证真实算子组合、特殊调度和版本用法 |

一个 case 必须由以下信息共同标识：

```text
source reference + kernel factory + specialization/config
+ TileLang commit + target + pass config + IR checkpoint
```

对 autotune kernel，从默认、测试和代表性边界配置中选择多个 case。聚合输出至少
包括节点类型、`tl.tileop.*`、`TLOpBuilder` 返回类型与字段、annotation、memory
scope、上下文 pattern 以及未知/冲突 pattern 的最小复现。

semantic census 与 physical census 分开统计。前者回答“程序表达了什么”，后者回答
“这个版本的编译器把它实现成什么”；任何一方都不能静默吞掉未知结构。

### 5.5 阶段 4：按语义簇扩展 decoder

支持顺序按“出现频率 × TileSight 可建模性 × 基础价值”排序：

1. buffer、loop、thread binding、copy、fill、GEMM；
2. elementwise expression、cast、broadcast；
3. reduce 与 inter-thread reduce；
4. atomic、transpose、cumsum/cummax；
5. async copy、TMA、WGMMA、TCGEN05、sparse GEMM；
6. barrier、cluster、warp specialization 和复杂 control flow；
7. im2col 等专用 tile-op 与组合 pattern。

实际清单以 census 产物为准，不以人工枚举为最终事实源。每个 decoder 都需要：

- 单节点或最小 IR 单元测试；
- 官方 kernel 的 golden plan；
- 未知字段、版本变化和不完整 read/write 的负向测试。

### 5.6 阶段 5：扫描 TileOps 并建立支持矩阵

manifest 至少记录 `case_id`、operator family、source、factory、specialization、
target、预期主语义 op 与候选 TileSight model family。支持矩阵扩展为：

| case | get_tir | census | semantic plan | periodic plan | physical facts | occupancy source | new API | mode | outcome | unknown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| example_gemm | pass | pass | complete | complete | partial/complete | enriched/compiled | native | bound/aware | complete/partial | ... |

对 TileSight 尚无 cost/model 的 op，完成 decode 和 plan 仍然有价值，但 profiling
outcome 必须是 `unsupported` 或 `structural_only`，不能制造 latency。

### 5.7 阶段 6：组合 kernel 与 DAG/周期 profiling

组合 kernel 不再仅映射为 legacy `OpGroup + LoopNode`，而是优先构造 new API 的
actor/phase/event/region：

1. 根据 read/write region 建 RAW/WAR/WAW 边；
2. 根据控制流、barrier 与未知副作用补 control/sync/opaque edge；
3. 按 loop tree 划分 prologue、periodic body、epilogue 和嵌套 `RegionIR`；
4. 从 software pipeline annotation 与 buffer slot 恢复跨迭代 carry/lifetime；
5. 将已知 actor/resource order 作为实现感知约束；未知时允许搜索最短合法 II；
6. 把支持的 op work 映射到 CostOracle，opaque 主 op 使结果最多为 partial。

需要防止两类错误：把 IR 中相邻的 op 误判为可 overlap；以及因未知 op 没 decoder
就把它从 DAG 删除。FA3/FA4 只有在其空间调度识别条件成立时才进入专用 adapter，
否则使用 generic native 或返回 partial。

### 5.8 Corpus 与回归策略

官方 corpus 拆成 discovery set 和 holdout set：

- discovery set 用来发现组件并开发 decoder；
- holdout set 验证规则没有针对少数脚本硬编码；
- 记录新增 case 带来的新组件数饱和曲线；
- TileLang 升级时比较 semantic/physical plan diff；
- TileSight 升级时比较 new API input、II witness 和 profile diff；
- GPU 回归同时保存 CUPTI 时间分布、设备频率状态和必要的 NCU 资源指标。

一个版本可宣称“支持”的最低条件是：

```text
所有纳入范围的 case 都能生成 census；
所有 executable component 都被 decoded/partial/opaque/unsupported 显式分类；
所有 complete outcome 都通过对应 analysis mode 的 strict validation；
不存在静默 unknown 或无来源 fallback；
同一输入和版本能复现同一 plan、TileSight input 与 witness；
关键 profiling 结果按 CTA、wave、tail 三层报告实测误差。
```

### 5.9 建议的首批实现任务

按当前依赖顺序，首批 commit 可拆为：

1. 固化作者 `native_nested_regions`、general GEMM 和多-order periodic DAG 的
   input-output contract tests；
2. schema、registry、diagnostic、artifact 基础设施；
3. TIRX 全树 census 与稳定 `IRPath`；
4. buffer/loop/launch、copy/fill/GEMM decoder；
5. semantic plan、dependency builder、periodic plan 与 validator；
6. new API bridge、两种 analysis mode 与 `ProfileOutcome`；
7. CUDA/cubin physical extractor 与 occupancy resolver；
8. 官方 GEMM golden case、CUPTI wave/tail regression；
9. corpus runner、elementwise/reduce decoder 和支持矩阵；
10. TileOps 组合 DAG、FA3/FA4 专用 adapter 判定。

## 当前决策与待验证项

已经形成的设计决策：

- 主解析层是 `get_tir` 后、`LowerTileOp` 前的高层语义 TIRX；
- 主入口使用 `semantic_tir`，调度与物理事实通过可选 checkpoint/编译产物追加；
- 解析过程是“全树 census + registry 驱动的结构 decode”，不是字符串或逐行解析；
- 中间边界是可扩展的 `AnalysisPlanBundle`，其中 semantic plan 稳定必选，periodic
  schedule 与 physical facts 按需扩展，不把所有未来字段焊死在一个巨型类中；
- 用户通常不显式指定 kernel 模型类别，由 bridge 自动选择；但必须显式或默认声明
  `achievable_bound` 与 `implementation_aware` 之一；
- 用户需要提供 specialization 和 arch；临时 hint 必须可追踪且不能掩盖缺口；
- 普通 `T.gemm` 的实际 MMA family 由 TileLang 按 target 选择，decoder 必须复用该选择逻辑，不能只读显式 `isWgmma/isTcgen05` flag；
- 未知组件保留拓扑位置，副作用未知时按保守屏障处理；
- 显式非均匀资源分配由 adapter 的 physical extractor 解析；未指定或无法识别时，
  依次回退到 compiled metadata、TileSight estimate 或 conservative fallback；
- fallback 是带来源的结果，不是事实，也不能覆盖 semantic plan；
- new API 的 best-II 搜索给出依赖与资源假设下的可实现时间下界；只有加入实际
  order、physical launch 和 residency 后，才能称为 implementation-aware estimate；
- profiling 结果始终携带 result semantics、coverage、assumptions、fallbacks、
  diagnostics 和 provenance。

第一条 GEMM 链路已完成的验证：

1. `wp_shape` 可由 `TLOpBuilder` 还原的 GEMM 对象、target-dependent instruction selection 和 warp partition policy 得到；
2. `global → shared → fragment → shared → global` copy path 可恢复 global operand/output dtype，并映射为 TileSight `mem_levels`；
3. `rasterization2DRow(panel=10)` 可映射为 `row_panel=10, raster_axis=legacy`；
4. H200 上普通 `T.gemm` 会自动选择 `wgmma`，而不是节点 flag 初始显示的 `wmma`；
5. 官方风格 1024³ FP16 GEMM 的 6/6 executable components 均完成 decode，GPU
   正确性通过；旧 bridge 的 `ProfileOutcome.status=complete` 只表示当时的解析和
   legacy 输入完整，不表示实际 latency 已经预测准确；
6. H100 PCIe 的尺寸扫描排除了 H200 NVL/SXM profile 不匹配这一单一解释；NCU
   确认 semantic TIR 的 128 个逻辑线程被 lowering 成 256 个物理线程，producer
   为 24 registers/thread、consumer 为 240 registers/thread；
7. 最终 kernel 受寄存器限制只能驻留 1 CTA/SM；作者当前版 general GEMM 资源估算
   得到 2，归档 legacy 得到 3，而 `model_native(auto)` 的 1 来自保守 fallback；
8. 显式把解析得到的 `resident_ctas_per_sm=1` 送入 `model_native` 后，无需修改
   TileSight 内部吞吐公式即可得到正确 wave 容量；
9. adapter-side context-bound oracle 已跑通；新的 114/115 CTA CUPTI 实验中，
   full wave 低估 21.5%，tail 增量低估 33.7%，但 wave/tail 结构正确；
10. 因此当前误差已经拆成 CTA 内部 II/cost、residency/wave count、tail cost
    三层，不能再用一个“WGMMA 有效吞吐百分比”patch 同时解释。

仍需验证的事项：

1. 扩展作者 new API 的版本化 contract test 到更多 nested/fused DAG；当前 generic
   nested、fixed resource order、4/7 II witness 和 native options 已固化；
2. `TLOpBuilder`、GEMM instruction selector 和 warp policy 在 TileLang 版本矩阵中的
   字段及调用稳定性；
3. `wgmma/tcgen05` 的更多 tile/policy，以及显式
   `T.wgmma_gemm/T.tcgen05_gemm`；
4. 当前 CUDA physical extractor 已识别 launch bounds 与 Hopper 非均匀
   setmaxnreg；下一步优先接入 CUfunction/binary metadata occupancy query，并消除
   dynamic SMEM CLI 输入；
5. 将已经验证的 adapter-side context-bound general-GEMM oracle 整理为可选上游
   提交，并扩展到非 GEMM cost oracle；
6. 从 TileLang IR 恢复实际 actor/resource order 的覆盖范围；无法静态恢复时，分别
   输出 best-II bound 与 order-unknown，而不是伪装成实现感知结果；
7. A100 等架构的 new API profile 完整性与上游兼容问题；
8. TileLang 与 CUTLASS 在相同 tile/stage/grid 和足够大 workload 下的 CUPTI 对照；
9. TileSight 对多 tile、stage、rasterization 和组合 kernel 的分层误差分布与阈值。

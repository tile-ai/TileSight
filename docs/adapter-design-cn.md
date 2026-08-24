# TileSight × TileLang 分析适配器设计方案（v0 草案）

> 状态：讨论与实现起点，不冻结公开 API。
>
> 基线：TileLang `v0.1.12`（commit `2d63708c8ad57196051c4636a1167c5453c73a48`）与 DeepStack `ae` 分支中的 TileSight `tilesight-release-2026-07` 源码快照。
>
> 目标：把具体化后的 TileLang kernel 自动转换成稳定、可检查的 `KernelPlan`，再调用适合的 TileSight 模型，得到带覆盖率和诊断信息的 `ProfileOutcome`。

本文先确定架构边界和最小数据契约，再以官方 GEMM 为第一条纵向链路。文中的接口均为 v0 草案；真正实现时允许调整命名，但不应破坏以下三项核心约束：

1. 以 `kernel.get_tir(...)` 生成的高层语义 TIRX 为主要解析对象；
2. 以 `KernelPlan` 作为 TileLang 与 TileSight 之间的稳定边界；
3. 未识别信息必须进入诊断与覆盖率，不能被静默丢弃，也不能用猜测值伪装成完整 profiling。

参考资料：

- [TileSight 论文](https://arxiv.org/pdf/2607.22432)
- [DeepStack 中公开的 TileSight 源码快照](https://github.com/tile-ai/DeepStack/tree/ae/src/tilesight)
- [TileLang v0.1.12](https://github.com/tile-ai/tilelang/tree/v0.1.12)
- [TileLang 官方 GEMM analyze 示例](https://github.com/tile-ai/tilelang/blob/v0.1.12/examples/analyze/example_gemm_analyze.py)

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
| 最终 CUDA/HIP 文本 | 接近实际执行代码 | 需要重新解析另一门语言；宏和代码生成会丢失原始抽象 | 不作为主入口 |

高层 IR 的优势不是“格式更整齐”，而是它已经完成了语义展开和类型化。解析器能按节点种类和字段遍历，能够知道一个 op 位于哪个循环、读写哪些 buffer、受到哪些 annotation 约束，而不必从缩进、变量名或源代码风格中猜测。

### 1.5 主快照与补充快照

v0 定义三个 checkpoint 名称，但第一阶段只强制生成第一个：

| checkpoint | 用途 | v0 要求 |
| --- | --- | --- |
| `semantic_tir` | `get_tir` 直接得到的高层语义 IR；用于 census、语义 decode 和主 `KernelPlan` | 必需 |
| `pre_lower_tileop` | `LayoutInference` 后、`LowerTileOp` 前；补充 layout、warp mapping 等 | 可选，后续接入 |
| `lowered_tir` | 硬件 intrinsic、barrier、最终线程/访存细节校验 | 可选，不进入语义组件并集 |

不同 checkpoint 的节点并集必须分别统计。否则 `tl.tileop.gemm` 与它 lowering 后的一组 PTX intrinsic 会被误认为同一层的两个独立组件。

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

### 2.2 TileSight profiling 需要什么，以及以什么形式接收

TileSight 当前不是一个“给任意 TIR 就自动分析”的完整前端。源码中虽然存在 `analyze_tir_after_vectorize(mod, device)` 入口，但函数体仍为空，见 [`after_vectorize.py`](https://github.com/tile-ai/DeepStack/blob/ae/src/tilesight/tilesight/tir_interface/analyze_tir/after_vectorize.py)。可直接使用的是按 kernel 语义组织的模型函数。

主要模型的输入形态如下：

| TileSight 模型 | 主要输入 | 返回 |
| --- | --- | --- |
| GEMM | `op_shape=(M,N,K)`、`tb_shape`、`wp_shape`、`stage_num`、`arch`、每个 operand 的 `mem_levels`；可选 `mma_type`、batch、panel/raster 参数 | `PipelineResult` |
| Elementwise N_0 | op shape、TB tile shape、各维线程数、arch、`mem_levels`、融合算术 op 数 | `PipelineResult` |
| Elementwise N_1 | 大输入 shape、broadcast 输入 shape、大输入 TB shape、各维线程数、arch、`mem_levels`、op 数 | `PipelineResult` |
| Elementwise N_N | 同 shape 输入的 op shape、TB shape、各维线程数、arch、`mem_levels`、op 数 | `PipelineResult` |
| Reduce | 输出 shape、reduction shape、输出轴映射、reduction 轴映射、输出 TB shape、线程维度、arch、`mem_levels`、`compute_at`、`stage_num`；跨线程版本还需 reduce-thread 信息 | `PipelineResult` |
| 多 op / DAG | `OpGroup(name, usage, depends_on)` 与递归 `LoopNode(sub_groups, num_iters, sw_pipeline_stage)` | latency 和各硬件资源利用信息 |

GEMM 的当前入口是 [`calculate_matmul_pipeline_wave`](https://github.com/tile-ai/DeepStack/blob/ae/src/tilesight/tilesight/fused_op_pipeline_wave/matmul_pipeline_wave.py)，elementwise 与 reduce 的接口分别见 [`elementwise_pipeline_wave.py`](https://github.com/tile-ai/DeepStack/blob/ae/src/tilesight/tilesight/fused_op_pipeline_wave/elementwise_pipeline_wave.py) 和 [`reduce_pipeline_wave.py`](https://github.com/tile-ai/DeepStack/blob/ae/src/tilesight/tilesight/fused_op_pipeline_wave/reduce_pipeline_wave.py)。

TileSight 的 `mem_levels` 是一个按 operand role 组织的 TileSight 原生 descriptor mapping，例如 `in1`、`in2`、`out1`。其位置编码和默认策略属于 TileSight 模型接口，不应原样成为 `KernelPlan` 的公共语义。`KernelPlan` 应记录可读的 memory placement/access path，再由 `TileSightBridge` 转成当前版本所需的 `mem_levels`。

TileSight 的 [`PipelineResult`](https://github.com/tile-ai/DeepStack/blob/ae/src/tilesight/tilesight/fused_op_pipeline_wave/resource_types.py) 目前包含：

- 单 tile latency 与全 kernel latency；
- DDR、L2、shared memory、compute utilization 和 L2 hit rate；
- shared-memory / register footprint；
- occupancy 相关的 `tiles_per_sm` 与 waves；
- pipeline prologue、steady state、epilogue 的明细。

多 op 模式中的 [`overlap_analysis.py`](https://github.com/tile-ai/DeepStack/blob/ae/src/tilesight/tilesight/fused_op_pipeline_wave/overlap_analysis.py) 用 `OpGroup.depends_on` 表示 DAG 边，用 `LoopNode` 表示递归循环和 software pipeline depth。因此 `KernelPlan` 不应只保存一个扁平 op 列表；它至少需要同时保留 loop tree 和 op dependency graph。

### 2.3 信息映射与当前缺口

| TileSight 所需字段 | 首选来源 | 当前可获得性 | 处理原则 |
| --- | --- | --- | --- |
| 全局 `M/N/K` | 函数 buffer shape、GEMM region、K-loop | 高 | 交叉校验多个来源，不一致时报错 |
| `tb_shape` | GEMM tile-op 的 `m/n/k`、shared/fragment region | 高 | 由 GEMM decoder 产生 |
| grid | thread-binding loops 与全局/tile shape | 高 | 两种来源互相校验 |
| `stage_num` | K-loop annotations | 高 | 无 annotation 时使用语义默认值 1，并记录来源 |
| dtype / bytes | buffer dtype | 高 | 由 bridge 转成 TileSight operand descriptor |
| transpose / strides | GEMM tile-op builder、buffer regions | 高 | 保存在 `MatmulOp` 中 |
| thread 数与维度 | thread-binding loops | 高 | 不能只依赖旧式 `thread_extent` AttrStmt |
| elementwise op 数和类别 | `BufferStore` expression tree | 中到高 | 明确统计规则；未知 intrinsic 不计为已知 FLOPs |
| reduction shape/axis | reduce tile-op、loop、读写 index | 中 | 优先 builder，必要时做 index analysis |
| memory path | buffer scope、copy path、access region | 中 | `KernelPlan` 记录可读路径，bridge 再编码 `mem_levels` |
| `wp_shape` / thread layout | layout metadata 或 `pre_lower_tileop` snapshot | **高层 IR 中可能缺失** | 不猜。由 enrichment、显式 hint 或版本化 policy resolver 补齐 |
| `mma_type` | tile-op 类型、annotations、target、lowering 线索 | 中 | `gemm/wgmma/tcgen05` 可直接分类；模糊时拒绝完整结果 |
| raster/panel | swizzle/rasterization annotations | 中 | decoder 解析；不支持的 pattern 保留为 opaque schedule attr |
| target architecture | 用户的 profile request / compiler target | IR 不应独自决定 | 必须显式提供或从已绑定 target 读取并校验 |
| DAG dependencies | read/write regions、控制顺序、sync/barrier | 中 | 未知副作用建立 conservative edge / barrier |

由此得到两个边界：

1. kernel 类型不要求用户显式指定。adapter 应根据 `KernelPlan.operations` 自动选择 GEMM、elementwise、reduce 或 DAG 模型；
2. 目标架构必须由调用方提供或从可信 target 中读取。对无法可靠提取的 schedule 参数，v0 可以接受有来源记录的 `AnalysisHints`，但输出必须注明哪些字段来自 hint；最终目标是逐步用 IR enrichment 替换这些 hint。

## 第三章：以 KernelPlan 为中心的设计

### 3.1 KernelPlan 是核心抽象

`KernelPlan` 是一个前端中立、模型中立、可序列化的 kernel 语义与调度计划。它不保存原始 TileLang `Call`、`TLOpBuilder` 返回对象或 TileSight `PipelineResult`，而只保存 adapter 已确认的事实及其来源。

```text
TileLang version-specific facts
              │
              ▼
         KernelPlan v0
          ┌───┴────┐
          ▼        ▼
   TileSight bridge  其他分析器/可视化/测试
```

边界按稳定性分为三层：

| 层 | 可依赖的对象 | 变化策略 |
| --- | --- | --- |
| TileLang frontend adapter | TIRX 节点、`tl.tileop.*` 名称、`TLOpBuilder`、特定 annotations | 随 TileLang 版本升级；通过 decoder capability 和兼容测试隔离 |
| `KernelPlan` core | 自有 schema：buffer、loop、operation、dependency、diagnostic、provenance | 稳定且版本化；升级需要 migration 或兼容读取 |
| TileSight bridge | 当前 TileSight 模型函数、`mem_levels`、`PipelineResult` | 随 TileSight 版本升级；只改 bridge，不反向污染 decoder |

### 3.2 这样做的收益

1. **形成可读的抽象层。** 人可以直接检查一个 kernel 被识别成哪些 buffer、loop、op 和依赖，不必阅读冗长 TIR 或 TileSight 参数数组。
2. **解耦两个仓库的升级。** TileLang 改 `Call` 参数或 builder 时，修改对应 decoder；TileSight 改函数签名或模型分类时，修改 bridge。两边不直接互相依赖内部对象。
3. **让错误可定位。** 问题可以被划分为 elaboration、census、decode、plan generation、validation 或 model invocation，而不是都表现成一个错误 latency。
4. **支持增量扩展。** 新增 tile-op decoder、expression decoder 或 model adapter 不要求重写总流程。
5. **支持多种分析后端。** 同一 `KernelPlan` 可用于 TileSight、静态 FLOPs/bytes 统计、可视化、模型对比或未来的校准器。
6. **便于 golden test 和回归。** 可以分别固定 `semantic.tir`、`census.json`、`plan.json` 和 `profile.json`，准确判断一次升级改变了哪一层。
7. **支持缓存和复现。** 只要 kernel specialization、compiler commit、target 和 plan schema 相同，就能基于 structural hash 复用中间产物。
8. **保留未知信息。** 不能 decode 的节点仍以 `OpaqueOp`、未消费 annotation 或 census 记录存在，避免“程序能跑但结果不可信”。
9. **为组合 kernel/DAG 留出空间。** 单 GEMM 模型和多 op overlap 模型可以消费同一份 loop tree 与 dependency graph，不需要第二套前端。

### 3.3 解析原则

#### 全树 census，按结构 decode

adapter 不逐行解析，也不只搜索几个字符串。`IRCensus` 先完整遍历 IR，记录所有节点类型、call op、annotations、memory scopes 和上下文 pattern；`DecoderRegistry` 再按节点结构和 op name 分派具体 decoder。这样既能建立当前 corpus 中所有组件的并集，又不会把统计结果误当成语义解析结果。

#### 已知结构精确解析，未知结构显式保留

每个 decoder 只处理自己声明支持的结构，并返回带来源路径的强类型 operation。不能识别的 `tl.tileop.*`、annotation 或带副作用语句必须进入 `OpaqueOp`、coverage 或 diagnostics，不能静默跳过。未知纯表达式可以保留文本和拓扑位置；未知副作用节点在 DAG 中按保守 barrier 处理。

#### 不从遍历顺序猜依赖

operation 的 read/write region、loop scope 和 buffer identity 是依赖分析的事实来源。对同一 buffer 的 RAW、WAR 和 WAW 关系显式建边；只有缺少 region 信息时才退化为保守的程序顺序。这样得到的 DAG 才能继续用于融合与 overlap 分析。

#### 版本敏感逻辑集中隔离

`TLOpBuilder`、TileLang target-dependent instruction selection 和 warp partition policy 都属于版本敏感接口，只能出现在 TileLang compatibility/decoder 层。`KernelPlan` 不保存这些对象，只保存解析后的 `mma_type`、tile shape、region 和 provenance。

## 第四章：具体实现与暂定接口

### 4.1 第一条纵向链路

```text
官方 GEMM kernel
→ kernel.get_tir(specialization)
→ IRSnapshot
→ census
→ decode
→ KernelPlan
→ validation
→ TileSight GEMM model
→ ProfileOutcome
```

每一段都产生可单独检查的产物。模型失败不能抹掉已经完成的 census 和 plan；coverage 不完整也不能伪装成成功的 latency。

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

class TileSightBridge(Protocol):
    def profile(
        self,
        plan: "KernelPlan",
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
```

`kernel` Python 对象和内存中的 `IRModule` 不要求直接序列化。持久化时保存可重建的 case manifest、IR script、structural hash 和 provenance。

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

### 4.5 KernelPlan v0 数据类型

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
    coverage: CoverageReport
    diagnostics: list["Diagnostic"]
```

`operations` 的顺序用于可读性和原始控制顺序；真正的 dataflow 由 `dependencies` 表达。嵌套循环通过 `LoopPlan.parent_id` 还原。未来若组合 kernel 需要更直接的递归形式，可以在不丢失现有字段的前提下增加 `regions/op_groups`。

### 4.6 TileSight bridge 与 ProfileOutcome

bridge 先做模型选择和字段解析，再调用具体模型：

```python
@dataclass(frozen=True)
class ProfileRequest:
    arch: object
    strict: bool = True
    hints: "AnalysisHints | None" = None

@dataclass(frozen=True)
class GemmModelInput:
    op_shape: tuple[int, int, int]
    tb_shape: tuple[int, int, int]
    wp_shape: tuple[int, int, int]
    stage_num: int
    mem_levels: Mapping[str, object]
    mma_type: str
    batch: int = 1
    row_panel: int = 1
    column_panel: int | None = None
    raster_axis: str = "legacy"

class TileSightModelAdapter(Protocol):
    model_id: str

    def supports(self, plan: KernelPlan) -> "SupportReport": ...
    def build_input(
        self,
        plan: KernelPlan,
        request: ProfileRequest,
    ) -> object: ...
    def invoke(self, model_input: object, arch: object) -> object: ...
```

模型自动选择的基本规则是：

```text
单一主 MatmulOp + 可吸收的 copy/fill/epilogue
    → TileSight GEMM model

ElementwiseOp group，按 input/broadcast pattern 分类
    → TileSight N_0 / N_1 / N_N model

ReduceOp，按单/双输入与是否跨线程分类
    → TileSight general/inter-thread reduce model

多个不可吸收的主 op 或嵌套组合
    → TileSight OpGroup + LoopNode overlap model
```

任何缺失字段都要经过统一 resolver。来源优先级建议是：

```text
verified IR fact
    > enrichment snapshot fact
    > explicit user hint
    > versioned and documented policy default
```

“policy default” 只允许用于具有明确语义默认值的字段，例如没有 software-pipeline annotation 时的 `stage_num=1`。不能用它凭空猜 `wp_shape`、未知 MMA 类型或未知数据依赖。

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
    model_id: str | None
    model_input: Mapping[str, object] | None
    metrics: Mapping[str, object] | None
    coverage: CoverageReport
    diagnostics: list[Diagnostic]
    provenance: Mapping[str, object]
```

状态语义如下：

- `complete`：strict validation 通过，模型输入全部有可信来源，结果可用于比较；
- `partial`：产生了部分模型或资源信息，但存在已声明缺口，不应与 complete 结果等价使用；
- `unsupported`：IR 成功解析，但当前没有安全的模型映射或关键字段不可得；
- `failed`：elaboration、遍历、schema 或模型执行发生异常。

### 4.7 官方 GEMM 的预期 KernelPlan 摘要

第一条用例的 plan 已能表达以下内容。`warp_tile` 不再依赖 case hint：decoder 通过 compatibility 层调用 TileLang 与 lowering 相同的目标相关 GEMM instruction selection 和 warp partition policy。

```yaml
schema_version: "0.1"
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

这里的 `launch.block=[128,1,1]` 是 semantic TIR 中的逻辑 launch。TileLang 的 Hopper lowering 会再引入 producer warp group，最终 CUDA `launch_bounds` 为 256；二者不能互相覆盖。当前 TileSight GEMM 模型消费 `mma_type=wgmma` 和逻辑 `warp_tile`。若后续模型需要 producer/consumer 的物理拆分，应由 lowering enrichment checkpoint 追加事实。

这一摘要的目的不是把 YAML 定为实现格式，而是规定可读性和信息边界。真实 JSON 应保存 provenance 和 diagnostics，不能只保存裸整数。第一条真实 GPU 验证记录见 [`gemm-validation-cn.md`](gemm-validation-cn.md)。

### 4.8 产物目录

每个 corpus case 建议保存以下可比较产物：

```text
artifacts/<case_id>/
├── case.json
├── semantic.tir
├── census.json
├── plan.json
├── profile.json
└── diagnostics.json
```

若启用补充 checkpoint，再增加 `pre_lower_tileop.tir` 或 `lowered.tir`，不能覆盖 `semantic.tir`。所有 JSON 都包含 schema version；所有结果都能回溯到 compiler/model commit。

## 第五章：从 GEMM 纵向跑通到覆盖 TileOps kernel 库

### 5.1 阶段 0：搭建可扩展骨架

先实现最小框架，不等组件目录全部确定：

- `KernelCase`、`IRSnapshot`、`CensusReport`、`KernelPlan`、`ProfileOutcome` schema；
- 完整 IR walker 与稳定 `IRPath`；
- decoder registry、model adapter registry、diagnostic 和 coverage；
- JSON 序列化和 artifact writer；
- strict validation 与 `opaque/unsupported` 行为测试。

验收标准是：给任何能成功 `get_tir` 的 kernel，census 都能完成；即使零 decoder 命中，也能生成结构完整、明确标为 unsupported 的报告。

### 5.2 阶段 1：官方 GEMM 纵向链路

以官方 `examples/analyze/example_gemm_analyze.py` 为第一条 golden case：

1. 调用 `get_tir` 并保存 `semantic.tir`；
2. census 捕获所有节点、`tl.tileop.fill/copy/gemm`、annotations 和 scopes；
3. decode launch、buffer、loop、copy、fill、GEMM 和 read/write regions；
4. 生成可读 `KernelPlan` 和依赖边；
5. 解析 TileSight GEMM 输入；
6. 使用 TileLang 自己的 target-dependent instruction selection 和 warp partition policy 解析 `mma_type/wp_shape`；版本敏感调用集中在 compatibility boundary；
7. 生成 `ProfileOutcome`，保存 TileSight 原始模型输入和规范化 metrics。

第一阶段完成不等于“给出了一个 latency 数字”。完成条件还包括：

- census 中的 executable component 都被 decoder 消费或显式列为非模型语义；
- plan 中的 `M/N/K`、tile shape、grid、stage 和 dtype 能与原 kernel 参数交叉验证；
- 更改一个 specialization 参数会产生可解释的 plan diff；
- target 相关实现无法解析时不会猜测，能够稳定返回 `unsupported` 及缺失字段；
- 对已支持的 GEMM 能稳定调用 TileSight，并把原始模型输入与结构化 outcome 一起保存。

### 5.3 阶段 2：建立组件 census 联合目录

扫描对象分成三类，不能混为一谈：

| corpus | 目的 |
| --- | --- |
| TileLang 官方 examples/tests | 观察用户实际 kernel 写法、控制流和组合 pattern |
| TileLang `src/op` / tile-op 注册表 | 建立理论上可出现的 `tl.tileop.*` 语义组件目录和 builder 字段目录 |
| TileOps 仓库中的生产 kernel | 验证真实算子组合、特殊调度和版本使用方式 |

一个 corpus case 不是单独的 `.py` 文件，而是：

```text
source reference
+ callable/kernel factory
+ specialization/config
+ TileLang commit
+ target architecture
+ pass config
+ IR checkpoint
```

没有 specialization 的 kernel 文件无法唯一对应一棵 IR 树。对 autotune kernel，应从默认配置、测试参数和代表性边界配置中选择多个 case。

census 聚合输出至少包括：

- 节点类型并集和出现次数；
- `tl.tileop.*` 名称并集；
- 每种 `TLOpBuilder` 返回类型和可见字段；
- annotation key 并集；
- memory scope 并集；
- `Call`、loop、buffer access 的上下文 pattern；
- 未知/冲突 pattern 的最小复现 case。

### 5.4 阶段 3：按语义簇扩展 decoder

支持顺序按“出现频率 × TileSight 模型可用性 × 对其他 op 的基础价值”排序：

1. buffer、loop、thread binding、copy、fill、GEMM；
2. elementwise expression、cast、broadcast；
3. reduce 与 inter-thread reduce；
4. atomic、transpose、cumsum/cummax；
5. async copy、TMA、WGMMA、TCGEN05、sparse GEMM；
6. barrier、cluster、warp specialization 和复杂 control flow；
7. im2col 等专用 tile-op 及组合 kernel pattern。

TileLang v0.1.12 中已观察到的主要 tile-op family 包括 `copy/async_copy/tma_copy`、`fill`、`gemm/wgmma_gemm/tcgen05_gemm`、sparse GEMM、`reduce`、atomic、`transpose`、`cumsum/cummax`、`im2col` 等。实际支持清单以 census 产物为准，不以人工列表为最终事实源。

每个新 decoder 需要三类测试：

- 单节点/最小 IR 单元测试；
- 官方 kernel 的 plan golden test；
- 对未知字段、版本变化和不完整 read/write 的负向测试。

### 5.5 阶段 4：扫描 TileOps 并建立支持矩阵

对 TileOps kernel 建立机器可读 manifest：

```text
case_id
operator family
source path
kernel factory
representative specializations
target(s)
expected major semantic ops
expected TileSight model family
```

每次扫描得到一张支持矩阵：

| case | get_tir | census | decode | plan valid | model | outcome | unknown components |
| --- | --- | --- | --- | --- | --- | --- | --- |
| example_gemm | pass | pass | complete | pass | gemm | complete/partial | ... |
| ... | ... | ... | ... | ... | ... | ... | ... |

状态必须是 `complete / partial / unsupported / failed` 之一。对 TileSight 尚无模型的 op，完成 decode 和 `KernelPlan` 仍然有价值，但 outcome 应是 `unsupported`，不能制造 profiling 数字。

### 5.6 阶段 5：组合 kernel 与 DAG profiling

单 op 模型稳定后，把同一 plan 中的多个主 op 转成 TileSight `OpGroup` 和递归 `LoopNode`：

1. 根据 read/write region 生成 RAW/WAR/WAW 边；
2. 根据原控制流、barrier 和未知副作用补充 control/sync edge；
3. 按 loop tree 构造递归 region；
4. 把每个已支持 op 映射为 hardware usage；
5. 调用 overlap analysis，在合法拓扑序内建模 pipeline overlap；
6. 若存在没有资源模型的 opaque 主 op，整体结果最多为 partial。

需要专门防止两类错误：一是把 AST 中相邻的 op 误判为可 overlap；二是因为未知 op 没有 decoder 就把它从 DAG 删除。

### 5.7 Corpus 与回归策略

官方 corpus 应拆成 discovery set 和 holdout set：

- discovery set 用来发现组件并开发 decoder；
- holdout set 用来验证规则不是针对少数脚本硬编码；
- 持续记录“新增 case 带来的新组件数”饱和曲线；
- TileLang 和 TileSight 升级时重跑完整矩阵，分别比较 census、plan 和 profile diff。

一个版本可宣称“支持”的最低条件是：

```text
所有纳入范围的 case 都能生成 census；
所有 executable component 都被 decode、partial 或 unsupported 显式分类；
所有 complete outcome 都通过 strict plan validation；
不存在静默 unknown；
同一输入和版本能复现同一 plan/model input；
关键 profiling 结果有实测校准或误差报告。
```

### 5.8 建议的首批实现任务

按依赖顺序，第一批 PR/commit 可拆为：

1. schema、registry、diagnostic、artifact 基础设施；
2. TIRX 全树 census；
3. buffer/loop/launch decoder；
4. `TLOpBuilder` 封装及 copy/fill/GEMM decoder；
5. `KernelPlan` generator、dependency builder 和 validator；
6. TileSight GEMM bridge 与 `ProfileOutcome`；
7. 官方 GEMM golden case；
8. corpus runner 和组件联合报告；
9. elementwise/reduce decoder 与对应 TileSight bridge；
10. TileOps 支持矩阵与 DAG 阶段。

## 当前决策与待验证项

已经形成的设计决策：

- 主解析层是 `get_tir` 后、`LowerTileOp` 前的高层语义 TIRX；
- 主入口先使用 `semantic_tir`，布局相关字段再通过可选 checkpoint 补充；
- 解析过程是“全树 census + registry 驱动的结构 decode”，不是字符串或逐行解析；
- `KernelPlan` 是稳定、可读、可序列化的中间边界；
- 用户不显式指定 kernel 模型类别，由 bridge 自动选择；
- 用户需要提供 specialization 和 arch；临时 hint 必须可追踪且不能掩盖缺口；
- 普通 `T.gemm` 的实际 MMA family 由 TileLang 按 target 选择，decoder 必须复用该选择逻辑，不能只读显式 `isWgmma/isTcgen05` flag；
- 未知组件保留拓扑位置，副作用未知时按保守屏障处理；
- profiling 结果始终携带 coverage、diagnostics 和 provenance。

第一条 GEMM 链路已完成的验证：

1. `wp_shape` 可由 `TLOpBuilder` 还原的 GEMM 对象、target-dependent instruction selection 和 warp partition policy 得到；
2. `global → shared → fragment → shared → global` copy path 可恢复 global operand/output dtype，并映射为 TileSight `mem_levels`；
3. `rasterization2DRow(panel=10)` 可映射为 `row_panel=10, raster_axis=legacy`；
4. H200 上普通 `T.gemm` 会自动选择 `wgmma`，而不是节点 flag 初始显示的 `wmma`；
5. 官方风格 1024³ FP16 GEMM 的 6/6 executable components 均完成 decode，GPU 正确性通过，`ProfileOutcome.status=complete`；
6. H100 PCIe 的五组尺寸扫描排除了 H200 NVL/SXM profile 不匹配这一单一解释；NCU 确认 semantic TIR 中 128 个逻辑线程在 Hopper lowering 后成为 256 个物理线程，且最终 kernel 受寄存器限制只能驻留 1 CTA/SM，而当前 TileSight 估算为 3；
7. 因此需要在语义 `KernelPlan` 之外增加 lowering enrichment/`PhysicalExecutionPlan`。它追加物理执行事实，但不能覆盖语义 launch 和数据流。

仍需验证的事项：

1. `TLOpBuilder`、GEMM instruction selector 和 policy 在 TileLang 版本矩阵中的字段及调用稳定性；
2. `wgmma/tcgen05` 的更多 tile/policy，以及显式 `T.wgmma_gemm/T.tcgen05_gemm`；
3. 设计稳定的 lowering checkpoint，从 CUDA/cubin metadata 提取物理 block、warp specialization、register/shared-memory footprint 和 occupancy limit；
4. A100 TileSight arch 缺失新模型接口的上游兼容问题；
5. 为 TileSight GEMM 入口增加显式物理资源/occupancy 输入后，区分 occupancy/wave 误差和单 warpgroup WGMMA pipeline 吞吐误差；
6. TileSight 结果与多 tile、stage、rasterization 配置 GPU benchmark 的误差分布和可接受阈值。

# TileOps 算子扫描问题台账

本文记录在 TileOps 算子扫描期间发现、但尚不足以形成稳定公共抽象的问题。它不是实现计划，也不代表其中的候选方案已经被接受。

扫描阶段遵守以下约束：

- 先保存原始事实、复现实验和影响范围，再讨论公共接口；
- 不因单个 GEMM、Attention 或其他 kernel 的表现，向 `KernelPlan` 增加算子专用字段；
- 不用 buffer 名、函数名或 kernel family 标签代替可验证的 IR/编译产物事实；
- 候选方案必须经过多类算子扫描后统一评审，才能进入架构和实施计划；
- 临时实验可以验证假设，但不得静默成为生产 cost 修正。

## 问题状态

- `observed`：已有可复现证据，尚未完成跨算子审计；
- `investigating`：正在收集更多算子或测量证据；
- `design-review`：信息边界和候选接口已足够清楚，可进入设计评审；
- `accepted`：方案已通过评审，可以另立实施任务；
- `rejected`：候选解释或方案已被证据排除；
- `resolved`：实现、测试和文档均已完成。

## SCAN-001：跨 CTA 地址复用缺少稳定表达

状态：`observed`

### 观察

在 H200 上扫描 TileOps 的单 kernel GEMM 时，测试配置为：

```text
M=128, N=16896, K=8192
CTA tile=128x128x64
grid=(132, 1, 1)
```

所有 132 个 CTA 在同一 K 轮读取相同的 A tile，而各自读取不同的 B tile。这个事实来自全局 buffer 的索引关系，不来自 `A`/`B` 的名字：改变 N 方向的 CTA 坐标不会改变 A 的源地址，却会改变 B 的源地址。

当前 memory cost 把每个 CTA 的两个 16 KiB TMA 请求都计入 DDR 流量，因此不能表达这种跨 CTA 的地址等价关系。实验性地只减少 A 的 DDR demand 后，模型明显靠近 CUPTI，但这还不能证明该修正具有正确的公共边界：

| 项目 | 结果 |
|---|---:|
| 未计跨 CTA 复用的 steady II | 1211.590 ns |
| 实验性计入 A 广播后的 steady II | 833.701 ns |
| CUPTI K-sweep 拟合 steady slope | 620.880 ns / K64 |
| CUPTI 拟合 `R²` | 0.999934 |

上述数字只用于说明缺失事实确实影响 cost，不用于接受某个修正公式。

### 为什么不能直接保存 `A_reuse_factor=grid_n`

- 左右操作数、转置和 layout 改变后，复用方向会改变；
- 非 GEMM kernel 没有稳定的 `A`/`B` 语义；
- tail wave、持久化调度和不同 CTA raster 下，实际同时活跃的地址集合不同；
- “唯一 DDR 地址量”和“每个 CTA 的 L2/TMA/SMEM 交付量”不是同一个量；
- 非仿射索引、间接寻址、alias 和动态 shape 可能无法静态证明复用。

因此，单独保存一个由 GEMM shape 推导出的倍数会把算子语义、访问分析、空间调度和 memory cost 混在一起。

### 候选方向（未接受）

先在与 TileSight 无关的事实层描述访问映射：

```python
BufferAccess(
    buffer=...,
    region=(...),
    execution_axes=(...),
    address_axes=(...),
    invariant_axes=(...),
)
```

再由独立分析生成带证据的派生结论：

```python
ReuseEvidence(
    access_id=...,
    scope="full_grid",
    invariant_axes=(...),
    unique_regions=...,
    total_accesses=...,
    reuse_factor=...,
    proof="affine_index_invariance",
)
```

cost 后端可以分别消费唯一 DDR footprint 与 CTA 级交付量；无法证明时保持保守估计。该方案仍需回答：

1. `BufferAccess` 应属于 `KernelPlan` 基础事实，还是可重建的 analysis view；
2. 如何表示 wave/raster/persistent scheduling 对复用范围的约束；
3. 哪些 affine、symbolic 和 layout expression 可以可靠 canonicalize；
4. TileLang TIR 与 lowering 后地址计算不一致时，以哪个 checkpoint 为准；
5. elementwise、reduction 和 attention 中是否能复用同一表达，而不引入 family 特例。

### 暂缓决定

扫描结束前，不在正式 graph/cost 接口保留 `full_grid_cta_reuse_factor` 一类快捷字段。GEMM 的实验结果保留为设计证据，等其他类型算子暴露出访问与空间调度需求后统一建模。

## SCAN-002：TMA workload calibration 与真实 bundle 尚未精确匹配

状态：`observed`

### 观察

现有 H200 calibration 中最接近的是 stage-3、两个 8 KiB 请求的 TMA workload；本次 TileOps GEMM 每轮是两个 16 KiB 请求，并且一个源地址跨 CTA 复用、另一个流式读取。当前 fallback 将两个 TMA phase 串行计费，得到的 steady II 仍比 CUPTI K-sweep slope 高约 34%。

### 候选方向（未接受）

- 增加与真实 producer workload 相符的 calibration，而不是测完整 GEMM；
- calibration key 区分请求尺寸、request bundle、stage 数、消费方式和可证明的源地址模式；
- 审计 TileSight resource order 对同一 TMA engine 上多请求的组合方式；
- 保持 calibration evidence、capacity fallback 和最终 composition 分层可审计。

### 暂缓原因

在访问复用与 memory demand 的事实边界确定前，提前固化 calibration key 可能把两个问题混合。当前数据作为后续设计输入保存，不用于新增特例。

## SCAN-003：标量 `local.var` 控制状态与有效计算的边界

状态：`investigating`

### 观察

TileOps GEMM lowering 中的 `gi_prod`、`gi_cons` 等标量 `local.var` store 用于 pipeline/barrier 控制，不应成为 elementwise cost phase。按变量名排除显然不稳定；仅依据“整数、标量、`local.var`”过滤也可能误伤真正参与地址或数值计算的标量状态。

### 候选方向（未接受）

- 保留所有 scalar state 的定义、使用和 source path；
- 根据 use-def、消费者类型和 side effect，将其区分为 schedule control、address state、numeric state 或 unknown；
- unknown 不静默消失：它可以不形成独立 cost phase，但必须进入 coverage/diagnostic；
- `setmaxnreg`、barrier parity 和 pipeline index 等显式 intrinsic 可提供控制用途证据，不能依赖变量名。

### 扫描要求

在 elementwise、reduction 和 attention 中检查 scalar local state 的真实用途，确认分类集合是否完备，再收紧 decoder 边界。

## SCAN-004：仅凭 buffer scope 不能决定 copy transport

状态：`observed`

### 观察

真实 TileOps `ReluFwdOp` 的 register-copy 路径被建成：

```text
global -> local.fragment -> compute -> global
```

当前 graph builder 把最后一个 `local.fragment -> global` copy 标成 `tma_store`。生成 CUDA 实际是一条普通的向量化 global store：

```cpp
*(uint4*)(y + offset) = *(uint4*)(y_reg);
```

真实 `SumFwdOp` 的 `global -> shared.dyn` copy 当前被标成 `tma`，但生成 CUDA 是各线程执行的普通向量 load/store；代码中没有 TMA 或 `cp.async`。它的 fragment 输出同样是带谓词的普通 global store，而非 TMA store。

### 影响

相同的 source/destination scope 可以由同步 LD/ST、vector LD/ST、`cp.async`、TMA 或其他 lowering 实现。scope 只描述数据位于哪里，不能证明使用了哪个传输引擎。错误的 engine 会直接改变 TileSight resource demand、overlap 和 II。

### 候选方向（未接受）

- SemanticPlan 保留 copy region、scope 和原始 tile-op/intrinsic identity，不提前伪造物理引擎；
- PhysicalPlan 从 lowering checkpoint、generated CUDA 或 binary fingerprint 提供 transport evidence；
- graph phase 可以先使用 `engine="unknown_copy"`，由 cost component 根据 evidence 绑定；
- 若某个 TileLang intrinsic 的语义契约明确保证 transport，可由版本化 decoder 提供高置信度 evidence；
- 缺少 transport evidence 时必须降级并报告，不能由 global/shared scope 默认选择 TMA。

### 进入设计评审的条件

至少覆盖 register-copy elementwise、同步 global/shared reduction、pipeline `T.copy`、显式 `tma_copy` 和 output store，形成相同 scope 下不同 transport 的对照组。

## SCAN-005：elementwise 表达式统计混入地址计算且遗漏谓词语义

状态：`observed`

### 观察

TileOps ReLU 的真实计算是每元素一次 compare/select：

```text
y = x > 0 ? x : 0
```

当前提取得到：

```text
expression_ops = ["multiply", "add"]
cuda_flops = 4096
element_count = 2048
```

其中 multiply/add 来自 fragment 下标 `i * npt + j`，不是 value computation；反而 `GT` 与 `tirx.if_then_else` 没有进入 workload 描述。

### 影响

- arithmetic、predicate、select、cast 和 SFU 的资源需求会被错误计数；
- layout/indexing 变化会在数值表达式不变时改变 cost key；
- softcap、activation 和 mask 等复合 elementwise graph 尤其容易失真。

### 候选方向（未接受）

- 对 BufferStore 明确区分 destination indices、BufferLoad indices 与 stored value expression；
- 只遍历 value expression 建立 typed expression DAG；
- BufferLoad 作为叶节点，其索引表达式进入 access analysis，而不进入 value FLOPs；
- compare/select、logical、cast、transcendental 与普通 arithmetic 使用可扩展 opcode taxonomy；
- 保留不能分类的 value node，并在 cost fidelity 中暴露。

## SCAN-006：semantic reduction 不足以确定 cross-thread reduction cost

状态：`observed`

### 观察

`SumFwdOp(shape=(4096, 1024), dim=-1)` 的 semantic decoder 已获得：

```text
reducer=sum
reduction_extent=1024
output_elements_per_CTA=8
threads=128
```

但 `cross_thread=null`，execution scope 被标记为需要 layout/lowering enrichment。生成 CUDA 明确包含：

```cpp
tl::AllReduce<tl::SumOp, 128, 1, 0, tl::NamedBarrier<128>>::run(...)
```

当前 physical extractor 没有形成对应 instruction/workload fingerprint，cost 因而全部来自 resource-capacity fallback。

### 影响

reduction extent 相同的实现可能使用 warp shuffle、多个 warp、shared workspace、named barrier 或多阶段 reduction，其 latency 和可重叠关系不同。仅按 FLOPs/吞吐计费不能表达 dependency chain 与同步成本。

### 候选方向（未接受）

- semantic 层保留 reducer、维度、layout 和线程映射中可直接证明的事实；
- lowering/physical 层识别 cross-thread topology、warp 数、barrier/workspace 和生成的 reduction primitive；
- workload component 用统一 fact view 生成 reduction calibration key；
- calibration 面向完整 reduction primitive/workload，而不是单条加法或完整 kernel。

Attention 扫描还发现 semantic `layout_map` annotation 尚未被消费。它可能正是恢复 fragment/thread mapping 与 reduction execution scope 的证据之一，但在完成 annotation schema 审计前不能直接绑定到某个 reduction 特例。

## SCAN-007：模型 latency scope 与 CUPTI 比较口径必须显式对齐

状态：`observed`

### 观察

锁频 H200、20 次独立输入 slab 的 CUPTI activity 结果：

| case | CUPTI kernel avg | 模型 `kernel_body` | 模型 `kernel_total` |
|---|---:|---:|---:|
| ReLU `(4096,1024)` | 5.174 µs | 2.423 µs | 4.423 µs |
| Sum `(4096,1024), dim=-1` | 5.027 µs | 2.423 µs | 4.423 µs |
| GELU-erf `(4096,1024)` | 8.960 µs | 2.423 µs | 4.423 µs |
| Add-broadcast `(4096,1024)+(1024,)` | 5.675 µs | 0.103 µs | 2.103 µs |
| Sum-tiled `(512,32768), dim=-1` | 10.490 µs | 4.846 µs | 6.846 µs |

`kernel_total` 当前在 `kernel_body` 上增加固定 2 µs launch overhead。CUPTI CUDA activity timestamp 是设备上的 kernel execution interval，不应因为数值更接近就与包含 host/launch 假设的 scope 比较。

### 候选方向（未接受）

- 为每种 estimate 明确定义起止边界和可比较的测量方法；
- validation 工具按 scope 拒绝不匹配的比较；
- 报告中把 device kernel duration、host launch overhead 和端到端 latency 分开展示；
- launch overhead 需要独立 calibration，不能用于弥补 kernel-body cost 缺失。

## SCAN-008：隐含在 BufferStore 中的 global access 没有进入 memory cost

状态：`observed`

### 观察

TileOps broadcast Add 使用 direct/explicit elementwise TIR：global BufferLoad 直接嵌在 global BufferStore 的 value expression 中，没有独立 `T.copy`。当前 semantic op 能记录输入、输出 region 和一次 `add`，但 graph phase 只有：

```text
engine=cuda
cuda_flops=1024 per CTA
bytes=0
```

因此两个 global read 和一个 global write 完全没有形成 memory demand。对于 `(4096,1024)+(1024,)`，模型 `kernel_body=0.103 µs`，而 CUPTI 为 `5.675 µs`。

### 影响

是否显式写 `T.copy` 是 TileLang 编程策略，不应决定 adapter 是否看得到内存流量。把每个 BufferLoad/Store 都拆成独立 schedule phase 也不一定正确，因为同一 elementwise instruction 的计算和 load/store 可能构成一个不可任意重排的 workload。

### 候选方向（未接受）

- 每个 operation 同时保留 value DAG 与 read/write access footprint；
- workload component 可为一个 phase 生成 CUDA、SFU、LD/ST、L2、DDR 等多种 resource demand；
- 只有 IR/physical evidence 证明存在异步或可独立调度的 load/store 时，才拆成独立 phase；
- broadcast operand 的唯一 footprint 与 CTA 交付量继续由 SCAN-001 的统一 access/reuse 分析处理。

## SCAN-009：finite CTA graph 丢失嵌套 serial-loop multiplicity

状态：`observed`

### 观察

TileOps tiled Sum `(512,32768)` 每个 CTA 通过 `T.Serial(2)` 处理两个 `16384` 列 tile。SemanticPlan 保留了 extent 为 2 的 serial loop，且 load/cast/reduce/accumulate operation 都属于该 loop。

当前 generic graph 在没有 software-pipelined loop 时选择整个 `blockIdx.x` 容器作为：

```text
finite_cta_body(iterations=1)
```

随后把其中每个 operation 只放入一次扁平 phase sequence。于是 32 KiB load、tile reduction 和 accumulator update 都只计一次，真实每 CTA 的两轮工作被折叠成一轮。模型 `kernel_body=4.846 µs`，CUPTI 为 `10.490 µs`。

### 候选方向（未接受）

- graph region tree 保留嵌套 finite loop，而不是只保留一个 periodic loop 加扁平 phase；
- 对完全可展开且无 loop-carried state 的小循环，可以有带 proof 的 workload multiplicity 化简；
- 存在 accumulator、barrier、条件分支或异步阶段时保留显式 loop/carry；
- symbolic extent、tail predicate 和嵌套 loop 的 unknown 行为必须定义；
- TileSight lowering 需要明确如何消费 finite nested region 与最外层 steady periodic region。

### Attention 补充证据

H200 persistent prefill 中存在两个彼此独立的 `loop_range` consumer loop，以及外围 extent=2 的 ping-pong/consumer 分支。当前仍选择 `finite_cta_body(iterations=1)`，将 97 个 phase 扁平排列。这个案例说明问题不只是给 work bytes 乘一个常数：循环具有 actor、carry、barrier 和条件退出语义，必须保留 region 结构。

## SCAN-010：TileOps runtime-selected builder 没有稳定 introspection seam

状态：`observed`

### 观察

普通 ReLU、GELU、broadcast Add 和非 tiled Sum 的已选 `Kernel` 都能通过 `kernel.kernel.get_tir(...)` 重建实际 TIR。tiled `ReduceKernel` 则在 `forward()` 中根据 runtime-bound config 调用私有 `_simple_reduce_kernel_tiled(...)`，并不把返回的 builder 保存到 `selected.kernel`。

本次扫描只能临时拦截私有 factory，得到实际 forward 使用的 builder：

```text
runtime_builder_factory_calls=1
selected_kernel_exposes_actual_builder=false
```

这种拦截适合发现问题，不适合作为 adapter 产品接口。

### 候选方向（未接受）

- TileOps `Kernel` 提供稳定的 analysis/introspection 方法，给定已绑定 call/config 返回实际 builder、specialization 与 provenance；
- 或在第一次 forward 后保存实际 program specialization，并由 `Op.iter_kernels()` 相邻接口枚举；
- 接口必须覆盖 lazy factory、autotune winner、multi-kernel op 和同一 Kernel 对象的多 shape specialization；
- adapter 只消费正式 seam，不能依赖私有 factory 名或 monkeypatch。

### 与用户入口的关系

“用户指定文件和函数”适用于一个可直接重建的 TileLang factory；从 TileOps `Op.forward()` 自动找到实际 specialization 是额外集成层，二者不能混为一个脆弱的反射机制。

## SCAN-011：控制 intrinsic 不能只被“排除出 cost phase”

状态：`observed`

### 观察

真实 H200 persistent prefill 的 census 包含：

```text
mbarrier wait parity       11
barrier arrive             13
wgmma wait                  8
warpgroup operand fence     8
set_max_nreg                3
named_barrier_arrive        5
storage_sync                5
fence_proxy_async           2
loop_break                  3
```

当前实现把前五类放进 `schedule_attributes.control_calls`，不再产生 cost phase；后四类因没有 decoder 成为 15 个 opaque phase。这个处理避免了把 barrier 当 arithmetic，却仍不完整：已识别的 wait/arrive/fence 目前没有转化为 dependency、event 或 resource-order fact，因此可能从调度语义中消失；未识别项则被统一保守 barrier 化，丢失各自不同的作用。

### 候选方向（未接受）

建立 typed control/synchronization facts，而不是“cost op / 忽略”二选一：

```text
BarrierInit / Arrive / Wait
WgmmaCommit / WaitGroup
ProxyFence / StorageSync
RegisterAllocationHint
LoopBreak / Predicate
UnknownControl
```

- synchronization fact 生成 graph event/dependency，必要时还可绑定 barrier service cost；
- register hint 进入 PhysicalExecutionPlan，不进入 dependency DAG；
- loop break 进入 control-flow/iteration-domain，不作为零成本普通 phase；
- 无法确定 token、参与线程域或配对关系时保持 unknown，并阻止“dependency complete”。

### 与 SCAN-003 的关系

`gi_prod/gi_cons` 等 scalar state 是否属于 control，必须通过它们与上述 typed control intrinsic 的 use-def 关系证明。单纯过滤 scalar store 会留下“调用被识别但状态关系已丢失”的另一种不完整。

## SCAN-012：actor role 不足以区分多个物理执行域

状态：`observed`

### 观察

H200 prefill 物理 CTA 为 384 threads，包含 producer warpgroup 和两个 consumer warpgroups。SemanticPlan 中两套 consumer buffer/loop（例如 `acc_s_1` 与 `acc_s_2`）都存在，但当前 graph 只有：

```text
unknown actor
producer actor
consumer actor
```

两个 consumer WG 的 phase 被合并到同一个 consumer issue sequence，无法表达它们之间可能的并行与 ping-pong。Physical extractor 同时报告：

```text
cuda_setmaxnreg_split_partial
thread_groups=[]
```

说明现有二分 pattern 不能恢复三段式 thread-group 分配。

### 候选方向（未接受）

- actor identity 与 role 分离：多个 actor 可以都具有 `role="consumer"`；
- semantic control flow、thread predicates、buffer partition 和 lowering 后 thread ranges 共同提供 actor evidence；
- PhysicalPlan 保存每个 group 的 thread/warp range、register allocation 与 source provenance；
- graph component 根据事实建立 `consumer_0`、`consumer_1` 等稳定内部 identity，而不是根据变量后缀命名；
- 部分恢复时保留多个候选 partition 或 unknown domain，不把它们静默合并为一个顺序 actor。

## SCAN-013：persistent loop 的 symbolic trip count 与退出条件缺少统一表达

状态：`observed`

### 观察

H200 square-causal prefill 是单 kernel persistent 路径，grid 为 132 CTA。TIR 中 producer 和两个 consumer 分别含 symbolic `loop_range`，并通过 `tl.loop_break` 条件结束。当前 graph 选择 `blockIdx.x` 作为一次性的 finite body，既没有 steady KV/persistent loop trip count，也没有表达 break predicate 与 CTA work assignment。

结果是 graph 虽然保留了大部分 primitive，却不能定义可靠的 first iteration、steady II 或完整 grid latency。系统正确返回 `structure_only/incomplete`，没有输出伪造 latency；同一 case 的 CUPTI kernel average 为 `82.302 µs`，仅作为后续修复的验证基准。

### 候选方向（未接受）

- 区分逻辑 attention/KV iteration、consumer ping-pong iteration和 persistent work-queue iteration；
- 以 region + symbolic domain + predicate 表达退出，而不是将 `loop_break` 当普通 op；
- 空间模型显式描述 132 persistent CTA 如何消费 query/head tile work units；
- first/steady/drain 的边界从同一 region graph 推导，不能由 kernel family 名称补齐；
- 先验证 tiled reduction 的 finite nested loop，再扩展到带动态 break 的 persistent loop。

## SCAN-014：layout 承载的逻辑 work multiplicity 未进入 elementwise workload

状态：`observed`

### 观察

真实 `SoftmaxFwdOp(shape=(4096,1024), dim=-1)` 选择 `block_m=16, threads=256`，每个 CTA 处理 `16×1024` 个元素。semantic buffer region 和 copy bytes 均保留了这一 tile：

```text
x_f32 shape = (16, 1024)
global/shared copy = 32768 bytes per CTA
reduction_extent = 1024
reduction output_elements = 16
```

但四个 inline elementwise phase 的 `element_count` 都是 `1024`。其中 `subtract+exp` 实际应覆盖 `16×1024` 个值，当前 graph 只产生 `1024` 次 subtract 和 `1024` 次 SFU exp demand。原因不是 softmax 分类失败，而是 `block_m=16` 的映射由 layout 表达，不能从显式 parallel loop extent 的简单乘积恢复。

锁频 H200 上，capacity-only 模型的 `kernel_body=2.948 µs`，CUPTI kernel average 为 `15.994 µs`；当前数字不能用于单独反推缺失 multiplicity 的修正系数，但证明这一遗漏会直接改变资源下界。

### 候选方向（未接受）

- operation 的逻辑迭代域来自 destination region、value expression 与 layout/thread mapping 的联合事实，而不是只乘显式 `parallel/vectorized` loop；
- 保存“逻辑元素域”和“物理 lane 执行域”两种表示，并记录二者之间的映射证据；
- workload component 只消费经过验证的 multiplicity；无法证明时标记 unknown，不能默认为 1；
- 该机制需同时验证 Softmax、RMSNorm、broadcast elementwise、reduction epilogue 和 Attention score transform。

## SCAN-015：非 rank-2 buffer 上的 contraction 无法恢复全局 GEMM 域

状态：`observed`

### 观察

真实 `Conv2dFwdOp` 的 `1×1` 路径只执行一个 `Conv2d1x1Kernel`。输入为 `(1,128,64,64)`，weight 为 `(256,128,1,1)`，所选 tile 为 `64×128×128`。decoder 正确识别了一个 WGMMA matmul 及三个 copy，但得到：

```text
MatmulOp(m=0, n=0, k=0,
         tile_m=64, tile_n=128, tile_k=128)
GLOBAL_GEMM_SHAPE_UNRESOLVED:
  traced buffers are not static rank-2 matrices
```

TileSight GEMM cost component因全局 M/N/K 非正而拒绝 lowering。锁频 H200 CUPTI 主 kernel average 为 `3.819 µs`，没有伪造模型结果。

### 候选方向（未接受）

- 不按“Conv”名称增加特例；从 loop domain、copy region 和 affine index map 恢复 contraction 的 free/reduction axes；
- `MatmulOp` 可保留 tile-local MMA 事实，同时由独立的 contraction-domain evidence 提供全局 work shape；
- flatten、padding、stride、dilation、group、predicate 和 tail 不能被一个无 provenance 的 M/N/K 三元组吞掉；
- 先覆盖可证明等价于 dense contraction 的 `1×1/stride=1/padding=0/groups=1`，无法证明的卷积保持不完整。

## SCAN-016：RNG primitive 与状态依赖缺少 typed semantic fact

状态：`observed`

### 观察

真实 `DropoutFwdOp(shape=(4096,1024), p=0.5)` 只执行一个 `DropoutKernel`。census 看见：

```text
tl.rng_init          1
tl.rng_rand_float    1
```

当前 SemanticPlan 将 `tl.rng_init` 保留为 opaque；`tl.rng_rand_float` 没有进入 elementwise 的 value workload，最终只记录每元素一次 multiply。于是 semantic coverage 为 `1/2`、dependency 不完整，模型正确拒绝输出 latency。锁频 H200 CUPTI kernel average 为 `5.659 µs`。

### 候选方向（未接受）

- 建立 RNG init/generate/advance 的 typed facts，显式保存 algorithm、state/counter domain、生成宽度、dtype 和消费关系；
- RNG generate 可以是 elementwise phase 的多资源 demand，但 state 初始化与 counter dependency 不能被压成普通 FLOP；
- calibration 面向可迁移的 RNG workload signature，不测完整 Dropout kernel；
- 不认识的 RNG intrinsic 必须保持 opaque，不能因为输出数值有限而宣布 semantic complete。

## SCAN-017：单 CUDA kernel 内的多个顶层 region 无统一 graph 表达

状态：`observed`

### 观察

真实 `FFTC2CFwdOp(shape=(1024,1024), complex64)` 只跨越一个 TileOps `FFTC2CKernel`，该对象也正是 `Op.iter_kernels()` 枚举的对象。semantic extraction 保存了 30 个 loop、54 个 elementwise operation 和两个 `tirx.tvm_storage_sync` opaque operation；生成 CUDA 是单个 `_fft_lut_main_kernel`，含三段 extent=10 的 stage loop 和 `__syncthreads()`。

同一个 PrimFunc 中存在多个有 operation 的 `blockIdx.x` launch container。当前 `infer_primitive_graph_options()` 只接受唯一 pipelined loop或唯一 `blockIdx.x` container，因此抛出：

```text
kernel without a unique pipelined loop needs one blockIdx.x container
or explicit PrimitiveGraphOptions
```

手工指定其中一个 container 会静默丢掉另一个 region 的工作，并不是正确解法。锁频 H200 CUPTI 中 TileOps 主 kernel average 为 `24.771 µs`。

### 候选方向（未接受）

- SchedulePlan 的 root 必须是可嵌套的 sequence/loop/branch/parallel/actor region tree，而不是“选择一个 periodic loop 后收集其 operations”；
- 多个 launch/native region 是否映射到一个 CUDA kernel，由 lowering/physical provenance 明确，不按顶层 loop 数猜测；
- `storage_sync` 应进入 SCAN-011 的 typed synchronization fact，并成为 region 间 dependency；
- explicit graph options 只允许选择/覆盖可验证的边界，不能成为忽略未选 region 的逃生口。

### Op 前处理的计时边界

FFT `Op.forward()` 还会为 real/imag contiguous preparation 每次发射两条 PyTorch copy kernel。CUPTI 中它们共 40 instances，而 TileOps FFT 主 kernel 为 20 instances。当前 Kernel 边界记录成功定位了唯一 TileOps kernel；报告必须继续区分 `tileops_kernel`、`op_cuda_preparation` 与 `op_total_device_time`，不能把准备 kernel 混入 adapter 的 kernel-body 验证。

## SCAN-018：graph inference 异常逃逸公共 profiling API

状态：`observed`

### 观察

FFT 的 semantic extraction 已成功，但 `profile_tilelang_kernel()` 在 graph option inference 处直接抛出 Python `ValueError`，没有返回 `AdapterProfileReport`、stage result 或 adapter-owned diagnostic。扫描 harness 只能额外捕获异常并再次调用 `analyze_primfunc()`，才保住 census 与 SemanticPlan；这不是生产恢复路径。

### 影响与候选方向（未接受）

- 这是 Phase 6 错误边界的漏口，不是 FFT 专用问题；任何新的 graph 形态都可能触发；
- orchestration 中 semantic、graph inference、graph build、lowering 和 model 必须各自位于稳定 boundary 内；
- 已完成的前序 stage artifact 应随 incomplete report 返回；
- `KeyboardInterrupt` 等控制异常继续上抛，普通 unsupported/external/internal failure 转成稳定 diagnostic；
- 补充后置条件：公共 API 的普通失败不得裸抛，且失败 stage 之前的 artifact 与 coverage 不丢失。

## SCAN-019：semantic complete 不等于 cost fidelity 足以预测实现 latency

状态：`observed`

### 观察

RMSNorm 与 Softmax 都能形成 dependency-complete graph，但本地 calibration registry 对它们没有 exact workload match；所有 phase 均使用 TileSight H200 resource-capacity fallback：

| case | semantic / schedule | exact phase | capacity phase | 模型 `kernel_body` | CUPTI kernel avg | 低估 |
|---|---|---:|---:|---:|---:|---:|
| RMSNorm `(4096,4096)` | `8/8` complete | 0 | 8 | 9.693 µs | 19.928 µs | 51.4% |
| Softmax `(4096,1024)` | `11/11` complete | 0 | 11 | 2.948 µs | 15.994 µs | 81.6% |

这里没有用 CUPTI 反向修补 phase cost。差距同时受到 SCAN-004 的 transport、SCAN-006 的 reduction topology、SCAN-014 的 logical multiplicity，以及缺少 SFU/reduction/copy workload calibration 等因素影响，不能归结为一个 kernel-family 系数。

### 候选方向（未接受）

- completeness 与 fidelity 继续使用两套正交指标；`complete + capacity-only` 只能解释为 achievable resource bound；
- 在统一事实修正后，为 SFU dependency chain、cross-thread reduction、同步/向量 LDST 和 RNG 等可迁移 workload 增加 component 与 calibration；
- composition 报告逐 phase 暴露 exact/mixed/capacity/unknown evidence，验证工具不能只比较最终一个数字；
- CUPTI 完整 kernel duration只作为端到端验证，不成为 calibration 输入。

## 当前扫描快照

所有 GPU 数据来自 183 服务器 GPU 1：H200，SM 1500 MHz、HBM 3201 MHz 锁频；计时使用 Nsight Systems/CUPTI activity，20 次被测 launch 使用不同的预分配输入 slab，未创建 CUDA event。

| TileOps 入口 | 实际 Kernel 数 | Semantic coverage | Generic model | 主要发现 |
|---|---:|---|---|---|
| `GemmFwdOp` | 1 | complete | 可出 bound，数值待建模 | cross-CTA access、TMA workload |
| `ReluFwdOp` | 1 | complete | capacity-only | copy transport、compare/select extraction |
| `GeluFwdOp` | 1 | complete | capacity-only | `erf` 未形成 SFU demand |
| `AddFwdOp` broadcast | 1 | complete | capacity-only | inline global access bytes 丢失 |
| `SumFwdOp` single tile | 1 | complete | capacity-only | cross-thread reduction topology 缺失 |
| `SumFwdOp` tiled | 1 | complete | capacity-only | nested serial loop 被扁平化；runtime builder seam 缺失 |
| `RMSNormFwdOp` | 1 | complete | capacity-only；低估 51.4% | reduction/transport calibration fidelity |
| `SoftmaxFwdOp` | 1 | complete | capacity-only；低估 81.6% | layout work multiplicity、SFU/reduction fidelity |
| `Conv2dFwdOp` 1×1 | 1 | complete | incomplete | 非 rank-2 contraction domain 未恢复 |
| `DropoutFwdOp` | 1 | incomplete | incomplete | RNG state/workload 缺失 |
| `FFTC2CFwdOp` | 1 | incomplete | API exception | 多顶层 region、sync dependency、错误边界 |
| H200 persistent prefill | 1 | incomplete：144/159 decoded | `structure_only` | control DAG、双 consumer actor、persistent loop |

## 新问题记录模板

```markdown
## SCAN-NNN：问题标题

状态：`observed`

### 观察

- kernel/算子入口：
- TileLang、TVM 与 TileSight 版本：
- 可复现输入：
- 原始 IR/编译产物事实：
- 模型输出与 diagnostic：
- 如有测量，计时方法、设备与锁频状态：

### 影响

- completeness：
- fidelity：
- 可能受影响的其他算子：

### 候选解释与反证

- 假设：
- 支持证据：
- 尚缺证据：

### 候选方向（未接受）

- 可能新增或调整的事实：
- 消费该事实的组件：
- 必须保持的降级行为：

### 进入设计评审的条件

- 跨算子证据：
- 单元/端到端验证：
- 兼容性与迁移边界：
```

## 扫描结束后的统一评审

第二批扫描说明，当前问题不应按 GEMM、Softmax、FFT 等 family 分别修补。它们可合并成以下六条架构工作流；这些是待评审方向，不是已接受实施计划。

### A. 统一基础事实：value、access、domain 与 control

在 TileLang/TVM adapter 一侧形成同源、可审计的事实集合：

```text
RegionTree
ValueExpression
BufferAccess + affine/symbolic address map
LogicalIterationDomain + physical lane mapping
TypedControl/Sync
PrimitiveCall identity
```

这组事实共同解决 SCAN-001/003/005/008/011/014/016。extract 与 cost classification 不再分别重写一套识别逻辑；workload component 从同一 fact view 声明匹配、生成 workload signature 和解释证据。

### B. 用 region tree 替换“选一个 loop 后扁平化”

保留 finite/pipelined/persistent loop、sequence、branch、break、actor 和多个顶层/native region。由 region tree 派生 first/steady/drain、carry 与 dependency，再 lowering 到 TileSight DAG。它共同解决 SCAN-009/012/013/017，而不是分别为 tiled reduction、attention 和 FFT 增加路径。

### C. 物理实现 evidence 独立 enrichment

SemanticPlan 不根据 buffer scope 猜 transport，也不根据逻辑 thread 数猜物理 actor。generated CUDA、lowering checkpoint、binary/runtime query 负责补充：

```text
copy transport
cross-thread reduction topology
thread/warpgroup partition
register allocation
compiled occupancy
physical kernel/region identity
```

缺失时保持 unknown，并让 cost fidelity 降级。它覆盖 SCAN-004/006/012，也继续保留已验证的 semantic/physical 边界。

### D. 通用 contraction-domain resolver

从 iteration/access map 恢复 free/reduction axes，再向 GEMM workload component 投影 M/N/K；不按 Attention 或 Conv 名称路由。先用 dense GEMM 和可证明的 1×1 Conv 对照验证，再扩展到带 predicate、stride 或 group 的 contraction。对应 SCAN-015。

### E. workload component 与 calibration 分阶段扩充

先修正事实和 graph，再增加可迁移 workload：TMA/LDST bundle、WGMMA、SFU chain、cross-thread reduction、RNG 等。每个 component 同时拥有 fact matcher、workload key、calibration decoder 和 cost evidence renderer；composition 继续独立处理同一 phase 的多资源证据。capacity fallback 保留，但不得伪装成 exact prediction。对应 SCAN-002/006/016/019。

### F. 产品边界与验证

- 修复 SCAN-018 的公共 API 错误 containment，并保留成功的前序 artifact；
- 通过正式 TileOps introspection seam 解决 SCAN-010，扫描期 monkeypatch 不进入产品；
- 报告区分 kernel body、launch、Op CUDA preparation 和多-kernel Op；本轮仍只承诺单 TileOps kernel；
- 建立保留矩阵：GEMM、broadcast elementwise、GELU、single/tiled reduction、RMSNorm、Softmax、1×1 Conv、Dropout、FFT、persistent Attention；
- 每个 gate 同时检查 structural facts、coverage/fidelity、diagnostic 和 CUPTI scope，不以“最终数字接近”替代结构正确性。

### 建议实施顺序

1. 先评审 A+B 的 schema 与 TileLang/TileSight 边界，这是后续工作的依赖；
2. 紧接着修复 F 中的错误 containment，使后续所有 unsupported case 都可审计；
3. 实现 A+B 的 extractor 与 generic graph，并用 elementwise/reduction/FFT 做结构 gate；
4. 实现 C+D，并用 GEMM、1×1 Conv、reduction、Attention 做物理与 contraction gate；
5. 最后扩充 E 的 microbenchmark/calibration，重新执行全部 CUPTI 数值 gate；
6. 全部稳定后才开展全 TileOps repo 扫描和多-kernel Op 支持。

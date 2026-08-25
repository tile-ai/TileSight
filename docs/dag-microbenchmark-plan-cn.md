# TileLang → TileSight：DAG 与 Primitive Microbenchmark 方案

> 状态：Claude review draft v0.1。
>
> 本文只定义当前收敛后的技术路线，不继承早期“固定 phase timing”或
> “先识别完整 kernel 类型”的假设。目标是预测依赖和资源约束下的
> model-feasible optimistic latency bound。

## 1. 结论先行

适配器只要求用户提供一个具体化的 TileLang kernel 和目标 GPU。核心链路是：

```text
TileLang TIR / lowering facts
  -> ProgramGraph + RegionTree + PrimitiveWork
  -> ArchitecturePrimitiveProfile
  -> Timed Primitive DAG
  -> empty-pipeline finite scheduling: startup / first iteration
  -> periodic scheduling: steady-state II
  -> approximate tail + spatial aggregation
  -> analytic kernel-body latency
```

我们预先测量的是可迁移的硬件 primitive 参数，不测量也不保存：

- `load_K = 80 ns` 这类完整 phase 的固定时间；
- `gemm_QK = 42 ns` 这类由 tile 和 graph 决定的组合时间；
- 任意完整 attention/GEMM kernel 的 latency 校准值。

主体 latency 由两个模型结果决定：

```text
T_first  = 空流水启动到第一个完整迭代结果可用
II       = 稳态相邻迭代的最短启动间隔
```

对一个包含 `n` 次周期迭代的 work item，第一版采用：

```text
T_work(n) ~= T_first + (n - 1) * II + T_tail_approx
```

`T_first` 明确包含可由 IR 识别的 pre-loop/startup 工作。tail/post-loop 是次要项，
第一版允许使用基于 primitive work 的简单解析估计，但必须记录其 scope 和假设。

## 2. 设计原则

1. DAG 是唯一的组合与调度模型；不以 GEMM、Attention、FA3 等 whole-kernel
   分类作为主路径入口。
2. Plan 保存 graph、region、primitive work 和事实来源，不保存 phase latency。
3. 架构库只保存 primitive calibration；phase timing 在分析时现场生成。
4. `T_first` 和 `II` 使用同一份 primitive DAG 与 calibration，避免两套不一致公式。
5. unknown operation 保留拓扑；缺少 calibration 时返回 timing incomplete，不猜值。
6. microbenchmark registry 随 TileLang corpus 增量扩充，不要求第一版穷举全部 ISA。
7. 模型输出是 calibrated-resource model-feasible bound；primitive calibration 证明
   单项 cost，不自动证明多个资源的最优并发速率在真实 kernel 中 physically achievable。

## 3. 前端必须提取什么

### 3.1 `ProgramGraph`

每个 executable primitive 至少包含：

```python
PrimitiveOp(
    id=...,
    opcode=...,
    inputs=(...),
    outputs=(...),
    work=PrimitiveWork(...),
    region=...,
    source_ref=...,
)
```

graph edge 至少区分：

- data dependency；
- control/synchronization dependency；
- loop-carried dependency 和 distance；
- pipeline-buffer acquire/release 和 capacity；
- unknown side effect 的保守顺序边。

### 3.2 `RegionTree` 与 boundary

boundary 必须由 TileLang IR 和 graph 解出来，不能由 latency 模型猜测：

```python
PeriodicRegion(
    preheader_ops=(...),
    body_ops=(...),
    post_ops=(...),
    entry_values=(...),
    carried_values=(...),
    first_completion_events=(...),
    exit_values=(...),
    iteration_count_expr=...,
    stages=...,
)
```

抽取规则分为四类。

#### 3.2.1 结构边界

- serial/pipelined loop 的语法区域定义 periodic body；
- loop 前、支配 loop entry 的操作属于 preheader 候选；
- loop 后、消费 loop exit values 的操作属于 post 候选；
- nested loop 保留递归 region，不展平成一张无边界大图。

#### 3.2.2 数据流边界

- preheader 写入且 body 读取的 value 是 entry value；
- iteration `i` 写入、`i+d` 读取的 value 形成 carry；
- body 最后生产且 post 消费的 value 是 exit value；
- first completion event 是第一轮对所有必要 carried/exit values 的完成事件集合。

#### 3.2.3 pipeline 边界

- software-pipeline annotation、buffer slots、TMA barrier 和 acquire/release 恢复
  initial token state；
- 第一轮从 empty pipeline state 开始；
- steady DAG 使用跨迭代 carry、credit 和 resource order；
- 无法证明属于 pre/body/post 的 unknown op 作为保守 barrier 留在最接近的 region。

#### 3.2.4 物理补充

高层 TIR 不足以确定的 warp specialization、实际 physical threads、barrier lowering
和 resource order，从 lowering checkpoint、generated CUDA 或 binary metadata
增量补充，但不覆盖已经确认的数学依赖。

### 3.3 Boundary extractor 的验收

每个 case 输出可读报告：

```text
preheader: [load_Q, init_max, init_sum, init_O]
periodic:  [load_K, load_V, QK, score_ops, reduce, rescale, PV]
carry:     [running_max, running_sum, O_accumulator]
post:      [normalize_O, store_O]
first completion: [PV.done, running_max.done, running_sum.done]
```

若 boundary 不完整，可以给出 topology 结果，但不得给出 complete 的 `T_first`。

## 4. Primitive calibration 数据模型

v1 采用“可迁移的 lowered primitive workload/bundle”作为主要定标粒度，而不是强制
把所有成本拆到单条机器指令。这里有三层粒度，边界必须明确：

| 粒度 | v1 用途 | 是否进入 calibration database |
| --- | --- | --- |
| 单指令/短 dependency chain | 区分 dependency latency 与 issue rate，支持新 shape/variant 插值 | 需要时进入 |
| 可复用 primitive workload/bundle | TMA tile stream、WGMMA chain、online-softmax chain 等 TileSight 实际消费的 service/latency | **v1 主路径** |
| 完整 phase/kernel | 混入边界、调度与实现效率，难以迁移 | 不进入 |

因此“workload-level”并不等于“整个 GEMM/Attention workload”。它指由 lowering 指纹、
tile/shape、operand mode、并发上下文和 dependency pattern 唯一描述、能在不同 kernel
节点间复用的最小工作包。GEMM、QK 和 PV 若产生相同的 lowered primitive key，就必须
查询同一份 calibration；不能按算子名字分别拟合。

```python
PrimitiveKey(
    architecture=...,
    instruction=...,
    dtype=...,
    instruction_shape=...,
    operand_mode=...,
    layout=...,
)

CalibrationCurve(
    dependency_latency=...,
    reciprocal_throughput=...,
    service_time_model=...,
    parameters=...,
    validity_domain=...,
    measurement_provenance=...,
)
```

每项 calibration 都必须同时说明：

- 测的是 dependency latency 还是 independent issue throughput；
- 并发度、warp/warpgroup/CTA 配置；
- 数据和指令的 dtype、shape、layout；
- 数据量区间；
- cache 初始状态；
- GPU、驱动、时钟与工具版本；
- 是否外推以及外推范围。

## 5. Microbenchmark 清单

清单按“首个 attention/softcap DAG 的最小闭包”起步，随后由 corpus census 增量扩充。

### 5.1 Tensor Core / WGMMA

首批测量：

| 维度 | 内容 |
| --- | --- |
| instruction | TileLang lowering 实际产生的 Hopper WGMMA variants |
| dtype | 首批 BF16、FP16 accumulation-to-FP32；其余按 corpus 增加 |
| shape | 实际 instruction M/N/K shape，并保留组成 workload bundle 的重复数/依赖深度 |
| operand mode | SS、RS 等实际出现模式 |
| layout | transpose/layout 作为 key，不折成无来源修正系数 |
| latency | dependency chain 的 completion latency |
| throughput | 多个 independent groups 的 issue/service rate |
| control | commit/wait group 与 pipeline depth 的 primitive overhead |

首选输出是可复用 WGMMA workload curve：key 中显式包含指令 variant、重复数、依赖
深度、consumer-WG 数和 pipeline context；同时保留从 dependency-chain 实验得到的
单指令 latency/issue-rate 分解。一个 QK/PV phase 的 work 由 lowering 后的 instruction
count 和 dependency structure 查询或组合，输出不是按 `QK`/`PV` 名字建立的固定 ns。

### 5.2 CUDA Core

首批覆盖 attention/softcap 所需 primitive：

- FP32/BF16/FP16 add、mul、FMA、max/min；
- compare/select；
- conversion、packing/unpacking；
- dependency-chain latency；
- independent instruction throughput；
- TileLang 实际向量宽度。

指令混合不预先枚举成 phase 表；先按 resource service 累加，只有 corpus 显示稳定的
dual-issue/port interaction 缺口时，才增加有 provenance 的组合 calibration。

### 5.3 SFU

首批覆盖：

- `exp2`/实际 lowering 的 exponential sequence；
- `rcp`；
- softcap 所需 `tanh` 或其实际指令序列；
- dependency latency 和 independent throughput；
- dtype 与 vectorization。

若 `tanh` 被编译成多条 CUDA/SFU 指令，Plan 保存该 primitive sequence，而不是
虚构一个固定 `tanh phase ns`。

### 5.4 TMA 与 memory service

首批覆盖实际 tile transfer 尺寸附近的参数曲线：

- global/L2 -> shared 的 TMA load；
- shared -> global 或普通 vectorized store；
- transfer bytes、transaction count 和 alignment；
- L2-warm 与 memory-service 两种明确 context；
- startup latency 与 sustained service rate；
- active-SM context 作为 profile 维度或解析 scaling 参数。

不为 `load_K`、`load_V` 分别建表；它们通过 bytes、path、layout 和 context 计算。

### 5.5 Shared memory、reduction 与同步

首批覆盖：

- shared load/store bandwidth 与 bank-conflict-free 基线；
- warp shuffle/reduction primitive；
- CTA/warpgroup barrier；
- TMA mbarrier arrive/wait；
- WGMMA commit/wait；
-必要的 warp/warpgroup synchronization。

这些 calibration 用于 softmax/reduce 和 first-iteration critical path。

### 5.6 明确排除

首批 microbenchmark 不包括：

- 完整 GEMM phase；
- 完整 softmax phase；
- 完整 attention mainloop；
- 完整 kernel latency；
- 针对一个目标 case 拟合的 effective utilization。

当前 H200 首轮采用 TileSight 风格的 workload calibration：先测 GEMM 所需的 TMA tile
stream 与 WGMMA dependency chain，验证 DAG 和 CUPTI steady slope；之后再按 graph
出现的 missing primitive 扩充 CUDA/SFU/reduction 表。这样既保留了指令级扩展接口，
也避免在 adapter 边界尚未稳定前提前穷举所有机器指令。

## 6. Microbenchmark 测量方法

### 6.1 Latency

- 构造长 dependency chain；
- 在一个 kernel 内重复足够多次，摊薄入口、出口和计时开销；
- 使用 CUPTI kernel activity 记录整体 device execution duration；
- 测量 matched empty/control baseline 并扣除循环与存取开销；
- 对 async WGMMA/TMA 使用明确的 commit/wait 完成点；
- 校验生成的 SASS/PTX 确实包含目标 primitive。

### 6.2 Throughput / service time

- 构造多个 independent instruction chains；
- 逐步增加 ILP、warps/warpgroups 和 resident CTAs，直到资源吞吐饱和；
- 用总 primitive 数除以 CUPTI device time；
- 将 dependency latency 与 reciprocal throughput 分开保存；
- 不使用 CUDA event 作为最终计时来源。

### 6.3 稳定性

- 记录 GPU clocks、power/thermal state、驱动和 CUDA 版本；
- 如果有权限则使用固定时钟；否则记录运行区间并重复采样；
- 每个点保存 warmup、trial count、均值、标准差和原始分布；
- calibration 数据与生成 microbenchmark 的源码/二进制 hash 绑定。

## 7. 从 calibration 到 Timed DAG

`GraphCostOracle` 不接受 whole-phase 名称，只接受 primitive work：

```python
class GraphCostOracle:
    def cost(
        self,
        primitive: PrimitiveWork,
        architecture: ArchitecturePrimitiveProfile,
        context: ExecutionContext,
    ) -> PrimitiveTiming:
        ...
```

基本组合规则：

```text
WGMMA service       = instruction_count / calibrated_issue_rate
WGMMA dependency    = dependency depth * calibrated instruction latency
CUDA/SFU service    = instruction work / calibrated throughput
TMA service         = startup + bytes / effective bandwidth
barrier dependency  = barrier count/path * calibrated primitive latency
```

`PrimitiveTiming` 至少包含：

```python
PrimitiveTiming(
    completion_latency_s=...,
    resources=(ResourceUse(name=..., service_time_s=...),),
    provenance=...,
    confidence=...,
)
```

phase grouping 发生在 primitive cost 之后。phase timing 是 DAG/grouping 的派生结果，
不进入 calibration database。

## 8. 两个核心求解问题

### 8.1 First iteration

输入：

- boundary extractor 给出的 preheader 和 periodic body；
- empty pipeline token state；
- primitive completion latency；
- 数据、控制、资源和同步约束；
- first completion events。

求解：

```text
T_first = min makespan(
    preheader.start
    -> all first_completion_events done
)
```

如果 resource order 是 free，输出 model-best witness；若 lowering 提供 fixed
order，则输出该约束下的 witness。结果必须保存 phase/primitive start offsets，便于
定位临界路径。

### 8.2 Steady-state II

输入同一 periodic graph，再加入：

- loop-carried dependencies 和 distance；
- pipeline-buffer capacity/credit；
- cyclic resource order；
- iteration window offset。

调用 TileSight periodic scheduler 得到：

```text
resource lower bound
recurrence lower bound
credit lower bound
best/worst or fixed-order II
schedule witness
```

`T_first` 和 `II` 不允许来自两套独立的手写 phase 公式。

## 9. 大 latency 的第一版组合

对 work item `w`：

```text
T(w) ~= T_first(w) + (iterations(w) - 1) * II(w) + T_tail_approx(w)
```

对 persistent grid：

```text
T_CTA(c) = sum(T(w) for w assigned to c)
T_body   = max_c T_CTA(c)
```

需要从 kernel/physical plan 获取：

- logical work grid；
- `iterations(work_coordinates)` 的符号表达式；
- physical CTAs 和 occupancy；
- source scheduler policy，或明确标注的理想 placement assumption。

第一版 tail 只计算 post-region 中已识别 primitive 的解析 cost；未知小项进入
diagnostic。launch/host overhead 不属于核心 DAG kernel-body 模型。

## 10. 增量扩展机制

每次扫描新 TileLang case，生成：

```text
primitive census
decoder coverage
boundary coverage
calibration-key coverage
DAG timing coverage
```

出现新 primitive 时：

```text
unknown primitive/key
  -> 保留 graph 和 source reference
  -> 生成 microbenchmark request
  -> 新增 calibration entry/provider
  -> 重跑原 case
```

因此 microbenchmark 表可以逐步扩展，而 schema 和主分析链保持稳定。

## 11. 实施计划

### Milestone 0：冻结 contract

- 定义 `PrimitiveWork`、`RegionTree`、`PrimitiveTiming` 和 provenance schema；
- 明确禁止固定 phase timing 进入 Plan/calibration；
- 固定 `T_first` 的 boundary 和 completion-event 语义；
- 固定 `periodic_inner_ii` 与 `kernel_body_bound` 的 result scope。

### Milestone 1：Boundary/primitive extractor

- 从已有 GEMM TIR 生成 region tree；
- 加入 elementwise/reduce case；
- 加入 attention 与 softcap graph case；
- 为 preheader/body/carry/post/first-completion 建 golden tests；
- unknown op 保守保留且能触发 incomplete timing。

### Milestone 2：Microbenchmark harness 与首批 profile

- CUPTI runner、baseline subtraction、统计与 provenance；
- WGMMA latency/throughput；
- CUDA arithmetic 与 SFU exp2/rcp/tanh；
- TMA/memory、barrier、shuffle/reduction；
- 生成机器可读 `ArchitecturePrimitiveProfile`。

### Milestone 3：GraphCostOracle

- primitive-key dispatch；
- 参数曲线插值和 validity-domain 检查；
- memory/active-SM context；
- missing calibration diagnostic；
- 不依赖 whole-kernel family。

### Milestone 4：Finite + periodic DAG

- empty-pipeline `T_first` solver；
- TileSight `PeriodicDAG` lowering；
- best/worst/fixed resource order；
- first/steady 使用同一 primitive timing；
- 输出 critical path 和 schedule witness。

### Milestone 5：Latency composer

- `iterations(work_coordinates)`；
- first + steady + approximate tail；
- static 与 persistent work placement；
- critical-CTA makespan；
- 输出 tail 占比和 approximation diagnostics。

### Milestone 6：Corpus-driven expansion

- 扫描 TileLang official tests/examples 和 TileOps；
- 维护 decoder/calibration coverage matrix；
- 新 primitive 自动生成 microbenchmark backlog；
- 优先扩展出现频率高且位于 critical path 的条目。

## 12. 首批验收标准

1. 用户只提供 TileLang kernel 和 architecture，不提供任何 phase timing；
2. boundary extractor 能稳定输出 preheader/body/carry/post/first completion；
3. `T_first` 由 empty-pipeline finite DAG 求得；
4. `II` 由同一 timed graph 的 periodic DAG 求得；
5. 插入 softcap 只增加 CUDA/SFU primitive 和依赖，不修改 attention 分类器；
6. 改变 tile/shape 时复用 architecture profile，只重算 primitive work；
7. 缺少 primitive calibration 时明确返回 incomplete，不使用固定 ns fallback；
8. kernel-body 报告中 first、steady、tail 分项和 approximation scope 可见；
9. 新 case 可以只追加 decoder 或 calibration entry，不修改核心 schema。

## 13. 请 Claude 重点审阅的问题

1. `T_first` 的 boundary 与 first-completion event 定义是否覆盖 nested pipeline；
2. preheader/body/post 的结构+数据流规则是否会错误移动有副作用的 op；
3. primitive latency 与 resource service time 的数据模型是否足够表达 async
   WGMMA/TMA；
4. primitive DAG 到 scheduling phase 的 grouping 边界放在 cost binding 之后是否合理；
5. calibration key 是否遗漏 warpgroup、occupancy、layout 或 cache 等关键上下文；
6. first 和 steady 共用 timing 时，empty-pipeline 与 steady context 差异应该如何表达；
7. `T_first + (n-1)*II + tail` 对 nested/conditional periodic region 的适用边界；
8. persistent placement 的最小事实集是否足以给出 model-feasible optimistic body bound；
9. 如何在不引入 phase/kernel 校准的前提下表达 calibration uncertainty；
10. corpus-driven microbenchmark backlog 是否足以支持 TileLang 版本演进。

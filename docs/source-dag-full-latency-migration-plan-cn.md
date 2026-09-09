# 从 SourceDAG 得到完整 Attention/GQA 延迟的迁移计划

> 状态：v0.5，独立设计审阅与三轮独立代码审阅均已通过，Stage 0–5 已完成
>
> 范围：单个 TileLang kernel；首批验证 GEMM、Attention 和 GQA
>
> 目标设备：NVIDIA H200

## 1. 目标

当前轻量入口已经能够从 Python 文件调用 `get_tir()`，建立 `SourceDAG`，并把其中的工作量交给
TileSight 官方 H200 数据计算每个操作的时间。它也能把循环主体交给 TileSight 的周期调度器，得到
最佳和最差 II（相邻两轮稳定计算的启动间隔）。

实现前，完整 Attention/GQA 时间仍来自 TileSight 的 FA3 整体模型，不是由通用 DAG 推出来的。
本轮补齐了下面这条连续的数据流：

```text
Python 参数 + TIR
  → SourceDAG
  → 完整程序区域（循环前、循环体、循环后）
  → TileSight 官方 H200 操作时间
  → TileSight 有限循环求值
  → grid / wave 或 persistent 工作分派
  → 完整 kernel-body latency
```

完成后，Attention 和 GQA 的完整时间必须能够追溯到源 DAG 中的 phase。FA3 整体模型可以暂时作为
旁路对照，但不能再拥有通用 DAG 结果。

当前实现中，`SourceTileSightProfile.results.kernel_body_latency` 已只由 `native` 路径拥有；
`composite` 即使不可用，也不会改变通用 DAG 结果的状态或数值。

## 2. 不做什么

本轮不做以下工作：

- 不读取 generated CUDA、PTX、cubin 或 SASS；
- 不调用 nvcc、ptxas、cuobjdump 或 GPU 设备查询；
- 不建立本项目自己的 H200 吞吐、带宽或操作延迟模型；
- 不迁移旧的本地 calibration、direct-store 或其他特殊 cost 路径；
- 不依靠 kernel 名称判断它是不是 Attention 或 GQA；
- 不要求预测结果在本轮达到某个 CUPTI 误差阈值；
- 不处理多个 kernel 串行组成一个算子的情况。

所有 phase 数值成本都必须来自固定版本 TileSight 仓库已有的 H200 数据和计算函数。本项目只负责
从 Python/TIR 提供工作量、依赖关系、循环边界和 launch 事实。

## 3. 已有能力盘点

### 3.1 当前轻量路径

当前分支已经具备：

- `SemanticProgramTree` 和 `ResolvedScheduleGraph`；
- `SourceDAG` 完整性判断；
- contraction、transfer、pointwise、reduction 的工作量投影；
- TileSight 官方 H200 operation/cache cost；
- phase `Timing`；
- dependency、carry、pipeline buffer 和 resource order；
- `PeriodicDAG` 以及最佳/最差 II；
- Python API、CLI、JSON 和隔离 wheel 安装。

### 3.2 旧细粒度路径可迁移的能力

旧路径已经实现了两种结构投影。

普通有限 kernel：

```text
semantic region tree
  → 有限循环
  → 循环外顺序区域
  → 完整 root region
  → TileSight KernelIR / RegionIR
  → model_native
```

persistent Attention：

- 解析 persistent 退出条件和逻辑工作编号；
- 执行符号化的 KV 循环长度表达式；
- 把工作划分为不同 `loop_range` 类；
- 为每类工作区分 first、steady middle、last 和 finalize；
- 保存每类工作的数量；
- 建立每类 steady middle 的周期 DAG。

当前 H200 测例中，旧路径得到 16 个工作类和 14 个 steady-middle DAG。这些是从 TIR 表达式和
控制结构推导的，不依赖 CUDA 编译产物。

### 3.3 不能原样迁移的部分

旧路径还包含以下内容，本轮不能带入：

- 本项目自己的 workload component 和 calibration 选择；
- CUDA 物理线程、寄存器、occupancy 等 overlay；
- 以严格完整性检查为目的的大量旧 readiness 和发布流程；
- persistent Attention 只输出 steady-middle II 的旧结果边界。

此外，旧 `PersistentPartitionProjection` 只保存每类工作的总数，没有保存每个物理 CTA 实际领取
工作的有序序列。因此它足以证明“共有多少种工作”，但不足以直接计算不同 CTA 的完成时间最大值。

## 4. 职责边界

### 4.1 Adapter 负责

- 从 Python 参数绑定 TIR 中仍为符号的形状与循环次数；
- 从语义树确定 phase、依赖、循环前/循环体/循环后的位置；
- 统计每个 phase 的逻辑工作量；
- 将工作量转换成 TileSight 已定义的 `Work`；
- 将 TileSight 返回的 operation timing 原样绑定到 phase；
- 从 TIR 的 block 轴和循环表达式得到 logical work grid；
- 对 persistent kernel，执行 TIR 中显式存在的工作编号和退出表达式，得到每个 CTA 的工作序列；
- 保存每个结论来自哪些 semantic fact。

此外，adapter 必须为每个循环轴记录唯一的次数归属：

```text
work          # 已经乘入一个 phase 的逻辑工作量
work_grid     # 由 grid 中的 work tile 数消费
periodic      # 由 TileSight 周期/有限循环消费
persistent    # 由 persistent assignment 消费
non_work      # 线程映射等，不是工作量乘数
```

同一个轴只能有一个归属。当前 `SourceWork` 已经把 parallel/vector 以及没有交给 periodic 的轴乘入
Work，因此不能再把语义树中的每个 `loop` 机械翻译成 `LoopRegion`。

### 4.2 TileSight 负责

- H200 tensor、CUDA、SFU、DDR、L2 和 shared-memory 的能力数据；
- `Work → Timing`；
- phase 资源服务时间；
- 周期 DAG 的依赖、资源和 credit 约束；
- 最佳/最差 II；
- 有限循环的 first iteration、warmup、steady 和 drain；
- 普通 launch 的 wave 和 tail 组合；
- 如果官方接口能够消费 persistent 工作序列，则由官方接口计算其 makespan。

### 4.3 不得混淆的两个结果

```text
periodic II
  = 一个 CTA 内稳定循环的启动间隔

kernel-body latency
  = 有限循环边界 + 所有 work tile 在所有 CTA/SM 上完成的时间
```

不能再把 FA3 整体模型的 kernel body 与 SourceDAG 的 II 写成同一条推导链。

## 5. 新增的中间结果

### 5.1 `SourceRegionProjection`

该对象只描述程序结构，不保存任何性能数字：

```python
@dataclass(frozen=True)
class SourceRegionProjection:
    root_region_id: str
    regions: tuple[SourceRegion, ...]
    phase_ids: tuple[str, ...]
    periodic_region_ids: tuple[str, ...]
    axis_ownership: tuple[WorkAxisOwnership, ...]
    provenance: tuple[SourceRegionEvidence, ...]
```

`SourceRegion.kind` 至少支持：

```text
sequence
finite_loop
periodic_loop
phase
```

persistent kernel 另外使用工作分派对象，不伪装成普通 `finite_loop`。已由 `work`、`work_grid` 或
`non_work` 消费的循环节点只保留来源映射，不产生时间上的重复执行。

`ResolvedScheduleGraph` 是 phase、dependency、carry、pipeline buffer 和区域拥有关系的主来源，不能
重新调用旧 `_phases()` 或 `_dependencies()` 建第二套图。旧实现只补充以下尚未完全表达的内容：

- 循环次数由谁消费；
- 参数绑定后的条件分支选择；
- 有证明的等价分支合并；
- persistent 工作分派与有限 occurrence。

无法求值且没有等价证明的分支返回不支持，不能把 true/false 两支串行相加。

### 5.2 `PersistentAssignmentProjection`

它补充旧结构中缺少的有序分派信息：

```python
@dataclass(frozen=True)
class PersistentAssignmentProjection:
    physical_cta_count: int
    logical_work_count: int
    cta_assignment_sequences: tuple[tuple[PersistentAssignment, ...], ...]
    assignment_classes: tuple[PersistentAssignmentClass, ...]
    source_expression_ids: tuple[str, ...]
```

这里必须区分两个概念：

```text
sub-work item
  = 一个逻辑 query block；内部包含 producer 和两个 consumer 的融合 DAG

CTA assignment
  = 一次 persistent 领取；当前 fixture 顺序处理 sub_idx=0/1 两个 sub-work item
```

旧 H200 Attention fixture 中，`sub_idx=0/1` 对应 `pair_idx` 与
`m_blocks - 1 - pair_idx` 两个顺序 query block，不是两个 consumer。producer、consumer1、consumer2
都会遍历这两个 `sub_idx`；在每个 sub-work item 内，两个 consumer 分别处理同一个 block_m 的两半。

因此必须保留三层结构：

```text
CTA assignment
  → 顺序的两个 sub-work query block
      → producer + consumer1 + consumer2 的融合 phase DAG
```

不能把两个 consumer 的时间相加；两个 sub-work 是否可以直接串行相加，则由 `T.serial(2)` 和它们之间
的同步/依赖决定。若依赖证明前一个 sub-work 已排空，使用 sequence；否则必须把跨 sub-work 依赖送入
TileSight，不能只按数量组合。数值求值的单位是保留上述层级的 `PersistentAssignment`。

每个 `PersistentAssignment` 至少包含：

```text
assignment id 和所属物理 CTA
有序 sub-work item、各自所含 actor 及跨 sub-work 依赖
assignment class
每个 sub-work item 的有限 KV 迭代次数
Python/TIR 参数绑定摘要
```

每个有限 phase 实例使用独立 `occurrence_id`，并同时保存原始 `source_phase_id`。first、middle、last
重复引用相同 source phase 时，不能把同一个 TileSight loop-owned `Phase` 在 `RegionIR` 中重复放置；
否则官方 full-region coverage 会拒绝。

这一对象只能通过执行 TIR 中显式存在的整数表达式得到。persistent outer assignment loop 与内部
可周期化 KV 循环必须分别标注。若工作领取顺序依赖运行时数据，返回
`persistent_assignment_unsupported`，不能按平均分配猜测。

### 5.3 `SourceNativeLatencyProjection`

它记录真正由通用 DAG 得到的完整结果：

```python
@dataclass(frozen=True)
class SourceNativeLatencyProjection:
    status: Literal["complete", "unsupported"]
    execution_kind: Literal["static_grid", "persistent_grid"]
    periodic_best_order_body_s: float | None
    periodic_worst_order_body_s: float | None
    per_assignment_class_s: tuple[AssignmentClassTiming, ...]
    phase_timing_bindings: tuple[PhaseTimingBinding, ...]
    official_calls: tuple[str, ...]
    assumptions: tuple[str, ...]
    reason: str | None = None
```

每个数值必须能追溯到：

```text
semantic operation
→ SourceDAG phase
→ TileSight Work
→ TileSight Timing
→ finite region / assignment class
→ grid completion
```

## 6. 实现方法

### 6.1 以现有图为主，只迁移缺失的结构能力

首先直接使用 `ResolvedScheduleGraph` 已有的 phase、依赖、carry、pipeline buffer、resource order 和
区域拥有关系。复用同一 semantic lowering 库中的以下纯结构算法：

- 循环次数归属；
- 参数绑定后的条件求值和等价分支合并；
- first/middle/last/finalize 分区；
- persistent 退出和 KV 循环表达式求值；
- assignment-class 划分以及物理 CTA 的 assignment 顺序。

迁移后的实现只消费 `SourceDAG.bundle.semantic` 和 `SourceDAG.graph`。它不得重新生成第二套 phase
或 dependency。等价分支只允许调用共享的纯 `prove_branches()` 入口；该入口消费 canonical
operation-to-phase 映射，只执行 slot/branch proof，不执行 `_phases()`、`_dependencies()`、carry、
pipeline 或 persistent region 推导，也不受旧 structural completeness 状态阻断。

迁移前后要用同一个 Attention fixture 比较：sub-work class、各类数量、first/middle/last/finalize
source-phase 集合必须一致；新增 gate 还要验证每个 sub-work 内的 producer/two-consumer 融合、一次
assignment 内的两个有序 sub-work，以及每个 CTA 的有序领取。

当前 source 完整性判断也要调整：persistent outer loop 没有有限 `iterations` 本身不是错误；只有其
退出表达式、assignment 规则或内部可周期化计算循环无法解析时，才阻止 persistent 数值求值。普通
非 persistent 完整性语义保持不变。

### 6.2 为每个 phase 建立唯一 TileSight Timing

继续使用当前轻量路径中的官方 H200 operation/cache cost。一个 phase 可以包含 tensor、CUDA、SFU
和 memory 等多个资源，但每项资源时间只能由一次官方投影产生。

本轮不得调用：

- `TileLangWorkloadCostOracle`；
- 本项目 calibration registry；
- direct-store 或 coalesced-store provider；
- legacy FA3 phase 常量。

### 6.3 普通 grid

对 `work_grid == physical_grid` 的 kernel：

1. 把完整 `SourceRegionProjection` 转换成 TileSight `RegionIR`；
2. 把周期循环转换成带 `PeriodicAxisIR` 的 `LoopRegion`；
3. 将循环前和循环后 phase 放入 prologue/epilogue 或外层 sequence；
4. 调用 TileSight `model_native`；
5. 对周期调度器找到的 best-II 和 worst-II 顺序分别调用一次；
6. `kernel_launch_s=0`、`host_dispatch_s=0`，结果只表示 kernel body；
7. 首轮先按一 CTA/SM，线程数使用 TIR 的语义 block 大小。

这里不在 adapter 中重写 first iteration、drain、wave 或 tail 公式。

调用合同必须显式设置：

```text
boundary_policy = finite_witness
ii_mode = periodic_best / periodic_worst
PeriodicAxisIR.boundary_anchor_phase
PeriodicAxisIR.loop_name 或 liveness_loop_name
max_finite_iterations >= 实际循环次数
```

periodic body 中的 phase 必须与对应 `PeriodicDAG` 完全一致，且不能再嵌套另一个 `LoopRegion`；
phase 的 latency/resource Timing 也必须与 DAG 相同。

这里得到的是“best-II 顺序对应的有限时间”和“worst-II 顺序对应的有限时间”。最短 II 不保证产生
所有有限调度中的最短 makespan，最长 II 也不保证产生全局最长 makespan。对外可对两个有限候选取
`min/max` 形成有序范围，但必须保留 `search_complete`、顺序和上述准确名称。

### 6.4 persistent grid

TileSight 当前通用 `model_native` 会拒绝 `physical_grid < work_grid`，所以分为两步。

第一步，对每个 sub-work class 建立一个有限 region。region 内保留 producer 和两个 consumer 的融合
DAG，用同一套官方 phase Timing 求得一个 query block 的两个周期顺序候选时间。first、middle、last
和 finalize 都必须包含，不能只用 `iterations × II`。KV 次数为 1 或 2 的最短类没有 steady-middle
DAG，也必须通过显式有限 sequence 得到完整时间。

随后按源码 `sub_idx` 顺序组成 `PersistentAssignmentClass`。当前 TileSight 没有直接接收跨 sub-work
actor 流水的公开接口，因此首版采用明确标注的保守串行组合策略。这个策略不能被报告成源码证明：
`tl.wait_wgmma(0)` 只能证明当前 consumer 的 tensor queue 已经排空，不能证明 producer、两个
consumer 和 store 在 sub-work 边界共同排空。两个 consumer 始终属于同一个 sub-work DAG，绝不作为
两个串行项求和。

`drained_serial_subwork` 和 `drained_serial_assignment` 在首版中都是 adapter 的保守组合策略名，不是
源码已经证明的物理执行事实。结构化证据必须分别记录 `local_tensor_queue` 和
`source_control_order` 的证据范围，并把 `source_proves_full_drain` 记为 `false`。将来若 TileSight 提供
跨 sub-work actor 流水接口，再用真实跨边界依赖替代这一保守组合。

CTA 一次性的 kernel setup/finalize 与每次 assignment 的 setup/finalize 必须分别保存。旧
`_persistent_regions()` 只覆盖 sub-work loop 内部的 setup/finalize，不能据此宣称已经覆盖整个 kernel。

第二步，按照 `cta_assignment_sequences` 把每个 assignment 的有限时间累加到对应 CTA，所有 CTA
中的最大值形成首轮的 persistent 串行组合估计：

```text
cta_time[i] = cta_setup
            + sum(time(assignment) for assignment in cta_assignment_sequences[i])
            + cta_finalize
kernel_body = max(cta_time)
```

这一步只实现 TIR 已经明确给出的静态 stride 或可求值工作队列。它是工作分派求值，不引入新的硬件
cost。所有 assignment 的时间仍由 TileSight 官方模型产生。

首轮组合策略明确假设：同一 CTA 完全完成一个 assignment 后才开始下一个，不建模跨
assignment overlap。报告名称必须包含 `drained_serial_assignment`，不能声称恢复了真实 kernel 的跨
工作流水。共享 DDR/L2 带宽沿用当前 TileSight 官方 timing 的上下文，不根据尾部活跃 CTA 数重新
分配；该假设进入结果。

按一 CTA/SM 时只允许 `physical_cta_count <= H200 sm_count`，从而所有物理 CTA 同时驻留。超出时本轮
返回不支持，不能漏掉物理 CTA 自身的排队 wave。

实施前必须再核对 TileSight 是否已有能够直接接收“每个 CTA 的有序 work 序列”的公开接口：

- 若有，直接调用官方接口；
- 若没有，使用上面的薄组合器，并把 owner 标记为
  `adapter.drained_serial_persistent_assignment_composer`；
- 不调用 FA3 私有 `_source_makespan()`，因为它会重新按 FA3 规则生成工作顺序，而不是消费从 TIR
  解析出的顺序。

### 6.5 GQA 的处理

GQA 不使用新的 kernel 分类器。`kv_head = query_head // group_size` 等表达式作为普通 TIR 索引和
工作分派事实保存。

GQA 和 MHA 的 phase 拓扑可以相同；若 TileSight 当前 cache 模型没有利用跨 query head 的 K/V
复用，它们也可能得到相同时间。此时必须报告：

- `kv_heads` 和 group size 已正确解析；
- 哪些访存工作量进入了 TileSight；
- TileSight 是否消费了跨 CTA/head reuse；
- 相同结果来自模型能力边界，而不是 adapter 丢失 GQA 参数。

## 7. 对外接口调整

保留现有入口：

```python
profile_source_file(...)
profile_source_primfunc(...)
```

返回结果调整为同时包含：

```text
tilesight_periodic          # II
tilesight_native_latency    # 通用 DAG 完整时间
tilesight_composite         # 暂时保留的官方整体模型对照
```

`results.kernel_body_latency` 只允许引用 `tilesight_native_latency`。若通用路径不支持，必须为
`null + reason`，不得静默回退到 composite。

JSON 中必须明确保存：

```text
latency owner
使用的 TileSight callable
phase coverage
finite-boundary policy
grid/persistent assignment 来源
假设和不支持原因
```

## 8. 实施阶段和 gate

### Stage 0：冻结台账和迁移边界

工作：

- 列出旧结构算法及其当前测试；
- 列出不得迁移的 cost、CUDA 和 readiness 依赖；
- 核对 TileSight `model_native`、finite witness 和 persistent 接口；
- 保存 MHA/GQA 当前 SourceDAG 摘要作为迁移基线。
- 冻结每个轴的 multiplicity owner，证明 Work、grid、periodic、persistent 不会重复计数。

Gate：

- 台账覆盖普通 finite region 与 persistent class/assignment；
- 能逐项回答新路径的事实来源和数值 owner；
- 每个循环轴有唯一 owner；
- 本阶段不修改生产实现。

### Stage 1：迁移完整区域结构

工作：

- 实现 `SourceRegionProjection`；
- 迁移必要的有限循环次数、条件和 persistent assignment-class 纯结构算法；
- 增加 persistent CTA 有序 assignment ledger 和 occurrence ID；
- 不绑定任何 timing。

Gate：

- GEMM、MHA、GQA 的每个 SourceDAG phase 在完整区域树中恰好出现一次；
- 循环前、循环体、循环后边界可从 semantic region 证据复算；
- 已被 Work 消费的 parallel/vector loop 不再进入时间循环；
- 条件分支已求值或有等价合并证明；
- persistent fixture 的 16 类工作及数量与旧路径完全一致；
- `sub_idx=0/1` 被识别成两个有序 query-block sub-work，而不是两个 consumer；
- 每个 sub-work 中 producer 和两个 consumer 被表示成融合 DAG，两个 consumer 不串行相加；
- 跨 sub-work 串行求和必须带结构化保守策略及局部证据范围，不能伪称全 CTA 排空证明；
- 当前 fixture 明确守恒为 `256 assignments × 2 sub-work = 512 query blocks`；每个 query block
  内部都有两个 consumer 分片；
- 每个静态 persistent assignment 恰好属于一个物理 CTA 序列；
- KV 次数为 1 和 2 的短类也有完整 occurrence 覆盖；
- 不读取 CUDA 或调用旧 cost 路径。

### Stage 2：接入 TileSight 官方 phase Timing

工作：

- 将现有官方 H200 Work/Timing 投影绑定到完整区域树；
- 构造 TileSight `KernelIR` 和 `RegionIR`；
- 保存 phase 到 official Timing 的一一映射。

Gate：

- 所有参与结果的 phase 都有且只有一个 Timing；
- 每个有限 occurrence 有唯一 ID，并保留唯一 source-phase 映射；
- 所有 Timing 都来自固定 TileSight revision；
- patch 旧 calibration/cost 入口为抛错后，Stage 2 仍通过；
- best/worst 周期 II 与当前轻量路径保持一致。

### Stage 3：非 persistent Attention/GQA 完整延迟

工作：

- 调用官方 `model_native` 计算 finite boundary 和普通 grid；
- 接入公开 API、CLI 和 JSON；
- composite 只作为对照输出。

Gate：

- MHA 和 GQA 的 256、2048、8192、16384 序列长度均得到有限正数；
- `results.kernel_body_latency.owner` 是通用 native 路径；
- 把 FA3 composite 调用替换为抛错后，通用结果仍能生成；
- kernel body 包含循环前、有限 KV 循环、排空和循环后；
- best-II/worst-II 两个顺序均有有限结果，对外范围由两者取 min/max；
- 报告不把该范围称为所有有限调度的全局最优/最差；
- `finite_witness`、anchor、loop binding、展开上限均显式写入结果；
- JSON 编解码和重复运行结果确定；
- wheel 隔离安装后从仓库外运行成功。

### Stage 4：persistent Attention/GQA 完整延迟

工作：

- 用 TileSight 官方 Timing 求每类融合 assignment 的有限时间；
- 消费从 TIR 得到的 CTA 有序工作序列；
- 组合 persistent makespan；
- 对运行时数据决定的队列明确返回不支持。

Gate：

- 旧 H200 persistent Attention fixture 得到完整 kernel-body latency；
- 每个 assignment 的时间来自同一套 SourceDAG phase 和 TileSight Timing；
- sub-work item、sub-work 内三 actor、融合 assignment、assignment class 和 CTA 序列逐层守恒；
- 使用非对称的 CTA 重分配测例验证 makespan 会变化；不使用单纯交换同一 CTA 内顺序的无效测试；
- 结果明确标为 `drained_serial_assignment`，列出无跨 assignment overlap 和共享带宽上下文假设；
- assignment 内若采用排空串行，必须分别记录 sub-work 和 assignment 的局部证据、保守策略与
  `source_proves_full_drain=false`；不得把 `wait_wgmma(0)` 扩大解释为全 CTA 排空；
- physical CTA 数不超过 TileSight H200 profile 的 `sm_count`（当前 H200 SXM 为 132）；超出时结构化
  返回不支持；
- MHA 与 GQA 的参数和访存差异保留在报告中；
- 禁用 FA3 整体模型后仍能生成 persistent 结果；
- 不支持的动态队列稳定返回结构化原因，不回退。

### Stage 5：回归、文档和退出旧结果 owner

工作：

- 运行当前 source-only 合同测试、相关旧结构合同、wheel 和 CLI gate；
- 在 183 的 TileLang v0.1.12 环境 fresh `get_tir()`，但不编译 CUDA；
- 更新 README、架构说明和示例报告；
- 记录 composite 对照与通用 DAG 的差异，但不以误差作为本轮 gate。

Gate：

- GEMM、MHA、GQA 大测例均从文件和函数入口得到通用 DAG 完整时间；
- source-only 路径中 CUDA 编译、设备查询和本地 calibration 均可被禁止；
- 当前已经跑通的 GEMM 和 periodic II 不退化；
- 正式 `kernel_body_latency` 不再由 FA3 composite 拥有；
- 所有新增结果均有事实来源、TileSight revision 和 owner。

## 9. 独立审阅问题

审阅者必须结合当前实现和固定 TileSight 源码回答：

1. 旧结构路径中还有哪些纯 semantic 算法值得迁移，是否遗漏了边界？
2. `ResolvedScheduleGraph` 是否已经足以直接建立完整 region，而不需要重复旧推导？
3. 官方 `model_native(finite_witness)` 能否覆盖非 persistent Attention/GQA 的完整有限循环？
4. TileSight 是否已有消费 persistent CTA 有序工作序列的接口？
5. 若没有，薄 makespan 组合器是否仍符合“cost 全部来自 TileSight”的边界？
6. 如何证明 GQA 参数没有在通用路径中丢失？
7. 哪些旧测试可以复用，哪些测试错误地绑定了旧 cost/readiness 行为？
8. 各 Stage gate 是否足以防止 composite 被静默当作 DAG 结果？
9. 循环次数唯一归属是否杜绝了 Work 与 RegionIR 的重复乘量？
10. persistent assignment 内“两个顺序 sub-work、每个 sub-work 三个 actor”的层级是否正确？
11. `drained_serial_assignment` 的适用域和假设是否表达准确？
12. finite 结果的名称是否避免把 II 顺序误称为有限 makespan 的全局界？

审阅结论必须是以下两者之一：

- `PASS`：可以按 Stage 0–5 实施；
- `REVISE`：列出必须先修改的具体条目。

## 10. 完成定义

本轮只有同时满足以下条件才算完成：

1. Attention/GQA 完整时间由 SourceDAG phase 连续推导，不再来自 FA3 整体模型；
2. 每个 phase 的数值成本来自 TileSight 官方 H200 数据；
3. finite boundary、普通 grid 和可静态求值的 persistent assignment 均被计入；
4. 用户仍只需提供 Python 文件、函数和参数；
5. 不需要 CUDA 编译产物或本项目 calibration；
6. 报告能逐项解释 phase、循环边界、assignment class、CTA 分派和最终 latency；
7. MHA、GQA 与 GEMM 的大测例通过正式入口；
8. 独立实现审阅通过。

## 11. 实施记录

独立设计审阅结论为 `PASS`。当前生产实现位于
`backends/tilesight_h200/native.py`，公开入口仍是 `profile_source_file()` 和
`profile_source_primfunc()`。

非 persistent 路径已经在 183 的 H200 开发环境中完成下列 source-only gate。这里的数值是模型结果，
不是 CUPTI 实测值：

| 测例 | SourceDAG phase | TileSight native 范围 | grid wave |
|---|---:|---:|---:|
| GEMM 8192×8192×8192 | 6 | 2422.889–2567.948 µs | 32 |
| MHA，seq=8192，heads=16 | 23 | 1179.338–1403.278 µs | 16 |
| GQA，seq=8192，heads=16，kv_heads=4 | 24 | 1179.338–1403.278 µs | 16 |

GQA 当前和 MHA 得到相同范围，是固定 TileSight 版本的缓存复用表达能力所致；GQA 特有的 int32
索引算术仍被单独保留并消费。这不是 adapter 把 GQA 分类成 MHA，也不是调用 FA3 整体模型得到的值。

persistent H200 fixture 已经从 213 个 SourceDAG phase 恢复出：

- 132 个物理 CTA；
- 256 次有序 assignment；
- 每次 assignment 的两个顺序 query-block sub-work；
- 16 个 `loop_range` 工作类，每类 32 个 sub-work；
- 最长类的 14 次 steady-middle 迭代；
- 每类 first/middle/last/finalize occurrence 到官方 TileSight `Timing` 的映射。
- 11 组双缓冲等价分支；每组只选择一个代表 phase 计费，另一支保留证明但不重复计数；
- CTA 固定边界和每次 assignment 固定边界；二者均有逐 phase Timing，不再假设为零。

每个工作类的 first 和 tail 各建立一轮融合 actor DAG；没有 steady-middle 的短循环由 first 与 tail
两个有限 DAG 顺序组成。steady middle 保持周期 DAG。这些区域的有限时间全部由官方
`model_native(boundary_policy="finite_witness")` 求得。TileSight
当前没有直接消费 persistent CTA 队列的完整接口，因此最终 CTA 序列采用文档冻结的
`drained_serial_subwork` 和 `drained_serial_assignment` 组合。组合前必须同时具备：顺序有限循环事实、
每个含 contraction 的 consumer sub-work 中的 `tl.wait_wgmma(0)` 局部 tensor-queue 排空事实，以及
官方 finite witness 的本地完成时间。前两种组合都明确标为 adapter 的保守模型假设；它们不声称
producer、两个 consumer 与 store 已被源码证明共同排空。组合器不产生新的 phase cost。

steady DAG 中，一次生产、多个 consumer 共同释放的双缓冲被表示成共享 acquire 对每个 consumer
各一条 TileSight `TokenBuffer`；任何一个 consumer 未归还 credit 都会阻止槽位复用。first/tail
只执行一次，不存在跨迭代槽位复用，因此仅保留普通 producer/consumer 依赖，不添加无意义的
跨迭代 credit。

当前 steady DAG 使用确定性的有限 beam 搜索；结果明确记录 `search_complete=false`，所以 best/worst
表示已搜索合法资源顺序中的两个端点，不宣称是全部可能顺序的全局最优和最差。persistent 全流程还明确
记录无复用 streaming cache 假设；后续可以增强搜索预算和 cache 表达，但不会改变本轮的数据边界。

独立代码审阅后的加固还冻结了以下可审计后置条件：

- static Region occurrence 与 Timing occurrence 必须使用同一 ID，并且集合完全相等；
- persistent 中所有实际执行的 source phase 必须至少绑定一个 Timing，已证明等价但未选择的槽位
  phase 必须出现在 `GuardedAlternativeEvidence`；
- 成本缓存只能在完整的投影 Work 摘要一致时复用，不能只比较条件分支真假；
- finite witness 的 boundary anchor、展开上限、搜索配置、搜索完整性和 resource order 必须进入 JSON；
- persistent 深度 gate 在 183 的 H200 环境通过，最终单次为 3 分 50 秒；它作为一次深度验收运行，
  不在常规 gate 中重复展开。

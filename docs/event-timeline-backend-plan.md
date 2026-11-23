# 可选事件驱动时间轴后端接入计划

状态：有限事件后端已实施并验证；重复状态加速尚未实施。默认继续使用原版 TileSight。

前端核对基线为 `bc8ca6d`，TileSight 基线为
`75428c41b7a1127497151a3db4316a1223d342cf`。本计划只替换时间调度环节，
复用已完成的 S1–S7 解析、Program 装配、TileSight 成本绑定和整核结果组织。

## 1 目标与选择入口

增加独立于 `model_route` 的分析选项：

```python
analyze_table(table, ts, arch, *, residency=1,
              schedule_backend="tilesight", timeline_options=None)
```

| 入口值 | 行为 |
| --- | --- |
| `tilesight` | 默认。保持现有 Program/analyze、II mode、搜索配置、边界策略和报告含义。 |
| `event_timeline` | 使用已绑定成本，按 actor、依赖和资源日历推进事件，输出区域时间线；不调用周期排列搜索。 |

CLI 使用 `--schedule-backend tilesight|event_timeline`。Python profile 入口、
examples runner、S7 扫描 worker、脱离源码的 table replay 和 NCU joint 重算
使用同一选项。只运行 S1–S7 时记录选项但不执行调度，不改变前端产物。
不改变 `--model-route` 的默认值，不借此切换旧／新前端。

未传参数与显式 `tilesight` 必须等价。事件后端失败时保留自己的失败信息，
不自动回退到 TileSight 搜索；比较两种后端是显式的两次运行。
原版路径不加载事件模拟器，不新增依赖、不改变 actor 顺序和成本。
事件模式下，用户显式传入仅对周期搜索有效的选项应得到清楚的参数错误，
不能无声忽略；当前程序内部默认的 `periodic_best` 不作为事件结果标签。

## 2 提取边界

进入 analyze 之前，语义信息已经足够：操作、actor、执行顺序约束、
start/done 依赖、跨轮距离、循环次数、区域边界和单次工作量均来自现有分析。
新增工作是整理并透传这些事实，不是再做条件、地址、barrier 或工作量解析。

两类输入分别冻结：

```text
S1–S6 已有事实 → S7 闭合表 → 共同 Program 和调度事实
                                      ↓
                    TileSight 缓存／流量和架构成本绑定
                                      ↓
                       SemanticSchedule + BoundCosts
                            ↙                  ↘
                   原版周期搜索          事件时间轴分析
                            ↘                  ↙
                         区域执行结果适配
                                      ↓
                  区域组合、空间分配、AnalysisResult、报告
```

| 输入 | 权威字段／来源 | 提取动作 | 禁止动作 |
| --- | --- | --- | --- |
| 区域 | 闭合表 `root.kind/children/pipeline/trip_count/coordinate_ref` | 递归区域树；到 Pipeline 停止结构递归，读取引用操作和边 | 重选主循环、展开源码、重新识别 WS |
| 操作 | `PrimitiveOperation.instance_id/source_id/actor/primitive`，既有 operation ID 映射 | 固定源操作、调度实例、后端操作的映射 | 重新根据名字推断指令或重算 FLOPs／bytes |
| 顺序及依赖 | S6 `Constraint.source/source_event/target/target_event/distance/reasons` 经 S7 的映射；公开 Program 的 EventRef、lag | 保留事件端点、轮距和已有顺序证据，构建邻接索引 | 从字典／actor 分组后的列表顺序增加依赖 |
| 跨轮和边界 | 已装配的有限前后区域、循环轮数、已闭合的跨轮关系；Program 已声明的 buffer lifetime | 只消费已解出的执行关系和有限域边界 | 重新配对 arrive/wait、猜测首轮已完成、添加协议贡献 |
| 成本 | TileSight `BoundOracle.cost(op_id)` 的 `timing/resources/service_s/completion_latency_s` | 按工作组、架构和绑定上下文取值 | 从工作量再次推吞吐、重复平均、重复乘参与线程数 |
| 流量／归因 | 同一次绑定的 traffic、cost groups、输入及工作量 digest | 透传到结果汇总 | 用模拟等待时间改写字节数或工作量 |

普通、WS、persistent 使用同一调度输入。WS 的协议和 persistent 的平均化
在此前已经解决，模拟器不再根据这些来源切换解释器。

### 2.1 已有 launch 顺序的承接

当前 `semantics/program_binding/regions.py` 使用 `Actor(sequence=())`，
顺序通过显式依赖传递；不能据此认为前端没有顺序信息。
普通路径已有 `issue_order`、`iteration_issue_order`，WS 也已有对应顺序关系。

首先逐项核对它们在 S6→S7→Program 中的 ID 和事件端点映射。事件模拟器
据这些关系建立每个 actor 的可推进前沿，不把原始 `ops` 列表当作真实指令队列。
并行线程子域应保留独立顺序，不把同名 actor 下无顺序证据的操作强制排成源码全序。
无约束的同刻就绪项使用确定性仲裁，仅作为模拟策略，不写回依赖图。

若 launch／completion 关系的类别在现有转译中丢失，增加只含 ID、事件类别、
轮距和事实引用的 typed 调度侧表；在现有装配点复制已解事实。
该侧表与 Program 一同冻结、序列化和计算摘要。它不能持有 Module、Query、
编译器表达式或 WS preparation，也不触发任何新解析。
不为了填充 `Actor.sequence` 而启用另一套自动依赖推导。

## 3 调度输入与事件语义

内部版本化输入拟定为 `ExecutionScheduleInput/v1`：

```text
identity
    table_digest, program_digest, semantic_schedule_digest
    backend_base_revision, integration_revision, cost_context_digest
region
    region_id, iteration_domain, children, finite_boundary_mapping
operations[op_id]
    source_ref, actor_ref, launch_predecessors
    completion_latency_s
    reservations[(resource, offset_s, service_time_s)]
constraints[]
    source(op_id, event), target(op_id, event), distance, lag_s, evidence_ref
resource_contracts
    resource identities, capacities, explicit fixed orders if any
policy
    arbitration, launch_model, boundary_model, repetition_policy, budgets
```

允许有符号轮距；不能重新解释为因果时间的正负。保留未降为数值延迟的
`start/done` 端点，因此不能仅拿已经把 done 折成 latency 的 `PeriodicDAG`
作为语义输入。成本是同一上下文中的数值，不回到前端补表达式。

### 3.1 launch 与执行分离

计划采用以下显式事件模型，实施前通过小图契约测试固定：

| 事件 | 含义 | 消费 |
| --- | --- | --- |
| `launch` | 操作获准进入待执行队列；对应输入的 start 端点 | actor 发射顺序及 start 依赖 |
| `execute` | 已 launch 的操作获得资源，可以开始其已计价的执行 | 资源日历和执行成本 |
| `done` | 操作完成 | done 依赖、等待、buffer 释放 |

`done = execute + bound completion latency`；资源区间为
`[execute + offset, execute + offset + service_time)`。
launch 到 execute 之间的排队等待单独记录，不能再次加入成本表。
显式 done→start 边必须等待实际 done，不能继续用 launch 加固定 latency 代替。
显式 done→done、非零 lag 和 buffer 事件偏移也须保持原含义；若某端点形式
不在首版支持域，定位到该端点，不把它改成另一种依赖来求出结果。

首版 launch 是零时长的逻辑入队事件，不宣称模拟完整硬件发射前端。
原有资源成本全部保留在 execution reservations 中，包括已登记的 issue 成本；
不在 launch 处再收一次。没有显式给出的硬件队列深度不凭空添加，采用未建模
队列容量的近似并报告；已有依赖、buffer 和容量约束照常限制在途操作。
以后若增加独立硬件发射阶段，须显式分配原成本，不能重复计费。

这套事件语义属于新增后端的模拟假设。原版 TileSight 仍使用原本的 phase
start、固定完成延迟和 reservation offset，不因新增模式改变。

### 3.2 资源和仲裁

资源按 TileSight 已绑定的物理／模型资源身份共享，不按 actor 复制 CUDA、
Tensor、TMA、DDR 等资源。多 CTA 竞争暂由现有成本绑定和 spatial 策略处理，
本模拟器仅排一个工作组代表 CTA，不能再减一次带宽或额外叠加同一竞争成本。

默认仲裁 `fifo_ready_scan`：按入队时间、稳定入队序号扫描所有已 launch 项，
选择满足事件约束且资源允许的项。允许跳过当前阻塞项，但不允许违反已知顺序。
同刻 launch 的无约束并列项使用 actor/op 稳定 ID 打破平局并记录策略；
这是调度选择，不是源码顺序证明或硬件 FIFO 保证。

一个操作可能占用多个资源，且占用 offset 不同。使用资源预约日历一次性检查
全部区间，并原子地预约；不能只维护一个 `next_free` 数值而错误覆盖已有的
未来预约，也不能先占一个资源再持有等待另一个。无 offset 的单区间资源可
使用等价的快速实现。尊重输入已有的固定资源顺序。

下一分析时刻取事件依赖满足、launch 完成、资源可预约、操作完成及必要的
buffer 事件的最早时刻。同刻事件处理到无新可执行项，再推进时钟。
零成本节点只推进依赖，不占用资源；不能因零时长而形成无限调度循环。

## 4 有限循环、稳态与停止条件

首先实现有限域的惰性事件模拟：只生成当前前沿需要的轮次，不提前将整个
主循环展开成巨图。总工作量沿用 S7；S6 的 full/cap16 产物按现有含义消费，
不在模拟器中再次 cap、重复平均或把 persistent 任务展开成新语义结构。

跨轮约束根据实例坐标连接。域外引用必须有明确的有限边界处理：
来自已有前置区域／入口状态，或属于约定的有限裁剪；不能一律视为已经满足。
后置区域按已确定的 Sequence 完成边界接续。已投影的首轮跳过和末轮 drain
只消费结果，不重新解 barrier。负轮距、跨多个逻辑轮的窗口均需有测试。

稳态压缩是有限模拟的优化，不是输出 latency 的前提：

1. 对 actor 前沿、待执行项、未完成依赖、相对轮次、资源预约和在途容量状态
   做平移归一化，连同成本上下文检查状态重复。
2. 只有状态可重复且剩余工作处于同一固定模板时，才压缩重复区间。
   不能仅凭相邻完成间隔接近就宣布稳态。
3. 记录周期长度、时间步长以及每个周期推进的逻辑轮数。多轮重复周期不能
   强行写成所有操作都按一个 II 重复；报告保留 superperiod 表达或有限事件。
4. 未确认重复时继续有限模拟，不返回伪造 II。预算耗尽输出可续查的进度和
   `simulation_timeout`，不是语义失败，也不自动转原版搜索。

无未来事件、无可执行项但仍有未完成工作，输出阻塞前沿和具体未满足关系。
它与单纯计算超时分开。首版使用可配置 wall-time／事件预算保护运行，不新增
“超过 N 节点即无法解析”的前端 gate。

## 5 模拟结果契约

内部输出拟定为 `ExecutionScheduleResult/v1`：

```text
status, region_id, input_digest, cost_context_digest, policy_digest
events[(op_id, iteration, actor, launch_s, execute_s, done_s)]
services[(op_id, iteration, resource, begin_s, end_s)]
total_s
boundary {first_s, steady_s, drain_s, convention}
periodic_summary? {iterations_per_period, period_s, templates, repeat_count}
assumptions, diagnostics, simulated_events, compressed_iterations, wall_seconds
```

事件可以分块保存或用经验证的重复描述压缩；报告绘图的采样不能改变计算结果。
保留每一调度实例到原操作的映射，不把依赖节点当作新增工作量。

输出要求：所有原依赖和固定顺序满足；资源区间满足容量；所有执行实例恰好
计量一次；`total_s` 覆盖所有必要完成事件和占用；边界三段相加等于总时间。
这些是调度结果一致性检查，不再验证源代码语义、参与域、MNK 或平均化策略。

没有稳态时 `selected_ii_s=None`，用有限事件和区域总时间输出 latency。
可采用 `first_s=完整有限主体时间、steady_s=drain_s=0` 的退化分解，但必须
标注 `finite_no_steady`，报告不能把它解释为物理 warmup。外部前后区域仍分别
记录。已确认稳态时按明确的事件边界分割 first/steady/drain，而不是重新套
TileSight 的周期最优解首尾公式。

## 6 接入 TileSight 的具体位置

目标是替换 `_evaluate_periodic_macro()` 的调度及边界构造部分，返回兼容的
区域执行结果 `RegionEvaluation`；不是伪造 `ScheduleEnvelope`。

现有函数一进入就会 `compute_lower_bounds()`，因此分流必须在该调用之前。
事件路径不调用 `schedule_periodic_dag()`、`_minimum_ii()`、周期下界求解或
`_finite_periodic_boundary()` 来重新排一次。便宜的资源服务量下界可直接汇总；
recurrence/credit 下界若没有独立计算，保持缺省而非填零。额外下界审计作为
显式诊断任务，不阻止模拟结果输出。

### 6.1 后端接入方式

当前固定版本的公开 `analyze` 没有 scheduler callback。计划采用一个独立、
版本化的小范围 TileSight 集成补丁，增加显式的区域排程 provider 注入：

```text
analyze / _analyze_launch
    → evaluate_region 的 evaluation context
    → 周期区域选择 provider
        provider=None：原函数、原行为
        provider=event_timeline：成本绑定结果 + 已冻结调度事实 → 区域结果
```

provider 输入按每次工作组／tail／缓存场景的绑定上下文产生。它不获得原始
TileLang IR 或前端 Query。区域外层仍由同一递归组合器处理，禁止在 Pipeline
内再排嵌套 Pipeline；保持现有结构契约。

补丁仅负责注入点、结果消费与明确的 trace 格式，不移植成本公式或复制整份
`program/analysis.py`。不使用进程全局 monkey patch。原版 checkout 保持干净，
原版模式继续固定原 revision；事件模式使用显式登记的 clean integration revision，
记录其 base revision 与补丁版本。双后端对照使用独立进程，避免现有 `_LOADED`
缓存把两个 TileSight checkout 混到一个解释器中。

新增调度算法留在本仓库。原版模式不要求安装事件模式的 integration checkout。
若接入补丁不能限制在上述边界，先重新审阅适配设计，不能直接扩大到复制整个
后端分析栈。实施提交应分别列出本仓库变化和后端接入补丁，便于后续上游化。

### 6.2 RegionEvaluation 与时间线适配

| 字段／消费者 | 事件路径写入／调整 |
| --- | --- |
| `total_s/first_s/steady_s/drain_s/trip_count` | 来自模拟边界和实例域；不重新计算工作量或最小 II |
| `selected_ii_s` | 仅在有合法单轮稳态表达时填写；多轮周期另存重复描述 |
| `resource_trace` | 从模拟的实际占用区间生成，不重新用 launch 加资源 offset 推导 |
| `finite_event_starts` | 可存有限操作的 launch 时刻，但不足以表达排队后的真实 done；不可单独作为完整模拟结果 |
| `witness_phase_starts` | 仅表达已验证的周期模板；不把有限时间线伪装成周期见证 |
| `children` | 保留前置、主体、收尾及 ID 对应关系，供结构和报告消费 |
| `strategy/estimate_scope` | `event_timeline` 及具体有限／周期模拟范围 |
| best/worst/search complete | 不适用，保持 None；不是 `searched_best` 或 `model_exhaustive` |

需要给内部结果增加可选的显式操作时间线（launch、execute、done 和重复描述）。
`program/analysis.py::_completion_trace` 对事件模式直接消费它，不能继续用
`start + bound completion_latency` 重建排队后的完成时间，也不能依赖
`strategy.startswith("periodic")` 才承认并行时间线。
旧模式的重建逻辑不变。`CompletionInterval` 可继续表示 launch→done 总跨度，
其 duration 来自实际事件差；执行起点和排队时长在扩展 trace 中明确保存。

## 7 复用哪些 TileSight 产物

| 阶段 | 复用产物 | 新模拟器／适配层消费方式 |
| --- | --- | --- |
| 操作转译 | 同一个 Program、primitive、EventRef、操作和区域 ID | 输入语义保持一致，不能按 kernel 名另开通道 |
| 缓存与流量 | 同一 cache binding、Traffic、访问归因 | 生成内存成本并保留报告；不新增随模拟时间反馈的缓存模型 |
| 成本绑定 | BoundCost 的资源区间、完成延迟、成本 provenance | 排队和执行使用这些数值，不自己推吞吐 |
| 串行区域组合 | Sequence 的总时间相加和时间线平移 | 复用，模拟器只负责被选中的并行／流水区域 |
| 工作组与整核 | work group cost、`list_schedule`／`persistent_schedule`、wave/tail 和 launch overhead | 用模拟的 per-unit 时间替换输入，不重新模拟多个 CTA 竞争 |
| 结果对象 | RegionResult、LaunchResult、ProgramResult、OpResult、CacheReport | 保持既有结果对象；增加模拟来源和时间线，不丢成本归因 |
| 报告 | AnalysisResult、service/completion trace、ID 映射 | JSON/HTML/CSV/Perfetto 和 NCU 对比共用结果结构 |

当前 staged 接线默认固定 residency=1，并明确报告 occupancy 尚未分析。
本工作不把“后端具有 occupancy 功能”写成“当前路径已经采用该功能”，不改变
现有驻留假设。NCU joint 若改变时钟、流量或 residency，必须重新绑定成本并
重跑选定模拟器；不能复用旧时间线。

## 8 报告和缓存身份

`BoundAnalysis`、profile、scan manifest、失败记录和 AnalysisResult provenance
增加 `schedule_backend`、策略版本、成本上下文摘要、模拟预算及 integration revision。
同一 Program 的两种后端共享源码／工作量身份，但排程缓存键必须不同。
原版模式维持现有 Program 身份和数值；不得把原版搜索缓存误用于事件模式。

现有 `staged.scheduling_summary`、`write_staged_bundle`、Perfetto 可复用主要字段。
需要调整三类解释：

1. 搜索未完成的提示只用于搜索模式；模拟不应因没有 best/worst 被判为失败。
2. 无 II 的有限模拟仍能展示并行资源重叠；不能按旧逻辑推断“没有周期 II 就串行”。
3. 瓶颈诊断不能把缺失的 recurrence/credit 下界当作零，或直接把模拟 II 与
   已知下界的差额归因成 packing。保留可证明的资源占用和等待事实。

流水报告至少展示 launch、execute、done、资源区间、actor、逻辑轮次和
仲裁策略。Perfetto 可保留 actor 完成跨度与资源轨道，并增补 launch／排队标记；
不把 launch→done 全跨度当作资源忙时间。跨 CTA 轨道继续标明空间分配模型的范围。

## 9 模块布局与实施顺序

本仓库拟新增 `src/tilesight_for_tilelang/scheduling/`，不放进 S1–S7 pass：

| 文件 | 职责 |
| --- | --- |
| `contracts.py` | 选择项、冻结输入、事件和结果契约 |
| `extract.py` | Program／已解调度事实到模拟输入的机械映射 |
| `timeline.py` | 事件推进、actor 前沿及确定性仲裁 |
| `resources.py` | 共享资源预约日历、容量、固定顺序 |
| `repetition.py` | 状态重复检测和经验证的时间线压缩 |
| `tilesight_adapter.py` | BoundCosts 输入、provider、RegionEvaluation 和 trace 适配 |

依次实施并分别验收：

1. **输入与端点审计。** 固定普通／WS 的 launch 关系、start/done、轮距、
   前后区域映射和 ID 守恒。区分“现有事实提取”与确有必要的字段透传。
2. **双入口和注入契约。** 参数逐层透传、原版默认不变；后端小补丁的 None
   provider 分支与原版等价。暂不靠新调度结果宣称完成接线。
3. **有限事件引擎。** 实现零时长逻辑 launch、成本执行、事件依赖及资源预约。
   先保证有限结果合法，再加入惰性实例化和稳态压缩。
4. **区域／报告接线。** 接回 RegionEvaluation、完成时间线、spatial 和报告；
   NCU joint、重放、manifest、缓存身份一并接通。
5. **Examples 与双库回归。** 默认原版作非回退基线；事件模式核对工作量和
   依赖不变、时间线合法及规模表现，不要求两种调度假设 latency 完全相等。

当前 GEMV collective dtype、Hadamard MMA 资源绑定等已知 S7 问题属于两后端
共用的输入质量问题，独立修复和验证；不能让模拟器特判它们绕过错误成本。

## 10 验证与完成条件

| 层次 | 必要验证 |
| --- | --- |
| 默认兼容 | 未传选项＝显式 tilesight；原版 program/table、依赖、工作量、latency 及非时间报告字段不回退 |
| 手工小图 | 同 actor launch 顺序、无完成依赖的重叠、done 等待、两 actor 同资源仲裁、不同资源并行 |
| 资源 | 多资源原子预约、非零 offset、已预约未来区间、零成本链、不重复计 issue 或等待时间 |
| 循环 | 首轮无前驱、skip round 0、入口真实贡献、尾部 drain、distance>1、有符号距离、多轮重复周期 |
| 契约 | 原依赖逐条在实例时间线上成立，资源无超容量冲突，全部工作实例计量一次；边界时间和 timeline 互相一致 |
| 比较 | 单 actor／完全串行图与手算一致；固定顺序的简单图与后端约束求解一致；存在不同仲裁时解释差异而非强求相等 |
| Examples | GELU、Sum、GEMM、GQA，外加当前清单其余 example，检查真实工作量与首尾，而非仅生成报告 |
| 新库重点 | ArgMax 等有限线程分组、MLA/W4A16/DeltaNet、因果和非因果 persistent；保留原始约束，不删边换成功 |
| 整体回归 | 全量新旧库；既有跳过政策保持并列出，persistent 定向单列；报告成功、输入缺口、模拟阻塞、超时、原版搜索失败分别统计 |
| Joint | 更新时钟／流量／residency 后重跑同后端，基线与 joint 来源一致；NCU 耗时仅用于对比 |

性能评估分别记录成本绑定、事件模拟、状态压缩、区域汇总、报告耗时，以及
实例数、峰值队列／预约数量和内存。与原版搜索的失败／超时不能混为一个
“覆盖率提升”数字；输入正确性和模拟正确性必须先过关。

完成标准是：用户可显式选择两后端，原版仍为默认；事件模式从同一闭合
Program 和成本输入得到合法执行时间线，经同一整核汇总输出可追溯报告。
本计划不声称 FIFO 等同真实 GPU 仲裁，也不把模拟结果标成周期最优解。

## 11 核对位置

本仓库：

- `semantics/program_binding/analysis.py`：`analyze_table`、`reanalyze_bound`。
- `semantics/program_binding/regions.py`：显式依赖与空 Actor.sequence 的装配。
- `frontend/dependency/solve.py`、`recurrence.py`、`ws/execution.py`：已有 issue 顺序事实。
- `frontend/assembly/`：S6 到 S7 的统一映射。
- `staged.py`、`staged_joint.py`、`semantics/program_binding/reporting.py`：结果及 joint 消费。
- `tools/frontend_s3_scan.py`：新前端 S7 全库入口及独立 worker。

固定版本 TileSight：

- `modeling/_pipeline/periodic_schedule.py`：ScheduleWitness／Envelope、下界及搜索。
- `modeling/native_executor.py`：`_evaluate_periodic_macro`、RegionEvaluation、Sequence 组合。
- `modeling/program/generic_oracle.py`：BoundCost、BoundOracle、BindingContext。
- `modeling/program/analysis.py`：成本绑定、completion/service trace、spatial 汇总。
- `modeling/program/results.py`、`perfetto.py`：结果与报告契约。

接入补丁基于上述固定版本，函数签名及完成时间线消费已核对。

## 12 首轮实施与验证（2026-11-23）

实现入口及安装方式见 `integrations/tilesight/README.md`。实际模块先合并为
`scheduling/timeline.py`（冻结记录、资源日历、有限事件引擎）和
`scheduling/tilesight_adapter.py`（显式输入映射、成本消费和结果适配）。
当前不做重复状态跳跃，也不构造整个展开依赖图；仅按需创建实例状态。

集成 checkout 为 `cbb91d471e83af70fdf7509aed4638a4c2196c8f`。
无 provider 时保留原逻辑；event 模式在 `_axis_dag` 和下界求解前分流。
完成 trace 使用实际 done，区域标为 `finite_domain`，不生成周期最优性声明。
成本、流量、工作组和空间分配继续由 TileSight 原链条提供。

验证基线为 `bc8ca6d` 的已保存闭合表；不是再次编译全库：

| 范围 | 闭合表重放 | 结果 |
| --- | ---: | --- |
| 新库 | 202 | 201 latency；1 个 GEMV `handle` dtype 绑定失败 |
| 旧库 | 246 | 244 latency；2 个同类 GEMV dtype 绑定失败 |
| examples | 5 | 全部 latency；另从源码完整跑 S1–S7，全部通过 |
| persistent 定向 | 2 | 180 秒限制内未完成，单列为超时 |

新库另有 2 个既有 S4 超时，没有闭合表，不计入上述 202。
旧库已有入口失败、编译失败、暂缓项及未闭合表也未被本轮重放计为成功。
新库本轮事件路径覆盖为 201/206；这是运行完成数，不是预测精度声明。

对 450 个完成结果独立核对了 2,548,372 条实例依赖和 388,594 条
资源预留：原边成立，资源区间无冲突，实例完整，区域总时长与实际完成一致。
默认后端的 5 个 example latency 与 `bc8ca6d` 精确一致。
原版入口／绑定／joint 回归及真实后端注入测试通过；joint 使用合成计数器，
没有采集新的 NCU 实测。JSON、HTML、CSV、Perfetto 接线已验证。

两项 persistent 仍需单独处理规模问题。非因果采样显示事件模拟能够完成，
随后在 TileSight 操作结果及区域流量汇总阶段仍明显耗时；不能把此次超时
继续归因于周期排列搜索，也不能据此宣称整个 persistent 分析已经完成。

本轮对旧 `legacy` 自动 buffer 推导路径不开放事件后端；CLI 明确要求
闭合表的 staged 路径，不静默切换前端。新 S1–S7 入口、闭合表 Python API、
重放工具及扫描工具均可选择两种调度后端。后续若扩展自动 buffer 推导入口，
须单独审计它新增的隐式依赖，不应在这里绕过。

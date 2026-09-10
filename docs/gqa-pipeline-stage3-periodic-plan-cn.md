# 第 3 步：把源事件关系投影为可消费的流水图

版本 v0.2，独立设计与实现审阅均 PASS。前置：第 2 步 CODE PASS。
实现范围和证据见 [第 3 步实现记录](validation/gqa-stage3-periodic-implementation-20260910-cn.md)。
本步不改变 H200 成本模型，不从 kernel 编译产物取信息，不识别 Attention/GEMM 家族。

## 目标和边界

第 2 步已经说明一个有限 CTA 内操作何时能发起、何时需要完成、barrier 如何跨组交接。
还不能把它直接称为 TileSight 周期图：需要解释数据版本、周期坐标和有限边界。

本步交付 `SourcePipelineProjection`。它引用同一 bound semantic、resolved graph 和同步计划，
包含可绑定 Timing 的周期图和实际有限事件图，不创建另一份操作语义或工作量。
第 4 步通过正式 Python 文件入口绑定官方 cost、调用 TileSight 并组合 grid 时间。

首例仍为固定 TileOps GQADenseWsKernel，8192/8192、noncausal、softcap=0。
支持范围按结构表达：有限、已绑定、每个 actor 的主要时间循环可对齐；其他结构明确未解析。
不得按内核名字选择图模板。可以在测试工具中选择这个 kernel 验证。

## 1. 输入和输出

输入：

- 同一个 `SourceDAG`，包括全部 semantic operations、accesses、regions、loops 和状态关系。
- `SourceSynchronizationPlan`，要求 source/schedule digest 匹配、有限展开完整、同步约束无环。
- 尚未带性能数值的 phase workload 引用；实际 Timing 留给第 4 步。

输出至少包含：

| 记录 | 含义 |
|---|---|
| SourceInstance | phase/fact/actor、时间迭代坐标、源事件端点、访问版本 |
| DataRequirementDisposition | 原静态 dependency 如何对应实例约束，或为何不是数据依赖 |
| PeriodicCoordinate | 每个 actor 时间轴到公共流水坐标的映射与来源 |
| PeriodicNode | 周期内 phase/同步汇合，引用原 workload，不复制计数 |
| PeriodicEdge | 端点、迭代距离、issue/completion 含义、来源 |
| FiniteBoundary | 实际执行的首轮、稳态实例、最后轮及尾部；原始完整有限边约束 |
| PhaseCoverage | 每个源 phase 的归属、次数、空分支/纯控制说明 |
| SourcePipelineProjection | 以上记录、输入 digest、适用范围、未解析原因和 backend readiness |

同步事件不是新的计算量。一次 TMA/WGMMA 只有一份 workload，issue 与 completion 是同一操作的两个端点。
汇合和 wait 可以用零工作节点表示，但必须有 source fact/代次证据。

## 2. 数据依赖必须与异步完成统一

原 521 条静态边只是数据需求与控制来源，不能与第 2 步事件边直接取并集。

处理顺序：

1. 用既有 access-use 表找到每个 access 的 phase/region；用已绑定时间坐标解析环形槽位。
2. 局部 fragment/local 状态归属 actor；shared buffer 则保留 CTA 内共享身份和切片。
   跨 consumer 的不同输出行片不能被当成同一个共享写入。
   外层 generic scalar 初始化向对应 actor 提供入口版本，但源 workload 只计一次；
   不能因后续 private-state 按 actor 隔离而丢失初始化或将它复制计量。
3. 对同一共享槽位，ready 与 free 的代次界定一次可读版本及何时能覆盖；
   对 actor 内的普通状态，用源码顺序、读写和现有 carry 确定版本。
4. 检查读在对应写完成后发起、覆盖在旧读完成后发起。已被同步路径满足的需求记录其路径，
   不重复添加更强的静态完成边；缺少的普通同步数据依赖按事实添加。
5. 不能由值/索引/同步关系解释的相关需求保留未解析，禁止按源文件跨 actor 顺序补边。

barrier 句柄选择属于同步，不是 tensor 数据 load；它的静态 control/access 关系由协议记录消费。
必须为旧静态关系保留 disposition。数量守恒并不要求新旧 edge 数相同。
闭合检查以全部实际读写实例为基准，包含同一静态 phase 跨迭代的读写；仅给 521 条旧边贴标签不够。

本步只求已知索引及简单有限区间，不扩展精确线程指令交错或一般别名分析。

## 3. 周期坐标来自循环与交接关系

不因看到 serial loop 就宣称串行完成，也不因出现某个变量名就宣称 persistent。

候选时间轴来自包含重复异步操作的已绑定有限 serial/unrolled loop。
不同 actor 的循环用重复 barrier 槽位/代次交接关联；空间 Parallel、block/thread 轴不作为时间重复。
首轮和尾部即使在不同静态 operation 中实现，也保留为有限实例，不为了组成周期伪造执行次数。

本例预期的事实（仅用于验收，不写进分类代码）：

- producer k=0..63；两个 consumer 主循环 k=1..63。
- 主循环发起当前块 QK 与前一块 PV；QK 的等待是 wait(1)，PV 的等待是 wait(0)。
- 第一个 QK/softmax 在主循环之外；最后一个 PV/归一化/存储也在主循环之外。
- 两个 K/V 槽位的复用间隔来自 free→下一次 acquire，不从任意 buffer 第一维猜 pipeline 容量。

对齐后，以相邻内部迭代的节点、端点和依赖平移一致性证明重复结构。
若槽位结构导致单轮不能平移一致，允许以槽位周期的最小公倍数作为组合周期，报告清楚
“一个组合周期含几轮”，II 换算不得重复除乘。
数值相同不是周期证明：必须保留轴映射、同源 operation、buffer/slot 关系及跨轮约束的依据。

首轮实施的具体对齐规则：从关联 TMA completion、到达与 consumer wait 的重复 barrier 选择锚点。
只有它覆盖候选 actor 时间循环，并且每轮的 slot/代次序列可解释为单调逻辑块序号时才能使用。
逻辑序号由槽位和代次组成；逐项验证其与每个候选时间轴是步长 1 的恒定平移关系。
不要求所有 barrier 的平移量相同：另一个被读入的块可能相对当前循环落后一轮。
有多个合法锚点时按稳定事实身份选择并记录等价性；不能仅见两个循环数值相同就对齐。

第一版对当前已绑定的整个有限窗口检验平移，不以“两轮看起来相同”代替覆盖。
barrier/join 按身份、槽位和周期内位置归一化，普通事件按同源 phase/actor/端点/周期内位置归一化；
边按归一化两端、迭代距离和语义类型归一化。内部节点/边多重集必须一致。
首轮缺少前驱与末轮不再交棒等边界差异保留在完整有限图，不凭推测补出实际未执行的事件。

只读探针 `tools/inspect_source_periodicity.py` 表明：本例以两轮为一窗口时，window 2..31 的
归一化节点/边全部相同，window 0/1 保留启动差异。这只是设计证据，不是正式对齐证明或成本结果。

## 4. TileSight 的接口映射

当前固定官方版本提供：

- `tilesight_new_api.ir.Timing(latency, resources)`：操作完成延迟和资源占用。
- `periodic_schedule.Phase(name, latency, resources, iteration_offset)`。
- `Dependency(source, target, iteration_distance, min_delay)`：默认 source completion；
  `min_delay=0` 表示 issue/start 关系。不能把所有边都作为 completion。
- `PeriodicDAG` 与 `schedule_periodic_dag`：周期约束及资源顺序搜索。
- `PeriodicAxisIR(dag=..., boundary_anchor_phase=...)`：官方 native 接受显式 DAG 的入口。
- native 的 `finite_witness`：按照资源顺序计算空流水启动与最后 drain。

所有映射使用版本化 backend 边界；新 API 之外不再另写性能模型。
搜索空间大时使用官方有界搜索并报告 `search_complete=False`，不把找到的最好结果称为全局最优。

经本地及独立审阅核对，官方 `finite_witness` 和 `_finite_periodic_boundary` 都默认重复同一个模板。
公开 `LoopRegion.prologue/epilogue` 则作前后相加，不能直接表达本例首尾重叠。
因此采用以下精确有限图表示，不修改官方算法：

1. 实际执行的每个 phase 实例拥有唯一 ID，全部有限 dependency 的 distance=0。
   issue/completion 映射成同一个 phase 的 start/done；它的内在 lifecycle 不再添加自环。
   wait-entry 和 release 在首版保留为两个零工作节点；generation 是零工作 AND 节点。
   特别是 named sync 的 entry 本身贡献到达，release 等待 generation；合并会制造自环。
   只有以后证明 entry 无独立到达贡献/出边且收缩不改变约束时才可优化合并，本步不做该优化。
2. 周期内部先由官方 scheduler 求 witness。每个资源的已映射有限实例按
   `(周期坐标 - PeriodicPhase.iteration_offset, 周期资源顺序位置)` 排序。
   offset 只处理一次，不能又加进 dependency distance。
3. 有限窗口裁剪后重新连接每个资源的相邻存活实例，保持资源互斥；不能只删除窗外边而不重新连接。
4. 不同静态首尾 operation 作为 boundary-only 实例保留，不要求它与内部 operation 同源。
   将源有限依赖与已确定的周期资源链合在一起作确定性拓扑扩展，把未映射的资源使用者插入顺序。
   保留所有选择和来源；有歧义时这是一个可行候选而非最优顺序；成环则拒绝该 witness。
5. 每资源的有限顺序必须恰好覆盖其所有使用者一次。将这个完整有限 DAG 作为 N=1 的输入，
   所有 iteration_offset=0，token 为空（复用约束已明确展开），交给官方 `_finite_periodic_boundary`。
   该助手仅在一个固定版本 backend 函数内调用，不复制其算法。公开 PeriodicAxisIR(dag=...)+
   trip_count=1 是等价可行但需额外巨大周期搜索的路径，不作为默认路径。

独立小探针验证上述表示能保留首尾重叠（时间 9 而非机械相加 11）；这是合成 Timing 接口验证。
N=1 结果只用于真实 CTA 有限完成时间，不把它的 steady=0 或整 CTA 超周期 II 冒充内部 II。
内部 II 单独由折叠周期图给出；首轮/最终完成锚点通过源事件定义。
官方助手的 N=1 `warmup_s` 等于指定 anchor 的起始时间。因此对零工作首轮完成汇合节点，
可在同一个有限 DAG 和同一个资源顺序下查询该 anchor，得到首轮完成时刻；最终汇合也可如此查询。
锚点定义和来源必须公开，不以测量值或首轮常数替代。它不返回全部 phase starts，
不得把公开 native 的仿射周期 resource_trace 当成真实有限事件 trace。
若某种首轮边界无法由源完成事件定义，明确不报告该分段数值，不影响已得到的完整有限时间。

第 3 步的结构门槛可使用明确标记的合成 Timing 检查端点与边界，不能把它当成 H200 预测结果。
第 4 步再绑定官方 H200 Work→Timing 与 grid/wave；不新增定标或以 CUPTI 拟合。

## 5. 完整 phase 覆盖与正式消费

不能只消费三个 actor 的异步节点。外部 scalar setup、源层条件、循环次数计算和输出也要有归属。
纯元数据/零服务控制明确列出；有正式 workload 的 generic phase 应在源树证明的初始化或尾部位置消费。
不能把全部 generic phase 一律删掉或无条件加到首轮。

新流水投影一旦通过，正式 `schedule_source_dag`/native 路由按结构覆盖采用它；
旧简单周期路径可继续服务，但同一 phase/重复次数只能被一条路径消费。
失败时保留同步/结构未解析原因，不能转回 serial 完整时间或专用 Attention model。

## 6. 验收与阶段顺序

### 3A：数据版本与事件端点

- 每条旧静态关系有 disposition；关键数据使用没有遗漏，未伪造跨 actor 源顺序。
- TMA 完成→对应读、两消费者释放→槽位复用、WGMMA 完成→读取结果/覆盖输入均有依据。
- 全 phase 覆盖与工作量守恒，含零轮尾部、generic setup；不重复计数。
- 改名、并列 actor 的源码排列变化不改变应有的依赖含义。

### 3B：周期与有限边界

- 周期平移证明、迭代距离、首轮/尾部实例能从 source/同步记录复核。
- 8192 首例每 consumer QK/PV 各 64 次，保持 130 TMA/256 WGMMA。
- 用合成 Timing 验证 wait(1) 允许后组继续、缺少启动信号不产生合法解。
- 真实有限实例与周期展开在内部窗口相同，首末窗口保留实际差异。
- 官方 DAG 能消费结构并返回有限、非负的测试 II/边界结果；这些测试值不冒充正式成本结果。

3A/3B 为同一阶段内的小步，完成后独立代码审阅通过，才进入第 4 步正式成本与全时间。
旧五例冻结回归与现有合同测试不退化；只补本阶段必要反例，不重新扫描 TileOps 全仓。

## 待本次设计审阅确定

1. 周期坐标与数据版本的最小证明是否足够，是否存在本例无法映射的源 phase。
2. 官方 finite-witness 对不同静态首末操作的表达方式；必须确认具体消费合同后实施。
3. 元数据/控制节点在正式 workload 与边界中的唯一归属，避免只对上异步计数。

更复杂的任意动态任务图、跨 CTA 同步、编译器资源分配、一般 bank conflict 与寄存器模型不纳入本目标。

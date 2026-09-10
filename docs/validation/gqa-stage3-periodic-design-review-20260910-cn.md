# 第 3 步周期与有限边界：独立设计审阅

日期：2026-09-10。独立 session：`review_gqa_stage3_design`。

结论：**v0.2 DESIGN PASS，可以进入 3A/3B 实现。**
有限消费、资源顺序提升及 wait-entry/release 保真合同均已完成定向复审。
这不是代码 PASS，也不要求提前完成 Stage4 H200 时间。不存在需要更换内核或新增定标的设计障碍。

## 审阅证据

完整阅读 Stage3 v0.1、Stage2 v0.2 和 Stage2 最终 CODE PASS 文档；检查
`source_synchronization.py`、`access_relations.py`、`source_dag.py` 和 resolved dependency 数据结构。
独立解码 Stage2 最终 bundle：172 phases，521 dependencies，其中 RAW 269、WAR 130、WAW 122。
actor phase 数为 12、75、76，加 9 个 generic。9 个 generic 中有 4 个 operation 和 5 个 control。

官方仓库实际 HEAD 为 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。直接检查：

- `tilesight/fused_op_pipeline_wave/periodic_schedule.py` 的 Phase、Dependency、资源约束和调度入口。
- `tilesight/tilesight_new_api/regions.py` 的 PeriodicAxisIR、LoopRegion、SequenceRegion。
- `tilesight/tilesight_new_api/native_executor.py:706` 的 body/timing 校验、`:859` 的有限边界助手、`:1035` 的 periodic macro 消费。
- 官方 `test_native_policies.py` 的 finite-witness 用例。

只读取 Python/TIR 与官方 API 源码；未读取内核生成 CUDA/PTX/SASS/二进制，未修改产品实现。

## 1. 官方接口：实际有限图可以消费，但须显式编码

`_finite_periodic_boundary(dag, iterations, witness, anchor_phase)` **也不是任意有限图入口**。
它展开同一 DAG 的全部 phase 共 N 次，再裁掉出窗 dependency/token/resource 边。
因此把原周期模板直接交给此私有助手，不能解决首轮 QK 与尾部 PV 不同静态 operation 的问题。

公开 `LoopRegion.prologue/epilogue` 也不解决该问题：即使选择 `finite_witness`，executor 仍把它们的
`total_s` 分别加到 first/drain；它们与循环主体不能重叠。

最小编码方式如下：

1. 从真实有限实例构建完整 DAG，每个执行实例使用唯一 phase 名；操作引用原 workload，零工作事件引用原 source fact。
2. 真实有限同步、数据、槽位复用约束均已成为实例间边，因此所有 dependency distance 为 0，
   所有 phase iteration_offset 为 0，token_buffers 为空。不能再次添加周期容量约束。
3. 为每个实际资源提供覆盖全部有限使用者且无重复的有限顺序，见下一节。
4. 把此 DAG 作为**一次完整有限窗口**，以 `iterations=1` 交给官方有限算法。
   官方仅裁掉资源顺序最后到最前的跨窗口 wrap；窗口内资源互斥与真实依赖全部保留。
5. 内部流水 II 独立来自折叠后的周期 DAG；完整有限窗口的输出仅用于实际 CTA makespan。

公开路径确实存在：构造 `PeriodicAxisIR(dag=完整有限DAG, boundary_anchor_phase=...)`，
以 `LoopRegion(trip_count=1, body=全部实例的PhaseRegion集合)` 调用 `evaluate_region`，
使用 `NativeModelOptions(boundary_policy="finite_witness")`；body 中 phase/timing 必须恰好匹配 DAG。
SequenceRegion 在这里承担公开 API 的 body 叶覆盖，实际时间来自显式 DAG。
必须给每资源固定有限顺序，防止对数千实例做阶乘搜索。

独立合成探针：prologue 延迟4、并行 load 延迟2、body 延迟3、epilogue 延迟2；
prologue/load 各自完成后 body 才可开始，body 完成后 epilogue 开始。
公开路径与直接调用官方助手都返回 total=9、first=4、steady=0、drain=5；
没有把 load 在首轮外额外串行相加为11。这只是结构测试的合成单位，不是 H200 结果。

公开路径会额外对完整有限 DAG 求一次周期解，而得到的 II 是整个窗口的超周期量，且
native resource_trace 来自该周期 witness 的 affine starts，不能视为有限最早开始时间 trace。
本例已有单独内部周期 witness，允许把私有调用隔离在唯一 backend 适配函数，以避免该额外求解：

`_finite_periodic_boundary(full_finite_dag, 1, finite_order_carrier, anchor_instance)`。

这里的 carrier 仅提供助手实际读取的 `resource_orders`；不能伪称它是经官方周期 solver 验证的 ScheduleWitness。
由适配函数核对版本、唯一实例身份、timing 对应、全部资源顺序覆盖、有限图无环，并注明
`official_private_finite_boundary_n1` 的消费来源。算法仍由官方执行，不复制最长路或资源调度代码。
有限图成环或不满足入口限制时返回明确未解析，不退回串行值。

N=1 的 `steady_s` 必为0，first/drain 只是相对一个 anchor 的划分。报告应保留真实内部 II 与有限 total，
不得把这组三项重新标作真实“首轮/63轮稳态/尾部”分解；也不能据此虚构有限资源 trace。
如果下一步需要首末两个 anchor 的开始时间，需要单独落实官方支持，不能从聚合结果反推。

v0.2 已落实一个无需新算法的精确查询办法：N=1 下 `warmup_s` 就是所选 anchor 的最早开始时刻。
在同一有限 DAG、同一资源顺序中，选取源完成事件构成的零工作首轮/最终 AND 汇合节点作为 anchor，
分别调用官方助手即可查询对应完成时刻。anchor 只影响返回的聚合划分，不参与调度约束。
此办法成立；仍不声称取得完整 phase-start trace，也不把两锚点之差冒充已证明的恒定稳态 II。

## 2. 必须补入：周期资源顺序如何覆盖不同首尾实例

只裁剪周期边不足以保证资源互斥：周期模板中的某个 phase 在首尾不执行时，它前后的存活使用者
仍应相邻串接。首轮/尾部不同静态 operation，以及 generic workload，都不能遗漏资源使用。

建议采用以下最小通用规则，输出可复核的有限 resource order：

1. 每个已经映射到周期模板的真实实例保存 `(template_phase, logical_iteration)`。
   对每资源的周期 order 记录 `rank`；使用排序键
   `(logical_iteration - template_phase.iteration_offset, rank)` 得到存活实例顺序。
   这与官方 `distance = wrap + next.offset - current.offset` 一致。
2. 按这个完整存活序列建立相邻资源顺序链，不能仅删除出窗节点/边后保留断开的链。
   这些是选定调度 witness 的资源顺序，须与 source 必要依赖分开记录。
3. 没有周期角色的首尾/generic 实例仍是完整有限图的独立节点。
   对“真实有限依赖 + 上述周期资源链”取一个共同的确定性拓扑顺序，沿它把全部 boundary-only
   资源使用者插入各资源顺序。对多个资源使用同一 phase 时使用同一共同顺序，避免分别插入造成互锁。
   已证明与周期角色对应的首尾实例可直接使用角色映射，但不能只因 work 数值相同就作同源证明。
4. 未由 source 决定的边界位置属于调度候选选择，记录其规则和候选来源，不把它说成源代码依赖或全局最优。
   扩展后成环即拒绝该 witness；不能改变 source 边来迁就候选。可继续评估另一个已找到的周期 witness。
5. 每资源最终顺序恰好覆盖全部正服务使用者，保留原 Timing 的 service_time 与 offset；
   再交给上一节的 N=1 官方消费。不得把 latency 误作 resource service_time。

这给出的是选定周期顺序的一种可构造有限扩展；周期 best/worst II 的 witness 并不自动是有限
CTA total 的全局 best/worst。报告需要限定搜索范围，不能把两个 finite total 包装成已证明的全局包络。
无需为了本阶段引入新的边界最优化算法。

## 3. 数据版本与 521 条边：现有方向正确，补齐证明单位

旧 521 条边全是带 access IDs 的静态 RAW/WAR/WAW；并非已有的实例级执行先后。
因此不能仅按旧边 source→target 顺序展开，尤其不能把两个不同 consumer 的输出切片与局部状态混成同一写入。

最小可审计的证明单位应包含：访问 ID、所属 fact/phase、actor/线程域、实际时间坐标、存储身份、
已求值槽位/有限切片、读版本与其写入实例、写完成/读完成端点。每个旧 dependency 的 disposition
引用这些实例需求及满足路径；可使用 `satisfied_by_sync_path`、`explicit_data_constraint`、
`disjoint_storage_or_slice`、`different_version`、`nonexecuted`、`synchronization_handle`、`unresolved` 等有限状态。

对 shared 的版本由 ready/free 代次和实际写入关联；对局部状态，用 actor 内 source 顺序和 carry
确定最近的有效写入与后继覆盖。对 async op，输入在完成前仍须保持有效，不能在 issue 后就允许覆盖；
读结果须等完成。初始化/输入值需要明确入口来源，不能要求不存在的循环前写入。

`AccessRelationIndex` 当前刻意只证明 invariant-base 矩形，且不把 temporal/thread 变量视为公共符号。
Stage3 需要在同一实例坐标及线程域绑定后作有限比较；不能把这个静态比较器的 unknown 当作相等或不相交。
无需新增一般别名分析，已知索引/区间不能判定时保留 unresolved 即可。

覆盖检查应以所有实际数据读写为基准，同时解释521个旧关系。仅“521个 disposition 全有值”不足以证明
跨迭代 RAW/WAR 完整，因为旧静态图中没有每次 slot 复用与每次局部累加的独立边。
需要检查每次读的有效写来源、每次覆盖的旧读完成条件，再将旧关系挂到该证据集合。
已存在同步可达路径就引用路径，不再添加更强完成依赖。Barrier handle 的 access 由同步协议消费，
不能计为 tensor load；不同版本之间也必须具体说明是哪组实例不构成该静态方向的需求。

## 4. 共同周期轴与平移证明

按循环最小值把各 actor 的第0次执行直接对齐会错：producer 为0..63，consumer 主循环为1..63。
公共轴应从 ready 的写入→等待关系、free 的释放→下次复用关系解出 actor 的整数偏移，
以一个 actor 为原点只是规范化选择。主循环中的当前 QK 与前轮 PV 必须通过访问版本得到各自逻辑位置。

一个可实现的证明：为 actor 时间轴的相对偏移建立整数等式，从 barrier 代次和关联访问版本取证；
检查所有匹配关系均满足同一解，然后检验所有内部窗口的节点、端点、依赖和数据版本平移一致性。
重复 parity 本身不够，join 也不能仅靠复制的第一个 arrival 坐标决定逻辑轮次；应使用 generation 输入集。

若采用组合周期2，保存 `logical_k = 2 * period_index + residue` 与每节点 residue。
依赖 distance 从映射后端点的 period_index 差得到；phase iteration_offset 仅用于官方资源顺序窗口标签，
不能再重复加到显式 dependency 的 distance。输出同时给 `II_per_period` 和 `II_per_logical_iteration=II/2`。

正式折叠不要求不同静态首轮/尾部 op 冒充相同源 op，它们留在有限图即可。
内部窗口至少覆盖完整可用范围，带启动交接差异的窗口应归入有限边界；不能只把“节点相同”的窗口当稳态。
尚未解出共同轴、映射冲突或平移失败，应明确 unsupported，而不是按 kernel/变量名挑模板。

## 5. 全 phase 覆盖与 generic 归属

独立确认 generic phase 对应 operation:0000..0003 和 control:0000/0001/0002/0008/0036。
前四项是源树外层计算/局部状态初始化，不能因没有同步 actor 就丢弃；它们的 workload 应在源树证明的位置
消费一次，或沿原 Work 的零服务分类记录。后五项是分支/线程配置控制，保留条件与线程域，按正式 Work 合同处理。

外层 scalar_state 初始化在进入多个 actor 前执行。若后续把局部状态版本按 actor 分开，须把初始化值
作为各参与 actor 的入口版本；不能误报 uninitialized，也不能把 generic workload 为每 actor 再计一次。
外层执行上下文与 GPU barrier 不是同一概念，不能无依据制造跨 actor 同步。

PhaseCoverage 逐项区分一次边界执行、周期执行、常量 false/零轮未执行、纯控制/元数据、未解析；
按源 Work 引用与执行次数检查守恒，同时检查 formal cost 路径只消费一次。
仅130 TMA/256 WGMMA相等不足以证明 full phase coverage。

## 验收所需的最少定向检查

保留现有 Stage2 与五例回归，在 Stage3 增加以下合同检查即可：

- 真实实例读版本/覆盖条件和521项disposition闭合，异步输入保持到完成，跨consumer切片不串联。
- 共同轴通过交接证据推导，全部内部窗口一致；首轮与启动交接差异保留，组合周期II换算正确。
- N=1有限DAG保留不同首尾op与全部资源使用者；裁剪缺失中间角色后仍保持资源互斥。
- 合成Timing显示首轮与主体可重叠、wait(1)不等待最新组、缺启动通知不能获得合法完整图。
- generic初始化与零轮分支有唯一归属；官方助手总时间有限非负，结果明确标记合成测试。

只需将第1、2节的具体消费方案及第3至5节的证明单位写入设计，再实施并接受独立代码审阅；
不要求新成本模型、任意动态任务图、更多kernel扫描或提前实现Stage4网格时间。

## v0.2 定向复审

已完整读取 v0.2。N=1 消费、offset 一次、裁剪后资源重连、首尾拓扑扩展、结果范围、全部读写闭合、
generic 入口版本与唯一计量均已明确。上述 anchor 查询办法也与官方代码一致。

复审发现新增端点压缩表述需要作一个局部修正：不能无条件合并 wait-entry 与 release。
`source_synchronization.py` 的 `storage_sync` 把 wait-entry 计入 generation 的 arrival 输入，
同时把 generation release 连到该动作的 release。合并这两个端点会把
`wait_entry → generation → wait_release` 变成环，丢失“先到达、再等待”的语义。
第一版应保留两个零工作端点；将来只有证明 entry 没有到达贡献/其他独立出边且收缩不改变约束时才可合并。
这是原 Stage2 合同的端点保真修正，不是新增模型范围。

最终定向确认：v0.2 第4节已明确首版保留 wait-entry 与 release 两个零工作节点，
named sync entry 的到达贡献与 release 的 generation 等待分别保留，本步不做该压缩优化。
其余工作操作自身的 start/done lifecycle 可作为 phase 内在 latency 表达，不能扩展成控制节点收缩。
该问题已闭合；**DESIGN PASS，无剩余 Stage3 设计阻断。** 后续仍需实施验证和独立代码审阅。

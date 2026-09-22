# generic 前置区域：独立设计审阅

日期：2026-09-22。基线：`e4f60976be09d8d7bc50c31002b8f8c889af6fa8`。
审阅对象：[首批前置区域合同](middle-ir-generic-prelude-contract-20260922-cn.md)。

## 最终结论

**限定 DESIGN PASS：允许实施当前前置区域批次；GP-1、GP-2 已在方案修订中闭合。** 这是设计批准，不是代码或端到端结果通过。

无需重新设计全图执行器，也不要求先解决所有 54 项。此次真正需要新增的是前置区域选择、一次 generic 执行与 actor 入口前沿连接。S0 的 31 项终态记录（1 complete、25 unsupported、4 failed、1 timeout）来自主会话；本审阅不重新运行该批。总范围仍为 54 项，不将本批同步/phase 改善当作总目标完成。

本审阅只读产品及方案，没有运行模型、builder、全仓测试；仅新增本文。

## 1. 认可的实现边界

现有 `synchronization.py:866` 附近在有 partitions 时只执行 actor fragments；`actor_execution_steps` 对分区外 operation 只做相关私有状态重放，不生成其 Work 或传输事件。方案针对这一真实缺口，不是看到 wait 缺 arrival 就补边。

通过现有 `semantic_region_precedes` 选取先于全部角色片段的结构根，保留根内部循环/条件并复用 `_Builder.walk`，可以避免重复解释器。现有 walk 保存 LoopVisit、iteration_coordinates、状态更新及 inactive 记录；空间轴仍由 Work 计量，不能按线程数再复制事件。

每个角色继承相同前置执行产生的、与本角色成员坐标对应的 advance frontier 是合适的。现有 `synchronization.py:620` 附近按参与线程读取前沿，普通同步操作推进到 completion，TMA/WGMMA/cp.async submit 等推进到 issue；因此应传递既有 event ID，而非根据末操作类型重造统一 completion 边。各角色不得按模型遍历顺序互相接链。

不跨边界传递未完成 cp.async/WGMMA 组、保留既有拒绝；不在本批引入状态快照导入；不能处理的交错/后置 generic 保留缺口。这些有界限制可接受。

## 2. 初审提出、修订后已闭合的两项

以下保留初审问题及其推理，避免实施时重新引入；当前均不再是设计阻断。

### GP-1：前置选择必须覆盖可执行控制，并保持一次生命周期

方案第 2 节“包含 generic 操作”若按 `operation_id` 实现，会漏掉单独的同步 control。最小例是顶层 sequence 中的 `TMA → 显式 mbarrier_arrive → actor 分区`：整段 sequence 含 actor，不能作为候选根；下探后 arrive 是 control-only 叶，不满足“含 operation”，会被漏选。storage_sync、wait 同样不能被误当作零 Work 元数据。

所需补充很小：按 generic 的**可执行 phase**识别候选，包含 operation 或已登记同步 control；纯 loop/query 元数据由现有 walk 处理，不赋新成本。根集合必须为互不祖孙包含的最大前置根，并核对该有界前缀内可执行 phase 无遗漏；不能靠 visited 去重掩盖选择器输出重复。

所有根须在同一次 generic actor domain、FiniteScalarState、frontier 和协议状态生命周期中按序 walk。若逐根调用旧 execute_actor，每根都会清空 pending transfers/CopyGroups/arrival ordinal，前一根 TMA 与后一根显式 arrival 无法形成同一合同；还会提前触发 unfinished 检查。结束检查必须在全部前置根之后执行，不能根间重置。

最小测试：分开的 TMA/arrive 控制根、分开的 issue/commit/wait 根、两个前置根有状态依赖、根无重叠、控制-only 前置不丢失。未允许协议仍按原规则拒绝。

### GP-2：barrier 代次跨执行边界必须显式限制

第 4 节已经提出“不明确就拒绝”，但尚未给出足够可实施的准入条件。当前 `execute_actor` 的 `arrivals`、`waits` 在每次调用时新建（`synchronization.py:446` 附近）；wait 首次 parity1 被编码成 bootstrap generation -1（`:698` 附近）。因此不能仅说继续使用既有检查。

反例：前置同一线程已 wait parity0，角色中再 wait parity1。若角色重置 wait 历史，后者会被当作首次 bootstrap，而非等待前置之后的下一代。这可能错误接受，并非只有更早 unsupported 的保守损失。类似的前后重复 arrival 也不能依赖两个独立 ordinal 恰好正确组合。

本批不必实现通用代次状态迁移。可采用明确且保守的边界限制：对实际执行到的同一 barrier/slot，禁止前后都有 wait、禁止前后重复 arrival，以及其他无法由现有单生成合同证明的复用；允许经过已证明的前置到达/完成→角色匹配等待。具体允许的 parity/代次必须核实，不能将前置已使用屏障的角色 parity1 自动作为 bootstrap。按实际动作/解析后的 barrier identity 与 slot 检查，而不是全树同名变量误拦 inactive 操作。

至少加入上述 parity0→parity1 反例、跨界重复到达、错误槽/代次，以及前置 TMA 到达→消费者正常 wait 正例。此限制可单独收紧本批新增路径，不改变原无前置路径的协议。

## 3. 下游消费核对与本批不扩展项

`project_source_event_phases` 按真实 action/事件保留 issue/start、completion/done，work owner 由 action kind 确定。`complete_source_phase_instances` 已有实例时不会再补入口实例，故唯一前置执行能够沿用原 Work 所有权。

成本绑定 `source_pipeline_costs.py:579` 附近从实例收集实际时间轴并传给 `project_source_work(externally_iterated_axis_ids=...)`；`source_occurrences.py:60` 检查有限实例轴与 Work 乘数所有者一致。应复用这些检查，对前置普通循环逐 phase 计数，而不新增第二本次数台账。零轮没有实例时，还须核验原 zero-trip/coverage 与 Work 0 数量一致。

但本批不能声称下游 folding 已天然支持所有前置循环：`periodic_pipeline.py:159` 以后要求所有非空 iteration_coordinates 属于已对齐异步轴；generic 前置循环会报 `finite_instance_has_unaligned_time_axis`。该错误不是当前已捕获的 `PeriodicFoldingCapabilityGap`，不会自动走有限候选路径。主会话已确认允许保留这一后续缺口，本审阅同意：不得删除坐标、塞进角色周期、广泛捕获 ValueError 或更改 fold 以强求本批 complete。

单次前置 TMA 的坐标为空，现有 fold 保留非映射实例为 finite fringe；仍需小例验证完整有限图保有 prefix issue 边与 barrier completion→wait 边，而不能仅验周期模板节点数。

新增 generic domain 会影响 `complete_source_phase_instances` 的 contextual entered 检查：后置/交错 generic 操作可能比过去更早被拒绝。拒绝未知执行本身合理，但已有成功例若退化必须逐项说明，不能以更严格就当然正确处理。原 R1 状态-only 重放不得获得 Work，也不得为避免重复而直接删除其状态作用；循环内相关状态若现有 R1 明确拒绝，本批继续拒绝，不平坦重放循环体一次。

## 4. 最小验证及后续批准方式

除方案已有测试外，需覆盖 GP-1/GP-2 两组边界、同一前置 frontier 向两个角色扇出而非角色串行、前置同步 Work 只计一次、异步 issue 与完成分开、前置根集无遗漏、0/嵌套循环和状态-only 不重复计 Work。

至少一例走同步→phase→data/Work 所有权检查，不只 assert sync complete；前置有限循环保留坐标并在现有 fold 明确失败是可接受结果，要与“该前置循环次数已经正确表达”分别报告。

批准后的本组真实重放为 A1 七项与 C 四项；保存每项真实下一阻断，不承诺本批解决全部访问/周期折叠。四 public examples 用各自原参数回归，不与四固定代表混用 expected。本批不修 BMM 的 ThreadSync 发布合同，不缩小全 54 项分母。

## 5. 修订复核与批准范围

已重新完整读取修订后的方案。第 2 节明确 generic 可执行 phase 包括独立同步 control、最大根互不包含且覆盖合法前缀、不跳过祖先上下文；第 3 节要求所有前置根共用一次 execute_actor 和同一 state/protocol 生命周期。**GP-1 闭合。**

第 4 节明确各角色独立继承同一前置 frontier，禁止串接角色；新增同 barrier/slot 的 cut 限制，只接受前置单代 TMA/arrival→每角色一次 parity0 wait，拒绝前置已 wait、角色继续提交/到达和跨代复用，不影响其他 slot。该保守边界无需通用代次迁移即可阻止上述 bootstrap 重置误判。**GP-2 闭合。** 实施及测试应按实际执行动作、解析后的屏障/slot 进行核验，保留第 2 节所列反例。

最终批准只覆盖前置根选择、一次 generic walk、既有事件/Work 投影、逐线程 advance frontier 传递及上述边界保护。前置有限循环的未对齐 fold、跨角色状态快照、交错/后置 generic、BMM 隐含发布不在本次实现批准内，仍留在全 54 项总计划继续处理。

不要求扩展任意线程重分配或新周期算法。实施后须独立代码审阅，并分别报告最小合同验证、本组 11 项真实重放及四 public examples 的结果；不得用本 DESIGN PASS 预先声明任何原失败例已取得 latency。

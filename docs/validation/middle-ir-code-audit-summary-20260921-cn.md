# 中间 IR 实验增量：独立代码审阅汇总

日期：2026-09-21。原始审阅结论：**需要修改，尚未通过代码验收**。

后续实施状态见文末第 7 节；以下第 1–6 节保留原审阅记录，不将历史失败改写为通过。

本轮补审此前已经实施的全部中间 IR 增量，而不只是下一阶段的设计。两名独立审阅者分别检查 actor/值解析与同步/传输路径，主 session 复核证据。发现四项确定问题；尚未证明的风险和明确不支持的范围没有扩充为阻断项。

## 1. 审阅对象与冻结范围

- 仓库：`tilesight-middle-ir-experiment-20260921`，分支 `experiment/middle-ir-semantics`。
- 基线提交：`7cfa9f45d634f98d724848d5fe62c2e66c954077`，审阅对象包含基线之后尚未提交的修改与新增文件。
- [SHA256 输入清单](middle-ir-code-audit-input-20260921.json) 固定 25 个文件：17 个产品实现文件、5 个测试文件、2 个实验脚本与工具 README。
- 本轮仅新增审阅文档和仓库外的诊断证据；没有修改产品、测试或实验工具，没有提交、推送。
- 收尾核对：25 个文件与冻结摘要一致，未出现清单以外的新增产品、测试或工具文件；`git diff --check` 通过。

这里的“中间 IR”是 LowerTileOp 前的主要提取对象。较后层和 device IR 在本轮用于对照编译行为，不能把这次实验说成已经完成 device IR 单一入口迁移，也不能说编译后同步补充已接入正式模型。

## 2. 覆盖分工

产品路径以 `src/tilesight_for_tilelang/` 为前缀。

| 独立审阅 | 产品增量 | 测试及工具 |
|---|---|---|
| actor / 值 / shuffle | `contracts/source/partition.py`；`model/graph/partition.py`；`model/work/cta_census.py`；`model/values/{resolver,guards}.py`；`model/semantics/catalog/shuffle_calls.py` | `test_middle_ir_semantics.py` 的 actor 部分；`test_split_guard_values.py`；`test_middle_shuffle_alias.py` |
| 同步 / 传输 / 周期 / 工具 | `contracts/source/synchronization.py`；`model/graph/{synchronization,copy_groups,periodic_pipeline,pipeline}.py`；`model/backends/tilesight/source_pipeline_costs.py`；`model/semantics/extract.py`；`model/semantics/catalog/{tma,async_copy,control,surfaces}.py` | `test_middle_ir_semantics.py` 的 TMA 部分；`test_managed_copy_groups.py`；`test_periodic_slot_streams.py`；两个实验脚本和工具 README |

两份报告也追查了相关既有消费者，不只检查新增函数：

- [Actor / value / shuffle 独立报告](middle-ir-actor-value-code-audit-20260921-cn.md)。
- [同步 / 传输 / 工具独立报告](middle-ir-sync-code-audit-20260921-cn.md)。

## 3. 四项必须处理的问题

| 编号 | 问题与证据 | 影响及修正边界 |
|---|---|---|
| AV-1 | 同一个 actor 的两个片段之间有通用标量写。真实 TIR 中该写把循环次数改成 2；静态值解析得到 2，但同步解释与 CTA 工作量统计仍以 `complete` 返回 1。 | 遍历丢失状态更新。必须按原执行顺序纳入影响该 actor 的通用操作，不能只连接 actor 自己的片段。 |
| AV-2 | 对同一 actor 的片段分别做嵌套线程域细分，得到 0–15、16–31 和 0–31 三个不同 actor；前两者分别与第三者重叠。由直接调用生产分区算法的语义合同反例复现。 | 细分应覆盖该 actor 的全部片段，不能把共享参与线程的片段当成独立执行角色。未宣称已经量化其端到端延迟影响。 |
| SY-1 | 带 `emit_arrive=1` 的 TMA 在所选 bulk1D lowering 中只有 expect_tx 和 load，没有对目标 barrier 的 arrive；模型却生成一次 arrival，同步及访问证明均为 `complete`。 | 不能仅因属性存在就兑现同步事件；同时必须保留影响线程选举的 `leader_scope_threads`。实际发出与请求属性需要区分。 |
| SY-2 | 相同 managed-copy 请求，32 个 float16 元素实际被 lowered 为普通 shared store；float32 对照才有 cp.async。模型却将两者都记为 `cp_async_issue`。 | 不能把请求异步搬运等同于已经生成异步协议。传输完成语义、同步建图和成本消费者应消费同一份已确认事实。 |

SY-1 的重要口径：这两个 bulk1D 反例实际均没有目标 barrier arrival，不是一个有两次、另一个有一次。leader scope 在其他 TMA 分支可能改变到达次数，是固定 TileLang 源码推导的附加缺口，不冒称本轮硬件测量结果。输出侧 `tma_store_arrive` 也不是这里的 mbarrier arrival。

这些问题不是通过给 GEMM/GQA 单独加判断能够解决的，应修正公共的 actor 遍历和传输/同步接受合同。

## 4. 本轮验证实际做到了什么

在 183 的现有环境中运行了五个小型 IR 诊断：一个跨片段状态写反例、两个 TMA 对照、两个 managed-copy 对照。本地另运行一个嵌套 actor 分区的语义合同诊断。产品文件、五个新增测试和两个 Python 工具与本地冻结输入的摘要一致；远端工具 README 不同，不声称整个远端 checkout 与本地逐字一致。

本轮没有执行 GPU kernel，没有运行 NVCC、CUPTI、NCU 或全仓扫描。对照传输的四例只执行 TileLang 的 IR lowering；它们证明模型和实际生成 IR 的差异，不证明 GPU 实测时间或死锁。状态写反例仅用于验证解析与计数，不作为可直接部署的 GPU kernel 正确性测试。

原始脚本、结果和实际 IR 位于仓库旁的 `gemm-lowering-inspection-20260921/`，具体文件见两份独立报告。此前代表测例延迟不变和局部测试通过的记录仍保留，但不替代本轮反例，也没有重新认证为全量测试通过。

## 5. 不扩大本轮修复范围

- guards 的结构等价规则、shuffle 新别名未发现确定新增错误，不因追求覆盖面而重写。
- CopyGroups 的提交组等待等局部规则未发现确定计数错误；没有把尚未复现的 consumer 复用疑点增加为第五项阻断。
- 跨片段循环归属、某些实际槽与数组容量的差异仍可能明确返回不支持。这些应记入后续范围，不与错误返回 `complete` 混为一谈。
- 编译后同步来源的 Stage A 探针仍未通过验收，不允许据此继续接入模型；先前设计审阅通过不代表这一步实施通过。

## 6. 建议的后续顺序

1. 根据四项已证实问题形成修正方案，分为“actor 全片段执行与状态”和“传输请求、实际同步语义”两组；明确统一的数据来源及下游消费者。
2. 独立审阅方案后实施。未知范围可以明确不支持，但不能靠删边、固定次数或算子名称特例通过。
3. 将本轮反例纳入针对性回归，验证四个代表测例及相关既有合同不退化，再独立复审代码。
4. 之后继续编译后同步来源的验证与接线；未解决的范围明确记录，不追加无止境的保守检查。

本轮到审阅为止，未执行上述修复。

## 7. 审阅后的实施进度

| 原问题 | 修正及验证 | 独立复审 |
|---|---|---|
| AV-1 跨片段通用状态写遗漏 | 按 actor 全部片段与相关状态写的真实顺序解释；常量更新的同步与 Work 计数一致 | [R1 CODE PASS](middle-ir-actor-remediation-code-review-20260921-cn.md) |
| AV-2 嵌套细分产生重叠 actor | 多片段统一处理，不把同域片段分别拆成独立 actor | 同上 |
| SY-1 请求误当实际 TMA arrival | 统一接受规则；保留 leader scope；未证明的实际到达不生成事件 | [R2a CODE PASS](middle-ir-transport-remediation-code-review-20260921-cn.md) |
| SY-2 managed 请求误当实际 async | 不再生成猜测的 cp_async_issue；同步和成本入口均检查；inactive 不误拦 | 同上 |

[R1 验证](middle-ir-actor-remediation-20260921-cn.md) 与 [R2a 验证](middle-ir-transport-remediation-20260921-cn.md) 分开记录。R2a 合并合同测试 145 项全部通过，四代表例全部获得 latency。

此状态只说明四项错误接受/解释问题已经按相应修正范围处理。R2b 的实际编译同步事实关联仍未通过，自动 WS / managed-copy 的正向支持尚待恢复，不能由 R2a 的通过宣称完成。未修改正式仓库，未提交或推送。

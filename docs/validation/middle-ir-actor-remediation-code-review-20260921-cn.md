# R1 actor 执行修正：独立代码复审

日期：2026-09-21。最终裁决：**R1 CODE PASS**。AV-1/AV-2 的修正实现和针对性验证通过本次独立复审；没有剩余 R1 阻断。Increment 的完整 prepare/Work 入口仍明确不支持，fresh 提取的 stable ID/摘要变化仍待归因，均在下文保留边界。本结论不涵盖尚未实施的 R2a，也不代表整个中间 IR 实验已通过代码验收。

## 1. 范围和基线

按已通过的 [R1 设计](../plans/middle-ir-audit-remediation-design-review-20260921-cn.md) 复审新增 `model/graph/actor_execution.py`，以及 `partition.py`、`synchronization.py`、`model/work/cta_census.py` 的 R1 修改；读取 `tests/test_actor_execution_steps.py`。对照 [修正前代码审阅](middle-ir-actor-value-code-audit-20260921-cn.md) 的 AV-1/AV-2，不把整个相对 Git 基线的旧实验 diff 当成这次新修正。

另核对最终 [实施与验证记录](middle-ir-actor-remediation-20260921-cn.md)，其五文件摘要、测试去重、四例结果、increment 入口限制和 stable ID 开放问题与本页证据一致。

本审阅没有修改产品或测试，没有运行大实验、全仓扫描或 GPU；本地没有 TileLang。真实 TIR 和代表例由主 session 在既有 183 环境验证，本页不重复运行。

## 2. AV-1 消费顺序和 Work 所有权

`actor_execution.py` 从原语义树和 graph 的 `actor:generic` 归属选择通用操作，只读已创建的 `FiniteScalarState.buffer_ids/definition_ids/by_operation` 来判断相关性。它不执行 apply，也不改变语义树或 Phase。片段和有关通用写均需要结构先后证明，preorder 只排序；无法证明的祖先循环、条件或顺序明确返回未完成。

同步 consumer 的 `actor_actions()` 依次消费这些步骤，遇到 state operation 才调用 apply，遇到 fragment 才 `yield from walk`。因此前一个片段的惰性遍历和操作后写回完成后，才会执行夹在中间的通用更新。`frontier`、待完成搬运、提交组和有限状态对象没有在片段之间重建。通用写不新增同步动作，状态序列仍进入既有 `state_writes` 和 before-state 重放。

CTA census 使用同一个 helper 和状态闭包，state step 不调用 `count_operation`。通用 Work 仍由 row 中既有 generic phase 统计一次，不因多个 actor 各自更新私有标量而重复。完整 CTA 路径直接走完整根，不经过 helper 重复应用其内部操作；单片段保留首片段前初始化的效果。

代码没有把所有先前写在每个片段入口重新执行，也没有把全部 state steps 提前求值；这两类会破坏 `state = state + 1` 的实现均未出现。第一片段后、最后片段前的更新可以进入正确位置，最后片段之后的更新不提前用于过去的消费。

## 3. AV-2 分区身份

`_refine_nested_thread_partitions` 先按 actor key 组织全部根片段，多个片段直接保留，单片段才进入既有 refine。因而 AV-2 的第一个片段不会单独取得两个新 actor key、与第二片段保留的整个域重叠。

现有 sibling 路径在同父作用域先做精确域合并与 peer 互斥，单片段 refine 只产生原域的互斥子集；这次多片段保持不细分，与两个 consumer 的同 key 域一致检查共同保证本缺口的边界。不需要为了这个修复对所有顺序 pipeline 复用的线程域做全局互斥断言。未发现有理由将不同顺序作用域合法复用线程增加为新阻断。

多片段内的非均匀分支仍由原 walk 处理，不会被改成两个全域执行的分支；消费者不支持时明确未完成。

## 4. Increment 反例的测试层次

最终源码和 JUnit 证明：constant AV-1 经过 `prepare_source_values → sync/census` 得到正确次数；两片段为 2，三片段依次为 2、3。Increment 变体在 `prepare_source_values.require_count` 被既有规则拒绝。

将 increment 的原始 `build_source_dag` 结果直接交给现有有限接口，且不修改 graph、quantity、解析器或预设状态，符合 R1 边界。该验证用于确认本次通用更新在前片段状态形成后执行；它不能证明完整高层入口已支持该 recurrence。constant 必须继续保留完整 prepare 链并返回 2，不能用更低层测试替代已复现 AV-1 的修复。

最终测试实际到达的边界是：原始 IR 的有限同步可以按 2 或 2、3 轮执行，producer state_writes 为 `[1, 2]` 或 `[1, 2, 3]`，loop 的 before-state sequence 对应正确值；CTA census 因静态 Work quantity 未解决而返回 `incomplete` / `unresolved_work_quantity`。测试明确断言 prepare 抛出 `SourceValueError` 和 census 未完成，没有伪造 quantity、graph 或 source assessment。这个限制不能改写成“increment 全链路通过”，也不需要为 R1 扩改 resolver。

## 5. 验证记录和最终验收

最终读取的 `tests/test_actor_execution_steps.py` SHA256 为 `72e03b5422139db9fe2d6d80576cd6b6032d2944370b8417c2eb3c10d4b791ae`。8 个参数化测试项覆盖 AV-2、constant/increment 各两种片段数、外层时间循环拒绝，以及有关 generic 写在 branch/loop 内时的拒绝。Constant 正例直接断言同一通用操作分别更新两个 actor 各一次、generic Work 只计一次；同时检查原语义树不变、完整 producer 写序列及 loop before-state。条件/循环拒绝项是基于真实提取结果构造语义包装的 helper 合同测试，不冒称新增 GPU 程序验收。

独立解析两份已归档 JUnit：

- [相关集合](../../../gemm-lowering-inspection-20260921/actor-remediation-r1-tests.xml)：82 项，errors/failures/skipped 均为 0，14.039 秒。
- [最终 R1 文件](../../../gemm-lowering-inspection-20260921/actor-remediation-r1-final-tests.xml)：8 项，errors/failures/skipped 均为 0，4.102 秒。
- 用 `(classname, name)` 核对交集为 6，合计 84 个不同测试 ID；不是 90 个，也不是一次命令跑出 84 项。最终 8 项覆盖了补充后的断言。

读取 [四代表例结果](../../../gemm-lowering-inspection-20260921/actor-remediation-r1-representatives/results.json)、summary 和 manifest；独立与本地 `middle-work-r3-results.json` 逐例核对：四例全部 complete，kernel-body latency、II、Phase/依赖/carry/pipeline-buffer 数、Work partial 状态、target 和 pass configs 均相同。

| 代表例 | kernel-body 预测（µs） | 结果 |
|---|---:|---|
| GEMM | 2356.0859203220186 | complete，与 r3 相同 |
| GQA D128 | 856.0179174004867 | complete，与 r3 相同 |
| GELU | 71.23139047619047 | complete，与 r3 相同 |
| Sum | 36.0492 | complete，与 r3 相同 |

这些是模型预测，不是 GPU 实测。归档保留逐例 lowering、建图、values/Work、native 和总耗时；本审阅没有重复模型运行。

## 6. 摘要变化与剩余边界

读取 [原始结构差异记录](../../../gemm-lowering-inspection-20260921/actor-remediation-r1-comparison.jsonl)，并审查其只读比较脚本。该记录是在 183 对真实保存的 JSON 递归比较得到：bundle 差异仅为 `stable_id` / `facts_digest`；GEMM/GQA native 各仅有两个 `finite_result_digest` 和一个 `periodic_schedule_digest` 改变，其余字段相同；GELU/Sum native 完全相同。

本地已归档新的 bundle/native，但旧 r3 原 bundle/native 目录不在本地，不能本地重放该原结构比较。因此上述逐字段结论引用已保存的远端比较证据，不声称本审阅又独立算出了同一结构 diff；本地结果层比较已另行完成。

Fresh 提取为什么改变 stable ID 尚未解决，不能写成“原始摘要相同”或已经证明只是无害随机性。现有证据没有显示 R1 新增事实关系、Work 或 timing 错误，因此该身份稳定性问题保留为后续开放问题，不据此重跑全仓，也不在本次修复中修改稳定 ID 生成规则。

最终复核的产品摘要：`actor_execution.py` 为 `3c84c1da9a48c47dbbed7679e9f8eab47a113e57cd0b53ac43f8e3a38ce230e3`；`partition.py` 为 `3c7bb380873fbe4b2d994310c437a35f54f016eb23eee25e9003db0f50d6d5c4`；`synchronization.py` 为 `521f6a88cec198653b206e8bc5b5c540cd4c1f5bfe10b958acbc4062c347ca61`；`cta_census.py` 为 `37f6a131f5423792102d0b7a13cf472c4ef0cfd9e4418f52faacea4966c428d3`。

最终裁决：**R1 CODE PASS**。R2a/SY-1/SY-2、编译后来源证明和未支持的完整 recurrence 入口均不由本页豁免或宣称完成。

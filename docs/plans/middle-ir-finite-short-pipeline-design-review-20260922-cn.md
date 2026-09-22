# S4a-2 短循环有限图入口：独立设计审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 DESIGN PASS，可实施。** 已完整阅读 [方案](middle-ir-finite-short-pipeline-design-20260922-cn.md)，对照当前 `_coordinate_alignment` 和 `fold_source_pipeline` 的两个失败点及已有 typed finite 消费路径。

不足两个完整窗口无法证明重复规律，但不否定已展开有限图；没有异步重复轴或一个 actor 有多个非嵌套异步轴，也只是不能采用当前唯一轴周期模板。这两种情况以明确 typed reason 进入已有完整有限 DAG 是合理的能力边界扩展。

## 批准范围

- 只在 `one_repeated_async_time_axis_per_actor_required` 与 `insufficient_complete_periodic_windows` 原检测点改 typed reason，不添加普通 ValueError 捕获。
- 正式事件投影的 complete synchronization/finite expansion 要求，以及 fold 入口的 complete access proof 和摘要一致性，全部保留。
- 不补造坐标、Work、循环次数、节点或依赖，不改变成本。完整有限图仍保留全部实例，官方有限候选结果不称为 periodic II。
- 缺少全轮 barrier 映射、足够窗口条件下的内部节点/边平移失败、访问无序等不改成新的能力 reason。不能通过人为缩短输入来绕过已有错误。

## 最小验收

方案所列短合法图、无重复轴、多非嵌套轴测试足够；补入现有枚举参数化的 typed 与同文本普通异常消费测试即可。stale/incomplete proof 应先拒绝，原足够窗口但损坏中间依赖的反例仍硬失败。

四个真实 case 应使用原参数正式 profile，分别记录有限正 latency、scope、II=None、reason 和耗时。四 examples 回归和次数守恒沿用现有测试，不因本设计通过提前登记正式完成。

本次未修改产品，未重跑真实输入或 GPU；实施后独立代码审阅。

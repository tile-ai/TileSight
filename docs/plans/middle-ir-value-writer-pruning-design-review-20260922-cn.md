# S5a 候选 writer 结构筛选：独立设计审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 DESIGN PASS，可实施。** 完整阅读 [方案](middle-ir-value-writer-pruning-design-20260922-cn.md)，并逐项核对 `WorkloadValueResolver._read` 的直接 writer、进入新循环检查、末尾跨轮 writer 三条路径。

## 批准的最小改动

1. 直接 reaching writer 的 buffer、访问种类、operation 存在性与 preorder 均为纯结构条件；把已有 preorder 排除移到 `region_disabled` 前，只避免计算原来必被排除的未来 writer 条件。writer 集合、倒序选择、地址比较及支配检查不变。
2. 末尾跨轮检查先计算 writer/read 的共同祖先中是否有循环；没有共同循环的 writer 原来就不可能通过此分支返回。先排除它们再求 guard，不减少合法候选。
3. 同循环 future writer 必须继续检查并返回既有 `loop_carried_state`；不能把第一条的 preorder 限制复制到跨轮路径。中部 `entered_loops` 的现有短路检查不需要修改。

这里的 owner 是现有 operation 归属检查，不授权新增按 actor 名称或 kernel 类别过滤。只重排现有必要条件，不缓存依赖求值栈的结果，不提供缺失数据的估值，也不改变真实候选的 guard、版本及数值语义。

## 实施验收

- 不可能提供值的未来且非共同循环 writer：用求值监视/故障注入确认其 guard 不被求值，不只是比较最后结果。
- 同循环 future writer 保留 `loop_carried_state`；此前但明确被禁用的 writer 仍被跳过。
- 现有支配、分支、有限状态测试不退化。
- NSA topk 原配置单独记录阶段耗时与正式终态。结构剪枝通过或耗时下降不等于端到端完成；若暴露真实未知值，继续明确报错。

本次仅设计审阅，没有修改产品或运行 GPU。实施后仍须独立代码审阅。

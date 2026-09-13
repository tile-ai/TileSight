# 无用局部 Work：独立审阅记录

审阅 session：`/root/unused_local_work_review`。主 session 实施，审阅 session 只读检查代码及证据。

## 设计

v0.1 审阅结论：DESIGN PASS，实施前将意见明确到 v0.2：

- 复用 SemanticValueIndex 的遍历，不复用旧活性集合充当新的固定点。
- 用 storage identity / allocation origin，而不是 buffer 名称判断私有存储。
- 有 volatile annotation 时可以全局停用新排除，不扩展精确作用域分析。
- Work active 集、memory `_access_dispositions` 和正式结果共享同一个判断。
- `SourceDAG.observable_work` 为缓存属性，replace DAG 后必须重新计算。
- 旧 `semantic_values.live` 明确是原始引用信息，不是最终计费选择。

通过后才修改实现。

## 代码

独立审阅已核对：

- data Var 使用 `same_as` 关联存储；同一存储多个视图保守保留。
- 普通 copy/fill/local elementwise 的有限候选集合；原子、同步、TMA、未知效果保护。
- 全 buffer 反向传播、控制/地址/分支/循环 carry 使用。
- Work active 集同时用于 compute、cache 和 streaming；原始 graph 不删除。
- 非计费 global access 仍有 accounting 记录，但没有 cache timing owner。
- 正式 `work_observability` 直接使用缓存查询，不重新归类。

首轮实现审阅无阻断，要求完成数值回归后确认交付。对应数值和测试见
[验证记录](../validation/unused-local-work-20260913-cn.md)。

未来 exact handler 只传 buffer fact 而不传 access/value-root 的情形记入开放项，不扩展本轮 scope。

最终结论：**CODE PASS**。审阅者独立读取本地 Lerp 四项 before/after 证据，并逐字段比较 GEMM/GQA/Sum/GELU/BMM 的 results、semantic_summary、execution_region_plan，15 项全部一致。
最后的格式化及 `extent_expr_id` 结构根补充后，组合测试已完成，仍为 165 passed、1 skipped、3 项既有失败；不是待执行计划。

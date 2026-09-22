# S4a-2：短循环和缺少唯一重复轴的有限图入口

日期2026-09-22。主session实施，待独立设计审阅。

固定54项中4例已经完成同步、访问版本证明，却因折叠能力边界失败：
Conv1D pointwise：`insufficient_complete_periodic_windows`；
GDN dense group start scan、Mamba chunk scan/state：`one_repeated_async_time_axis_per_actor_required`。
现有S4a-1已对嵌套/额外未对齐时间轴使用正式有限图调度，这两类应采用相同边界。

## 修改

将这两个明确能力缺口加入 `PeriodicFoldingGapReason`，在原抛出点改为
`PeriodicFoldingCapabilityGap`，交由已有消费者使用完整有限图及kernel/grid组合。
不改同步、访问、坐标、次数、成本、节点或依赖；不构造假的periodic II。

仍先要求 complete finite synchronization（事件投影入口）、complete access版本和
匹配摘要（fold入口）。仅两个明确抛出点变化，不捕获所有ValueError。
缺barrier全轮映射、缺节点、重复标识、内部平移不变性失败、无序冲突等仍保留原拒绝。
不足两个完整窗口不能证明周期规律，但不否定已有完整的有限执行关系。

## 验证

短的合法有限图、无重复异步轴、一个actor多个不嵌套异步时间轴触发typed能力缺口；
错误/不完整access proof先拒绝，不因类型转换消失；原损坏中间依赖反例仍硬失败。
4例原参数正式profile输出有限正latency、II为空、报告明确finite candidate；
相关fold/finite/次数及四examples回归。独立代码审阅。

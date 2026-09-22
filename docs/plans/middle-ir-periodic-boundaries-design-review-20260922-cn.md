# 同步通道及有限折叠边界：独立设计审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**S1b-1 与 S4a-1 分别限定 DESIGN PASS，可以分别实施。** 两项不互相代替验收，实施后分别代码审阅。

## 审阅依据

完整阅读 [本轮方案](middle-ir-periodic-boundaries-design-20260922-cn.md)，对照 `periodic_pipeline.py` 的坐标对齐、周期窗口及节点/边多重集验证，`source_pipeline_costs.py` 的 typed capability 捕获与现有 finite 路径，以及 `pipeline.py` 的同步完整性准入。

没有更改产品、启动真实输入重放或 GPU 测试。decode 的槽用途和四个前置循环 case 来自主 session 保存件取证，不视为独立重采结果。

## S1b-1：通道候选，限定通过

数组 allocation 不等于一个同步通道。将同一数组中两个数据通道和 bootstrap 混成五槽环，确实可能破坏原 q-offset 恒定条件。使用来源 operation/control、actor、axis 身份集合划分候选，是对既有证据的结构分组，不需要猜测 kernel 类型。

批准边界：

- 先执行并保留原整数组成功行为。只有原候选未证明时才尝试新通道候选，不改变已成功结果的 anchor 或周期口径。
- 分组仅使用稳定来源及轴身份，不使用显示名，不按动态 event hash 排名确定语义。槽仍是实际 slot，generation 仍是原 `generation_number`；不能在子通道里重新编号代次以制造恒定 offset。
- 候选必须覆盖每个 required actor/axis 的全部实际取值，不能把两个半覆盖的不同来源拼成一个有效通道。bootstrap 单次记录保留在 finite 图，但不足以证明重复轴对齐。
- arrival 信息纳入周期通道识别，避免漏掉复用许可通道。新 LCM 仅是周期候选，不替代原完整内部窗口节点/边多重集的平移不变性证明。
- 坐标保留原 barrier identity 和 generation evidence IDs；不添加同步边，不改 Work 或时间。通道拆分后剩余缺轮、偏移不恒定、内部边改变仍拒绝。

不同起点、不连续槽、半覆盖、缺一代和破坏内部边反例，以及旧成功路径不变，已足够构成本次实施验收；不要求新增复杂通道协议框架。

## S4a-1：明确有限能力分支，限定通过

独立有限前置循环已经展开成完整实例，却不属于主体的对齐时间轴，这是周期模板能力边界，不等于有限图无效。保留整个有限图交给已有官方有限调度路径合理。

当前正式 binder 在 folding 前通过 `project_source_event_phases`/coverage/data 验证同步与展开完整性；fold 入口仍校验 data complete 和输入摘要。因此可以只把 `finite_instance_has_unaligned_time_axis` 检测点转换为新的 typed capability reason，让现有明确捕获分支消费。

批准边界：

- 不使用文本匹配，不扩大成捕获普通 ValueError。文本相同的普通异常不应进入有限路径。
- 数据冲突、同步未完成、缺输入/缺实例、摘要不符、无法证明通道对齐或内部平移不变性失败，不属于新增的 extra-axis reason。
- 有限图保留前置/主体/后置的全部实例和原坐标，沿用现有每实例唯一 Work owner，时间轴只计一次；不删除前置节点来凑周期模板。
- 报告保留有限候选范围及具体 typed reason；periodic II 为 None，不声称周期搜索或最优 II 成功。grid/residency 继续由既有路径组合。

这不要求本轮实现混合前置/周期核/后置的压缩模型；后续优化不阻挡正确的有限分析结果。

## 后续验证及范围

两部分按主计划分别记录真实正式入口结果和耗时。四个前置循环 case 即使 data complete，也必须另证 latency 与 scope；五项 decode/prefill 不得只凭新坐标对齐宣称成功。全体 54 项范围和旧四 examples 回归口径保持不变。

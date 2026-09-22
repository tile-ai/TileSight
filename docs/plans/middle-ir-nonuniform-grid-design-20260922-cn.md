# S4b：最重CTA代表与官方grid组合

主会话，2026-09-22，待独立审阅。

五个原测例因已有单驻留/单波次人为准入限制，尚未进行后续证明：sliding两例
grid=(64,16,1)，conv1d grid=(128,2,1)，grouped-replay grid=(32,1,16)，
general-prefill grid=(128,16,1)。这些grid都在现有4096 CTA普查预算内。

沿用用户已确定的“相同流水、最大计算量CTA代表”近似，不新增成本模型，也不
称其为严格最坏延迟或真实并发调度。只有计数完整、单kernel/singleton cluster、
跨CTA访问独立性已证明时采用。

## 接线

- contextual路径继续先普查每CTA工作量，只为最大计算量代表建图、成本和有限调度。
  取消仅适用于旧单波次组合的residency==1、grid<=SM限制；其余证明和预算保留。
- 条件分组路径保持原单驻留单波次行为。若分组证明已完整但launch为多波次/多驻留，
  转入上述统一代表路径；不是按kernel名称分派，不在多个group之间逐项重建图。
- 代表的完整CTA Timing和逐资源service直接交既有model_native grid接口，使用原grid、
  原residency与resource_bound策略。适配器不手乘波次数，不再次缩放SM/CTA成本。
- 报告保留实际CTA工作量统计，明确所有grid work unit按最大计算量代表建模，
  多驻留资源组合仍由TileSight完成。不能将原平均工作量改成最大值冒充实测。

接口数据需同时保留选择策略和grid组合假设；单波次原结果及全部Work次数账本不变。
未完成普查、跨CTA共享/atomic、多kernel、cluster协作仍拒绝。

## 验收

可手算的不同工作量CTA，grid超过SM且residency>1；验证只建立一个代表同步/成本图，
输出保留原grid、resident容量、有限CTA Timing与全部资源service，只调用一次官方grid组合。
负例保留解析不完整、内存冲突、多cluster拒绝。原单波次结果及四examples不回退。
五项原参数正式验收并记录耗时；推进到其它证明失败仍不算complete。独立代码审阅。

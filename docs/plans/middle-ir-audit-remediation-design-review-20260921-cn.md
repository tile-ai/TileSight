# 中间 IR 修正方案：actor 执行设计独立审阅

日期：2026-09-21。审阅对象：[修正方案](middle-ir-audit-remediation-plan-20260921-cn.md) 的 R1，首次读取 v0.2，复核补充后的 v0.3。结论：**R1 DESIGN PASS**，没有剩余 R1 设计阻断；可以按此边界实施，实施后仍需独立代码审阅。

R2a/R2b 的分步目标相互一致，但本页不代替同步审阅者对 R2a 全部成本入口的专项审阅，也不授权 R2b 在来源验证通过前接线。本结论不是整个修正已完成或代码已通过验收。

## 1. 依据和范围

对照已确认的 AV-1/AV-2 及现有 `contracts/relations.py`、`model/graph/{partition,synchronization}.py`、`model/work/cta_census.py`、`model/values/{finite_state,iteration}.py` 和相关 Work 消费逻辑。没有修改产品或测试，没有运行新实验、全仓扫描或 GPU。此前反例见 [actor 独立代码审阅](../validation/middle-ir-actor-value-code-audit-20260921-cn.md)。

## 2. AV-1 的修复路径成立

现有 `cta_census.py:161` 与 `synchronization.py:397` 只选首片段前的 generic 初始化。R1 用同一个只读 helper 提供片段和有关通用状态操作的交错顺序，能把已复现输入解释为：

```text
第一片段写 state=1 → 通用操作写 state=2 → 第二片段读取 2 并执行两轮
```

`state = state + 1` 也在前片段执行完后求值，能避免提前执行和“每片段重新初始化所有历史写”的错误。同步 walk 是生成器；方案明确要求顺序消费步骤，不能先执行所有 state steps。这个要求与现有 walk 在操作 yield 之后提交状态的时机兼容。

有限状态对象在整个 actor 期间保留，通用状态步骤仅调用 `apply`，不新建 actor、动作或事件，也不清空 pending transfer/commit group。因此可以修复标量状态顺序，同时保留既有跨片段 copy 顺序。

每个 actor 对同一通用操作最多应用一次，表示该操作对各线程私有状态的影响；Work 仍由原 generic Phase 统计一次。两者是不同合同，不应把每个 actor 的状态重放次数乘到 Work 上。已有 `state_writes`/before-state sequence 能容纳没有另造同步动作的通用写，不需要新公开 schema。

完整 CTA 路径仍应直接遍历完整根；不得又通过 helper 应用一次根内的通用操作。单片段路径保持原有初始化效果。此处已被方案的既有路径保持和唯一更新要求覆盖，代码复审时核对实际接线。

## 3. AV-2 的修复路径成立

现有 `_refine_nested_thread_partitions` 最后逐个 partition 调用 `refine`，没有看到同 actor 的其他片段。方案在细分前按 actor 汇总：多片段保持已证明的完整线程域，单片段沿用原来的纯嵌套细分。这样不会再次产生 AV-2 中 `0–15`、`16–31` 和 `0–31` 三个相互重叠的独立 actor。

内部条件仍由现有递归 walk 解释。多片段 actor 中出现消费者无法支持的非均匀 Work 时明确未完成，不能把分支两侧都按全域执行。返回分区时检查同 key 域一致和不同独立 actor 域不因细分重叠；域互斥检查限定在同一并行分区作用域，不将不同顺序 pipeline 复用线程误判为非法。错误不返回空 tuple 进入普通 CTA 后备路径。这是本次修复所需的窄边界，不要求重写嵌套 actor 模型。

## 4. v0.2 的两项澄清已在 v0.3 关闭

第一项是片段根之外的执行上下文。`semantic_region_precedes` 允许共同祖先为 loop，证明的是该结构中的顺序；它并不执行祖先循环或条件。现有 `walk(fragment)` 也只遍历片段内部。v0.3 已明确：祖先执行上下文必须已经兑现或证明可省略，未兑现的时间循环/非线程条件明确不支持；片段内部的循环和分支继续递归解释。因此共享线性视图不会凭一个 preorder 或 precedes 结果把祖先上下文丢掉。

第二项是“有关状态操作”的判定来源。`FiniteScalarState` 已有 `buffer_ids`、`definition_ids` 和 `by_operation`，包含控制/地址/数量依赖闭包。v0.3 将已建立的 state 显式传给共享 helper，helper 只读这些关系来选择操作，不调用 apply。同一个相关性规则被同步和 census 使用，避免两处再次分别发明筛选规则。未支持的有关条件写、时间循环内写或顺序不明的写必须返回未完成；不能仅过滤掉它们后继续使用旧值。

以上两项是共享视图的适用边界澄清，已不构成阻断，也没有要求增加新的通用解释器或更大的实验范围。

## 5. R2 的分步边界与 R1 验收

R2a 只消除已执行但未证明的 bundled-arrival/managed-copy 请求被当作实际协议的错误接受；不删除逻辑 Work，不一刀切拒绝未执行分支，也不禁止独立显式 arrive 或普通 copy。R2b 在来源验证成立后才恢复有事实支持的实际协议；Stage A 未通过时 R1/R2a 可以独立验收，但不能声称新增传输支持已恢复。这套分步口径一致。

R2a 必须覆盖有限同步与既有 periodic/static 等实际成本入口，不能只让一个同步 builder 返回未完成而另一个入口继续按请求完成建模。该接线问题由同步专项审阅继续核对；本页 R1 PASS 不豁免它，也不把 R2b 的来源验证条件视为已经通过。

R1 的最小验收按方案执行即可：AV-1 原始真实 TIR 在同步和 census 均得到 2；递增写和三片段不重复更新；多个 actor 状态更新但 generic Work 唯一计数；AV-2 不产生重叠独立 actor；未支持的上下文明确拒绝；跨片段 pending/issue、单片段嵌套路径和四代表例按计划合并验证。不能把 AV-1 改成统一拒绝来代替修复，也不需要为设计审阅重跑既有测试。

最终裁决：**R1 DESIGN PASS**。按 v0.3 已明确的范围实施后，提交具体 diff、针对性测试及状态/Work 证据进行代码复审。

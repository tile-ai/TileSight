# 第 1 步访问与工作量设计独立审阅

日期：2026-09-10。审阅者：独立 session `review_gqa_stage1_design`。

审阅对象：[第 1 步设计](../gqa-pipeline-stage1-access-plan-cn.md) 与
[总计划](../gqa-dense-ws-pipeline-plan-cn.md)。本次只读实现和现有证据，不修改产品代码、不计时。

## 结论

**DESIGN PASS（v0.2 复审）：三项接口约束均已补充，可以进入第 1 步实施。**

首轮结论为 DESIGN CHANGES REQUESTED；下文保留当时的问题、依据与最小修订要求，
不表示 v0.2 仍有阻断项。复审完整阅读了 v0.2 计划，确认：

| 首轮要求 | v0.2 处理 | 结论 |
|---|---|---|
| 共同基址的动态坐标 | 明确同 CTA 范围，仅消去 block/输入参数及纯定义；thread/时间轴/可变状态默认 unknown | 已关闭 |
| 区域覆盖约束 frontier | RAW/WAR/WAW、未知顺序和 frontier 统一查询；只有完全覆盖才淘汰，增加不相交/部分覆盖反例 | 已关闭 |
| header 来源、频率、定价分离 | 限定 For identity，分离直接使用与定义依赖；外层计数、本层不重复；输入值不豁免 load；点名 source_work 检查 | 已关闭 |

以上为设计验收，不代替实现审计。实现须展示这些查询在实际 projector、validator 和 workload
端被消费，并通过计划列明的测试；没有要求增加全仓扫描或新的 schema。

这不是要求重新设计 semantic schema 或添加 kernel 分类。`AccessUseIndex` 作为统一查询，
复用现有定义引用和事实身份，是可实施的；变量求值不应重写，同步和周期解释仍留到后续步骤。
三个修订点分别防止错误消去坐标、丢失真实依赖、以及把“位置解释正确”误当成“成本计数正确”。

## 已核实的依据

- `stage1-facts/bundle.json` 的 `loop:0019` 已绑定为 0 轮，`trip_count_expr_id=null`；
  三个访问 `access:0072/0073/0074` 仍保留相同的 For occurrence。
- `semantic_extractor.visit_for_` 在访问循环体前，以 For occurrence 提取 minimum 和 extent；
  当前版本确实允许恢复这组 header 使用位置，不需要按 `nu`/`eff` 名字查找。
- `source_value_analysis` 将 loop 的表达式替换为具体计数，因此绑定后不能仅依赖
  `trip_count_expr_id` 查来源。
- `phase_projector`、`dependency_projector` 和 validator 当前分别按 operation.access_ids
  建 access→region 表；这三处必须统一迁移，否则 action 声明正确但验证或依赖仍漏项。
- 依赖 projector 的 writer frontier 当前按整个 buffer 判断覆盖，不比较写入区域。
- `SemanticValueIndex` 已区分 value dependency traversal 与 owned compute traversal，
  新查询应沿用这个区别，而不是把表达式依赖传递当作新的执行所有权。

## 必须补充 1：共同基址的坐标合同

“符号系数相同”只是代数前提，不能单独证明两个动态访问不相交。

例如不同 actor 都使用同一个 thread-axis fact：`A[tid]` 和 `A[tid-128]`，
两个 actor 的 tid 取值不同。直接把同名或同 ID 的 tid 消去，会得到错误关系。
不同循环实例中的 `A[k]` 和 `A[k+1]` 也不能未经对齐就消去 k。

最小规则应明确：

1. 常量区间可以直接比较；共同符号消去仅限被证明处于相同动态坐标的变量。
2. 同一 CTA 的 block 坐标、相同显式输入参数、由它们和常量组成的纯定义，
   可作为线程不变的共同基址；这已足够解释本例 O 的 `block_base` 与 `block_base+64`。
3. thread axis、循环轴、可变 scalar state 默认不进入跨 actor 的共同符号消去；
   有显式坐标关系或独立区间证明时再处理，否则 unknown。
4. 访问关系查询应在现有参数或证据中声明“同 CTA / 是否同 iteration”的比较范围，
   无须新增大 schema。该范围必须同时被 projector 和 validator 使用。

验收增加两个小反例：不同 actor 的同一 thread-axis ID，以及不同 loop 实例的同一符号；
都不得仅因系数相同输出 disjoint。当前固定 Os/O 切片应能证明 disjoint。

## 必须补充 2：区域查询也要约束依赖 frontier

不能只在产生 hazard 时过滤 disjoint。现有 frontier 会把后续任意同-buffer 写看作覆盖：

```text
W0: 写 A[0:64]
W1: 写 A[64:128]
R : 读 A[0:64]
```

W1 不覆盖 W0。若先用旧 frontier 移除 W0，最后再过滤 W1→R 的不相交关系，
就会把唯一真实依赖 W0→R 丢掉。部分覆盖同样不能按全 buffer 删除依赖。

最小修正：

- RAW/WAR/WAW 候选以及 unresolved hazard 均使用同一 access relation；
- 后续写只有在证明完全覆盖所需的早期访问区域时才可遮蔽早期 writer/reader；
- 本阶段可仅支持同一区域的覆盖证明。不能证明覆盖时保留已有候选依赖，
  不要求实现区域减法或完整别名求解；
- validator 使用相同的关系和覆盖前提，不能继续把仅 buffer ID 相同视为充分依据。

验收增加上述三步例子及“后续写只覆盖一半”的例子；真实共享 K/V 依赖继续存在。

## 必须补充 3：header 来源、执行频率和免费策略分别定义

同意给九个访问补 loop/header 来源，但需明确三件不同的事：

**来源恢复。** typed expression root 可用时优先使用；绑定后只在当前 extractor/checkpoint
已保证的 For occurrence 内恢复直接 header 访问。不能使用 source_ref 前缀、显示名，
也不能把定义引用递归遇到的较早 load 改成当前 header 的执行 owner。
如果一个 occurrence 对应多个可能 executable owner，保留多位置/未解析，而非先到先得。
建议补绑定前后查询结果一致的测试；未来 extractor 行为变化作为非阻断扩展项。

**执行频率。** header 属于该 loop 的入口，不乘该 loop 自身次数；如果处于外层 loop 中，
仍按外层实际执行次数计算。0 轮 body 不代表 header 从未求值。
第 1 步应交付可查询的 role 和正确工作量 disposition，后续 finite-region 再消费该 role；
在这之前不得把当前不完整图的时间当成完整 kernel latency。

**成本归属。**“已得到具体计数”不等于“所有相关 load 免费”。由参数/纯定义推导的
metadata 可明确采用不单独计价的模型策略；读取输入 tensor 得到计数，即便用户已提供其值，
也不会因此自动抹除实际访存工作。local scalar-state 辅助操作是否不计价应作为公开模型假设，
而不是通过 `scope` 或 `loop_bound` 名称隐式忽略一切 scalar load。

接线清单需要点名一个工作量端消费检查（现有 source work / workload projection 中的对应入口），
证明该 disposition 不只存在于报告或 actor 查询中。无需在本阶段建立新的 scalar 成本模型。

## 非阻断建议与明确不做的事

- `AccessUse` 中 owner_fact_id 建议定义为“使用者事实”；真正 executable owner 必须保持
  与 action 守恒分开。通过定义引用看到同一个 load 可以有多个使用者，但不能重复计费。
- 不同 buffer ID 沿用现有独立存储合同可以接受；复杂外部别名、符号区域精确差集、
  任意循环坐标求解、所有未来 TileLang 写法不作为本轮阻断项。
- source schema 不必增加新的闭集角色类型；小型 frozen query result 与既有 facts 已足够。
- 不要求本阶段图计数完全不变，不要求 GQA complete；同步与周期缺口应继续明确报告。
- 不重跑全仓；定向 access/region 测试，加现有五例冻结回归及本例事实检查即可。

## 修订后通过条件

上述三项已加入第 1 步设计 v0.2，实施与小型测试清单已明确，可进入实现。
本次没有发现需要推翻 AccessUseIndex、重新进行变量求值或引入 kernel-family 策略的理由。

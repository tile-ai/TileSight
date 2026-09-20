# 上下文循环 Stage B 独立审阅

> 后续设计变更：全 CTA 建图和求最大时间已撤销，见[代表 CTA 方案](max-compute-cta-20260920-cn.md)。本篇 B1 审阅结论保留；不作为新接线方案的代码审阅结论。

日期：2026-09-20。对象：[Stage B 接线方案](contextual-loop-stage-b-integration-20260920-cn.md)及当前 B1 实现。

**B1 DESIGN PASS / CODE PASS。** 批准范围仅为同一次执行 walk 的覆盖证据、中心合同、phase 覆盖及数据依赖 disposition 消费。B2/B3 的成本接线、正式入口路由、全 CTA 最大完整时间仍 pending；不能把本结论说成 Stage B 或 persistent 正式 latency 已完成。

## 设计与代码结论

已只读审阅 `contracts/source/iteration.py`、`contracts/source/synchronization.py`、`model/graph/synchronization.py`、`model/graph/pipeline.py`、`model/graph/pipeline_data.py` 及新增测试。未改产品或测试，未重跑全仓、GPU 或 CUPTI。

- `entered_regions` 和 `InactiveRegionVisit` 来自发出动作的同一次 walk。缺动作的操作必须从未进入，且自身或祖先有明确、完整参与域的 skip，才可标记 `contextual_inactive`。已进入的 region 会在所有静态 inactive fallback 之前被拒绝；另一轮的 skip 不能掩盖它。兜底 disposition 字符串不作为证明。
- 零次 body、未选分支、break 当前迭代的顺序后缀及未来迭代分别留证。专用退出信号在目标 loop 捕获，外层后缀继续；部分线程 skip 不被提升为整个 actor 的不活跃证据。
- 消费前检查完整有限执行、actor/CTA/状态和控制范围。旧固定路径不新增空 payload 字段，继续沿用既有覆盖规则；没有为缺失操作补造实例或更改同步、访问依赖。
- 审阅发现并关闭一项必要来源缺口：`complete_source_phase_instances` 直接消费旧 sync/projection 时原未自行核验来源。现已检查 source semantic、bound schedule、projection 与 synchronization digest。我独立将零次循环的源表达式改为一次并复用旧证据，确认在 coverage 边界被 `phase coverage source/projection identity mismatch` 拒绝；不需要重放解释器或新增防篡改框架。

当前无未关闭的 B1 实质代码问题。

## 验证范围

独立运行以下六个定向文件：

```text
tests/test_contextual_phase_coverage.py
tests/test_contextual_loop_execution.py
tests/test_source_synchronization.py
tests/test_source_pipeline.py
tests/test_source_pipeline_contracts.py
tests/test_source_finite_state.py
```

结果 **68 passed、3 skipped（7.51 秒）**。三个 skip 来自本地缺少固定官方源码依赖，不计为通过。新增十项测试覆盖上下文分支、跨轮 skip 不掩盖真实动作缺失、部分参与域、错误控制范围/CTA、旧来源、零次、嵌套退出与外层继续、数据 disposition、旧 payload 和预算截断。

主代理的冻结真实 TIR 探针报告：CTA 0/124 同步、覆盖和数据证明均 complete；原事件投影分别 2775/1398 个实例，加入既有入口操作后的投影分别 2783/1406 个实例。后者不是 coverage record 数或逻辑 Work 次数。CTA 124 的 producer 收尾 `v_smem_1` else 分支在实际状态下从未选中，由明确未选证据闭合；CTA 0 对应 phase 仍保留真实事件。探针禁编译/设备调用并核对原 TIR 摘要。

上述两 CTA 首次探针先于最后的 coverage 入口摘要校验；最后变更只加身份拒绝，不改执行语义。远端曾因新测试先于该校验同步而出现 1 failed / 83 passed，属于版本未对齐，不作为最终验收结果；最终对齐版本的结果见下文。不掩盖该次失败，也不把定向通过说成全仓通过。

## B2/B3 保留事项

B1 不批准复用任何尚未证明一致的单次 Timing。后续只检查影响数量、参与域及成本的 Work 根，不扫描矩阵/pointwise 全部计算值；用现有 `SemanticValueIndex.value_dependencies` / resolver 追值定义和状态 writer。现有 `cta_execution._Dependencies.get` 不能直接被当作完整证明，因为它未显式跟随 `definition_id` 的定义根。必要时复用 `finite_state_queries` 按实际 action 的 before-state 精确比较，不能拿同一份静态投影自比。

跨 CTA footprint 必须覆盖完整 launch；现有静态证明成立则直接复用，否则才考虑同一次执行的实际 action/状态路径，并保持原冲突判据。仍保留单驻留、单波、非 cluster 的 max 完整 CTA 组合边界。纯 model 输入 `source.observed_inputs=None` 时当前成本路径不会构造 memory occurrences，不为假设中的 digest 差异预先扩大设计；实际成本与报告接线问题由 B2/B3 的真实探针裁决。

## 最终归档复核

只读核对仓库同级 `contextual-loop-validation-20260920/` 的最终材料，未重跑：`contextual-b1-final-targeted.xml` 为 **85 tests、0 failures、0 errors、0 skipped，8.954 秒**；`contextual-b1-examples-comparison.json` 中四例均 exit 0、complete 且与冻结数值精确相等。`contextual-b1-cost124-20260920/summary.json` 确认最终版本 CTA 124 同步及数据 complete，213 条覆盖记录、1406 个完成覆盖后实例；其官方有限 source-order 候选为 **45.09420494635529 μs**，仅是单 CTA 探针，不是正式 kernel latency。

`contextual-b2-static-independence-20260920/summary.json` 确认现有静态独立性证明已经覆盖完整 **132 CTA** 并 complete：1056 个投影点、1024 个唯一矩形，两项输出访问各 512 次投影，额外矩形对检查 0。因此当前输入无需新增实际 footprint 路径；只有现有证明不能成立的其他输入才按原计划考虑该增量。该结果不等于完成全 CTA 执行/成本枚举。

上述证据与 [B1 验证记录](../validation/contextual-loop-stage-b1-20260920-cn.md)及 Stage B 计划的最终措辞一致。**维持 B1 CODE PASS；B2/B3/C 仍 pending。**

## B2/B3 设计与首轮代码审阅

独立 reviewer 对 Stage B 的 B2/B3 部分及[单次成本绑定补充方案](contextual-loop-stage-b2-cost-binding-20260920-cn.md)给出合并 DESIGN PASS。代码首轮独立定向复跑 55 passed，不等于最终验收。

后端的类型分流、非时间量优先检查、本次分析内成本复用、逐 CTA 独立有限 DAG、完整 CTA 最大值、加权平均及只用于报告的阈值符合方案。新增测试补齐了真实成本输入摘要的九类变化，以及时间数量动态但后续访问形状不完整时不得提前放行的反例。

审阅发现两项必须修正：

1. 传入的执行计划除了 semantic/graph 身份，还须与当前 quantity context 摘要一致，不能串用不同参数解析证明。
2. Work 证明须覆盖 `complete_source_phase_instances` 补入的 source-entry 初始化，不只看原始动作投影。无对应动作前状态的入口操作仅接受结构上固定的单次 Work；动态数量明确拒绝，不新增另一套状态解释器。

这些修正先在本地实施和验证，不覆盖正在运行的远端冻结批次。完整批次、后置检查的最终源码差异和补充验证须分别记录；未完成前不宣称 B2/B3 CODE PASS。

Stage C 的测试迁移方案已独立 DESIGN PASS，但必须等待 B2/B3 正式入口及最终 CODE PASS 后实施。

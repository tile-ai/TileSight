# vNext Phase 0 Order Policy 迁移审计

审计日期：2026-08-27

状态：`inventory-complete`。实际类型迁移在 Phase 2 完成。

## 分类规则

- compiler/lowering/generated CUDA/binary 能证明唯一顺序：`CompiledScheduleConstraints(fixed)`；
- compiler 只给出合法约束集合：`CompiledScheduleConstraints(best_effort)`；
- CUPTI/Nsight 等运行 trace：`RealizedExecutionTrace(realized)`；
- TileSight best/worst：model evidence，不能进入以上两类；
- 来源未知：拒绝迁移为 realized，保留 unknown diagnostic。

`CompiledScheduleConstraints` 是 resolver 的输入，引用 candidate action、semantic dependency/control、physical
group 和 action→thread-group assignment；它不允许引用 resolved phase/actor/dependency。runtime trace 则必须在
resolved graph 之后引用 phase ID。该方向由全局 reference validator 强制执行，即使 resolved graph 尚不存在也不会
跳过 compiled constraint 检查。

## 代码使用点

| 位置 | 当前含义 | vNext 处理 |
|---|---|---|
| `models.py:RealizedScheduleFacts` | 名称称 realized，docstring 实为 compiled implementation recovery | Phase 2 替换为 `CompiledScheduleConstraints` |
| `models.py:AnalysisPlanBundle.realized_schedule` | 持有上述 compiled facts | Phase 2 改为 `compiled_constraints`；未来另加 `realized_trace` |
| `plan_validation.py` 对 `realized_schedule` 的验证 | 只转发 diagnostic | Phase 2 按 compiled/trace 分别验证 provenance |
| `models.py:EstimateRecord.order_policy` | public result 支持 model best/worst、fixed、realized | 保留；realized 只有 runtime trace 才能产生 |
| `cli_render.py` 的 realized fallback | 渲染已有 public estimate | 保留，不产生 evidence |
| `vnext_schema.py:RealizedExecutionTrace` | 新冻结契约 | 已强制 `FactSource.kind == runtime_trace` |

当前源码没有构造 `RealizedScheduleFacts` 的生产调用点，因此不存在需要猜测来源的 artifact migration。定义和
bundle 字段仍必须在 Phase 2 迁移，不能因“当前为空”继续保留误导性名称。

## 文档使用点

`architecture-workflow-cn.md` 和 `cli-user-guide-cn.md` 描述当前已发布实现，在 Phase 1–3 期间保持不变；实现
审计通过后再合入 vNext。vNext 提案和本审计已经明确 compiled 与 runtime trace 的区别。

## Gate

- [x] 搜索源码、测试与当前文档中的 `RealizedScheduleFacts`、`realized_schedule` 和 `"realized"`；
- [x] 每个使用点完成来源分类；
- [x] 新 schema 不允许 generated CUDA/lowering 创建 realized trace；
- [x] model best/worst 不写入 compiled/realized facts；
- [x] Phase 2 迁移目标和保留项明确。

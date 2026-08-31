# 维护者资料

这里保存不属于公共接口、但维护发布产物时需要的资料。

- [Tracked artifact provenance 与保留策略](artifact-provenance-cn.md)：说明提交到 `artifacts/` 的
  JSON 由谁生成、被谁消费，以及哪些只是历史快照。
- [Maintainability Catalog Stage A 实施报告](maintainability-catalog-stage-a-implementation-report-cn.md)：
  记录 catalog 人工基线、完整性 gate、独立审计收敛过程和 H200 验证证据。
- [Stage B Entry Checklist](stage-b-entry-checklist-cn.md)：Stage B 自动 inventory 开工前的基线、边界、
  分阶段 gate 和禁止项清单；详细设计见
  [Stage B 自动 Inventory 实施方案](../maintainability-catalog-stage-b-inventory-plan-cn.md)。
- [Stage B B0 实施报告](maintainability-catalog-stage-b-b0-implementation-report-cn.md)：记录
  inventory contracts、strict codec、三态条件求值器、非回归 gate 与独立审计结论。
- [Stage B B1 实施报告](maintainability-catalog-stage-b-b1-implementation-report-cn.md)：记录
  live registry inspection、四类强事实 scanner、失败状态加固、catalog 变更与三轮独立审计收敛过程。
- [Stage B Open Questions 与 Gate 预算](stage-b-open-questions-and-gate-budget-cn.md)：记录 B2 bounded
  static-analysis 精度边界、接受风险，以及 B6 前必须完成的重复扫描去重方案。
- [Stage B B3/B4 验证报告](maintainability-catalog-stage-b-b3-b4-validation-report-cn.md)：记录
  中央 authority、compatibility manifest、generated docs 与独立审计收敛过程。
- [Stage B B5 Gate 报告](maintainability-catalog-stage-b-b5-gate-report-cn.md)：记录
  真实源码扫描去重、preliminary full-suite 证据与正式发布 gate 的剩余边界。
- [Stage B B6 Gate 去重与执行合同](stage-b-b6-gate-dedup-audit-cn.md)：冻结 B6 的两个 H200
  案例、单入口执行方式、禁止重复的 B5 gate、环境身份与产物要求。
- [Stage B B6 H200 非回归报告](maintainability-catalog-stage-b-b6-implementation-report-cn.md)：记录
  GEMM 与 persistent Attention 两次 fresh-compile Phase 1–3 gate 的环境、结构结果和证据边界。

公共接口和扩展约束仍以[用户指南](../cli-user-guide-cn.md)与[架构说明](../architecture-workflow-cn.md)为准。

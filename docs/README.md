# 文档导航

这里将“当前使用说明”与“历史研究记录”严格分开。第一次使用项目时，只需要阅读前三篇当前文档；
验证数据、维护资料和历史方案不会定义公共接口。

如果文档与实现冲突，权威顺序为：代码与版本化 JSON schema、当前文档、验证记录、归档材料。

## 从这里开始

1. [用户指南](cli-user-guide-cn.md)：安装后的 CLI/Python API、kernel factory 约定、参数、输出、
   退出码和排障方法。
2. [架构与工作流程](architecture-workflow-cn.md)：从 TileLang `PrimFunc` 到 primitive graph、cost
   evidence、TileSight DAG 调度和最终报告的完整数据流，以及每个组件的职责和扩展边界。
3. [校准指南](calibration-guide-cn.md)：如何设计和维护 workload-level microbenchmark、区分
   latency/service、生成 calibration pack，并保证数据可迁移和可审计。

## 验证记录

[validation/](validation/) 保存特定 GPU、频率、kernel 和 shape 下的数值验证。它们用于复核模型，
不定义 API，也不能脱离各自声明的实验条件解释。

## 维护资料

[internal/](internal/) 保存面向维护者的产物来源和保留策略。普通用户不需要阅读。

[H200 性能分析工具交付计划](performance-analysis-delivery-plan-cn.md) 围绕六类性能问题重新组织
Phase 3–9，冻结 phase-cost 核心链路、H200 cache/traffic 模型以及 kernel 级 NCU 比例关联方案。

[H200 NCU 与运行时 kernel 计时工作任务书](runtime-ncu-work-order-cn.md) 是可直接派工的 runtime
入口：外部团队负责生成规范化 `KernelLatencyObservation`，静态项目只消费该对象做全局比例校准。
旧的 [NCU 运行期证据接入计划](runtime-ncu-integration-plan-cn.md) 已标记为 superseded，仅保留研究过程。

[TileOps 算子扫描问题台账](operator-scan-issue-register-cn.md) 保存扫描期间尚未形成稳定公共抽象的
问题、证据和候选方向。台账中的候选方案不定义当前 API，必须在跨算子扫描结束后统一评审。

[TileOps readiness-partial 系统修复方案](readiness-partial-remediation-plan-cn.md)记录全仓 138 个
readiness 缺口的分层修复路线；其中 W0/W1 的 access audit、Work facet 与 consumer requirement 已完成。
实现边界、主动撤回的旧 latency 和 191-class H200 gate 见
[W0/W1 实施报告](internal/work-facet-w0-w1-implementation-report-cn.md)。

[架构 vNext：完整 Fact IR 与 Region Graph 重构提案](architecture-vnext-fact-region-redesign-cn.md)
记录下一轮大修的设计、迁移和验收 gate。该提案已经通过两轮设计审计，当前状态为
`Phase 0–3 implemented / Phase 4 next`。Fact IR、PhysicalExecutionOverlay 与 ResolvedScheduleGraph 已实现，
但 workload cost、TileSight backend 和公共入口尚未完成 vNext 迁移，因此还不能整体替换当前架构说明。
审计的逐项论证与防护要求见
[vNext 架构审计意见（两轮汇总）](architecture-vnext-audit-response-cn.md)。

[Maintainability Catalog 设计](maintainability-catalog-design-cn.md)的 Stage A/B 已完成；固定 TileLang
compatibility manifest、自动 inventory、generated surface/rule 文档和 H200 非回归证据见
[Stage B 实施方案与状态](maintainability-catalog-stage-b-inventory-plan-cn.md)及[维护资料](internal/README.md)。

[Semantic Fact IR 到 TileSight DAG 的薄 Lowering 计划](semantic-to-tilesight-dag-lowering-plan-cn.md)定义下一轮
workload/backend 工作：以 semantic facts 为权威输入，分别完成 semantic interpretation 与 structural derivation，
直接生成 TileSight `KernelIR/RegionIR`，并在五类 anchor 与全 TileOps census 上验证。当前 production thin DAG
路径已经贯通；191-class H200 concrete 扫描中 172 个 kernel 进入 adapter，137 个完整产出 latency；
原有 59 个 `cost_incomplete` request 已全部由 workload calibration 闭合，当前不存在
`DAG_COST_CALIBRATION_MISSING`。详见 [Thin DAG Stage P/C 实施报告](internal/thin-dag-stage-pc-implementation-report-cn.md)、
[H200 calibration 闭环报告](internal/h200-work-calibration-closure-cn.md)和
[机器可读闭环汇总](manifests/tileops-calibration-closure-summary.json)。五个固定 anchor 的真实 factory、
specialization、H200 PrimFunc digest 与唯一预期状态见
[DAG lowering anchor manifest](manifests/dag-lowering-anchor-manifest-v1.json)。

## 历史归档

[archive/](archive/) 保存已经完成使命、但仍有研究或审计价值的材料，包括阶段审计、早期设计和
问题定位记录。归档文档只用于追溯决策，不代表当前实现；纯 checklist、临时计划和重复交付摘要已从
工作树删除，需要时可从 Git 历史恢复。

## 相关目录

- [实验与复现入口](../experiments/README.md)
- [`calibration_packs/`](../calibration_packs/)：可分发、版本化的校准数据
- [`artifacts/`](../artifacts/)：被 gate 或审计消费的最小验证证据

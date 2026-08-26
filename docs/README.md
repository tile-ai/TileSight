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

## 历史归档

[archive/](archive/) 保存已经完成使命、但仍有研究或审计价值的材料，包括阶段审计、早期设计和
问题定位记录。归档文档只用于追溯决策，不代表当前实现；纯 checklist、临时计划和重复交付摘要已从
工作树删除，需要时可从 Git 历史恢复。

## 相关目录

- [实验与复现入口](../experiments/README.md)
- [`calibration_packs/`](../calibration_packs/)：可分发、版本化的校准数据
- [`artifacts/`](../artifacts/)：被 gate 或审计消费的最小验证证据

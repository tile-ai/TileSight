# 历史归档

本目录只用来了解设计是怎样演变的，不定义当前接口、支持范围或开发顺序。旧文档中的文件路径、数字和
待办事项可能已经失效；当前事实请从[文档导航](../README.md)开始阅读。

## 设计演变

本次正式重构的[旧指南存档](pre-refactor-20260911/README.md)、[文档处置清单](document-disposition.md)和[原路径保留的专题索引](legacy-documents.md)单独列出。最初仅研究的重构原型已删除，必要时从Git提交30fd232的docs/archive/refactor-study-20260910恢复；正式实施证据仍在docs/refactor-20260911。

- [早期的整体设计](design-history/graph-first-adapter-design-v0.4-cn.md)
- [完整程序树与执行区域设计](design-history/architecture-vnext-fact-region-redesign-cn.md)
- [TileLang 版本兼容信息的集中管理设计](design-history/maintainability-catalog-design-cn.md)
- [从 TileLang 语义到 TileSight 依赖图的设计](design-history/semantic-to-tilesight-dag-lowering-plan-cn.md)
- [TileOps 延迟覆盖设计](design-history/tileops-latency-coverage-closure-design-cn.md)
- [TileOps 全仓问题的系统修复设计](design-history/tileops-scan-systematic-remediation-plan-cn.md)
- [性能分析交付设计](design-history/performance-analysis-delivery-plan-cn.md)

## 审计

- [Phase 0–4 实现审计](audits/phase0-4-implementation-audit-cn.md)
- [Phase 5 实现审计](audits/phase5-implementation-audit-cn.md)
- [Phase 6 实现审计](audits/phase6-implementation-audit-cn.md)
- [完整程序树设计审计](audits/architecture-vnext-audit-response-cn.md)

## 研究记录

- [TileSight 新接口的输入研究](research/tilesight-new-api-input-audit-cn.md)
- [TileSight GEMM 估计误差研究](research/tilesight-gemm-inference-gap-cn.md)
- [CUTLASS 与 TileLang GEMM 对照](research/cutlass-tilelang-gemm-control-cn.md)
- [依赖图定标的早期计划](research/dag-microbenchmark-plan-cn.md)

更早曾移出工作树的阶段记录仍可从Git历史恢复；七份旧指南仍另存原文。后续清理已移除顶层artifacts、退役实验和一次性迁移脚本，见[清理记录](../internal/repository-cleanup-20260911-cn.md)。历史文档引用这些旧路径时，以对应提交为准。

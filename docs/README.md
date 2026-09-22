# 文档导航

本仓库维护与代码版本对应的安装、使用、数据格式和开发说明。原理与对外技术报告集中在[公开文档仓库](https://github.com/superAngGao/tilelang4tilesight-doc)，不在两个仓库各维护一份正文。

## 使用

1. [项目首页](../README.md)：三种分析方式、安装及最小示例。
2. [模型用户指南](cli-user-guide-cn.md)：Python/CLI 参数、输入值、输出、状态和退出码。
3. [四个代表性示例](../examples/README.md)：WS GEMM、WS GQA、Sum、GELU。
4. [NCU 与联合分析](../runtime/README.md)：独立安装、采集、导入、报告和观测反馈。
5. [报告导出](reporting.md)：模型 JSON 转 HTML/CSV 和模型排程文件。
6. [当前支持边界](support-status-cn.md)：适用范围、限制和验证口径。

## 开发和测试

- [架构与目录](architecture.md)：模块职责、调用链和依赖方向。
- [数据格式](data-contracts.md)：中心类型、身份、序列化和校验。
- [语义映射扩展](semantic-mapping.md)：操作识别、上下文及处理规则。
- [团队开发](development.md)：改动边界、针对性测试和协作。
- [固定 TileOps 测例](../tools/tileops_cases/README.md)：中心表、源码版本及模型/NCU/CUPTI 批次。
- [其他工具与旧批次复现](tools.md)：显式测例套件与旧桥接的区别。
- [后续工作](roadmap-cn.md)：当前未完成事项。

## 技术路线与交付说明

以下正文在公开仓库维护；实现仓库只保留导航：

- [模型、运行时与联合分析](https://github.com/superAngGao/tilelang4tilesight-doc/blob/main/技术路线/model-runtime-solution-cn.md)
- [TileSight 流水接口](https://github.com/superAngGao/tilelang4tilesight-doc/blob/main/技术路线/tilesight-ir-and-pipeline-guide-cn.md)
- [TileSight 缓存接口](https://github.com/superAngGao/tilelang4tilesight-doc/blob/main/技术路线/tilesight-cache-guide-cn.md)
- 协议对照索引和六类问题定义：见[公开仓库导航](https://github.com/superAngGao/tilelang4tilesight-doc)。

## 验证与历史记录

验证按记录中的版本、测例及条件解释，不以累计成功数代替当前全仓精度：

- [2026-09-22 集成验证](validation/parallel-ir-coverage-progress-20260922-cn.md)：四例双路径、测试来源及剩余接线；固定 54 专项与 273 全仓分别统计。
- [IR 路径选择设计](plans/ir-analysis-fallback-design-20260922-cn.md)：middle/high/auto、身份、报告与联合分析边界。

- [源层依赖与控制验证](validation/source-dependency-control-closure-20260916-cn.md)及[主会话复核](validation/source-dependency-control-main-review-20260916-cn.md)。
- [显式测例模型验证](validation/tileops-explicit-cases-20260915-cn.md)与[NCU/CUPTI 工具验证](validation/tileops-runtime-tools-gate-20260915-cn.md)。
- [代表性联合分析](validation/runtime-representatives-20260914-cn.md)：按当时身份解释，不当作新输入的精度结论。

`design/`、`validation/`、`manifests/` 和 `refactor-20260911/` 中的计划与证据保留其历史日期。它们不是当前使用入口，也不应由旧计划推断尚未实施。

文档维护原则：公开仓库保留使用/开发说明、有效设计及必要的可复现验证摘要；内部验收稿、会议及会话记录、机器绝对路径清单、大批原始日志和临时产物不作为新增使用文档。客户交付报告单独编制，以版本、附件编号引用证据。既有历史材料将先核对引用和恢复需要，再单独整理，不在更新 README 时批量删除。

旧 CUPTI v1 预留协议见[兼容说明](runtime.md)，不等于已实现的顶层 NCU 组件。历史实现清理与恢复基线见[清理记录](design/history-cleanup-plan-20260914-cn.md)，结构迁移记录见[迁移进度](refactor-20260911/progress.md)。

实现仓库旧[协议报告说明](technical-agreement-report-compliance-cn.md)保留历史用途；对外快速索引在公开文档仓库更新，不沿用旧完成状态。

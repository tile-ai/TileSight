# 文档导航

第一次使用请依次阅读前三项：

1. [项目首页](../README.md)：项目用途、安装方法和最小示例。
2. [命令行与 Python 用户指南](cli-user-guide-cn.md)：全部公开参数、返回字段、退出码和排错方法。
3. [当前支持范围](support-status-cn.md)：已经跑通多少 TileOps kernel，剩余问题是什么。

了解实现和维护方法：

- [架构说明](architecture-workflow-cn.md)：程序怎样从 TileLang TIR 取得事实、建立依赖图、计算阶段耗时，
  再调用 TileSight。
- [H200 定标指南](calibration-guide-cn.md)：应该测哪些小工作负载，怎样生成和校验定标数据。
- [报告与技术开发协议的对应说明](technical-agreement-report-compliance-cn.md)：协议中的 Tile 操作、流水、
  硬件层级、缓存和六类问题分别落在报告的哪些字段与表格。
- [Runtime 实测数据交换契约](runtime-observation-contract-cn.md)：Runtime 同事需要采集什么、怎样绑定到模型报告、
  以及完整 kernel 实测如何进入六类性能问题报告。
- [下一步工作](roadmap-cn.md)：只列尚未完成的工作。
- [自动生成的 TileLang 兼容性表](generated/tilelang-surface-matrix-cn.md)：TileLang 操作、解析规则和测试之间
  的对应关系。

验证和维护资料：

- [H200 实验记录](validation/README.md)
- [TileOps 全仓模型/CUPTI 修正计划](tileops-model-cupti-remediation-plan-cn.md)：冻结实验口径、
  探索性误差归因、证据链加固和最终 25% 验收 gate。
- [TileOps 全仓模型/CUPTI 探索性基线](validation/tileops-model-cupti-baseline-20260903-cn.md)：
  逐 kernel 的模型值、CUPTI 分布和问题分组；尚不是最终验收结果。
- [Stage 5 TileOps 全仓缓存分析收口报告](tileops-cache-stage5-final-closure-report-cn.md)
- [维护者资料](internal/README.md)
- [`manifests/`](manifests/)：全仓扫描和覆盖统计的机器可读结果。

[历史归档](archive/README.md)中的旧计划、审计和研究记录只用于追溯，不定义当前程序行为。一次性阶段计划和
重复实施报告已从工作树删除，需要时可从 Git 历史恢复。

# 文档导航

第一次使用请依次阅读前三项：

1. [项目首页](../README.md)：项目用途、安装方法和最小示例。
2. [命令行与 Python 用户指南](cli-user-guide-cn.md)：全部公开参数、返回字段、退出码和排错方法。
3. [当前支持范围](support-status-cn.md)：已经跑通多少 TileOps kernel，剩余问题是什么。

了解实现和维护方法：

- [纯 TIR 接入 TileSight H200](ir-python-tilesight-h200-migration-plan-cn.md)：不读取 CUDA
  编译产物、不使用本项目定标，怎样从 Python/TIR 得到通用 DAG、II 和完整 GEMM/Attention 时间。
- [SourceDAG 完整延迟实现](source-dag-full-latency-migration-plan-cn.md)：怎样把循环边界、普通 grid
  和 persistent CTA 工作分派接到 TileSight 官方 `model_native`，得到可追溯的完整 kernel 时间。
- [SourceDAG 完整延迟实施报告](source-dag-full-latency-implementation-report-cn.md)：正式数据流、
  persistent 保守组合边界、公开接口、TileOps 172-kernel 全仓闭环和 H200 验证结果。
- [TileOps 纯 TIR 全仓覆盖方案](tileops-source-only-latency-coverage-plan-cn.md)：172 个可取得 PrimFunc
  的 kernel 如何逐层关闭语义、工作量、访问、拓扑、TileSight Timing 和完整时间。
- [架构说明](architecture-workflow-cn.md)：程序怎样从 TileLang TIR 取得事实、建立依赖图、计算阶段耗时，
  再调用 TileSight。
- [旧 H200 定标指南](calibration-guide-cn.md)：早期本项目自建 cost 路径的历史维护资料；当前纯 TIR
  入口不消费这些定标数据。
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

# 实验与合同复现

生产模型只消费 TileSight 官方成本接口。本目录不再保存自测成本拟合器、定标包生成器或旧 compiled profile 入口。

- `reproducers/`：当前语义、Work、依赖图合同，以及直接调用上游 TileSight 的 API 对照。部分纯 fixture 被测试复用。
- `drivers/`：保留的完整 kernel CUPTI 对照和当前 source 模型诊断。实测数据不回填为模型成本。
- `harnesses/`：仍有对应 driver 的显式采集命令。
- `analyzers/`：直接使用官方 TileSight 的独立对照，不是用户入口或自动成本路由。

全仓收集、Op → kernel 桥接、source 扫描、CUPTI 批次和汇总使用 [tools](../tools/README.md)。公开演示仅保留 [examples](../examples/README.md) 的 WS GEMM、GQA、Sum 和 GELU。

GPU 操作只能由显式执行的 main 开始。实验记录 kernel、输入、软件版本、设备和频率；原始 trace 与大 JSON 保存在仓库外。
退役文件可从 Git 提交 `5fe53208f260e3da1734a34519745f552832474b` 恢复，见[删除清单](../docs/design/history-cleanup-removal-manifest.json)。

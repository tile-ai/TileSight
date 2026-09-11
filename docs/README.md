# 文档导航

以下文档对应正式重构后的当前代码，以中文说明真实接口和限制。

## 使用

1. [项目首页](../README.md)：用途、安装、最小Python与CLI示例。
2. [用户指南](cli-user-guide-cn.md)：source入口参数、JSON输出、状态和退出码。
3. [支持说明](support-status-cn.md)：模型支持与环境限制，为什么扫描成功不等于完整latency支持。
4. [报告指南](reporting.md)：已有数据生成HTML/CSV，新纯数据入口与旧严格接口的区别。

## 开发与协作

- [架构与流程](architecture.md)：contracts/model/report/runtime/tools职责与依赖方向。
- [数据格式](data-contracts.md)：中心定义、序列化和两层校验。
- [语义映射](semantic-mapping.md)：callee表、上下文、descriptor与handler注册的唯一来源和扩展方式。
- [Runtime预留接口](runtime.md)：请求、结果、not_run占位和实测证据显示；执行器仍待实现。
- [工具指南](tools.md)：测例、扫描、采集和对比实现，以及保留的启动路径。
- [团队开发与迁移](development.md)：改动边界、针对性检查、旧新接口映射与GitLab组织建议。
- [后续工作](roadmap-cn.md)：尚未完成的功能，不以历史数字推断进展。

## 历史与证据

最新功能合并见[实验功能整合记录](refactor-20260911/experimental-integration.md)：CTA驻留接线、纯表达式复用和正式DAG取消缓存抽样。

历史设计、扫描与实验不作为现行用户指南：[历史索引](archive/README.md)。带固定摘要或工具引用的 `manifests/`、`validation/` 仍保留原路径和内容；[旧文档处置清单](archive/document-disposition.md)解释保留与归档安排。

正式迁移证据单独在[执行进度](refactor-20260911/progress.md)，含每阶段独立审阅。它是工程交付记录，不是全仓GPU精度报告。

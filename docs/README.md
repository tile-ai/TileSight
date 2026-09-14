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
- [NCU runtime 与联合分析](../runtime/README.md)：独立安装、实测采集、HTML/CSV 报告及资源和流量回灌。
- [代表性联合验证](validation/runtime-representatives-20260914-cn.md)：GEMM/GQA/Sum 实际采用范围、数值和剩余计数接口限制。
- [旧 CUPTI 预留接口](runtime.md)：v1 请求、结果和 not_run 占位；与已实现的 NCU observation v2 分开。
- [工具指南](tools.md)：测例、扫描、采集和对比实现，以及保留的启动路径。
- [团队开发与迁移](development.md)：改动边界、针对性检查、旧新接口映射与GitLab组织建议。
- [后续工作](roadmap-cn.md)：尚未完成的功能，不以历史数字推断进展。

## 历史与证据

最新功能合并见[实验功能整合记录](refactor-20260911/experimental-integration.md)：CTA驻留接线、纯表达式复用和正式DAG取消缓存抽样。

历史 compiled、自测定标执行器及其专属计划已经退出。恢复基线为 `5fe53208f260e3da1734a34519745f552832474b`，处置边界见[清理计划](design/history-cleanup-plan-20260914-cn.md)。保留的 `manifests/` 和 `validation/` 是当前共享语义或结果合同所需的固定证据，不代表仍在运行历史成本模型。

正式迁移证据单独在[执行进度](refactor-20260911/progress.md)，含每阶段独立审阅。它是工程交付记录，不是全仓GPU精度报告。

# 数值与覆盖验证

这里保存仍然支撑当前结论的实验记录。实验数值只适用于文档注明的 GPU、频率、kernel、输入大小和软件
版本，不能直接推广到其他设备或配置。

- [H200 GEMM 验证](h200-gemm-workload-dag-validation-cn.md)：GEMM 小工作单元的定标、依赖图分析和
  CUPTI 对照。
- [H200 Attention 验证](h200-attention-dual-wg-validation-cn.md)：QK、softmax、PV 之间的依赖和两个
  consumer warpgroup 的调度实验。
- [H200 普通访存与逐元素计算定标](h200-elementwise-global-fragment-calibration-cn.md)。
- [H200 全仓定标覆盖检查](h200-work-calibration-closure-cn.md)：TileOps 中已经识别的工作类型是否都有
  对应的 H200 耗时数据。
- [TileOps 通用依赖图覆盖检查](tileops-thin-dag-coverage-cn.md)：代表性 kernel 和全仓扫描的阶段性结果。
- [TileOps 全仓模型/CUPTI 探索性基线](tileops-model-cupti-baseline-20260903-cn.md)：锁频 H200 上
  130 个旧版单-activity 可比候选的逐项误差与证据索引；正式验收前还需补齐 exact-symbol、resume
  和运行期间 GPU 干扰合同。
- [TileOps/CUPTI Stage 0 正式证据链](tileops-cupti-stage0-evidence-cn.md)：编译产物绑定、
  CUPTI exact-symbol 筛选、GPU 干扰监控、断点续跑与产物完整性门槛。

最新汇总数字见[支持状态](../support-status-cn.md)，调用方法见[用户指南](../cli-user-guide-cn.md)。

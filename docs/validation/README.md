# 数值与覆盖验证

当前模型从 Python/高层 TIR 建图，使用 TileSight 官方 H200 成本数据。数值仅适用于各记录中的设备、频率、kernel、参数和软件版本。

- [Typed copy 有效访问范围](typed-copy-valid-region-20260914-cn.md)：当前目标及 14 个配置的模型重放。
- [无效本地工作排除](unused-local-work-20260913-cn.md)：Lerp 的值复用与工作量处理。
- [全仓大参数扫描](tileops-large-only-final-report-20260910-cn.md)：该固定版本的覆盖与误差，不是后续修改的自动验收。
- [历史执行器清理](history-cleanup-20260914-cn.md)：source 重放、安装/报告兼容与保留测试对照。

自测定标、旧 compiled 模型及其专属实验文档已退出当前工作树，不参与正式分析。历史结论按冻结 Git 提交恢复，不与当前支持清单混列。

最新限制见[支持说明](../support-status-cn.md)，运行方式见[用户指南](../cli-user-guide-cn.md)。

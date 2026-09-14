# 后续工作

职责迁移不意味着下列功能已经实现：

- Runtime同事实现真实采集，按请求/结果合同记录执行身份、原始样本和环境；保持模型预测与测量分离。
- 对新的模型或语义能力按真实缺口设计修改，再做同身份、同计时范围的验证。结构重构本身不修复既有估计误差。
- 已完成CTA驻留、GELU表达式复用与取消缓存抽样的合入；后续按新发现的问题增量验证，不重做已完成的迁移。
- 四个自包含示例已在183的TileLang环境验证模型和报告；真正的GPU执行、CUPTI验证与团队runtime交付仍需单独组织。
- 由仓库owner统一配置GitLab项目、权限、runner及发布流程；这里仅提供[协作建议](development.md)。

代码已发布到GitLab的main。已完成的一次性迁移脚本、原型和运行输出从工作树清理，恢复方式见[仓库清理记录](internal/repository-cleanup-20260911-cn.md)。

旧覆盖数字、固定实验计划及执行记录见[历史索引 (frozen history)](https://aisw.aigcic.com/aisw/infra/kt-tilelang/kt-tilesight/-/blob/5fe53208f260e3da1734a34519745f552832474b/docs/archive/README.md)，不在本页推算当前支持率。

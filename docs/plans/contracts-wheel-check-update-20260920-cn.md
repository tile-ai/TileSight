# wheel 验证脚本的现行合同

状态：已通过独立设计与代码审阅，完整Windows wheel验收通过；不修改报告实现或历史 oracle。结果见 [阶段记录](../validation/contracts-consolidation-progress-20260920-cn.md)。

## 问题与证据

本轮 wheel 已构建并在全新 venv 离线安装。失败在 `tools/refactor/check_wheel.py`
的报告字节快照对比，而非打包/导入。当前 complete 报告相较旧 oracle 多出
`diagnosis_details`、`diagnosis_policy`、`execution_environment`、`memory_summary` 四张表；
输入 payload 摘要相同，view/HTML/部分 CSV 不同。

`tests/test_refactor_report_boundaries.py` 已因正式 Perfetto/诊断改版将监测责任改为
输入不变、确定性、数值来源和导入隔离；wheel 脚本未同步，仍要求旧呈现字节和总 CSV 数51。
先验证冻结基线95d0ab3也有同样差异；不得仅凭候选失败宣称测试过时。

## 修改范围

只改 wheel 验证工具和针对性工具测试，不改产品代码、fixture payload、历史 oracle 或预期模型数值。

1. 保留五份冻结输入及其 payload 摘要对照。
2. 构建目录中的本次源码副本，在独立进程生成参考报告；显式从该副本导入并检查模块路径，
   不使用另一个 editable checkout。保存输入、view、HTML 和每张 CSV 的摘要。
3. 全新 venv 安装 wheel 后，在没有源码导入路径的独立进程生成同样报告；
   必须与第2步逐项相同，包括输出表集合。表数量由参考表集合决定，不硬编码旧51。
4. 保留无 TileLang/TVM/torch/TileSight、无 model 导入、独立安装路径、唯一 distribution、
   元数据/README、旧公开 alias、CLI 成败行为、旧 CUPTI not_run 的原有检查。
5. 这验证的是打包一致性，不替代报告功能测试或重构前后不回退比较。后两者仍分别执行。

不增加通用快照平台，不自动更新历史 oracle。参考生成与安装验证的源码和安装位置必须分别记录，
不得安装侧偷偷回到源码执行。

## 验收

- 独立源码参考与 wheel 输出完全相同；改变参考摘要时比较明确失败。
- Windows 全新 venv 完整验证通过；产物留在仓库外，不提交二进制。
- 已有报告功能/数据隔离测试保持通过；四个正式模型示例数值不变。
- 实施后独立代码审阅。

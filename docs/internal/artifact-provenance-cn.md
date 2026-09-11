# 测试数据与运行输出

当前正式模型使用TileSight内置H200数据，不读取仓库顶层artifacts。顶层artifacts已移出工作树，.gitignore整体忽略该目录，不再逐个开放实验结果提交。

| 数据 | 存放位置 | 用途 |
|---|---|---|
| 功能测试输入与小型预期结果 | tests/fixtures | 运行当前测试，不是保存每次执行日志 |
| 兼容接口仍需安装的定标包 | calibration_packs | 当前wheel仍包含的历史兼容资源；不等于正式source模型的默认成本来源 |
| 固定来源与验证摘要 | docs/manifests、docs/validation | 保留版本、参数、数据摘要及结论 |
| 每次运行生成的报告、日志、trace和大JSON | 仓库外输出目录或被忽略的reports/artifacts | 不提交源码仓库，不作为隐式模型输入 |

本轮移除的结果可从Git提交30fd232恢复；未提交的本地结果备份在C:/Users/AG/新建文件夹/tilesight-cleanup-backup-20260911/artifacts。详见[清理记录](repository-cleanup-20260911-cn.md)。旧manifest中的artifacts路径只是当时的来源记录，不再表示当前checkout附带这些文件。

新增功能测试只提交确实用于执行当前代码的最小输入和明确预期；不要仅为了断言一次旧实验“通过”而永久保存整套输出。正式模型数据、测试输入与实测结果应分开管理。

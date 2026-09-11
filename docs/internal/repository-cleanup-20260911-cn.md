# 仓库清理记录

清理基线：已推送到GitLab main的30fd232。本轮不修改src生产实现、四个用户示例或calibration_packs安装资源，也不改写Git历史。

## 移除内容

| 内容 | 处置与理由 |
|---|---|
| 顶层artifacts | 从工作树移除145个已跟踪文件，以及本机未提交的输出；共271个文件、62,047,707字节。正式模型/报告不读取该目录 |
| 旧结果验收断言 | 删除3个只读取旧结果JSON的测试文件，以及另2个只检查旧结果/归档政策的方法；共9项测试。不删除执行当前解析、模型、报告的功能测试 |
| tools/refactor中的一次性脚本 | 删除migrate_*.py、freeze_worktree.py、archive_legacy_docs.py；迁移已完成，误重跑反而可能覆盖当前实现 |
| docs/archive/refactor-study-20260910 | 删除9个已被正式实现替代的原型文档及结果；正式M0–M6审阅和交付记录保留 |
| experiments/archive | 删除4个明确退役的Table 4/旧GEMM接口/反事实实验；活动扫描、CUPTI工具及合同复现器保留 |

查看旧JSON里已经保存的常量，不能替代对当前代码运行回归。因此没有把上述artifact-only测试和数据重新包装进tests/fixtures。实际功能fixture、公开接口测试、8K四例模型验证以及wheel报告回归保留。

## 防止再次堆积

- .gitignore整体忽略artifacts/和reports/，删除所有artifacts逐文件提交例外；增加.ruff_cache/忽略。
- 当前指南明确区分正式测试fixture、兼容安装资源、历史验证摘要与运行输出。
- 已完成的GELU/CTA合入、183模型验证、GitLab发布从roadmap待办移除；旧阶段文档标为历史记录。
- run_frozen_tests.py仍被compare_gqa_model.py调用，因此两者保留；不为减少文件数而留下悬空工具导入。

## 恢复方式

所有已跟踪文件可从Git提交30fd232按原路径恢复，例如先用git show 30fd232:原路径查看。不需要重建定标或重跑GPU。

本地未提交结果不会进入Git历史，因此整个artifacts目录先移到仓库外：

C:/Users/AG/新建文件夹/tilesight-cleanup-backup-20260911/artifacts

这是本地备份，不是团队的新依赖，不随仓库发布。其他工作副本、远端183目录和Git对象库均未删除。

## 验证

清理前两组相关测试34 passed、12 subtests passed。清理后验证结果：

- 保留的合同、示例、文档及目录边界测试：首轮72 passed、4 skipped、12 subtests passed，另有1项文档链接检查因本记录尚未写入而失败；补齐后单独复核文档测试，6 passed。4项跳过仍受本地依赖限制，不记作通过。
- wheel构建与隔离安装通过；CLI、导入及兼容接口检查通过，5份HTML和51份CSV报告与冻结结果一致。
- wheel SHA-256：`c2ccbee8df5ff7f6b37738ae89c6fdf489ef83a3e3a5af29f1428f2073ec85cb`。本地验证记录：`C:/Users/AG/AppData/Local/Temp/m6-q08hwjw_/result.json`，不作为发布依赖。
- `git diff --check`通过；已删除实验不存在剩余Python导入引用；新的artifacts、reports与Ruff缓存路径均被忽略。

四例、src、calibration_packs及pyproject.toml没有变更，本轮不重复GPU或全仓扫描。此次清理单独提交，不与功能修改混合。

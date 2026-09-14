# 历史路径清理：冻结基线与任务边界

## 冻结对象

- 仓库：`git@aisw.aigcic.com:aisw/infra/kt-tilelang/kt-tilesight.git`
- 基线提交：`5fe53208f260e3da1734a34519745f552832474b`，已经推送 GitLab main。
- 独立 clone：`tilesight-for-tilelang-legacy-cleanup-20260914`。
- 实验分支：`refactor/remove-historical-paths-20260914`。
- 本地冻结标签：`baseline/legacy-cleanup-20260914`，不随 main 移动；未推送。
- 本文建立前新 clone 工作区为空。原开发目录的未提交扫描工具、诊断和 open questions 不属于冻结代码，不能假称已合入；不得修改或删除原目录。

## 用户要求

独立 session 负责：先制定清理计划，由另一个独立 session 审阅通过后实施；完成后再独立代码审阅。主要目的是真正删除不再参与正式分析的历史路径及误导性文档，而不是只增加“legacy”标签。

## 不变的正式行为

正式 source 模型路径：Python/get_tir → 高层 TIR 与 Simplify → 语义结构/值/依赖/Work → TileSight 官方成本及 cache → Timing 与 DAG/native 分析 → 报告。

本轮不改变信息源边界、定标来源、公式、驻留策略、phase/dependency/count、当前 fallback 或数值结果；不引入新的寄存器/spill模型、后端或定标。不按 kernel family 重分类。不因含有 lowering、compat、calibration 等字样就删除仍被正式路径使用的模块。

保留当前 Python/CLI 正式入口、报告功能、runtime 合同和四类公开 example（warp-specialized GEMM、GQA、Sum、GELU）。工具继续放在 tools。历史证据如从当前树删除，必须列出恢复提交及路径；无需在新的 archive 目录再复制一份大文件。

## 计划必须回答

1. 当前入口到实现的调用链，包括命令行脚本、动态注册和类型编解码引用。
2. 逐项列出保留、迁移、删除对象与调用者，区分当前实现、共享代码、兼容入口、历史实验；先检查引用再删除。
3. 历史定标/成本/编译入口退出后，当前源码分析仍有哪些必要的共用类型与工具。
4. 同步整理 tests、README、docs：只属于退出功能的测试可随功能退役；正式回归不可改预期来做绿。3项既有旧编译入口失败要逐项说明如何随边界处理。
5. 必要而不重复的验证：正式入口合同、wheel隔离安装、现有大测例 source-only 重放、报告输出和工具导入。用同一固定基线比较，不以重构名义更改预测。不得重新跑全仓 CUPTI 或新增 NCU/定标。
6. 交付清理清单、计划与设计审阅意见、实现/验证结果、最终独立审阅、剩余问题。

## 协作边界

任何实现仅发生在此 clone。未经用户再次授权，不 push、不合并回正式开发分支。允许写入文档、实现已审阅的删除/迁移并运行必要检查。遇到删除范围涉及仍在使用的公开功能，先报告具体调用关系，不以删除测试代替解决问题。

# 团队开发与迁移指南

根包与独立 NCU runtime 包分别安装，目录按职责划分。团队可以并行修改不同模块，但同一格式的数据定义和语义解释各自只有一个权威来源，不能在模型、报告或工具中复制同一套字段。

## 职责与评审人

| 改动 | 主责 | 需要共同评审的情况 |
|---|---|---|
| `contracts/` | 数据合同维护者 | 字段、版本、单位或校验变化需通知生产者和消费者 |
| `model/frontend`、`semantics` | 前端/语义维护者 | 映射或handler行为变化需检查graph/Work消费者 |
| `model/graph`、`work`、`lowering`、`backends` | 模型维护者 | 图、数量或成本变化必须明确预期数值变化与证据 |
| `report/` | 报告维护者 | 新schema适配与合同维护者共同评审；不反推模型输入 |
| `runtime/` | 运行时维护者 | NCU 采集、观测、诊断与联合反馈；统计口径和反馈字段需同模型/报告共同评审 |
| `tools/` | 扫描/实验维护者 | 身份、fixture定位、复用和设备控制变更需交叉评审 |

这是角色分工建议，不配置真实成员或权限。GitLab项目、protected branch、runner、CI变量和发布凭据由owner统一设置；本次没有创建或推送远端，也没有提供会自动占用GPU的流水线。

## 开发流程

1. 从团队选定的同一冻结提交开始，先记录改动对应的合同、输入和支持边界。
2. 在对应目录修改唯一实现。数据schema不导入model/report/tools；完整模型后置证明留在model，报告只消费数据。
3. 同步更新当前中文指南和针对性测试；若确实改变数值、单位或旧接口行为，单独列为功能变更，不混在结构迁移中。
4. 提交MR时列出改动文件、差异结果、未验证项和独立审阅意见。涉及两个职责时，两个owner共同确认。
5. GPU实验需独立选择空闲设备并冻结环境；不能从一般测试任务隐式触发。已有扫描不可在源码变化后继续冒充同一冻结版本。

默认兼容路径只引用新权威对象，不复制实现。现场PrimFunc/SourceDAG/TileSight对象归model所有；交换数据使用已有payload/codec或明确artifact引用。runtime不把模型估计当测量结果，工具不根据kernel类名挑选模型公式。

## 旧引用怎样迁移

| 原引用 | 新代码应使用 |
|---|---|
| 顶层 `source_profile` / `source_dag` | `model.api` / `model.analysis` |
| `entry` / `_tileops.entry_provider` | `model.frontend.entry` / `model.frontend.tileops` |
| `semantic_callees` / `call_match_catalog` | `model.semantics.catalog.surfaces` / `.contexts` |
| `semantic_extractor` / `semantic_handler_registry` | `model.semantics.extract` / `.registry` |
| `call_semantics` | `model.semantics.resolution` |
| `vnext_schema` 数据定义 | `contracts.schema` 对应子域；不是model完整校验入口 |
| `vnext_codec` 严格读写 | `model.codec` |
| `models` / `public_contracts` | `contracts.core` / `contracts.results` 对应子域 |
| `lowering.contracts` / `lowering.*` 实现 | `contracts.work` / `model.lowering.*` |
| `backends.tilesight_h200.*` | `model.backends.tilesight.*` |
| `report_view` / `report_renderers` | 新数据调用使用 `report`；旧现场对象/严格行为继续走兼容入口 |
| `tools/tileops_cupti_validation.py` | 身份在 `contracts.identity.workload`，解析在 `tools.compare.cupti`，数学在 `report.comparison` |

表中仍服务当前 source 分析或报告的旧Python模块可导入，但不要用其文件路径作为真实producer源文件。旧编译 API、自测定标 oracle 和 physical extractor 已退出。尤其原 `contracts.py` 已变成package；新冻结清单必须覆盖拆分后的实际定义。现行扫描启动文件仍保留原路径，详见[工具指南](tools.md)。

不要统一替换所有旧报告调用：新 `report` 接收数据并执行结构校验，旧顶层编译报告入口保留完整模型证明。切换前确认调用方是否依赖严格校验或现场对象输入。

## 格式、语义与版本

数据字段在[数据格式指南](data-contracts.md)列出的contracts子域定义；callee/effect权威表与注册方式见[语义映射指南](semantic-mapping.md)。注册数据schema与handler执行逻辑分开，不在schema导入时自动发现插件。

同一主版本的兼容新增需要明确缺省语义；删除字段、改变单位/含义、增加必需字段或改变身份摘要算法，应升相应格式版本并提供明确适配。NCU v2、旧 CUPTI v1 与 source-profile/v1 是不同格式，已有 workload v2/v3 算法不因移动目录而变化。

wheel 不再包含自测校准包。模型只消费固定 TileSight checkout 内的官方 H200 能力数据；历史报告保留的 calibration 字段仅供解释已有文件，不会触发旧成本模型。恢复旧实验使用冻结 Git 提交，不在当前包中维护另一套自动路由。

## 针对性验证，不扩大全仓 gate

测试首先应说明它监测哪项现行功能：输入与身份、语义、依赖、工作量、缓存、TileSight 转换、
运行时观测、联合反馈、报告或安装。删除无消费者实现时，其专属测试可一并退出；仍有价值的
场景必须有替代测试。不能只删除失败项，也不把永久比较某次重构前后的源码文本当成功能验证。

验证分层进行：修改时跑受影响的合同测试；发布前跑全套、依赖环境及独立 wheel 安装；
真实 GPU 采集另行安排，不由普通测试隐式启动。需要 Git 历史的测试必须在真实 checkout 中运行。
独立 worktree 使用 `PYTHONPATH=src:runtime/src`（Windows 为分号）或独立安装环境，
并核对实际导入路径，避免调用另一个 editable checkout。

`test_refactor_runtime_contracts` 检查旧 CUPTI v1/not_run，不代表 NCU 或联合分析通过；
后者使用 `test_ncu_runtime*`、`test_runtime_source_access_integration` 等相应测试。

先安装开发依赖并使用当前checkout：

```bash
python -m pip install -e .
python -m pytest -q tests/test_refactor_contract_boundaries.py
python -m pytest -q tests/test_refactor_report_boundaries.py tests/test_refactor_runtime_contracts.py
python -m pytest -q tests/test_refactor_tool_boundaries.py tests/test_tileops_cupti_validation.py tests/test_large_tileops_bridge.py
```

这些是可选的按域命令，不要求每次全跑。语义/graph/Work修改另选其领域测试；需要检查冻结行为时运行 `python tools/refactor/check_baseline.py`，必须配置固定TileSight checkout。涉及bundle编解码时才加 `--with-gqa`；真实大图Work/operation差异脚本为 `tools/refactor/compare_gqa_model.py`。报告文字或工具目录变更不自动触发大图cache和全仓扫描。

安装或公开接口改变时，运行 `python tools/refactor/check_wheel.py --help` 查看独立wheel验收方法。此仓库验收脚本使用标准库tomllib，宿主需Python >=3.11；这与产品声明的Python >=3.10是不同范围。它在新临时目录离线构建与安装，结果记录真实安装路径和输出摘要。本机没有TileLang时，只验证缺依赖行为，不报告真实kernel执行通过。

冻结fixture不可覆盖。历史Stage-F registry快照、旧P3来源摘要等拒绝应单列，必要时用 `tools/refactor/run_frozen_tests.py` 在2357b769生产实现复现；不重录历史manifest来做绿。已完成的一致性证明可随输入/代码摘要复用，不为每个MR重跑所有历史实验。

## 接收本次迁移

本地分支 `refactor/central-contracts-20260911` 自 `refactor-baseline-20260911` 逐阶段保存M0–M6历史，每阶段均有独立审阅。主工作目录和远端未改变，研究副本和CTA实验仍独立存在。

团队接收前确认冻结输入、阶段记录和未验证边界，再由owner决定合并到哪个目标分支。主线后来发生的行为修改需显式对账并另做迁移，不要直接混入此行为保持分支。完整交付入口见[正式进度](refactor-20260911/progress.md)。

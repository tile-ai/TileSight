# 正式重构执行记录

> 本计划已经完成，不是待实施计划。文中早期原型和一次性迁移脚本现可从Git提交30fd232恢复；后续授权的功能合入、示例整理和GitLab发布另有记录。

2026-09-11 用户已批准重新冻结基线并正式实施。本文是当前执行计划；此前研究文档和原型证据完整保存在 `docs/archive/refactor-study-20260910/`，其“尚未授权实施”状态属于当时历史，不再作为本轮权限范围。

工作副本：`tilesight-for-tilelang-refactor-20260911`；本地分支 `refactor/central-contracts-20260911`。主目录只读，远端扫描/GPU/NCU部署不变，禁止push或创建GitLab远端。一个distribution；不改模型数值、报告原有文案或顺手修bug；runtime只有合同、协议与明确not_run占位。

## 当前M0冻结内容

采用当前主目录 `819369d` 上的13个tracked修改和27个untracked文本文件，共40个，详见 `baseline-manifest.json` 的adopted。包括已独立CODE PASS的typed-copy修复和V2入口/扫描身份兼容，新增测试、8K GQA fixture、显式输入表、工具helper、近期报告与NCU实验4个文本文件。469个源/tests/tools/examples/pyproject文件逐一核对canonical hash；所有采用delta另记原始字节hash。2个tar.gz归档排除，只保存来源、大小与hash。ignored env/凭据/缓存/live扫描目录未遍历复制。

真实GQA回归输入额外保存为 `tests/fixtures/refactor/gqa-typed-copy-bundle.json`，来源主目录 `artifacts/gqa-typed-copy-20260910/final/result-8192/bundle.json`；3341718字节，SHA256 `fa989e57daabbb1f1739a7bdf80bce8f078a02b62a6466d575a2b8a4867f9ce4`。它是已审最终typed-copy捕获的172-phase图；strict decode/reencode完全相同，facts_digest为 `ff53d4ef129351f01c9e6c53a66dc45e4b9b84e70711d4f407e0e069fcb7d4a5`。23MB profile和实验二进制不复制，不重跑GPU。

不可变小oracle在 `tests/fixtures/refactor/{source-reports,oracle}.json`：5种报告完整输出hash、typed-copy三类dtype、最小bundle、有限pipeline/同步、surface/descriptor/真实handler注册。捕获脚本拒绝覆盖oracle；后续gate必须比较这些存档，不用迁移后生产代码重新生成expected。GQA输入提供实际大图codec验证；数值路径用已有定向tests及同输入work/cost gate，不重复全仓扫描。

M0定向CPU测试：typed-copy、V2入口、source报告、finite pipeline、periodic pipeline共47 passed。Python3.14，显式本副本PYTHONPATH，TileSight只读使用同级TileSight_author。此结果不等于全仓latency支持或GPU精度验证。

## 保留边界与阶段

公开保留：`profile_source_file`、`profile_source_primfunc`、`SourceTileSightProfile.payload/digest`、`build_report_view_model`、`render_report_html/tables`、source CLI、现有扫描/CUPTI工具启动文件及其身份合同。旧compiled/profile入口保持轻量兼容转发，避免工具或测试无故断开；不为历史服务新增功能。旧import转发只引用新权威对象，不复制类型/逻辑。

| 阶段 | 实际实施 | 必要验收 |
|---|---|---|
| M0 | 当前工作树与fixture冻结、本地baseline提交及tag | 来源/排除闭包、47定向tests、大图roundtrip、独立review |
| M1 | contracts同名模块改包；基础/semantic/graph/physical/bundle/结果/报告schema按域拆；validator分纯结构和model后置条件；codec中心化 | 无contracts→model/report/tools回边、原新class同一对象、存档codec/数据/hash等价、独立review |
| M2 | model frontend/semantics入口、callee catalog/context/handler注册及派生逻辑归位 | 旧调用身份和数据不变、唯一权威/引用对账、定向语义测试、独立review |
| M3 | model orchestration/queries/values/work/graph/backend归位，保留通用结构路由 | 存档pipeline/work/model输出等价、真实bundle、针对性tests、独立review |
| M4 | report表单/HTML/CSV/IO独立，消费中心结果；runtime结果显示仅接口 | 5payload/51CSV/完整HTML和view等价、无model import、独立review |
| M5 | tools按职责组织并保留稳定启动文件；runtime合同/Protocol/not_run占位 | 扫描身份和fixture定位不变，NCU文件hash不变，runtime不执行GPU，独立review |
| M6 | 重写中文README、架构/数据扩展/团队迁移指南，整理文档入口与旧文档处置；本地wheel验收 | 文档路径/签名/命令和真实wheel核对；独立review |

每阶段本地提交历史、说明迁移清单/边界和等价结果，独立session审阅通过后推进。小范围CPU gates可复用；已知历史source digest门槛不通过时如实单列，不刷新历史manifest做绿。依赖实际projector的完整性校验保留model，纯合同只查类型/引用/唯一/数值等。

## 新文档交付要求

现行用户文档使用容易人工审阅的中文：README介绍/安装/Python与CLI；架构和调用流程；中心数据格式、callee映射权威和扩展方法；团队开发与迁移说明。随对应代码阶段更新，文档与实现一起review；README不写成测试报告。旧研究、临时计划和历史实验进入archive并保留索引，不能混进当前支持说明。runtime明确待同事实现，不把现有采集tools称为runtime产品；不夸大已扫描或支持的kernel范围。

GitLab CI/CODEOWNERS只提供组织建议或示例，由owner统一配置；不设置真实runner、仓库、远端权限或部署。`tools/ncu_gqa_fa3_20260911`属于用户即将运行的固定实验，保留原路径与全部文件hash。

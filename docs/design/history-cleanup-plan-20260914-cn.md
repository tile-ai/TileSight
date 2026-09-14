# 历史实现退出计划

状态：设计独立审阅、实施与对照验证完成，最终代码独立审阅 CODE PASS。冻结基线 `5fe53208f260e3da1734a34519745f552832474b`。实际处置与既有测试失败见[验证记录](../validation/history-cleanup-20260914-cn.md)，不将本轮描述为全套测试全绿。尚未 commit、merge 或 push。

## 1. 目的与不变量

只保留当前 Python/get_tir → Simplify → semantic/Work → 官方 TileSight → 报告的执行路径。
真正删除旧 compiled、自测 calibration、专属实验和误导性计划，不再发布这些入口或定标包。
不调整工作量、cache、Timing、DAG、驻留政策、参数默认值或模型数值；不新增定标和 GPU 计时。
工作仅在本独立 clone，原仓库和其 dirty 文件不变，不 push/merge。

## 2. 实際调用链与共用代码

| 对象 | 当前关系 | 处置 |
|---|---|---|
| `model/api.py`、`source_cli.py` | 正式文件/PrimFunc 分析和 JSON/HTML/CSV 输出 | 保留行为 |
| `model/analysis.py` → `model/bundle_api.analyze_semantic_primfunc_vnext` | 当前建树依赖；bundle_api 同时混有旧编译 orchestration | 提取 semantic snapshot/census/extract 到纯 frontend 模块；移除旧编译 orchestration |
| `model/semantics`、`model/graph`、`model/queries`、`model/values` | 当前结构、操作、依赖和值事实 | 保留 |
| `model/work/source.py` → `model/lowering/work.py` | 当前 Work 与访问量解释器 | 保留，不因 lowering 名称而删除 |
| `model/backends/tilesight/memory_costs.py` → `lowering/cache{,_projection,_access_mapping,_read_region}` | 当前官方 cache 投影与 payload | 保留，包括最新有效范围修复 |
| `model/backends/tilesight/operation_costs.py` | 官方 `bind_work_throughputs` 与 Timing 组装 | 保留，不是自测成本 |
| `model/backends/tilesight/{native,periodic,source_pipeline*}` | 正式官方 DAG/grid 输入 | 保留 |
| `model/backends/tilesight/composite.py` | 当前 payload 比较结果字段 | 保留，删除会改变现有 schema/数值输出，非本轮目标 |
| `contracts/` 和 bundle codec/validator | 当前结果、报告、runtime、持久化数据类型 | 保留有消费者的合同，包括解码旧报告所需字段；没有执行器不代表必须删除类型 |
| `report/`、旧顶层 report facade、`runtime/` | 数据报告与 runtime 合同 | 保留两种已公开报告输入，不能以历史执行器退出为由破坏报告 |
| `model/lowering/__init__.py`、顶层 `lowering/__init__.py` | 目前 eager import 旧 assembler/costs，导致正式 import 也装载旧实现 | 改为仅导出仍存活共用接口，消除间接旧依赖 |

## 3. 退出对象与引用闭包

以下是候选退出组，不以关键词自动删除。实施先形成逐文件恢复清单，并确认直接 import、延迟 import、字符串注册、测试和 tools 调用者。

### A. 旧公开数值入口

- `cli.py`/`cli_worker.py`/CLI 专属 parser/render 合同，以及 console script `tilesight-tilelang`；保留明确命名 `tilesight-tilelang-source`。
- `profile`、`profile_primfunc`、`profile_tilelang_kernel` 旧编译 API 导出和 `model/bundle_api` 的旧 profile 实现。
- `compiler.py`/`model/frontend/compiler.py`、旧 device/calibration 编排，若只由退出入口调用则删除。
- 顶层 `api.py`/`__init__.py` 留 source API、已公开报告数据入口与必要类型；不把旧函数偷偷转发为不同语义的新函数。
- `analyze_semantic_primfunc_vnext` 迁到 frontend 后保留薄的必要兼容引用，供已存在语义测试与工具；不得重新保留 compiled 函数。

### B. 历史 cost 与自测发布

- 移除 `pyproject.toml` 中三个 H200 自测 pack 的 data-files；删除 `calibration_packs/` 内容，历史数据可从冻结 Git 提交取回。
- `model/lowering/{costs,direct_access_cost,cache_cost,assembler,capability,results}`、`workload_models/`、旧 `calibration*` 和 GEMM 专属旧模型：仅在移除 A 后无正式消费者时退出。若仍有真正共用符号，先抽出纯类型/函数再删历史执行分支。
- `lowering/codec.py` 的动态类型 registry、report/result adapter 的消费需要逐项检查；共用报告 schema 不随实现一起删除。
- 保留官方 backend 的所有成本函数、cache、调用参数与 current fallback。

### C. 物理实现与注册

- 无 source 调用者的 generated CUDA/binary/compiled-checkpoint extractor、physical overlay builder 退出。
- catalog 中可执行 descriptor/selector 不能指向删除模块。只删除退出执行器的注册；仍被 source resolver/validator/codec 引用的事实合同和规则保留。
- 检查 `import_module`、entry-point、`sys.modules` facade、字符串 symbol，以及 catalog owner/query。不能只做 AST import 检查。

### D. 工具与文档

- 旧 calibration/admission/direct-store 分析脚本及专属 gate 随退出功能删除。保留源码扫描、CUPTI/NCU 和 case 对照工具。
- `tools/tileops_scan_pytest_plugin.py` 被当前 `tools/scan/worker.py` 重用：保留 dispatch/ownership/capture；移除其默认旧 profile 分支，要求当前 source callback 或提供等价 source callback，不能删桥接器。
- 历史 stageb/stagef profile plugin 及调用脚本若仅消费旧 API，整体退出，不把工具留成运行时 ImportError。
- 清理只讲自测/compiled 阶段的旧设计与实验材料。保留当前 source 修复证据和必要合同说明。历史恢复只提供基线 commit/path，不再复制 archive。
- 更新 README、docs 导航、architecture/development/reporting 及 tools README：只推荐正式 source 入口，列出移除 API/命令迁移方式。
- 当前 examples 仍且仅为 WS GEMM、GQA、Sum、GELU；测试内部 fixture 不受公开示例数量限制。

## 4. 实施顺序与 gate

| 阶段 | 内容 | 一次性 gate |
|---|---|---|
| 0 | 冻结、调用链盘点、独立设计审阅 | 认可退出范围，确认报告/tools/动态引用风险 |
| 1 | 抽离 semantic frontend，退出 compiled API 与自测发布，清理包依赖和注册 | 当前 source import/报告/runtime 纯数据测试；旧入口不再导出；官方费用路径不变 |
| 2 | 删除专属测试/工具/文档，修正引用，生成删除清单 | 无 dangling import/registry owner；现存 tools --help/导入、schema roundtrip、报告渲染；文档导航可用 |
| 3 | 冻结对照与 wheel | 本地全部保留测试一次；101相关 source 测试一次；14配置同一基线 source-only 重放；wheel 隔离安装/CLI/报告一次 |
| 4 | 独立代码审阅与交付 | 独立检查删除边界、公式 diff、测试退出理由、数值对照、wheel 内容；仅修审阅指出问题和差异重测 |

阶段 1–2 是同一重构批次，中间导入暂不完整不代表可交付状态。不反复做全仓 gate，不扫描 CUPTI，不增加新的耗时防护。

## 5. 验证合同

- 基线 Git 及外部 TileLang/TileSight/TileOps pin 固定；远端使用独立临时目录，显式 PYTHONPATH，打印实际导入路径。
- 对照 14 个现有 source 配置：GEMM/GQA/Sum/GELU、BMM、PReLU/broadcast、Lerp 等，另含当前有效范围 preprocess。不重采 CUPTI。
- 输出状态、semantic/phase/dependency/region 数量、Work/cache payload/Timing 和预测时间必须不变。预计 provenance 路径/源码摘要可变，明确列出排除字段；不允许将所有 evidence 摘要统统忽略。
- 当前 known 值包括 GEMM2671.755831µs、GQA502.698637µs、Sum36.621410µs、GELU71.231390µs、BMM4681.238452µs；preprocess290.6112µs、read1GiB/write8MiB。以保存的完整 baseline JSON 为准而非舍入数。
- 三项旧 compiled 失败只在其所属功能真实退出时删除/拆分相关测试；保留同文件 source/cache 测试。禁止改当前预期数值做绿。
- wheel 不携带 calibration_packs，不含退出执行器；隔离安装后 source CLI help 与 JSON 报告无需旧仓库即可运行。
- 不能用“所有保留测试通过”替代退出测试明细。交付文件记录每个被删除测试的功能归属与保留的等价 source 保障。

## 6. 回退与开放问题

全部删除对象在 `history-cleanup-removal-manifest.json` 中记录仓库相对路径和基线 SHA；`git show <baseline>:<path>` 可恢复。新 clone 保留冻结 tag。最终不自动 commit/push。

source 对高层无法得到的物理事实仍采用现行明示假设；本轮不实现 liveness/寄存器推导。未来若新增 lowered TIR 入口，应独立设计，不复活此次退役入口。
未提交到冻结基线的原仓库扫描工具修改与 open questions 仍在原目录，交付时须提醒后续整合，而不冒充已覆盖。

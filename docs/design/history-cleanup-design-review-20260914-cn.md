# 历史路径清理：独立设计审阅

日期：2026-09-14。审阅基线：`5fe53208f260e3da1734a34519745f552832474b`。

审阅对象：`history-cleanup-baseline-20260914-cn.md`、`history-cleanup-plan-20260914-cn.md`，以及下述真实调用点。此次只读代码，没有修改实现、运行 GPU 或重扫 TileOps。

## 结论

**DESIGN PASS，可以实施。** 计划正确区分了退出的执行器、现行 source 执行逻辑和仍需兼容的纯数据合同；没有发现需要重新设计的阻塞项。此结论不代表任意候选文件都已经可以删除，逐文件引用闭包仍是实施步骤之一。

## 已核查的关键边界

| 边界 | 代码事实 | 审阅意见 |
|---|---|---|
| 旧 API 并非只存在于文档 | `api.py`、包 `__init__.py` 用字符串映射惰性导出 `profile` 等；pyproject 同时发布两个 CLI | 需要真正删除导出及 console script，不能仅删除实现文件。计划已覆盖；不做同名静默转发是正确的。 |
| semantic 与旧 orchestration 混在一起 | `model/analysis.py` 直接导入 `model/bundle_api.analyze_semantic_primfunc_vnext`；其 snapshot/census 逻辑仍在 bundle_api 内 | 必须先抽出这一小块，再移除旧执行器。不可直接删除 bundle_api 导致 source 建树损坏。计划正确。 |
| import 包初始化会拉入旧代码 | `model/lowering/__init__.py` eager import assembler、costs、cache_cost、results 等 | 清理叶子模块之前要改导出闭包。计划明确指出这一实际风险，而非关键词删除。 |
| codec 存在非普通 import 的耦合 | `model/lowering/codec.py` 从 components、capability、coverage contracts 动态构建类型注册，并以 capability 类型作合法根类型 | 仍供报告解码的类型可以迁到合同层；保持类型标签及字段。不能以执行器退役为理由整体清空注册。计划已要求逐项处理。 |
| source bundle 的序列化仍需完整验证 | `model/codec.py` encode/decode 调用 bundle validator | 删除 physical 执行器不等于删除 schema 中全部 physical 字段及其解码逻辑。保留有数据消费者的合同是合理边界，不是保留旧数值路径。 |
| 正式 TileOps 桥接依赖历史文件名 | `tools/scan/worker.py::Observer` 替换并恢复 plugin 的 `_profile_kernel`，还消费其 type/build/dispatch 记录 | 需要保留捕获桥接，不可整体删除 plugin。默认旧 profile 分支可以退出，正式 callback 签名及恢复行为应保持。计划明确覆盖。 |
| 官方专用结果并非完全无消费者 | `model/backends/tilesight/composite.py` 提供当前结果字段及对应证据 | 本轮保留它以避免改 schema/结果是正确的，不应借历史清理顺便改官方模型路由。 |
| 自测包仍真实发布 | pyproject 的 data-files 发布三个 H200 自测 pack | 删除发布声明与数据是必要且充分明确的一项；历史 Git 基线可恢复，无需复制 archive。 |
| GPU 能力注册仍属于 source 执行路径 | `source_pipeline_grid.py` 直接导入 `gpu_registry.DEFAULT_GPU_REGISTRY` | 必须保留，不得因删除旧 device/compiled orchestration 而连带移除；物理 extractor 的可执行 catalog 注册则应随对应执行器退出。 |
| 报告仍支持旧数据 | report 的 view/html/terminal 读取 calibration 等结果字段 | 删除生成旧数据的执行器后，纯渲染/解码功能可继续存在；不能把已有报告字段名称当成旧执行路径。 |

## 实施时补充的三个具体检查

以下是现有 gate 的具体化，不要求新增一轮全仓测试：

1. **桥接不能只验 `--help`。** 在现有工具测试中覆盖一次无 GPU 的 callback 安装、一次 dispatch 到当前 source callback、以及 unconfigure 后恢复。默认没有 callback 时应给出明确“不支持旧 profile 入口”的错误，而不是意外 ImportError；若采用默认 source callback，则验证它不导入旧执行器。保持原 kernel 身份/调用参数/捕获记录格式。
2. **wheel 检查要有否定断言。** 除 source CLI 与报告 smoke 外，直接检查归档无自测 pack/已退出模块，旧 console script 与顶层 API 导出不存在。已保留的 legacy 报告 fixture 应能独立 roundtrip/render，不得通过读原 checkout 或 calibration_packs 获得成功。
3. **数值对照明确“哪些字段可以变”。** 确定性的 Work、cache payload、Timing、图数量和预测结果按精确值对照；源码路径、执行耗时、时间戳和确实受代码移动影响的 provenance 摘要分别列名。不要将所有 evidence/digest 无差别排除。现有 14 配置加有效访问范围 preprocess 的完整 baseline 记录优先于文档中的四舍五入数字。

## 验证重量与退出测试

计划的一次完整保留测试、一次隔离 wheel、一次固定 source-only 配置对照，以及最终差异复查足够。无需为了此次清理重采 CUPTI、NCU、定标或全仓模型预测。

对旧 compiled/calibration 功能专属测试，可随功能退出，但删除清单必须说明归属。混合文件要保留 source/cache/编码/报告保障。三个已知失败不能仅因失败而删，必须能对应到实际退役 API。正式预期不得随实现改写。

## 最终代码审阅需要的证据

- 逐文件删除清单、冻结 SHA 和迁移去向。
- 正式入口到 backend/report 的实际存活调用链；动态 registry 和 facade 无悬空目标。
- source 数值对照、被删测试归属、wheel 内容与独立安装结果。
- 原开发目录未触碰，未提交到冻结基线的扫描/诊断修改单独披露。

最终审阅仍须核对这些实物。当前计划已经具备实施所需的边界，无需先扩大成另一轮架构重构。

# M1 独立审阅：PASS

日期：2026-09-11。独立会话：`review_m1_contracts`。受审对象是正式副本 `tilesight-for-tilelang-refactor-20260911` 的 M1 工作树候选，基线为 `2357b7691f130e8fe62515c1b67d3db6470d9521`，不是旧研究原型。审阅没有提交或修改生产代码、fixture、主目录、实验分支或远端；唯一交付写入是本文。

结论：M1 范围内没有发现 BLOCKING，可提交本阶段并进入 M2。此结论不表示 M2–M6、完整工具迁移、全仓测试或 GPU 数值精度已经验收。

## 独立核验

已读取执行计划、M0 review、M1 两份证据、进度，以及当前中文架构和数据格式文档，并检查实际新旧定义、依赖、兼容入口与严格 codec。

- `contracts` 全包静态 import 边界测试和冷导入测试通过：仅依赖标准库及本层，不加载 model、report、TVM、TileLang、Torch 或 TileSight。额外遍历全部合同模块的 277 个 dataclass，`typing.get_type_hints` 全部成功。
- 新旧 vNext 类型为同一对象，104 项旧导出保留；codec 注册的 67 个 schema 类型及两个 core 类型均能正确解析。旧 codec 作为 `model.codec` 同一模块别名，quantity context 的现有 monkeypatch 测试通过。
- 默认 decode 和所有 encode 保留完整模型后置校验；坏 schedule 不能借纯结构解码绕过默认严格入口。依赖 projector 的校验在 `model/validation/`，纯校验在 `contracts/schema/validation.py`。低层 `_encode/_decode` 没有被文档冒充为严格公共 API。
- 对全部修改过的旧生产模块做 AST 定义体对照：归一化移动后的 import 节点后，484 个原 class/function 在当前树中找到相同定义体。唯一不同定义是 `_type_registry`，由反射改为显式表；69 个注册对象的集合与身份已有测试覆盖。该比较不单独证明 import 语义，因此同时执行冷导入、身份、annotation 和行为测试。
- 三个冻结 JSON 的原始 SHA256 与 M0 review 完全一致；`tests/fixtures/` 和固定 `tools/ncu_gqa_fa3_20260911/` 没有 Git diff。`git diff --check` 无空白错误。

在 Python 3.14、显式本副本 `PYTHONPATH=src`、只读同级 `TileSight_author` 的 `TILESIGHT_SOURCE_ROOT` 下，禁用 bytecode 与 pytest cache，独立执行：

```text
python -X utf8 tools/refactor/check_baseline.py --with-gqa
PASS：8 组冻结 oracle；172-phase GQA strict roundtrip

python -X utf8 -m pytest -q -p no:cacheprovider tests/test_refactor_contract_boundaries.py tests/test_refactor_vnext_contracts.py tests/test_typed_copy_conversion.py tests/test_tileops_entry_provider_v2.py tests/test_source_report_rendering.py tests/test_source_pipeline.py tests/test_source_pipeline_periodic.py tests/test_source_pipeline_quantity_context.py
68 passed, 69 subtests passed

python -X utf8 -m pytest -q -p no:cacheprovider tests/test_source_pipeline_contracts.py tests/test_source_work_counts.py
19 passed
```

冻结 oracle 覆盖 5 类报告的 payload、完整 view、HTML、51 个 CSV，以及 typed-copy、调用描述、真实 handler 注册、最小 bundle、有限 pipeline 和同步。大 GQA 检查是 codec 等价，不应写成完整 latency 数值验收。

## 文档与后续非阻断事项

当前架构/数据文档区分实际落地与未来阶段，所列合同位置和严格 codec 入口真实存在；live profile/DAG/backend wrapper 没有被当作可序列化纯合同。语义调用上下文已指向实际 `call_semantics.py`，其最终目录和扩展规范属于 M2。

1. 旧 catalog 的四个 vNext validator 字符串经实际 scanner 的 `_module_and_function` 均能定位到新 canonical 文件及 AST 定义。诊断 scanner 仍声明旧 `vnext_schema._error`、`models.Diagnostic` 符号；M2 的 catalog/注册归位应核对新定义所有权及诊断覆盖，不能只凭动态符号可解析宣布所有 inventory 等价。
2. `coverage_stagef.STAGEF_REQUIRED_PRODUCER_PATHS` 仍包含已删除的 `contracts.py`，其构建工具会按该列表读文件；它是实际存在的中间阶段工具路径缺口，必须在 M5 收口，不能宣称当前全部旧工具均可运行。历史捕获 manifest 不应刷新为绿色；当前生产来源清单与历史身份需要明确区分。
3. 曾启动额外 catalog/contracts/B1/B2 合跑，但 inventory 扫描耗时较长，按本阶段限定范围停止了该审阅进程；没有完成结果，不计为 PASS 或已确认回归。完整 inventory gate 留给对应迁移阶段。
4. M1 证据已如实区分 cache/phase0 的历史失败与已修复的 quantity 迁移缺陷。本 review 复测 quantity 通过，并检查冻结测试 loader 固定 Git 基线且禁止回落当前模块；没有重新执行所有已记录历史失败，也不声称全仓全绿。

以上是明确的阶段后续责任，不构成纯合同分层 M1 的阻断。提交后仍应保留本记录与不可变基线，后续各阶段继续独立审阅。

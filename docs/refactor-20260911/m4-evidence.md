# M4：报告目录与纯数据边界

当前状态：实现、定向验证与[独立审阅](review-m4.md)全部PASS，随M4阶段本地提交保存。runtime合同适配留待M5，不宣称实测执行器已实现。

## 文件与接口

生产迁移：`report/{view,html,renderers,terminal,io}.py`、`report/adapters/source.py` 承接原报告视图、HTML、CSV、终端与原子文件发布实现。`contracts/codec/documents.py` 集中原有缩进JSON格式；紧凑摘要JSON不变。`contracts/results/source.py` 增加完整生产端TypedDict，模型根字段与其逐项核对，不扩大历史读取条件。

结构与数值校验移入 `contracts/results/validation.py`；原 public namespace 完整移入 `contracts/results/legacy.py`。`model/validation/profile.py` 只组织严格模型解码与共享结构规则。详细AST、反射和错误顺序证据见[m4-validation-evidence.md](m4-validation-evidence.md)。

旧 `report_view` / `report_renderers` 是输入兼容桥，保留原现场SourceTileSightProfile适配和编译结果严格校验。新 `report` 只接收结果数据，不能替代完整模型后置证明；该差异是新边界的明确约定，旧API行为不变。其余旧报告模块保持同模块引用。新旧路径共用视图和渲染实现，没有复制HTML模板或报告字段。

文档随实现重写：[reporting.md](../reporting.md)、[architecture.md](../architecture.md)、[data-contracts.md](../data-contracts.md)。README整体验收仍为M6，不提前宣告完成。

## 验证

环境：`PYTHONPATH=src`，`TILESIGHT_SOURCE_ROOT=../TileSight_author`，CPU运行；固定TileSight版本和2357b769冻结fixture不变。

```text
python -X utf8 tools/refactor/check_baseline.py
PASS: 原有8组oracle全部一致（本阶段不重复172-phase大图）

python -X utf8 -m pytest -q tests/test_refactor_report_boundaries.py tests/test_refactor_report_validation.py tests/test_source_report_rendering.py tests/test_report_renderers.py tests/test_cli_contracts.py tests/test_model_performance_report_contracts.py tests/test_refactor_contract_boundaries.py tests/test_error_contracts.py --tb=short
90 passed, 20 subtests passed
```

新增冷进程实际发布5种冻结结果的HTML/CSV，逐字节摘要对照M0 oracle，完整视图摘要和原始JSON一致；此过程中未加载model、CLI、TileLang、TVM、TileSight或Torch。另有静态报告依赖检查和生产端根字段合同检查。校验子任务28 tests/14 subtests属于上面集合，不重复累加；11组正常及多重错误输入另与7df87e51原实现对照，异常类型、消息与boundary一致。

未修改fixtures、固定NCU工具、主工作树、远端或GPU。不借迁移修复报告文案或模型数值；GELU/CTA实验未合并。

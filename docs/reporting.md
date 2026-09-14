# 从结果数据生成报告

独立 NCU observation v2 / 联合结果使用 [runtime 报告入口](../runtime/README.md)，
其 HTML/CSV 来自同一报告对象；下述根报告入口继续服务原 source/compiled/CUPTI v1。

`tilesight_for_tilelang.report` 读取已经产生的结果数据，建立统一表格与时间线，再输出离线 HTML 或 CSV。它不构建 TIR、不调用 TileSight、不运行 GPU，也不根据展示字段重新计算 latency。

## Python 用法

```python
import json
from pathlib import Path
from tilesight_for_tilelang.report import render_report_html, render_report_tables

payload = json.loads(Path("report.json").read_text(encoding="utf-8"))
html_path = render_report_html(payload, "report.html")
tables_path = render_report_tables(payload, "report-tables")
```

从 Python 模型直接取得结果时，传入 `result.payload()`，不要把含有 TIR、TileSight 对象的现场模型对象交给报告包。`build_report_view_model(payload)` 返回 `contracts.report.ReportViewModel`；其中的 `ReportTable` 和时间线记录是所有渲染器共用的数据格式。

两个文件输出函数都返回解析后的 `Path`。默认 `overwrite=False`，已有目标会报错；明确需要替换时才传 `overwrite=True`。CSV 目录包含表格、原始 `report.json` 和文件摘要索引 `index.json`。HTML 是单个离线文件。文件锁、暂存发布、HTML 转义和 CSV 单元格防公式处理沿用既有实现。

## 数据与严格校验

当前接收 source profile v1 的字典（含失败结果），以及已有编译路径的 `AdapterProfileReport` 或其字典格式。source 的完整生产端字段由 `contracts/results/source.py` 的 `SourceProfilePayload` 描述；历史较小文档仍按原有结构校验规则读取，不因新增类型注解而强制补字段。

报告包只执行结构和展示数值校验。编译路径的数据校验在 `contracts.results.validation`，source 数据校验在 `contracts.results.source`。这不能证明嵌入的语义图确由模型推导产生。需要完整模型后置校验时，先使用 `model.validation.profile.require_valid_report_payload`；严格 bundle 读写见[数据格式指南](data-contracts.md)。

兼容边界有意保留：顶层旧 API 和 `report_view.py`、`report_renderers.py` 仍接受原来的现场 `SourceTileSightProfile`，并保留编译结果的完整模型校验与错误顺序。新代码使用 `report` 包和明确的结果数据；旧入口不复制渲染逻辑，只负责兼容输入与严格校验。

## 修改报告时改哪里

- `contracts/report.py`：共享表格、时间线和视图记录。
- `report/view.py` 与 `report/adapters/source.py`：把不同模型结果转换为共同视图。
- `report/html.py`：HTML 内容；`report/renderers.py`：CSV 与 HTML 文件发布。
- `report/terminal.py`：现有终端文本展示；`report/io.py`：原子写文件。

文档 JSON 的缩进格式在 `contracts.codec.documents.canonical_document_json`；参与身份摘要的紧凑 JSON 在 `contracts.codec.json`。二者用途不同，不能互换。

本次迁移不修改既有模型报告文案、表格字段和数值。扫描成功不等于 latency 已完整支持；请读取结果自身的 complete、incomplete、unsupported 或 failed 状态。

M5新增 `RuntimeResult` 及其payload的独立数据适配，使用相同 `render_report_html` / `render_report_tables` 输出。runtime表格单独展示请求、原始样本、统计与来源；HTML标为“实测证据”，不使用模型预测文案。not_run不产生测量行、不填零耗时，只有持续时间样本时不伪造phase时间线。旧CUPTI v1执行器仍未实现，默认占位只返回not_run；此旧入口展示显式数据，独立NCU采集使用本页顶部链接的v2入口。详见[runtime指南](runtime.md)。

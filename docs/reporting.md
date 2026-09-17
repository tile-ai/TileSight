# HTML 问题总览与 Perfetto 流水

推荐入口为 `render_report_bundle(payload, directory)`：生成 HTML 问题总览、Perfetto trace、统一诊断 JSON 和 CSV。HTML 展示测例、时间比较及六类诊断；Perfetto 展示阶段、资源占用与依赖。模型及联合结果的阶段时间都是预测；独立 NCU 汇总观测不提供阶段时间线。

```python
from tilesight_for_tilelang.report import render_report_bundle

# payload 为 source profile v1 或 joint result v1，不调用模型或 GPU。
render_report_bundle(payload, "report", thresholds={"low_cache_hit_rate": 0.2})
```

模型命令行可加 `--report-dir report`；阈值使用 `--diagnostic-thresholds '{"low_cache_hit_rate":0.2}'`。输出目录与 `--output` JSON 分开。四个 example 默认使用报告包。

报告包包含 `index.json`（文件索引，`primary=report.html`、`execution_view=perfetto`）、`*.trace.json`（流水视图）、`analysis.json`（统一诊断）、`model.json`（原始结果）、`tables/`（CSV）和 `report.html`（问题总览）。每个独立周期分别导出，不能把不同局部时间轴拼成完整 kernel 流水。有限结构没有阶段起点时，Perfetto 仍提供 Phase 成本表与诊断标记，`coverage=metadata_only`，不伪造时间线。

HTML 六类问题各自成卡片：触发项红色、默认展开；证据不足灰色折叠；未触发绿色折叠；中性分析与不适用单独标识。同类多项判断保留各自状态，不以一项通过覆盖缺失证据。诊断指标、判断依据与关联操作、假设与适用范围分别展开。联合 HTML 顶部展示纯模型、NCU、联合预测和有符号差异，不重新计算或改变诊断规则。纯模型未提供实测时显示未比较。

六类策略集中在 `report/analysis.py`：周期资源压力（默认 service/II ≥ 90%）、事务放大（额外事务/有效负载 > 10%）、低缓存命中率（< 20%）、低计算访存重叠（交集/较短资源窗口并集 < 10%）、网格空槽（工作单元/波次容量 < 90%）、实测差异（由 runtime 的同源比较记录提供）。这些是筛查阈值，不是硬件限制或验收标准。无周期 II 时展示有限阶段资源需求，不推断关键路径。

所有结论包含规则版本、范围、原数值、来源、阶段关联、缺失原因。同一数据用于 Perfetto、CSV 和 HTML。`detected` 表示规则触发，不证明底层实现存在错误；`not_detected` 仅说明已列规则未触发。`information`、`insufficient_evidence`、`not_applicable` 分开呈现。L2 条件命中率不与 NCU 全请求命中率混用；联合报告保留的原缓存预测不冒充修正后的命中率。缓存流量保留原 cache problem 范围，不擅自称为 kernel 总流量。

Perfetto 每条诊断单独一条命名轨道，避免零时刻标记互相遮挡；轨道带类别和状态，点击查看同一份诊断记录。诊断和 Phase 成本表的零时刻只是展示位置，不代表实际发生时间。运行轨道保持官方调度的起点、完成时间与依赖。联合 trace 使用重新计算的 periodic/native 结果，另附 NCU 指标、对比和采用记录；不会用实测总时间缩放模型阶段。

新 source-pipeline 视图将零耗时依赖端点及明确标记为非工作量的控制节点集中到末尾的“辅助信息”分组，合并非冲突轨道，主分组保留实际工作阶段和资源。辅助分组不是额外进程或 GPU 工作，其依赖连线、端点时间及节点身份完整保留。相同时刻的不同端点仍使用不同轨道，防止导入时关联错误。

Sum 等没有周期分析入口的结果，在 HTML 顶部和 Perfetto 状态轨道标注“当前没有可分析的循环流水”：不代表源码没有循环，也不代表没有阶段成本或总时间预测。已有周期结构但缺少阶段起点时，单独标注“循环流水时间线不可用：缺少阶段排程起点”，不能混称没有入口。

独立 NCU observation v2 / 联合结果使用 [runtime 报告入口](../runtime/README.md)，
其指标/诊断 trace、HTML/CSV 来自同一报告对象；联合导出还调用上述模型报告包。下述兼容入口继续读取历史格式。

`tilesight_for_tilelang.report` 读取已经产生的结果数据，计算诊断指标并输出报告。它不构建 TIR、不调用 TileSight、不运行 GPU，也不根据展示字段重新计算 latency。

## Python 用法

### Perfetto 模型周期视图

已有 source profile JSON 可以直接导出为 Perfetto 支持的 Chrome Trace JSON：

```python
import json
from pathlib import Path
from tilesight_for_tilelang.report import render_report_perfetto

payload = json.loads(Path("report.json").read_text(encoding="utf-8"))
render_report_perfetto(payload, "model-best.trace.json", scenario="best", iterations=4)
```

可视化工具：[Perfetto](https://ui.perfetto.dev)。本文仅说明本项目的导出接口与数据含义。
导出已有 JSON 不需要 GPU 或 TileSight 运行环境。也可用 `build_perfetto_trace(payload, ...)`
取得字典；文件导出沿用 `overwrite=False` 和原子发布。首版入口位于 `report`
包，接受 source profile v1 及 joint result v1 字典；独立 runtime 使用其自己的观测导出器。

每个文件只有一个循环及一个方案；多个循环时必须传入其 annotation ID：
`loop_id="periodic:..."`。`scenario="worst"` 单独导出 worst 起点和 II，
缺失时不回退到 best。`iterations` 是 1–32 的整数（默认 4），且不超过已知
循环轮数。repeat 0 等索引表示有限稳态重复示意，并非实际首轮、收尾或完整
grid 的每个 CTA 排程；不同循环/方案不共享时间原点。

source-pipeline 的新 `report_schedule` 出口可直接展示官方 witness，保留每个
排程节点 ID，即使多个节点来自同一个 source phase。只有一个来源时自动选择；
同时存在旧 loop 和新 schedule 时，用 `loop_id` 或 `schedule_id` 明确指定。
新出口的 `iterations` 以 combined period 为单位，并限制在连续的已验证窗口；
一个 period 可包含多个逻辑迭代。`best` / `worst` 指周期 witness，详情另列 native
实际选中的候选，两者不按名称混同。source-pipeline 依赖通过零时端点标记保留
真实 start/done 时间，工作归属取 `workload_owner`，零耗时工作不会被丢弃。
新 source-pipeline 图在显示边界把开始、结束量化到最近整数纳秒（半纳秒向上），
再写微秒时间字段，以避免解析器对很长小数的误读；详情保留原始模型秒值。

`model.phase_completion` 展示 phase 的模型完成区间，
`model.resource_service` 展示各资源的 offset/service 窗口。它们不是 GPU
线程或实测利用率。依赖箭头连接 k 到 k + iteration_distance；边界外端点
不显示，计数保存在 Model scope and evidence 详情。该详情同时包含模型版本、
假设、search_complete/search_incomplete/unknown 和覆盖范围。阶段记录保留
原始秒值、completion semantics 及依赖证据；phase ID 不冒充 Tile 操作。

JSON 时间单位是微秒，Perfetto 内部会量化到纳秒：极短模型 phase 可显示为
零宽，导出器不会拉长时间。模型 kernel 总延迟仅保留在说明中，不与局部周期
轴对齐。只有有限 phase 耗时而没有调度起点时，生成 metadata-only 文件；
不会通过累加耗时构造流水。旧 GQA replay 若缺少结构化出口，可重放正式模型
入口获得新 payload；是否可展示由排程证据决定。CSV 保留完整表格；HTML 只展示摘要和诊断，原始证据保存在单独 JSON 中。

实现与验证边界见 [设计](design/perfetto-model-report-20260914.md) 和
[验证记录](validation/perfetto-model-report-20260914.md)。

### HTML 和 CSV

```python
import json
from pathlib import Path
from tilesight_for_tilelang.report import render_report_html, render_report_tables

payload = json.loads(Path("report.json").read_text(encoding="utf-8"))
html_path = render_report_html(payload, "report.html")
tables_path = render_report_tables(payload, "report-tables")
```

从 Python 模型直接取得结果时，传入 `result.payload()`，不要把含有 TIR、TileSight 对象的现场模型对象交给报告包。`build_report_view_model(payload)` 返回 `contracts.report.ReportViewModel`；其中的 `ReportTable` 和时间线记录供 HTML/CSV 展示使用。Perfetto 导出器直接读取经过校验的 source payload，以保留视图中未包含的依赖和 best/worst 调度证据；它不重新建模。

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

本轮修改展示与诊断，不修改模型预测数值。扫描成功不等于 latency 已完整支持；请读取结果自身的 complete、incomplete、unsupported 或 failed 状态。

M5新增 `RuntimeResult` 及其payload的独立数据适配，使用相同 `render_report_html` / `render_report_tables` 输出。runtime表格单独展示请求、原始样本、统计与来源；HTML标为“实测证据”，不使用模型预测文案。not_run不产生测量行、不填零耗时，只有持续时间样本时不伪造phase时间线。旧CUPTI v1执行器仍未实现，默认占位只返回not_run；此旧入口展示显式数据，独立NCU采集使用本页顶部链接的v2入口。详见[runtime指南](runtime.md)。

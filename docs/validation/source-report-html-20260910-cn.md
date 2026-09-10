# Python/TIR 报告入口接入 HTML 与 CSV

## 修改范围

用户要求将现有网页报告接入当前正式分析入口。本次只修改结果展示与 CLI 导出，
不修改语义提取、工作量、缓存预测、成本模型或 TileSight 调度。

数据流：`SourceTileSightProfile / 保存的源分析 JSON → source_report_view →
ReportViewModel → 原有 HTML / CSV renderer`。

`render_report_html`、`render_report_tables`、`build_report_view_model` 接受原有报告
和源分析报告。旧报告仍使用原来的验证与映射。源报告独立验证结构和时间值，
拒绝非有限值、负耗时与汇总时间不一致；映射只复制已有结果，不重新分析。

CLI 增加 `--report-html`、`--report-tables`、`--overwrite-report`。
导出失败不覆盖已经成功保存的模型 JSON；输出路径冲突在分析前拒绝。

## 展示边界

- 展示模型 kernel 主体时间（不含 launch）、II、阶段耗时、资源服务时间、
  周期时间线、已有有限区域和波次结果。
- 周期资源下界不一定等于最终 II，不能把最大的下界直接标为实际瓶颈。
- 不根据 Phase 名称猜测原始 Tile 操作，也不根据服务时间反推命中率。
- 当前源 JSON 没有序列化的物理 grid、操作对应明细、缓存率、六类诊断，
  明确标成未提供或未执行。空结果不表示没有问题。
- 阶段时间不等于实测阶段时间；不同阶段可以重叠，不直接求和。
- 完整源 JSON 保留在折叠证据表中，CSV 导出目录附带同一份 JSON 与文件校验表。

## 验证

`python -m unittest tests.test_source_report_rendering tests.test_report_renderers -q`
通过 19 项测试，包括旧报告布局、HTML 转义、确定性导出、非完整报告、非法时间、
CLI 单次调用模型、输出冲突以及导出失败保留模型结果。

独立 Python 进程通过公开接口读取已冻结的 TileOps GEMM 源分析结果：

- case ID：`89fb6fdbc806d77f`
- M=N=K=8192，BF16，tile=128×128×64，stages=3。
- 最短周期对应 kernel 主体时间：2417.244441 µs。
- 输出：`artifacts/gemm-8192-source-report-20260910/report.html` 和 `tables/`。
- 本次复用此前结果，没有重新运行模型或 CUPTI。此前 CUPTI 中位数为
  2414.782500 µs，误差 +0.101953%；源报告不含运行时观测，因此网页没有将
  这组对照伪装为本次运行结果。

本次生成网页不调用旧分析路径，也不新增成本路由。

# M5 独立审阅：PASS

审阅日期：2026-09-11。审阅对象为隔离副本 `tilesight-for-tilelang-refactor-20260911`、分支 `refactor/central-contracts-20260911`，基于已审 M4 HEAD `f033ff09586b2b01c5604d3ed73a97f374ecd86b` 的 M5 暂存及新增文件。审阅期间生产内容已停止修改；本审阅只新增本文，不修改实现、fixtures 或历史 manifest，不创建提交。

结论：在已批准的 M5 范围内 PASS，未发现阻断问题。该结论覆盖工具职责迁移、原身份/比较定义中心化、来源清单路径更新，以及纯数据 runtime 合同、未执行占位和报告适配；不表示 runtime 执行器、GPU 测量或历史冻结扫描已通过验收。

## 实现与文档核对

- 已阅读 `implementation-plan.md`、`m5-evidence.md`、`m5-runtime-evidence.md`，及中文 `docs/tools.md`、`runtime.md`、`reporting.md`；同时核对 architecture/data-contracts 的 M5 增补。
- 九个旧工具均保留启动 wrapper，导入引用 canonical 模块。独立以 M4 Git 内容逐个进行 AST 比较：八个整文件在预期的 import、仓库根层级和 CUPTI worker 路径替换后完全一致；CUPTI 文件排除迁出定义及 import 后的全部可执行 AST 完全一致。未发现筛选、输入 recipe、捕获条件或异常处理变化。
- 13 个 workload/prediction/measurement 身份函数、两个统计/比较类及四个比较函数与 M4 的 19 个原定义 AST 一致。旧工具引用中心定义；报告和合同没有反向调用采集工具。pytest 捕获仍使用 bare plugin 名称，与配置持有同一模块状态。
- Stage-F 与 direct-store v4.1 清单指向存在的 canonical 定义及拆分依赖，旧摘要校验逻辑保留。清单更新表达新生产代码的来源，不把旧 manifest 转换为当前代码的证据。
- `RuntimeRequest` / `RuntimeResult` 使用独立 v1 schema，严格字段集合、受信 JSON 值和拥有的不可变集合。占位仅返回 `not_run/runtime_not_implemented`，不读取输入引用、查询设备、编译、启动进程、测量或调用模型。
- `complete` 只接受已有 CUPTI kernel-body 统计，保留原 11 个字段和原始 durations；校验样本数、有限正值、观察设备、sealed measurement identity，以及 workload/symbol/launch/UUID 关联。`require_request` 核对请求摘要、case/capture、scope、repeats 和显式指定的 UUID。合同并不独立审计 artifact 内容、run 或 measurement-contract 摘要来源；文档明确由未来采集方承担真实性与配置观察责任，此边界与本阶段占位目标一致。
- runtime adapter 不重新计算统计或误差，不把无测量转为零，也不从 duration 伪造 timeline。公共报告入口仅新增 runtime schema 分派；独立 runtime HTML 使用实测措辞并复用转义表格、CSS 和既有发布流程。原 source 报告文案和输出由冻结 oracle 验证。

## 独立执行的验证

显式使用本副本 `src`、仓库根及同级 `TileSight_author/src` 的 PYTHONPATH，仅运行限定 CPU 集合：

```text
python -m pytest -q
  tests/test_refactor_tool_boundaries.py
  tests/test_refactor_runtime_contracts.py
  tests/test_tileops_cupti_validation.py
  tests/test_large_tileops_bridge.py
  tests/test_source_report_rendering.py
  tests/test_refactor_report_boundaries.py
  tests/test_refactor_report_validation.py
110 passed, 18 subtests passed in 4.68s

python -m pytest -q tests/test_h200_direct_store_v4_1_inventory.py
  -k 'not test_saved_domain_diagnostic_is_reproducible'
24 passed, 1 deselected in 0.87s

python tools/refactor/check_baseline.py
8 oracle groups PASS; gqa_roundtrip=false
```

工具集合包含九个新旧模块引用身份、bare pytest 捕获状态、六个在临时目录执行的旧 CLI `--help`、19 个迁移定义 AST、producer 路径及固定 NCU 文件内容。runtime 集合包含冷导入边界和公共 HTML/CSV 的实际临时目录发布。冻结 oracle 覆盖 reports、typed_copy、minimal_bundle、finite_pipeline、synchronization、semantic_surfaces、call_descriptors、handler_registrations。

另独立确认 `git diff HEAD -- tests/fixtures tools/ncu_gqa_fa3_20260911` 为空。没有重跑 GQA 大图、全仓测试、Stage-F 历史失败整组、GPU、nsys、远端扫描或主目录操作，也未合并 GELU/CTA 实验。

## 已知历史限制

Stage-F registry snapshot drift 的冻结基线代表复现采用 `m5-evidence.md` 已记录的证据，本次没有重复执行或修改旧 snapshot。direct-store v4.1 的历史 `formal P3 analyzer source differs from frozen evidence` 用例明确 deselect；独立确认其两个 analyzer 文件相对 M4 HEAD 和 `2357b769` 都无 diff，其余 24 项通过。本 PASS 不将这些历史门槛失败记成通过，也不以刷新历史摘要绕过它们。

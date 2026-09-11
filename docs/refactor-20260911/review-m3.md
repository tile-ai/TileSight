# M3 独立审阅：PASS

日期：2026-09-11。独立会话：`review_m3_model`。受审对象为正式副本 `tilesight-for-tilelang-refactor-20260911`、分支 `refactor/central-contracts-20260911`，已审 M2 提交 `b4e34d9db782813f26e5d3cee400628a7b414ab3` 上的 M3 工作树候选；行为基线仍是 M0 `2357b769`。

结论：本阶段未发现阻断问题，可以提交 M3 并进入 M4。审阅只写入本文，没有修改生产代码、fixtures、主目录、实验目录或远端。此 PASS 不代表 M4–M6、全仓 inventory、完整模型 latency 或 GPU 精度已验收。

## 独立核对

- 55 个模型模块实际迁入编排、查询、数量、Work、图、lowering 和 TileSight backend 等子域；原路径为同一 canonical module 的兼容别名，不保留第二份算法。边界测试的 18 个冷进程覆盖 9 对模块的两个导入顺序，均为同一模块对象。
- 旧 lowering/backend package 保留自己的模块与路径，避免子模块重复执行。额外独立检查两个 package 的全部公开导出：lowering 139 项、backend 46 项均与对应新 package 为同一对象，且两边 `__all__` 相同。
- 独立以 M2 HEAD 原文件为对照，检查上述 55 个模块的顶层 class/function：仅归一化 import 节点后，589 个定义体完全相同，无遗漏；唯二差异为校准 pack 定位函数。读取两处实现并结合定位测试，确认只调整新增目录层级对应的父目录索引，保留 checkout、安装 share、sys.prefix 候选顺序。真实 wheel 安装验收仍属 M6。
- 纯 cache 输入/证据、数量值和 native/periodic/composite/有限调度记录进入 contracts；持有现场 DAG、Timing、cache problem 的 wrapper 仍归 model。对 cache、results 和新增 inputs 中自身定义的 80 个 dataclass 额外执行 `get_type_hints`，全部成功。
- contracts 静态依赖及冷导入测试通过。额外解析 model 全部 import（包括相对导入）后，没有发现 renderer 或 CLI 依赖；模型 artifact 校验和结果组装在 model，不把它们误归为 HTML 渲染。
- 诊断 scanner 新增的两个 graph factory canonical 符号从原政策行派生，没有第二份诊断规则。没有据此声称全仓 inventory 已通过。
- 已读执行计划、进度、M2 review、M3 实施证据和架构/数据指南。数据指南首段一处旧阶段描述已反馈实施方并确认修正为“模型编排已迁入、M3 候选待审”；其余阶段范围与当前代码一致。

## 独立执行证据

Python 3.14，显式本副本 `PYTHONPATH=src`，只读同级 `TileSight_author` 作为 `TILESIGHT_SOURCE_ROOT`；禁用 bytecode 与 pytest cache，不运行 GPU。

```text
python -X utf8 tools/refactor/check_baseline.py --with-gqa
PASS：8 组冻结 oracle；172-phase GQA strict decode/reencode

python -X utf8 tools/refactor/compare_gqa_model.py
PASS：2357b769 与当前实现的完整 GQA Work、operation cost payload 逐值相等
Work: dd1ce671eaf693abbb1c70ddab0bb665be2c0b79b832f71196b4f35aa8d7a7c9
operation: 18c89b96f4d357d0102ea6911465aed2797c5bb12c3f6fb0a135dd5767ad07d7

python -X utf8 -m pytest -q -p no:cacheprovider tests/test_refactor_contract_boundaries.py tests/test_refactor_semantics_boundaries.py tests/test_refactor_model_boundaries.py tests/test_source_pipeline_contracts.py tests/test_source_work_counts.py tests/test_source_pipeline_quantity_context.py tests/test_workload_values.py --tb=short
78 passed, 3 skipped

python -X utf8 -m pytest -q -p no:cacheprovider tests/test_cache_projection_contracts.py -k 'phase_memory_services_scale_once_by_active_sms or unequal_demands_fail_closed_without_frequency_contract or generic_pointwise_projection_distinguishes_streaming_and_broadcast or generic_periodic_axis_is_not_counted_in_per_request_payload' --tb=short
4 passed, 17 deselected
```

三个冻结 JSON 的原始 SHA256 与 M0/M2 记录一致；相对 M0 的 `tests/fixtures/` 和固定 `tools/ncu_gqa_fa3_20260911/` 无 Git diff。`git diff --check` 通过；仅有 Git 的 LF/CRLF 提示。没有刷新 expected、历史 manifest 或混入 CTA/GELU 实验。

## 验收限制与后续责任

本次独立执行共 82 tests 通过、3 skipped；跳过不计执行通过。实施方另报的 work/report 98 passed、41 skipped、107 subtests 未在本审阅重跑，不冒充独立结果。大图 cache 扩展验证此前未完成，本次按限定范围没有重启，只执行上述四个小规模 cache 测试。

GQA 对账证明捕获输入的 Work 与 operation cost 不变，不是 GPU 测量或完整 latency 验收。历史 inventory/source-manifest 限制及 M5 producer 路径清理仍保留；不得用本阶段 PASS 代替 M4 报告隔离、M5 工具/runtime 合同或 M6 文档与 wheel 的独立审阅。提交时将进度和当前文档的 M3 待审状态更新为已审，并保留这些限制。

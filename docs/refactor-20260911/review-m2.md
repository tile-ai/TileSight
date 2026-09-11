# M2 独立审阅：PASS

日期：2026-09-11。独立会话：`review_m2_semantics`。受审对象为正式副本 `tilesight-for-tilelang-refactor-20260911`、分支 `refactor/central-contracts-20260911`，M1 父提交 `b650b440ee616c129e5bc40c140408c973ac73d2` 上的 M2 工作树候选；行为基线仍是 M0 `2357b769`，不是旧 study。

结论：本阶段未发现阻断问题，可以提交 M2 并进入 M3。审阅没有修改生产代码、fixtures、主目录、实验分支或远端；唯一交付写入是本文。此结论不代表 M3–M6、全仓 inventory、完整 latency 或 GPU 精度已验收。

## 实际发现

- 前端和语义实现已实际迁入 `model/frontend/`、`model/semantics/`，旧模块为同一实现的模块别名，不是复制实现。独立运行 22 个冷启动进程，覆盖 11 对新旧模块及两个导入顺序，模块对象和可变模块状态均相同。
- 映射格式、调用身份和注册快照类型位于 `contracts/semantics/`、`contracts/identity/`；生产 surface 表、已接受上下文、descriptor 派生和 handler 注册各有单一位置。维护 catalog 仍是消费者，没有新增第二份 effect 生产规则。合同全包的静态依赖与冷导入 gate 通过，没有 model 或可选 GPU 依赖回边。
- 对本阶段涉及的 11 个旧模块，独立比较原顶层 class/function 与当前权威定义：仅归一化移位后的 import 节点后，129 个定义体相同。唯一不同的原函数是 `registered_semantic_tileop_handlers`：内置函数的公开符号保留可解析旧路径，真实 `__module__` 保持新路径。检查实际实现及测试，确认外部 handler 不被改写。这是明确的兼容层策略，不是伪造函数来源。
- 独立复核得到 67 个 surface，surface、context、默认 registry、extern catalog 和示例 kernel identity 的五个摘要均与 `m2-semantic-catalog-evidence.md` 一致；冻结 oracle 的调用描述和真实 handler 快照也完全一致。
- 诊断 scanner 从原 factory policy 行派生 canonical 路径，不复制独立参数政策。限定测试验证旧/新 Diagnostic 与 `_error` 导入均能产出 resolved 观察；另两个 live-registry/source-less scanner 测试通过。没有把这几个测试描述为全仓 inventory 通过。
- 已阅读执行计划、进度、M1 review、两份 M2 证据和当前架构/数据/语义指南。文档的实际目录、旧符号策略、上下文与 operand 规则区别、后续阶段边界均与当前实现一致。

## 独立执行证据

Python 3.14，显式本副本 `PYTHONPATH=src`，只读同级 `TileSight_author` 作为 `TILESIGHT_SOURCE_ROOT`；禁用 bytecode 和 pytest cache，不运行 GPU。

```text
python -X utf8 tools/refactor/check_baseline.py --with-gqa
PASS：8 组冻结 oracle；172-phase GQA strict decode/reencode

python -X utf8 -m pytest -q -p no:cacheprovider tests/test_refactor_contract_boundaries.py tests/test_refactor_semantics_boundaries.py tests/test_call_semantics_stageb.py tests/test_entry.py tests/test_tileops_entry_provider_v2.py tests/test_vnext_phase1_semantic.py tests/test_semantic_values.py tests/test_typed_copy_conversion.py tests/test_source_report_rendering.py --tb=short
96 passed, 16 skipped

python -X utf8 -m pytest -q -p no:cacheprovider tests/test_catalog_inventory_b1.py -k 'semantic_inspection_is_generated_from_the_live_registry or source_less_live_objects_are_partial_not_escaped' --tb=short
2 passed, 16 deselected
```

16 个依赖相关跳过不计为语义执行通过；上述定义体、导入身份和冻结数据对照是补充证据，也不替代真实 TIR 环境验收。GQA 检查证明 codec 等价，不是完整模型 latency 测量。

三个冻结 JSON 的原始 SHA256 与 M0/M1 review 一致；相对 M0 的 `tests/fixtures/` 和固定 `tools/ncu_gqa_fa3_20260911/` 无 Git diff；`git diff --check` 通过。没有重录 expected 或修改历史 manifest。

## 非阻断后续责任

1. M1 未完成的长 inventory gate 本次按限定范围未重复运行，仍不能宣称全仓 inventory 全绿。M3/M5 移动更多实现时，应继续核对 scanner canonical 符号和真实 producer 文件清单，尤其已记录的 stagef 旧 `contracts.py` 路径。
2. R1 历史候选 manifest 摘要失败已有实施方在 M0 冻结代码复现的记录。本审阅没有重新执行该历史失败节点，不将其写为独立复现或已修复。
3. 阶段提交时更新进度中的 M2 待审状态及 scanner 待办文字；保留历史失败、跳过和范围限制。M3–M6 尚未完成，不能以本次 PASS 代替后续独立审阅。

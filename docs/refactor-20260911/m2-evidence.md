# M2 前端与语义映射实施证据

状态：独立session已审阅PASS，见 [review-m2.md](review-m2.md)。M1父提交为 `b650b440ee616c129e5bc40c140408c973ac73d2`，行为oracle仍固定M0 `2357b769`。

## 实际文件与边界

- 原entry/ir_utils/tilelang_compat/source_normalization/_tileops.entry_provider移至 `model/frontend/{entry,ir,compat,normalization,tileops}.py`。
- 原semantic_extractor/semantic_literals/semantic_handler_registry移至 `model/semantics/{extract,literals,registry}.py`。所有旧模块均alias至实际模块，保留状态与monkeypatch行为。
- 映射表、上下文、默认descriptor派生与注册分离；格式在 `contracts/semantics/`，生产表在 `model/semantics/catalog/`，详见 [当前语义指南](../semantic-mapping.md)。原control-kind字段表只是搬入catalog/control，不增加第二套effect定义。
- provider描述、入口证据及normalize记录迁至 `contracts/source/`；持有builder/PrimFunc的候选仍留模型前端。CompiledKernelKey及入口尝试身份从旧coverage合同抽到 `contracts/identity/`；其余coverage记录不扩大迁移。
- 维护catalog/tilelang保留在维护层，不作为第二套生产effects注册。诊断scanner从原factory policy派生canonical符号别名；新增限定测试证明旧新factory导入都能扫描。

内置handler的公开implementation_symbol仍是历史可解析路径，函数真实__module__是新实现路径；外部handler不重命名。该差异有显式测试，不通过伪造函数来源保持快照。

## 本阶段验证

使用本地Python3.14、显式 `PYTHONPATH=src` 及只读同级 `TILESIGHT_SOURCE_ROOT=../TileSight_author`，不运行GPU或远端。

```powershell
python -X utf8 tools/refactor/check_baseline.py --with-gqa
python -X utf8 -m pytest -q tests/test_refactor_contract_boundaries.py tests/test_refactor_semantics_boundaries.py tests/test_call_semantics_stageb.py tests/test_entry.py tests/test_tileops_entry_provider_v2.py tests/test_vnext_phase1_semantic.py tests/test_semantic_values.py tests/test_typed_copy_conversion.py tests/test_source_report_rendering.py --tb=short
python -X utf8 -m pytest -q tests/test_catalog_inventory_b1.py -k 'semantic_inspection_is_generated_from_the_live_registry or source_less_live_objects_are_partial_not_escaped' --tb=short
```

依次为8组oracle+172-phase GQA PASS；96 passed/16 skipped；2 passed/16 deselected。部分TIR测试因本环境缺少对应依赖跳过，不把它们描述成实际执行通过。定向scanner不是全仓inventory。

首批entry/语义测试52 passed/16 skipped，另1个R1历史候选manifest摘要失败。相同节点经 `python -X utf8 tools/refactor/run_frozen_tests.py -- pytest -q tests/test_tileops_entry_provider_r1.py::test_r1_candidate_is_deterministic_and_split_aware --tb=no` 在2357b769复现。未修改历史manifest或fixture。

映射子任务的逐定义/摘要证据另见 [m2-semantic-catalog-evidence.md](m2-semantic-catalog-evidence.md)。`tests/fixtures/`及固定NCU4文件无diff，`git diff --check`通过。新增现行文档 `docs/semantic-mapping.md`，并同步架构和数据格式指南。README/生产编排/图/Work/backend/report/runtime/tools仍按后续阶段执行。

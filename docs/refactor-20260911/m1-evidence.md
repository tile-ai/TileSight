# M1 类型与校验分层实施证据

状态：独立 session 已审阅 PASS，见 [review-m1.md](review-m1.md)。行为基线始终为 `2357b7691f130e8fe62515c1b67d3db6470d9521`；M1只保存本地阶段历史，不修改主目录或发布远端。

## 迁移内容

`contracts.py` 改为包。基础数据、JSON helper、结果类型、报告视图、Work/请求/拓扑、source分区/区域/实例/同步/数量/工作量记录、operation/memory成本证据成为 contracts 下的唯一类型定义。vNext按 common/semantic/physical/graph/bundle 拆分，详见[当前数据指南](../data-contracts.md)。

旧模块转发至同一对象。算法保留原处，只有原 contracts 的 Git 来源读取移到 `model/provenance.py`；依赖 projector 的完整模型后置校验移至 `model/validation/`，严格 bundle codec 移至 `model/codec.py`。纯数据层不导入模型、报告或第三方执行库。live SourceDAG/profile/TileSight Timing wrapper 没有伪装成跨模块数据合同。

机械脚本 `tools/refactor/migrate_{foundation,work_contracts,source_results,vnext}.py` 保存了拆分方式，是一次性迁移记录，不能在已迁移树上反复运行；不是用户安装步骤。

## 验证

Windows CPU环境，Python 3.14；显式设置本副本 `src` 的 PYTHONPATH，`TILESIGHT_SOURCE_ROOT` 指向只读同级 `TileSight_author`。未调用 GPU 或远端。

```powershell
$env:PYTHONPATH=(Join-Path (Get-Location) 'src')
$env:TILESIGHT_SOURCE_ROOT=(Resolve-Path '..\TileSight_author').Path
python -X utf8 tools/refactor/check_baseline.py --with-gqa
python -X utf8 -m pytest -q tests/test_refactor_contract_boundaries.py tests/test_typed_copy_conversion.py tests/test_tileops_entry_provider_v2.py tests/test_source_report_rendering.py tests/test_source_pipeline.py tests/test_source_pipeline_periodic.py
python -X utf8 -m pytest -q tests/test_source_pipeline_contracts.py tests/test_source_work_counts.py
python -X utf8 -m pytest -q tests/test_dag_lowering_stage0_contract.py tests/test_dag_lowering_stage2_contracts.py tests/test_dag_lowering_stage3_topology.py tests/test_dag_lowering_stage4_work.py tests/test_dag_lowering_stage4_readiness.py tests/test_source_synchronization.py tests/test_model_performance_report_contracts.py tests/test_report_renderers.py
```

结果依次为：8组冻结oracle + 172-phase GQA严格往返PASS；59 passed；19 passed；109 passed、41 skipped、107 subtests passed。不要将各组与schema组简单相加，可能包含重复测试。schema定义体、104 exports、69 codec类型及旧失败证据见 [m1-schema-evidence.md](m1-schema-evidence.md)。

大合跑曾产生18失败和3错误：其中一个是新增测试引用了不存在的旧类名，现已修正为真实的 `AdapterProfileReport`；另1失败和3错误来自旧lowering测试先加载了不同TileSight checkout，分进程后source模型19项通过。10个cache fixture摘要失败在冻结生产代码中复现；6个quantity context失败则没有在基线复现，确认是迁移引入的旧codec monkeypatch不再作用于函数globals。现将旧codec改为model.codec的同一模块别名，既保留唯一实现也保留旧引用行为。修正后quantity context及新schema边界为9 passed、69 subtests；冻结oracle再次全部通过，fixture未改。

```powershell
python -X utf8 tools/refactor/run_frozen_tests.py -- pytest -q tests/test_source_pipeline_quantity_context.py tests/test_memory_analysis_contracts.py --tb=no
```

工具只从冻结Git对象内存加载旧生产模块，禁止回落到当前代码；不checkout、不改fixture。immutable oracle、真实GQA fixture、固定NCU4文件均无diff。文档同时新增 `docs/architecture.md` 和 `docs/data-contracts.md`；README完整重写、语义注册最终路径与runtime合同仍按后续阶段实施。

上述冻结命令结果为10 failed、8 passed（quantity 6项全部通过，cache 2通过/10失败），用于明确区分既有失败与迁移缺陷，不宣称所有扩展测试全绿。

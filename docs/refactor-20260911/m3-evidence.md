# M3 模型编排、图与后端实施证据

状态：独立session已审阅PASS，见 [review-m3.md](review-m3.md)。父提交 `b4e34d9db782813f26e5d3cee400628a7b414ab3` 为已审M2；数值与数据基线仍固定 `2357b769`，没有合入CTA/GELU实验。

## 实际迁移

55个模型模块迁入 `model/api.py`、`analysis.py`、`bundle_api.py`、`frontend/`、`queries/`、`graph/`、`values/`、`work/`、`lowering/`、`backends/tilesight/`、`result_adapter.py`及`validation/profile.py`。机械映射见 `tools/refactor/migrate_model_core.py`；每个旧模块alias同一canonical module，旧backend/lowering package保留自己的路径并转发导出，避免子模块被不同名字重复执行。

可序列化cache架构/参数/策略及流量证据迁入 `contracts/cache/{common,inputs,evidence}.py`；数量、具体输入值和错误数据在 `contracts/source/inputs.py`。native/periodic/composite/finite pipeline的纯证据在 `contracts/results/`。带现场DAG、Timing、cache problem的wrapper留model，不假装纯合同。模型输出组装及完整旧artifact校验归model，HTML/CSV尚待M4。

两处校准pack定位的 `__file__`父目录索引增加一层，保留原checkout、安装share、sys.prefix三候选顺序和对应绝对路径。诊断scanner从同一policy补graph factory canonical符号，不另建诊断规则。上述属于搬目录必要的边界改动，不改变模型算法或数值。

## 已执行验证

本地CPU Python3.14；PYTHONPATH显式指向本副本src，官方模型测试使用只读 `TILESIGHT_SOURCE_ROOT=../TileSight_author`。不编译或运行GPU，不碰live扫描。

```powershell
python -X utf8 tools/refactor/check_baseline.py --with-gqa
python -X utf8 tools/refactor/compare_gqa_model.py
```

第一项8组oracle和172-phase GQA严格往返PASS。第二项分别在固定2357b769内存加载和当前代码的新进程上运行同一真实GQA bundle，完整Work与operation cost payload逐值相等（不是只比摘要）：Work摘要 `dd1ce671eaf693abbb1c70ddab0bb665be2c0b79b832f71196b4f35aa8d7a7c9`，operation摘要 `18c89b96f4d357d0102ea6911465aed2797c5bb12c3f6fb0a135dd5767ad07d7`。

最初尝试同时比较大图cache，耗时较长，已停止自己的两个CPU验证进程，**未完成、不计PASS**。最终可复用脚本只比较Work和计算成本，每个子进程60秒上限；cache另用以下小规模测试。没有删除文件、刷新expected或把未完成测试称为通过。

```powershell
python -X utf8 -m pytest -q tests/test_source_pipeline_contracts.py tests/test_source_work_counts.py tests/test_source_pipeline_quantity_context.py tests/test_workload_values.py --tb=short
python -X utf8 -m pytest -q tests/test_cache_projection_contracts.py -k 'phase_memory_services_scale_once_by_active_sms or unequal_demands_fail_closed_without_frequency_contract or generic_pointwise_projection_distinguishes_streaming_and_broadcast or generic_periodic_axis_is_not_counted_in_per_request_payload' --tb=short
python -X utf8 -m pytest -q tests/test_dag_lowering_stage0_contract.py tests/test_dag_lowering_stage2_contracts.py tests/test_dag_lowering_stage3_topology.py tests/test_dag_lowering_stage4_work.py tests/test_dag_lowering_stage4_readiness.py tests/test_model_performance_report_contracts.py tests/test_report_renderers.py --tb=short
```

依次44 passed/3 skipped；4 passed/17 deselected；98 passed/41 skipped/107 subtests。source/core第一批85项通过；某次把旧lowering测试和官方source测试混进同一进程，再次出现两个不同TileSight checkout的预加载冲突，分进程后上述source模型组通过。未改动来源保护逻辑以容忍外部模块混用。

新增 `tests/test_refactor_model_boundaries.py` 检查旧新子模块双导入顺序、校准文件实际定位及model无renderer/CLI依赖；与contracts/M2边界测试合跑34 passed（其中18个冷进程检查子模块身份）。阶段没有全仓扫描或新的全仓inventory结论。当前架构和数据指南随真实代码更新，README与团队迁移总说明留M6统一验收。

提交补记：暂存新文件后检查发现8个新contracts文件各有一个多余EOF空行，此前未暂存diff检查未覆盖它们。M3提交后以纯格式跟进提交删除这些空行，未改变定义体或输出；后续阶段在提交前检查暂存diff并显式停止于错误。

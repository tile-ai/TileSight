# 现有调用与目标映射

此表表示迁移设计，不表示已经移动生产文件。路径均相对于 `src/tilesight_for_tilelang/`。

| 当前权威/消费者 | 目标所有者 | 处理方式 |
|---|---|---|
| `entry.py`, `_tileops/entry_provider.py`, source_profile 中 factory 入口 | `model/frontend/entry.py`, `model/frontend/tileops.py` | 保留产品入口身份/参数/PrimFunc 选择逻辑 |
| `tilelang_compat.py`, `ir_utils.py`, `source_normalization.py` | `model/frontend/` | TVM/TileLang 边界与规范化证据 |
| `semantic_extractor.py` | `model/semantics/extract.py` | 正式source遍历/解码算法，schema 不在实现文件重复 |
| `tilelang_decoder.py`, `decoder_registry.py` | 冻结legacy decoder路径（M0白名单决定保留） | 与新semantic handler注册分开，不合并为双权威；只按source可达性退出 |
| `semantic_callees.CallSurface` | `contracts/semantics/mapping.py` | 唯一 mapping schema |
| `semantic_callees` builtins, `call_match_catalog`, `catalog/tilelang` | `model/semantics/catalog/` | 集中版本化 callee/operand/effect 定义；按语义面拆模块 |
| `semantic_handler_registry`, `call_semantics` registry 部分 | `model/semantics/registry.py`, `resolution.py` | handler 分派与匹配行为；读取同一 mapping catalog |
| `call_semantics` descriptor、guard、occurrence 类型 | `contracts/semantics/calls.py` | 分离数据与注册执行；保留上下文匹配身份 |
| `vnext_schema` KernelPlan/SemanticProgramTree 与各种 fact | `contracts/semantics/{tree,operations,values,memory,control}.py` | 从原定义搬迁，不重构第二份树 |
| `vnext_schema` actors/phases/dependencies/carries/periodic/graph | `contracts/graph/{actors,phases,edges,regions,periodic}.py` | 唯一静态 phase 图；保留所有来源 ID |
| `source_pipeline`, `source_pipeline_data`, `source_synchronization` 中数据类 | `contracts/graph/{instances,synchronization,proofs}.py` | 有限/周期实例是静态图的投影，引用原 phase/access ID |
| 上述文件的算法及 `schedule_resolver`, `*_projector`, `source_regions` | `model/graph/` | 建图/判定/投影；quantity_context 是执行期上下文，不强塞 JSON |
| `semantic_values`, `phase_facts`, `source_semantics` | `model/queries/` | 可重建只读索引，非权威事实副本 |
| `semantic_order` 的纯 region 关系与 phase 来源查询 | `contracts/relations.py` | schema validator 已依赖；保持纯结构查询，避免 contracts→model 回边 |
| `models.Diagnostic/FactSource/_FrozenJsonMap` | `contracts/{diagnostics,provenance,json_values}.py` | 被 source schema 传递使用的基础数据结构同步迁移 |
| 原 `contracts.py` helpers | `contracts/codec/` 及 `model/provenance.py` | 单 MR 模块替换包；纯 digest 与 git 环境查询分开 |
| `workload_values`, `source_value_analysis`, `source_work` | `model/values/`, `model/work/` | 数量绑定与一次计数；契约类搬 contracts/work.py |
| `vnext_schema` physical/compiled 类型 | `contracts/physical/` | source 必需引用保留；只服务旧路径的独立定义不强制迁移 |
| `vnext_schema` 类型/枚举/有限数值/ID唯一/引用存在/树无环/内部一致性 | `contracts/validation/` | 不重跑projector的纯合同校验 |
| `vnext_schema` action_semantic_regions / phase origins / actor binding / branch partition / access relation / region ownership / periodic / dependency / state / carry / buffer / hints / resource order重算校验 | `model/validation/{semantic,graph,physical}.py` | 调既有projector的canonical projection与completeness后置条件，不复制算法进contracts |
| `validate_vnext_bundle`, `require_valid_vnext_bundle` 聚合入口 | `model/validation/bundle.py` | 顺序调用contracts结构校验和model后置校验；纯codec解码只调用前者 |
| `AnalysisPlanBundle`, `vnext_codec`, `serialization` | `contracts/bundle.py`, `contracts/codec/` | bundle composition 与版本/迁移/引用校验唯一 |
| `source_dag.SourceDAG`, `SourceDAGAssessment` | `model/analysis.py` / `contracts/model/assessment.py` | live wrapper 与可序列化 assessment 分开 |
| `backends/tilesight_h200/*`, source lowering helper | `model/backends/tilesight/` | TileSight input translation、costs、schedule 调用；外部对象仅此层 |
| `source_profile.SourceTileSightProfile.payload`, backend projections | `contracts/model/result.py`, `model/result_adapter.py` | 结果字段/codec 中心化；生产者做输出转换 |
| `source_profile.profile_source_*` | `model/api.py` | 编排调用，共享 source JSON 版本常量 |
| `report_view` dataclasses | `contracts/report/{document,table,timeline}.py` | 唯一表单数据结构，表格矩形与列唯一在此校验 |
| `source_report_view`, `report_view` 映射 | `report/adapters/{model,runtime}.py` | 映射已验证结果；旧格式只按批准白名单支持 |
| `report_renderers`, `report_html`, `cli_render` | `report/{renderers,html,cli}.py` | 渲染与写盘，公开入口依赖契约 |
| `cli_contracts` 的 atomic_write/canonical_json | `report/io.py` / `contracts/codec/json.py` | 消除 renderer→CLI 反向依赖 |
| `tools/*cupti*`, `experiments/drivers`, harnesses | 现阶段 `tools/capture`, `experiments` | 不承诺 runtime 生产实现；将来消费者适配 RuntimeResult |
| `tools` scan/inventory/pytest plugins/summary | `tools/{inventory,cases,scan,compare}` | 调度/实验，公开 model/report API，比较规则读中心契约 |
| `catalog/inventory` | `tools/inventory` 中的扫描执行；被模型使用的 capability/catalog 留 model | 按实际 import 图拆，不整目录盲搬 |
| `compiler`, `physical_extractors`, `legacy_projector`, `gemm_*`, old public/model contracts | 冻结 legacy 发布或仅保留 source 传递依赖 | 跟踪可达性后决定；kernel family 名不进入新架构路由 |

正式 source 调用链：`source_cli` → `source_profile.profile_source_file` → `entry.resolve_kernel_entry` → `profile_source_primfunc` → `source_dag.build_source_dag` → normalization → `vnext_api.analyze_semantic_primfunc_vnext` → semantic extraction/schedule → value preparation 与 binding → backend memory/operation/periodic/native/composite → profile payload → `source_report_view` → shared tables/HTML。

兼容路径：`api.profile/profile_primfunc` → `vnext_api` 编译/物理/lowering/旧 AdapterProfileReport。这里的 orchestration 是兼容范围，语义提取核心却被 source 复用；将两者拆开是删除旧接口的前置条件。

## CUPTI 字段向未来 runtime 合同的来源映射

以下均来自 `tools/tileops_cupti_validation.py`，本阶段只冻结映射，不实现适配器或改身份算法。

| 当前字段/生成函数 | 未来字段 | 约束 |
|---|---|---|
| CuptiKernelStatistics.durations_s / instances | RuntimeResult.samples.duration_s / sample_count | trace为canonical；严格正有限数，不从summary重建 |
| kernel_name / summary identity & count检查 | RuntimeResult.launch.exact_symbol / validation | summary只验身份/数量 |
| launch_signature (grid/block/register/static/dynamic shared memory) | RuntimeResult.launch.signature | 原字段及字符串值保留，必须全样本一致 |
| mean_s/median_s/p10_s/p90_s/minimum_s/maximum_s/standard_deviation_s | RuntimeResult.statistics | 保留原线性百分位/pstdev方法，与samples可重建 |
| build_stable_workload_identity 的 kernel_class/test_id/resolved_specialization/kernel_config/call_arguments/semantic_entry_identity/gpu_target | KernelIdentity.legacy_workload_v2 与 digest | 保留原seal；kernel_class仅身份/覆盖，不参与模型分类 |
| build_prediction_identity: workload digest/adapter_revision/tilesight_revision/calibration_digest/model_request_digest | ModelResult.provenance.prediction_identity | 与稳定workload身份分开，模型变更不伪造新实测 |
| build_measurement_evidence_identity: workload digest/compiled_kernel_identity/exact_cuda_symbol/launch_signature/gpu_uuid/measurement_contract_digest/run_digest | RuntimeResult.provenance.measurement_identity | exact lowered symbol必需；artifact/run/session关联，不替换为模型identity |
| measurement_contract + capture session/原artifact清单 | RuntimeRequest.capture_config + RuntimeResult.capture/evidence_refs | 时间范围、采样政策、session去重与原始artifact摘要全部保留 |

不能只用显示kernel_id连接模型与实测；统一使用稳定workload identity，prediction与measurement identity各自绑定版本和证据。新增通用KernelIdentity通过版本化adapter包住现有身份，M0以前不改已有v2 digest算法。

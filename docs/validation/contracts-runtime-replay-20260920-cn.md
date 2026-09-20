# Contracts S4.4：既有真实 runtime 观测只读回放

## 结论与边界

截至本记录，五个真实 NCU 观测在基线 `95d0ab3` 与 contracts 候选均通过原始身份检查，实际联合重算均为 `complete`，`applied_execution`、`applied_memory` 均为 `true`。独立 runtime 报告及历史联合报告重新渲染逐字节一致。新联合报告存在身份字段及派生摘要差异，尚未完成所有派生关系证明，**不据此宣布 S4.4 最终 PASS**。

本次没有 NCU/CUPTI 新采集，没有改观测、receipt、原入口文件或产品/测试；没有跳过产品身份检查，也没有为比较设置路径、时间戳或 digest 归一化规则。原观测 `status=partial`（部分指标缺失），不将其描述为完整指标采集。历史 joint 渲染与实际 fresh joint 重算分别统计，未用 synthetic 合同测试替代真实回放。

## 环境、输入与入口

- 183 任务根：`/home/ang.gao/tilesight-preview-20260920-r29R3c`。
- 基线目录：任务根下 `baseline`；候选目录：`contracts-checkout`，均只读使用。
- Python：`/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`；TileLang `0.1.12`。
- 正式 TileSight：`/home/ang.gao/tilesight-official-clean-48e4158-sw7etf/TileSight_author`，Git HEAD 严格断言为 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，未使用 preview。
- 环境：`PYTHONPATH=src:runtime/src:.`、`PYTHONDONTWRITEBYTECODE=1`、`CUDA_VISIBLE_DEVICES=`、`TILELANG_DISABLE_CACHE=1`、`TILESIGHT_SOURCE_ROOT` 指向上述正式版本。
- 观测根：`/home/ang.gao/explicit-cases-ncu-20260915-ymzlZjH7`，各 case 的 `capture/observation.json`，并保留原 CSV、NCU rep、metric query 和 driver receipt。
- 所有 case 继续使用观测中原入口 `.../explicit-cases-ncu-20260915-ymzlZjH7/entry.py:source_case`，原文件 SHA256 `5ca6c926a792a605345172b520b5fbc601d071b3bd101d90999b17a8a8bbb0f1`。工厂参数由原 manifest 提供，未改写路径或参数来匹配身份。

调用正式 `contracts.validate_observation`、`source_identity.verify_receipt`，逐个检查声明 artifact 的存在、原字节 SHA256 和大小；再调用 `report.build_report/export_report` 生成独立报告。`joint.prepare_manifest` 的 `identity_view` 与原观测逐字段比较；全部匹配后才调用正式 `joint.run_joint`，随后导出联合报告。结束后再次检查原 observation 文件字节不变。

## 五例原始比较

每例导出独立 runtime 7 个文件、历史 joint 重渲染 36 个文件、fresh joint 37 个文件，覆盖 JSON、CSV、HTML 和 Perfetto JSON。数字表示原字节完全相同文件数／总数，不是容差或摘要白名单结果。

| Case | 独立 runtime | 历史 joint 重渲染 | Fresh joint | Fresh joint.json 差异叶数 |
|---|---:|---:|---:|---:|
| gemm-ws-f16-8192 | 7/7 | 36/36 | 18/37 | 352 |
| gqa-ws-f16-s8192-h16-kv4-d128 | 7/7 | 36/36 | 17/37 | 946 |
| sum-simple-f16-8192x8192 | 7/7 | 36/36 | 29/37 | 15 |
| gelu-regcopy-bf16-67108864 | 7/7 | 36/36 | 29/37 | 36 |
| groupnorm-affine-f16-m8192-d256 | 7/7 | 36/36 | 29/37 | 26 |

五例 receipt、artifacts、原入口 SHA 与产品稳定身份检查均通过；两版本均完成 fresh joint，不存在跨 checkout 身份阻断。原始 observation 字节均未改变。

对完整 `joint.json` 及全部不同 JSON 报告逐叶比较，没有数值、布尔、null、类型、列表长度或字段增删差异。所有差异均为字符串值，具体路径、前值、后值完整保存在 `runtime-replay-comparison.json`；这项统计不是把字符串差异视为合法。

`baseline.results`、`baseline.execution_region_plan`、`baseline.work_observability`、`baseline.source_binding_context`、`baseline.source_normalization` 五例均整体相等；`selection`、`baseline_memory`、状态及应用标志也均整体相等。Sum、GELU、GroupNorm 的整个 `joint` 子树完全相等。GEMM/GQA 的联合 Timing、II、latency、work 数量、phase 时间、依赖端点及资源数值均无变化，其已发现差异在身份字段。

原始整数／浮点叶数分别为：GEMM 1,530,037／18,490；GQA 2,175,002／31,253；Sum 329／352；GELU 312／299；GroupNorm 371／537，均逐值精确相等，未使用误差阈值。

## 身份差异与同基线重复取证

GEMM/GQA 变动字段名为 `prim_func_structural_hash`、`stable_id`、`bundle_digest`、`context_digest`、`data_proof_digest`、`finite_projection_digest`、`finite_result_digest`、`memory_cost_digest`、`model_digest`、`occurrence_projection_digest`、`operation_signature`、`original_digest`、`partition_proof_digest`、`periodic_schedule_digest`、`projection_digest`、`relations_digest`、`schedule_id`、`semantic_digest`、`source_digest`、`synchronization_digest`。其他三例仅涉及 `stable_id`、`bundle_digest`、`context_digest`、`model_digest`、`original_digest`、`source_digest`。详细清单保留每个完整路径，以上不是放行白名单。

同一基线、同一 GEMM 原入口在独立进程重复 `prepare_manifest` 已复现：

| 字段 | 首次 baseline | 重复 baseline |
|---|---|---|
| process_evidence.prim_func_structural_hash | `37203681b0590322` | `d20e499270b9f6bb` |
| source_identity.source_file_hash | `5ca6c926a792a605345172b520b5fbc601d071b3bd101d90999b17a8a8bbb0f1` | 相同 |
| source_identity.factory_args_hash | `d80bd87bdb2722793fa00a6a9b28f577d62501b86ff1332f6d3ae289ebb8b871` | 相同 |
| source_identity.specialization_hash | `44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a` | 相同 |
| source_identity.analyzed_ir_sha256 | `75d0caaf22782098b1857da33c08eef6bf9ea4bcfecf2cbf9ddc3010212b5139` | 相同 |

因此 PrimFunc 结构 hash 差异本身不是 contracts 变更的充分证据。源码中 semantic extractor 的 `_structural_token` 直接调用 `tvm.ir.structural_hash`，其结果进入 occurrence identity 和 `stable_plan_id`；但不能仅凭代码阅读就把全部下游摘要差异放行。

补充 GEMM 基线／候选各一轮完整回放已完成，以 CPython `sys.setprofile` 只读记录 `_structural_token`、`stable_plan_id`、`content_digest` 的真实输入与返回值，不替换函数、不改变返回值。两侧各记录 294 次结构 token、740 次 stable ID、7,861 次 content digest 调用。每一条哈希记录均从完整原始输入重新计算验证，而不是检查是否“长得像 digest”。同基线首次／重复完整 joint 也出现 352 个差异。

补充 GEMM 跨版本 352 个差异中，350 个已逐层追溯至 19 个相同类型、相同打印文本却具有不同结构 hash 的 TVM 节点；完整 proof DAG 与每个差异叶的证明状态保存在 `runtime-replay-identity-explanation.json`。例如文本 `tx < 128` 的 LT token 从 `5bf6f4222231135e` 变成 `5bf8ac1dea266fd6`。事实 stable ID、semantic digest、operation signature、投影／同步／依赖／调度等摘要均保留原始输入与递归依赖，不予删除或归一化。

另有两条明确重算规则：`schedule_id` 在基线及候选源码均为字面前缀 `source-pipeline:` 加 `data_proof.projection_digest`；三个联合 memory digest 引用均严格等于发布的完整 `joint.memory_cost` payload 的 canonical JSON SHA256，其 payload 差异继续递归追溯，未被直接放行。

剩余 2 个未被该追踪覆盖的叶是 `/baseline/entry/prim_func_structural_hash` 与 `/source_manifest/process_evidence/prim_func_structural_hash`，补充基线值 `d20e499270b9f6bb`、补充候选值 `c1eb5559dc0867a4`。已有上述同基线跨进程证据，但结构 token 的相同打印文本也不能单独取代正式语义等价证明。此补充取证不外推为其他四例、首次回放全部摘要或渲染内所有引用均已闭环。

## 可复核产物与重放

任务根下：

- `runtime-replay-baseline/`、`runtime-replay-contracts/`：`environment.json`、`summary.json`；各 case 的 `audit.json`、`prepared-manifest.json`、`joint.json`、`runtime/`、`retained-joint-report/`、`joint-report/`。
- `runtime-replay-comparison.json`：全文件 SHA256、字节相等标记、不同 JSON 的完整叶差异（无归一化）。
- `runtime-replay-summary.json`：精确比较分项、数值叶计数、整体相等子树与所有非字符串／结构差异清单。
- `runtime-replay-identity-explanation.json`：补充 GEMM 原始差异、每叶证明状态、真实摘要输入验证及派生 proof DAG。
- `runtime-replay-baseline-repeat/`、`runtime-replay-contracts-repeat/` 以及对应 `*-trace.jsonl`：重复运行与真实摘要输入取证；完成状态以对应 `summary.json` 为准。
- `check_contracts_runtime_replay.py`、`compare_contracts_runtime_replay.py`、`summarize_contracts_runtime_replay.py`、`trace_contracts_runtime_replay.py`、`explain_contracts_runtime_identity.py`：外部诊断脚本，未写入产品包。

本地取证副本在仓库相邻 `../tilesight-preview-validation-20260920/`，包含诊断脚本、`runtime-replay-comparison.json` 和 baseline 两次 prepared manifest。完整大型报告保留远端原目录，不修改其内容。

在任一只读 checkout 内使用上述环境，运行 `check_contracts_runtime_replay.py --output <全新输出目录>` 即可重新消费同一原观测；原五例为默认选择。只需单例时加 `--case gemm-ws-f16-8192`。脚本不会调用采集入口。对比脚本在任务根执行，输出完整而未归一化的差异证据。

## 尚未关闭

1. 其他四例及首次 fresh joint 全部字符串身份差异的完整派生证明，以及 HTML/CSV/Perfetto 身份变化与这些证明的逐字段对应；补充 GEMM 已完成 350/352 叶的因果取证，不以数值相同代替其余要求。
2. 独立最终审阅；本记录仅提供 S4.4 只读证据，不代替全套测试、wheel 验收或整个计划最终结论。

# Contracts 第二批测试整理审阅

日期：2026-09-20。独立调查者只读审查实现、测试与基线，未修改产品代码或测试，未运行全套、提交或 push。依据为基线 `95d0ab3` 的 `contracts-baseline-full.xml/.txt`（183：46 failed / 1481 passed / 7 skipped；载体是无 `.git` 的 archive），以及当前工作树源码。主线正并行修改 S3 和缓存合同；下述判断不是候选全套验收结果。遵循 [总计划](contracts-consolidation-20260920-cn.md)、[功能测试策略](current-function-test-strategy-20260920-cn.md)、[退出矩阵](contracts-exit-test-matrix-20260920-cn.md)。

审阅结论：第二批可以修正测试载体、导入隔离、失效的故障注入位置，并替换纯历史扫描快照。stage3/4 不可整文件删除，也不能将当前数值照抄为 expected。旧 persistent 分类与正式通用有限执行路径存在明显差别；原测试中工作量、倍数归属、跨轮依赖和拒绝错误证据仍有监测意义。需要改变合法模型输出才能通过的项目应另立语义修复，不夹带进 contracts 整理。

## 1. Git 与 TileOps 运行载体

| 原测试 | 证据与分类 | 最小处理与保留场景 |
|---|---|---|
| `test_explicit_tileops_cases::test_snapshot_disables_git_line_ending_conversion` | `git check-attr` 返回 128，archive 没有 Git 元数据，未执行属性断言 | 在真实 checkout 重验；保留固定源码快照禁止换行转换的属性保护。wheel/archive 安装测试不承担此职责 |
| `test_refactor_tool_boundaries::test_identity_comparison_and_statistics_definitions_unchanged` | `git show f033ff…` 失败；内容是在历史 AST 上逐一定义相等，最后固定数量 19 | 先在含该提交的 checkout 重验，排除载体问题。长期可退出一次性搬迁 AST 相等门禁，前提是身份、比较、统计规则的独立行为测试承接；不可据此宣称比较公式可随意修改 |
| `test_refactor_tool_boundaries::test_fixed_ncu_files_keep_frozen_canonical_bytes` | `git show 2357b769` 失败；保护四份固定 NCU 工具/资料 | 在含提交的 checkout 重验，不归类产品错误。仍需保持的冻结采集输入继续受保护；未证明其已退出，不在本批直接删 |
| `test_scalar_parameter_identity::test_pinned_tileops_parameter_identity_and_uncompiled_runtime_abi[mhc-pre/unmapped-mha-decode-nosplit-8192/unmapped-mha-decode-split-8192]` | 三项都在 `tools/tileops_cases/core.py:prepare_imports` 被 `another TileOps is already loaded: tileops` 拒绝，尚未进入参数/ABI断言 | 保留三项，放入独立子进程或作用域明确的测试导入隔离。保留加载器拒绝异源 TileOps 的行为，不允许为测试自动吞掉拒绝或放宽快照身份 |

`prepare_imports` 检查整个 `sys.modules` 的 `tileops.*` 文件来源；stage anchors 的 `_resolve_symbol` 则是普通 import，manifest 引用外部 TileOps。两套源码共用一个解释器是结构性冲突。基线证明冲突存在，但未记录第一个加载者，不能声称已找出唯一污染测试。推荐定向顺序组合重验：旧 anchor → 三个参数案例、三个参数案例独立进程；独立进程同时保留断言 `mhc-pre` 原始参数位置 `{5,6,7,11,12}`、decode 第 3 位为 8192、自动输出移除后 ABI 位置仍正确。现有 `test_explicit_tileops_cases` 的异源导入拒绝反例继续保留。

## 2. Semantic 与 source capability

| 原测试/失败 | 依据与最小方案 | 不能丢失的覆盖 |
|---|---|---|
| stage1 `test_unregistered_tileop_preserves_buffer_region_arguments`；phase1 `test_semantic_handler_custom_missing_and_exception_paths` | 仅把 `_HANDLERS['tl.tileop.gemm']` 设为 None 并不等于未注册。`model/semantics/extract.py` 明确允许已注册 call surface 走 generic representation。拆成：有 surface、无专用 handler 的合法 generic 路径；真正没有 surface/handler 的 opaque 路径；handler 抛错路径。通过当前 surface registry 的隔离快照或新建未知 call 注入，不恢复旧的“缺 handler 必 opaque”规则 | buffer/buffer_region 参数事实引用仍保留、未知调用拒绝、扩展异常诊断。`test_call_semantics_stageb` 的零匹配/签名不匹配/重叠拒绝是补充，不能替代真实提取路径 |
| phase1 `test_unproven_nested_rng_call_fails_closed` | 导入已经不存在的 `_KNOWN_TYPED_EXPRESSION_CALLS` 失败。改为撤销当前 registry 中相应 RNG surface 的证明，或构造未注册且嵌套的 RNG-like 调用；必须实际进入表达式提取 | 未知嵌套副作用不能当纯算术；保留 partial/opaque 与对应诊断，而非只断言导入成功 |
| capability `test_real_gemm_and_attention_stop_at_primfunc_without_lowering`、`test_public_source_profile_never_calls_compiler_device_or_local_cost`、`test_persistent_attention_reaches_official_native_dag_path` | 都先 patch 已不存在的 `tilesight_for_tilelang.compiler.TileLangCompiler.compile`，在核心断言之前失败。删除退役符号专属 patch，核对其它 physical_overlay/device/local-cost patch 的当前真实位置；保留 `JITImpl.compile` 和现存编译/设备边界的禁止调用探针 | 正式 Python/PrimFunc 入口不启动编译/GPU，真实官方 native 路径及有效 Timing。第三项后面的旧 persistent_grid/class_timings 断言还需按第3节审查，不能因 patch 修复就预称全部通过 |
| capability `test_gemm_and_attention_compute_work_uses_official_h200_costs` | GEMM 实际另有 `('cuda','fp16',16384)`。fixture 明确把 FP32 accumulator 拷到 FP16 shared，当前 operation-costs 明确将 conversion 映射 CUDA。原“全部绑定只有 tensor”断言过窄的可能性很高；需先按 semantic_operation_id/op_class 证明新增绑定来自该 128×128 转换，再分别断言 tensor 与 conversion 的独立数量、容量来源、Timing 汇总 | 保留 tensor `2×128×128×64`、转换 `128×128`（归因确认后）、SFU/CUDA能力与单位。不能只过滤掉所有 CUDA 绑定；若新增绑定实际重复收费，则是真模型问题 |

这些失败目前有直接证据支持“故障注入/预期合同过时”，没有证据支持修改 extraction 的合法 generic 规则或成本公式。边界修正后若出现新的断言失败，应重新归因。

## 3. stage3/4：替换旧结构，保留数值守恒

两组 setUpClass 都从 v1 anchor manifest 解析原始 PrimFunc，然后直接 `analyze_semantic_primfunc_vnext → SemanticStructuralDeriver`；stage4 再直接调用 interpreter 和 multiplicity builder。正式 source 路径还包含 normalization、值绑定、有限状态/发生次数与 graph resolution，不能把两条管线输出当成同一合同。manifest 记录的环境也不是测试自动验证的环境约束。

关键因果证据：`model/semantics/extract.py` 在 `persistent_break` 分支明确写明 break 不证明 persistent assignment loop，保留原 loop kind；基线 `test_attention_proofs_fail_closed_under_independent_mutations` 正是在 `next(loop.persistent)` 处失败。这不是恢复按 kernel 家族或 break 名称分类的理由。与此同时旧 `model/lowering/topology.py` 的 persistent projection 代码仍存在，不能仅凭它旧就断言全部无人消费。

| 原测试（均省略类前缀） | 处置判断 | 当前/拟迁移覆盖 |
|---|---|---|
| stage3 `test_attention_first_and_last_predicates_are_concretely_specialized`、`test_attention_preserves_all_classes_and_only_requests_steady_middle`、`test_attention_proofs_fail_closed_under_independent_mutations` | `schedule.persistent.class_0.first`、16 classes、旧 persistent flag 是结构假设；这部分可在确认旧 projection 无交付消费者后退出。first/last 谓词、迭代次数、未证明分派不得估算、独立篡改拒绝必须迁移到正式 source 的有限执行/quantity context | `test_source_finite_state` 的嵌套更新、未执行分支与 before-state；`test_source_pipeline_quantity_context` 的绑定身份、非均匀 grid 与 upper-bound 拒绝。仍需同一个真实 attention 的正式入口定向回放，证明边界和数量承接，不能只用这些小测试宣称完全替代 |
| stage3 `test_reduce_and_conv_are_full_native_without_fake_periodic_axes` | 唯一暴露断言是 conv “无任何 carry”；实际为 self carry、distance=1。有限循环可以有跨轮状态，不能从“无 periodic descriptor”推断“无 carry”。先将 carry 对应回 TIR accumulator 更新，若正确则改为精确状态/边/距离断言；若错误需语义方案 | 该文件现有显式 loop-carried、carry identity、clear_accum 测试保留；正式 source dependency/state 覆盖继续存在 |
| stage4 `test_four_supported_anchors_have_exact_operation_and_phase_work`、`test_attention_tma_gemm_and_reduction_work_match_manual_formula`、`test_attention_pointwise_work_matches_independent_manual_formulas`、`test_multiplicity_closes_periodic_and_persistent_boundaries` | 保留场景，不能直接删。基线 TMA 为 65536/131072 而旧预期 16384/32768，部分 pointwise 为 symbolic，multiplicity 有 factors/FLOPs 不一致；这包含实际量纲/次数疑点。先在正式 source + 相同参数上复现、按单次 work 与外部 repetition 拆出手算。如果只是原始管线缺绑定，将独立预期迁到正式入口；若正式管线也不守恒，列为语义缺陷并停止本轮该项验收 | `test_source_work_counts::test_collective_work_and_access_repeat_together_without_changing_intrinsic_shape`、`test_official_mma_binding_preserves_work_repetitions`；每操作/每 phase/整个发生域数量核对，保留非法所有权反例 |
| stage4 `test_attention_pointwise_bytes_use_unique_address_projection` | 失败在最终 `proved_broadcast=False`，说明原 anchor 没有提供测试预设的已解析广播案例，不能证明算法错误或正确。把广播正反例做成明确 index/domain 的小 PrimFunc，保留独立 unique-byte 预期，并另验 attention 的合法访问 | `test_source_read_broadcast`、现有 `PointwiseAddressProjectionContractTest` 的 injective/noninjective 地址例子；不要把“assert any”删了就算替代 |
| stage4 `test_pointwise_histogram_is_typed_and_domain_scaled` | 基线失败在“必须存在 SFU”，没有到四元 expression_signature 断言。当前 work.py 和 operation_costs.py 仍共同消费四元 typed signature，不能把它误报成已退出的 family signature。迁到显式含 exp2 的当前小例子，保留 histogram×domain、assignment 不收费与 dtype/opcode 约束 | `test_compute_expression_graph` 补充复用/副作用隔离；不能替代独立 SFU 数量断言 |
| stage4 `test_typed_multiplicity_mirrors_reject_changed_targets` | 基线 StopIteration 是遍历 anchors 找不到 `identity_entry`，前面的 periodic/region/grid/owner 篡改不是失败原因。给 identity mirror 反例单独显式 fixture，避免依赖一个真实 kernel 恰好含该因子；若当前不再生成该 mirror 且无消费者，只退出该尾部专属断言 | 保留该测试此前所有 changed target/缺镜像/错 owner 反例，保留唯一倍数所有权 |

`test_compute_facet_and_access_consumer_are_independent` 的缺 buffers stub 已交由 S3 修正；本表不重复实现。对于 family-specific composite 旧签名，只能在调用与公开承诺盘点后逐项退役；本次所列 expression_signature 是现行成本输入，不能混为一谈。

## 4. R0/R1：无需为了历史 hash 增加产品协议

追加核查结论：建议退役整条 R0/R1 历史发布流程，不为它另造小型 R0/R1 协议实现或 231 行 fixture。本节替代此前“保留独立 CLI、迁到自包含 R0/R1 fixture”的保守建议。文件有 `main()` 不能单独证明继续维护价值。

证据：`build_tileops_scan_candidate_r1.build_candidate` 的调用者只有自己的 CLI 和最后一个 R1 历史测试；R0 模块只由其管理 CLI、candidate builder、R0 测试与最后一个 R1 测试导入。R1 observation runner 只加载专属 `tileops_entry_provider_pytest_plugin`；audit/validate/transition 工具无其他 Python 调用。正式 source/model/runtime/joint、examples 和当前 `tools/tileops_cases` 不消费两份冻结发布清单或这些工具。

README 的开发入口明确写“新的 TileOps 测试使用固定测例套件”；`docs/tools.md` 首选入口及 `tools/tileops_cases/README.md` 对应显式 builder、当前 snapshot、模型/NCU/CUPTI、单 kernel 身份与覆盖分母。`pyproject.toml` 仅发布 source CLI，打包从 src 查找，R0/R1 脚本不进入 wheel；runtime CLI 也无它们。公开指南没有承诺 R0/R1 的 231/234 行快照、191 类观测或 28 行 transition 继续可执行。`docs/tools.md` 泛指“其他历史校准/审计脚本按原路径保留，本轮不把所有旧实验改造成新产品接口”是前次结构迁移范围说明；本次用户明确清理无用流程后应同步写出具体退休项，不能解释为所有历史 CLI 永久支持承诺。

R1 唯一失败来自两个 stage7 source manifests 的 raw SHA256/size 与冻结记录不一致。`build_candidate` 继承 R0 的 source records，再在当前目录验证；R0 `build_baseline` 则每次从当前字节重新生成，解释了为何 R0 大量测试可过而 R1 冻结重建失败。此次调查未逐字节比对固定 Git blob，故只判为历史 raw-byte 口径漂移，换行是已有计划指出的原因，不能声称本次又独立证明只有换行差异。

建议第二批范围见第6节的精确清单。R0 的 parent-payload、identity promotion table、历史 conservation receipt 等协议随流程一起退出，不要求制造当前没有的同名功能。当前仍需保护的“身份不可混、来源完整、输出不覆盖”映射到现行 suite/runtime/provider 断言，并补少量针对当前入口的反例。

不建议新增 `canonical-json-sha256-v1`/`utf8-lf-sha256-v1`/`raw-sha256-v1` 三种产品 API 来迁就这批历史快照。当前正式报告 `content_digest` 已按 canonical JSON；主线已有 LF/CRLF pretty JSON 读回一致验证。当前源码 snapshot 的 raw-file 完整性由 `tileops_cases.core.verify_snapshot` 承担，身份摘要、报告摘要无需变更。若未来确有跨平台现行文件清单消费者，再按那个明确需求设计协议。

## 5. 审阅边界与验收顺序

本批建议为“测试维护与替代覆盖方案可进入实施”；不是 stage3/4 模型语义 PASS，更不是全仓 PASS。优先完成 Git checkout 定向重验、参数子进程隔离、semantic registry 注入和 compiler patch 更新；再独立验证正式 source 上的 attention 工作量/倍数/边界。仍有合法输出数值分歧时，保留失败证据并另立语义设计审阅，不能修改 expected 掩盖。

历史 snapshot 测试退役与小型替代应一起登记 node ID、旧/新 collection 数及场景映射；不能只删当前失败者。最后由主线在稳定候选上执行 Windows/183 全套、正式模型/runtime/joint 与报告非回退比较。此文仅提供范围与证据，不将未执行的回放、替代用例或全套记成通过。

## 6. R0/R1 精确退役范围（待独立审阅后实施）

### 6.1 删除范围

以下是闭合的历史流程清单，共15个完整文件，另修改1个测试文件；已按补充 DESIGN PASS 执行删除，实施结果见 6.4。

| 文件 | 删除理由 |
|---|---|
| `tools/tileops_scan_r0.py` | 仅服务冻结 231 行发布协议，包含专属 canonical/raw digest、identity、lineage、receipt、publish 实现；无当前模块导入，不迁移其 helper 到产品 |
| `tools/manage_tileops_scan_baseline_r0.py` | R0 capture/validate/compare 命令，随协议退出 |
| `tools/build_tileops_scan_candidate_r1.py` | 只从 R0 和历史 R1 observation 生成 candidate |
| `tools/run_tileops_entry_provider_observation_r1.py` | 运行 Stage7 representative_test_ids 的一次性观测入口 |
| `tools/tileops_entry_provider_pytest_plugin.py` | 上一行唯一加载者；专门拦截旧 Op/Kernel 分派产生 R1 观测 |
| `tools/audit_tileops_entry_surfaces_r1.py` | 为 R1 未解析类生成旧源码审计表，无其他工具调用 |
| `tools/validate_tileops_entry_observation_r1.py` | 硬编码191类、固定 alias/signature 类名单的阶段验收工具 |
| `tools/render_tileops_entry_transition_r1.py` | 硬编码28个旧 entry_unavailable 行的迁移报告生成器 |
| `docs/manifests/tileops-scan-baseline-r0.json` | 已退休 R0 发布物 |
| `docs/manifests/tileops-scan-candidate-r1.json` | 已退休 R1 发布物 |
| `docs/manifests/tileops-entry-provider-observation-r1.json` | 阶段冻结观测；除专属测试/发布物外，仅有历史 stagef delta 的来源 label |
| `docs/manifests/tileops-entry-provider-stability-r1.json` | 阶段跨进程观测结论快照，不是现行跨进程测试 |
| `docs/manifests/tileops-entry-surface-audit-r1.json` | 上述专属 auditor 的产物 |
| `docs/manifests/tileops-entry-transition-r1.json` | 上述专属 transition 产物 |
| `tests/test_tileops_scan_r0.py` | 整份只测试即将退休的 R0 协议；旧 receipt/lineage/promotion 特有规则无需伪造替代 |

对 `tests/test_tileops_entry_provider_r1.py` 只删除最后两项：`test_real_r1_observation_and_transition_close_frozen_denominators` 与 `test_r1_candidate_is_deterministic_and_split_aware`；同时删除两条历史工具 import，以及仅供这两项使用的 `json`、`Path`、`ROOT`、`MANIFESTS`。其余17项全部保留，可以另行改为更准确的 provider 合同文件名，但不要求本批重命名。

基线 XML 中 `test_tileops_scan_r0` 有31个 collected nodes；两个 R1 节点另计，共退出33个基线节点，其中包括通过项，非仅删除失败项。新增现行反例按实际 collection 另记，不能预先把退出数当全套净变化。

### 6.2 明确保留的共享部分

- `src/tilesight_for_tilelang/model/frontend/tileops.py` 与 `_tileops/entry_provider.py` facade：`tools/source_only_tileops_plugin.py`、`tools/tileops_checkout.py → tileops_cupti_pytest_plugin.py`、若干 source probe/driver 仍调用 provider；现行 docs 明确保留已有批次桥接。名称有 R1 的 provider 测试不等于 R1 发布流程测试。
- `tools/tileops_scan_pytest_plugin.py`、`source_only_tileops_plugin.py`、`tileops_cupti_pytest_plugin.py`、`tileops_checkout.py`、`tools/scan|capture|cases|compare/` 与相关启动 facade：这些是文档列出的既有批次复现链。它们与本次删除的 `tileops_entry_provider_pytest_plugin.py` 是不同插件，不能通配删除。
- `tests/test_tileops_entry_provider_v2.py`、R1 文件前17项、`test_refactor_semantics_boundaries` 中现行 provider alias 身份、`test_large_tileops_bridge`、`test_tileops_cupti_validation`：继续保护真实调用。
- R0 `SOURCE_MANIFESTS` 列出的8份 Stage7 JSON 暂不删除：`tools/validate_tileops_kernel_scan_stage7.py` 仍按路径读取，且有历史复现资料引用。它们不再由 R0 测试锁定；若继续清理 Stage7 是下一份单独退出清单，不能随本次6份 R0/R1 JSON通配删除。
- `contracts/identity/workload.py`、`contracts/runtime/cupti.py`、`contracts/comparison.py`、`report/comparison.py` 保留；当前 bridge/runtime 使用的是这些实现，不导入 R0 的同名 digest/identity helper。
- `docs/refactor-20260911/baseline-manifest.json`、旧 environment/source-hash manifests、`tileops-latency-stagef-delta.json` 保留历史记录；其中的旧路径/hash/来源 label 表示当时输入，并非当前动态读取。不要重新计算历史 hash 伪造“更新后仍是原冻结环境”。新增退休说明链接到本节即可。

`docs/tools.md` 增加具体的 R0/R1 历史发布/观测流程退休说明并指向当前 suite；责任表与退出矩阵同步本结论。无需改 packaging，也不取消旧结果报告读取承诺。

### 6.3 场景与现行断言映射

| 旧监测意图 | 当前已有断言 | 本批需要补充或明确退休 |
|---|---|---|
| kernel配置或选择变化必须改变身份 | `test_explicit_tileops_cases::test_identity_changes_with_config_and_input_values` 实际断言修改 block_N 后 digest 不等；`test_tileops_entry_provider_r1::test_identity_captures_runtime_shape_not_tensor_contents` 断言同shape稳定及shape/dtype/stride字段；`test_runtime_source_identity::test_changed_source_or_ir_is_not_repaired_by_rehashing` 和 execution-context 变更反例 | 现有 suite 测试名虽写 input_values，主体未改变该字段。补小型参数化例：case input_values、snapshot commit/内容、TIR、工具文件、adapter revision 分别变更都会改变 `core.identity`；相同输入/reordered mapping 身份相同。冻结 revision 与临时工具根即可，无231行fixture |
| 未知/缺失入口不得声称 complete | R1前17项中的 `test_missing_required_parameter_is_opaque_and_never_calls_builder`、`test_absent_entry_surface_is_explicit_opaque_not_failure`、`test_opaque_runtime_identity_is_rejected_before_stable_id`；suite `test_model_failure_has_boundary_and_error` 断言返回1和 `case.validate` | 保留；R0 的三份旧 numeric request receipt 与五个旧 conservation gate 名单退休，不迁到当前产品 |
| 一个 materialized module 多个独立 kernel 不可合并 | `test_materialized_module_splits_into_independent_candidates` 断言 `multi_separable`、符号排序first/second、ordinal `[0,1]`、共同launch group；`test_multiple_private_surfaces_require_proved_forward_order` 与 runtime predicate selection 正反例 | 保留 provider 合同；旧 R0 parent lineage→R1 child lineage/promotion table 完全退休，当前 suite 没有此发布协议，无需重建 |
| 伪造身份或只重算摘要不得绕过语义校验 | `test_encoded_candidate_replays_stable_and_occurrence_identities` 断言篡改 surface/entry_id 被拒绝；`test_tileops_cupti_validation::test_stable_workload_identity_rejects_incomplete_or_tampered_payload` 覆盖缺字段、摘要、payload、调用、配置和entry变更；runtime source identity还校验独立artifact与projection digest | 保留现行测试；不要把R0 envelope移成通用产品schema |
| 来源文件缺失/新增/字节篡改要可见 | suite setUp 的 `core.load_suite → verify_snapshot` 已要求实际文件集完全相等并逐文件SHA256；`test_original_source_is_present`、`test_cross_checkout_is_rejected` 等监测真实快照 | 补 `test_snapshot_rejects_file_set_and_byte_changes`：仅临时目录中1–2个文件，分别删/加/改字节，断言 file-set/bytes 异常；测试当前 `verify_snapshot(root)`，不维护R0 raw hash列表 |
| 重复身份/漏项不能变成完整覆盖 | `test_tileops_runtime_suite::test_inventory_distinguishes_denominators` 断言manifest/声明/显式case分别统计、kernel id唯一、未覆盖/排除状态；suite `load_suite` 拒绝重复case id与snapshot identity不匹配 | 补小型重复case ID与case/snapshot mismatch反例。未承诺“清单永远固定行数”；当前支持范围变更应审阅 inventory，旧231/234/191/28常数退休 |
| 已有输出不能被覆盖 | 当前 `run.fresh_process` 拒绝非空目录，`batch.main` 用 `mkdir(exist_ok=False)`；README 明确现行输出策略 | 补 `test_nonempty_output_is_rejected_before_spawn`，已有标记文件字节保持不变且subprocess未调用；补batch已存在输出在执行case前失败。R0“相同内容重发返回already_present_identical”和并发hardlink发布专属行为退休，不把它强加给当前suite |
| 失败/部分状态不应被吞掉 | `test_model_failure_blocks_not_runtime_failure` 断言后续四阶段not_run；`test_summary_keeps_all_stage_results` 断言joint失败与model完整均保留；runtime/NCU malformed rows拒绝 | 保留；历史delta layered receipt格式退休，现行summary与report合同继续受测 |

新增项应实际调用现行入口，使用最小有效数据与故障注入；属于已有功能的反例补足，不修改模型、不运行GPU、不重建历史manifest。若独立审阅发现未列出的现行调用者，先缩小删除范围或明确迁移该调用者；目前查得的运行依赖已在6.2隔离，未发现需要继续维护R0/R1发布协议的调用或承诺。

### 6.4 实施与定向验证记录

已删除 6.1 精确列出的 15 个完整文件，并仅从 R1 测试删除两项历史发布物测试及其专属 import/常量。R1 前 17 项 provider 测试函数保持原样；历史环境 hash、来源 label、八份 Stage7 共享资料和生产 provider/model/bridge 均未随此项修改。删除可从 Git 历史恢复。`docs/tools.md` 已注明具体退役范围并链接现行 suite。

新增 `tests/test_tileops_suite_integrity.py`，先用单个临时源码文件通过真实 `load_suite` 校验，再执行下列当前入口正反例：

| 新 node ID（省略文件前缀） | collected 数 | 监测内容 |
|---|---:|---|
| `test_snapshot_rejects_file_set_and_byte_changes[missing/added/bytes]` | 3 | 快照删文件、增文件、字节篡改分别拒绝 |
| `test_identity_tracks_each_current_input[input_values/snapshot_commit/snapshot_content/tir/tool/adapter]` | 6 | 六类独立输入变更均改变身份 |
| `test_identity_is_repeatable_and_mapping_order_independent` | 1 | 相同输入重复调用、顶层及嵌套 mapping 重排保持身份 |
| `test_suite_rejects_duplicate_case_and_snapshot_mismatch[duplicate_case/snapshot_mismatch]` | 2 | 重复 case ID 与快照引用不匹配分别拒绝 |
| `test_nonempty_output_is_rejected_before_spawn` | 1 | 空目录正例可启动 mock worker；非空目录拒绝，原字节保留、未 spawn |
| `test_batch_existing_output_is_rejected_before_case` | 1 | 使用有效小 suite，已有输出拒绝，原字节保留、未执行 case 或 spawn |

本项旧 collection 退出 33 个节点（R0 31、R1 2），新增 14 个节点，保留 R1 17 个节点；本项净变化为 -19，不代表其他并行整理或全仓最终 collection。实际单独 collection 确认新文件 14 加 R1 17，共 31。

在 Windows 当前 Git checkout、`PYTHONPATH=src;runtime/src;.` 执行 `python -m pytest -q tests/test_tileops_entry_provider_r1.py tests/test_tileops_entry_provider_v2.py tests/test_explicit_tileops_cases.py tests/test_tileops_runtime_suite.py tests/test_tileops_suite_integrity.py`，结果 **74 passed in 50.35s**。对 `src/tools/tests` 活跃 Python 搜索八个工具名和六个 manifest 路径无残留引用；本项修改文件的 `git diff --check` 通过。未运行全仓或 GPU；尚待独立 CODE review，此记录不预先宣称 CODE PASS。

## 7. 旧 attention 正式入口定向回放结果

2026-09-20 追加只读实测：**旧 `attention_persistent_b1_h32_s2048_d128_fp16` 在正式入口同样不支持，不能仅更换测试 setup 就声称通过。** 不改产品代码、不改 expected、不跑全套、不启动 GPU。当前建议保留真实拒绝诊断作为该测例的支持边界，将正向工作量守恒迁到当前已支持的 fixture；这项测试处置仍需独立审阅。若要恢复这个旧测例的成功模型结果，需要另立语义设计，而不是 contracts hotfix。

环境与证据：183 checkout `/home/ang.gao/tilesight-preview-20260920-r29R3c/contracts-checkout`，HEAD `95d0ab3` 并包含主线本轮生产变更；Python `/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`，TileLang 0.1.12，TileSight固定 `48e4158`。探针设置 `CUDA_VISIBLE_DEVICES=''`、`PYTHONDONTWRITEBYTECODE=1`，patch `JITImpl.compile` 为立即失败；直接 factory/get_tir，然后分别检查原始deriver、正式SourceDAG/Work、值准备后的Work、完整profile。运行完成且未触发compile。

必须披露来源边界：该旧 manifest 的 case ID/参数得到复用，真实导入的是环境中的 `/home/ang.gao/TileOPs-pr1838-rebase-smoke-20260810/src/tileops/kernels/attention/gqa_fwd_ws.py`，该 checkout HEAD 为 `3836e9ba265e73be4e53b0cc880e11680e5c2c71`；manifest 声明的历史TileOps `95ba6cae…` 没有被测试自动强制执行。因此结论是当前基线环境的同名旧anchor回放，不冒称重建了历史TileOps版本。原始失败数值与本次raw探针完全一致。

全部证据在远端 `contracts-attention-triage/evidence/`：`environment.json`、`original.tir.py`、`normalized.tir.py`、`raw.json`、`source.json`、`source_work.json`、`prepared.json`、`prepared_work.json`、`profile.json`、`profile_payload.json`。目录位于上述 `tilesight-preview-20260920-r29R3c` 下；关键文件亦取回本地任务证据目录 `tilesight-preview-validation-20260920`。可复跑脚本为该本地目录的 `triage_attention_probe.py`，远端副本为 `contracts-attention-triage/probe.py`；汇总脚本同目录 `summary.py`。

| 路径 | 本次实际结果 | 含义 |
|---|---|---|
| 原始 semantic → SemanticStructuralDeriver → interpreter | topology partial；compute 61 complete / 68 symbolic；旧multiplicity validator共10条失败 | 复现stage3/4原问题；slot family没有persistent consumer actor，以及内层loop依赖未绑定w |
| 正式 `build_source_dag → project_source_work` | SourceDAG complete，213 phases、421 dependencies、32 carries、6 pipeline buffers、0 periodic regions；compute仍61 complete / 68 symbolic，129个access facet complete | normalization与canonical graph修复了图的准入，但不自动使动态工作量变成每次执行的精确值 |
| `prepare_source_values → project_source_work` | compute129 complete；内层axis extent投影为23，若孤立消费Work会出现 `2×2×23=92` 的execution_multiplier | 这里是值域投影的中间结果，不是已获准的统一CTA计时事实；不能将“complete facet”当成合法完整模型输出 |
| 完整 `profile_source_primfunc` | `status=projection_unsupported`；periodic/native均unsupported；`results.kernel_body_latency.seconds=null`，operation/memory cost digest为not_computed | 正式quantity guard拒绝将非均匀上界作为统一计数，未产生错误的成功latency |

完整拒绝原因是 `async_projection_pending: explicit source operations or synchronization are not covered by an approved periodic projection; nonuniform_source_pipeline_quantity:axis:0008.extent`。`source_pipeline_costs._require_uniform_time_counts` 校验绑定context及resolution类型，拒绝 selection_policy 非 `exact/inactive_region` 的时间数量；本次axis记录明确为 `maximum_workload`、lower=1、upper=23、selected_value=23。不得绕过该guard让旧成功断言通过。该case的正式source multiplicity合同也不是旧deriver ledger，不能把旧10条validator错误直接宣称为正式计时已重复计数。

单次shape与循环倍率可由TIR独立核对：Q每个consumer搬运 `64×128×2=16384` bytes；K/V每次 `128×128×2=32768` bytes；单次QK/PV WGMMA为 `2×64×128×128=2097152` FLOPs。raw/直接source Work中的65536/131072正好是前两者乘4。其attrs明确记录 `tl.work.execution_factors=[w轴2, sub_idx轴2]` 和 `execution_multiplier=4`；末尾PV的8388608 FLOPs也为2097152×4。它们不是单次tile的shape突然变大，而是有限循环被Work拥有；旧测试按单次tile量比较了不同发生域。

实际发生次数不能一律按4：TIR是grid132，`w=0,1`，在 `w*132+bx>=256` 时break；因此bx0–123执行两个w，bx124–131只执行一个w，共256次有效assignment。每个assignment的sub_idx=0,1，`pair=(w*132+bx)%8`，`tile_m=pair+sub_idx*(15-2*pair)`，得到一对m与15−m；`loop_range=tile_m+1`，应在1–16内变化。每个head恰有16个query tile，各发生一次，总512个query tile；K/V每head的inner次数是1+…+16=136，32 heads共4352次。按独立tile调用数，Q两consumer总1024次×16384=16777216 bytes；K、V分别4352次×32768=142606336 bytes；每个consumer每个inner都有一次QK和一次PV，合计 `4352×2×2=17408` 次WGMMA，即36507222016 FLOPs。以上是根据控制结构手算的发生域真值，不是当前不支持profile已经验证出的输出，也不计cache复用后的下层流量。

原始测试缺少的不是一个import替换：它绕过source的Simplify与canonical graph、显式值/状态解析、quantity provenance和正式计时准入；而其旧persistent分类当前本就不由break名称推断。正式路径补这些步骤后仍拒绝此非均匀case，因此本次不能提出“换成正式入口就能保留原成功预期”的结论。

可审阅的后续测试边界：该真实case断言 `projection_unsupported`、native/periodic unsupported、latency无数值，诊断明确包含非均匀quantity原因（用语义axis关联定位，避免永久锁定`axis:0008`序号）。正向TMA/WGMMA单次shape、外部有限次数只应用一次、pointwise SFU/广播和first/last边界应由现行支持fixture及明确小图承接；不能拿上面手算总量更新旧case为“当前已支持”。未来若正式扩展支持，必须同时验证assignment精确枚举、loop_range1–16、break/分支/双缓冲状态、上述独立总量及依赖边，再撤销该拒绝断言。本轮保留未验收事实，不实施语义修改。

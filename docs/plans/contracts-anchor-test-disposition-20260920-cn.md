# 固定输入下 Stage3/4 anchor 测试处置审阅

日期：2026-09-20。独立只读调查；本文是待审阅方案，不是已实施的测试修复，也不授权修改模型、删除测试或更新旧 expected。

> 后续用户决定优先于本文原始建议：先提交合同整理，再独立修复 persistent 循环解析。
> 本文第 5 节将旧成功预期改为 unsupported 的建议未获本轮批准，不执行。
> 旧 persistent 成功断言及相关失败继续保留；本轮只实施 GEMM 类型转换、独立 identity fixture 和经核实的 Conv 单次 carry 测试维护。
> 当前发布范围与结果见[总计划第 8 节](contracts-consolidation-20260920-cn.md#8-本次提交与后续任务的分界用户确认后补充)和[最终验证记录](../validation/contracts-consolidation-progress-20260920-cn.md#本轮提交前最终检查)。

## 1. 结论与证据范围

固定 TileOps `95ba6cae78856ec2f610535fde3d44df198d39e8` 后，Stage3/4 仍有 **14 failure、11 个失败测试函数**：其中 pointwise 手算函数有四个失败 subtest。不能全部归因于错 checkout，也不能把 raw Work 的数值统一乘 4 使其通过。

三类问题需要分别处置：

- 历史结构假设：固定 persistent region 名称、actor/class 数和「break 即 persistent」已不是正式入口的结构承诺；pointwise Work 必须按唯一地址缩小字节数也不符合当前逻辑访问计数合同。退役这些断言，不恢复旧分类器。
- 仍有价值的合同：Work 的发生次数只计一次、typed scalar histogram、依赖和跨迭代 carry、分支证明失效、首尾边界、identity mirror。这些不能随着旧 anchor 成功假设一起删除，必须迁移或保留精确断言。
- 真实支持边界：旧 attention 在正式 `profile_source_primfunc` 也返回 `projection_unsupported`。其非均匀 assignment/动态 inner extent 尚无获准的精确时间投影；不能宣称只是换 setup，也不能把它悄悄从「支持」集合去掉而不保留拒绝诊断。恢复成功需要独立模型语义方案，本轮禁止 hotfix。

本地证据目录为仓库同级 `tilesight-preview-validation-20260920/`：`pinned-anchor-stage34.xml`、`pinned-attention-profile.json`、`tileops-95ba-anchor.tar.gz`。前者是本表失败枚举来源；后者 profile 顶层 status 为 `projection_unsupported`，native reason 包含 `async_projection_pending` 和 `nonuniform_source_pipeline_quantity:axis:0008.extent`。axis 序号只用于定位这次证据，不应成为永久测试合同。

远端只读 checkout：`/home/ang.gao/tilesight-preview-20260920-r29R3c/contracts-checkout`；Python：`/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`；官方 TileSight 固定 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。前次 `contracts-attention-triage/evidence/` 使用 TileOps `3836e9ba…` 的细化探针必须与本次 pinned 证据区分；其完整记录见 [前次只读记录](contracts-test-triage-20260920-cn.md#7-旧-attention-正式入口定向回放结果)。此次固定输入仍失败，故旧记录的 checkout 偏差不是当前失败的充分解释。本文未重跑全套或 GPU。

## 2. 当前入口、范围和计数单位

Stage3/4 anchor setup 直接走 semantic extractor → `SemanticStructuralDeriver.derive`；Stage4 再调用旧 `build_work_multiplicity/validate_work_multiplicity`。正式入口走 `build_source_dag` 的 source normalization/Simplify 和 canonical graph，然后 source value preparation、quantity context 和调度准入；正式 Work 走 `model/work/source.py` 的 ownership/ledger/projection。这两条路径不是同一个 ledger 合同。

当前 `src/tools/runtime` 调用搜索中，正式 backend 对 `SemanticStructuralDeriver` 的实际使用是 `native.py` 中的 **`prove_branches`**，不是旧 `derive` 调度器。不能因此删除整个类、其分支证明测试或底层 Work interpreter；解释器和证明仍保护正式路径。旧 multiplicity helper 仍有导出表面，是否整体退役必须另审承诺和使用者，本文不授权删实现。

`model/semantics/extract.py` 已明确说明：历史 `persistent_break` 调用名不是 persistent assignment loop 的证明，保留原 loop kind。不能按 kernel/family 名称恢复结构识别。相反，pointwise `expression_signature` 的四元组和 dtype/category 仍被现行 operation costs 消费，并非应退役的「旧 family signature」。

Work 的三种量必须分开：

| 量 | 当前意义 | 正确的比较边界 |
|---|---|---|
| primitive intrinsic shape | 一次 tile/数学操作的形状 | contraction 的 `tl.work.shape` 不因外层执行次数变大 |
| Work occurrence 数量 | intrinsic domain 加未由其他层拥有的有限执行因素 | FLOPs、logical elements、读写请求同倍率；每个因素只能有一个 owner |
| cache/调度/整 kernel 总量 | cache 各层流量、实例枚举、CTA 类和周期重复 | 不能从 Work 请求字节直接推成唯一地址流量，也不能把最大 trip count 当每 CTA 相同 |

`model/lowering/work.py::_with_execution_count` 将非 intrinsic、非 lifted 的外层有限轴计入 Work；raw attention 中 `w=2`、`sub_idx=2` 形成 `execution_multiplier=4`。旧 ledger validator 用 intrinsic domain 的乘积直接比较已经乘 execution count 的 FLOPs/pointwise elements，因而十条错误首先说明**旧 builder/validator 的计数范围不匹配**，不能据此宣称正式成功 latency 已重计。若保留这条旧 helper 合同，其真实不一致仍须单独决策，不能仅删除守恒断言。

单次 Q consumer copy 为 `64×128×2=16384` bytes，K/V 为 `128×128×2=32768` bytes；单次 QK/PV WGMMA 为 `2×64×128×128=2097152` FLOPs。raw 的 `65536/131072` bytes 是上述单次量乘 4，而不是 tile shape 变大。实际整个 kernel 又不能一律乘 4：Grid 132；`w*132+bx>=256` 时 break，故 bx 0…123 有两次 assignment、124…131 只有一次，总 256；每个 assignment 两个 subwork，共 512 个 query tile。配对 `m` 和 `15-m`，inner `loop_range=m+1` 应覆盖 1…16；每 head inner 次数 `1+…+16=136`，32 heads 共 4352。

依该控制结构手算，Q 两个 consumer 总计 `1024×16384=16777216` bytes；K/V 各 `4352×32768=142606336` bytes；两 consumer 各 QK/PV 合计 `4352×2×2=17408` 次 WGMMA，即 `36507222016` FLOPs。这是源程序发生域的独立手算，不是当前 unsupported profile 已验证的输出，更不是 cache 后 DRAM 字节。支持恢复时需同时证明该枚举及依赖，不能拿这些数直接替换旧 expected。

## 3. 逐测试处置

下表名称省略类名前缀；S3 文件为 `tests/test_dag_lowering_stage3_topology.py`，S4 为 `tests/test_dag_lowering_stage4_work.py`。所有「迁移/替换」均须在独立审阅后执行。

| 失败测试 | 观察与分类 | 最小处置及必须保留的断言 |
|---|---|---|
| S3 `test_attention_first_and_last_predicates_are_concretely_specialized` | 找不到 `schedule.persistent.class_0.first`；私有 region 命名失效，同时真实 case 未支持 | 退出对旧命名的成功断言；用支持的有限实例 fixture，长度 1/2/4 分别断言 first/last/steady 归属；长度 1 首尾重合仍仅一个 Work owner、不重复执行。真实旧 case 保留第 5 节拒绝合同。 |
| S3 `test_attention_preserves_all_classes_and_only_requests_steady_middle` | partial 而非 complete；硬编码 16 class、14 middle、actor_0/1/2、双缓冲和具体 policy | 删除历史表示形式锁定，不恢复 family 路由；保留等价能力：实例覆盖/互斥、首尾未漏、每次 Work 唯一 owner、buffer release/reuse 依赖。当前 class/finite tests 承接通用机制，尚不能据此声称旧 attention 16 类成功。 |
| S3 `test_attention_proofs_fail_closed_under_independent_mutations` | 查找 `loop.persistent` 即 StopIteration，九种 mutation 尚未执行 | 不删 mutation 意图。将有效 baseline 改为现行 `prove_branches` 可证明的小图，再逐项改变 effect/value、access index/predicate、clear_accum/work payload、carry distance、successor reconvergence、loop extent、assignment guard；要求旧证明不可复用或明确 unresolved。第三 pipeline slot 不是普遍非法，改测 slot/状态/容量证明与实际访问不一致，而不是永远只准两槽。 |
| S3 `test_reduce_and_conv_are_full_native_without_fake_periodic_axes` | conv 有一个 recurrence carry，旧断言要求空；manifest 的 K 仅一次 | 保留无伪 periodic axis 和 native 适用性。semantic recurrence 记录不等于运行时有第二次迭代，不可仅把 expected 改成 1。须独立追踪 accumulator clear/read-write 和 loop，断言一次有限实例没有实际跨迭代依赖；现有 typed clear/carry 测试保护一般规则，但不代替此 conv 源码见证。此项待针对性证明，不预判 carry 是产品错误。 |
| S4 `test_attention_pointwise_bytes_use_unique_address_projection` | 未取得 broadcast proof；且目标口径已错误 | 当前 `_projected_pointwise_footprint` 明言按 dynamic logical requests，而非 unique/cache traffic。退役「broadcast 后 Work bytes 小于 elements×dtype」；保留逻辑访问计数的 injective/noninjective/nested 测试，广播/跨 CTA 重用改由 read-region/cache 合同验证，不能缩减 Work 字节。 |
| S4 `test_attention_pointwise_work_matches_independent_manual_formulas` | operation 0099/0100/0101/0103 四项 symbolic，动态范围未绑定 | 不把 symbolic 改成 complete、不改四个数。用可精确枚举的支持 fixture 保留每个公式、dtype 和 domain scaling；同样的标量表达式可以迁移，但必须重建独立输入/公式而非复制 production output。旧真实 attention 转为拒绝边界；当前通用表达式/math 测试是部分承接，不声称覆盖全部四个旧公式。 |
| S4 `test_attention_tma_gemm_and_reduction_work_match_manual_formula` | bytes 131072/65536 与单次 32768/16384 比较；发生域不同 | 正向拆成单次 primitive shape 与有限次数共同缩放两个层次；使用支持 fixture，断言 read/write/FLOPs 同倍率、intrinsic shape 不变、owner 唯一，并按 reduction `groups×(extent−1)` 而非全域元素数校验。禁止把旧值裸乘 4，旧 case 的非均匀整体总量不成立。 |
| S4 `test_four_supported_anchors_have_exact_operation_and_phase_work` | attention 并非 complete | 不再宣称四者全部支持；逐 case 明确当前结果。支持 case 保留所有 semantic operations 被计入且 phase projection 守恒；旧 attention 必须有显式 unsupported/无 latency 断言，不能过滤掉它后仍保留误导名称。 |
| S4 `test_multiplicity_closes_periodic_and_persistent_boundaries` | 十项不守恒：六个 pointwise、四个 contraction；旧 ledger 不含 interpreter 所拥有 execution factors | 将正式守恒目标迁到 source ownership/ledger 与支持有限/periodic fixture；断言因素唯一 owner、展开实例数量、重复/缺失 owner 拒绝。保留当前旧 helper 的问题记录，另审退役或修复其导出合同；不要把旧 validator 当正式 Source Work 验证器，也不要删测后宣称该 helper 正确。 |
| S4 `test_pointwise_histogram_is_typed_and_domain_scaled` | 首先缺少 complete SFU Work；尚未走到 signature 检查 | 正向改用支持的真实 `exp2` 等 math-call TIR：32 elements、准确四元组签名、dtype/category、histogram 比例、SFU engine 和服务量。保留 assignment 不当作算术操作等区分。四元组合同仍现行，不能以「历史 family」理由删除。 |
| S4 `test_typed_multiplicity_mirrors_reject_changed_targets` | 最后一段找不到 `.identity` mirror，之前 mutation 已运行 | 保留前面所有有效 mutation；尾段用明确 zero-dimensional 或所有 domain 因素已 lifted、仍有正 Work 的小 fixture 生成 identity=1，先断言生成成功，再删除/改 target 检查失败。当前生成器仍有 identity 分支；不应靠随机真实 anchor 恰好命中，也不应删该分支测试。 |

## 4. 现行等价覆盖的具体依据与剩余缺口

这些是阅读现有测试断言后的映射，不是此次新运行通过声明；文件名称本身不构成等价证明。

| 当前测试 | 实际监测断言 | 对应旧意图/限度 |
|---|---|---|
| `test_source_work_counts::test_collective_work_and_access_repeat_together_without_changing_intrinsic_shape` | real GEMM lift 与不 lift 的 16 次：FLOPs、bytes、读/写 footprint 同为 16 倍；`tl.work.shape` 不变；official repetitions=16 | 单次 shape/有限倍率；不能证明非均匀旧 attention |
| 同文件 `test_cache_uses_supplied_phase_bytes_not_its_own_domain_multiplication` | count 1/3/9/64/512 的 payload=count×4；cache inner_iterations=1、expansion_factor=1；folded 64 的 256 bytes 不再乘 64 | Cache 不重复计算 Work 次数 |
| 同文件 `test_cache_missing_source_count_does_not_reconstruct_it_from_domain`、`test_official_mma_binding_preserves_work_repetitions` | 缺源 count 则无 cache problem/有诊断；MMA 相同 OpSpec 的官方 count/service 按 16 倍 | fail closed、backend 不丢/重算倍率 |
| 同文件 `test_scalar_thread_count_is_not_applied_to_parallel_tile` | scalar/thread 有实际倍率，parallel tile 不再乘 threads；reduction group 与 combine 数独立 | scalar、tile、reduction 的单位不能混同 |
| `test_source_pipeline_finite_candidate::test_nested_finite_assembly_preserves_work_and_source_endpoints` | 五个明确实例与 phase 顺序/latency，sync 无资源，issue/reuse/ready/drain 端点与 offset 精确 | 有限展开保量和依赖；首尾 1/2/4 重合仍建议新增显式小例 |
| 同文件 `test_finite_assembly_requires_exact_work_owner_timings`、`test_actual_finite_instances_reject_periodic_recurrence_and_offsets` | missing/extra/sync timing 键拒绝；有限实际实例不接受 periodic recurrence/offset | 唯一 owner、有限/周期范围分离 |
| `test_source_pipeline_cost_entry::test_cost_binding_rejects_unclosed_accounting` | metadata_work/service、missing cost、duplicate owner 全部在建 DAG 前拒绝 | 正式成本守恒的负例，不依赖旧 ledger |
| `test_source_pipeline::test_async_work_is_owned_once_and_issue_order_is_not_completion_order`、`test_named_arrive_and_wait_are_not_contracted_into_a_self_cycle` | 两个 copy 各唯一 workload owner；issue edge 连 start 不冒充 completion；wait entry/release 分离且 DAG 无自环 | 异步 Work/依赖边界 |
| `test_source_pipeline::test_changed_source_cannot_reuse_event_proof` | 改变来源后的 event proof 不可复用 | 证明绑定；不能替代九种 guarded mutation，后者仍需小 fixture |
| `test_source_pipeline_quantity_context` 中 `test_normalized_maximum_cannot_be_replicated_as_uniform_cta`、`test_exact_bound_context_is_required_and_bound_to_current_bundle`、`test_normalized_access_upper_bound_is_not_a_fixed_tile` | maximum_workload 1…2 不可按统一 trip=2；缺失/过期 context 拒绝；access 上界不是固定 tile | 旧 attention 真实拒绝原因的通用监测；时间数量只接受 exact/inactive_region |
| `test_source_finite_state` 中 nested/state/clear-flag 用例 | 3×4 更新 slots [0,1,2]×4、值 0…11、13 次写；不活跃分支不更新；unknown 不沿用旧值；uninitialized 不等于 unexecuted；clear flag 读 before-state | 持久有限状态/槽位 proof；不代表旧16类已有正式实现 |
| S3 已通过的 clear_accum、explicit dependency、loop-carried dependency、read/overwrite/carry、unordered writers、carry identity 用例 | clear 为 write、非 clear 为 read_write；carry 与 edge 分开；writer 无序则拒绝；loop 是 carry 身份的一部分 | 必须保留，不可整份 S3 删除 |
| S4 `PointwiseAddressProjectionContractTest` | affine 和 mod/floordiv/zero-mul/lossy-cast 的 8 个 float32 logical requests 均 32 bytes；nested 为 256 bytes | 正确 Work traffic 口径，取代旧 unique-address 假设 |
| `test_source_read_broadcast::test_only_full_equal_tables_share_official_value` | W[bx//4] 与 W[(bx+shift)//4] 的完整 region table 相等才共享；shift=1 首 key 相同也不共享 | cache/read-region 的广播证明；不是 Work request 字节去重 |
| `test_source_math_calls::test_real_tir_work_roundtrip_and_official_binding` | 真 TIR 32 elements、单个 typed signature，roundtrip 不变，官方 count=32，SFU/CUDA 与 capacity/service 对应 | 正向 typed SFU/histogram，不代替四个 attention 公式 |
| `test_compute_expression_graph::test_repeated_pure_computation_cost_once_and_explanation` 及相关负例 | add=1、mul=1；只有相同纯表达式共享；dtype/operand order/constants/axis/effects 改变不共享 | 表达式图去重的独立保障 |

`test_source_pipeline_classes` 的有限先展开、非均匀 class 证明和非对称 class 测试保护当前机制，但不能以此消除旧 attention 的未支持事实。旧 mutation 与 conv 一次循环 carry 的特定见证、首尾重合、四个手算公式、identity mirror，仍是审阅后实施需明确补齐的测试，不在本表中冒充已有全覆盖。

## 5. 旧 persistent 正式入口测试的处置

同批全套的旧 persistent capability 成功测试应与本次真实 case 合并审阅：固定真实输入后调用正式入口，断言 `status=projection_unsupported`，native/periodic 不宣称 complete，kernel latency 无数值；诊断必须保留非均匀 source-pipeline quantity 原因，并关联实际动态 loop 的语义对象，不锁永久 `axis:0008`。成本未计算不能伪装为零成本成功。

该测试是**当前真实支持边界测试**，不是新的永久「永远不支持」要求。将来独立语义设计获准恢复支持，应同时替换拒绝断言并验证第 2 节精确枚举、break/guard/有限状态、单次 shape、总量及依赖。当前不应该通过扩大允许 selection policy、使用最大值或补 family shortcut 来强行成功。

## 6. 同批 capability 的新增 CUDA cast 项

`tests/test_tilesight_h200_capability_contract.py::SourceOnlyEntryContractTest::test_gemm_and_attention_compute_work_uses_official_h200_costs` 的 GEMM binding 实际为 tensor/fp16/2097152 加 cuda/fp16/16384，而旧 expected 只列 tensor。此项与旧 attention unsupported 不同：源码已有明确、当前模型已经支持的类型转换。

`tests/fixtures/source_examples/kernels/gemm.py` 分配 float32 `c_local` 和 float16 `c_shared`，K loop 外执行 `T.copy(c_local,c_shared)`。本测试 tile 为 128×128，因此该 epilogue 转换是 **16384 个元素、每 CTA 一次**，不属于 K=256/block_K=64 的四次循环。单次 contraction `2×128×128×64=2097152` FLOPs 与转换的计数单位不同，不能把 cast 再乘 4。

`model/backends/tilesight/operation_costs.py` 对 typed copy conversion 构造 `ScalarWorkSpec(op_class='cast', engine='cuda')`：count=logical_elements，issue dtype 取 destination fp16；semantic FLOPs=0、每元素 issue-equivalent FLOPs=1，capacity contract 为 `generic_cuda_cast_proxy`。因此观察到的附加 binding 符合当前显式代理合同，并不是多算了 16384 个数学 FLOPs；也不能宣称已有专属转换硬件标定。

最小测试处置不是只给 expected 加一个 tuple：按 semantic operation/source copy 归属断言 tensor 与 cast 恰各一个；cast source/destination storage dtype 为 float32→float16、count/issue equivalents=128×128、semantic FLOPs=0、engine CUDA、issue dtype fp16，且 provenance 明确 generic proxy/destination dtype、非专属校准。保留本测试已有官方 resource/service/phase latency 对照；不要通过过滤所有 CUDA binding 来通过测试。实际 tensor 总量的周期 owner 与 epilogue 一次 owner 必须分开。

已有 `test_typed_copy_conversion.py` 的 `test_official_cuda_binding_is_explicitly_a_generic_proxy` 精确断言 count=issue equivalents=8192、semantic FLOPs=0、CUDA/fp16、正 service、`dedicated_conversion_calibration=False`、destination dtype policy 及 proxy reason；`test_execution_count_has_exactly_one_owner` 验证转换/读写同倍率；`test_duplicate_repetition_is_rejected` 拒绝再加 repetitions；`test_conversion_phase_does_not_claim_dedicated_calibration_confidence` 要求 low confidence。它们证明当前合同与上面的解释相符，但本次 real GEMM 的来源与 epilogue 次数仍应在 capability 断言里明确。

## 7. 审阅门槛

本方案不删除任一整份 Stage3/4 文件，不更改产品算法，不更新旧 attention 数值来求绿。先审阅每行断言去向，再实施测试迁移；保留当前缺口和新 collection 对照。新 fixture 必须先通过真实当前入口的正向 baseline，再执行故障注入；不能通过 stub 掩盖正式准入，也不能把旧 case 变为 skip。正式支持边界、Work 正向守恒及 mutation 负例都落地并定向验证后，才可称本批测试整理完成。

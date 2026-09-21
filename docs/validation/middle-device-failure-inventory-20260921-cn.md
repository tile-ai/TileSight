# 中间 IR / device 主路径：全仓未完成项台账

日期：2026-09-21。状态：只读分类初稿，尚未设计审阅，不授权据此直接修复。

## 证据与范围

- 已发布基线：`fe5630959b1709dcad626c25d211b08c81f2b731`。
- 数据来自该交付内的冻结扫描，扫描具体源码身份以原manifest为准，不将后续小补丁追认为扫描版本。
- 272项：194 complete、34 unsupported、41 failed、3 timeout；本台账覆盖78个非complete case，不等同78个独立kernel。
- 原始：仓库相邻 `gemm-lowering-inspection-20260921/device-context/full-scan-results.json`。
- 原始SHA256：`4646f01eea82c6dcad50073b193e96d13bf14e1c133733f5691cbfe201b63bd0`。
- 远端：`/home/ang.gao/device-context-20260921-JWu6ay/formal-full-scan/`。
- 初始分类只读既有 JSON 与源码；后续对两个已核对的安全 builder 做了受控 IR 取证，另对 persistent causal 做了至 values_work 的结构化异常及表达式链取证。均未计算 latency、运行 codegen 或 GPU，也未修改产品。错误文本仅用于事后分组，不成为产品错误码路由。
- JSON伴随表只保留case/status/stage/首要错误摘要，超长错误截断标注；原始完整日志不被覆盖。没有复制异常内嵌的生成CUDA文本。

## 分类与下一步取证

| 类别 | 数量 | 当前能确认什么 | 下一步 |
|---|---:|---|---|
| F01 copy 完成/到达缺少证明 | 23 | 拒绝原因已确认；不是 23 个未知语义操作 | 保留中间层意图与device机制分离；copy机制证据不能替代同步证明。当前新增device同步不在授权范围，先分清哪些可由中间层已有合同解决。 |
| F02 源 kernel 与 device 函数归属不明 | 14 | 当前报错仅证明未满足唯一关联检查，不证明一定存在多个实际 launch | 检查同次host调用及device定义，区分辅助函数、多个真实launch、重复调用。不得先删除唯一性检查。 |
| F03 节点清单与语义遍历不一致 | 14 | 最小反例及 NSA 真实例已证实按对象去重与按出现位置遍历不一致；其余例尚需核对 | 统一语句位置、对象身份及表达式使用关系，不按 kernel 类别补节点。 |
| F04 builder 返回前提前编译 | 4 | 已核实工厂内部调用JIT；其中2项进入NVCC，2项在sm_50 lowering失败 | 测例工具改为提供未编译builder/PrimFunc的方案，先审阅；不能只把提前编译target改为sm_90a。停止无防护重跑。 |
| F05 import 阶段查询 GPU | 2 | 冻结日志确认无可见GPU时import失败 | 检查模块级查询与测试入口组织，独立保留真实依赖边界，不假造设备返回值。 |
| F06 Work 报告拒绝不完整图 | 3 | 三例保存的 assessment 均为 unresolved_dependency_order；这是下游错误 | 追溯具体未定依赖；不放宽报告要求来出数。 |
| F07 必要工作量计数未求解 | 2 | persistent causal 复现 SOURCE_VALUE_UNSUPPORTED 且 required_inputs 为空；另一例待核对 | 沿表达式依赖归约到输入/CTA上下文；核对有限范围传播，不按变量名猜值。 |
| F08 语义调用记录不一致及未注册调用 | 1 | FP8 attention同时报告payload不一致和未知调用 | 先确认中间IR边界、调用嵌套及记录身份；未知extern不擅自赋语义。 |
| F09 实际 lowering 约束不满足 | 1 | sm_90a下显式WGMMA，M=16/N=64/K=64被编译器拒绝 | 核对测例选择/合法配置；编译器拒绝不通过模型fallback绕过。 |
| F10 分析总时间超过360秒 | 3 | Argmax/Argmin停values_work；persistent GQA停tilesight_native | 先用采样栈或阶段计时定位热点，不能据阶段名直接断言DAG搜索或只提高时限。 |
| F11 其他 native 分析未支持 | 11 | 通用pending摘要下包含多种原因，必须再分 | 7项finite sync证明、1项非均匀执行驻留/波次条件、2项access-version证明、1项CTA分派/数据依赖；需各自核查，不能合并为同一个修复。 |

## 顺序与边界

manifest统一由独立session先完成设计审阅和实施。主session目前仅整理失败证据。
分类修复、真实反例及各组验收见 [修复方案初稿](../plans/middle-device-failure-remediation-plan-20260921-cn.md)。
随后优先调查F03节点清单不一致和F06下游报告拒绝，形成有具体正反例与验收条件的方案，再独立审阅。
F02必须先检查实际host/device关联，不能把“函数数目不为1”直接归为多kernel模型能力缺失。
F04/F05归测试入口；不再无防护执行已知提前编译入口，不启用GPU来掩盖源码入口问题。
F01/F11涉及完成与依赖，不能借本次扫描自动扩大到完整device同步或拆细Phase；如需要超出当前边界，先讨论。
超时需定位热点后另定优化方案。所有类别都保留原失败，不靠删边、改期望或放松身份校验变绿。

## 逐项清单

### F01 copy 完成/到达缺少证明（23项）

| case ID | 原状态/阶段 | 原始错误摘要 |
|---|---|---|
| `attention-bwd-f16-s8192-h16-kv16` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0000; tma_bundled_arrival_unproved:operation:0001; tma_bundled_arrival_unproved:operation:0002; tma_bundled_arrival_unproved:operation:0003; tma_bundled_arrival_unproved:operation:0004; tma_bundled_arrival_unproved:operation:0005 |
| `attention-bwd-f16-s8192-h16-kv4` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0000; tma_bundled_arrival_unproved:operation:0001; tma_bundled_arrival_unproved:operation:0002; tma_bundled_arrival_unproved:operation:0003; tma_bundled_arrival_unproved:operation:0004; tma_bundled_arrival_unproved:operation:0005 |
| `attention-decode-nosplit-f16-k8192` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0000; tma_bundled_arrival_unproved:operation:0001; tma_bundled_arrival_unproved:operation:0002 |
| `attention-mha-paged-decode-nosplit-k8192` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0000; tma_bundled_arrival_unproved:operation:0003; tma_bundled_arrival_unproved:operation:0004 |
| `attention-paged-decode-nosplit-k8192` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0000; tma_bundled_arrival_unproved:operation:0003; tma_bundled_arrival_unproved:operation:0004 |
| `attention-sliding-f16-s8192` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0000; tma_bundled_arrival_unproved:operation:0001; tma_bundled_arrival_unproved:operation:0002 |
| `attention-sliding-varlen-s8192` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0002; tma_bundled_arrival_unproved:operation:0005; tma_bundled_arrival_unproved:operation:0006 |
| `bmm-f16-b2-8192` | unsupported / tilesight_native | managed_copy_actual_completion_unproved:operation:0001; managed_copy_actual_completion_unproved:operation:0002; managed_copy_actual_completion_unproved:operation:0003; managed_copy_actual_completion_unproved:operation:0004; managed_copy_actual_completion_unproved:operation:0005; managed_copy_actual_completion_unproved:operation:0006 |
| `bmm-fp8-b1-8192` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0001 |
| `conv1d_pointwise_kernel-explicit-f16` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0000 |
| `conv2d_1x1_kernel-explicit-f16` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0001 |
| `deltanet-decode-fp32-b64-h16-d128` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0012 |
| `deltanet-decode-native-b64-h16-d128` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0001; managed_copy_actual_completion_unproved:operation:0013; managed_copy_actual_completion_unproved:operation:0014 |
| `gated_deltanet-decode-fp32-b64-h16-d128` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0015 |
| `gated_deltanet-decode-native-b64-h16-d128` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0015 |
| `gdn-dh-segment-boundary-scan-tl-s8192` | unsupported / tilesight_native | managed_copy_actual_completion_unproved:operation:0001; managed_copy_actual_completion_unproved:operation:0002; managed_copy_actual_completion_unproved:operation:0006 |
| `gemv-smallbatch-m1-n2048-k8192` | unsupported / tilesight_native | managed_copy_actual_completion_unproved:operation:0001; managed_copy_actual_completion_unproved:operation:0002; managed_copy_actual_completion_unproved:operation:0003; managed_copy_actual_completion_unproved:operation:0004 |
| `gemv-smallbatch-m2-n2048-k8192` | unsupported / tilesight_native | managed_copy_actual_completion_unproved:operation:0001; managed_copy_actual_completion_unproved:operation:0002; managed_copy_actual_completion_unproved:operation:0003; managed_copy_actual_completion_unproved:operation:0004 |
| `gla-decode-fp32-b64-h16-d128` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0012 |
| `gla-decode-native-b64-h16-d128` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0004; managed_copy_actual_completion_unproved:operation:0013; managed_copy_actual_completion_unproved:operation:0014 |
| `unmapped-gemm-basic-f16-8192` | unsupported / tilesight_native | managed_copy_actual_completion_unproved:operation:0001; managed_copy_actual_completion_unproved:operation:0002; managed_copy_actual_completion_unproved:operation:0003; managed_copy_actual_completion_unproved:operation:0004 |
| `unmapped-gqa-wgmma-prefill-8192` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0000; tma_bundled_arrival_unproved:operation:0001; tma_bundled_arrival_unproved:operation:0002 |
| `unmapped-mha-decode-nosplit-8192` | unsupported / tilesight_native | tma_bundled_arrival_unproved:operation:0000; tma_bundled_arrival_unproved:operation:0001; tma_bundled_arrival_unproved:operation:0002 |

### F02 源 kernel 与 device 函数归属不明（14项）

| case ID | 原状态/阶段 | 原始错误摘要 |
|---|---|---|
| `attention-decode-bs1-f16-k8192` | failed / lowering | DEVICE_KERNEL_AMBIGUOUS: single source/host/device kernel association required |
| `attention-decode-bs1-rope-f16-k8192` | failed / lowering | DEVICE_KERNEL_AMBIGUOUS: single source/host/device kernel association required |
| `attention-decode-split-f16-k8192` | failed / lowering | DEVICE_KERNEL_AMBIGUOUS: single source/host/device kernel association required |
| `attention-mha-paged-decode-split-k8192` | failed / lowering | DEVICE_KERNEL_AMBIGUOUS: single source/host/device kernel association required |
| `attention-mla-decode-split2-k8192` | failed / lowering | DEVICE_KERNEL_AMBIGUOUS: single source/host/device kernel association required |
| `attention-paged-decode-bs1-k8192` | failed / lowering | DEVICE_KERNEL_AMBIGUOUS: single source/host/device kernel association required |
| `attention-paged-decode-split-k8192` | failed / lowering | DEVICE_KERNEL_AMBIGUOUS: single source/host/device kernel association required |
| `conv2d_symmetric_kernel-explicit-f16` | failed / lowering | DEVICE_KERNEL_AMBIGUOUS: single source/host/device kernel association required |
| `conv3d_ndhwc_kernel-explicit-f16` | failed / lowering | DEVICE_KERNEL_AMBIGUOUS: single source/host/device kernel association required |
| `engram-bwd` | failed / lowering | DEVICE_KERNEL_AMBIGUOUS: single source/host/device kernel association required |
| `engram-fwd` | failed / lowering | DEVICE_KERNEL_AMBIGUOUS: single source/host/device kernel association required |
| `mhc-pre` | failed / lowering | DEVICE_KERNEL_AMBIGUOUS: single source/host/device kernel association required |
| `unmapped-mha-decode-paged-ws-8192` | failed / lowering | DEVICE_KERNEL_AMBIGUOUS: single source/host/device kernel association required |
| `unmapped-mha-decode-split-8192` | failed / lowering | DEVICE_KERNEL_AMBIGUOUS: single source/host/device kernel association required |

### F03 节点清单与语义遍历不一致（14项）

| case ID | 原状态/阶段 | 原始错误摘要 |
|---|---|---|
| `attention-nsa-selected-s8192-h16-d128` | failed / semantic_graph | IR node Evaluate is absent from the remaining census |
| `attention-nsa-topk-s8192-h16-d128` | failed / semantic_graph | IR node Evaluate is absent from the remaining census |
| `deltanet-bwd-carry-s8192` | failed / semantic_graph | IR node Evaluate is absent from the remaining census |
| `deltanet-fwd-state-s8192` | failed / semantic_graph | IR node Evaluate is absent from the remaining census |
| `fp8-lightning-indexer` | failed / semantic_graph | IR node BufferStore is absent from the remaining census |
| `gdn-dh-recurrence-bwd-tl-s8192` | failed / semantic_graph | IR node Evaluate is absent from the remaining census |
| `gdn-h-recurrence-tl-s8192` | failed / semantic_graph | IR node Evaluate is absent from the remaining census |
| `gdn-prefill-dense-group-start-scan-bthd-tl-s8192` | failed / semantic_graph | IR node Evaluate is absent from the remaining census |
| `gdn-prefill-group-transition-summary-bthd-tl-s8192` | failed / semantic_graph | IR node Evaluate is absent from the remaining census |
| `gdn-prefill-grouped-replay-bthd-tl-s8192` | failed / semantic_graph | IR node Evaluate is absent from the remaining census |
| `gdn-prefill-h-recurrence-bthd-tl-s8192` | failed / semantic_graph | IR node Evaluate is absent from the remaining census |
| `gla-fwd-state-s8192` | failed / semantic_graph | IR node Evaluate is absent from the remaining census |
| `mamba-chunk-state` | failed / semantic_graph | IR node Evaluate is absent from the remaining census |
| `unmapped-gqa-general-prefill-8192` | failed / semantic_graph | IR node Evaluate is absent from the remaining census |

### F04 builder 返回前提前编译（4项）

| case ID | 原状态/阶段 | 原始错误摘要 |
|---|---|---|
| `gdn-prefill-blocksolve-A-bthd-tl-s8192` | failed / get_tir | builder内部lowering: async copy需要SM80+, 实际sm_50 |
| `gdn-prefill-chunk-local-cumsum-bhtd-tl-s8192` | failed / get_tir | builder内部NVCC: sm_50 unsupported |
| `gdn-prefill-chunk-local-cumsum-bthd-tl-s8192` | failed / get_tir | builder内部NVCC: sm_50 unsupported |
| `gdn-production-blocksolve-no-gate` | failed / get_tir | builder内部lowering: async copy需要SM80+, 实际sm_50 |

### F05 import 阶段查询 GPU（2项）

| case ID | 原状态/阶段 | 原始错误摘要 |
|---|---|---|
| `gdn-production-chunk-offsets` | failed / get_tir | import查询GPU: No CUDA GPUs are available |
| `gdn-production-fused-gdr-s8192` | failed / get_tir | import查询GPU: No CUDA GPUs are available |

### F06 Work 报告拒绝不完整图（3项）

| case ID | 原状态/阶段 | 原始错误摘要 |
|---|---|---|
| `attention-mla-decode-split1-k8192` | failed / work_report | source Work requires a complete SourceDAG |
| `shared-expert-dense-down` | failed / work_report | source Work requires a complete SourceDAG |
| `shared-expert-dense-gate-up` | failed / work_report | source Work requires a complete SourceDAG |

### F07 必要工作量计数未求解（2项）

| case ID | 原状态/阶段 | 原始错误摘要 |
|---|---|---|
| `moe-grouped-gemm-tight` | failed / values_work | cannot determine required workload count |
| `unmapped-gqa-ws-persistent-causal-8192` | failed / values_work | cannot determine required workload count |

### F08 语义调用记录不一致及未注册调用（1项）

| case ID | 原状态/阶段 | 原始错误摘要 |
|---|---|---|
| `attention-dense-fp8-s8192` | failed / semantic_graph | invalid vNext plan bundle: VNEXT_CALL_PAYLOAD_CONSERVATION_MISMATCH: operation payload and authoritative call occurrence disagree (details={'operation_id': 'operation:0036', 'call_occurrence_id': 'call:0042', 'mismatches': ('operation.call_identity', 'payload.call_identity', 'argument_expr_ids', 'result_expr_ids')}); VNEXT_UNKNOWN_EXPRESSION_CALL_EFFECT: Expression call tirx.type_annotation has no registered semantic effect; VNEXT_UNKNOWN_EXPRESSION_CALL_EFFECT: Expression call tirx.tvm_access_p [详见原始结果] |

### F09 实际 lowering 约束不满足（1项）

| case ID | 原状态/阶段 | 原始错误摘要 |
|---|---|---|
| `attention-dsa-ws-decode-q1-k8192` | failed / lowering | T.wgmma_gemm() requires Hopper WGMMA lowering, but constraints were not satisfied. Got target={"kind":"cuda","tag":"","keys":["cuda","gpu"],"host":{"kind":"c","tag":"","keys":["cpu"]},"max_num_threads":1024,"thread_warp_size":32,"arch":"sm_90a"}, A(scope=shared.dyn, dtype=float16), B(scope=shared.dyn, dtype=float16), C(scope=local.fragment, dtype=float32), M=16, N=64, K=64. |

### F10 分析总时间超过360秒（3项）

| case ID | 原状态/阶段 | 原始错误摘要 |
|---|---|---|
| `argmax-cta-f16-8192x8192` | timeout / values_work | 达到360秒总时限，未取得最终结果 |
| `argmin-cta-f16-8192x8192` | timeout / values_work | 达到360秒总时限，未取得最终结果 |
| `unmapped-gqa-ws-persistent-noncausal-8192` | timeout / tilesight_native | 达到360秒总时限，未取得最终结果 |

### F11 其他 native 分析未支持（11项）

| case ID | 原状态/阶段 | 原始错误摘要 |
|---|---|---|
| `attention-decode-nosplit-rope-f16-k8192` | unsupported / tilesight_native | async_projection_pending: explicit source operations or synchronization are not covered by an approved periodic projection; event lowering requires a complete finite synchronization proof |
| `conv1d_kernel-explicit-f16` | unsupported / tilesight_native | async_projection_pending: explicit source operations or synchronization are not covered by an approved periodic projection; nonuniform_pipeline_requires_single_resident_single_wave_singleton_cluster |
| `conv2d_kernel-explicit-f16` | unsupported / tilesight_native | async_projection_pending: explicit source operations or synchronization are not covered by an approved periodic projection; event lowering requires a complete finite synchronization proof |
| `conv3d_kernel-explicit-f16` | unsupported / tilesight_native | async_projection_pending: explicit source operations or synchronization are not covered by an approved periodic projection; event lowering requires a complete finite synchronization proof |
| `gdn-prefill-recompute-w-u-from-A-bthd-tl-s8192` | unsupported / tilesight_native | async_projection_pending: explicit source operations or synchronization are not covered by an approved periodic projection; finite execution class requires complete access-version proof |
| `gemm-w4a16-decode-k8192` | unsupported / tilesight_native | async_projection_pending: explicit source operations or synchronization are not covered by an approved periodic projection; event lowering requires a complete finite synchronization proof |
| `gemm-w4a16-dense-k8192` | unsupported / tilesight_native | async_projection_pending: explicit source operations or synchronization are not covered by an approved periodic projection; event lowering requires a complete finite synchronization proof |
| `group_conv2d_kernel-explicit-f16` | unsupported / tilesight_native | async_projection_pending: explicit source operations or synchronization are not covered by an approved periodic projection; event lowering requires a complete finite synchronization proof |
| `group_conv3d_kernel-explicit-f16` | unsupported / tilesight_native | async_projection_pending: explicit source operations or synchronization are not covered by an approved periodic projection; event lowering requires a complete finite synchronization proof |
| `grouped-gemm-nt-m8192-g8` | unsupported / tilesight_native | async_projection_pending: explicit source operations or synchronization are not covered by an approved periodic projection; source_cta_partition_incomplete:(('block_dependent_structural_state_update:access:0020', 'state_dependent_block_control:control:0003', 'state_dependent_block_control:control:0011', 'unproved_structural_data_read:access:0004', 'unproved_structural_data_read:access:0006', 'unproved_structural_data_read:access:0008', 'unproved_structural_data_read:access:0011', 'unproved_struc [详见原始结果] |
| `mamba-chunk-scan` | unsupported / tilesight_native | async_projection_pending: explicit source operations or synchronization are not covered by an approved periodic projection; periodic folding requires complete access-version proof |

# TileOps 全 kernel 通用数值路径扫描（R6）

> 本轮只观测并登记问题，不修改 decoder、semantic、topology、Work、cost 或 TileSight assembly 规则；不比较 CUPTI。
>
> 历史说明：这是 W0 之前的只读基线。后续 access audit 证明其中 4 个 latency 漏算 direct-global non-transfer service，W1 已主动撤回；不要把本页的 6 个 latency 当作当前支持声明。见 [W0/W1 实施报告](internal/work-facet-w0-w1-implementation-report-cn.md)。

## 扫描口径

- TileOps revision：`95ba6cae78856ec2f610535fde3d44df198d39e8`
- 静态发现：226 个 kernel class
- 官方测试可提供 concrete specialization：191 个
- 真正进入 adapter 公共 API：163 个
- semantic 完整：150 个
- 至少一个 TileSight request 产出 latency：6 个
- 所有正式 request 均完成：5 个
- GPU/calibration：H200，`h200-sm90a-1500mhz-work-v1`；结果不是 CUPTI 准确度验证。

扫描单位是每个 kernel class 的一个官方 concrete specialization，不穷举 shape/dtype 参数空间。Op 只作为来源信息，支持结论针对 kernel。

## 互斥结果

| 最早边界 | class 数 | 含义 |
|---|---:|---|
| `static_without_concrete_fixture` | 35 | 静态发现，但官方测试未提供可重建 specialization；不判定支持与否 |
| `precall_builder_unavailable` | 28 | 已捕获真实 Kernel，但 pre-call 时没有 `get_tir`/PrimFunc 入口；属于入口面缺口 |
| `entry_failed` | 9 | specialization 无法按当前公共入口 materialize |
| `semantic_failed` | 4 | 已得到 TIR，但 semantic 建树硬失败 |
| `readiness_partial` | 138 | semantic 完整，但 Work/topology/compile readiness 不闭合 |
| `numeric_blocked` | 6 | readiness 完整，但 cost composition/calibration 未产生数值 |
| `latency_produced` | 6 | 至少一个正式 TileSight request 返回正数 latency |

结论：当前不能声称 TileOps 全仓已支持。通用路径能自然覆盖少量 GEMM/attention/conv/elementwise/Mamba 实例，但主要缺口集中在 Work 证明、表达式语义、入口 materialization 和 cost composition。

## 已产出 latency 的 kernel

| kernel | request | scope | latency |
|---|---|---|---:|
| `tileops.kernels.attention.gqa_fwd_ws.GQAFwdWsPersistentCausalKernel` | `periodic.primary` | homogeneous_persistent_steady_middle_ii_only / `schedule.persistent.class_2.steady_middle` | 1.973775 us |
| `tileops.kernels.attention.gqa_fwd_ws.GQAFwdWsPersistentCausalKernel` | `periodic.primary` | homogeneous_persistent_steady_middle_ii_only / `schedule.persistent.class_3.steady_middle` | 1.973775 us |
| `tileops.kernels.bmm.BmmKernel` | `native.full_kernel` | kernel_duration_no_host_dispatch | 0.287174 us |
| `tileops.kernels.bmm.BmmKernel` | `periodic.primary` | semantic_loop_steady_ii / `schedule.loop.loop.0006` | 0.381954 us |
| `tileops.kernels.convolution.Conv2d1x1Kernel` | `native.full_kernel` | kernel_duration_no_host_dispatch | 0.932970 us |
| `tileops.kernels.elementwise.BitwiseNotFwdKernel` | `native.full_kernel` | kernel_duration_no_host_dispatch | 0.069196 us |
| `tileops.kernels.grouped_gemm.grouped_gemm.GroupedGemmKernel` | `periodic.primary` | semantic_loop_steady_ii / `schedule.loop.loop.0005` | 0.789590 us |
| `tileops.kernels.mamba.cb_producer.CBProducerKernel` | `native.full_kernel` | kernel_duration_no_host_dispatch | 0.395830 us |

一个 class 可能只完成 periodic request、而 full-native request 仍失败；因此这里的口径是“至少一个 latency”，不是“所有请求完整”。

## 问题族

| diagnostic | 受影响 class | 出现次数 |
|---|---:|---:|
| `ARTIFACT_INVALID` | 13 | 13 |
| `COMPILATION_FAILED` | 1 | 1 |
| `DAG_COST_CALIBRATION_MISSING` | 1 | 2 |
| `DAG_COST_COMPOSITION_FAILED` | 6 | 18 |
| `DAG_MULTIPLE_LAUNCH_DOMAINS_UNSUPPORTED` | 5 | 5 |
| `DAG_MULTIPLE_LAUNCH_WORKLOAD_UNASSEMBLED` | 5 | 5 |
| `DAG_PHASE_WORK_INCOMPLETE` | 138 | 546 |
| `DAG_STRUCTURAL_PROOF_INCOMPLETE` | 13 | 28 |
| `DAG_STRUCTURAL_SEMANTIC_INCOMPLETE` | 50 | 50 |
| `DAG_WORK_EXPRESSION_UNSUPPORTED` | 47 | 104 |
| `DAG_WORK_OPAQUE` | 48 | 80 |
| `DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE` | 93 | 225 |
| `DAG_WORK_POINTWISE_FOOTPRINT_SYMBOLIC` | 1 | 2 |
| `DAG_WORK_POINTWISE_SYMBOLIC` | 8 | 125 |
| `DAG_WORK_TRANSFER_SYMBOLIC` | 4 | 10 |
| `VNEXT_TILEOP_SEMANTIC_HANDLER_MISSING` | 1 | 1 |
| `VNEXT_UNKNOWN_EXPRESSION_CALL_EFFECT` | 47 | 75 |
| `VNEXT_UNKNOWN_STATEMENT_CALL_EFFECT` | 3 | 5 |

完整的 `diagnostic → kernel class` 集合、每个 kernel 的来源 Op、测试入口、阶段状态和 numeric payload 均保存在同目录 JSON 中。后续修复应按问题族统一设计，再重跑全量扫描；本轮不接受逐 kernel hotfix。

## 硬失败明细

| kernel | 边界 | error |
|---|---|---|
| `tileops.kernels.bmm.BmmFp8Kernel` | `compilation` | TileLang compilation failed — Check failed: (replaced.defined()) is false: ProducerConsumerWS: failed to replace pipeline loop |
| `tileops.kernels.dropout.DropoutKernel` | `entry` | TileLang kernel could not be materialized — missing a required argument: 'threads_arg' |
| `tileops.kernels.reduction.logsumexp.LogSumExpKernel` | `entry` | TileLang kernel could not be materialized — _logsumexp_kernel_single.<locals>._func() got an unexpected keyword argument 'tile_n' |
| `tileops.kernels.reduction.softmax.SoftmaxKernel` | `entry` | TileLang kernel could not be materialized — _softmax_kernel_single.<locals>._func() got an unexpected keyword argument 'tile_n' |
| `tileops.kernels.rope.RopeLlama31Kernel` | `entry` | TileLang kernel could not be materialized — missing a required argument: 'threads_arg' |
| `tileops.kernels.rope.RopeLongRopeKernel` | `entry` | TileLang kernel could not be materialized — missing a required argument: 'threads_arg' |
| `tileops.kernels.rope.RopeNeoxKernel` | `entry` | TileLang kernel could not be materialized — missing a required argument: 'threads_arg' |
| `tileops.kernels.rope.RopeNeoxPositionIdsKernel` | `entry` | TileLang kernel could not be materialized — missing a required argument: 'threads_arg' |
| `tileops.kernels.rope.RopeNonNeoxKernel` | `entry` | TileLang kernel could not be materialized — missing a required argument: 'threads_arg' |
| `tileops.kernels.rope.RopeYarnKernel` | `entry` | TileLang kernel could not be materialized — missing a required argument: 'threads_arg' |
| `tileops.kernels.convolution.Conv2dSymmetricKernel` | `semantic` | semantic TIR analysis failed — MMA lowering policy requires a positive rank-3 warp tile |
| `tileops.kernels.gemm.GemmFp8BlockScaledKernel` | `semantic` | semantic TIR analysis failed — unsupported floating literal dtype: 'float8_e4m3fn' |
| `tileops.kernels.gemm.GemmFp8EpilogueKernel` | `semantic` | semantic TIR analysis failed — unsupported floating literal dtype: 'float8_e4m3fn' |
| `tileops.kernels.topk_selector.TopkSelectorKernel` | `semantic` | semantic TIR analysis failed — invalid vNext plan bundle: VNEXT_UNKNOWN_EXPRESSION_CALL_EFFECT: Expression call tirx.reinterpret has no registered semantic effect; VNEXT_UNKNOWN_EXPRESSION_CALL_EFFECT: Expression call tirx.bitwise_not has no registered semantic effect; VNEXT_UNKNOWN_EXPRESSION_CALL_EFFECT: Expression call tirx.reinterpret has no registered semantic effect; VNEXT_UNKNOWN_EXPRESSION_CALL_EFFECT: Expression call tl.access_ptr has no registered semantic effect; VNEXT_UNKNOWN_STATEMENT_CALL_EFFECT: Statement call… |

## 后续统一修改边界

1. 先解决 concrete entry/materialization 的统一协议，不在 scanner 中猜 kernel family。
2. 再按 expression effect、address/footprint proof、transfer symbolic、multi-launch topology 四类扩充通用事实与证明能力。
3. semantic/readiness 闭合后，集中解决 cost composition 与 calibration 覆盖；不得用 fallback 数字伪造 latency。
4. 每轮修改后重跑相同 226/191 分母，并检查旧问题集合是否按预期收缩、是否产生新回归。

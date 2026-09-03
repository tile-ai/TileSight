# TileOps 全仓模型与 CUPTI 暂定诊断分析

> CUPTI 测量证据本身满足正式捕获合同；但旧测量与新预测尚未通过独立于预测版本的 StableWorkloadIdentity 连接。因此误差表只用于形成待验证假设，不属于正式跨版本比较或最终验收。

- `analysis_digest=8287ec74a97e152e76b1c5309b122bba0d4b31ec112d73e0d43d47d400c5922f`
- `comparison_status=provisional`
- `measurement_evidence_formal=True`
- `cross_version_identity_verified=False`
- `prediction_identity_verified=False`
- `measurement_identity_verified=False`
- `formal_comparison_eligible=False`
- `formal_acceptance_eligible=False`

## 结果

- 可比较 kernel：134/134。
- 误差不超过 25%：5 个。
- 误差超过 25%：129 个；其中126 个低估、3 个高估。
- CUPTI 测量证据满足正式合同：`True`；稳定 workload 身份连接：`False`；prediction 身份绑定：`False`；measurement 身份绑定：`False`；正式跨版本比较可用：`False`。
- 本轮在全仓总体上包含小、中、大输入，但每个 kernel class 只有一个官方测例；最终逐 workload 的 3×3 尺度验收清单尚未冻结。

暂定连接显示 GQA 的完整 kernel 预测进入误差范围，也显示 GroupedGemm 原先的 64 倍访存重复投影已经消失；这些跨版本数值仍需稳定 workload 身份重测确认。短 kernel 的完整执行边界尚未定标，因此当前通过率主要用于定位定标缺口。

## 测试条件

| 项目 | 值 |
|---|---|
| 当前模型 revision | `e47c69b5a8ea90ee823253a35520cdfadf825b5c` |
| TileOps revision | `95ba6cae78856ec2f610535fde3d44df198d39e8` |
| TileSight source SHA-256 | `5b976b62fb2d4041094512d4594429bfe95aa7925c0ca9c0de18d22f2f7d0316` |
| GPU | NVIDIA H200，物理 GPU 2，`GPU-777ba55d-d138-d53a-4036-ffeba650c10f` |
| 锁频 | SM 1500 MHz；显存 3201 MHz |
| 计时 | CUPTI Activity via Nsight Systems；不用 CUDA event |
| 预热/采样 | 5 / 20 次；比较中位数 |
| 输入地址 | 每次采样互不重叠：`True` |
| 捕获校验 | 精确匹配编译产物函数名：`True`；GPU 干扰采样间隔 0.2 s |
| CUPTI 汇总 | `/home/ang.gao/tilesight-model-cupti-run-255a143/cupti-formal-summary-v2.json` |
| 当前模型扫描 | `/home/ang.gao/tilesight-model-cupti-run-255a143/candidate-e47c69b-shards-v2` |
| CUPTI 汇总摘要 | `5d6c14645142f63fa371ba20f85b0355df282c088baa4fc4cdcf724885ffebb5` |

总体输入规模覆盖：

| 输入规模 | 案例数 |
|---|---:|
| large | 44 |
| medium | 45 |
| small | 45 |

总体实测时长覆盖：

| CUPTI 时长 | 案例数 |
|---|---:|
| 10_to_100_us | 8 |
| at_least_100_us | 1 |
| under_10_us | 125 |

## 超限问题汇总

| 初步类别 | 数量 |
|---|---:|
| 多波组合低估 | 6 |
| phase 工作量或成本高估 | 3 |
| 单波执行低估 | 120 |

按现有 TileOps 目录归组的数量：

- elementwise：78。
- norm：9。
- pool：8。
- reduction：6。
- rope：6。
- convolution：5。
- mamba：4。
- gated_deltanet_recurrence：2。
- moe：2。
- bmm：1。
- deltanet_recurrence：1。
- engram：1。
- gemm：1。
- gemm_w4a16：1。
- gemm_w4a16_decode：1。
- gla_recurrence：1。
- grouped_gemm：1。
- mhc：1。

上述归组只用于安排验证，不把目录名作为模型分派条件。真正的修正只能依赖 phase、工作量、地址、循环、依赖和物理资源等事实。

## 每个超限案例

| kernel | 测例 | 模型 (µs) | CUPTI P10/中位/P90 (µs) | 误差 | 执行波数 | 驻留上限/本波有效值 | 初步分析 |
|---|---|---:|---:|---:|---:|---:|---|
| `tileops.kernels.elementwise.SinusoidalFwdKernel` | `tests/ops/test_kernel_map_install.py::test_generative_op_also_defers_to_the_backend[SinusoidalFwdOp-kwargs1]` | 4.114 | 1.501 / 1.536 / 1.600 | +167.9% | 1 | 8/1 | 模型按完整并行域计费，而写入谓词只激活其中一部分；需核对谓词后的有效元素数是否同时约束计算量和访存量。 |
| `tileops.kernels.grouped_gemm.grouped_gemm.GroupedGemmKernel` | `tests/ops/test_grouped_gemm.py::test_grouped_gemm[16384-4-4864-4096-dtype0-False-True-False]` | 3074.315 | 1431.253 / 1437.266 / 1450.652 | +113.9% | 13 | 3/3 | 重复投影已消除，但仍高估约两倍；优先核查跨 CTA 的 A/B 数据复用、实际内存层级和单 CTA 周期成本，不能再改重复次数。 |
| `tileops.kernels.elementwise.ReciprocalFwdKernel` | `tests/ops/test_elementwise_compile.py::test_reciprocal_int_promotion_compiles[dtype0]` | 0.003 | 1.152 / 1.184 / 1.184 | -99.7% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.AbsFwdKernel` | `tests/ops/test_kernel_map_install.py::test_autotune_reaches_elementwise_entries` | 0.005 | 0.989 / 0.992 / 0.995 | -99.5% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.NegFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[NegFwdOp]` | 0.005 | 0.960 / 0.992 / 1.024 | -99.5% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.mhc.mhc_post.MHCPostKernel` | `tests/ops/test_mhc.py::test_mhc_post_op[1-4-1280-dtype0-False]` | 0.008 | 1.088 / 1.120 / 1.120 | -99.2% | 1 | 16/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.GeFwdKernel` | `tests/ops/test_comparison.py::test_ge_op[4096-dtype0]` | 0.011 | 0.960 / 0.992 / 0.992 | -98.9% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.LeFwdKernel` | `tests/ops/test_comparison.py::test_le_op[4096-dtype0]` | 0.011 | 0.960 / 0.992 / 0.992 | -98.9% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.EqFwdKernel` | `tests/ops/test_comparison.py::test_eq_op[4096-dtype0]` | 0.011 | 0.960 / 0.976 / 0.992 | -98.9% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.NeFwdKernel` | `tests/ops/test_comparison.py::test_ne_op[4096-dtype0]` | 0.011 | 0.960 / 0.976 / 0.992 | -98.9% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.GtFwdKernel` | `tests/ops/test_comparison.py::test_gt_op[4096-dtype0]` | 0.011 | 0.960 / 0.960 / 0.992 | -98.9% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.LtFwdKernel` | `tests/ops/test_comparison.py::test_lt_op[4096-dtype0]` | 0.011 | 0.960 / 0.960 / 0.992 | -98.9% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.PowFwdKernel` | `tests/ops/test_binary_arith.py::test_binary_arith_op[4096-dtype0-pow]` | 0.030 | 2.656 / 2.656 / 2.659 | -98.9% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.IsfiniteFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[IsfiniteFwdOp]` | 0.011 | 0.928 / 0.960 / 0.963 | -98.8% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.IsnanFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[IsnanFwdOp]` | 0.011 | 0.928 / 0.960 / 0.963 | -98.8% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.DivFwdKernel` | `tests/ops/test_binary_arith.py::test_binary_arith_op[4096-dtype0-div]` | 0.015 | 1.152 / 1.168 / 1.184 | -98.8% | 1 | 6/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.moe.unpermute.MoeUnpermuteKernel` | `tests/ops/test_moe_compile.py::test_unpermute_owns_its_graph_nodes` | 0.015 | 1.152 / 1.184 / 1.219 | -98.7% | 1 | 1/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.moe.permute_align.MoePermuteAlignKernel` | `tests/ops/test_moe_compile.py::test_leaf_op_owns_its_graph_nodes[permute_align]` | 0.020 | 1.472 / 1.504 / 1.536 | -98.7% | 1 | 5/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.ErfFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[ErfFwdOp]` | 0.015 | 1.152 / 1.152 / 1.184 | -98.7% | 1 | 6/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.AddFwdKernel` | `tests/ops/test_binary_arith.py::test_add_same_shape[4096-dtype0]` | 0.015 | 0.992 / 1.024 / 1.024 | -98.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.MulFwdKernel` | `tests/ops/test_binary_arith.py::test_binary_arith_op[4096-dtype0-mul]` | 0.015 | 0.992 / 1.024 / 1.024 | -98.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.CeilFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[CeilFwdOp]` | 0.015 | 0.992 / 1.024 / 1.027 | -98.5% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.FloorFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[FloorFwdOp]` | 0.015 | 0.992 / 1.024 / 1.056 | -98.5% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.RoundFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[RoundFwdOp]` | 0.015 | 0.992 / 1.024 / 1.056 | -98.5% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.LerpFwdKernel` | `tests/ops/test_binary_arith.py::test_lerp_op[4096-dtype0]` | 0.015 | 0.960 / 0.960 / 0.992 | -98.5% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.TruncFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[TruncFwdOp]` | 0.015 | 0.992 / 0.992 / 1.056 | -98.5% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.MaskedFillTensorValueFwdKernel` | `tests/ops/test_special_elementwise_conformance.py::test_masked_fill_tensor_value[dtype0-input_shape0-mask_shape0]` | 0.020 | 1.181 / 1.280 / 1.408 | -98.4% | 1 | 4/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.SignFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[SignFwdOp]` | 0.023 | 1.376 / 1.408 / 1.440 | -98.4% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.mamba.ssd_state_passing.SSDStatePassingFwdKernel` | `tests/ops/test_mamba.py::test_ssd_state_passing_fwd[1-2-4-32-dtype0-False]` | 0.018 | 0.992 / 1.024 / 1.056 | -98.2% | 1 | 16/1 | 短递推 kernel 的依赖链完成延迟未被吞吐模型覆盖；需按依赖链长度、线程数和 active CTA 独立定标。 |
| `tileops.kernels.elementwise.MaskedFillFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_masked_fill_alternates_between_bool_and_float_input` | 0.020 | 0.992 / 0.992 / 1.024 | -98.0% | 1 | 4/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.BitwiseAndFwdKernel` | `tests/ops/test_bitwise.py::test_bitwise_and_op[4096]` | 0.023 | 1.117 / 1.120 / 1.152 | -98.0% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.BitwiseOrFwdKernel` | `tests/ops/test_bitwise.py::test_bitwise_or_op[4096]` | 0.023 | 1.117 / 1.120 / 1.152 | -98.0% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.BitwiseXorFwdKernel` | `tests/ops/test_bitwise.py::test_bitwise_xor_op[4096]` | 0.023 | 1.088 / 1.120 / 1.152 | -98.0% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.WhereFwdKernel` | `tests/ops/test_elementwise_independent_fp8.py::test_where_accepts_manifest_dtypes[dtype0]` | 0.023 | 1.024 / 1.040 / 1.056 | -97.8% | 1 | 4/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.LerpTensorFwdKernel` | `tests/ops/test_binary_arith.py::test_lerp_tensor_same_shape[dtype0]` | 0.022 | 0.992 / 0.992 / 1.027 | -97.7% | 1 | 4/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.FloorDivideFwdKernel` | `tests/ops/test_binary_arith.py::test_floor_divide_op[4096-dtype0]` | 0.033 | 1.376 / 1.408 / 1.408 | -97.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.deltanet_recurrence.DeltaNetDecodeFP32Kernel` | `tests/ops/test_deltanet_recurrence.py::test_deltanet_decode[1-4-64-64-dtype0-False]` | 0.115 | 4.704 / 4.800 / 4.835 | -97.6% | 1 | 1/1 | 短递推 kernel 的依赖链完成延迟未被吞吐模型覆盖；需按依赖链长度、线程数和 active CTA 独立定标。 |
| `tileops.kernels.elementwise.LogicalAndFwdKernel` | `tests/ops/test_elementwise_binary_broadcast.py::test_binary_op_bidirectional_broadcast[LogicalAndFwdOp]` | 0.028 | 1.056 / 1.152 / 1.251 | -97.5% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.LogicalOrBoolStorageFwdKernel` | `tests/ops/test_logical.py::test_logical_int_bool_matrix[LogicalOrFwdOp-logical_or-dtype11]` | 0.025 | 0.960 / 0.960 / 0.992 | -97.4% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.NeBoolStorageFwdKernel` | `tests/ops/test_comparison.py::test_comparison_bool_dtype[NeFwdOp-ne]` | 0.025 | 0.960 / 0.960 / 0.992 | -97.4% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.LogicalOrFwdKernel` | `tests/ops/test_elementwise_binary_broadcast.py::test_binary_op_bidirectional_broadcast[LogicalOrFwdOp]` | 0.028 | 0.928 / 1.024 / 1.056 | -97.2% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.RemainderFwdKernel` | `tests/ops/test_binary_arith.py::test_binary_arith_op[4096-dtype0-remainder]` | 0.039 | 1.405 / 1.408 / 1.408 | -97.2% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.norm.batch_norm.BatchNormBwdKernel` | `tests/ops/test_batch_norm.py::test_batch_norm_bwd[32-64-spatial0-dtype0]` | 0.040 | 1.248 / 1.312 / 1.315 | -97.0% | 1 | 32/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.reduction.cumulative.CumulativeKernel` | `tests/ops/test_cumulative.py::test_cumsum_op[128-512-dtype0]` | 0.219 | 6.912 / 6.944 / 6.976 | -96.8% | 1 | 3/1 | 吞吐斜率不能覆盖短 reduction/pool 的同步与完成延迟；需独立测量 phase 启动、barrier/reduction 链和少量 CTA 的执行边界。 |
| `tileops.kernels.elementwise.MaximumFwdKernel` | `tests/ops/test_binary_arith.py::test_binary_arith_op[4096-dtype0-maximum]` | 0.046 | 1.376 / 1.376 / 1.408 | -96.7% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.MinimumFwdKernel` | `tests/ops/test_binary_arith.py::test_binary_arith_op[4096-dtype0-minimum]` | 0.046 | 1.376 / 1.376 / 1.408 | -96.7% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.EqBoolStorageFwdKernel` | `tests/ops/test_comparison.py::test_comparison_bool_dtype[EqFwdOp-eq]` | 0.036 | 1.024 / 1.056 / 1.056 | -96.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.GeBoolStorageFwdKernel` | `tests/ops/test_comparison.py::test_comparison_bool_dtype[GeFwdOp-ge]` | 0.036 | 1.024 / 1.056 / 1.088 | -96.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.GtBoolStorageFwdKernel` | `tests/ops/test_comparison.py::test_comparison_bool_dtype[GtFwdOp-gt]` | 0.036 | 1.024 / 1.056 / 1.056 | -96.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.LeBoolStorageFwdKernel` | `tests/ops/test_comparison.py::test_comparison_bool_dtype[LeFwdOp-le]` | 0.036 | 1.053 / 1.056 / 1.088 | -96.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.LtBoolStorageFwdKernel` | `tests/ops/test_comparison.py::test_comparison_bool_dtype[LtFwdOp-lt]` | 0.036 | 1.024 / 1.056 / 1.056 | -96.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.DivTruncFwdKernel` | `tests/ops/test_binary_arith.py::test_div_rounding_mode_eager[dtype0-trunc]` | 0.051 | 1.440 / 1.456 / 1.472 | -96.5% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.norm.group_norm.GroupNormNoAffineKernel` | `tests/ops/test_group_norm.py::test_group_norm_no_affine_matches_torch` | 0.070 | 1.440 / 1.536 / 1.568 | -95.5% | 1 | 16/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.SubFwdKernel` | `tests/ops/test_binary_arith.py::test_binary_arith_broadcast[sub-SubFwdOp-<lambda>-<lambda>-<lambda>-a_shape0-b_shape0]` | 0.048 | 1.021 / 1.056 / 1.088 | -95.4% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.gated_deltanet_recurrence.GatedDeltaNetDecodeFP32Kernel` | `tests/ops/test_gated_deltanet_recurrence.py::test_gated_deltanet_decode[1-4-64-64-dtype0-False]` | 0.234 | 4.800 / 4.896 / 4.931 | -95.2% | 1 | 1/1 | 短递推 kernel 的依赖链完成延迟未被吞吐模型覆盖；需按依赖链长度、线程数和 active CTA 独立定标。 |
| `tileops.kernels.norm.instance_norm.InstanceNormNoAffineKernel` | `tests/ops/test_instance_norm.py::test_instance_norm_affine_free_op[2-16-spatial0-dtype0-False]` | 0.077 | 1.533 / 1.552 / 1.568 | -95.0% | 1 | 16/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.RsqrtFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[RsqrtFwdOp]` | 0.053 | 1.024 / 1.056 / 1.088 | -94.9% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.norm.group_norm.GroupNormKernel` | `tests/ops/test_group_norm.py::test_group_norm_op[2-32-spatial0-8-dtype0-False]` | 0.080 | 1.472 / 1.520 / 1.536 | -94.7% | 1 | 16/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.gated_deltanet_recurrence.GatedDeltaNetDecodeKernel` | `tests/ops/test_gated_deltanet_recurrence.py::test_gated_deltanet_decode[1-4-64-64-dtype1-False]` | 0.377 | 6.752 / 6.880 / 7.104 | -94.5% | 1 | 1/1 | 短递推 kernel 的依赖链完成延迟未被吞吐模型覆盖；需按依赖链长度、线程数和 active CTA 独立定标。 |
| `tileops.kernels.pool.adaptive_avg_pool2d.AdaptiveAvgPool2dKernel` | `tests/ops/test_pool.py::test_adaptive_avg_pool2d[smoke-spp-6x6-fp16]` | 0.257 | 4.544 / 4.576 / 4.643 | -94.4% | 1 | 8/1 | 吞吐斜率不能覆盖短 reduction/pool 的同步与完成延迟；需独立测量 phase 启动、barrier/reduction 链和少量 CTA 的执行边界。 |
| `tileops.kernels.pool.avg_pool1d.AvgPool1dSpatialKernel` | `tests/ops/test_pool.py::test_avg_pool1d[smoke-k3-default-stride-fp16]` | 0.096 | 1.693 / 1.696 / 1.728 | -94.3% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.ExpFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[ExpFwdOp]` | 0.075 | 1.024 / 1.056 / 1.088 | -92.9% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.Expm1FwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[Expm1FwdOp]` | 0.078 | 1.024 / 1.056 / 1.059 | -92.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.gla_recurrence.GLADecodeFP32Kernel` | `tests/ops/test_gla_recurrence.py::test_gla_decode[1-4-64-64-dtype0-False]` | 0.370 | 4.765 / 4.816 / 5.120 | -92.3% | 1 | 1/1 | 短递推 kernel 的依赖链完成延迟未被吞吐模型覆盖；需按依赖链长度、线程数和 active CTA 独立定标。 |
| `tileops.kernels.pool.avg_pool2d.AvgPool2dKernel` | `tests/ops/test_pool.py::test_avg_pool_negative_divisor_override_matches_torch[avg-pool2d]` | 0.072 | 0.928 / 0.928 / 0.992 | -92.2% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.pool.max_pool2d.MaxPool2dKernel` | `tests/ops/test_pool.py::test_max_pool2d[smoke-3x3-s2-p1-fp16]` | 0.088 | 1.088 / 1.088 / 1.120 | -91.9% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.norm.batch_norm.BatchNormFwdTrainKernel` | `tests/ops/test_batch_norm.py::test_batch_norm_fwd[32-64-spatial0-dtype0-True]` | 0.174 | 2.013 / 2.048 / 2.272 | -91.5% | 1 | 32/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.mamba.ssd_decode.SSDDecodeKernel` | `tests/ops/test_mamba.py::test_ssd_decode[1-4-64-16-1-dtype0-False]` | 0.125 | 1.408 / 1.440 / 1.472 | -91.3% | 1 | 16/1 | 短递推 kernel 的依赖链完成延迟未被吞吐模型覆盖；需按依赖链长度、线程数和 active CTA 独立定标。 |
| `tileops.kernels.reduction.softmax.SoftmaxKernel` | `tests/ops/test_softmax.py::test_softmax_op[shape0--1-dtype0-False]` | 0.820 | 8.096 / 8.128 / 8.160 | -89.9% | 1 | 4/1 | 吞吐斜率不能覆盖短 reduction/pool 的同步与完成延迟；需独立测量 phase 启动、barrier/reduction 链和少量 CTA 的执行边界。 |
| `tileops.kernels.gemm_w4a16.GemmW4A16Kernel` | `tests/ops/test_gemm.py::test_gemm_w4a16[smoke-w4a16-square]` | 0.398 | 3.773 / 3.776 / 3.808 | -89.5% | 1 | 4/1 | 主体计算已建模，但有限循环的首轮、排空和末处理仍偏低；需用与验收案例分离的矩阵乘/卷积工作负载测量这些边界。 |
| `tileops.kernels.rope.RopeNonNeoxKernel` | `tests/ops/test_rope.py::test_rope_non_neox_1d[2-128-8-64-dtype0]` | 0.163 | 1.440 / 1.456 / 1.504 | -88.8% | 1 | 4/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.pool.adaptive_max_pool2d.AdaptiveMaxPool2dKernel` | `tests/ops/test_pool.py::test_adaptive_max_pool2d[smoke-spp-6x6-fp16]` | 0.541 | 4.576 / 4.640 / 4.746 | -88.3% | 1 | 8/1 | 吞吐斜率不能覆盖短 reduction/pool 的同步与完成延迟；需独立测量 phase 启动、barrier/reduction 链和少量 CTA 的执行边界。 |
| `tileops.kernels.pool.avg_pool3d.AvgPool3dSpatialKernel` | `tests/ops/test_pool.py::test_avg_pool3d[smoke-2x2x2-default-stride-fp16]` | 0.220 | 1.792 / 1.808 / 1.843 | -87.8% | 1 | 16/3 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.reduction.logsumexp.LogSumExpKernel` | `tests/ops/test_reduce_multidim.py::test_logsumexp_multidim[shape0-dims0-False-dtype0]` | 0.869 | 7.008 / 7.040 / 7.072 | -87.7% | 1 | 4/1 | 吞吐斜率不能覆盖短 reduction/pool 的同步与完成延迟；需独立测量 phase 启动、barrier/reduction 链和少量 CTA 的执行边界。 |
| `tileops.kernels.rope.RopeLlama31Kernel` | `tests/ops/test_rope.py::test_rope_llama31_1d[2-128-8-64-dtype0]` | 0.135 | 1.056 / 1.088 / 1.123 | -87.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.rope.RopeLongRopeKernel` | `tests/ops/test_rope.py::test_rope_longrope_1d[2-128-8-64-dtype0]` | 0.135 | 1.056 / 1.088 / 1.120 | -87.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.rope.RopeNeoxKernel` | `tests/ops/test_rope.py::test_rope_neox_1d[2-128-8-64-dtype0]` | 0.135 | 1.056 / 1.088 / 1.120 | -87.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.rope.RopeYarnKernel` | `tests/ops/test_rope.py::test_rope_yarn_1d[2-128-8-64-dtype0]` | 0.135 | 1.056 / 1.088 / 1.120 | -87.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.mamba.cb_producer.CBProducerKernel` | `tests/ops/test_mamba.py::test_cb_producer_fwd[1-2-64-1-64-dtype0-False]` | 0.396 | 3.008 / 3.040 / 3.072 | -87.0% | 1 | 7/1 | 短递推 kernel 的依赖链完成延迟未被吞吐模型覆盖；需按依赖链长度、线程数和 active CTA 独立定标。 |
| `tileops.kernels.mamba.ssd_chunk_state.SSDChunkStateFwdKernel` | `tests/ops/test_mamba.py::test_ssd_chunk_state_fwd[1-2-64-4-64-32-1-dtype0-False-False]` | 0.300 | 2.208 / 2.240 / 2.272 | -86.6% | 1 | 10/1 | 短递推 kernel 的依赖链完成延迟未被吞吐模型覆盖；需按依赖链长度、线程数和 active CTA 独立定标。 |
| `tileops.kernels.bmm.BmmKernel` | `tests/ops/test_bmm.py::test_bmm[smoke-fp16-b4-128]` | 0.292 | 2.144 / 2.144 / 2.176 | -86.4% | 1 | 1/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.pool.avg_pool3d.AvgPool3dKernel` | `tests/ops/test_pool.py::test_avg_pool_negative_divisor_override_matches_torch[avg-pool3d]` | 0.140 | 1.024 / 1.024 / 1.056 | -86.3% | 1 | 16/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.LogFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[LogFwdOp]` | 0.167 | 1.216 / 1.216 / 1.248 | -86.2% | 1 | 6/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.BitwiseNotFwdKernel` | `tests/ops/test_bitwise.py::test_bitwise_not[1048576-dtype0]` | 0.515 | 3.552 / 3.584 / 3.587 | -85.6% | 4 | 8/8 | 多 wave 组合仍低估；需分别核对每 wave 的固定 phase 成本、资源驻留并发和最后一波，不应用统一常数修补。 |
| `tileops.kernels.engram.engram_decode.EngramDecodeKernel` | `tests/ops/test_engram.py::test_engram_decode[1-512-256-12-4-3-dtype0-False]` | 3.342 | 22.867 / 23.184 / 23.459 | -85.6% | 1 | 3/1 | 索引 gather 被按理想合并访存处理；需从地址表达式估算实际内存事务放大，并在无法证明时给出范围。 |
| `tileops.kernels.elementwise.Log1pFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[Log1pFwdOp]` | 0.170 | 1.120 / 1.152 / 1.184 | -85.2% | 1 | 6/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.reduction.reduce.ReduceKernel` | `tests/ops/test_multi_dtype_instance.py::test_reduction_serves_two_dtypes_from_one_instance` | 0.264 | 1.664 / 1.696 / 1.728 | -84.4% | 1 | 16/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.norm.batch_norm.BatchNormFwdInferKernel` | `tests/ops/test_batch_norm.py::test_batch_norm_fwd_returns_single_tensor` | 0.192 | 1.184 / 1.216 / 1.251 | -84.2% | 1 | 32/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.ClampTensorFwdKernel` | `tests/ops/test_special_elementwise_conformance.py::test_clamp_tensor_bounds_parity[input_shape0-min_shape0-max_shape0-dtype0]` | 0.250 | 1.440 / 1.472 / 1.472 | -83.0% | 1 | 4/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.pool.avg_pool2d.AvgPool2dSpatialKernel` | `tests/ops/test_pool.py::test_avg_pool2d[smoke-3x3-default-stride-fp16]` | 0.322 | 1.664 / 1.664 / 1.696 | -80.7% | 1 | 8/2 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.SqrtFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[SqrtFwdOp]` | 0.378 | 1.920 / 1.952 / 1.984 | -80.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.rope.RopeNeoxPositionIdsKernel` | `tests/ops/attention/test_gqa_prefill_paged.py::test_gqa_prefill_paged_with_kv_cache_fused_rope[full-causal]` | 0.349 | 1.437 / 1.536 / 1.728 | -77.3% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.MishFwdKernel` | `tests/ops/test_activation.py::test_mish[1048576-dtype0]` | 1.058 | 4.160 / 4.384 / 4.451 | -75.9% | 1 | 6/4 | 逐元素 phase 的启动或 SFU/转换依赖链完成延迟不足；需按操作组合和工作量检查独立 microbenchmark。 |
| `tileops.kernels.elementwise.SoftplusFwdKernel` | `tests/ops/test_activation.py::test_softplus[1048576-dtype0]` | 1.057 | 3.904 / 4.064 / 4.230 | -74.0% | 1 | 8/4 | 逐元素 phase 的启动或 SFU/转换依赖链完成延迟不足；需按操作组合和工作量检查独立 microbenchmark。 |
| `tileops.kernels.convolution.Conv2d1x1Kernel` | `tests/ops/test_convolution.py::test_conv2d_dispatches_1x1_kernel` | 0.936 | 3.069 / 3.072 / 3.104 | -69.5% | 1 | 1/1 | 主体计算已建模，但有限循环的首轮、排空和末处理仍偏低；需用与验收案例分离的矩阵乘/卷积工作负载测量这些边界。 |
| `tileops.kernels.elementwise.LogicalNotFwdKernel` | `tests/ops/test_logical.py::test_logical_not[1048576-dtype0]` | 0.772 | 2.144 / 2.304 / 2.371 | -66.5% | 1 | 8/8 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.GeluFwdKernel` | `tests/ops/test_activation.py::test_gelu[none-1048576-dtype0]` | 1.030 | 2.880 / 3.056 / 3.168 | -66.3% | 1 | 5/4 | 逐元素 phase 的启动或 SFU/转换依赖链完成延迟不足；需按操作组合和工作量检查独立 microbenchmark。 |
| `tileops.kernels.elementwise.GeluAndMulFwdKernel` | `tests/ops/test_fused_gated.py::test_gelu_and_mul_op[1024-1024-dtype0]` | 1.256 | 3.514 / 3.680 / 3.786 | -65.9% | 8 | 1/1 | 多 wave 组合仍低估；需分别核对每 wave 的固定 phase 成本、资源驻留并发和最后一波，不应用统一常数修补。 |
| `tileops.kernels.elementwise.EluFwdKernel` | `tests/ops/test_activation.py::test_elu[1048576-dtype0]` | 1.030 | 2.749 / 2.880 / 3.008 | -64.2% | 1 | 8/4 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.HardswishFwdKernel` | `tests/ops/test_activation.py::test_hardswish[1048576-dtype0]` | 1.030 | 2.720 / 2.880 / 2.976 | -64.2% | 1 | 8/4 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.SigmoidFwdKernel` | `tests/ops/test_activation.py::test_sigmoid[1048576-dtype1]` | 1.030 | 2.685 / 2.864 / 2.979 | -64.0% | 1 | 8/4 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.SiluAndMulFwdKernel` | `tests/ops/test_fused_gated.py::test_silu_and_mul_op[1024-1024-dtype0]` | 1.368 | 3.645 / 3.792 / 3.968 | -63.9% | 8 | 1/1 | 多 wave 组合仍低估；需分别核对每 wave 的固定 phase 成本、资源驻留并发和最后一波，不应用统一常数修补。 |
| `tileops.kernels.elementwise.SeluFwdKernel` | `tests/ops/test_activation.py::test_selu[1048576-dtype0]` | 1.030 | 2.749 / 2.848 / 3.043 | -63.8% | 1 | 8/4 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.HardsigmoidFwdKernel` | `tests/ops/test_activation.py::test_hardsigmoid[1048576-dtype0]` | 1.030 | 2.720 / 2.832 / 3.040 | -63.6% | 1 | 8/4 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.SiluFwdKernel` | `tests/ops/test_activation.py::test_silu[1048576-dtype1]` | 1.030 | 2.688 / 2.816 / 2.918 | -63.4% | 1 | 8/4 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.convolution.GroupConv3dKernel` | `tests/ops/test_convolution.py::test_conv3d[smoke-video-depthwise3d-small-fp16]` | 2.536 | 6.784 / 6.880 / 6.944 | -63.1% | 1 | 7/1 | 主体计算已建模，但有限循环的首轮、排空和末处理仍偏低；需用与验收案例分离的矩阵乘/卷积工作负载测量这些边界。 |
| `tileops.kernels.convolution.GroupConv2dKernel` | `tests/ops/test_convolution.py::test_conv2d[smoke-mobilenetv2-depthwise-small-fp16]` | 2.019 | 5.405 / 5.472 / 5.504 | -63.1% | 1 | 7/1 | 主体计算已建模，但有限循环的首轮、排空和末处理仍偏低；需用与验收案例分离的矩阵乘/卷积工作负载测量这些边界。 |
| `tileops.kernels.elementwise.GeluTanhFwdKernel` | `tests/ops/test_activation.py::test_gelu[tanh-1048576-dtype0]` | 1.030 | 2.624 / 2.784 / 2.982 | -63.0% | 1 | 6/4 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.reduction.vector_norm.VectorNormKernel` | `tests/ops/test_reduce_dim_none.py::test_l1_norm_dim_none[shape0-False-dtype0]` | 0.583 | 1.504 / 1.536 / 1.571 | -62.0% | 1 | 12/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.GeluTanhAndMulFwdKernel` | `tests/ops/test_fused_gated.py::test_gelu_tanh_and_mul_op[1024-1024-dtype0]` | 5.663 | 3.350 / 3.504 / 3.741 | +61.6% | 8 | 1/1 | 多 wave 的 tanh 复合计算高估；需用独立 SFU 链测量核对有效操作数、依赖链长度和每 wave 组合，不能从该 kernel 反推单价。 |
| `tileops.kernels.gemm_w4a16_decode.GemmW4A16DecodeKernel` | `tests/ops/test_gemm.py::test_gemm_w4a16[smoke-w4a16-m1]` | 1.331 | 3.360 / 3.392 / 3.456 | -60.7% | 1 | 5/1 | 主体计算已建模，但有限循环的首轮、排空和末处理仍偏低；需用与验收案例分离的矩阵乘/卷积工作负载测量这些边界。 |
| `tileops.kernels.elementwise.TanhFwdKernel` | `tests/ops/test_activation.py::test_tanh[1048576-dtype0]` | 1.030 | 2.432 / 2.592 / 2.688 | -60.3% | 1 | 8/4 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.LogicalNotBoolStorageFwdKernel` | `tests/ops/test_elementwise_compile.py::test_unary_bool_compile[LogicalNotFwdOp-logical_not-dtype1-logical_not_bool]` | 0.515 | 1.216 / 1.248 / 1.248 | -58.7% | 1 | 8/2 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.convolution.Conv2dKernel` | `tests/ops/test_convolution.py::test_conv2d_does_not_dispatch_1x1_kernel_with_padding` | 1.255 | 2.877 / 2.912 / 2.947 | -56.9% | 1 | 4/1 | 主体计算已建模，但有限循环的首轮、排空和末处理仍偏低；需用与验收案例分离的矩阵乘/卷积工作负载测量这些边界。 |
| `tileops.kernels.elementwise.ClampFwdKernel` | `tests/ops/test_special_elementwise.py::test_clamp[1048576-dtype0]` | 1.030 | 2.112 / 2.352 / 2.496 | -56.2% | 1 | 8/4 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.AlibiFwdKernel` | `tests/ops/test_kernel_map_install.py::test_generative_op_also_defers_to_the_backend[AlibiFwdOp-kwargs0]` | 0.355 | 0.797 / 0.800 / 0.800 | -55.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.LeakyReluFwdKernel` | `tests/ops/test_activation.py::test_leaky_relu[1048576-dtype0]` | 1.030 | 2.138 / 2.304 / 2.435 | -55.3% | 1 | 8/4 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.ReluFwdKernel` | `tests/ops/test_activation.py::test_relu_op[1000000-dtype0]` | 1.030 | 2.141 / 2.256 / 2.403 | -54.4% | 1 | 8/4 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.HardtanhFwdKernel` | `tests/ops/test_activation.py::test_hardtanh[1048576-dtype0]` | 1.030 | 2.109 / 2.224 / 2.464 | -53.7% | 1 | 8/4 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.reduction.logical_reduce.LogicalReduceKernel` | `tests/ops/test_logical_reduce.py::test_any_op[128-512-dtype0]` | 0.977 | 1.952 / 1.984 / 1.987 | -50.8% | 1 | 10/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.LogicalAndBoolStorageFwdKernel` | `tests/ops/test_logical.py::test_logical_and_bool_broadcast` | 0.772 | 1.408 / 1.424 / 1.478 | -45.8% | 1 | 8/2 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.elementwise.PreluFwdKernel` | `tests/ops/test_activation.py::test_prelu[1048576-dtype0]` | 1.545 | 2.240 / 2.416 / 2.595 | -36.1% | 1 | 8/4 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.gemm.GemmKernel` | `tests/ops/test_gemm.py::test_gemm[smoke-fp16-square]` | 9.362 | 14.464 / 14.560 / 14.627 | -35.7% | 1 | 1/1 | 主体计算已建模，但有限循环的首轮、排空和末处理仍偏低；需用与验收案例分离的矩阵乘/卷积工作负载测量这些边界。 |
| `tileops.kernels.norm.layer_norm.LayerNormKernel` | `tests/ops/test_layer_norm.py::test_layer_norm_op[1024-4096-dtype0-False]` | 8.239 | 12.416 / 12.560 / 13.030 | -34.4% | 2 | 4/4 | 多 wave 组合仍低估；需分别核对每 wave 的固定 phase 成本、资源驻留并发和最后一波，不应用统一常数修补。 |
| `tileops.kernels.norm.fused_add_norm.FusedAddRMSNormKernel` | `tests/ops/test_fused_add_rms_norm.py::test_fused_add_rms_norm_op[1024-4096-dtype0-False]` | 8.239 | 12.093 / 12.528 / 12.941 | -34.2% | 2 | 5/5 | 多 wave 组合仍低估；需分别核对每 wave 的固定 phase 成本、资源驻留并发和最后一波，不应用统一常数修补。 |
| `tileops.kernels.elementwise.CosFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[CosFwdOp]` | 0.970 | 1.408 / 1.440 / 1.472 | -32.6% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.convolution.Conv3dKernel` | `tests/ops/test_convolution.py::test_conv3d[smoke-3d-unet-k3-s1-fp16]` | 12.090 | 17.664 / 17.712 / 17.760 | -31.7% | 1 | 1/1 | 主体计算已建模，但有限循环的首轮、排空和末处理仍偏低；需用与验收案例分离的矩阵乘/卷积工作负载测量这些边界。 |
| `tileops.kernels.elementwise.SinFwdKernel` | `tests/ops/test_multi_dtype_instance.py::test_single_tensor_op_records_its_dtype[SinFwdOp]` | 0.961 | 1.376 / 1.408 / 1.440 | -31.7% | 1 | 8/1 | 模型只保留了纳秒级资源服务量，缺少少量 CTA 的设备侧执行下限；需用空/最小工作负载矩阵独立定标，不能使用这些验收 kernel 拟合。 |
| `tileops.kernels.norm.fused_add_norm.FusedAddLayerNormKernel` | `tests/ops/test_fused_add_layer_norm.py::test_fused_add_layer_norm_op[1024-4096-dtype0-False]` | 16.478 | 22.922 / 23.200 / 24.051 | -29.0% | 3 | 3/3 | 多 wave 组合仍低估；需分别核对每 wave 的固定 phase 成本、资源驻留并发和最后一波，不应用统一常数修补。 |

## 已在误差范围内的案例

| kernel | 模型 (µs) | CUPTI 中位数 (µs) | 误差 |
|---|---:|---:|---:|
| `tileops.kernels.attention.gqa_dense_prefill.GQAPrefillDenseFwdKernel` | 16.943 | 18.400 | -7.9% |
| `tileops.kernels.elementwise.BitwiseAndBoolStorageFwdKernel` | 6.179 | 7.105 | -13.0% |
| `tileops.kernels.elementwise.BitwiseOrBoolStorageFwdKernel` | 6.179 | 7.056 | -12.4% |
| `tileops.kernels.elementwise.BitwiseXorBoolStorageFwdKernel` | 6.179 | 7.200 | -14.2% |
| `tileops.kernels.norm.ada_layer_norm.AdaLayerNormKernel` | 16.478 | 18.928 | -12.9% |

## 本轮不能得出的结论

- 不能用这 134 个验收测例拟合成本后，再用同一批测例证明准确。
- 不能给所有 kernel 统一加一个常数；reduction、SFU、GEMM 边界和不规则访存不是同一问题。
- 不能按 kernel 类名写修补规则；类名只用于报告定位。
- 当前一类一个官方测例不能代替最终的小/中/大矩阵；最终清单必须在拟合前冻结。

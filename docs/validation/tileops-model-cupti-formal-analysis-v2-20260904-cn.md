# TileOps 全仓模型时间与 CUPTI 实测诊断基线

> 本文只记录冻结代码上的实验事实、误差形态和待验证假设，不包含模型修改。测量证据正式资格=True，稳定 workload 身份连接=True，跨版本比较状态=formal。

- `analysis_digest=ae7a12e55e21898be54a0f7bf0fb70e7c97232850ea2c3cb583a684cb1a72b32`
- `comparison_status=formal`
- `measurement_evidence_formal=True`
- `cross_version_identity_verified=True`
- `prediction_identity_verified=True`
- `measurement_identity_verified=True`
- `formal_comparison_eligible=True`
- `formal_acceptance_eligible=False`

## 结果摘要

- 模型侧候选：134 个 kernel class。
- 满足旧版单 activity 合同的可比候选：134 个；不可比：0 个。
- 误差不超过 25%：5 个。
- 误差超过 25%：129 个，已逐项归类 129 个。

这里的 CUPTI 时间是 GPU kernel activity 时长，不含 Python 调用和 CPU 提交时间。
模型值固定取完整 native 请求的 `kernel_body_s`，不使用 II 代替完整 kernel 时间。
每个 case 的 JSON 同时保留 periodic/native request、全部 timing context、Work binding 和 region membership。

## 问题分组

| 问题代码 | 数量 | 说明 |
|---|---:|---|
| `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` | 6 | 多 wave 模型显著低于 CUPTI；需同时核查每 wave 成本、实际 residency 和 wave 组合。 |
| `PHASE_WORK_OR_COST_OVERPREDICTION_CANDIDATE` | 3 | 部分 phase 的工作量、重复次数或 cost 可能高估，需按主导 phase 继续核查。 |
| `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` | 120 | 单 wave 模型显著低于 CUPTI；需区分 CTA 执行边界成本、phase 延迟和不规则访存。 |

这些代码是审计入口，不是未经验证的根因结论。尤其是执行下界、动态次数和复合 DAG 问题，必须分别用独立 microbenchmark 或 graph 审计确认后才能进入实现。

## 逐项结果

| kernel | family | 模型 (us) | CUPTI 中位数 [P10, P90] (us) | 误差 | waves | phases | 归类 |
|---|---|---:|---:|---:|---:|---:|---|
| `tileops.kernels.elementwise.SinusoidalFwdKernel` | elementwise | 4.114 | 1.536 [1.504, 1.610] | +167.9% | 1 | 11 | `PHASE_WORK_OR_COST_OVERPREDICTION_CANDIDATE` |
| `tileops.kernels.grouped_gemm.grouped_gemm.GroupedGemmKernel` | grouped_gemm | 3074.315 | 1442.146 [1429.095, 1448.028] | +113.2% | 13 | 20 | `PHASE_WORK_OR_COST_OVERPREDICTION_CANDIDATE` |
| `tileops.kernels.elementwise.ReciprocalFwdKernel` | elementwise | 0.003 | 1.184 [1.152, 1.187] | -99.7% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.AbsFwdKernel` | elementwise | 0.005 | 0.992 [0.960, 1.024] | -99.5% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.NegFwdKernel` | elementwise | 0.005 | 0.960 [0.960, 1.024] | -99.5% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.mhc.mhc_post.MHCPostKernel` | mhc | 0.008 | 1.152 [1.120, 1.293] | -99.3% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.EqFwdKernel` | elementwise | 0.011 | 0.992 [0.960, 0.992] | -98.9% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LeFwdKernel` | elementwise | 0.011 | 0.992 [0.960, 0.992] | -98.9% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LtFwdKernel` | elementwise | 0.011 | 0.992 [0.960, 0.992] | -98.9% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GeFwdKernel` | elementwise | 0.011 | 0.960 [0.960, 0.992] | -98.9% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GtFwdKernel` | elementwise | 0.011 | 0.960 [0.960, 0.992] | -98.9% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.NeFwdKernel` | elementwise | 0.011 | 0.960 [0.960, 0.992] | -98.9% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.PowFwdKernel` | elementwise | 0.030 | 2.656 [2.656, 2.688] | -98.9% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.IsfiniteFwdKernel` | elementwise | 0.011 | 0.960 [0.928, 0.992] | -98.8% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.IsnanFwdKernel` | elementwise | 0.011 | 0.944 [0.928, 0.992] | -98.8% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.DivFwdKernel` | elementwise | 0.015 | 1.152 [1.152, 1.184] | -98.7% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.moe.unpermute.MoeUnpermuteKernel` | moe | 0.015 | 1.184 [1.152, 1.248] | -98.7% | 1 | 9 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.moe.permute_align.MoePermuteAlignKernel` | moe | 0.020 | 1.504 [1.504, 1.536] | -98.7% | 1 | 26 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.ErfFwdKernel` | elementwise | 0.015 | 1.152 [1.152, 1.184] | -98.7% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.AddFwdKernel` | elementwise | 0.015 | 1.024 [0.992, 1.024] | -98.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.MulFwdKernel` | elementwise | 0.015 | 1.008 [0.992, 1.024] | -98.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.CeilFwdKernel` | elementwise | 0.015 | 1.024 [0.992, 1.056] | -98.5% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.FloorFwdKernel` | elementwise | 0.015 | 1.024 [0.992, 1.056] | -98.5% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.RoundFwdKernel` | elementwise | 0.015 | 1.024 [0.992, 1.056] | -98.5% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.TruncFwdKernel` | elementwise | 0.015 | 1.024 [0.992, 1.056] | -98.5% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LerpFwdKernel` | elementwise | 0.015 | 0.960 [0.960, 0.963] | -98.5% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.MaskedFillTensorValueFwdKernel` | elementwise | 0.020 | 1.280 [1.181, 1.408] | -98.4% | 1 | 6 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SignFwdKernel` | elementwise | 0.023 | 1.408 [1.376, 1.440] | -98.4% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.mamba.ssd_state_passing.SSDStatePassingFwdKernel` | mamba | 0.018 | 1.024 [0.992, 1.056] | -98.2% | 1 | 11 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.MaskedFillFwdKernel` | elementwise | 0.020 | 0.992 [0.989, 1.024] | -98.0% | 1 | 6 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.BitwiseAndFwdKernel` | elementwise | 0.023 | 1.120 [1.088, 1.152] | -98.0% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.BitwiseOrFwdKernel` | elementwise | 0.023 | 1.120 [1.117, 1.152] | -98.0% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.BitwiseXorFwdKernel` | elementwise | 0.023 | 1.120 [1.088, 1.152] | -98.0% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.WhereFwdKernel` | elementwise | 0.023 | 1.056 [1.024, 1.059] | -97.8% | 1 | 6 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LerpTensorFwdKernel` | elementwise | 0.022 | 0.992 [0.992, 1.024] | -97.7% | 1 | 6 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.FloorDivideFwdKernel` | elementwise | 0.033 | 1.408 [1.376, 1.408] | -97.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.deltanet_recurrence.DeltaNetDecodeFP32Kernel` | deltanet_recurrence | 0.115 | 4.816 [4.736, 4.864] | -97.6% | 1 | 14 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LogicalAndFwdKernel` | elementwise | 0.028 | 1.152 [1.056, 1.219] | -97.5% | 1 | 4 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LogicalOrBoolStorageFwdKernel` | elementwise | 0.025 | 0.960 [0.960, 0.992] | -97.4% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.NeBoolStorageFwdKernel` | elementwise | 0.025 | 0.960 [0.960, 0.992] | -97.4% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LogicalOrFwdKernel` | elementwise | 0.028 | 1.024 [0.928, 1.056] | -97.2% | 1 | 4 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.RemainderFwdKernel` | elementwise | 0.039 | 1.408 [1.408, 1.440] | -97.2% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.norm.batch_norm.BatchNormBwdKernel` | norm | 0.040 | 1.312 [1.277, 1.312] | -97.0% | 1 | 20 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.reduction.cumulative.CumulativeKernel` | reduction | 0.219 | 6.944 [6.912, 6.976] | -96.8% | 1 | 7 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.MaximumFwdKernel` | elementwise | 0.046 | 1.376 [1.373, 1.408] | -96.7% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.MinimumFwdKernel` | elementwise | 0.046 | 1.376 [1.376, 1.408] | -96.7% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.EqBoolStorageFwdKernel` | elementwise | 0.036 | 1.056 [1.024, 1.059] | -96.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GeBoolStorageFwdKernel` | elementwise | 0.036 | 1.056 [1.053, 1.088] | -96.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GtBoolStorageFwdKernel` | elementwise | 0.036 | 1.056 [1.024, 1.056] | -96.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LeBoolStorageFwdKernel` | elementwise | 0.036 | 1.056 [1.053, 1.088] | -96.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LtBoolStorageFwdKernel` | elementwise | 0.036 | 1.056 [1.024, 1.056] | -96.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.DivTruncFwdKernel` | elementwise | 0.051 | 1.472 [1.440, 1.472] | -96.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SubFwdKernel` | elementwise | 0.048 | 1.072 [1.024, 1.088] | -95.5% | 1 | 4 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.norm.group_norm.GroupNormNoAffineKernel` | norm | 0.070 | 1.536 [1.440, 1.571] | -95.5% | 1 | 11 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.gated_deltanet_recurrence.GatedDeltaNetDecodeFP32Kernel` | gated_deltanet_recurrence | 0.234 | 4.864 [4.829, 4.928] | -95.2% | 1 | 17 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.norm.instance_norm.InstanceNormNoAffineKernel` | norm | 0.077 | 1.536 [1.533, 1.600] | -95.0% | 1 | 8 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.RsqrtFwdKernel` | elementwise | 0.053 | 1.056 [1.024, 1.059] | -94.9% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.norm.group_norm.GroupNormKernel` | norm | 0.080 | 1.504 [1.472, 1.536] | -94.7% | 1 | 12 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.gated_deltanet_recurrence.GatedDeltaNetDecodeKernel` | gated_deltanet_recurrence | 0.377 | 6.912 [6.717, 7.011] | -94.6% | 1 | 17 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.adaptive_avg_pool2d.AdaptiveAvgPool2dKernel` | pool | 0.257 | 4.608 [4.541, 4.707] | -94.4% | 1 | 15 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.avg_pool1d.AvgPool1dSpatialKernel` | pool | 0.096 | 1.696 [1.664, 1.728] | -94.3% | 1 | 19 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.ExpFwdKernel` | elementwise | 0.075 | 1.056 [1.024, 1.088] | -92.9% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.Expm1FwdKernel` | elementwise | 0.078 | 1.056 [1.024, 1.088] | -92.6% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.gla_recurrence.GLADecodeFP32Kernel` | gla_recurrence | 0.370 | 4.800 [4.733, 5.091] | -92.3% | 1 | 14 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.avg_pool2d.AvgPool2dKernel` | pool | 0.072 | 0.928 [0.928, 0.960] | -92.2% | 1 | 23 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.max_pool2d.MaxPool2dKernel` | pool | 0.088 | 1.088 [1.088, 1.123] | -91.9% | 1 | 16 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.norm.batch_norm.BatchNormFwdTrainKernel` | norm | 0.174 | 2.144 [2.013, 2.272] | -91.9% | 1 | 19 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.mamba.ssd_decode.SSDDecodeKernel` | mamba | 0.125 | 1.440 [1.408, 1.440] | -91.3% | 1 | 26 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.reduction.softmax.SoftmaxKernel` | reduction | 0.820 | 8.128 [8.096, 8.160] | -89.9% | 1 | 11 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.gemm_w4a16.GemmW4A16Kernel` | gemm_w4a16 | 0.398 | 3.776 [3.744, 3.840] | -89.5% | 1 | 19 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.rope.RopeNonNeoxKernel` | rope | 0.163 | 1.472 [1.440, 1.504] | -88.9% | 1 | 10 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.adaptive_max_pool2d.AdaptiveMaxPool2dKernel` | pool | 0.541 | 4.624 [4.538, 4.736] | -88.3% | 1 | 18 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.avg_pool3d.AvgPool3dSpatialKernel` | pool | 0.220 | 1.792 [1.792, 1.827] | -87.7% | 1 | 15 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.reduction.logsumexp.LogSumExpKernel` | reduction | 0.869 | 7.040 [7.008, 7.072] | -87.7% | 1 | 7 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.rope.RopeLlama31Kernel` | rope | 0.135 | 1.088 [1.088, 1.120] | -87.6% | 1 | 9 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.rope.RopeLongRopeKernel` | rope | 0.135 | 1.088 [1.056, 1.120] | -87.6% | 1 | 9 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.rope.RopeNeoxKernel` | rope | 0.135 | 1.088 [1.056, 1.120] | -87.6% | 1 | 9 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.rope.RopeYarnKernel` | rope | 0.135 | 1.088 [1.056, 1.120] | -87.6% | 1 | 9 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.mamba.cb_producer.CBProducerKernel` | mamba | 0.396 | 3.040 [3.008, 3.072] | -87.0% | 1 | 22 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.avg_pool3d.AvgPool3dKernel` | pool | 0.140 | 1.056 [1.021, 1.056] | -86.7% | 1 | 30 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.mamba.ssd_chunk_state.SSDChunkStateFwdKernel` | mamba | 0.300 | 2.240 [2.176, 2.272] | -86.6% | 1 | 25 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.bmm.BmmKernel` | bmm | 0.292 | 2.144 [2.141, 2.179] | -86.4% | 1 | 9 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LogFwdKernel` | elementwise | 0.167 | 1.216 [1.216, 1.248] | -86.2% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.BitwiseNotFwdKernel` | elementwise | 0.515 | 3.584 [3.581, 3.616] | -85.6% | 4 | 2 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.engram.engram_decode.EngramDecodeKernel` | engram | 3.342 | 23.200 [22.944, 23.456] | -85.6% | 1 | 29 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.Log1pFwdKernel` | elementwise | 0.170 | 1.152 [1.120, 1.184] | -85.2% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.norm.batch_norm.BatchNormFwdInferKernel` | norm | 0.192 | 1.248 [1.184, 1.280] | -84.6% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.reduction.reduce.ReduceKernel` | reduction | 0.264 | 1.696 [1.664, 1.728] | -84.4% | 1 | 4 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.ClampTensorFwdKernel` | elementwise | 0.250 | 1.472 [1.440, 1.475] | -83.0% | 1 | 14 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.avg_pool2d.AvgPool2dSpatialKernel` | pool | 0.322 | 1.696 [1.664, 1.731] | -81.0% | 1 | 12 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SqrtFwdKernel` | elementwise | 0.378 | 1.920 [1.920, 1.984] | -80.3% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.rope.RopeNeoxPositionIdsKernel` | rope | 0.349 | 1.536 [1.440, 1.578] | -77.3% | 1 | 14 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.MishFwdKernel` | elementwise | 1.058 | 4.304 [4.192, 4.454] | -75.4% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SoftplusFwdKernel` | elementwise | 1.057 | 4.112 [3.933, 4.227] | -74.3% | 1 | 10 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.convolution.Conv2d1x1Kernel` | convolution | 0.936 | 3.072 [3.072, 3.104] | -69.5% | 1 | 8 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GeluFwdKernel` | elementwise | 1.030 | 3.040 [2.848, 3.107] | -66.1% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LogicalNotFwdKernel` | elementwise | 0.772 | 2.256 [2.109, 2.438] | -65.8% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GeluAndMulFwdKernel` | elementwise | 1.256 | 3.648 [3.552, 3.904] | -65.6% | 8 | 4 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.EluFwdKernel` | elementwise | 1.030 | 2.912 [2.749, 3.008] | -64.6% | 1 | 8 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.HardswishFwdKernel` | elementwise | 1.030 | 2.896 [2.749, 2.979] | -64.4% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SigmoidFwdKernel` | elementwise | 1.030 | 2.896 [2.717, 2.976] | -64.4% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.HardsigmoidFwdKernel` | elementwise | 1.030 | 2.864 [2.778, 3.072] | -64.0% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SeluFwdKernel` | elementwise | 1.030 | 2.864 [2.688, 3.011] | -64.0% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SiluAndMulFwdKernel` | elementwise | 1.368 | 3.776 [3.613, 3.942] | -63.8% | 8 | 4 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SiluFwdKernel` | elementwise | 1.030 | 2.832 [2.656, 2.947] | -63.6% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GeluTanhFwdKernel` | elementwise | 1.030 | 2.816 [2.653, 2.944] | -63.4% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.convolution.GroupConv3dKernel` | convolution | 2.536 | 6.880 [6.784, 6.944] | -63.1% | 1 | 39 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.convolution.GroupConv2dKernel` | convolution | 2.019 | 5.472 [5.405, 5.504] | -63.1% | 1 | 34 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.reduction.vector_norm.VectorNormKernel` | reduction | 0.583 | 1.568 [1.533, 1.568] | -62.8% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GeluTanhAndMulFwdKernel` | elementwise | 5.663 | 3.520 [3.328, 3.619] | +60.9% | 8 | 4 | `PHASE_WORK_OR_COST_OVERPREDICTION_CANDIDATE` |
| `tileops.kernels.elementwise.LogicalNotBoolStorageFwdKernel` | elementwise | 0.515 | 1.312 [1.312, 1.344] | -60.8% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.gemm_w4a16_decode.GemmW4A16DecodeKernel` | gemm_w4a16_decode | 1.331 | 3.392 [3.360, 3.427] | -60.7% | 1 | 15 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.TanhFwdKernel` | elementwise | 1.030 | 2.544 [2.397, 2.688] | -59.5% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.convolution.Conv2dKernel` | convolution | 1.255 | 2.912 [2.848, 2.944] | -56.9% | 1 | 15 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.AlibiFwdKernel` | elementwise | 0.355 | 0.800 [0.768, 0.832] | -55.6% | 1 | 10 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.HardtanhFwdKernel` | elementwise | 1.030 | 2.320 [2.144, 2.442] | -55.6% | 1 | 7 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.ClampFwdKernel` | elementwise | 1.030 | 2.304 [2.109, 2.445] | -55.3% | 1 | 9 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LeakyReluFwdKernel` | elementwise | 1.030 | 2.304 [2.112, 2.448] | -55.3% | 1 | 6 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.ReluFwdKernel` | elementwise | 1.030 | 2.256 [2.173, 2.496] | -54.4% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.reduction.logical_reduce.LogicalReduceKernel` | reduction | 0.977 | 1.984 [1.952, 1.984] | -50.8% | 1 | 6 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LogicalAndBoolStorageFwdKernel` | elementwise | 0.772 | 1.376 [1.344, 1.408] | -43.9% | 1 | 4 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.gemm.GemmKernel` | gemm | 9.362 | 14.560 [14.464, 14.694] | -35.7% | 1 | 16 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.PreluFwdKernel` | elementwise | 1.545 | 2.384 [2.205, 2.592] | -35.2% | 1 | 9 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.norm.fused_add_norm.FusedAddRMSNormKernel` | norm | 8.239 | 12.592 [12.147, 12.966] | -34.6% | 2 | 13 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.norm.layer_norm.LayerNormKernel` | norm | 8.239 | 12.592 [12.378, 13.421] | -34.6% | 2 | 11 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.CosFwdKernel` | elementwise | 0.970 | 1.440 [1.408, 1.472] | -32.6% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.convolution.Conv3dKernel` | convolution | 12.090 | 17.712 [17.664, 17.792] | -31.7% | 1 | 22 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SinFwdKernel` | elementwise | 0.961 | 1.408 [1.376, 1.440] | -31.7% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.norm.fused_add_norm.FusedAddLayerNormKernel` | norm | 16.478 | 23.152 [22.730, 23.930] | -28.8% | 3 | 16 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.BitwiseAndBoolStorageFwdKernel` | elementwise | 6.179 | 7.216 [6.998, 8.256] | -14.4% | 2 | 5 | `WITHIN_TARGET` |
| `tileops.kernels.elementwise.BitwiseOrBoolStorageFwdKernel` | elementwise | 6.179 | 7.152 [6.944, 8.048] | -13.6% | 2 | 5 | `WITHIN_TARGET` |
| `tileops.kernels.elementwise.BitwiseXorBoolStorageFwdKernel` | elementwise | 6.179 | 7.152 [6.941, 7.741] | -13.6% | 2 | 5 | `WITHIN_TARGET` |
| `tileops.kernels.norm.ada_layer_norm.AdaLayerNormKernel` | norm | 16.478 | 18.848 [18.365, 19.523] | -12.6% | 2 | 16 | `WITHIN_TARGET` |
| `tileops.kernels.attention.gqa_dense_prefill.GQAPrefillDenseFwdKernel` | attention | 16.943 | 18.224 [17.722, 18.822] | -7.0% | 1 | 39 | `WITHIN_TARGET` |

## 不可比较的捕获

| kernel | 原因 |
|---|---|

## 规模字段的限制

`logical_tensor_argument_bytes_per_launch` 只统计调用时已经存在的输入张量。对只生成输出的 kernel，它可能是 0，因此不能单独代表工作规模。报告同时保留模型侧的 `modeled_payload_bytes`、work units、waves 和具体参数；后续规模分组应改用语义工作量，不能根据输入字节数做模型修补。

完整实验环境、每次 CUPTI 采样的均值/中位数/标准差/极值、产物 SHA-256、kernel 参数、主导 phase 和 native wave 信息保存在同名 JSON/CSV 文件中。

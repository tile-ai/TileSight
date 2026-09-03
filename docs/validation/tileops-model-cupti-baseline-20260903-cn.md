# TileOps 全仓模型时间与 CUPTI 实测探索性基线

> 本文只记录冻结代码上的探索性实验事实、误差形态和待验证假设，不包含模型修改。当前 runner 尚未通过 exact-symbol、resume 和运行期间 GPU 干扰 gate，不能作为最终验收证据。

## 结果摘要

- 模型侧候选：134 个 kernel class。
- 满足旧版单 activity 合同的可比候选：130 个；不可比：4 个。
- 误差不超过 25%：11 个。
- 误差超过 25%：119 个，已逐项归类 119 个。

这里的 CUPTI 时间是 GPU kernel activity 时长，不含 Python 调用和 CPU 提交时间。
模型值固定取完整 native 请求的 `kernel_body_s`，不使用 II 代替完整 kernel 时间。
每个 case 的 JSON 同时保留 periodic/native request、全部 timing context、Work binding 和 region membership。

## 问题分组

| 问题代码 | 数量 | 说明 |
|---|---:|---|
| `ACCESS_OR_MULTIPLICITY_OVERPROJECTION_CANDIDATE` | 1 | 多 wave 工作负载被严重高估；需分别核查 Work、访存投影和 region 重复次数的归属。 |
| `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` | 20 | 多 wave 模型显著低于 CUPTI；需同时核查每 wave 成本、实际 residency 和 wave 组合。 |
| `PERIODIC_NATIVE_COST_CONTEXT_DIVERGENCE_CANDIDATE` | 1 | 复合 DAG 的完整 native 预测高于实测；需比较 periodic 与 native 对同一 phase 的 cost context。 |
| `PHASE_WORK_OR_COST_OVERPREDICTION_CANDIDATE` | 3 | 部分 phase 的工作量、重复次数或 cost 可能高估，需按主导 phase 继续核查。 |
| `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` | 94 | 单 wave 模型显著低于 CUPTI；需区分 CTA 执行边界成本、phase 延迟和不规则访存。 |
| `CUPTI_NOT_COMPARABLE` | 4 | CUPTI 捕获未满足可比较合同，按原始状态逐项保留。 |

这些代码是审计入口，不是未经验证的根因结论。尤其是执行下界、动态次数和复合 DAG 问题，必须分别用独立 microbenchmark 或 graph 审计确认后才能进入实现。

## 逐项结果

| kernel | family | 模型 (us) | CUPTI 中位数 [P10, P90] (us) | 误差 | waves | phases | 归类 |
|---|---|---:|---:|---:|---:|---:|---|
| `tileops.kernels.grouped_gemm.grouped_gemm.GroupedGemmKernel` | grouped_gemm | 194351.983 | 1440.546 [1431.010, 1445.708] | +13391.5% | 37 | 20 | `ACCESS_OR_MULTIPLICITY_OVERPROJECTION_CANDIDATE` |
| `tileops.kernels.attention.gqa_dense_prefill.GQAPrefillDenseFwdKernel` | attention | 52.133 | 18.192 [17.587, 18.688] | +186.6% | 1 | 39 | `PERIODIC_NATIVE_COST_CONTEXT_DIVERGENCE_CANDIDATE` |
| `tileops.kernels.elementwise.SinusoidalFwdKernel` | elementwise | 4.114 | 1.536 [1.504, 1.568] | +167.9% | 1 | 11 | `PHASE_WORK_OR_COST_OVERPREDICTION_CANDIDATE` |
| `tileops.kernels.elementwise.AbsFwdKernel` | elementwise | 0.005 | 0.992 [0.960, 1.024] | -99.5% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.NegFwdKernel` | elementwise | 0.005 | 0.992 [0.960, 1.024] | -99.5% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.mhc.mhc_post.MHCPostKernel` | mhc | 0.008 | 1.184 [1.088, 1.222] | -99.3% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.EqFwdKernel` | elementwise | 0.011 | 0.992 [0.960, 0.992] | -98.9% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GtFwdKernel` | elementwise | 0.011 | 0.976 [0.960, 0.992] | -98.9% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GeFwdKernel` | elementwise | 0.011 | 0.960 [0.960, 0.992] | -98.9% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LeFwdKernel` | elementwise | 0.011 | 0.960 [0.960, 0.992] | -98.9% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LtFwdKernel` | elementwise | 0.011 | 0.960 [0.960, 0.992] | -98.9% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.NeFwdKernel` | elementwise | 0.011 | 0.960 [0.960, 0.992] | -98.9% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.PowFwdKernel` | elementwise | 0.030 | 2.656 [2.656, 2.688] | -98.9% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.IsfiniteFwdKernel` | elementwise | 0.011 | 0.960 [0.928, 0.963] | -98.8% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.IsnanFwdKernel` | elementwise | 0.011 | 0.960 [0.928, 0.960] | -98.8% | 1 | 2 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.DivFwdKernel` | elementwise | 0.015 | 1.184 [1.152, 1.184] | -98.8% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.moe.unpermute.MoeUnpermuteKernel` | moe | 0.015 | 1.184 [1.152, 1.219] | -98.7% | 1 | 9 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.moe.permute_align.MoePermuteAlignKernel` | moe | 0.020 | 1.504 [1.504, 1.536] | -98.7% | 1 | 26 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.ErfFwdKernel` | elementwise | 0.015 | 1.152 [1.120, 1.184] | -98.7% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.AddFwdKernel` | elementwise | 0.015 | 1.024 [0.992, 1.024] | -98.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.MulFwdKernel` | elementwise | 0.015 | 1.024 [0.992, 1.024] | -98.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.CeilFwdKernel` | elementwise | 0.015 | 1.024 [0.992, 1.056] | -98.5% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.FloorFwdKernel` | elementwise | 0.015 | 1.024 [0.992, 1.027] | -98.5% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.RoundFwdKernel` | elementwise | 0.015 | 1.024 [1.021, 1.056] | -98.5% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.TruncFwdKernel` | elementwise | 0.015 | 1.024 [0.992, 1.056] | -98.5% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LerpFwdKernel` | elementwise | 0.015 | 0.960 [0.960, 0.992] | -98.5% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.MaskedFillTensorValueFwdKernel` | elementwise | 0.020 | 1.280 [1.152, 1.379] | -98.4% | 1 | 6 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SignFwdKernel` | elementwise | 0.023 | 1.408 [1.376, 1.440] | -98.4% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.mamba.ssd_state_passing.SSDStatePassingFwdKernel` | mamba | 0.018 | 1.024 [0.992, 1.056] | -98.2% | 1 | 11 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.MaskedFillFwdKernel` | elementwise | 0.020 | 0.992 [0.992, 1.024] | -98.0% | 1 | 6 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.BitwiseAndFwdKernel` | elementwise | 0.023 | 1.120 [1.120, 1.152] | -98.0% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.BitwiseOrFwdKernel` | elementwise | 0.023 | 1.120 [1.117, 1.152] | -98.0% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.BitwiseXorFwdKernel` | elementwise | 0.023 | 1.120 [1.088, 1.152] | -98.0% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LerpTensorFwdKernel` | elementwise | 0.022 | 0.992 [0.992, 1.027] | -97.7% | 1 | 6 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.WhereFwdKernel` | elementwise | 0.023 | 1.024 [1.024, 1.059] | -97.7% | 1 | 6 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.FloorDivideFwdKernel` | elementwise | 0.033 | 1.408 [1.376, 1.408] | -97.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LogicalAndFwdKernel` | elementwise | 0.028 | 1.152 [1.056, 1.219] | -97.5% | 1 | 4 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LogicalOrBoolStorageFwdKernel` | elementwise | 0.025 | 0.960 [0.960, 0.992] | -97.4% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.NeBoolStorageFwdKernel` | elementwise | 0.025 | 0.960 [0.960, 0.992] | -97.4% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LogicalOrFwdKernel` | elementwise | 0.028 | 1.024 [0.928, 1.056] | -97.2% | 1 | 4 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.RemainderFwdKernel` | elementwise | 0.039 | 1.408 [1.408, 1.440] | -97.2% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.norm.batch_norm.BatchNormBwdKernel` | norm | 0.040 | 1.280 [1.280, 1.312] | -96.9% | 1 | 20 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.reduction.cumulative.CumulativeKernel` | reduction | 0.219 | 6.944 [6.912, 6.976] | -96.8% | 1 | 7 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.MaximumFwdKernel` | elementwise | 0.046 | 1.376 [1.376, 1.408] | -96.7% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.MinimumFwdKernel` | elementwise | 0.046 | 1.376 [1.376, 1.408] | -96.7% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.EqBoolStorageFwdKernel` | elementwise | 0.036 | 1.056 [1.024, 1.059] | -96.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GeBoolStorageFwdKernel` | elementwise | 0.036 | 1.056 [1.056, 1.088] | -96.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GtBoolStorageFwdKernel` | elementwise | 0.036 | 1.056 [1.024, 1.056] | -96.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LeBoolStorageFwdKernel` | elementwise | 0.036 | 1.056 [1.056, 1.059] | -96.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LtBoolStorageFwdKernel` | elementwise | 0.036 | 1.056 [1.024, 1.056] | -96.6% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.DivTruncFwdKernel` | elementwise | 0.051 | 1.456 [1.440, 1.472] | -96.5% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.deltanet_recurrence.DeltaNetDecodeFP32Kernel` | deltanet_recurrence | 0.209 | 4.800 [4.733, 4.832] | -95.6% | 1 | 14 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.norm.group_norm.GroupNormNoAffineKernel` | norm | 0.070 | 1.536 [1.440, 1.568] | -95.5% | 1 | 11 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SubFwdKernel` | elementwise | 0.048 | 1.056 [1.021, 1.088] | -95.4% | 1 | 4 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.norm.instance_norm.InstanceNormNoAffineKernel` | norm | 0.077 | 1.536 [1.536, 1.568] | -95.0% | 1 | 8 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.RsqrtFwdKernel` | elementwise | 0.053 | 1.056 [1.024, 1.088] | -94.9% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.gated_deltanet_recurrence.GatedDeltaNetDecodeFP32Kernel` | gated_deltanet_recurrence | 0.254 | 4.864 [4.829, 4.928] | -94.8% | 1 | 17 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.norm.group_norm.GroupNormKernel` | norm | 0.080 | 1.504 [1.501, 1.536] | -94.7% | 1 | 12 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.gated_deltanet_recurrence.GatedDeltaNetDecodeKernel` | gated_deltanet_recurrence | 0.377 | 6.848 [6.746, 7.040] | -94.5% | 1 | 17 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.adaptive_avg_pool2d.AdaptiveAvgPool2dKernel` | pool | 0.257 | 4.576 [4.544, 4.643] | -94.4% | 1 | 15 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.avg_pool1d.AvgPool1dSpatialKernel` | pool | 0.096 | 1.696 [1.664, 1.728] | -94.3% | 1 | 19 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.ExpFwdKernel` | elementwise | 0.075 | 1.056 [1.024, 1.059] | -92.9% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.Expm1FwdKernel` | elementwise | 0.078 | 1.056 [1.024, 1.059] | -92.6% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.avg_pool2d.AvgPool2dKernel` | pool | 0.072 | 0.960 [0.928, 0.963] | -92.5% | 1 | 23 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.gla_recurrence.GLADecodeFP32Kernel` | gla_recurrence | 0.370 | 4.816 [4.733, 5.120] | -92.3% | 1 | 14 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.max_pool2d.MaxPool2dKernel` | pool | 0.088 | 1.088 [1.088, 1.120] | -91.9% | 1 | 16 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.norm.batch_norm.BatchNormFwdTrainKernel` | norm | 0.174 | 2.112 [1.984, 2.304] | -91.7% | 1 | 19 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.mamba.ssd_decode.SSDDecodeKernel` | mamba | 0.125 | 1.440 [1.408, 1.443] | -91.3% | 1 | 26 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.reduction.softmax.SoftmaxKernel` | reduction | 0.820 | 8.128 [8.096, 8.160] | -89.9% | 1 | 11 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.gemm_w4a16.GemmW4A16Kernel` | gemm_w4a16 | 0.398 | 3.792 [3.744, 3.808] | -89.5% | 1 | 19 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.rope.RopeNonNeoxKernel` | rope | 0.163 | 1.456 [1.440, 1.475] | -88.8% | 1 | 10 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.adaptive_max_pool2d.AdaptiveMaxPool2dKernel` | pool | 0.541 | 4.624 [4.541, 4.800] | -88.3% | 1 | 18 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.reduction.logsumexp.LogSumExpKernel` | reduction | 0.869 | 7.040 [7.008, 7.072] | -87.7% | 1 | 7 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.rope.RopeLlama31Kernel` | rope | 0.135 | 1.088 [1.056, 1.120] | -87.6% | 1 | 9 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.rope.RopeLongRopeKernel` | rope | 0.135 | 1.088 [1.085, 1.120] | -87.6% | 1 | 9 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.rope.RopeNeoxKernel` | rope | 0.135 | 1.088 [1.056, 1.120] | -87.6% | 1 | 9 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.rope.RopeYarnKernel` | rope | 0.135 | 1.088 [1.056, 1.120] | -87.6% | 1 | 9 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.mamba.cb_producer.CBProducerKernel` | mamba | 0.396 | 3.040 [3.008, 3.072] | -87.0% | 1 | 22 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.avg_pool3d.AvgPool3dKernel` | pool | 0.140 | 1.056 [1.021, 1.056] | -86.7% | 1 | 30 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.mamba.ssd_chunk_state.SSDChunkStateFwdKernel` | mamba | 0.301 | 2.240 [2.240, 2.272] | -86.6% | 1 | 25 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.bmm.BmmKernel` | bmm | 0.292 | 2.144 [2.144, 2.179] | -86.4% | 1 | 9 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LogFwdKernel` | elementwise | 0.167 | 1.216 [1.213, 1.248] | -86.2% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.engram.engram_decode.EngramDecodeKernel` | engram | 3.342 | 23.232 [23.101, 23.475] | -85.6% | 1 | 29 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.Log1pFwdKernel` | elementwise | 0.170 | 1.152 [1.120, 1.184] | -85.2% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.BitwiseNotFwdKernel` | elementwise | 0.545 | 3.584 [3.552, 3.587] | -84.8% | 32 | 2 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.norm.batch_norm.BatchNormFwdInferKernel` | norm | 0.192 | 1.248 [1.184, 1.248] | -84.6% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.reduction.reduce.ReduceKernel` | reduction | 0.264 | 1.696 [1.664, 1.728] | -84.4% | 1 | 4 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.ClampTensorFwdKernel` | elementwise | 0.250 | 1.472 [1.440, 1.475] | -83.0% | 1 | 14 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SqrtFwdKernel` | elementwise | 0.378 | 1.952 [1.920, 1.984] | -80.6% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.rope.RopeNeoxPositionIdsKernel` | rope | 0.349 | 1.536 [1.437, 1.574] | -77.3% | 1 | 14 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.pool.avg_pool2d.AvgPool2dSpatialKernel` | pool | 0.378 | 1.664 [1.664, 1.696] | -77.3% | 2 | 12 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.pool.avg_pool3d.AvgPool3dSpatialKernel` | pool | 0.416 | 1.808 [1.792, 1.824] | -77.0% | 3 | 15 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GeluAndMulFwdKernel` | elementwise | 1.256 | 3.696 [3.546, 3.844] | -66.0% | 8 | 4 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SigmoidFwdKernel` | elementwise | 1.021 | 2.944 [2.781, 3.040] | -65.3% | 4 | 3 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.convolution.GroupConv3dKernel` | convolution | 2.527 | 7.120 [7.005, 7.171] | -64.5% | 1 | 39 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SiluAndMulFwdKernel` | elementwise | 1.368 | 3.792 [3.613, 3.907] | -63.9% | 8 | 4 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SiluFwdKernel` | elementwise | 1.044 | 2.848 [2.749, 3.040] | -63.3% | 4 | 3 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.convolution.GroupConv2dKernel` | convolution | 2.019 | 5.472 [5.405, 5.507] | -63.1% | 1 | 34 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LogicalNotFwdKernel` | elementwise | 0.839 | 2.256 [2.144, 2.432] | -62.8% | 8 | 2 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.reduction.vector_norm.VectorNormKernel` | reduction | 0.583 | 1.536 [1.504, 1.571] | -62.0% | 1 | 5 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.HardsigmoidFwdKernel` | elementwise | 1.134 | 2.896 [2.749, 3.072] | -60.8% | 4 | 3 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GeluFwdKernel` | elementwise | 1.180 | 3.008 [2.848, 3.171] | -60.8% | 4 | 3 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.gemm_w4a16_decode.GemmW4A16DecodeKernel` | gemm_w4a16_decode | 1.338 | 3.408 [3.360, 3.424] | -60.8% | 1 | 15 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LogicalNotBoolStorageFwdKernel` | elementwise | 0.522 | 1.312 [1.280, 1.363] | -60.2% | 2 | 3 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.GeluTanhAndMulFwdKernel` | elementwise | 5.663 | 3.536 [3.360, 3.619] | +60.1% | 8 | 4 | `PHASE_WORK_OR_COST_OVERPREDICTION_CANDIDATE` |
| `tileops.kernels.elementwise.HardswishFwdKernel` | elementwise | 1.180 | 2.928 [2.749, 3.043] | -59.7% | 4 | 3 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.ReluFwdKernel` | elementwise | 0.999 | 2.256 [2.141, 2.371] | -55.7% | 4 | 3 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.AlibiFwdKernel` | elementwise | 0.355 | 0.800 [0.768, 0.832] | -55.6% | 1 | 10 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LeakyReluFwdKernel` | elementwise | 1.075 | 2.336 [2.112, 2.467] | -54.0% | 4 | 6 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.EluFwdKernel` | elementwise | 1.390 | 2.880 [2.720, 3.008] | -51.7% | 4 | 8 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.HardtanhFwdKernel` | elementwise | 1.120 | 2.320 [2.109, 2.496] | -51.7% | 4 | 7 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SeluFwdKernel` | elementwise | 1.410 | 2.880 [2.717, 2.979] | -51.0% | 4 | 3 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.ClampFwdKernel` | elementwise | 1.233 | 2.288 [2.112, 2.496] | -46.1% | 4 | 9 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.LogicalAndBoolStorageFwdKernel` | elementwise | 0.859 | 1.440 [1.408, 1.443] | -40.3% | 2 | 4 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.gemm.GemmKernel` | gemm | 9.362 | 14.528 [14.397, 14.634] | -35.6% | 1 | 16 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.CosFwdKernel` | elementwise | 0.970 | 1.440 [1.408, 1.443] | -32.6% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.SinFwdKernel` | elementwise | 0.961 | 1.408 [1.376, 1.440] | -31.7% | 1 | 3 | `SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION` |
| `tileops.kernels.elementwise.TanhFwdKernel` | elementwise | 3.284 | 2.560 [2.461, 2.694] | +28.3% | 4 | 3 | `PHASE_WORK_OR_COST_OVERPREDICTION_CANDIDATE` |
| `tileops.kernels.elementwise.SoftplusFwdKernel` | elementwise | 2.994 | 4.128 [3.968, 4.224] | -27.5% | 4 | 10 | `MULTI_WAVE_COMPOSITION_UNDERPREDICTION` |
| `tileops.kernels.elementwise.PreluFwdKernel` | elementwise | 1.843 | 2.384 [2.237, 2.563] | -22.7% | 4 | 9 | `WITHIN_TARGET` |
| `tileops.kernels.elementwise.GeluTanhFwdKernel` | elementwise | 3.461 | 2.848 [2.624, 2.947] | +21.5% | 4 | 3 | `WITHIN_TARGET` |
| `tileops.kernels.convolution.Conv3dKernel` | convolution | 21.005 | 17.696 [17.661, 17.763] | +18.7% | 1 | 22 | `WITHIN_TARGET` |
| `tileops.kernels.norm.layer_norm.LayerNormKernel` | norm | 14.832 | 12.624 [12.352, 13.328] | +17.5% | 8 | 11 | `WITHIN_TARGET` |
| `tileops.kernels.norm.ada_layer_norm.AdaLayerNormKernel` | norm | 22.237 | 18.945 [18.336, 19.565] | +17.4% | 8 | 16 | `WITHIN_TARGET` |
| `tileops.kernels.elementwise.BitwiseAndBoolStorageFwdKernel` | elementwise | 6.539 | 7.104 [6.944, 8.234] | -7.9% | 16 | 5 | `WITHIN_TARGET` |
| `tileops.kernels.elementwise.BitwiseOrBoolStorageFwdKernel` | elementwise | 6.539 | 7.104 [6.941, 8.285] | -7.9% | 16 | 5 | `WITHIN_TARGET` |
| `tileops.kernels.elementwise.BitwiseXorBoolStorageFwdKernel` | elementwise | 6.539 | 7.088 [6.909, 7.974] | -7.7% | 16 | 5 | `WITHIN_TARGET` |
| `tileops.kernels.norm.fused_add_norm.FusedAddLayerNormKernel` | norm | 24.180 | 23.168 [22.698, 23.658] | +4.4% | 8 | 16 | `WITHIN_TARGET` |
| `tileops.kernels.norm.fused_add_norm.FusedAddRMSNormKernel` | norm | 12.275 | 12.528 [12.087, 13.318] | -2.0% | 8 | 13 | `WITHIN_TARGET` |
| `tileops.kernels.elementwise.MishFwdKernel` | elementwise | 4.199 | 4.272 [4.128, 4.422] | -1.7% | 4 | 3 | `WITHIN_TARGET` |

## 不可比较的捕获

| kernel | 原因 |
|---|---|
| `tileops.kernels.convolution.Conv2d1x1Kernel` | CUPTI capture must contain exactly one kernel summary row; found 2 |
| `tileops.kernels.convolution.Conv2dKernel` | CUPTI capture must contain exactly one kernel summary row; found 2 |
| `tileops.kernels.elementwise.ReciprocalFwdKernel` | CUPTI capture must contain exactly one kernel summary row; found 2 |
| `tileops.kernels.reduction.logical_reduce.LogicalReduceKernel` | CUPTI capture must contain exactly one kernel summary row; found 2 |

## 规模字段的限制

`logical_tensor_argument_bytes_per_launch` 只统计调用时已经存在的输入张量。对只生成输出的 kernel，它可能是 0，因此不能单独代表工作规模。报告同时保留模型侧的 `modeled_payload_bytes`、work units、waves 和具体参数；后续规模分组应改用语义工作量，不能根据输入字节数做模型修补。

完整实验环境、每次 CUPTI 采样的均值/中位数/标准差/极值、产物 SHA-256、kernel 参数、主导 phase 和 native wave 信息保存在同名 JSON/CSV 文件中。

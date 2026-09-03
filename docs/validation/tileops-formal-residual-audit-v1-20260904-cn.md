# TileOps 正式误差的最小 skeleton 反事实审计

> 本报告不修改模型，也不把反事实结果当作验收结果。它只回答：若将独立定标的 H200 minimal-observable-store skeleton 的完整 CUPTI 曲面加到冻结模型结果，哪些案例值得优先检查。该曲面仍含 shared/global store，不能作为正式 cost 接入。

- `audit_digest=68e7d734a08a8f6bc8ca90eb38a5435df9e3a7cc424d6e50371d6e785a8cd898`
- 正式案例：134；原始 ±25% 内：5。
- raw skeleton 曲面域内：102；域外驻留配置：32。
- 域内反事实进入 ±25%：65；仍超限：37。

反事实使用编译产物的物理 grid 作为 launched CTA 数，并分别记录 logical work units、每波 active work units 和 active physical CTAs；驻留数不在 1/2/4/8 时不插值。问题代码只是下一项证据需求，不是根因结论或正式验收结果。

## 下一项证据分组

| 代码 | 数量 |
|---|---:|
| `CONTROL_ALREADY_WITHIN_25_PERCENT` | 5 |
| `NATIVE_TOP_PHASE_CONTRACTION_AFTER_SKELETON_DECOMPOSITION` | 4 |
| `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` | 15 |
| `NATIVE_TOP_PHASE_OTHER_AFTER_SKELETON_DECOMPOSITION` | 2 |
| `NATIVE_TOP_PHASE_REDUCTION_AFTER_SKELETON_DECOMPOSITION` | 2 |
| `NATIVE_TOP_PHASE_SFU_AFTER_SKELETON_DECOMPOSITION` | 5 |
| `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` | 32 |
| `RAW_SKELETON_UPLIFT_OVERSHOOT_REQUIRES_DECOMPOSITION` | 9 |
| `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` | 60 |

## 原始误差超过 25% 的逐项记录

| kernel | family/size | 原模型 (µs) | CUPTI (µs) | 原误差 | launched grid/residency | raw-skeleton 反事实 (µs) | 反事实误差 | 下一项证据 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `tileops.kernels.elementwise.SinusoidalFwdKernel` | elementwise/small | 4.114 | 1.536 | +167.9% | 1/8 | 4.960 | +222.9% | `RAW_SKELETON_UPLIFT_OVERSHOOT_REQUIRES_DECOMPOSITION` |
| `tileops.kernels.grouped_gemm.grouped_gemm.GroupedGemmKernel` | grouped_gemm/large | 3074.315 | 1442.146 | +113.2% | 4864/3 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.ReciprocalFwdKernel` | elementwise/small | 0.003 | 1.184 | -99.7% | 1/8 | 0.849 | -28.3% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.elementwise.AbsFwdKernel` | elementwise/small | 0.005 | 0.992 | -99.5% | 1/8 | 0.851 | -14.2% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.NegFwdKernel` | elementwise/small | 0.005 | 0.960 | -99.5% | 1/8 | 0.851 | -11.4% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.mhc.mhc_post.MHCPostKernel` | mhc/medium | 0.008 | 1.152 | -99.3% | 20/16 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.EqFwdKernel` | elementwise/medium | 0.011 | 0.992 | -98.9% | 4/8 | 0.859 | -13.5% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.LeFwdKernel` | elementwise/medium | 0.011 | 0.992 | -98.9% | 4/8 | 0.859 | -13.5% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.LtFwdKernel` | elementwise/medium | 0.011 | 0.992 | -98.9% | 4/8 | 0.859 | -13.5% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.GeFwdKernel` | elementwise/medium | 0.011 | 0.960 | -98.9% | 4/8 | 0.859 | -10.6% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.GtFwdKernel` | elementwise/medium | 0.011 | 0.960 | -98.9% | 4/8 | 0.859 | -10.6% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.NeFwdKernel` | elementwise/medium | 0.011 | 0.960 | -98.9% | 4/8 | 0.859 | -10.6% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.PowFwdKernel` | elementwise/medium | 0.030 | 2.656 | -98.9% | 2/8 | 0.877 | -67.0% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.elementwise.IsfiniteFwdKernel` | elementwise/small | 0.011 | 0.960 | -98.8% | 1/8 | 0.857 | -10.7% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.IsnanFwdKernel` | elementwise/small | 0.011 | 0.944 | -98.8% | 1/8 | 0.857 | -9.2% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.DivFwdKernel` | elementwise/medium | 0.015 | 1.152 | -98.7% | 2/6 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.moe.unpermute.MoeUnpermuteKernel` | moe/small | 0.015 | 1.184 | -98.7% | 4/1 | 0.908 | -23.3% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.moe.permute_align.MoePermuteAlignKernel` | moe/small | 0.020 | 1.504 | -98.7% | 1/5 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.ErfFwdKernel` | elementwise/small | 0.015 | 1.152 | -98.7% | 1/6 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.AddFwdKernel` | elementwise/medium | 0.015 | 1.024 | -98.6% | 2/8 | 0.861 | -15.9% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.MulFwdKernel` | elementwise/medium | 0.015 | 1.008 | -98.6% | 2/8 | 0.861 | -14.6% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.CeilFwdKernel` | elementwise/small | 0.015 | 1.024 | -98.5% | 1/8 | 0.861 | -15.9% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.FloorFwdKernel` | elementwise/small | 0.015 | 1.024 | -98.5% | 1/8 | 0.861 | -15.9% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.RoundFwdKernel` | elementwise/small | 0.015 | 1.024 | -98.5% | 1/8 | 0.861 | -15.9% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.TruncFwdKernel` | elementwise/small | 0.015 | 1.024 | -98.5% | 1/8 | 0.861 | -15.9% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.LerpFwdKernel` | elementwise/medium | 0.015 | 0.960 | -98.5% | 2/8 | 0.861 | -10.3% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.MaskedFillTensorValueFwdKernel` | elementwise/small | 0.020 | 1.280 | -98.4% | 1/4 | 0.827 | -35.4% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.elementwise.SignFwdKernel` | elementwise/small | 0.023 | 1.408 | -98.4% | 1/8 | 0.869 | -38.3% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.mamba.ssd_state_passing.SSDStatePassingFwdKernel` | mamba/small | 0.018 | 1.024 | -98.2% | 4/16 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.MaskedFillFwdKernel` | elementwise/small | 0.020 | 0.992 | -98.0% | 1/4 | 0.827 | -16.6% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.BitwiseAndFwdKernel` | elementwise/medium | 0.023 | 1.120 | -98.0% | 2/8 | 0.869 | -22.4% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.BitwiseOrFwdKernel` | elementwise/medium | 0.023 | 1.120 | -98.0% | 2/8 | 0.869 | -22.4% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.BitwiseXorFwdKernel` | elementwise/medium | 0.023 | 1.120 | -98.0% | 2/8 | 0.869 | -22.4% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.WhereFwdKernel` | elementwise/small | 0.023 | 1.056 | -97.8% | 1/4 | 0.830 | -21.4% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.LerpTensorFwdKernel` | elementwise/small | 0.022 | 0.992 | -97.7% | 1/4 | 0.829 | -16.4% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.FloorDivideFwdKernel` | elementwise/medium | 0.033 | 1.408 | -97.6% | 2/8 | 0.880 | -37.5% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.deltanet_recurrence.DeltaNetDecodeFP32Kernel` | deltanet_recurrence/medium | 0.115 | 4.816 | -97.6% | 4/1 | 1.008 | -79.1% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.elementwise.LogicalAndFwdKernel` | elementwise/small | 0.028 | 1.152 | -97.5% | 1/8 | 0.874 | -24.1% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.LogicalOrBoolStorageFwdKernel` | elementwise/small | 0.025 | 0.960 | -97.4% | 1/8 | 0.871 | -9.3% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.NeBoolStorageFwdKernel` | elementwise/small | 0.025 | 0.960 | -97.4% | 1/8 | 0.871 | -9.3% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.LogicalOrFwdKernel` | elementwise/small | 0.028 | 1.024 | -97.2% | 1/8 | 0.874 | -14.6% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.RemainderFwdKernel` | elementwise/medium | 0.039 | 1.408 | -97.2% | 2/8 | 0.886 | -37.1% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.norm.batch_norm.BatchNormBwdKernel` | norm/medium | 0.040 | 1.312 | -97.0% | 64/32 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.reduction.cumulative.CumulativeKernel` | reduction/large | 0.219 | 6.944 | -96.8% | 8/3 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.MaximumFwdKernel` | elementwise/medium | 0.046 | 1.376 | -96.7% | 2/8 | 0.892 | -35.1% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.elementwise.MinimumFwdKernel` | elementwise/medium | 0.046 | 1.376 | -96.7% | 2/8 | 0.892 | -35.1% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.elementwise.EqBoolStorageFwdKernel` | elementwise/small | 0.036 | 1.056 | -96.6% | 1/8 | 0.881 | -16.5% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.GeBoolStorageFwdKernel` | elementwise/small | 0.036 | 1.056 | -96.6% | 1/8 | 0.881 | -16.5% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.GtBoolStorageFwdKernel` | elementwise/small | 0.036 | 1.056 | -96.6% | 1/8 | 0.881 | -16.5% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.LeBoolStorageFwdKernel` | elementwise/small | 0.036 | 1.056 | -96.6% | 1/8 | 0.881 | -16.5% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.LtBoolStorageFwdKernel` | elementwise/small | 0.036 | 1.056 | -96.6% | 1/8 | 0.881 | -16.5% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.DivTruncFwdKernel` | elementwise/medium | 0.051 | 1.472 | -96.6% | 8/8 | 0.901 | -38.8% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.elementwise.SubFwdKernel` | elementwise/medium | 0.048 | 1.072 | -95.5% | 16/8 | 0.904 | -15.7% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.norm.group_norm.GroupNormNoAffineKernel` | norm/small | 0.070 | 1.536 | -95.5% | 16/16 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.gated_deltanet_recurrence.GatedDeltaNetDecodeFP32Kernel` | gated_deltanet_recurrence/medium | 0.234 | 4.864 | -95.2% | 4/1 | 1.127 | -76.8% | `NATIVE_TOP_PHASE_SFU_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.norm.instance_norm.InstanceNormNoAffineKernel` | norm/small | 0.077 | 1.536 | -95.0% | 32/16 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.RsqrtFwdKernel` | elementwise/small | 0.053 | 1.056 | -94.9% | 1/8 | 0.899 | -14.9% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.norm.group_norm.GroupNormKernel` | norm/medium | 0.080 | 1.504 | -94.7% | 16/16 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.gated_deltanet_recurrence.GatedDeltaNetDecodeKernel` | gated_deltanet_recurrence/medium | 0.377 | 6.912 | -94.6% | 4/1 | 1.269 | -81.6% | `NATIVE_TOP_PHASE_SFU_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.pool.adaptive_avg_pool2d.AdaptiveAvgPool2dKernel` | pool/large | 0.257 | 4.608 | -94.4% | 18/8 | 1.115 | -75.8% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.pool.avg_pool1d.AvgPool1dSpatialKernel` | pool/large | 0.096 | 1.696 | -94.3% | 86/8 | 1.000 | -41.0% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.elementwise.ExpFwdKernel` | elementwise/small | 0.075 | 1.056 | -92.9% | 1/8 | 0.921 | -12.8% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.Expm1FwdKernel` | elementwise/small | 0.078 | 1.056 | -92.6% | 1/8 | 0.924 | -12.5% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.gla_recurrence.GLADecodeFP32Kernel` | gla_recurrence/medium | 0.370 | 4.800 | -92.3% | 4/1 | 1.262 | -73.7% | `NATIVE_TOP_PHASE_SFU_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.pool.avg_pool2d.AvgPool2dKernel` | pool/small | 0.072 | 0.928 | -92.2% | 1/8 | 0.918 | -1.0% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.pool.max_pool2d.MaxPool2dKernel` | pool/medium | 0.088 | 1.088 | -91.9% | 4/8 | 0.936 | -14.0% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.norm.batch_norm.BatchNormFwdTrainKernel` | norm/small | 0.174 | 2.144 | -91.9% | 64/32 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.mamba.ssd_decode.SSDDecodeKernel` | mamba/medium | 0.125 | 1.440 | -91.3% | 64/16 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.reduction.softmax.SoftmaxKernel` | reduction/medium | 0.820 | 8.128 | -89.9% | 2/4 | 1.628 | -80.0% | `NATIVE_TOP_PHASE_REDUCTION_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.gemm_w4a16.GemmW4A16Kernel` | gemm_w4a16/medium | 0.398 | 3.776 | -89.5% | 1/4 | 1.205 | -68.1% | `NATIVE_TOP_PHASE_CONTRACTION_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.rope.RopeNonNeoxKernel` | rope/medium | 0.163 | 1.472 | -88.9% | 4/4 | 0.972 | -33.9% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.pool.adaptive_max_pool2d.AdaptiveMaxPool2dKernel` | pool/large | 0.541 | 4.624 | -88.3% | 18/8 | 1.399 | -69.8% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.pool.avg_pool3d.AvgPool3dSpatialKernel` | pool/large | 0.220 | 1.792 | -87.7% | 392/16 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.reduction.logsumexp.LogSumExpKernel` | reduction/medium | 0.869 | 7.040 | -87.7% | 16/4 | 1.686 | -76.0% | `NATIVE_TOP_PHASE_REDUCTION_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.rope.RopeLlama31Kernel` | rope/medium | 0.135 | 1.088 | -87.6% | 4/8 | 0.983 | -9.7% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.rope.RopeLongRopeKernel` | rope/medium | 0.135 | 1.088 | -87.6% | 4/8 | 0.983 | -9.7% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.rope.RopeNeoxKernel` | rope/medium | 0.135 | 1.088 | -87.6% | 4/8 | 0.983 | -9.7% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.rope.RopeYarnKernel` | rope/medium | 0.135 | 1.088 | -87.6% | 4/8 | 0.983 | -9.7% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.mamba.cb_producer.CBProducerKernel` | mamba/medium | 0.396 | 3.040 | -87.0% | 2/7 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.pool.avg_pool3d.AvgPool3dKernel` | pool/small | 0.140 | 1.056 | -86.7% | 1/16 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.mamba.ssd_chunk_state.SSDChunkStateFwdKernel` | mamba/medium | 0.300 | 2.240 | -86.6% | 8/10 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.bmm.BmmKernel` | bmm/large | 0.292 | 2.144 | -86.4% | 16/1 | 1.193 | -44.4% | `NATIVE_TOP_PHASE_CONTRACTION_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.elementwise.LogFwdKernel` | elementwise/small | 0.167 | 1.216 | -86.2% | 1/6 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.BitwiseNotFwdKernel` | elementwise/large | 0.515 | 3.584 | -85.6% | 4096/8 | 4.889 | +36.4% | `RAW_SKELETON_UPLIFT_OVERSHOOT_REQUIRES_DECOMPOSITION` |
| `tileops.kernels.engram.engram_decode.EngramDecodeKernel` | engram/large | 3.342 | 23.200 | -85.6% | 1/3 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.Log1pFwdKernel` | elementwise/small | 0.170 | 1.152 | -85.2% | 1/6 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.norm.batch_norm.BatchNormFwdInferKernel` | norm/small | 0.192 | 1.248 | -84.6% | 8/32 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.reduction.reduce.ReduceKernel` | reduction/small | 0.264 | 1.696 | -84.4% | 1/16 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.ClampTensorFwdKernel` | elementwise/small | 0.250 | 1.472 | -83.0% | 1/4 | 1.057 | -28.2% | `NATIVE_TOP_PHASE_OTHER_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.pool.avg_pool2d.AvgPool2dSpatialKernel` | pool/large | 0.322 | 1.696 | -81.0% | 181/8 | 1.290 | -24.0% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.SqrtFwdKernel` | elementwise/small | 0.378 | 1.920 | -80.3% | 1/8 | 1.224 | -36.3% | `NATIVE_TOP_PHASE_SFU_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.rope.RopeNeoxPositionIdsKernel` | rope/medium | 0.349 | 1.536 | -77.3% | 21/8 | 1.208 | -21.4% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.MishFwdKernel` | elementwise/large | 1.058 | 4.304 | -75.4% | 512/6 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.SoftplusFwdKernel` | elementwise/large | 1.057 | 4.112 | -74.3% | 512/8 | 2.249 | -45.3% | `NATIVE_TOP_PHASE_SFU_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.convolution.Conv2d1x1Kernel` | convolution/medium | 0.936 | 3.072 | -69.5% | 8/1 | 1.832 | -40.4% | `NATIVE_TOP_PHASE_CONTRACTION_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.elementwise.GeluFwdKernel` | elementwise/large | 1.030 | 3.040 | -66.1% | 512/5 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.LogicalNotFwdKernel` | elementwise/large | 0.772 | 2.256 | -65.8% | 1024/8 | 2.311 | +2.5% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.GeluAndMulFwdKernel` | elementwise/large | 1.256 | 3.648 | -65.6% | 1024/1 | 4.913 | +34.7% | `RAW_SKELETON_UPLIFT_OVERSHOOT_REQUIRES_DECOMPOSITION` |
| `tileops.kernels.elementwise.EluFwdKernel` | elementwise/large | 1.030 | 2.912 | -64.6% | 512/8 | 2.222 | -23.7% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.HardswishFwdKernel` | elementwise/large | 1.030 | 2.896 | -64.4% | 512/8 | 2.222 | -23.3% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.SigmoidFwdKernel` | elementwise/large | 1.030 | 2.896 | -64.4% | 512/8 | 2.222 | -23.3% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.HardsigmoidFwdKernel` | elementwise/large | 1.030 | 2.864 | -64.0% | 512/8 | 2.222 | -22.4% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.SeluFwdKernel` | elementwise/large | 1.030 | 2.864 | -64.0% | 512/8 | 2.222 | -22.4% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.SiluAndMulFwdKernel` | elementwise/large | 1.368 | 3.776 | -63.8% | 1024/1 | 5.025 | +33.1% | `RAW_SKELETON_UPLIFT_OVERSHOOT_REQUIRES_DECOMPOSITION` |
| `tileops.kernels.elementwise.SiluFwdKernel` | elementwise/large | 1.030 | 2.832 | -63.6% | 512/8 | 2.222 | -21.5% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.GeluTanhFwdKernel` | elementwise/large | 1.030 | 2.816 | -63.4% | 512/6 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.convolution.GroupConv3dKernel` | convolution/medium | 2.536 | 6.880 | -63.1% | 72/7 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.convolution.GroupConv2dKernel` | convolution/medium | 2.019 | 5.472 | -63.1% | 64/7 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.reduction.vector_norm.VectorNormKernel` | reduction/medium | 0.583 | 1.568 | -62.8% | 1/12 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.GeluTanhAndMulFwdKernel` | elementwise/large | 5.663 | 3.520 | +60.9% | 1024/1 | 9.320 | +164.8% | `RAW_SKELETON_UPLIFT_OVERSHOOT_REQUIRES_DECOMPOSITION` |
| `tileops.kernels.elementwise.LogicalNotBoolStorageFwdKernel` | elementwise/large | 0.515 | 1.312 | -60.8% | 256/8 | 1.534 | +16.9% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.gemm_w4a16_decode.GemmW4A16DecodeKernel` | gemm_w4a16_decode/large | 1.331 | 3.392 | -60.7% | 16/5 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.TanhFwdKernel` | elementwise/large | 1.030 | 2.544 | -59.5% | 512/8 | 2.222 | -12.7% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.convolution.Conv2dKernel` | convolution/medium | 1.255 | 2.912 | -56.9% | 19/4 | 2.074 | -28.8% | `NATIVE_TOP_PHASE_OTHER_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.elementwise.AlibiFwdKernel` | elementwise/small | 0.355 | 0.800 | -55.6% | 1/8 | 1.201 | +50.1% | `RAW_SKELETON_UPLIFT_OVERSHOOT_REQUIRES_DECOMPOSITION` |
| `tileops.kernels.elementwise.HardtanhFwdKernel` | elementwise/large | 1.030 | 2.320 | -55.6% | 512/8 | 2.222 | -4.2% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.ClampFwdKernel` | elementwise/large | 1.030 | 2.304 | -55.3% | 512/8 | 2.222 | -3.6% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.LeakyReluFwdKernel` | elementwise/large | 1.030 | 2.304 | -55.3% | 512/8 | 2.222 | -3.6% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.ReluFwdKernel` | elementwise/large | 1.030 | 2.256 | -54.4% | 489/8 | 2.206 | -2.2% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.reduction.logical_reduce.LogicalReduceKernel` | reduction/large | 0.977 | 1.984 | -50.8% | 16/10 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.elementwise.LogicalAndBoolStorageFwdKernel` | elementwise/large | 0.772 | 1.376 | -43.9% | 192/8 | 1.748 | +27.0% | `RAW_SKELETON_UPLIFT_OVERSHOOT_REQUIRES_DECOMPOSITION` |
| `tileops.kernels.gemm.GemmKernel` | gemm/large | 9.362 | 14.560 | -35.7% | 64/1 | 10.296 | -29.3% | `NATIVE_TOP_PHASE_CONTRACTION_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.elementwise.PreluFwdKernel` | elementwise/large | 1.545 | 2.384 | -35.2% | 512/8 | 2.737 | +14.8% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.norm.fused_add_norm.FusedAddRMSNormKernel` | norm/large | 8.239 | 12.592 | -34.6% | 1024/5 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |
| `tileops.kernels.norm.layer_norm.LayerNormKernel` | norm/large | 8.239 | 12.592 | -34.6% | 1024/4 | 9.951 | -21.0% | `RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT` |
| `tileops.kernels.elementwise.CosFwdKernel` | elementwise/small | 0.970 | 1.440 | -32.6% | 1/8 | 1.816 | +26.1% | `RAW_SKELETON_UPLIFT_OVERSHOOT_REQUIRES_DECOMPOSITION` |
| `tileops.kernels.convolution.Conv3dKernel` | convolution/large | 12.090 | 17.712 | -31.7% | 128/1 | 13.067 | -26.2% | `NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION` |
| `tileops.kernels.elementwise.SinFwdKernel` | elementwise/small | 0.961 | 1.408 | -31.7% | 1/8 | 1.807 | +28.3% | `RAW_SKELETON_UPLIFT_OVERSHOOT_REQUIRES_DECOMPOSITION` |
| `tileops.kernels.norm.fused_add_norm.FusedAddLayerNormKernel` | norm/large | 16.478 | 23.152 | -28.8% | 1024/3 | — | — | `RAW_SKELETON_RESIDENCY_DOMAIN_GAP` |

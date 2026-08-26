# TileLang / CUTLASS GEMM 对照实验

本文回答两个问题：

1. 当前 TileLang GEMM 的实际速度是否明显慢于 CUTLASS，从而导致 TileSight 低估；
2. 当 CUTLASS kernel 接近 TileSight 所假设的高效实现时，模型能达到什么精度。

结论先行：**TileLang 并不比可比的 CUTLASS 实现慢一倍。** 在 4096³ 和 8192³ 两个大测例中，TileLang 与 CUTLASS auto K64 的差异分别为 `+2.9%` 和 `-8.9%`；在更严格的 K32、3-stage、单 consumer warpgroup 对照中，TileLang 反而快 `27.8%` 和 `31.2%`。TileSight 对 TileLang 的约 46%–48% 低估符合作者所说的“可实现性能上界”语义，不能解释为 TileLang 实现差。

高度调优的 CUTLASS ping-pong/cluster2 kernel 在 4096³ 上距离 TileSight 的 compute-side 预测只有 4.3%，但在 8192³ 的 `AlongN/swizzle=2` 配置上，当前 GEMM 接口不能表达 persistent scheduler、Hopper cluster 和 TMA multicast；按公开 raster 参数直接调用 cache model 会把时间高估到 4.809 ms，而实际 CUPTI 时间为 1.902 ms。这说明“对优化 CUTLASS 较准”有具体前提，不是仅凭 `op/tb/wp/stage` 就能保证。

## 1. 实验环境

实验日期为 2026-08-24。

| 项目 | 值 |
| --- | --- |
| GPU | NVIDIA H100 PCIe，114 SM，80 GB，350 W |
| driver | 610.43.02 |
| CUDA / nvcc | 12.9.86 |
| TileLang | 0.1.12 |
| PyTorch | 2.9.1+cu128 |
| CUTLASS | 4.3.2，commit `7252a2d17e5c33c3e8651d64e9c4bdf675768666` |
| 当前 TileSight GEMM backend | DeepStack `ae`，commit `d8ffb49ae62584d3812ad6944ea6a737e8e64052` |
| 作者新版 TileSight | commit `48e4158459bee5df830ae4ab7dda541edaa3dc4d` |
| TileSight arch profile | `H100_PCIE.set_to_microbench()`，FP16 Tensor Core 662.96 TFLOP/s |

持续运行 8192³ GEMM 时，`nvidia-smi dmon` 观测到 SM clock 约 1530–1560 MHz、板卡功耗约 346 W；设备处于 P0。TileSight profile 使用固定的 microbenchmark throughput，并不读取每次 kernel 的动态频率。频率差异可能贡献误差，但无法解释接近 2 倍的差距：调优后的 CUTLASS 同机可达到约 578 TFLOP/s。

## 2. 计时口径：只使用 CUPTI

最终表中没有 CUDA event 数字。

- TileLang 使用 `do_bench(..., backend="cupti", n_repeat=20)`；
- CUTLASS runner 的 profiling loop 默认不创建或读取 CUDA event，只在循环前后同步；
- runner 用 `cudaProfilerStart/Stop` 标出 capture range。这两个调用只控制 CUPTI 采集范围，不负责计时；
- Nsight Systems 使用 `--trace=cuda --cuda-event-trace=false --capture-range=cudaProfilerApi`；
- CUPTI activity 只包含 warmup 后的 20 次 4096³ kernel 或 10 次 8192³ kernel；
- 表中的 CUTLASS 时间是这些 CUDA kernel activity duration 的均值；
- 4096³ 的最快 kernel 仍有约 253 us，8192³ 为 1.9–4.9 ms，不再处于二十微秒量级的 launch 噪声区间。

PyTorch/cuBLAS 控制程序也使用相同 capture-range 方法，源码见 `experiments/drivers/torch_gemm_cupti_control.py`。CUTLASS runner 见 `experiments/drivers/cutlass_hopper_gemm_control.cu`。

曾经有一批 CUTLASS 二进制缺少官方 CMake release 定义，`ptxas` 明确报告 WGMMA 跨函数边界被串行化。那批数据全部作废。最终二进制包含 CUTLASS 官方构建所用的 `-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1`、`-DNDEBUG` 等选项，编译时不再出现该警告。

## 3. 对照 kernel

所有自建 kernel 均为 FP16 input/output、FP32 accumulator、RCR 内存契约：`A[M,K]` row-major、`B[N,K]` row-major，并计算 `A @ B.T` 得到 row-major `C[M,N]`。所有结果均通过 correctness check。

### 3.1 TileLang baseline

```text
CTA tile              128x128x32
stages                3
semantic threads      128
physical threads      256
warp specialization   1 producer WG + 1 consumer WG
physical grid         M/128 x N/128
raster                rasterization2DRow(panel=10)
registers/thread      240
dynamic SMEM          49,152 B
resident CTA limit    1/SM
```

TileSight 输入为：

```text
tb_shape=(128,128,32)
wp_shape=(32,128,32)
stage_num=3
mma_type=wgmma
row_panel=10, raster_axis=legacy
```

### 3.2 CUTLASS exact K32

它尽量匹配 TileLang 的 K32、3 stages、cluster1、单 producer/consumer warpgroup，并使用 TMA epilogue。CUTLASS 只支持 1/2/4/8 等 swizzle，故使用最接近 panel 10 的 `AlongM/swizzle=8`。

```text
CTA tile              128x128x32
stages                3
cluster               1x1x1
mainloop              KernelTmaWarpSpecialized
epilogue              TmaWarpSpecialized
physical threads      256
physical grid         32x32 for 4096^3
registers/thread      154
dynamic SMEM          49,664 B
resident CTA limit    1/SM
```

高层 shape/stage/consumer-warp 参数与 TileLang 基本相同，物理 block、grid、SMEM 和 residency 也接近；寄存器分配与具体实现不同。

### 3.3 CUTLASS auto K64

这是 CUTLASS 在 cluster1、3 stages 下对 K64 的自动 schedule：

```text
CTA tile              128x128x64
stages                3
cluster               1x1x1
mainloop              KernelTmaWarpSpecializedCooperative
physical threads      384
consumer WGs          2, cooperative
physical grid         114 persistent CTAs for 4096^3
registers/thread      168
dynamic SMEM          98,560 B
resident CTA limit    1/SM
```

这不是与 TileLang 完全同参的 kernel：K tile、consumer warpgroup 数和 physical scheduler 都不同。它用于检验“两个框架各自合理实现的性能是否接近”。

### 3.4 CUTLASS tuned ping-pong/cluster2

CUTLASS Profiler 的 canonical NTN 候选集显示，4096³ 最快为 ping-pong + TMA epilogue，8192³ 最快为 cooperative + TMA；二者都使用 K64、cluster2、6 stages。为保留与 TileLang 相同的 RCR contract，正式 CUPTI 对照使用只慢约 1% 的 ping-pong + TMA 版本：

```text
CTA tile              128x128x64
stages                6
cluster               2x1x1
mainloop              KernelTmaWarpSpecializedPingpong
epilogue              TmaWarpSpecialized
physical threads      384
physical grid         (2,57,1) = 114 CTAs = 57 clusters for 4096^3
registers/thread      168
dynamic SMEM          214,016 B
resident CTA limit    1/SM
raster, 4096^3        AlongM/swizzle=1
raster, 8192^3        AlongN/swizzle=2
```

生成符号明确包含 `SM90_TMA_LOAD_MULTICAST`。这是 persistent、cluster-aware 的实现，而当前 `calculate_matmul_pipeline_wave(..., mma_type="wgmma")` 没有 H100 WGMMA cluster 或 physical-grid 参数。

## 4. CUPTI 实测

### 4.1 实际 kernel latency

| 实现 | 4096³ (us) | 4096³ TFLOP/s | 8192³ (us) | 8192³ TFLOP/s |
| --- | ---: | ---: | ---: | ---: |
| TileLang K32/stage3 | 425.360 | 323.1 | 3356.559 | 327.6 |
| CUTLASS exact K32/stage3/TMA | 588.836 | 233.4 | 4876.406 | 225.5 |
| CUTLASS auto K64/stage3 | 413.291 | 332.5 | 3684.373 | 298.4 |
| CUTLASS tuned K64/stage6/cluster2 | 253.073 | 543.1 | 1902.486 | 577.9 |
| PyTorch/cuBLAS hardware control | 292.238 | 470.3 | 2191.908 | 501.6 |

相对关系：

- TileLang 相比 exact K32 CUTLASS 快 27.8% / 31.2%；
- TileLang 相比 auto K64 CUTLASS 慢 2.9% / 快 8.9%，属于同一性能量级；
- tuned CUTLASS 通过改变 K tile、stage、cluster、warp schedule、raster 和 physical scheduler，比 TileLang 快约 40%–43%；
- 因此“TileLang 和 CUTLASS 应当差不多”对可比的常规优化实现成立，但不能把任意 CUTLASS 实例或仅相同的 CTA shape 当成相同执行过程。

### 4.2 TileSight prediction

| 对象与实际输入 | 4096³ prediction / CUPTI | 误差 | 8192³ prediction / CUPTI | 误差 |
| --- | ---: | ---: | ---: | ---: |
| TileLang K32, legacy row panel 10 | 230.221 / 425.360 us | -45.9% | 1751.317 / 3356.559 us | -47.8% |
| CUTLASS exact K32, AlongM/8 | 230.221 / 588.836 us | -60.9% | 1751.317 / 4876.406 us | -64.1% |
| CUTLASS auto K64, AlongM/1 | 232.277 / 413.291 us | -43.8% | 2797.372 / 3684.373 us | -24.1% |
| CUTLASS tuned, actual raster | 242.121 / 253.073 us | -4.3% | 4809.494 / 1902.486 us | +152.8% |

最后一行需要特别解释：如果错误地保留 legacy `row_panel=10`，8192³ 会得到 1798.806 us，看起来只低估 5.4%；但实际 CUTLASS 参数是 `AlongN/swizzle=2`。按 TileSight 源码声明的映射传入 `row_panel=64, column_panel=2, raster_axis="along_n"` 后，cache model 只给出约 9.87% L2 hit rate，进而预测 4809 us。不能为了结果好看而使用错误参数。

这次高估很可能来自模型输入没有表达下列事实：

- 2x1x1 Hopper CTA cluster；
- TMA multicast；
- physical grid 只有 114 个 persistent CTAs，而 work grid 有 4096 个 tiles；
- ping-pong consumer schedule；
- operand layout 对 raster 复用方向的影响。

因此 tuned CUTLASS 的 4096³ 结果证明 compute-side achievable bound 可以相当接近；8192³ 则证明完整 latency 仍依赖当前参数表之外的 cache/scheduler 语义。

## 5. 对此前问题的修正

### 5.1 不是 adapter 少传了 TileSight 声明的参数

TileLang adapter 已经提供当前 GEMM 函数签名要求的 `op_shape/tb_shape/wp_shape/stage_num/arch/mem_levels/mma_type/raster`。调用正常完成，coverage 为 complete。误差发生在 TileSight 用这些量推断某个可实现 schedule 时，不是 adapter 漏字段或 API 调错。

### 5.2 也不能归因于 TileLang kernel 优化差

TileLang 与 CUTLASS auto K64 实测接近，并且明显快于严格 K32 CUTLASS。故“TileLang 只有一个 consumer warpgroup，所以只能达到约半峰值”不是完整解释。单 consumer warpgroup、pipeline 指令顺序、epilogue 和 scheduler 的组合才决定实际 II；只看 warpgroup 数量无法唯一决定吞吐。

### 5.3 物理资源信息有用，但不足以把上界模型变成实例预测器

NCU 能补充 block、grid、register、SMEM 和 occupancy。这些事实可以发现模型内部 resource inference 与二进制不一致，但即便 CUTLASS exact 与 TileLang 的物理 block/grid/SMEM/residency 已非常接近，两者速度仍不同。要预测具体实现，还需要 operation dependency、真实软件流水顺序、TMA/WGMMA/barrier overlap、persistent scheduling 和 cluster multicast。

### 5.4 新 API 的合理接入方向

作者新版的 GEMM compatibility adapter 仍以 legacy pipeline-wave 结果为基础，且文档把 H100/A100 支持范围限定为 non-clustered WMMA/WGMMA。当前 tuned H100 cluster2 kernel 不能靠该兼容入口完整表达。

更合理的 TileLang 接入目标是：

```text
KernelPlan semantic operations/dependencies
    -> TileSight new API KernelIR / periodic regions
    -> shortest feasible II / achievable bound
```

这里输出应明确命名为 achievable bound。若未来还要预测“这个已编译 kernel 实际会跑多久”，则需额外导入 lowering/binary 中的 physical schedule，并约束 TileSight 不再自由选择更短的执行顺序。这是另一种模式，不应与上界混为一谈。

## 6. 可复现命令骨架

CUTLASS 正式采集采用如下方式；`--cupti-capture-range` 不启用 event timing：

```bash
nsys profile \
  --trace=cuda \
  --cuda-event-trace=false \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --sample=none \
  --cpuctxsw=none \
  -o final_pingpong_cluster2_8192 \
  ./cutlass_hopper_gemm_pingpong_cluster2_range \
    --m=8192 --n=8192 --k=8192 \
    --iterations=10 \
    --raster=N --swizzle=2 \
    --cupti-capture-range

nsys stats \
  --report cuda_gpu_kern_sum \
  --format csv \
  final_pingpong_cluster2_8192.nsys-rep
```

这里使用的旧 whole-GEMM runner 已随 legacy bridge 删除。原始 CUPTI 产物保留作
历史证据；当前可复现的 TileLang 测量入口是
`experiments/drivers/tilelang_gemm_wave_cupti.py`，模型入口是
`experiments/reproducers/profile_official_gemm_new_api.py`。

# GEMM 纵向链路验证记录

本文记录第一条 TileLang → KernelPlan → TileSight GEMM 链路的可复现实测结果。它不是对 TileSight 模型精度的最终校准报告，而是确认 adapter 能完整提取模型输入、调用模型、编译同一个 PrimFunc，并把预测和实测放进同一个结果对象。

## 验证环境

验证日期：2026-08-24。

| 项目 | 版本或设备 |
| --- | --- |
| GPU | NVIDIA H200 NVL，compute capability 9.0 |
| NVIDIA driver | 610.43.02 |
| Python | 3.12.12 |
| TileLang | 0.1.12 |
| PyTorch | 2.9.1+cu128 |
| nvcc | CUDA 12.9.86 |
| TileSight | DeepStack `ae`，commit `d8ffb49ae62584d3812ad6944ea6a737e8e64052` |
| TileSight arch profile | `H200_SXM.set_to_microbench()` |

远端使用从既有 `tileops_dev` 离线克隆出的独立 Conda 环境 `tilesight_tilelang`。TileSight 缺失依赖先在本机下载 Linux CPython 3.12 wheel，再通过 SCP 中转并使用 `pip --no-index` 安装；服务器未执行 git clone 或在线 pip 安装。

## 运行命令

```bash
cd /data3/ang.gao/tilesight-for-tilelang

PATH=/home/ang.gao/anaconda3/envs/tilesight_tilelang/bin:$PATH \
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=2 \
PYTHONPATH=/data3/ang.gao/DeepStack_ae_source/src/tilesight \
/home/ang.gao/anaconda3/envs/tilesight_tilelang/bin/python \
  examples/profile_official_gemm.py \
  --tilesight-arch h200 \
  --target-arch sm_90a \
  --benchmark \
  --benchmark-backend cupti \
  --output artifacts/remote-h200-cupti.json
```

必须同时设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID`。该机器默认采用 CUDA 的性能排序，单独设置 `CUDA_VISIBLE_DEVICES=2` 时实际选中的是 A100，而不是 `nvidia-smi` 索引 2 对应的 H200。

## 结果

解析链路：

```text
official-style GEMM
→ get_tir
→ census
→ decode
→ KernelPlan
→ TileSight calculate_matmul_pipeline_wave
→ ProfileOutcome
→ TileLang compile + PyTorch correctness + CUPTI benchmark
```

关键结果：

| 字段 | 结果 |
| --- | --- |
| `ProfileOutcome.status` | `complete` |
| executable component coverage | 6/6 |
| global shape | 1024×1024×1024 |
| thread-block tile | 128×128×32 |
| pipeline stages | 3 |
| target | `sm_90a` |
| target-selected MMA family | `wgmma` |
| TileSight `wp_shape` | 32×128×32 |
| swizzle | `rasterization2DRow(panel=10)` |
| correctness | PyTorch `assert_close` pass |
| predicted latency | 6.870928878 µs |
| measured CUPTI kernel activity | 14.155410047 µs mean，0.020861722 µs stddev（5 次独立 trial） |
| CUDA event cross-check | 17.145726830 µs |
| relative error against CUPTI mean | -51.4608% |

`wp_shape=32×128×32` 是 TileLang warp partition policy 给出的逻辑每-warp 子块，不是 PTX WGMMA 指令的最小形状。代入 TileSight 后得到 4 个 active warps，并得到约 141 registers/thread；生成代码中的 consumer 线程持有 `float C_local[128]`，两者在资源语义上相符。

CUPTI 是本次模型误差计算的主计时口径。5 次独立结果为 `14.159182 / 14.159921 / 14.152380 / 14.185330 / 14.120238 µs`，极差占均值 0.4598%，说明这一口径在本次环境下稳定。TileLang 的 event 后端在每次迭代中先记录 start event，再调用 TVM-FFI wrapper；对于这个小 kernel，TMA descriptor 准备和 kernel enqueue 之间的 host 延迟可能表现为 GPU timeline 空洞并被 event 区间包含。CUPTI 汇总实际 CUDA kernel activity，并排除带 annotation 的 L2 cache flush，因此更接近 TileSight 所建模的设备 kernel 时间。本次 event 比 CUPTI 均值高约 21.12%，两者都保留，不能混作同一种指标。

同一 H200 上的尺寸扫描如下；五组 MAPE 为 45.77%：

| M | N | K | TileSight (µs) | CUPTI (µs) | 相对误差 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 1024 | 1024 | 6.871 | 14.127 | -51.36% |
| 1024 | 1024 | 4096 | 24.956 | 47.540 | -47.51% |
| 2048 | 2048 | 1024 | 14.960 | 27.540 | -45.68% |
| 2048 | 2048 | 2048 | 27.015 | 49.468 | -45.39% |
| 4096 | 4096 | 1024 | 59.740 | 97.825 | -38.93% |

## 验证中发现并修正的边界

1. 分析 target 和 JIT target 必须来自同一个用户参数。早期示例只把 `target_arch` 传给分析器，导致分析 `sm_90`、编译却自动落到 `sm_80`。
2. H200 WGMMA 需要 `sm_90a`。`sm_90` 可以选择 Hopper lowering，但 nvcc 会拒绝 `setmaxnreg` 指令。
3. decoder 不能只看 GEMM 节点上的显式 `isWgmma` flag。普通 `T.gemm` 会在 lowering 时根据 target 自动选择 WGMMA；adapter 现在通过 compatibility 层复用 TileLang 的目标相关选择逻辑。
4. 系统 `/usr/bin/nvcc` 是 CUDA 11.5，不支持 TileLang 0.1.12 使用的 C++20。验证命令必须把 Conda 环境中的 CUDA 12.9 nvcc 放在 PATH 首位。
5. 高层 TIR 的 `threadIdx.x=128` 是语义执行配置；Hopper lowering 会引入额外 producer warp group，最终生成代码的 launch bounds 为 256。当前 TileSight GEMM 模型通过 `mma_type` 和逻辑 warp shape消费所需资源信息；若未来模型需要物理 producer/consumer 拆分，应增加 lowering enrichment checkpoint，不能覆盖 semantic launch。

## H100 PCIe 对照实验

为了排除“H200 NVL 实测却使用 H200 SXM profile”这一混杂因素，又在 `192.168.80.105` 的 NVIDIA H100 PCIe 上建立了独立环境。源码、wheel 和本仓库改动均经过本机 SCP 中转；105 未执行在线 git、pip 或 conda 操作。该环境使用 TileLang 0.1.12、PyTorch 2.9.1+cu128、CUDA 12.9.86 和 DeepStack `ae` 中明确的 `H100_PCIE.set_to_microbench()` profile（114 SM，FP16 Tensor Core 标定吞吐 662.96 TFLOP/s）。

DeepStack 归档版本的 `H100_PCIE` profile 比当前 pipeline-wave 接口旧，缺少 `get_tensor_core_minimum_ptx()`，并因实现中的无条件断言而缺少一个实际不启用的 `ddr_wave_bytes` 字段。adapter compatibility 层只补齐 Hopper 指令最小形状查询和未启用的 DRAM-wave 字段；没有改动吞吐、带宽、频率或 utilization 参数。

所有 case 均使用同一个 `128×128×32`、3-stage、FP16 TileLang kernel，并用 CUPTI kernel activity 计时：

| M | N | K | TileSight (µs) | CUPTI (µs) | 相对误差 | TileSight `tiles_per_sm` | waves |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 1024 | 1024 | 7.298 | 14.675 | -50.27% | 3 | 0.187 |
| 1024 | 1024 | 4096 | 24.611 | 48.814 | -49.58% | 3 | 0.187 |
| 2048 | 2048 | 1024 | 24.908 | 39.207 | -36.47% | 3 | 0.749 |
| 2048 | 2048 | 2048 | 42.217 | 74.829 | -43.58% | 3 | 0.749 |
| 4096 | 4096 | 1024 | 74.434 | 118.965 | -37.43% | 3 | 2.994 |

这五组的 MAPE 为 43.47%。H100 上仍然系统性低估，量级与 H200 的五组扫描接近，因此不能再把主要误差归因于 H200 NVL/SXM profile 不匹配，也不是只在 1024³ 小 kernel 上出现的固定开销。

### NCU 对物理执行配置的确认

对 H100 的 1024³ case 使用 NCU `LaunchStats` 和 `Occupancy` 采集元数据。NCU 插桩下的 event latency 不参与性能比较；只使用以下静态/驻留结果：

| 项目 | semantic TIR / TileSight | lowering 后 CUDA / NCU |
| --- | --- | --- |
| block size | 128 个逻辑线程 | `(256,1,1)`，8 warps |
| warp groups | 1 个逻辑 consumer warpgroup | 1 producer + 1 consumer warpgroup |
| registers | TileSight 估算 `159 registers/thread` | NCU `240 registers/thread` |
| resident CTAs/SM | TileSight `tiles_per_sm=3` | NCU `Block Limit Registers=1` |
| active warps/SM | 由逻辑 4 warps 建模 | NCU 实测 7.13，接近单个 8-warp CTA |

生成的 CUDA 中 producer 线程执行 `warpgroup_reg_dealloc<24>()`，consumer 线程执行 `warpgroup_reg_alloc<240>()`。这里要特别注意，`__launch_bounds__(256, 1)` 的第二个参数表示编译器期望的**最少**驻留 block 数，不是“最多 1 CTA/SM”的直接证据；真正的 `1 CTA/SM` 由 NCU 的寄存器限制明确确认。

## 结果解释与后续工作

当前证据把问题定位到了 adapter 的信息边界，而不是某个架构名称或计时器：

- semantic TIR 足以稳定恢复 GEMM 的数学形状、tile、stage、数据流和目标相关 MMA family；
- Hopper lowering 新增的 producer warpgroup、物理 block size 和最终寄存器约束不会出现在这份 semantic plan 中；
- TileSight 当前 GEMM 入口根据逻辑 warp tile 自行估算寄存器与 occupancy，无法由用户参数传入上述物理事实，因此得到了与 NCU 不符的 `tiles_per_sm=3`；
- H100 中小尺寸和跨多 wave 的 case 均明显低估，说明只把单个结果乘经验系数既不能解释机制，也无法保证迁移。

下一步应增加一个不覆盖 `KernelPlan.launch` 的 `PhysicalExecutionPlan` enrichment：从 lowering 后 CUDA/cubin 元数据提取物理 block、producer/consumer warpgroup、动态 shared memory、register metadata 和 occupancy 限制。然后需要做两个独立验证：第一，给 TileSight 增加显式资源/occupancy 输入能否消除 wave 估计错误；第二，在正确 occupancy 下，单个 consumer warpgroup 的 WGMMA pipeline time 是否仍被整机标定吞吐系统性低估。NCU 只用于验证和建立可迁移规则，不能把目标 kernel 的实测 utilization 回填成预测输入。

# TileSight GEMM 输入契约与推断偏差

本文只讨论一个问题：我们已经向 TileSight GEMM 模型提供了它公开接口声明需要的全部参数，但模型对编译后 kernel 的资源分配和运行时间推断仍然出现了系统性偏差。本文不预设修正方案。

## 1. 当前结论

对本文的官方风格 TileLang GEMM：

1. `calculate_matmul_pipeline_wave(...)` 声明需要的参数均已提供，模型正常返回完整结果，不存在缺少必填输入或调用失败；
2. TileSight 根据这些高层参数自行推导 `warps_per_block`、register/SMEM footprint、occupancy、pipeline time 和 wave time；
3. 其中动态 SMEM 推断与 NCU 一致，但物理 warp 数、register metadata 和 occupancy 与编译后 kernel 不一致；
4. 更关键的是，在 occupancy 不影响该小网格执行方式的情况下，TileSight 对每个新增 K tile 的 steady-state 延迟仍低估约 1.97 倍；
5. 因此当前误差不能只归结为 launch 固定开销或 occupancy。TileSight 的单 CTA pipeline 推断与该实际 kernel 之间仍有未解释的差距。

准确的表述不是“TileSight 不适用于 TileLang”，而是：**TileSight 当前的 GEMM 输入参数不能唯一确定一个编译后 kernel 的实际物理执行资源和 pipeline 行为；在本测例对应的实现上，TileSight 的内部推断与实测不一致。**

## 2. TileSight 声明需要的 GEMM 输入

当前入口为：

```python
calculate_matmul_pipeline_wave(
    op_shape,
    tb_shape,
    wp_shape,
    stage_num,
    arch,
    mem_levels,
    row_panel=1,
    batch=1,
    mma_type="wmma",
    column_panel=None,
    raster_axis="legacy",
)
```

参数可以分成四组：

| 类别 | 参数 | 含义 |
| --- | --- | --- |
| 数学问题 | `op_shape`、`batch` | 全局 GEMM 形状和批次数 |
| 逻辑调度 | `tb_shape`、`wp_shape`、`stage_num` | thread-block tile、逻辑 warp tile 和软件流水级数 |
| 数据路径 | `mem_levels` | operand/output 的 memory-level 路径和元素字节数 |
| 架构与遍历 | `arch`、`mma_type`、`row_panel`、`column_panel`、`raster_axis` | 硬件标定、MMA family 和 tile traversal/swizzle |

接口中没有以下必填参数：

- lowering 后的物理 CTA 线程数；
- producer/consumer warpgroup 数量和角色；
- 编译器最终分配的寄存器；
- 编译后二进制的 static/dynamic shared memory；
- resident CTA 数或 occupancy。

这不是调用遗漏。按照当前设计，这些量由 TileSight 内部从上述高层输入估算。

## 3. TileSight 内部如何推断执行资源

当前 GEMM 路径大致为：

```text
op/tb/wp shapes + stage + mem_levels
                │
                ├─→ memory traffic / compute FLOPs
                ├─→ smem_footprint
                ├─→ reg_footprint
                └─→ warps_per_block
                           │
                           ▼
                    compute_occupancy
                           │
                           ▼
                     tiles_per_sm
                           │
                           ▼
               pipeline latency + wave latency
```

其中逻辑 warp 数使用：

```python
warps_per_block = int((tb_m / wp_m) * (tb_n / wp_n))
```

这个公式能从计算 tile 推出 consumer 的逻辑计算划分，但不能表达编译器额外生成的 producer warpgroup。寄存器分配还取决于具体指令选择、值的 live range、流水变换、epilogue 和编译器版本；这些信息也没有被当前参数表唯一确定。

因此，下列实现可能拥有相同的 TileSight 参数，却产生不同的物理执行：

```text
相同 op_shape/tb_shape/wp_shape/stage_num
    ├─ synchronous load
    ├─ cp.async pipeline
    ├─ TMA without warp specialization
    ├─ TMA producer/consumer warp specialization
    └─ 不同 layout、epilogue 或 register live range
```

## 4. GEMM 测例与实际输入

测例配置：

```text
dtype              FP16 input/output，FP32 accumulation
global shape       M=N=K=1024
CTA tile           128×128×32
software pipeline  3 stages
logical threads    128
grid               8×8=64 CTAs
target             sm_90a / WGMMA
swizzle            rasterization2DRow(panel=10)
GPU                 H100 PCIe，114 SM
calibration         H100_PCIE.set_to_microbench()
```

送入 TileSight 的完整模型输入为：

```json
{
  "op_shape": [1024, 1024, 1024],
  "tb_shape": [128, 128, 32],
  "wp_shape": [32, 128, 32],
  "stage_num": 3,
  "arch": "H100_PCIE:microbench",
  "mem_levels": {
    "in1": [1, 1, 1, 2.0],
    "in2": [1, 1, 1, 2.0],
    "out1": [1, 1, 1, 2.0]
  },
  "row_panel": 10,
  "column_panel": null,
  "raster_axis": "legacy",
  "batch": 1,
  "mma_type": "wgmma"
}
```

这些值覆盖了当前函数签名声明的全部必需及相关可选信息。TileSight 调用正常完成并返回完整的 `PipelineResult`，不存在缺少必填参数或不支持的输入。

## 5. TileSight 推断与编译后事实

### 5.1 资源分配

| 项目 | TileSight 推断 | CUDA/NCU 事实 | 判断 |
| --- | ---: | ---: | --- |
| CTA threads | 由 4 个逻辑 warps 建模 | 256 threads，8 warps | 不一致 |
| warp structure | 4 个 consumer logical warps | 1 producer warpgroup + 1 consumer warpgroup | 输入未表达 |
| `reg_footprint` | 159 | NCU `Registers Per Thread=240` | 不一致；TileSight 源码对该字段单位的注释也存在歧义 |
| dynamic SMEM | 49,152 bytes | 49,152 bytes | 一致 |
| static SMEM | 未单列 | 1,024 bytes | 当前输入/结果未表达 |
| `tiles_per_sm` | 3 | `Block Limit Registers=1` | 不一致 |
| active warps/SM | 按逻辑 warps 推导 | NCU 7.13，接近一个 8-warp CTA | 不一致 |

生成的 CUDA 明确包含：

```text
producer threads 0–127:   warpgroup_reg_dealloc<24>()
consumer threads 128–255: warpgroup_reg_alloc<240>()
```

`__launch_bounds__(256, 1)` 的第二个参数表示期望的最少 resident block 数，不能用它证明“最多 1 CTA/SM”。这里的 1 CTA/SM 由 NCU 的 `Block Limit Registers=1` 直接确认。

### 5.2 延迟结果

1024³ case：

| 指标 | 数值 |
| --- | ---: |
| TileSight total latency | 7.298 µs |
| CUPTI kernel activity | 14.675 µs |
| 相对误差 | -50.27% |
| TileSight compute time/K iteration | 180.309 ns |
| TileSight memory time/K iteration | 180.282 ns |
| TileSight steady time/K iteration | 180.309 ns |

在相同的 `M=N=1024`、相同 tile/grid/stage 下，只把 K 从 1024 增大到 4096：

| K | TileSight | CUPTI | 相对误差 |
| ---: | ---: | ---: | ---: |
| 1024 | 7.298 µs | 14.675 µs | -50.27% |
| 4096 | 24.611 µs | 48.814 µs | -49.58% |

K 增加了 3072，对应额外 96 个 `tile_k=32` 的迭代。两点差分得到：

```text
TileSight 增量 = (24.611 - 7.298) / 96 = 180.35 ns / K tile
CUPTI 增量     = (48.814 - 14.675) / 96 = 355.61 ns / K tile
比例           = 1.972×
```

这项差分消除了两组中大部分共同的固定开销。TileSight 预测的增量与其 `steady_time_per_iter=180.309 ns` 一致，而实测增量约为 355.61 ns。因此主要差距随 K-loop 迭代数增长，不能用一次性的 kernel launch 或 TMA descriptor 固定开销解释。

## 6. 为什么 occupancy 不是这个小 case 的完整解释

该 case 只有 64 个 CTA，而 H100 PCIe 有 114 个 SM：

```text
total_tiles = 64 < sm_count = 114
```

TileSight 源码对此分支会用 `actual_tiles_per_sm=1` 重算报告中的 per-tile pipeline latency。也就是说，尽管总体结果仍报告模型估计的 `tiles_per_sm=3`，这个小网格在 latency 路径中已经按每个 active SM 一个 tile 处理。

因此：

- `tiles_per_sm=3` 与 NCU 不符，这是已经确认的资源推断错误；
- 但把它改成 1 不能消除 1024³ 的约 50% 延迟差距；
- 多-wave 大网格可能同时受到 occupancy/wave 推断影响，需要单独分析；
- 1024² 的 K-sweep 已经指向单 CTA steady-state pipeline time 的低估。

## 7. 已证明与尚未证明的事项

### 已证明

1. TileSight 声明的 GEMM 输入已经完整提供；
2. 模型可以正常执行并返回 `complete`，问题不是缺少必填字段；
3. 当前参数表不能唯一表达编译器生成的 producer/consumer warp specialization；
4. TileSight 的物理 warp、register/occupancy 推断与 NCU 不一致，动态 SMEM 推断一致；
5. 对固定 M/N/grid 的 K-sweep，TileSight steady-state 增量约为实测的一半；
6. 对 64-CTA 小网格，occupancy 不一致不是约 2 倍误差的充分解释。

### 尚未证明

1. producer/TMA/barrier 与 WGMMA 的实际 overlap 分别贡献多少误差；
2. register/occupancy 错误在多-wave case 中各自贡献多少误差；
3. 哪些 schedule/dependency 信息足以约束具体实现的 II；
4. 新 API 的 shortest-feasible-II 上界与 TileLang 编译器实际选择的流水顺序应如何并存。

不能把目标 kernel 的 NCU utilization 或实测延迟直接回填为输入，否则会形成循环论证。后续实验应逐项改变 K、grid、stage、warp-specialization 和 tile，在保持其他变量不变的条件下识别每个内部假设的误差。

## 8. CUTLASS 大测例带来的更新

后续实验使用 4096³ 和 8192³ GEMM，并完全采用 CUPTI activity 计时。详细配置和原始统计见 [TileLang / CUTLASS GEMM 对照实验](cutlass-tilelang-gemm-control-cn.md)。新证据修正了两个早期猜测：

1. TileLang 与 CUTLASS auto K64 的实际延迟只差 +2.9% / -8.9%，所以约 46%–48% 的 TileSight 低估不是“TileLang 实现慢一倍”；
2. 单 consumer warpgroup 本身也不是充分原因。严格 K32、3-stage、单 consumer 的 CUTLASS 比 TileLang 更慢，而 ping-pong/cluster2 CUTLASS 通过改变整个 schedule 才接近上界。

在高度调优的 CUTLASS 上，4096³ 的 compute-side prediction 与 CUPTI 相差 4.3%。但 8192³ 使用实际 `AlongN/swizzle=2` 参数时，当前 cache model 预测 4.809 ms，CUPTI 只有 1.902 ms；kernel 同时使用 persistent physical grid、2x1x1 cluster 和 TMA multicast，而公开 WGMMA GEMM 入口没有这些字段。

因此更准确的结论是：当前 TileSight GEMM 是从不完备的 schedule 描述推导 achievable bound，而不是重放任意已编译 kernel。物理资源 enrichment 可以揭示内部假设，但要预测实例，还需要 dependency、软件流水顺序、scheduler 和 cluster 数据。

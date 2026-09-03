# Stage C：编译资源与 CTA 驻留数接入证据

> 日期：2026-09-04  
> 设备：锁频 NVIDIA H200，SM 1500 MHz，显存 3201 MHz  
> TileOps revision：`95ba6cae78856ec2f610535fde3d44df198d39e8`  
> 状态：Stage C 功能门禁通过；Grouped GEMM 的剩余时间误差不属于本阶段闭环范围。

## 1. 本阶段解决的问题

原来的完整 kernel 请求没有消费编译函数的寄存器、shared memory 和 block 大小，因而数值路径统一按
`1 CTA/SM` 运行。Stage C 把以下链路接通：

```text
TileLang 编译产物
  → cuobjdump 的单函数资源信息
  → generated CUDA/host wrapper 的 grid、block、dynamic shared memory
  → H200 线程、warp、寄存器、shared memory 与 block 上限
  → 每个 SM 最多可驻留 CTA 数
  → TileSight 完整 kernel 请求
```

这个数字表示编译资源允许的最大驻留数，不表示运行时一定达到的利用率，也不表示 CTA 内的指令能够完全并行。

## 2. 事实来源和处理规则

- `cuobjdump --dump-resource-usage` 提供目标函数的寄存器数和真正的静态 shared memory；
- TileLang host wrapper 提供 grid、block 和显式 dynamic shared memory；
- 对省略零 dynamic-SMEM 参数的 host ABI，用 semantic grid 消除二维/三维 launch 的歧义；只有生成的
  CUDA 中不存在 `extern __shared__` 时，才允许把缺省 dynamic shared memory 证明为 0；
- warp specialization 的分组寄存器策略完整时，按各 warp 的寄存器分配粒度分别计数；否则使用
  `cuobjdump` 的每线程寄存器数；
- 静态和动态 shared memory 分开保存，再按 H200 的分配粒度计算容量上限；
- runtime occupancy query 如果由调用者提供，优先于资源估算；资源证据不足时继续保留 `auto`，不输出伪精确点值；
- 编译缓存格式升到 `0.2`，避免旧缓存中把动态 shared memory 同时当作静态和动态内存。

## 3. H200 实际门禁

### 3.1 简单 pointwise

TileOps 测例：`tileops.kernels.elementwise.AddFwdKernel`

| 项目 | 值 |
|---|---:|
| 输入形状 | 两个 `[4096]` FP16 张量 |
| 配置 | `threads=256, num_per_thread=8, strategy=register_copy` |
| grid / block | `(2,1,1)` / `(256,1,1)` |
| 寄存器 | 22 registers/thread |
| 静态 / 动态 shared memory | 0 / 0 bytes |
| 资源上限 residency | 8 CTA/SM |
| 该小 grid 的有效 residency | 1 CTA/SM |

正式 TileOps 数值扫描入口完整运行，输出 `resident_ctas_per_sm=8`，不再无条件使用 1。有效值仍为 1，
是因为整个 grid 只有两个 CTA，而 H200 有 132 个 SM。

原始产物：

- `/home/ang.gao/tilesight-model-cupti-run-255a143/stagec-env-pointwise-v2.json`
- `/home/ang.gao/tilesight-model-cupti-run-255a143/stagec-pointwise-add-v2.json`

### 3.2 高寄存器、高 shared-memory GEMM

公开 GEMM 测例参数：

```text
M=128, N=16896, K=8192
block_M=128, block_N=128, block_K=32
threads=128, num_stages=3
```

实际编译事实为：

| 项目 | 值 |
|---|---:|
| 编译函数 | `kernel_kernel` |
| `cuobjdump` 寄存器 | 240 registers/thread |
| 静态 shared memory | 2048 bytes |
| 动态 shared memory | 49152 bytes |
| 资源上限 residency | 1 CTA/SM |

完整 kernel 请求得到 `resident_ctas_per_sm=1`，证明高资源 GEMM 不会被错误放宽。

### 3.3 GQA 和 Grouped GEMM 回归

| 测例 | 编译资源上限 | 当前模型时间 | CUPTI 参考 | 结论 |
|---|---:|---:|---:|---|
| GQA dense prefill | 4 CTA/SM；该 grid 有效值为 1 | 16.943 µs | 18.352 µs（Stage 0 exact-symbol） | 误差 -7.7%，保持在 25% 内 |
| Grouped GEMM | 3 CTA/SM | 3.074 ms | 1.441 ms（探索性） | 仍高估约 113%，留给后续 cost/地址分析 |

Grouped GEMM 的驻留数从 1 改为 3 后，TileSight 的 `resource_bound` 会让三个 resident CTA 共享同一资源容量；
对当前以访存资源为上界的图，这不会把时间简单除以 3。因此该剩余误差不能再归因于“驻留数仍写死为 1”。

## 4. 测试结果

- 编译器、physical overlay、请求组装和 cache projection：`90 passed, 12 subtests passed`；
- CLI 在 ASCII 工作路径下：`25 passed, 6 subtests passed`；
- 正式 pointwise TileOps 数值入口：`1 passed`；
- ASCII 工作路径下全套测试：`769 passed, 78 skipped, 283 subtests passed`；
- H200 上对应的编译器、physical overlay 与请求组装测试：`90 passed, 12 subtests passed`。

## 5. 尚未在本阶段解决的事情

- 没有把资源上限当作运行时实际 occupancy；
- 没有根据 occupancy 修补任一 kernel 的 cost；
- 没有加入 kernel 名称或算子类别特例；
- Grouped GEMM 的约 113% 剩余误差继续进入 Stage D/E/F 的统一分析；
- 最终验收仍以完整 CUPTI 全仓比较和冻结的 25% 门槛为准。

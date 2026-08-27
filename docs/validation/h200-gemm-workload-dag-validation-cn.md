# H200 GEMM workload calibration 与 DAG 验证

> 状态：GEMM vertical slice 已闭环，2026-08-25
> 范围：TileLang 官方 GEMM、TileSight new API、锁频 H200、CUPTI activity timestamp

## 1. 结论

当前链路已经跑通：

```text
TileLang semantic TIR
  -> primitive/schedule graph
  -> generated-CUDA physical facts
  -> workload calibration lookup
  -> TileSight new API finite + periodic scheduling
  -> kernel-body latency
```

最终模型与完整 GEMM CUPTI K-sweep 的对比表明：

- 实测稳态斜率为 `387.409 ns/K-tile`；模型为 `381.954 ns/K-tile`，低估 `1.41%`。
- 实测固定项为 `6.004 us`；模型为 `1.439 us`，还缺 `4.565 us`。
- `K=8192` 时模型低估 `5.52%`；`K=1024` 时绝对误差仍约 `4.49 us`，相对误差为 `24.72%`。

因此，GEMM 的稳态 DAG 已经基本闭环。剩余误差是有限 kernel 的固定边界成本，不是 tensor throughput、TMA steady II 或 occupancy 的数量级错误。

## 2. 实验协议

实验运行于 `183.166.183.33` 的 GPU2：

- NVIDIA H200，132 SM；
- SM clock 固定为 1500 MHz，memory clock 为 3201 MHz；
- TileLang v0.1.12；
- TileSight 作者仓库 commit `48e4158459bee5df830ae4ab7dda541edaa3dc4d`；
- 每个正式 sweep 点捕获 20 次；
- 所有 kernel duration 均来自 Nsight Systems 的 CUPTI activity timestamp；
- 不创建或读取 CUDA event；
- 每次 warmup/capture launch 使用不同的输入 slab，地址不复用，也不插入 L2 flush kernel。

该条目保留实验当时实际使用的 commit。后续迁移审计确认其 `tilesight/` source tree 与正式仓库
`tile-ai/TileSight@c8be8db3e0230cb739effeae01fc65a5fd981561` 逐文件一致；这不改变原始 provenance。

完整 GEMM 为一个 H200 wave：

```text
CTA tile       = 128 x 128 x 32
semantic block = 128 threads
physical block = 256 threads
pipeline stage = 3
grid           = 132 CTAs
producer       = 128 threads, setmaxnreg 24
consumer       = 128 threads, setmaxnreg 240
residency      = 1 CTA/SM, register-limited
```

physical block、warp specialization 和非均匀寄存器分配来自 generated CUDA，不从高层 TIR 猜测。

## 3. DAG 粒度

TileSight new API 是 phase/DAG 调度器，不是 PTX 指令模拟器。本适配器采用可调度宏操作作为节点：

```text
periodic K-tile:
  load_A --\
            -> mma -> accumulator carry
  load_B --/
```

一轮 `T.gemm(128,128,32)` 是一个 `mma` phase。编译后它包含 4 条 shared/shared `m64n128k16` WGMMA、一次 commit 和 `wait_group 0`。这些指令事实是 calibration key，不会展开成四个 DAG 节点。

只有当 commit/wait 之间能插入其他 phase、内部 offset 会改变 overlap，或不同指令使用不同资源顺序时，才需要继续细分 phase。

## 4. 独立 calibration

### 4.1 Tensor resource capacity

使用 H200 上的 cuBLAS FP16 `8192 x 8192 x 8192` GEMM 定标持续 tensor capacity：

```text
average duration = 1477.185 us
capacity         = 744.329 TFLOP/s
```

对于一个 `128 x 128 x 32` K-tile，这对应 TileSight tensor resource service time：

```text
tensor service = 185.955 ns/K-tile
```

### 4.2 TMA + shared-memory steady service

TMA benchmark 保留真实 warp-specialized producer、三 stage barrier、两个 8192-byte TMA request，以及一个读取完整 staged tile 的 consumer proxy。

六点 K-sweep 拟合结果为：

```text
steady service = 381.954 ns/K-tile
intercept      =   3.830 us
R^2            =   0.999967
```

模型只消费 steady slope。截距包含 benchmark 自己的 clear、边界和 epilogue，不会静默变成 periodic phase cost。

### 4.3 WGMMA dependency latency

独立 WGMMA benchmark 在 shared memory 中固定一份 A/B tile，每个宏迭代执行与目标 TileLang kernel 相同的：

```text
4 x wgmma.m64n128k16.f16.f16.f32, shared/shared
commit_group
wait_group 0
accumulator carry to next iteration
```

对 8、16、32、64、128、256 个宏迭代做 CUPTI sweep：

```text
dependent latency = 206.592 ns/K-tile
intercept         =   4.436 us
R^2               =   0.9999996
```

这里的 slope 绑定 `Timing.latency`；独立 GEMM capacity 继续绑定 `ResourceTiming.service_time=185.955 ns`。这修正了 TileSight general GEMM 原先令二者相等的假设。

profile 应用前会核对 generated CUDA 的 operand mode、instruction shape、wait group，结合 semantic tile 计算每轮动态指令数，并核对 consumer warpgroup、CTA 数和 residency。不匹配时拒绝使用。

## 5. 完整 GEMM 对比

| K | K tiles | CUPTI average | Model body | 绝对差 | 相对误差 |
|---:|---:|---:|---:|---:|---:|
| 1024 | 32 | 18.147 us | 13.661 us | -4.486 us | 24.72% |
| 2048 | 64 | 30.856 us | 25.884 us | -4.972 us | 16.11% |
| 4096 | 128 | 55.949 us | 50.329 us | -5.620 us | 10.04% |
| 8192 | 256 | 105.019 us | 99.219 us | -5.800 us | 5.52% |

平均值的 affine fit 为：

```text
CUPTI: intercept = 6.003748 us, slope = 387.409185 ns/tile, R^2 = 0.999950
Model: intercept = 1.438921 us, slope = 381.954162 ns/tile, R^2 = 1.000000
```

TileSight 当前给出的有限边界分解为：

```text
pre-loop                       43.717 ns
first MMA start from empty    381.954 ns
WGMMA dependent drain         206.592 ns
post-loop                    1188.612 ns
```

这套 capacity fallback 低估了真实 clear、pipeline establishment、fragment/shared conversion 和 epilogue 的组合固定成本。

## 6. 为什么不注入 4.436 us 截距

WGMMA benchmark 的 `4.436 us` 截距与 GEMM 缺失固定项数量级一致，但它还包含该 benchmark 自己的同步 global-to-shared copy、accumulator clear 和输出 epilogue。目标 GEMM 已在 DAG 中表示 first TMA、clear 和 post-loop。

因此，直接把 `4.436 us` 加到结果上会形成不可审计的重复计算。当前实现只接入可清晰归属的两个 slope：

- TMA/SMEM workload steady service；
- WGMMA dependent latency，同时保留独立 tensor service。

边界截距作为 diagnostic 保存，等待后续采用 matched-pair workload 将 clear、pipeline establishment、drain 和 epilogue 分别隔离。它不是本轮完整 GEMM 的拟合参数。

## 7. 当前 gate 与下一步

GEMM vertical slice 的通过标准是：

- semantic、schedule、physical 三层事实均可审计；
- calibration profile 有完整 key 和 provenance；
- 稳态 slope 误差小于 2%；
- 完整长 K GEMM 误差进入约 5%；
- 所有剩余误差都显式记录，不靠目标 kernel latency 回填。

这些条件已经满足。下一阶段可以用 elementwise/reduction kernel 检查 graph 和 oracle 路由的泛化性；如果项目要求准确预测几十微秒的小 GEMM，再单独启动 boundary matched-pair calibration。

## 8. 可复现产物

- TMA profile：[`tma-stream-profile.json`](../../artifacts/h200-gemm-goal-20260825/tma-stream-profile.json)
- WGMMA profile：[`wgmma-chain-profile.json`](../../artifacts/h200-gemm-goal-20260825/wgmma-chain-profile.json)
- K=1024/2048/4096/8192 的最终模型报告：同目录下的 `model_grid132_k*.json`；
- 最终对比：[`comparison-final.json`](../../artifacts/h200-gemm-goal-20260825/comparison-final.json)

原始 WGMMA/GEMM CUPTI sweep、`.nsys-rep`、SQLite、生成 CUDA 和 GPU 状态快照体积较大，
保留在实验机与本地工作区，不纳入 Git；仓库只提交重算模型所需 profile 和可复核汇总。
- CUPTI harness：[`run_tilelang_gemm_k_sweep.sh`](../../experiments/harnesses/run_tilelang_gemm_k_sweep.sh)
- TMA harness：[`run_tma_stream_sweep.sh`](../../experiments/harnesses/run_tma_stream_sweep.sh)
- WGMMA harness：[`run_wgmma_chain_sweep.sh`](../../experiments/harnesses/run_wgmma_chain_sweep.sh)

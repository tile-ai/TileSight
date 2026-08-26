# H200 TileOps Prefill：双 Consumer-Warpgroup DAG 验证

## 1. 验证范围

本轮验证对象是 TileOps 的 H200 square-causal prefill 路径：

```text
tileops.kernels.attention.gqa_fwd_ws.GQAFwdWsPersistentCausalKernel
```

目标不是用完整 kernel 时间拟合一个 utilization，而是：

1. 用锁频 H200 和 CUPTI 分别定标 QK、PV、online softmax；
2. 将 lowering 后的真实双 consumer-warpgroup source order、依赖和资源顺序建入
   TileSight new API DAG；
3. 将 DAG 的 periodic II 与 persistent-grid work count 组合；
4. 与 `S=2048/4096/8192` 的 CUPTI kernel-body 时间比较。

GPU SM 时钟固定为 1500 MHz。所有正式时间来自 Nsight Systems/CUPTI CUDA kernel
activity，不使用 CUDA event，也不把固定 launch 时间计入 kernel body。

## 2. 物理执行事实

生成 CUDA 与 TileOps source audit 得到：

```text
132 persistent CTAs
384 threads/CTA
1 CTA/SM

threads   0--127: producer WG,  24 registers/thread
threads 128--255: consumer WG0, 240 registers/thread
threads 256--383: consumer WG1, 240 registers/thread
```

每个 consumer WG 处理 64 行：

```text
QK: 64x128x128, SS WGMMA, 8 x m64n128k16
PV: 64x128x128, RS WGMMA, 8 x m64n128k16
```

一个 source-code KV-loop window 的核心顺序为：

```text
WG0: QK(i) -> PV(i-1) -> wait(QK) -> softmax(i)
                  -> wait(PV) -> rescale O -> cast P
WG1: 同样的序列
```

named barrier 1/2 固定 tensor issue 的 ping-pong 顺序：

```text
WG0.QK -> WG0.PV(previous) -> WG1.QK -> WG1.PV(previous)
```

## 3. 锁频 H200 Primitive 定标

| Primitive | 含义 | CUPTI 结果 |
| --- | --- | ---: |
| QK SS dependency latency | 一个 WG，8 条 WGMMA，`wait_group=0` | 380.499 ns |
| PV RS dependency latency | 一个 WG，8 条 WGMMA，`wait_group=0` | 374.738 ns |
| WGMMA tensor service | 8 条 `m64n128k16` bundle | 371.910 ns |
| online-softmax dependency latency | 一个 WG，64x128 FP32 accumulator layout | 515.318 ns |
| dual-WG softmax advance | 两个 consumer WG 同时各推进一次 | 888.622 ns |
| softmax shared service | dual-WG advance / 2 | 444.311 ns/op |
| TMA 32 KiB tile service | 从已有锁频 streaming curve 线性换算 | 708.860 ns/load |

单 WG softmax sweep 的拟合 `R²=0.999999781`；双 WG sweep 的拟合
`R²=0.999976268`。双 WG advance 是单 WG latency 的 1.724 倍，证明两个 consumer
的 CUDA/SFU/reduction 工作不能视为完全独立并行。

QK、PV 和普通 GEMM 共用同一个 `m64n128k16` primitive/service 表；QK 与 PV 的
dependency latency 因 SS/RS operand mode 分开保存。

## 4. TileSight New API DAG

DAG 以一个覆盖两个 64-row consumer 的 source-code KV-loop window 为周期单位，包含：

```text
producer:
  load_K, load_V_previous

consumer_wg0 / consumer_wg1:
  qk_ss, pv_previous_rs, online_softmax, rescale_o, probability_cast
```

资源映射为：

```text
load_K/load_V       -> tma
QK/PV               -> tensor
softmax/rescale/cast -> consumer_compute
```

`consumer_compute` 是本轮由真实双 WG softmax benchmark 定标出的组合资源。它避免把
CUDA core、SFU 和 warpgroup reduction 错当成三个可以独立完全重叠的资源。

数据、wait、loop carry 和 pipeline-buffer credit 均作为 DAG edge；tensor resource
order 使用 generated CUDA 中的 named-barrier 顺序固定。consumer-compute 的跨 WG
仲裁没有静态事实可以唯一确定，因此让 TileSight 穷举合法 order。

TileSight new API 完整搜索 720 个 order，其中 700 个不可行，得到：

| 指标 | II |
| --- | ---: |
| resource lower bound | 1.487643 us |
| recurrence/credit lower bound | 0.921533 us |
| best legal order | 1.487643 us |
| worst legal order | 2.206388 us |

best order 仍落在 tensor resource lower bound。它是 TileSight 模型约束内的乐观合法
顺序，不等价于已经证明该吞吐在真实 GPU 上可达。

## 5. Persistent Grid 与 CUPTI 对比

第一版 grid composer 保留 TileSight 已有的 persistent work assignment、prologue 和
epilogue，只用 new API DAG 的 II 替换旧 periodic II：

```text
T_body = T_prologue
       + (critical_kv_iterations - critical_tiles) * II
       + T_epilogue
```

| S | CUPTI body | best bound | best 误差 | worst bound | worst 误差 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 85.371 us | 66.297 us | -22.34% | 87.859 us | +2.91% |
| 4096 | 290.975 us | 223.339 us | -23.24% | 310.307 us | +6.64% |
| 8192 | 1081.329 us | 812.637 us | -24.85% | 1163.386 us | +7.59% |

三个 CUPTI 点均落在同一静态 DAG order envelope 内。使用保留 boundary 反推的稳态 II
随序列长度收敛为：

```text
S=2048: 2.123468 us
S=4096: 2.046613 us
S=8192: 2.038238 us
```

大序列实际执行位于 best/worst II 区间约 76.6% 的位置。

## 6. 结论与剩余缺口

本轮已经证明：

1. QK/PV/softmax 的实测 primitive timing 可以直接进入 TileSight new API；
2. 真实双 consumer-WG 图、wait、carry、TMA credit 与 named-barrier tensor order 可以由
   new API 表达和求解；
3. 不使用完整 attention kernel 拟合，DAG 的合法 order envelope 已覆盖三组 CUPTI body；
4. TileSight 的 best II 是 model-feasible optimistic bound，不能直接当作这个
   TileLang 实现的实际单点预测，也不能在没有独立证据时标成 physically achievable。

当前不能从已有静态输入唯一得到实际区间位置。要输出可靠的实际单点，还缺下面二者之一：

- lowering/binary 能证明的 consumer-compute 实际仲裁 order；或
- 一个同时约束 tensor 与 CUDA/SFU 的、可迁移的 warp-issue/shared-scheduler resource
  calibration。

此外，当前 `rescale_o` 仍使用解析 fallback，`probability_cast` 只保留结构并使用可忽略
占位时间；它们应在下一批 primitive calibration 中补齐。grid boundary 仍来自 TileSight
已有 composer，也需要在通用 finite-region composer 完成后替换。

本阶段把“best order 对应的 1.487643 us 是否物理可达”记录为 open question。现有
source/barrier 审计证明 best witness 的拓扑与程序结构兼容，但没有证明 warp-issue 和
consumer-compute 可以以该速率并发。回答它需要修改 kernel、固定候选 order 并做 CUPTI
受控 replay；这属于性能模型研究，不阻塞 TileLang adapter 的结构接入。adapter v1 默认
报告 best/worst envelope、witness 和缺失事实，不默认报告区间中点。

## 7. 可复核产物

核心脚本：

```text
experiments/drivers/tilelang_online_softmax_chain_cupti.py
experiments/drivers/tilelang_dual_wg_softmax_chain_cupti.py
experiments/analyzers/model_tileops_h200_prefill_dual_wg_dag.py
experiments/analyzers/compose_tileops_prefill_dag_grid.py
```

结果：

```text
artifacts/attention-primitive-calibration/qk-ss-profile.json
artifacts/attention-primitive-calibration/pv-rs-profile.json
artifacts/attention-primitive-calibration/softmax-chain-wgmma-layout-profile.json
artifacts/attention-primitive-calibration/dual-wg-softmax-chain-profile.json
artifacts/attention-primitive-calibration/dual-wg-mainloop-dag.json
artifacts/attention-primitive-calibration/end-to-end-comparison.json
```

早期缺少 WGMMA accumulator layout 的 softmax 数据已经删除；该数据生成了错误的
128-element/thread fragment，不得再用于模型或文档。

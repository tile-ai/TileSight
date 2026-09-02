# H200 Elementwise global-to-fragment 定标与接入验证

> 日期：2026-09-01  
> 设备：183 服务器 GPU1，NVIDIA H200，SM 1500 MHz、HBM 3201 MHz  
> 计时：Nsight Systems 的 CUPTI activity 时间戳；没有创建 CUDA event

## 1. 范围与问题

W0/W1 后，TileOps 全仓扫描中有 36 个 elementwise kernel 的 readiness 已完整，
但数值模型都缺少同一个 calibration selector：

```text
component     tilelang.transfer.copy.v1
source_scope  global
target_scope  fragment
engine        copy
```

这一路径不是 TMA。TileLang 生成的 CUDA 使用每线程向量化 `float4` global load
把数据读入寄存器 fragment；TMA 对应的是 global 到 shared/dynamic-shared 的异步
搬运。两者可以得到相近的 HBM 容量上界，但不能共享同一个 engine 或 selector
身份。

本轮只补 cost/calibration 链，没有改动 semantic、Work、topology 或 kernel family
路由，也没有按 kernel 名添加规则。bool/int、未定标 SFU 和 operation-mix 的既有
有效性拒绝继续保留。

## 2. Microbenchmark

每个 CTA 使用 128 threads，读取 `64 x 128 x float32 = 32768 bytes`。grid 为
132 CTAs，对齐 H200 的 132 个物理 SM。串行循环次数依次为 4、8、16、32、64、
128：

```text
每轮：
  T.copy(disjoint global tile, fragment)
  accumulator += fragment
循环外：
  clear accumulator
  store accumulator
```

每轮使用不重叠 global 地址，每次被捕获 launch 又使用独立输入 slab，因此拟合
斜率不包含地址复用。寄存器加法只用于阻止 dead-code elimination；其 64 个
lane-operation 的成本来自已 digest-bound 的 pointwise arithmetic calibration，
并从 CUPTI 原始斜率中扣除。clear、最终 store 和 launch 边界进入截距，不进入
transfer slope。

生成 CUDA 已人工核验：每轮每线程有 16 条 `float4` load，随后进行 64 次寄存器
加法；不存在 TMA 指令或中间 global store。

## 3. 定标结果

| 项目 | 结果 |
|---|---:|
| CUPTI 原始 slope | 1.048382356 us / iteration |
| checksum correction | 0.023329042 us / iteration |
| transfer slope | 1.025053314 us / iteration |
| 有效设备带宽 | 4.219659545 TB/s |
| TileSight H200 DDR capacity | 4.200000000 TB/s |
| 二者相对差异 | 0.4681% |
| 六点线性拟合 R-squared | 0.999852998 |
| 拟合截距（不进入模型） | 3.636957711 us |

这个结果支持把无地址复用的普通 global-to-fragment load 建模为 HBM/DDR
capacity-bound transfer；但模型仍保留独立的 `copy/global-to-fragment` 身份，不
把它误标为 TMA。

## 4. Pack 接入

新增 calibration：

```text
calibration_id  transfer.copy.global-fragment.v1
component_id    tilelang.transfer.copy.v1
model_kind      transfer_bandwidth
resource        memory_copy
```

参数直接投影自 CUPTI profile，而非复制到未绑定的表项：

```text
/effective_device_bandwidth_bytes_per_s
/startup_s
/clock_period_s
```

CUPTI profile 自身又通过 `input_sources` 绑定被扣除的 pointwise arithmetic
payload。manifest、source payload、参数投影和复合输入 digest 中任一处漂移都会
被 loader 拒绝。

模型有效性声明为 disjoint global stream、按 bytes 线性缩放；dtype 只改变 byte
数量，不借此宣称 bool/int arithmetic 或 SFU 已定标。

## 5. 验证

- calibration 合同：selector、CUPTI provenance、无地址复用、斜率扣除、带宽
  重建、正式 cost oracle 选择均有测试；
- profile rebuild 连续运行 SHA256 不变；
- 本地全量：`552 passed, 71 skipped, 231 subtests passed`；
- H200 Stage-5 定向：`19 passed, 32 subtests passed`；
- TileOps 全仓 fresh-compile 功能扫描：`191 passed, 17 warnings in 801.20s`。

全仓扫描中，36 个目标 kernel 的 `DAG_COST_CALIBRATION_MISSING` 从 62 个
phase occurrence 全部降为 0。但 latency 覆盖未立即从 1 增长，因为
calibration 闭合后暴露了两类下一层问题：

1. 19 个 kernel 的所有 cost 已闭合，但 central decision 同时将 result 判为
   `complete`，并保留 error severity 的
   `DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE`。`TileSightLoweringResult` 后置条件
   因此拒绝该矛盾状态：`complete lowering result cannot contain errors`。
   外层目前只显示 `EXTERNAL_COMPONENT_FAILED`。这是 result-state 与 diagnostic
   severity 的一致性问题，不是 cost 或 TileSight scheduler 失败；本轮按
   边界只记录，没有过滤或降级 semantic 诊断。
2. 另外 17 个 kernel 仍诚实停在 dtype validity、未定标 `tirx.sin/cos`
   或 SFU-only operation mix 组合。没有通过扩大 validity 或 fallback 做绿。

完整列表和 raw artifact digest 见
`docs/manifests/tileops-global-fragment-calibration-summary.json`。

## 6. 证据

- 可安装 source：
  `calibration_packs/h200-sm90a-1500mhz-work-v1/payloads/global_fragment_stream-64x128.profile.json`
- 人工审计 CUDA：
  `artifacts/h200-work-calibration-20260901/global_fragment_stream-64x128.chain128.cu`
- 可读 profile 副本：
  `artifacts/h200-work-calibration-20260901/global_fragment_stream-64x128.profile.json`

原始 Nsight Systems reports 保存在 183：
`/tmp/global-fragment-stream-sweep/global_fragment_stream-64x128/`。它们不进入 wheel
或 calibration matcher。

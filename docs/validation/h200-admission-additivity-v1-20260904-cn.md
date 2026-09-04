# H200 admission P3 v1 可加性验证记录

日期：2026-09-04

结论：**FAIL**。失败被保留为验证对象语义不匹配的反例，没有进入产品路径，也没有修改 admission 或
Work calibration。

## 验证式

P1 v2 通过后，对原始 235 对与新 confirmation 102 对 zero/store 控制执行：

```text
predicted_cupti_activity
  = admission_v2(grid, threads, residency)
  + TileSight_model_native(one 4-byte fragment-to-global Work per CTA)

interaction_residual
  = cupti_observable_store - predicted_cupti_activity
```

TileSight body 由正式 `TileLangWorkloadCostOracle` 和
`transfer.copy.fragment-global.v1` 生成；`kernel_launch_s=0`、`host_dispatch_s=0`，没有旁路时间公式。
admission 只读取已经通过的 v2 zero-work 模型；store 时间没有参与任何拟合。

## 结果

| 数据 | 配对数 | 中位绝对相对误差 | P90 | 最大误差 | 超过 25% | residual CI 含 0 |
|---|---:|---:|---:|---:|---:|---:|
| 原训练清单 | 116 | 14.800% | 19.471% | 23.546% | 0 | 0/116 |
| 原留出清单 | 119 | 13.935% | 19.814% | 27.076% | 1 | 0/119 |
| 新独立确认清单 | 102 | 14.115% | 18.931% | 24.501% | 0 | 0/102 |

TileSight 对该 body 的完整 grid 估计范围只有 0.67–64.37 ns；CUPTI 配对差
`observable_store - zero_work` 的中位约 0.21 µs，最大约 1.24 µs。所有 337 个 residual 均为显著
正值。最差完整 activity 案例为：

```text
pair       admission.pair.r1.t8.g528.holdout
grid       528 CTA
threads    8
residency  1 CTA/SM
error      27.076%
residual   +0.589176 us
```

## 原因与边界

控制 kernel 实际只有 `threadIdx.x == 0` 的一个标量 store。它不是正式 calibration 所代表的全线程、
连续、合并的 fragment-to-global workload。在极小数据服务下，测量主要反映 store 可见完成、CTA 退休、
dynamic-SMEM 强制 occupancy 与后续 CTA admission 的 interaction。这个 interaction 随 residency 明显
变化，不能被称为普通 4-byte transfer cost。

因此本轮不能通过下列方式“做绿”：

- 调高通用 global-store latency/bandwidth 参数；
- 按 kernel/control 名称增加 residual；
- 把 store interaction 塞回已经独立确认的 admission；
- 删除最差点或放宽 25% 阈值。

修订后的验证对象和统计 Gate 见
[H200 admission 可加性验证 v2 修订](../h200-admission-additivity-v2-amendment-cn.md)。

## 证据身份

- TileSight revision：`c8be8db3e0230cb739effeae01fc65a5fd981561`
- Work profile：`h200-sm90a-1500mhz-work-v1`
- Work profile digest：`60c104a0f6ec0fd4dda28c13d41c484f3ffdfdb87f38ba61598e1ec899c2d8ef`
- 分析 digest：`f5b3ee0961bf232ce10916383fc4ae35e9f50acefc2304cc173a357ea5b788b1`
- 产物文件 SHA-256：`13ab1874d24da7856b5386e3d5860708e469c5b5ace28b9755d44d56cb02cb13`
- 正式产物：[h200-admission-additivity-v1-20260904.json](../manifests/h200-admission-additivity-v1-20260904.json)

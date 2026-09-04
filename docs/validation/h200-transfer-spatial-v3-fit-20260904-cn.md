# H200 direct-store spatial v3 calibration

日期：2026-09-04  
状态：`CALIBRATION PASS`；模型仅可用于一次性 holdout，尚未进入产品路径。

## 结果

spatial v3 修复了 composition v2 把 occupancy wave 与 CTA assignment round 混为一谈的
空间投影错误。模型不增加经验 residual，也没有自由拟合参数：

```text
local_wave_sum
  = local_completion_per_wave
  × ceil(grid / (SM count × resident CTAs per SM))

service_round_sum
  = sum over CTA-assignment rounds(
      round_bytes /
      min(device bandwidth,
          active SMs in round × measured one-CTA-per-SM bandwidth))

phase completion
  = max(local_wave_sum, service_round_sum)
```

在已证明的 2048 B/CTA acceptance 以内，kernel completion 可以早于 HBM drain；此时
completion 使用 local clock，但 memory service demand 仍保留在图中，供 recurrence 和
backpressure 使用。

| Gate | case 数 | 超过 25% | 中位绝对相对误差 | 最大绝对相对误差 |
| --- | ---: | ---: | ---: | ---: |
| 原始 completion + v2 composition | 438 | 0 | 5.94% | 24.48% |
| 原始 service，且超过 acceptance | 24 | 0 | 3.00% | 17.20% |

机器可读 fit 报告见 [h200-transfer-spatial-v3-fit.json](h200-transfer-spatial-v3-fit.json)，
冻结的候选 pack 见
[h200-direct-global-store-spatial-v3-holdout-candidate.json](../manifests/h200-direct-global-store-spatial-v3-holdout-candidate.json)。

## 防泄漏状态

- v2 holdout inventory 的 54 个 case 仍未运行；
- pack 声明 `retired_holdout_read_for_fit=false`；
- pack 声明 `new_holdout_read_for_fit=false`；
- `product_installation_allowed=false`；
- holdout runner 将绑定 pack 文件 SHA256；
- holdout analyzer 将同时校验提交的 pack、fitter 源码、manifest、binary、SASS、run
  identity 和每个 CUPTI artifact。

只有 54/54 holdout case 及其全部分组都满足最大误差不超过 25%，才能生成可安装产品
profile。失败结果只能退役，不能用于修改本 pack。

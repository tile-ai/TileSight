# H200 direct-global store spatial-v3 留出集失败记录

日期：2026-09-04  
结论：`fail_retire_holdout`，不得安装到产品路径。

## 1. 实验身份

- GPU：锁频 NVIDIA H200，UUID `GPU-777ba55d-d138-d53a-4036-ffeba650c10f`；
- SM / memory clock：1500 / 3201 MHz；
- 留出清单：`h200-transfer-composition-v2-holdout.json`；
- 模型包 digest：`a8fa945b4dd91d6f5719737053888e1eea394121b229da57872101214b0b9eac`；
- inventory digest：`3c471adb96f94635a578000c65bb0ba836c658cfd802c7a2ede252afd1b00487`；
- run identity digest：`2cd8c7ca114760887683ee8533b06b3dab0d65eba40e612afa477f1087d76264`；
- compilation digest：`7f65c2308ba865709056764e1f8d683756dbed7a522bd1d59e29b1f5bda29f76`；
- 54 个 case，每个 case 20 对 CUPTI control/workload observation，共 1080 个 observation；
- 留出数据没有参与 v3 参数拟合，分析器只执行了一次。

机器可读原始分析结果见
[`h200-transfer-spatial-v3-holdout-failed.json`](h200-transfer-spatial-v3-holdout-failed.json)。

## 2. Gate 结果

| 指标 | 结果 |
|---|---:|
| median absolute relative error | 10.159% |
| mean absolute relative error | 11.552% |
| maximum absolute relative error | 31.638% |
| error > 25% | 5 / 54 |

因此 v3 未通过逐 case `<= 25%` gate。候选包仍保持
`product_installation_allowed=false`，不得被正式 cost oracle 消费。

## 3. 五个失败点

| case | grid | block | participating threads | access width | rounds | bytes/CTA | CUPTI body | model | signed error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0035 | 265 | 256 | 160 | 16 B | 48 | 122880 | 8.256 us | 10.573 us | +28.07% |
| 0044 | 265 | 512 | 320 | 8 B | 16 | 40960 | 2.784 us | 3.524 us | +26.59% |
| 0047 | 265 | 512 | 320 | 8 B | 48 | 122880 | 8.064 us | 10.573 us | +31.12% |
| 0050 | 265 | 512 | 320 | 16 B | 16 | 81920 | 5.440 us | 7.049 us | +29.57% |
| 0053 | 265 | 512 | 320 | 16 B | 48 | 245760 | 16.064 us | 21.146 us | +31.64% |

它们全部是 `grid=265`、requested residency 为 2 的 case。132 个 SM
最多同时容纳 264 个 CTA，剩余一个 CTA 构成 execution tail。

## 4. 根因

v3 正确地区分了两个空间概念，但仍错误地把显存服务写成串行的
CTA assignment rounds：

```text
local completion = sum(occupancy execution waves)
memory service   = service(132 CTA) + service(132 CTA) + service(1 CTA)
phase completion = max(local completion, memory service)
```

最后一个 CTA 实际会在任一已有 CTA 完成后立即获得执行位置。它的显存请求与
尚未排空的全局请求流共同使用 device memory resource，不是在前 264 个 CTA 的
所有显存服务结束后才单独开始。因此，把最后一个 CTA 按单 SM 带宽计算并串行
累加，系统性高估 `grid=265` 的 service tail。

这一失败不否定离散的 execution-wave 计数；它否定的是把全局共享的 memory
resource service 也切成相同的离散轮次。后续模型应当分别使用：

```text
local completion：离散 occupancy execution waves
memory service：连续的 launch-level byte demand / aggregate bandwidth
phase completion：二者按依赖关系组合
```

## 5. 后续约束

1. v3 留出集已揭盲，不能再次作为独立验证集；
2. 可以把本报告用于诊断错误的结构假设，但不得在同一组 54 点上重新拟合后宣称通过；
3. v4 必须先在既有 calibration/development 数据上通过，再冻结一套新的、未测量的留出清单；
4. 新留出集必须继续包含跨 132/264 CTA 边界的非整齐 grid，以验证尾波；
5. 在新留出集通过前，不接入正式 `TileLangWorkloadCostOracle -> model_native` 路径。

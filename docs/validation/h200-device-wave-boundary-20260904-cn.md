# H200 CTA 波次边界定标记录

日期：2026-09-04  
状态：定标和独立验证均通过，尚未接入模型主路径

## 为什么测这一项

完整 kernel 时间不只包含 CTA 内的计算和访存。当 grid 不足一整波、恰好一整波或包含多波时，GPU 调度 CTA 会引入可观察的设备侧固定边界。如果把这部分全部当成一个与 grid 无关的 launch 常数，小型和尾波案例会有系统偏差。

这个实验只定标上述边界，不测量 GEMM、SFU、TMA 或完整 TileOps kernel 的工作时间。

## 测量方法

每个 CTA 只做一次可观察的写入。通过为每个 CTA 保留不同大小的 shared memory，分别构造每个 SM 最多驻留 1、2、4 或 8 个 CTA 的情形。

- GPU：183 服务器上两块 NVIDIA H200；
- 时钟：SM 1500 MHz，显存 3201 MHz；
- 时间来源：Nsight Systems 导出的 CUPTI Activity kernel 时间；
- 每案例：5 次预热，20 次采集，取中位数；
- 禁止 CUDA event；
- 采集期间持续检查 GPU 时钟和外部 GPU 进程；
- 训练点：84 个，覆盖 1、8、32、132、264、528、1056 个 CTA，32/128/256 线程，以及四种驻留上限；
- 留出点：24 个，覆盖 2、16、64、396、792、1320 个 CTA，64 线程，以及四种驻留上限。

留出点在测量前已写入冻结清单，没有参与系数拟合。两个采集分区共 108 个案例，全部得到可比较的 CUPTI 时间。

## 定标形式

对训练点做最小二乘拟合，时间单位为微秒：

```text
device_boundary = 0.594043
                + 0.0894401 * (active_ctas / 132)
                + residency_wave_cost[r]
                  * ceil(active_ctas / (132 * r))

residency_wave_cost[1] = 0.296148
residency_wave_cost[2] = 0.239886
residency_wave_cost[4] = 0.212275
residency_wave_cost[8] = 0.251093
```

`active_ctas` 是实际 grid 的 CTA 数，`r` 是该 kernel 在一个 SM 上可驻留的 CTA 数。这个定标不使用 kernel 名称或算子类别。

## 验证结果

| 数据集 | 案例数 | 中位绝对相对误差 | 90 分位误差 | 最大误差 | 超过 25% |
|---|---:|---:|---:|---:|---:|
| 训练 | 84 | 2.79% | 7.08% | 11.95% | 0 |
| 留出 | 24 | 3.30% | 9.47% | 19.67% | 0 |

留出集全部通过 25% 验收线。这证明对于当前冻结范围，用“CTA 数 + 驻留上限 + 波数”可以比单一 launch 常数更稳定地表达设备侧边界。

## 证据与限制

- 冻结实验清单：`docs/manifests/h200-primitive-calibration-split-v1.json`；
- 可在本地重算的 CUPTI 紧凑索引：
  `docs/manifests/h200-device-wave-boundary-part0-v3-index.json`
  和
  `docs/manifests/h200-device-wave-boundary-part1-v3-index.json`；
- 定标产物：`docs/manifests/h200-device-wave-boundary-calibration-v1.json`；
- 原始分区证据：183 服务器的
  `/home/ang.gao/tilesight-model-cupti-run-255a143/d1-wave-boundary-part0-v3`
  和
  `/home/ang.gao/tilesight-model-cupti-run-255a143/d1-wave-boundary-part1-v3`；
- 两个分区的运行身份摘要分别为
  `901fc91b3fbe5b7b2679db15e1334a40855a785c7be2129ca787020c795b8f32`
  和
  `6c0f377e1746fd268278ff7281435bdb919e13e4bc3cdb23036303271f00cab6`。

这个结果只对应 H200、上述锁频条件和已测驻留范围。它不代替 phase 完成延迟、资源服务时间、cache 或依赖图调度。在正式接入模型前，还需要明确它与 TileSight 现有 grid/wave 组合逻辑的唯一所有权，避免同一边界重复计数。

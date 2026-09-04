# H200 direct-store composition v2 calibration 失败记录

日期：2026-09-04  
状态：`CALIBRATION FAIL`；未采集 v2 holdout，也未安装模型包。

## 1. 实验身份

- GPU：锁频 NVIDIA H200，SM 1500 MHz，显存 3201 MHz；
- GPU UUID：`GPU-777ba55d-d138-d53a-4036-ffeba650c10f`；
- v2 calibration inventory：144 个 case，digest
  `04b2eaa014f0dbbf508e23d19522b22612e3af73cddc41a48e73f63dcf3433fd`；
- 程序合同 digest：
  `ade7553b52d6c98377b157a4ef92b0b4aefa3f7be515558dffaa19e12d26d78a`；
- 原始 calibration observation artifact digest：
  `9b8309a960b9cbd305afb0c52af70476f6af661013d87ad0c5c639a23b8a6df0`；
- v2 新增 observation artifact 保存在远端可复现实验目录，正式 fit 报告见
  [机器可读报告](h200-transfer-composition-v2-fit-failed.json)。

采集使用外部 CUPTI activity timestamp，并对同一 grid/block/occupancy 的
zero-work 与 store-work 做 20 组交错配对。144/144 case 均完成，生成
2880 个唯一 observation。

## 2. Gate 结果

fit 只读取两套 calibration：原始 completion calibration 的 294 个点，以及
v2 composition calibration 的 144 个点，共 438 个点。预先冻结的三个候选族结果为：

| 候选组合关系 | 超过 25% | 中位绝对相对误差 | 最大绝对相对误差 |
| --- | ---: | ---: | ---: |
| complete overlap | 12 | 5.67% | 35.19% |
| fixed partial overlap | 3 | 5.68% | 35.66% |
| log-round partial overlap | 3 | 5.39% | 28.31% |

因此没有任何候选满足“每个 calibration 点误差不超过 25%”。输出 pack 的状态为
`calibration_gate_failed`，`product_installation_allowed=false`。v2 holdout 没有揭盲，
也不能用这批 calibration 失败结果降低 holdout gate。

## 3. 失败点说明

最佳候选为：

```text
overlap_fraction = clamp(0.9 - 0.025 * log2(rounds), 0, 1)
```

三个失败点如下：

| 来源 | block / participating | width × rounds | grid / residency | 预测 | CUPTI | signed error |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 原始 completion | 512 / 512 | 8 B × 1 | 88 / 2 | 0.2446 µs | 0.1920 µs | +27.39% |
| v2 composition | 512 / 256 | 16 B × 16 | 176 / 2 | 2.8560 µs | 3.9840 µs | -28.31% |
| v2 composition | 512 / 512 | 8 B × 16 | 176 / 2 | 2.8646 µs | 3.8880 µs | -26.32% |

第一个点是极短 body，绝对差约 52.6 ns，且原始 20 个 paired delta 落在
64–256 ns；它暴露了小工作量下量化和 local/service 组合的边界。后两个点则不是
计时噪声：它们都位于 `grid=176, residency=2`，且是 memory-dominated workload。

## 4. 根因

v2 不是缺少另一个经验 overlap 系数，而是把两个不同的空间结构混成了一个：

```text
local execution wave capacity = SM count × resident CTAs per SM
memory service assignment     = 每一轮每个 SM 至多接收一个新的 CTA
```

v2 使用：

```text
active_physical_sms = ceil(active_slots / residency)
service = launch_bytes / aggregate_capacity
```

这等价于假设 CTA 先在少量 SM 上填满 residency。真实 grid 调度会先把 CTA 分布到更多
SM；当 `132 < grid < 264` 时，部分 SM 承担两个 CTA，另一些只承担一个 CTA，产生
CTA-assignment tail。`grid=176` 因而不能视为“88 个 SM 上各两个 CTA”的均匀波次。

用 calibration 数据进行不接触 holdout 的诊断可见：把 memory service 按最多 132 个
CTA 的 assignment round 求和，同时把 local completion 仍按
`132 × residency` 的 execution wave 计算，complete-overlap 已可使原始 294 个
completion 点和新增 144 个 composition 点全部低于 25%；最大误差回到 24.48%。
这表明下一版首先应修复空间投影，而不是继续增加 kernel 名称特例或任意 residual。

## 5. 下一版约束

v3 应在读取 holdout 前冻结以下关系：

1. local completion 与 memory resource service 保留为两个独立量；
2. local completion 乘以 `ceil(grid / (SM count × residency))`；
3. memory service 按 CTA assignment round 划分，每轮至多 `SM count` 个 CTA；
4. 每轮 service capacity 使用单 CTA/SM 的实测 per-SM anchor，并受整机带宽上限约束；
5. phase completion 首选无参数的 `max(local_wave_sum, service_round_sum)`；
6. 2048 B/CTA 以内的 deferred service 仍保留为资源 demand，不能从图中删除；
7. 新 pack 和新的 holdout analyzer 必须在第一次 v2 inventory holdout 采集前提交冻结；
8. holdout 若失败，继续退役，不能回填 fit。

这是一项 graph/grid projector 修正，不改变 semantic workload，也不为某个 TileOps
kernel 增加专用路径。

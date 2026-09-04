# H200 direct-store transfer T1 冻结与 smoke 证据

日期：2026-09-04  
状态：T1 清单、共用 runner 与真实 H200 smoke 已通过；尚未拟合模型，也未读取 holdout/P3 时间。

## 1. 本轮完成了什么

本轮冻结普通合并 global store 的第一版独立实验。标定对象与 adapter 输出的 Work 字段一致：

- 参与访问的线程数；
- TIR 语义访问宽度；
- 一个 CTA 中的动态访问总数；
- 每个线程的最大访问次数；
- block、grid 和目标 resident CTA；
- 连续、lane-major、launch 间互不重叠的地址布局。

CUDA workload、CUPTI runner 和 SASS/metadata verifier 由三套数据共用，program contract digest 为：

```text
4662a41067ac6ac65e8cebdb5e7898b70fd561986a1d04374424a0aa079acd25
```

当前版本只冻结 `write + independent accesses`。read 方向和显式串行依赖链将在该版本通过后以新 manifest 版本增加，不会改变本轮 stimulus 的含义。

## 2. 三套互不相交的数据

| 角色 | case 数 | 是否允许拟合 | inventory digest |
|---|---:|---:|---|
| calibration | 330 | 是 | `ab07df086d8c2e6c17da7feafb0f9004577a41695313fa11f348d9b5a07ec58c` |
| holdout | 54 | 否 | `d42b4430e183b77c7c7288c736aaa42c89084a766e3901dfbec5fe0f78f80e16` |
| P3 replacement | 204 | 否 | `6e789cbb203f851cb2fe20ce32cc033626024254a55244c873ba763d16692590` |

三套 `SampleStimulusIdentity` 两两不相交。dataset role、测量结果、重复编号和模型预测均不进入 stimulus identity。只有 calibration 数据可以进入公式选择和拟合；holdout 与 P3 runner 必须绑定已经冻结的 model-pack 文件。

calibration 矩阵覆盖：

- participating threads：8、32、64、128、256、512，并用稀疏补点覆盖正交组合；
- semantic access bytes：4、8、16；
- max accesses per thread：1、2、4、8、32、128、512；
- 小于一 wave、整 wave、多 wave 和 tail；
- 从远小于 L2 到大于 L2 的总 launch bytes；
- resident CTA 变化。

七列候选解释变量矩阵的精确有理数 rank 为 7；清单还包含总逻辑字节相同而线程数、宽度或轮数不同的对照。

## 3. 测量合同

- GPU：NVIDIA H200，GPU 2；
- GPU UUID：`GPU-777ba55d-d138-d53a-4036-ffeba650c10f`；
- SM clock：1500 MHz；
- memory clock：3201 MHz；
- 每个 body 先 warmup 5 次，再采集 20 次；
- 计时来源只有 CUPTI activity timestamp，不使用 CUDA event；
- 同一进程中按 AB/BA 顺序交替运行 zero-work 与 store；
- zero/store 使用相同 grid、block、dynamic shared memory、寄存器数与 occupancy；
- 每个 store launch 使用独立地址区间；
- runner 保存 raw 20 组 `(zero_activity_s, store_activity_s)`，而不是只保存汇总值；
- 每个 observation identity 绑定 stimulus、数据角色、GPU UUID、replication、repetition 与 run identity。

SASS gate 已确认：

```text
h200_transfer_store_4b   -> STG.E
h200_transfer_store_8b   -> STG.E.64
h200_transfer_store_16b  -> STG.E.128
h200_transfer_zero_work  -> 无 LDG/STG/LDS/STS/TMA/atomic 数据访问
```

## 4. 真实 H200 smoke

远端工作目录：

```text
/home/ang.gao/workspace/tilesight-transfer-t0-bc300e5-20260904
```

### 4.1 单轮访问

```text
case                         h200.transfer.calibration.0000
stimulus digest              a93fad02e23ce0f435b050b31a059f650c469103748d162607c2293cd286e4c0
block / participating        128 / 8
access width                 4 B
total accesses / CTA         8
max accesses / thread        1
grid / residency             88 / 2
zero CUPTI median            0.704 us
store CUPTI median           0.896 us
difference of medians        0.192 us
raw tuple count              20
result digest                85efdc1811a2f0456297997b6a673ef036a6c17ac8138c3c502ebea5162414b6
```

### 4.2 少量参与线程、多轮访问

```text
case                         h200.transfer.calibration.0002
stimulus digest              370a141887b31af86fa2f232ba40dd85354b6b8a3519eaa637d9c436ab73c9b0
block / participating        128 / 8
access width                 4 B
total accesses / CTA         64
max accesses / thread        8
grid / residency             88 / 2
driver metadata accesses     64
driver metadata logical B    256
zero CUPTI median            0.704 us
store CUPTI median           1.056 us
difference of medians        0.352 us
raw tuple count              20
result digest                4a71db71259d3e0d80bef38a08591f44e16e63a5b4ffff6ed1ca533d607167a1
```

第二个点验证了访问轮次按 `participating_threads` 前进，而不是按整个 block 大小前进。因而 `total_access_count`、实际 store 次数和 metadata 不再在部分线程参与时分离。

runner 的 `--resume` 路径也已在同一目录重放：它校验 compilation、run identity、result digest 与全部原始 artifact SHA-256 后复用结果，没有重新测量。

## 5. 当前正在运行的下一步

330 个 calibration 点已在上述锁频 H200 上顺序采集，输出目录为：

```text
build/transfer-t2-calibration-ab07df08
```

该轮只产生 calibration 证据。完成前不会运行 holdout 或 P3，也不会根据它们选择字段、公式或参数。

# H200 普通全局写入 T2 标定结果

状态：完成 calibration 数据采集和只读拟合；模型只允许进入一次性 holdout，尚未接入正式用户路径。

## 1. 测量环境

- 机器：`183.166.183.33`
- GPU：NVIDIA H200，UUID `GPU-777ba55d-d138-d53a-4036-ffeba650c10f`
- GPU 序号：2
- SM 频率：1500 MHz（锁定）
- 显存频率：3201 MHz（锁定）
- 架构：`sm_90a`
- TileLang：0.1.12
- 计时：CUPTI kernel activity timestamp
- CUDA Event：未使用
- calibration 清单：330 个 case
- 每个 case：20 组 zero/store 交替配对观测，共 6600 组

服务器上的完整证据目录：

```text
/home/ang.gao/workspace/tilesight-transfer-t0-bc300e5-20260904/
  build/transfer-t2-calibration-ab07df08/
```

原始 CUPTI、SASS、设备监控、每次配对值和 SHA-256 均保留在该目录。汇总 observation artifact 的摘要为：

```text
inventory digest:   ab07df086d8c2e6c17da7feafb0f9004577a41695313fa11f348d9b5a07ec58c
observation digest: 9b8309a960b9cbd305afb0c52af70476f6af661013d87ad0c5c639a23b8a6df0
compilation digest: 497d54894214b42bf234151fbff42738fbc31c42205f2b4ef0523463cd838838
run identity:       447307f3fe3dbf251ea3df7cb5d240ffc65df9c6da31e734b27f4fe8733910ac
analyzer SHA-256:   168a89a5ef69583d41fbd7ccfc82027ff25fb17143da157ed342f04e1ac3b42c
```

## 2. 标定得到的两个成本部分

### 2.1 本地完成时间

每个 wave 内，普通、连续、互不重叠的全局写入使用下式：

```text
local completion cycles
  = 183
  + 40 × max accesses per thread
  + 8 × active warps per CTA

local completion seconds
  = local completion cycles / 1.5 GHz
```

选择系数时只使用 294 个 `completion_surface` calibration case。搜索空间、选择顺序和全部来源 case ID 都保存在机器可读报告中。结果为：

| 指标 | 结果 |
|---|---:|
| case 数 | 294 |
| 绝对相对误差中位数 | 3.77% |
| 最大绝对相对误差 | 24.48% |
| 超过 25% | 0 |

这里的公式描述 CTA 发出这些访问并允许该语义操作完成所需的本地时间，不把所有 HBM 写回时间强行计入同一个 Phase。

### 2.2 内存资源服务

持续写入能力由两层上限共同决定：

```text
effective bandwidth
  = min(
      whole-device bandwidth,
      active physical SMs × per-SM bandwidth(resident CTAs per SM)
    )
```

标定结果：

| 参数 | 结果 |
|---|---:|
| 整卡持续写入带宽 | 4.213 TB/s |
| 1 CTA/SM 时每 SM | 42.768 GB/s |
| 2 CTA/SM 时每 SM | 77.374 GB/s |
| 4 CTA/SM 时每 SM | 69.549 GB/s |
| 8 CTA/SM 时每 SM | 85.439 GB/s |

未直接测量的 residency 只允许在相邻实测点之间做分段线性插值。需要服务的物理字节数仍由 cache hierarchy projector 计算；本次标定不越权推断 L2 命中率或物理流量。

## 3. 为什么 HBM 服务不能全部算成阻塞时间

5 个预先冻结的 service case 明确拒绝了“所有 HBM 写回都必须在当前 kernel completion 前完成”的假设：

```text
h200.transfer.calibration.0308
h200.transfer.calibration.0309
h200.transfer.calibration.0319
h200.transfer.calibration.0320
h200.transfer.calibration.0321
```

在这些 case 中，CUPTI 观测时间小于按完整 launch 字节数计算的 HBM 服务时间的 75%。最大的已证明 CTA 接受量是 2048 字节；由观测反推的全局未排空 backlog 下界为 6,042,368 字节。

因此模型冻结为：

- Phase 保留本地完成时间；
- HBM 写入仍然登记为 `memory.ddr` 资源需求；
- HBM 服务默认是 deferred，而不是从模型中删除；
- 稳态流水由 DDR 资源容量限制；
- 有限缓冲耗尽时通过 backpressure 限制后续 producer；
- 最后一次写入之后，不凭空增加“必须排空所有 HBM 写回”的时间。

当前实验只证明了缓冲下界，没有精确识别硬件缓冲容量。所以候选 pack 明确记录 `exact_global_buffer_capacity_identified=false`，不能直接发布为产品标定。

## 4. 防止数据泄漏

本轮拟合工具只接受：

```text
schema = h200-transfer-calibration-observations/v1
inventory = frozen calibration digest
selection_or_fit_performed = false
holdout_or_p3_read = false
```

它拒绝 holdout、P3、不完整 case 集、修改后的 stimulus、错误顺序和摘要 digest。此次拟合没有读取 holdout 或 P3 的时间。

冻结的候选模型：

- `docs/manifests/h200-direct-global-store-holdout-candidate.json`
- pack digest：`40a1a91a407ee332a0b8215679b8d8e0c7c33f529c8570965754209487f42b1d`

机器可读拟合报告：

- `docs/validation/h200-transfer-t2-calibration-fit.json`
- report digest：`8f88539ddf7da66d3f7663501d587c5846eebb904d377af3048823801d900eee`

## 5. T2 Gate

| Gate | 结果 |
|---|---|
| 330 个 calibration case 的设备、SASS 和证据合同完整 | 通过 |
| completion 随访问轮数、活动 warp 数变化的趋势可拟合 | 通过 |
| 294 个 completion case 最大误差不超过 25% | 通过 |
| service 数据能区分整卡饱和与有限接受/延后写回 | 通过 |
| 拟合过程未读取 holdout/P3 | 通过 |
| 可直接安装到产品路径 | 未通过；必须先进行一次性 holdout |

下一步只能使用已经冻结的 pack digest 采集 54 个 holdout case。若任一受支持点或参数分组超过 25%，该 holdout 立即退役；不能查看结果后修改同一个 pack 再次使用该 holdout。

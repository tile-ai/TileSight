# H200 普通全局写入 T3 holdout 退役记录

状态：`FAIL`，该 holdout 和候选 pack 已永久退役，不得调参后重跑。

## 1. 冻结身份

```text
候选 pack digest:
40a1a91a407ee332a0b8215679b8d8e0c7c33f529c8570965754209487f42b1d

候选 pack file SHA-256:
f1083ab9cfe7bcaee9f36ad5afa93c068da38d98b48a1881f20019d580a5f44f

holdout inventory digest:
d42b4430e183b77c7c7288c736aaa42c89084a766e3901dfbec5fe0f78f80e16

holdout run identity:
eeaea99f44a25d9be2074c4a56ebd911d3e883e302d1d81210d470819d43c104

holdout compilation digest:
5599dec091eb0fbad0f245b84c30fda572e314d735857e5aafc549ed47bfe2a8

预注册 analyzer SHA-256:
5324c055f683d12582b9079427ae5aa08c4013be969f7b43185e77334dec534b

holdout report digest:
19ac6a8e77869560355793aa2ed05b8bb03932a2d07bdde9727b7632e05fd301
```

完整原始证据仍保存在：

```text
/home/ang.gao/workspace/tilesight-transfer-t0-bc300e5-20260904/
  build/transfer-t3-holdout-d42b4430-pack40a1/
```

仓库保存的机器可读报告为：

```text
docs/validation/h200-transfer-t3-holdout-retired.json
```

## 2. 结果

| 指标 | 结果 |
|---|---:|
| case 数 | 54 |
| 通过 25% 的 case | 48 |
| 超过 25% 的 case | 6 |
| 绝对相对误差中位数 | 8.06% |
| 平均绝对相对误差 | 9.79% |
| 最大绝对相对误差 | 29.32% |

18 个 `service_surface` case 全部通过，包含此前未见的 residency 3 和 5。该组最大误差为 15.44%，说明：

- 分段 residency 插值没有造成此次失败；
- 持续内存服务能力的数量级正确；
- deferred HBM 服务仍应保留为资源约束。

6 个失败全部属于 `completion_surface`，并具有共同结构：

```text
max_accesses_per_thread = 16
grid_ctas = 176
resident_ctas_per_sm = 2
```

| case | block | 参与线程 | 每次访问字节 | 实测 µs | 预测 µs | 有符号误差 |
|---|---:|---:|---:|---:|---:|---:|
| holdout.0010 | 128 | 96 | 16 | 1.312 | 0.941 | -28.27% |
| holdout.0020 | 256 | 192 | 8 | 1.280 | 0.941 | -26.48% |
| holdout.0022 | 256 | 192 | 16 | 2.768 | 1.968 | -28.91% |
| holdout.0030 | 512 | 384 | 4 | 1.312 | 0.941 | -28.27% |
| holdout.0032 | 512 | 384 | 8 | 2.784 | 1.968 | -29.32% |
| holdout.0034 | 512 | 384 | 16 | 5.424 | 4.021 | -25.86% |

相同的 `参与线程 × 每次访问字节` 得到接近相同的实测时间。这说明失败不是 block 名称或 kernel family 特例，而是中等大小 store workload 下的通用组合规律。

## 3. 根因

第一版 pack 分别冻结了：

```text
local completion
memory resource service
completion_relation = deferred
```

但是没有冻结一个由 calibration 证明的组合公式。预注册 holdout projector 临时使用：

```text
wave completion
  = max(local issue completion, within-wave memory backpressure)
```

这相当于假设发射完成和内存服务可以完全重叠。旧 calibration 主要覆盖 1、8、128 轮访问，缺少 16 轮附近的中等工作量，因而没有能力区分：

```text
完全重叠：max(local, service)
部分重叠：local + service - overlap
有序组合：local + service
```

holdout 证明“完全重叠”在该区域低估约 26%–29%。所以问题不是 TIR 语义提取失败，也不是 service 带宽完全错误，而是 Phase cost composition 尚未由独立标定闭合。

## 4. 后续规则

不得执行以下操作：

- 用这 54 个时间修改 `40a1...` pack；
- 修改 projector 后再次运行同一个 `d42b...` holdout；
- 把 6 个 case 直接加入 kernel/case 特例；
- 把 25% gate 改成更宽的阈值。

允许的下一步是：

1. 根据失败的结构设计新的 calibration extension，覆盖中等访问轮数、活动线程和 wave 字节数；
2. calibration extension 的 stimulus 与旧 calibration、旧 holdout、P3 全部不相交；
3. 只使用旧 calibration 加新 calibration extension 选择明确的 composition 公式；
4. 冻结新的 pack 和新的 holdout inventory；
5. 新 holdout 使用不同的 stimulus，一次揭盲；
6. 新 holdout 通过后才进入产品 phase cost 路径。

旧 holdout 的数值只能作为本次失败及下一轮实验设计的诊断证据，不得成为新模型参数的拟合输入。

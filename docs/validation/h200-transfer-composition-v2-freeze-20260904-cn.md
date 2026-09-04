# H200 transfer composition v2 实验冻结

状态：新 calibration extension 与新 holdout 已在测量前冻结；尚未读取任何新数据。

## 1. 为什么需要第二轮

第一次 holdout 证明，`max(local completion, memory service)` 会在中等大小的普通全局写入上低估约 26%–29%。旧 calibration 主要覆盖 1、8、128 轮访问，没有足够的数据判断 local completion 和 memory service 是完全重叠、部分重叠还是有序执行。

本轮只补这个缺口。已经通过的 residency 3/5 service 验证不重做，也不扩大到新的 kernel family。

## 2. 新 calibration extension

共 144 个 case：

```text
execution shapes:
  block=128, participants=64
  block=256, participants=128
  block=512, participants=256
  block=512, participants=512

semantic access bytes: 4, 8, 16
access rounds:          12, 16, 24, 64
grid CTAs:              88, 176, 264
resident CTAs/SM:       2
```

三个 grid 分别让一轮工作使用约 44、88、132 个物理 SM；访问轮数覆盖第一次 holdout 暴露的中等工作量区域。设计矩阵在固定 residency 后的六个可变列上满秩，并包含 11 组“总字节相同、访问形态不同”的正交对照。

冻结清单：

```text
docs/manifests/h200-transfer-composition-v2-calibration.json
inventory digest:
04b2eaa014f0dbbf508e23d19522b22612e3af73cddc41a48e73f63dcf3433fd
```

## 3. 新 holdout

共 54 个 case：

```text
execution shapes:
  block=128, participants=80
  block=256, participants=160
  block=512, participants=320

semantic access bytes: 4, 8, 16
access rounds:          16, 48
grid CTAs:              132, 220, 265
resident CTAs/SM:       2
```

新 holdout 使用不同的参与线程数和 grid；16 轮用于检验已补测区域能否跨线程形态迁移，48 轮用于检验 24–64 轮之间的插值。

冻结清单：

```text
docs/manifests/h200-transfer-composition-v2-holdout.json
inventory digest:
3c471adb96f94635a578000c65bb0ba836c658cfd802c7a2ede252afd1b00487
```

## 4. 不重用旧数据

validator 同时检查：

- 新 calibration 与新 holdout 的 stimulus 不相交；
- 忽略 program digest 后，新 stimulus 仍不与旧 calibration、退役 holdout 或 P3 重合；
- `fit_allowed` 只有新 calibration 为真；
- 新 manifest 未声明读取退役 holdout 或旧 P3 时间。

退役 holdout 只能说明旧公式在哪类结构上失败，不会进入新公式的参数拟合。

## 5. 实验程序身份

新清单继续调用同一个 CUDA workload，但使用独立、版本化 runner。program contract 同时绑定 CUDA source、v2 runner、旧 runner helper、SASS/metadata verifier 和 inventory builder，避免 helper 漂移后仍冒充同一实验。

```text
program contract digest:
ade7553b52d6c98377b157a4ef92b0b4aefa3f7be515558dffaa19e12d26d78a
```

仍然使用：

- 锁频 H200；
- CUPTI kernel activity；
- zero/store AB/BA 配对；
- 每个 case 20 组正式观测；
- 不使用 CUDA Event；
- 每次 launch 使用不重叠地址；
- 保存编译、SASS、设备占用、时钟和全部原始时间。

## 6. 后续 gate

1. 先只采集 144 个 calibration case。
2. 比较至少三种预注册组合：完全重叠、固定部分重叠、随工作量变化的流水建立模型。
3. 新模型必须明确输出 local、service、overlap 三项，不能只输出一个回归时间。
4. 模型选择不得读取新 holdout 或旧退役 holdout时间。
5. 公式、支持域、拟合源码和 pack digest 冻结后，才允许首次采集 54 个新 holdout。
6. 新 holdout 的每个受支持 case、每个参数分组最大绝对相对误差均不得超过 25%。
7. 失败则再次退役；通过才进入正式 Phase cost 路径。

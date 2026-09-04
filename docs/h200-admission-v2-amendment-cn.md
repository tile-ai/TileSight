# H200 device admission v2 设计补充

日期：2026-09-04

状态：独立设计审阅 `DESIGN PASS`；锁频 H200 独立确认集已经通过 P1 v2 Gate。本文保留冻结时的设计与实验合同，正式结果见第 9 节。

## 1. 为什么需要补充设计

P1 已在锁频 H200 上完成全部正式采集：470 个 CUPTI case，组成 235 组严格配对的
`zero_semantic_work` 与 `observable_store`，覆盖正式 TileOps 案例实际出现的 17 种
`(resident_ctas_per_sm, threads_per_cta)` 组合。全部结果均可比较，配对没有跨 GPU 或跨 run。

预先冻结的 v1 分析器只使用 116 个 zero-work 训练点拟合，119 个 zero-work 留出点不参与拟合。
它选择了 `grid_warp_wave_surface`，但没有通过既定 Gate：

| 数据 | 中位绝对相对误差 | P90 | 最大误差 | 超过 25% |
|---|---:|---:|---:|---:|
| 训练集 | 2.13% | 9.19% | 27.49% | 1/116 |
| 原留出集 | 2.13% | 10.70% | 26.02% | 1/119 |

两个失败点都是 `residency=1, threads=256`：

| split | grid | CUPTI | v1 预测 | 误差 |
|---|---:|---:|---:|---:|
| train | 64 | 0.672 us | 0.856731 us | 27.490% |
| holdout | 133 | 0.864 us | 1.088834 us | 26.023% |

因此 v1 的正式结论是 **FAIL**。不能调整阈值、删除失败点或把结果直接接入产品路径。

正式证据见：

- [v1 分析结果](manifests/h200-admission-surface-analysis-v1-20260904.json)
- [15 个采集索引](manifests/h200-admission-p1-indexes/)
- [预先冻结的训练/留出清单](manifests/h200-admission-calibration-split-v1.json)

## 2. v1 为什么失败

v1 使用向上取整的物理 wave 数：

```text
physical_waves = ceil(active_ctas / (sm_count * residency))
```

这个量适合描述“需要几轮调度”，却不能单独描述尾波实际启用了多少个 SM。例如在 132 个 SM、
`residency=1` 时：

- `grid=64` 只有 64 个 SM 工作，却被记为一整个 wave；
- `grid=133` 是一个完整 wave 加一个只启用 1 个 SM 的尾波，也被记为两个完整 wave。

于是模型会对不完整尾波收费过多。失败点恰好分别覆盖这两种情况。问题来自特征定义，不是 TileOps
算子类别，也不是某个 kernel 的特殊实现。

## 3. v2 候选模型

### 3.1 输入事实

模型只消费正式用户路径已经能够取得的物理 launch 事实：

```text
active_ctas
threads_per_cta
resident_ctas_per_sm
sm_count
GPU / architecture / locked clocks
```

它不得读取 kernel 名称、TileOps op 名称、算子类别、shape family、semantic iteration 数、TileSight
预测结果或完整 TileOps CUPTI 时间。

### 3.2 分域

每个精确的 `(resident_ctas_per_sm, threads_per_cta)` 组合独立拟合一组三个系数。当前适用域就是正式
案例出现并已测量的 17 个组合。未见组合必须 fail closed；本阶段不做最近邻、插值或按 kernel
类别回退。

这种分域对应真实 launch/resource 配置，不是 kernel-family 路由。

### 3.3 特征与公式

令：

```text
capacity_ctas       = sm_count * resident_ctas_per_sm
full_waves          = active_ctas // capacity_ctas
tail_ctas           = active_ctas % capacity_ctas
tail_residency_groups = ceil(tail_ctas / resident_ctas_per_sm), tail_ctas > 0
tail_capacity_fraction = tail_residency_groups / sm_count,       tail_ctas > 0
equivalent_capacity_waves = full_waves + tail_capacity_fraction
underfilled_amount     = 1 - tail_capacity_fraction,             tail_ctas > 0
                         0,                                      otherwise
```

每个物理分域的候选模型为：

```text
admission_s = intercept_s
            + wave_slope_s * equivalent_capacity_waves
            + tail_adjust_s * underfilled_amount
```

约束：

```text
intercept_s > 0
wave_slope_s >= tail_adjust_s >= 0
prediction_s > 0
```

这里的 `tail_residency_groups` 是把尾部 CTA 按 residency 大小分组后得到的容量坐标；
`tail_capacity_fraction` 是当前不完整容量波占总 resident-slot capacity 的归一化坐标。它们**不表示**
实际活跃 SM 数，也不声称恢复 CTA 到 SM 的真实 placement。

`tail_adjust_s` 表示打开一个不完整容量波后、随该波逐渐填满而摊销至零的修正项，不是一次性固定
成本。尾段对容量坐标的斜率是 `wave_slope_s - tail_adjust_s`，所以必须同时约束
`wave_slope_s >= tail_adjust_s`，才能保证 CTA 增加时预测不下降。这套容量坐标能否迁移，不靠名称
证明，而由测量前冻结的 confirmation 验证。

实现采用以下确定性约束拟合，不进行结果裁剪：

1. 先对三个系数做无约束最小二乘；
2. 若解满足全部约束，接受；
3. 若且仅若违反项是 `tail_adjust_s < 0`，固定 `tail_adjust_s=0`，重新拟合截距和 wave slope；
4. 重拟合结果仍不满足约束，或初次解违反 `intercept_s > 0`、`wave_slope_s >= 0`、
   `wave_slope_s >= tail_adjust_s` 中其他任一条件，该物理分域直接拟合失败；
5. 禁止通过把系数或最终预测裁到零来做绿。

每个分域必须报告设计矩阵的 rank、2-norm condition number、训练 case ID/digest、系数、约束处理
分支和最终适用范围。对未缩放设计矩阵 `X` 计算奇异值分解；三列依次为 `intercept`、
`equivalent_capacity_waves` 和 `underfilled_amount`。必须满足 `rank(X)=3` 且
`kappa_2(X) <= 100`，否则该分域 fail closed。condition number 只判断参数是否可识别，不参与选择
公式或调整系数。现有训练设计矩阵的只读检查范围为 21.136–24.533，因此阈值 100 不是根据某个
CUPTI latency 失败点调出来的。数值诊断只属于离线 calibration builder，不增加正式用户入口的
运行时依赖。

### 3.4 探索性结果

为了判断这一公式是否值得进入独立审阅，我们只用原训练点求系数，并在现有数据上做了只读计算：

| 数据 | 中位绝对相对误差 | P90 | 最大误差 | 超过 25% |
|---|---:|---:|---:|---:|
| 原训练集 | 0.61% | 3.22% | 6.23% | 0/116 |
| 原留出集 | 0.63% | 3.05% | 13.26% | 0/119 |

这些数字只证明候选公式值得继续，不是正式 Gate 结果。由于 v2 公式是在查看 v1 失败及原留出表现后
提出的，原留出集已经不再是完全未见的最终验收集。

## 4. 新的独立确认集

独立审阅通过后、实现正式 v2 分析器前，先生成并提交不可变的 confirmation manifest。每个 17 个
物理分域新增六个未在 v1 中出现的 grid 位置，并继续使用 zero/store 严格配对：

```text
约 1/3 wave
约 2/3 wave
1 + 1/3 waves
exact 3 waves
3 waves + 1 CTA
3 + 2/3 waves
```

确定性整数生成规则如下。令 `capacity = 132 * residency`，1/3 和 2/3 对应的 residency group 数固定
为 44 和 88：

```text
1/3 wave       : 44 * residency
2/3 wave       : 88 * residency
1 + 1/3 waves  : capacity + 44 * residency
exact 3 waves  : 3 * capacity
3 waves + 1 CTA: 3 * capacity + 1
3 + 2/3 waves  : 3 * capacity + 88 * residency
```

前三个和最后一个 fractional point 若与 v1 同分域 grid 冲突，按 `nominal-1`、`nominal-2`、……的
固定顺序，在仍满足相同 `ceil(tail_ctas / residency)` group bucket 的整数中选择第一个未使用值；该
bucket 没有可用值则生成失败。`exact 3 waves` 和 `3 waves + 1 CTA` 不允许挪动，若冲突直接生成
失败。以 `residency=3` 的 1/3 点为例，名义 grid 132 与 v1 冲突，因此确定选择 131，且仍属于第
44 个 residency group。

生成器必须验证同域无重复、与 v1 无重复、六种位置语义成立，并在任何测量前写入 digest。总计应为
204 个 case：17 个分域 × 6 个 grid × 2 个 body，其中有 102 个 zero-work confirmation 点。

规则：

- v2 系数仍只由原 v1 训练集拟合；
- 原 v1 留出集作为诊断集继续完整报告；
- 新 confirmation 数据不参与系数、分域、约束或公式选择；
- 先提交 manifest 和 digest，再在锁频 H200 上采集；
- confirmation 中任一点超过 25%，P1 仍为 FAIL，必须重新审阅；
- store 结果仍只供 P3 可加性检查，不参与 admission 拟合。

一旦查看 confirmation 时间后修改公式、特征、物理分域、约束、阈值或上述整数生成规则，整套
confirmation 立即退役为 diagnostic。必须先提交新的 manifest/digest，再重新采集；不得只做一次
文字审阅后继续复用旧 confirmation。

## 5. Gate 与产物

v2 P1 Gate 必须同时满足：

1. 原 v1 的 470 个 case 全部保留且 digest 可验证；
2. 116 个训练点逐点误差不超过 20%；
3. 119 个原留出诊断点逐点误差不超过 25%；
4. 新 confirmation 的 102 个 zero-work 点逐点误差不超过 25%；
5. 17 个物理分域均有训练与 confirmation 覆盖；
6. 所有预测为正，三个系数满足约束；
7. 拟合只读取 zero-work 原训练点；
8. 未见物理分域 fail closed；
9. paired store 不参与 admission 拟合；
10. 最终 owner 继续推迟到 P3 可加性验证后确定。

正式产物应分开保存：

- v1 FAIL 分析，不覆盖；
- v2 模型与原数据诊断；
- confirmation manifest、原始采集索引和 v2 confirmation 验收；
- 每个物理分域的系数、训练范围、样本数和 digest；
- 失败点逐项表，不只保存汇总百分位。

## 6. 所有权和接入边界

v2 仍然只建模 CUPTI 可见的 zero-semantic-work device admission。它不是 phase cost，不进入
TileSight DAG，也不替代 TileSight 的计算、访存或调度模型。

当前证据已经排除“一次性常数”和“只在尾波出现的修正”这两种较窄形态，因为 admission 会随完整
wave 数继续增长。如果 P3 可加性 Gate 通过，预期 owner 是 adapter 侧最小的
`DeviceExecutionResidualBinding`：

```text
TileSight scheduled body
+ adapter device admission
= predicted CUPTI kernel activity
```

但本文不提前批准这个 owner。P3 必须用同一组 paired store 证明 TileSight 主体 cost 与 admission
可以相加，且 interaction residual 没有被再次做成一个常数。`kernel_launch_s`、small-tile adjustment、
adapter residual 和 host dispatch 只能有一个地方拥有同一份时间。

## 7. 实施顺序

1. 独立审阅本文，重点检查公式因果含义、留出污染和 owner 边界；
2. 生成并提交 confirmation manifest；
3. 实现 v2 分域约束拟合及 fail-closed lookup；
4. 用原 v1 数据生成 v2 诊断产物；
5. 在锁频 H200 上采集 confirmation；
6. 运行 P1 Gate；
7. P1 通过后进入 P3 paired additivity，不直接接入用户路径。

## 8. 独立审阅需要回答的问题

1. 按精确 occupancy/thread 物理分域是否保持了通用路径，还是形成了隐蔽的案例枚举？
2. `equivalent_capacity_waves + underfilled_amount` 是否有足够清晰的容量坐标含义？
3. 非负约束的处理是否足够明确、可复现？
4. 原留出集降为诊断集、另建 confirmation 集是否足以恢复独立验收？
5. confirmation 的六个 grid 位置能否有效覆盖部分波、完整波、开波边界和多波尾部？
6. P1 与 P3 owner 决策的边界是否仍然清楚？

## 9. 2026-09-04 正式确认结果

确认清单在测量前已经提交并冻结；v2 系数仍然只由原 v1 训练集拟合。锁频 H200 上完成了全部
204 个 confirmation case，其中 102 个是用于验收的 `zero_semantic_work` 点，另外 102 个严格配对的
`observable_store` 点只留给 P3 可加性检查。

| 数据集 | 点数 | 中位绝对相对误差 | P90 | 最大误差 | 超过阈值 |
|---|---:|---:|---:|---:|---:|
| 原训练集 | 116 | 0.606% | 3.217% | 6.226% | 0/116（阈值 20%） |
| 原留出诊断集 | 119 | 0.632% | 3.055% | 13.258% | 0/119（阈值 25%） |
| 新独立确认集 | 102 | 0.581% | 2.320% | 11.978% | 0/102（阈值 25%） |

17 个精确物理分域均成功拟合并得到新确认点覆盖；系数约束、设计矩阵 rank/condition-number、正值预测、
训练阈值和确认阈值全部通过。分析器退出码为 0，`all_acceptance_checks_passed=true`。因此 P1 v2 的
结论为 **PASS**。

三张 H200 并行采集期间，两个首次尝试分别受到外部 Python/GPU 进程干扰。按照冻结合同，这两个目录
整批排除，并分别使用全新目录重新采集；没有从失败目录拼接任何结果。三个最终索引各含 68/68 个
case，均 `complete=true`。

正式产物：

- [确认清单](manifests/h200-admission-confirmation-split-v1.json)
- [三个确认采集索引](manifests/h200-admission-confirmation-indexes/)
- [v2 正式验收结果](manifests/h200-admission-surface-analysis-v2-confirmed-20260904.json)

P1 只证明了 admission 曲面本身能够迁移，尚未决定产品 cost owner。下一步仍按原计划执行 P3：使用
同一批 paired store 检查 `TileSight scheduled body + admission` 是否能重建 CUPTI activity；只有可加性
通过后，才能冻结 `DeviceExecutionResidualBinding` 及其报告字段。

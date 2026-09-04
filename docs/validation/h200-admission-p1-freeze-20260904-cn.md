# H200 device admission P1 实验冻结记录

日期：2026-09-04

状态：正式锁频 CUPTI 采集已完成；预先冻结的 v1 模型未通过 Gate，P1 尚未验收。

## 目的

本实验用于识别 CUPTI kernel activity 中、semantic Work 为零时仍可见的 device admission。它替代
此前把 `minimal_observable_store` 完整时间误称为纯 wave boundary 的方法。

## 两个严格配对的 kernel body

- `zero_semantic_work`：CUDA kernel 只保留可审计的空执行体。编译后 SASS 必须没有 LDG/STG、
  LDS/STS、TMA、atomic 等数据访存指令；
- `observable_store`：完全相同的 grid、threads、dynamic shared-memory residency，只增加每 CTA
  thread 0 的一次 global int32 store。

Dynamic shared memory 只作为 launch resource 控制 occupancy。driver 在运行前调用 CUDA occupancy
API 搜索并验证实际 `resident_ctas_per_sm` 恰好等于冻结值。两个 body 使用相同 `pair_id`，但具有
不同 case identity。

## 覆盖范围

从 134 个正式 TileOps 编译产物中只读取 launch/resource facts，冻结 17 个实际出现的
`(resident_ctas_per_sm, threads_per_cta)` 组合：

```text
(1,8), (1,128), (1,256), (3,128),
(4,128), (4,256), (4,512),
(5,128), (5,256), (5,288),
(6,256), (7,128), (8,256),
(10,128), (12,128), (16,128), (32,32)
```

每个组合的训练 grid 覆盖 1、64、132、1/2/8/16 个 occupancy wave；留出 grid 覆盖 2、16、
wave−1、wave+1、1.5/4/12 waves。去重后共 470 个案例。训练/留出和 zero/store 配对均在任何
新的正式 CUPTI 时间产生前写入
[冻结清单](../manifests/h200-admission-calibration-split-v1.json)。

多 GPU 采集按 `pair_id` 分区，而不是按单个 case 分区；同一 zero/store 配对必须在同一张 GPU
上顺序测量。首次正式编排在产生可发布结果前发现采用了逐 case 分区，任务随即中止；该轮没有生成
`result.json`，其目录不作为证据。runner 已增加“配对不可跨分区”的回归测试，后续正式输出使用全新目录。

## 正式采集合同

- NVIDIA H200，sm_90a，132 SM；
- SM 1500 MHz，显存 3201 MHz；
- Nsight Systems/CUPTI Activity；不使用 CUDA event；
- 每案例预热 5 次、捕获 20 次，取中位数并保留全部实例；
- 捕获期间检查 GPU 时钟和外部进程；
- partition 启动前要求目标 GPU 连续空闲 60 秒；每个 case 继续检查时钟和外部进程，首次污染即停止该
  partition，并改用全新目录重跑；
- 保存 CUDA source、binary、完整 SASS、精确 symbol、launch signature、dynamic shared memory、
  occupancy、GPU UUID、Nsight 原始报告及摘要；
- zero-work SASS 出现数据访存、实际 residency 不匹配、时钟或进程隔离失败时 fail closed。

## 已完成的非正式 smoke

在正式清单冻结前只进行了 driver 可行性 smoke：H200 上 `grid=1, threads=256, residency=8` 的
zero-work CUPTI 中位数约 0.672 µs，paired store 约 0.736 µs；`residency=3, threads=128` 和
`residency=1, threads=8` 均能由 dynamic shared memory 精确实现。该 smoke 不进入拟合或验收。

完整 runner 又在非锁频 GPU 上执行一个案例，验证编译、SASS Gate、Nsight capture、精确 symbol、
20 个实例和结果摘要链路能够闭合；其时间同样不进入正式数据。

## P1 Gate

- 470 个正式案例全部 comparable；
- zero-work SASS 无数据访存，store SASS 有且只有声明的可观察 global store；
- 17 个 occupancy/thread 组合均精确实现；
- admission surface 只用 zero-work train 拟合，zero-work holdout 逐点不超过 25%；
- store 配对只用于随后检查 phase body 和 admission 的可加性，不参与 admission 拟合；
- 任何 interaction residual 原样报告，不裁零；
- 不读取 134 个 TileOps CUPTI duration。

## 预先冻结的分析形式

在任何正式时间进入本地仓库前，分析器固定为：只用 `zero_semantic_work` 训练点，以截距、每 CTA warp
数、每 SM 活跃 CTA 数、每 SM 活跃 warp 数和 residency-specific physical-wave 数做线性拟合。留出点
不参与求系数，只逐点检查 ±25%。`observable_store - zero_semantic_work` 只按同 GPU、同 run 的
`pair_id` 输出，不参与 admission 拟合，也不在 P1 提前选择最终 cost owner。若该固定形式未通过留出
Gate，必须原样报告并重新审阅模型形式，不能看过留出结果后静默换公式。

训练集按“一次性常数 → 常数加 underfilled-tail → 完整 grid/warp/wave 曲面”的顺序选择最简单形式；
前两种只有训练集逐点最大误差不超过 20% 才可选中。完整曲面仍使用上一段冻结的特征。25% 留出集只
验证已经选中的形式，不能促使分析器改选；pair additivity 验证前仍不冻结最终 cost owner。

## 实施测试

- 配对分区、连续空闲窗口和分析器定向测试：通过；
- 本地完整 Python suite：`806 passed, 78 skipped, 283 subtests passed`，耗时 436.26 秒；
- 唯一 warning 为既有 `TestEvidenceKind` pytest collection warning，与本轮实现无关。

## 正式采集与 v1 结论

15 个纳入证据的采集分片已经覆盖全部 470 个 case、235 个 zero/store pair 和 17 个物理配置。
所有结果均为 comparable；每个 pair 位于同一 GPU、同一 run。发生外部 GPU 进程污染或没有完成
连续空闲检查的尝试整批排除，没有把其中的部分结果混入正式索引。

正式环境为 NVIDIA H200、sm_90a、132 SM、SM 1500 MHz、显存 3201 MHz；证据来自两张同配置
H200，GPU UUID 和每个 run identity 都保存在索引及分析产物中。

预先冻结的 v1 公式选择了 `grid_warp_wave_surface`，但训练集和留出集各有一个点超过 25%：训练集
最大误差 27.49%，留出集最大误差 26.02%。因此 P1 v1 的结论是 **FAIL**，没有进入产品路径，也
没有冻结最终 cost owner。

失败原因、候选 v2 公式和新的独立确认实验见
[H200 device admission v2 设计补充](../h200-admission-v2-amendment-cn.md)。正式 v1 失败产物见
[h200-admission-surface-analysis-v1-20260904.json](../manifests/h200-admission-surface-analysis-v1-20260904.json)。

## v2 独立确认与 P1 最终结论

v1 失败后提出的 v2 不是在原留出集上继续调参后直接接受，而是先完成独立设计审阅，再在任何新时间
产生前冻结 204 个 confirmation case。它覆盖 17 个物理配置，每个配置包含六个新 grid 位置及严格
配对的 zero/store body；v2 系数仍然只读取原 v1 训练集。

三个最终采集分区各完成 68/68 个 case。采集期间发现的两个外部进程污染尝试均整批排除，并从全新
目录重跑，没有选择性保留其中的“好点”。正式分析结果如下：

| 数据集 | 点数 | 中位绝对相对误差 | P90 | 最大误差 | 超阈值点 |
|---|---:|---:|---:|---:|---:|
| 原训练集 | 116 | 0.606% | 3.217% | 6.226% | 0（20%） |
| 原留出诊断集 | 119 | 0.632% | 3.055% | 13.258% | 0（25%） |
| 新独立确认集 | 102 | 0.581% | 2.320% | 11.978% | 0（25%） |

17 个分域全部拟合成功，所有约束和逐点 Gate 通过；正式分析器退出码为 0。因此 **P1 v2 PASS**。
这只验收了 zero-semantic-work admission，不代表它已经接入正式预测，也不提前批准最终 cost owner。
102 个 paired store 结果继续留给 P3 可加性验证。

证据：

- [确认清单](../manifests/h200-admission-confirmation-split-v1.json)
- [确认采集索引](../manifests/h200-admission-confirmation-indexes/)
- [v2 正式验收产物](../manifests/h200-admission-surface-analysis-v2-confirmed-20260904.json)

# TileOps 全仓延迟误差修正方案 v2

> 状态：v0.3，待独立复审；复审通过前不修改性能模型。  
> 基线日期：2026-09-04。  
> 目标设备：锁频 NVIDIA H200，SM 1500 MHz，显存 3201 MHz。

## 1. 这一轮已经确认的事实

已有 CUPTI 测量覆盖 134 个能够产生完整 TileSight kernel 时间的 TileOps kernel。每个案例
都精确绑定到本次编译产物的 CUDA 函数名，预热 5 次、采样 20 次，比较 CUPTI kernel
activity 的中位数；没有使用 CUDA event。第一次受其他 GPU 进程影响的 13 个结果已作废，
通过两轮独立补测得到 134/134 个可比较结果。

当前模型代码为 `e47c69b5a8ea90ee823253a35520cdfadf825b5c`。用该提交从空编译缓存
重跑 191 个 kernel class 后，曾按 kernel class 将新预测与旧 CUPTI 证据连接，得到下面的
**暂定诊断结果**：

| 项目 | 数量 |
|---|---:|
| 可比较 | 134 |
| 误差不超过 25% | 5 |
| 误差超过 25% | 129 |
| 超限低估 | 126 |
| 超限高估 | 3 |

这组数字不能作为正式跨版本比较。旧 CUPTI 记录保存了精确编译产物身份，新模型扫描也保存了
test 参数、kernel 配置和 TIR 摘要，但旧工具没有用一个独立于预测版本的 workload 身份连接
两者。只按 kernel class 连接，无法排除测试参数或编译入口漂移。已有 CUPTI 数据继续作为旧
版本的测量证据保存；完成第 2.4 节的身份合同后，使用当前预测重新运行正式 CUPTI 测量，才
发布新的正式误差表。

暂定连接所显示的改善（需要用稳定 workload 身份重测确认）：

- GQA：52.133 µs 降到 16.943 µs；CUPTI 为 18.400 µs，误差 −7.9%。
- GroupedGemm：194351.983 µs 降到 3074.315 µs；原先的 64 倍访存重复投影已经消失。
- 编译产物资源上限已接入。当前只有 12 个案例的驻留上限仍为 1 CTA/SM，不再是全仓统一
  回退到 1。

仍然存在的问题：

- 129 个超限案例中有 118 个模型值小于 2 µs。现有定标主要保留吞吐斜率，没有完整表达
  少量 CTA 的设备侧执行下限和 phase 完成延迟。
- GroupedGemm 仍预测 3074.315 µs，CUPTI 为 1437.266 µs，高估 113.9%。重复次数已正确，
  下一步应查跨 CTA 数据复用、内存层级和单 CTA 周期成本。
- Sinusoidal 高估 167.9%，需要把可证明的谓词有效域同时投影到计算量和访存量。
- GeluTanhAndMul 高估 61.6%，需要检查 SFU 依赖链的有效操作数和单位成本。
- GEMM、卷积、归约、池化、递推和不规则 gather 各有不同缺口，不能用一个统一常数修补。

逐案例数据和初步分析见
[暂定基线分析](validation/tileops-model-cupti-provisional-analysis-20260904-cn.md)。该报告用于形成待
验证假设，不是正式验收结果。

## 2. 不变的边界

### 2.1 性能模型不能读取 kernel 类名

TileOps 目录名和 kernel 类名只用于报告定位。模型分派只能读取：

- phase 的工作类型和依赖；
- 计算量、访存量和地址形式；
- 循环次数、谓词有效域和周期区域；
- grid、线程数、编译资源和 CTA 驻留上限；
- 版本化定标项及其适用范围。

不得添加 `if kernel_name == ...` 一类规则。

### 2.2 定标集与验收集必须分开

134 个 TileOps 案例已经暴露结果，因此只能用于诊断和回归，不能参与拟合或充当未见验收集。新增定标使用独立
microbenchmark；每一类定标在测量前冻结训练点和留出验证点。若根据留出结果修改模型，该批
留出点立即作废并换一批新点。

### 2.3 成本只在一个位置计费

需要分别保留：

1. phase 完成延迟；
2. 资源服务时间；
3. 单个执行波的设备侧固定边界；
4. 首轮、稳态、排空和末处理；
5. wave 数和最后一波。

同一个成本不能同时写进 phase 启动项、TileSight 小任务设置和完整 kernel 常数。

成本也不能用简单加法拼接。当前 `CostComposer` 对单个 phase 的语义是：

```text
phase_duration = max(
    completion_latency,
    max(resource_offset + resource_service)
)

scheduled_body = TileSightSchedule(
    phase_duration,
    phase_dependencies,
    resource_order
)

kernel_body = GridWaveCompose(
    scheduled_body,
    work_units,
    CTA_residency,
    wave_boundaries
)
```

`completion_latency` 是一个操作从发出到结果可被依赖者使用的延迟；`resource_service` 是它
占用 tensor、CUDA、SFU、TMA 或内存资源的服务时间。两者由 TileSight 的依赖和资源约束共同
调度，不能再把二者相加一次。设备侧 wave 边界与 phase 成本分开保存；`underfilled_admission_s`
只允许在未占满一波时计一次，`fixed_load_latency_s` 只属于能够证明的 load phase。如果独立
实验表明完整 wave 仍有无法归因到 phase 的固定边界，先提出最小的 per-wave boundary 接口，
不能把它塞进任意 phase。

### 2.4 三种身份必须分开

正式测量和跨模型版本比较使用三种不同身份：

```text
StableWorkloadIdentity
  kernel 定位名、test id、resolved specialization、kernel config、
  调用参数签名、semantic/TIR digest、GPU target

PredictionIdentity
  StableWorkloadIdentity digest、adapter/TileSight/calibration revision、
  model request digest

MeasurementEvidenceIdentity
  StableWorkloadIdentity digest、CompiledKernelIdentity、精确 CUDA symbol、
  launch signature、GPU UUID、CUPTI measurement contract、run digest
```

kernel 名只是定位字段，不是模型分派依据。调用参数签名至少保留 tensor shape、dtype、layout/
stride 和非 tensor 标量。捕获插件必须在启动 CUPTI 前重新计算 kernel config、调用参数签名和
TIR digest，并与 `StableWorkloadIdentity` 完全相等；随后再记录 PrimFunc、device source、host
source 和 launch signature 的编译身份。缺字段、不相等或重复身份都 fail closed，不允许按类名
回退连接。

三种 v1 schema 都使用字段排序、UTF-8、无多余空白的 canonical JSON；`identity_digest` 是删除
该字段后整个 payload 的 SHA-256。validator 必须检查 schema version、全部必需字段、未知字段、
嵌套字段类型并重新计算摘要。正式路径比较 canonical payload；摘要只用于索引。缺字段、摘要
篡改、相同摘要但 payload 不同、config/call/TIR 任一不同都必须拒绝。

正式跨版本比较资格严格定义为：

```text
stable workload exact join
AND prediction identity 与当前 model request 一致
AND measurement identity 与实际 compiled symbol / launch signature 一致
AND CUPTI measurement contract 正式有效
```

缺少任一身份只允许生成 `provisional` 诊断；身份存在但内容、关联摘要或编译事实不一致则直接
报错，不生成比较结果。

validator 不能只验证三种 identity 彼此一致，还必须绑定到外部事实：

- stable identity 的 class/test/config/call/specialization/TIR 分别与模型 observation 和运行时
  capture metadata 核对，GPU target 与模型环境和 compiled target 核对；
- prediction identity 的 adapter revision、TileSight revision/source digest、calibration digest
  与 model shard 的环境清单核对；
- measurement identity 的 GPU UUID、measurement-contract digest、run digest 与 CUPTI summary
  的 immutable run identity 核对；compiled identity、CUDA symbol 和 launch signature 与该 case
  的实际测量行核对。

权威环境字段缺失时保持 `provisional`；字段存在但值冲突时 fail closed。

### 2.5 三类数据集的用途不同

- `official_regression_inventory`：已经看过结果的 134 个 TileOps 案例。允许用于定位问题和
  回归，不能证明对未见规模的泛化能力。
- `calibration_split`：独立 microbenchmark 的训练点和留出点，用于建立 primitive cost。
- `scale_acceptance_inventory`：每种主要 workload 的冻结 3×3 尺度矩阵。必须在拟合前冻结，
  最终揭盲；一旦根据其误差修改模型，这批点作废并轮换。

正式结论必须同时报告“官方回归是否通过”和“未见尺度验收是否通过”，不能把前者称为后者。

## 3. 在拟合前冻结回归与验收清单

验证由回归清单和真正的未见验收清单组成。

### 3.1 官方回归清单

保留本轮 134 个官方案例。为每个案例重新生成第 2.4 节的三种身份并重新测量。后续不得因为
误差过大删除案例或改成“不支持”。这份清单的正式名称为 `official_regression_inventory`。

### 3.2 小、中、大规模清单

当前 134 个案例在全仓总体上包含 45 个小输入、45 个中输入和 44 个大输入，但只是边际分布，
不能证明同一种 workload 同时覆盖了不同单 CTA 工作量和不同 grid 状态。最终必须为每一种
主要 workload 冻结完整的 3×3 交叉矩阵：

| 主要工作 | grid 三档 | 单 CTA 工作量三档 | 必需格子 |
|---|---|---|---:|
| 普通逐元素计算 | 未占满 / 恰好一整波 / 多波 | 小 / 中 / 大 | 9 |
| 归约与同步 | 未占满 / 恰好一整波 / 多波 | 小 / 中 / 大 | 9 |
| 普通合并读写 | 未占满 / 恰好一整波 / 多波 | 小 / 中 / 大 | 9 |
| TMA 搬运 | 未占满 / 恰好一整波 / 多波 | 小 / 中 / 大 | 9 |
| SFU 依赖链 | 未占满 / 恰好一整波 / 多波 | 小 / 中 / 大 | 9 |
| WGMMA | 未占满 / 恰好一整波 / 多波 | 小 / 中 / 大 | 9 |
| 复合 DAG | 未占满 / 恰好一整波 / 多波 | 小 / 中 / 大 | 9 |

单 CTA 工作量的分档必须从语义 Work 中机械计算，不能看 CUPTI 结果后人工贴标签：

| workload | 分档量 |
|---|---|
| 普通逐元素计算 | 每个 active CTA 的 logical arithmetic operation count |
| 归约与同步 | 每个 active CTA 的 reduced element count |
| 普通合并读写 | 每个 active CTA 的 logical bytes |
| TMA 搬运 | 每个 active CTA 的 TMA logical bytes |
| SFU 依赖链 | 每个 active CTA 最长依赖路径上的 SFU operation count |
| WGMMA | 每个 active CTA 的 tensor FLOPs |
| 复合 DAG | 在冻结清单中预先声明一个 constituent workload 的上述分档量，并同时保存完整 WorkVector；不得根据误差更换主分档量 |

对每种 workload 先枚举现有参数点，按其分档量排序；取最小值为 S、中位位置的不同值为 M、
最大值为 L。若不足三个不同值，则在看任何新 CUPTI 误差前补参数点；结构上无法产生三个不同
值时，才允许预登记 N/A。grid 三档必须在每个 S/M/L 档内分别构造，因此是九个交叉格，不是
三个工作量点加三个 grid 点。`scale_acceptance_inventory` 保存原始 Work、分档量、排序候选、
选中理由和摘要，gate 可以不依赖人工判断重算 S/M/L。

优先使用 TileOps 已有参数化测试；缺少的格子通过同一个 TileOps kernel builder 增加新的参数点，
不改 kernel 实现。这里的“一整波”以该案例实际的 `SM count × resident CTA/SM` 为准。确实
不允许某个格子的 workload，必须在看误差前用结构证据标为“不适用”；不得因为某格误差大
而事后标记。

该清单先冻结 ID、参数、来源和摘要，再开始任何新定标。

## 4. 实施阶段

### Stage D0：冻结验收与定标清单

实现：

1. 实现并冻结 `StableWorkloadIdentity`、`PredictionIdentity` 和
   `MeasurementEvidenceIdentity` schema；旧的、混入 model request digest 的 case identity
   只用于读取历史证据，不再参与跨版本连接。
2. 生成 `official_regression_inventory`，绑定现有 134 个案例。
3. 生成 `scale_acceptance_inventory`，逐 workload 覆盖第 3.2 节全部 3×3 格子。
4. 生成独立 `calibration_split`，列明训练点和留出点，并证明不含任何验收案例。
5. 三份清单均保存稳定摘要；后续结果只能附加，不能原地换案例。

Gate：

- 134 个全仓回归案例一个不少，且每个都有可重建的三层身份；
- 七种主要工作逐类具有 9 个交叉格，或有预先登记的“不适用”证据；
- 定标与未见验收的 `StableWorkloadIdentity` 交集为零；
- 捕获时的 config、call signature、TIR digest 与冻结 workload 身份完全相等；
- 清单在任何新 microbenchmark 结果产生前提交。

### Stage D1：测量设备侧执行下限

目的不是测 CUDA host launch 时间，而是测 CUPTI kernel activity 中，吞吐模型无法表达的短任务
执行边界。

使用独立 TileLang microbenchmark，至少扫：

- active CTA：1、2、4、8、16、32、64、132；
- threads/CTA：32、64、128、256；
- 空/最小计算、普通读写、TMA、归约与 barrier、SFU 链、WGMMA；
- 驻留上限：1、2、4、8 及硬件允许的最大值；
- 未占满一波、一整波、多波和最后一波。

每个点沿用正式 CUPTI 合同：锁频、精确函数名、5 次预热、20 次不重叠地址采样、捕获期间
监控其他 GPU 进程。不能用一个总截距同时代表所有成本。使用三组相互隔离的实验：

1. 空 kernel / 最小 skeleton 扫 active CTA、线程数和驻留，识别设备侧 wave boundary；
2. 固定资源需求、改变依赖链长度，识别 phase completion latency；
3. 足够多的独立工作使资源饱和，识别 resource service slope。

最终组合遵守第 2.3 节的调度语义：

```text
phase duration = max(completion latency, resource service end)
scheduled body = TileSight dependency/resource schedule(phases)
kernel body = grid/wave composition(scheduled body) + separately owned boundary
```

Gate：

- 留出 microbenchmark 的整个预测范围位于 CUPTI 中位数的 ±25% 内；
- boundary、completion 和 service 有各自的原始样本、拟合式、置信区间和摘要；
- 不读取任何 TileOps 验收时间。

### Stage D2：接入现有接口

现有接口已经足以承载大部分结果：

- phase 的 `completion_latency` 承载经独立测量的 phase 完成延迟；同一 phase 与
  `resource_service` 按 `max`/resource schedule 组合，不直接相加；
- phase 的 `resource_service` 继续承载吞吐需求；
- TileSight `SmallTileLatencyConfig.underfilled_admission_s` 承载未占满一波时、每个 kernel 只计
  一次的设备侧波次边界；
- `underfilled_efficiency` 只在独立数据证明存在利用率曲线时使用；
- `fixed_load_latency_s` 只用于明确的 load phase，不得借名字给任意计算 phase 加时间。

如果完整 wave 也存在独立的每 wave 固定成本，且不能因果归到任何 phase，则提出最小的
per-wave boundary 接口；不得通过虚构 phase completion latency 绕过接口缺口。

Gate：

- 报告能逐项显示每个成本来自哪条定标证据；
- 把任一项关闭后，数值变化等于该项声明的组合语义；
- GQA 和当前已通过的四个案例不倒退到 25% 之外。

### Stage E：有效域和地址事务

实现两个相互独立的投影：

1. `EffectiveDomainProjector`：用可证明的谓词限制有效元素数，并同时作用于计算量和访存量；
2. `MemoryTransactionProjector`：区分连续、固定步长和 gather/unknown。连续访问按合并事务，
   固定步长按事务放大，gather/unknown 在缺少定标时给范围。

Gate：

- Sinusoidal 的有效写入域、计算量和访存量一致，不通过类名识别；
- Engram 不再把 gather 静默当作理想连续访问；
- 不能证明的地址不输出伪精确点值。

### Stage F1：复合与矩阵计算剩余问题

1. GroupedGemm：审计 cache 模块对 A/B tile 的跨 CTA 复用、实际内存层级和 periodic phase
   成本上下文；不得再次改已经正确的 K-loop 次数。
2. GEMM/卷积：从 DAG 和新 phase 完成延迟计算首轮、排空和末处理，不测完整验收 kernel 作为
   常数。
3. GQA：冻结当前 periodic/native 上下文转换作为回归，确保完整 kernel 仍在 ±25%。

Gate：GroupedGemm、普通 GEMM、五个卷积和 GQA 的全仓案例全部在 ±25% 内。

### Stage F2：归约、SFU、递推和多波组合

1. reduction/pool：使用独立的 reduction/barrier 完成延迟和吞吐定标；
2. SFU：按操作组合、依赖链长度、线程数和 active CTA 匹配定标，不按函数名枚举；
3. recurrence/mamba：用依赖链事实选择完成延迟；
4. 多 wave：检查每波 phase 完成延迟、驻留并发和最后一波，禁止统一乘系数。

Gate：对应的全仓案例和冻结规模案例逐项在 ±25% 内；不是只要求组平均合格。

### Stage G：正式全量验收

从空 TileLang 编译缓存重跑：

1. 191-class 模型能力扫描；
2. `official_regression_inventory` 的 134 个 CUPTI 案例；
3. 最终揭盲 `scale_acceptance_inventory` 的逐 workload 3×3 案例；
4. 独立 microbenchmark 留出集；
5. CPU 全量测试、wheel 安装测试和正式用户入口测试。

最终 Gate：

- 官方回归和未见尺度验收中的每一个支持点，绝对相对误差均不超过 25%；
- 范围预测必须整体落在 `[0.75 × CUPTI, 1.25 × CUPTI]` 内；
- 不可比较案例为 0；
- 不允许在看到最终误差后删除案例、改变阈值或改用 CUDA event；
- 原始样本、环境、参数、模型请求、编译产物身份和摘要均可追溯。

## 5. 审阅需要重点确认的问题

1. 三层身份能否在 prediction、runtime capture 和跨版本 join 三个边界上 fail closed；
2. `underfilled_admission_s` 是否只承担一次未占满波次边界，避免与 phase 启动项重复；
3. 若完整 wave 存在独立固定边界，是否确实需要最小 per-wave API；
4. GroupedGemm 剩余高估是否首先应归到 cache/内存层级，而不是继续调整循环次数；
5. 每种 workload 的完整 3×3 矩阵是否足以检验尺度泛化；
6. Stage F1/F2 的 Gate 是否严格到逐案例，而非组平均。

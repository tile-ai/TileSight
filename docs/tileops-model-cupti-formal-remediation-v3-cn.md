# TileOps 全仓模型误差系统修正方案 v3

> 状态：v0.2，独立审阅 `DESIGN PASS`；可以进入 P1 实施。
>
> 冻结基线：adapter `d51560c`，TileOps `95ba6cae`，TileSight source SHA-256
> `5b976b62fb2d4041094512d4594429bfe95aa7925c0ca9c0de18d22f2f7d0316`。
>
> 目标设备：NVIDIA H200，132 SM，SM 1500 MHz，显存 3201 MHz。

## 1. 方案要解决什么问题

正式全仓实验已经证明：从 TileLang 语义树建立通用 DAG、调用 TileSight 并得到完整 kernel
时间的链路能够执行，但当前 cost 和完整 grid 组合还不够准确。134 个冻结案例全部完成模型与
CUPTI 精确关联，只有 5 个案例的绝对相对误差不超过 25%，129 个超限。

这一轮不能按 kernel 名加修正系数。需要把缺失的成本分成可以独立测量、可以由 IR/编译事实
选择、可以由 TileSight 调度的几层，然后逐层接入：

```text
TileLang semantic facts
  → Work + dependency + periodic/finite structure
  → independently calibrated phase completion/resource service
  → TileSight DAG scheduling and native grid/wave composition
  → independently identified CUPTI-visible device admission/residual (if non-zero)
  → predicted CUPTI kernel activity duration
```

目标不是把 134 个时间拟合进去，而是用独立 microbenchmark 建立通用成本；134 个案例只用于
回归和验收。最终每一个受支持案例都必须落在 CUPTI 中位数的 ±25%，不能用组平均掩盖个别
失败。

## 2. 已冻结的正式事实

### 2.1 测量合同

正式记录位于：

- [逐案例 CUPTI 基线 JSON](manifests/tileops-cupti-formal-baseline-v2-20260904.json)
- [逐案例模型/CUPTI 分析 JSON](manifests/tileops-model-cupti-formal-analysis-v2-20260904.json)
- [便于人工阅读的正式报告](validation/tileops-model-cupti-formal-analysis-v2-20260904-cn.md)

测量条件为：

- 从空 TileLang 编译缓存编译；
- 通过 stable semantic entry identity 和 specialization identity 连接模型进程与测量进程；
- 通过实际编译产物的精确 CUDA symbol 捕获目标 kernel；
- CUPTI Activity 由 Nsight Systems 2025.6.3 采集，不使用 CUDA event；
- 每个案例预热 5 次，使用不重叠输入地址捕获 20 次，比较中位数，同时保存 P10/P90、均值、
  标准差和每次实例；
- CUPTI 时间只含 GPU kernel activity，不含 Python、CPU 提交和 host dispatch；
- 捕获期间每 0.2 秒监控 GPU；输入内存预算 16 GiB；
- 设备 GPU UUID 为 `GPU-777ba55d-d138-d53a-4036-ffeba650c10f`；
- 134/134 个案例的 workload、prediction、measurement 和 compiled artifact 身份全部验证通过。

这 134 个案例在仓库范围内包含 45 个 small、45 个 medium 和 44 个 large。它们覆盖不同
kernel，但不能替代同一 workload 的 3×3 尺度留出集；后者仍用于最终泛化验收。

### 2.2 正式结果

| 项目 | 数量 |
|---|---:|
| 正式可比较案例 | 134 |
| 绝对相对误差不超过 25% | 5 |
| 绝对相对误差超过 25% | 129 |
| 模型低估 | 131 |
| 模型高估 | 3 |

原始误差的形态说明，最大公共缺口发生在短 kernel：很多模型值只有几十 ns，而 CUPTI kernel
activity 已接近或超过 1 µs。但存在 GroupedGemm、Sinusoidal、GELU 组合等高估案例，因此
不能给所有 kernel 加一个经验常数。

### 2.3 最小 skeleton 曲面的反事实审计

已有 H200 microbenchmark 使用 `minimal_observable_store` 扫描 grid、线程数和 residency，训练集
84 点、未参与拟合的留出集 24 点；对**完整最小 skeleton activity 曲面**而言，留出集最大误差
19.67%，全部不超过 25%。正式模型结果与该曲面的只读反事实见：

- [逐案例反事实 JSON](manifests/tileops-formal-residual-audit-v1-20260904.json)
- [逐案例人工报告](validation/tileops-formal-residual-audit-v1-20260904-cn.md)

该 skeleton 每 CTA 执行 shared store/load 和一次 global store。当前拟合没有扣除这些 phase 的
completion/service，所以它不是纯 device boundary，也不能直接接入正式模型。反事实只用于判断
误差尺度，其公式是：

```text
diagnostic_candidate_duration
  = frozen_tilesight_kernel_body
  + raw_minimal_skeleton_surface(grid, residency)
```

其中 active CTA 来自编译产物的物理 grid，不能用 TileSight 的逻辑 work-unit 数代替。结果为：

| 项目 | 数量 |
|---|---:|
| 驻留配置位于当前 1/2/4/8 raw-skeleton 曲面域 | 102 |
| 驻留配置在当前 raw-skeleton 曲面域外 | 32 |
| 域内反事实进入 ±25% | 65（含原本通过的 5 个） |
| 域内反事实仍超限 | 37 |

这个筛查表明 60 个原始失败的缺口与最小 kernel 的设备时间同量级，应优先分解；它不证明
“加上 raw 曲面”就是正确修复。正式接入前必须把一次性设备项、shared/global store service 和
每波执行项分开，并通过新的留出集验证。

当前定标域外的 residency 分布为：3×4、5×4、6×6、7×3、10×2、12×1、16×9、32×3。
不允许按最近的 1/2/4/8 点插值后宣称通过。

### 2.4 下一项证据，而不是预设根因

对全部 134 个案例已经机械生成下一项证据需求：

| 下一项证据 | 数量 |
|---|---:|
| 原始对照已在 ±25% | 5 |
| 加 raw skeleton 曲面后进入 ±25% 的筛查候选 | 60 |
| raw skeleton residency 域缺口 | 32 |
| native top phase 含 memory、需 skeleton 分解后复查 | 15 |
| native top phase 含 contraction、需 skeleton 分解后复查 | 4 |
| native top phase 含 SFU、需 skeleton 分解后复查 | 5 |
| native top phase 含 reduction、需 skeleton 分解后复查 | 2 |
| native top phase 为其他类型、需 skeleton 分解后复查 | 2 |
| raw skeleton 反事实 overshoot、必须先分解 | 9 |

这张表只决定下一项实验，不把 phase 类型自动当作根因。分类只读取正式 native request 中已选中
的 top timing contexts，不再合并 periodic 等其他 request。7 个原模型低估案例在加 raw 曲面后
变成高估，也统一标成“overshoot requires decomposition”，不能误称 work/schedule 高估。每个
原始超限案例、物理 grid、residency、反事实时间和下一项证据都已列入反事实人工报告。

## 3. 成本边界和接口决策

### 3.1 TileSight 负责什么

TileSight 继续负责：

- phase dependency；
- resource order；
- periodic DAG 的 II；
- finite prefix/body/drain 的调度；
- CTA body 在 grid 和 tail wave 上的组合。

adapter 不复制 TileSight 的 DAG scheduler，也不根据 kernel family 选择调度公式。

### 3.2 adapter 负责什么

adapter 负责把可审计事实投影为 TileSight 输入，并在比较层明确区分四个量：

```text
TileSight kernel_body_s          # phase/DAG/grid 组合
CUPTI-visible admission_surface # zero-semantic-work kernel activity
TileSight host_dispatch_s        # CPU/host 项，CUPTI 比较必须为 0
interaction_residual             # 只用于检查 body + admission 的可加性，不是 cost owner
```

当前 raw skeleton 曲面尚未识别 admission，因此 `DeviceWaveBoundaryBinding` **不是已批准接口**。
先完成零语义工作、phase cost 定标和 paired 可加性检查，再根据 admission surface 形态选择唯一
owner：

1. admission 只有一次性 intercept：复用 TileSight `kernel_launch_s`，正式比较改用 `total_s`，并将
   它明确定义为 CUPTI-visible device admission；
2. admission 只有 underfilled-tail 差异：使用 TileSight small-tile 的对应字段；
3. admission 仍随 launched CTA/full wave/tail wave 改变：新增最小的 adapter-owned
   `DeviceExecutionResidualBinding`，但只有在 admission 留出和 paired interaction gate 均通过后
   才能冻结字段。

无论选择哪条路，报告必须独立显示：

```text
tilesight_scheduled_body_s
tilesight_launch_or_device_admission_s
adapter_device_residual_s
host_dispatch_s
predicted_cupti_activity_s
```

### 3.3 为什么不能只用 TileSight 的 small-tile 字段

当前 `SmallTileLatencyConfig` 可以表达 load phase、固定 load latency、outstanding credit、
`underfilled_admission_s` 和 `underfilled_efficiency`。其中 underfilled 修正只应用于 tail wave。

raw skeleton 曲面观察到：

- 每个 kernel 一次的 intercept；
- 随 active physical CTA 变化的成本；
- 完整 wave 和 tail wave 都存在的 residency-specific 成本。

但这三项当前混有 skeleton store/service，不能直接解释为边界。正式所有权冻结为：

- `kernel_body_s` 拥有所有 phase completion、resource service、full/tail wave 组合；
- `small_tile` 若启用，只拥有已经独立定标的 underfilled-tail adjustment；
- `kernel_launch_s` 若启用，只拥有一次性 CUPTI-visible device admission；
- `host_dispatch_s=0`，不进入 CUPTI activity 比较；
- adapter residual 只有在扣除前三者后仍显著非零时才能存在。

同一个请求中，若 `small_tile`、`kernel_launch_s` 和 adapter residual 的 calibration 声明覆盖同一
cost owner，必须拒绝，不能累加。当前正式入口继续令三项为中性，直到相应新定标通过。

### 3.4 physical CTA、空间 work 和 persistent loop

四个量分别记录，不能互换：

```text
launched_physical_ctas       # 编译产物 GrdX × GrdY × GrdZ
logical_work_units           # TileSight native 空间 executor 的总 work units
active_work_units_per_wave   # 单波参与的 logical units
active_physical_ctas_per_wave
```

当前 134 个正式案例中，`launched_physical_ctas == logical_work_units` 全部成立；之前报告中的 12 个
“不相等”来自把 `active_work_units_per_wave` 错写成总 work units，已更正。

对 persistent kernel，v3 选择以下合同，不新增第二套空间 executor：

- 实际 launch 的 persistent programs 作为 native spatial work grid；
- CTA 内部处理多个 semantic tiles 的循环留在该 CTA 的 periodic/finite DAG body；
- 设备 admission/residual 只按 launched physical CTA 计一次，不乘内部迭代数；
- 无法证明内部 work assignment 或 trip count 时返回 cost incomplete。

未来确实出现一个 physical program 对多个无法纳入 CTA body 的空间 work unit 时，再独立设计
persistent-aware spatial executor；当前 134 案例和 synthetic test 不能假装已经验证该路径。

### 3.5 phase completion 和 resource service 不混为一个数

对 phase `p`：

```text
duration(p) = max(
    completion_latency(p),
    max(resource_offset(p,r) + resource_service(p,r))
)
```

- completion latency：结果何时可被依赖者使用；用去除设备 residual 后的依赖链斜率定标；
- resource service：资源被占用多久；用去除设备 residual、足量独立工作饱和资源后的斜率定标；
- 二者由 TileSight dependency/resource scheduler 组合，不能先相加成 phase 时间再交给 TileSight。

定标键只来自已有 Work/phase 事实，例如 dtype、work amount、operation histogram、dependency
chain、threads、transfer engine、address class、reduction width 和 contraction shape。禁止包含
TileOps kernel 类名。

可识别性要求：completion sweep 必须保持 resource demand 不变；service sweep 必须具有足够独立
工作，证明结果不由最长 dependency chain 决定；sweep 的截距只能归设备 residual，不能又进入
phase cost。出现负 residual 时必须报告并停止，不能裁成 0。

### 3.6 数据适用域必须 fail closed

每条定标必须声明：GPU target、频率、work kind、dtype/shape、线程数或向量化条件、residency、
训练范围和留出范围。正式点预测只有三种状态：

- `calibrated`：在适用域内；
- `bounded`：只能由相邻、已验证的范围给上下界；
- `unsupported`：不能输出伪精确点值。

正式 134 案例不得因为修正困难从 supported 改成 unsupported。这里的 fail closed 只约束新
输入和真正超出定标/语义能力的情况。

## 4. 实施阶段和 Gate

### Stage P0：冻结本方案和诊断证据

交付：

- 提交正式基线、反事实分析工具、JSON/CSV/Markdown；
- 冻结 v3 的成本边界、字段和 Gate；
- 独立 session 审阅通过前不改模型。

Gate：

- 134 个 stable workload identity 一个不少；
- 正式基线摘要和 raw skeleton 曲面摘要可重算；
- 129 个超限案例全部有逐项记录；
- 反事实工具明确声明 `modifies_model=false`。

### Stage P1：冻结零工作/配对识别实验

现有 `minimal_observable_store` 结果保留为 raw activity 曲面，不再叫 deployable boundary。新增两类
独立实验：

1. zero-semantic-work control：kernel symbol 和 launch 保留，但 semantic Work 为零；occupancy 由
   launch attribute 或 dynamic shared memory 控制，保存 CUDA/SASS 证明没有 shared/global data
   service；若 TileLang 无法稳定生成，则允许用同一 CUDA toolchain 的最小 CUDA kernel测 H200
   device admission；
2. paired skeleton：在完全相同 grid/thread/residency 下测 zero-work 与 observable-store，证明
   两者差值可由随后定标的 store completion/service 解释。

在看新 CUPTI 结果前，冻结正式案例出现的 residency：

```text
1, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32
```

每个 residency 覆盖 underfilled、one-full-wave、multi-wave 和 tail；训练/留出分开。不能实现的
点保存编译资源证据，再改用经独立留出验证的连续 occupancy 模型。

Gate：

- zero-work 的 semantic Work、CUDA/SASS 和 occupancy 控制均可审计；
- raw observable-store activity 不进入任何生产 cost；
- target 必须同时匹配 GPU SKU、sm_90a、132 SM、SM 1500 MHz、显存 3201 MHz；
- 训练/留出和 paired 两种 body 在身份上分离；
- 负 residual 原样报错，不裁零；
- 不读取 TileOps CUPTI 时间。

### Stage P2：冻结并测量 phase completion/resource service

先冻结 workload 单位，再测量。建议最小集合为：

| work | completion 实验的自变量 | service 实验的自变量 |
|---|---|---|
| pointwise CUDA | 最长标量依赖链步数 | 每 CTA 独立 arithmetic op 数 |
| SFU | 最长依赖链上的 SFU op 数 | 每 CTA 独立 SFU op 数 |
| coalesced LD/ST | load-to-use 依赖链及 bytes | 每 CTA logical/transaction bytes |
| TMA | 有 wait/use 依赖的有序 TMA bytes | 足量独立 TMA bytes |
| reduction/barrier | 有序 reduction 元素数和 barrier 层数 | 独立 reduction 元素数 |
| WGMMA | dependent K extent | 独立 tensor FLOPs |

每种实验必须保存 primitive Work、threads、dtype、vectorization、地址类别、资源、训练点、留出点、
CUPTI 原始样本和摘要。每个 primitive CUPTI 时间先扣除 P1 中同 grid/thread/residency 的 zero-work
device admission；也可以使用严格配对差值使边界相消。依赖链实验不能拿完整 TileOps phase 或
完整 kernel 计时作为定标常数。

Gate：

- 每类 workload 的 completion 和 service 都有不同的 schema 字段和 provenance；
- completion sweep 的 resource demand 保持不变，service sweep 有证据证明不由最长依赖链决定；
- 所有留出 microbenchmark 逐点在 ±25%；
- sweep 截距只归 P1 device admission，不同时进入 phase cost；
- 同一事实不能同时匹配两条互斥定标；
- 选择器不读取 kernel/family 名称。

### Stage P3：识别 admission surface、验证可加性并冻结唯一 owner

P1 的 zero-semantic-work control 本身定义外部设备项：

```text
admission_surface(grid, threads, residency)
  = CUPTI_zero_semantic_work_activity

interaction_residual
  = CUPTI_observable_skeleton_activity
  - TileSight_scheduled_skeleton_body
  - admission_surface(same grid, threads, residency)
```

训练集用于选择 admission surface 的形态，留出集只验收。根据 **admission surface** 而不是已经
扣除 admission 后的 interaction residual，冻结且只冻结一种所有权：

- admission 统计上为零：不新增接口；
- admission 只有一次性常数：复用 `kernel_launch_s`，`host_dispatch_s=0`，正式比较使用 TileSight
  `total_s`；
- admission 只在 underfilled tail 上变化：使用已存在的 small-tile 字段，其余外部项保持中性；
- admission 随 launched CTA/full/tail wave 改变：新增最小 `DeviceExecutionResidualBinding`，同时保持
  `kernel_launch_s=0`、`host_dispatch_s=0`，未独立定标的 small-tile adjustment 为中性。

`interaction_residual` 不拥有 admission。它原则上应与 0 一致；若显著非零，说明 P2 phase cost、
additivity 或 skeleton 语义仍未闭合，必须回到相应层处理，不能再创建一个无因果含义的常数。

Gate：

- admission surface 只由 zero-semantic-work activity 拟合；observable-store raw activity 不能直接
  成为 external device term；
- interaction residual 的置信区间包含 0，且 `TileSight body + admission surface` 对 paired
  skeleton 留出点逐点在 ±25%；显著正负 residual 都原样报告；
- 所有留出点逐点在 ±25%；
- residency 1/3/4/5/6/7/8/10/12/16/32 全部在适用域，或由经审阅留出通过的统一模型覆盖；
- cost-owner matrix 证明 phase、small-tile、kernel launch、adapter residual、host dispatch 不重叠，
  并证明 admission surface 没有在 subtraction 后丢失；
- 冲突配置必须拒绝；关闭新 owner 时精确恢复冻结 TileSight 结果。

### Stage P4：将 phase cost 和已识别设备项接入正式路径

把 P2 的 completion/service 绑定到已经存在的 Work 和 ResolvedScheduleGraph，再调用 TileSight；
按 P3 唯一 owner 组合 CUPTI-visible device 项。不重建第二套 phase tree。

Gate：

- 每个 phase 报告 work digest、匹配的 calibration ID、completion、resource service、适用域和
  TileSight timing context；
- 报告同时列出 launched physical CTAs、logical work units、active work units/physical CTAs per
  wave；正式实现的 active physical CTA/波必须由 TileSight native result 返回，不能长期使用
  `min(grid, wave_capacity)` 推算；当前诊断报告只在 134/134 ordinary CTA 一一对应事实下明确标成
  derived；
- persistent CTA 内部迭代只进入 DAG body，设备项不得乘内部 logical iteration；
- 基于接入后的正式 native-selected critical/near-critical timing context 重新分组；不能把旧的
  28 个 top-phase 筛查标签当成因果 Gate；
- 旧 raw-skeleton 筛查中的 60 个案例只用于重点观察，不预设必须由一个边界项做绿；
- 原始 5 个对照不得回退；
- 无匹配成本时明确报 `cost_incomplete`，不静默使用与当前事实不匹配的 fallback。

### Stage P5：处理高估和复合残差

只在 P1–P4 后重新生成残差表，然后按证据处理：

1. `EffectiveDomainProjector`：同一个已证明 predicate 同时限制计算量和访存量；
2. schedule composition：检查没有依赖/资源冲突的相邻 phase 是否被错误串行化；
3. address/transaction：连续访问按合并事务，固定步长按事务放大，gather/unknown 给经定标的范围；
4. GroupedGemm/复合 DAG：审计跨 CTA cache reuse、periodic 次数和 finite/periodic composition，
   不再改已经验证正确的 K-loop 次数；
5. GEMM/conv/attention：用通用 dependency、completion 和 wave 组合，不引入 family-specific 时间。

Gate：

- P4 重算后所有仍超限案例逐项有 native-selected critical/near-critical 证据，不沿用 raw 曲面
  产生的伪高估标签；
- 所有重算后的高估、低估和 residency 残差逐项在 ±25%；
- Sinusoidal 的 computation/traffic effective domain 一致；
- GroupedGemm 的每项修正都能追到 cache、work、dependency 或 composition 事实；
- 不存在 kernel 名称条件和完整验收 kernel 常数。

### Stage P6：正式复测和最终独立审计

在锁频 H200 上从空编译缓存重跑：

1. 134 个正式 TileOps regression；
2. 冻结的 small/medium/large 及 workload 3×3 scale acceptance；
3. 所有 microbenchmark 留出集；
4. CPU 全量测试、wheel 安装、正式 Python/CLI 入口。

每次 CUPTI 重测继续使用 5 次预热、20 次不重叠地址 capture、精确 symbol 和 GPU 进程监控。

最终 Gate：

- 134 个正式案例全部可比较，且每一个绝对相对误差不超过 25%；
- 每个受支持的未见尺度点和 microbenchmark 留出点都不超过 25%；
- small、medium、large 和每个 workload group 都报告 count、median、P90、max，但不以组统计替代
  逐点 Gate；
- 所有 phase cost、device admission/residual、模型请求、编译身份、实验条件和 CUPTI 实例可追溯；
- 独立 review session 给出 CODE PASS；若未通过，按意见修改并重新审阅，直到一致。

## 5. 明确不做的事

- 不用 CUDA event 替代 CUPTI；
- 不测完整 TileOps kernel 作为 calibration 常数；
- 不按 kernel 名、目录或 family 路由 cost；
- 不把 logical/active work-unit 当成 launched physical CTA；
- 不把 raw skeleton activity 当成 device boundary；
- 不把 device admission/residual 塞进任意 phase 或 host dispatch；
- 不对定标域外 residency 静默插值；
- 不为通过 Gate 删除失败案例、降低阈值或只汇报平均误差；
- 不在诊断扫描阶段做逐案例 hotfix。

## 6. 独立审阅问题

1. P1–P3 是否足以从 raw skeleton activity 中识别出唯一、无重复计费的 device owner？
2. 物理 grid、TileSight logical work-unit 和 persistent assignment 的职责是否分清？
3. P2 的 completion/service 自变量和去边界方法能否由现有 Work/phase 事实稳定选择？
4. P1/P3 是否应逐个补齐 observed residency，还是采用经独立留出验证的连续 occupancy 模型？
5. P2/P4/P5 的 Gate 是否足以阻止“一个常数做绿”和 kernel-name 特例？
6. 最终逐点 ±25% Gate 是否覆盖正式回归、未见尺度和 primitive 留出三类数据？

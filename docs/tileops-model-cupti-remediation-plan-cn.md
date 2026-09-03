# TileOps 全仓模型时间与 CUPTI 对比：问题分析与修正计划

> 状态：独立审阅通过，可以实施；当前数据仍是探索性基线，正式验收前必须用加固后的工具重跑。  
> 实验日期：2026-09-03  
> 目标设备：锁频 NVIDIA H200，SM 1500 MHz，显存 3201 MHz

实施证据：

- [Stage 0 — CUPTI 身份与环境证据](validation/tileops-cupti-stage0-evidence-cn.md)；
- [Stage A — 重复因子归属修正](validation/tileops-cupti-stage-a-evidence-cn.md)。
- [Stage C — 编译资源与 CTA 驻留数接入](validation/tileops-cupti-stage-c-evidence-cn.md)。

## 1. 这轮工作要回答什么

这轮工作不是挑几个容易的算子证明程序能运行，而是回答三个问题：

1. 对 TileOps 仓库中已经能够产生完整 kernel 模型时间的 kernel，模型和 CUPTI 实测相差多少；
2. 误差来自共同的结构问题，还是来自某一个算子的特殊写法；
3. 怎样在不按 kernel 名打补丁的前提下，使保留测例的绝对相对误差都不超过 25%。

这里的分析对象是 kernel，不是上层 op。一个 op 如果启动多个 kernel，本轮只比较被模型分析的那个
kernel；不能把前后处理 kernel 的时间混进来。

## 2. 冻结的实验口径

### 2.1 代码和设备

| 项目 | 固定值 |
|---|---|
| adapter revision | `6167450d84c82c8ba6810994abf7c15d919c90dd` |
| TileOps revision | `95ba6cae78856ec2f610535fde3d44df198d39e8` |
| TileSight source digest | `5b976b62fb2d4041094512d4594429bfe95aa7925c0ca9c0de18d22f2f7d0316` |
| GPU | NVIDIA H200，物理 GPU 2 |
| GPU UUID | `GPU-777ba55d-d138-d53a-4036-ffeba650c10f` |
| SM / memory clock | 1500 / 3201 MHz |
| Nsight Systems | 2025.6.3，使用 CUPTI Activity |
| Python | 3.12.13 |

模型侧重新从空编译缓存扫描 191 个代表 kernel class，所有 worker 正常退出。191 个中：

- 137 个模型状态完整；
- 134 个具有可用于比较的完整 native kernel 时间；
- 35 个模型状态不完整；
- 19 个没有取得 builder，因而没有进入模型。

所以“全仓扫描”是指 191 个 kernel class 全部经过入口检查；模型与实测的数值比较范围是其中
134 个已经具有完整 native 时间的 kernel。分母不能写成 191，也不能把 II 当成完整 kernel 时间。

### 2.2 模型值和实测值

- 模型值固定取 `native.full_kernel.latency.kernel_body_s`；
- 实测值取 CUPTI kernel activity 的 20 次执行中位数；
- 同时保存 20 个样本、均值、标准差、最小值、最大值、P10 和 P90；
- 先在捕获窗口外预热 5 次；
- 每次捕获使用互不重叠的输入张量地址；
- 不使用 CUDA event；
- CUPTI kernel activity 不包含 Python 和 CPU 提交时间；
- 当前探索性基线要求捕获窗口只有一种 CUDA kernel activity，且恰好执行 20 次；
- 正式验收必须进一步把 activity 绑定到本次编译产物的 exact lowered symbol，不能只凭窗口里只有一个名字。

当前扫描器只在每个 case 开始前检查 GPU 是否空闲和锁频；它在一次正式扫描中发生过断点恢复，且旧版
`--resume` 会覆盖环境文件。因此现有数据没有证明捕获期间绝无外部竞争，只能作为发现误差形态的
探索性证据。正式验收工具必须保存每个 case 的前后状态并监控捕获期间的外部 compute PID；一旦发现
竞争或时钟漂移，该 case 失效并重测。

### 2.3 规模覆盖

当前 134 个候选来自每个 kernel class 的一个冻结官方测例。它们覆盖不同输入规模和 CUPTI 时长，
但原先的 `logical_tensor_argument_bytes_per_launch` 只统计调用时已经存在的输入张量。对只生成输出的
kernel，该值可能为 0，不能可靠地代表规模。

最终验收改用以下语义量分组，而不是只看输入字节数。grid 轴的判定写死为：

```text
underfilled      := work_units <  wave_capacity
full_one_wave    := work_units == wave_capacity
multi_wave       := work_units >  wave_capacity
```

单 work-unit 规模使用不含 grid multiplicity、但包含 CTA 内有限循环次数的 semantic work。每种主导
workload 的排序量固定为：

| workload | 排序量 |
|---|---|
| pointwise | CTA 内 `logical_operation_count` |
| reduction/barrier | CTA 内 `reduced_element_count` |
| coalesced LD/ST | CTA 内 `logical_bytes` |
| TMA | CTA 内 `logical_bytes` |
| SFU dependency chain | CTA 内依赖链 `sfu_operation_count` |
| WGMMA/tensor | CTA 内 `tensor_flops` |

复合 kernel 由资源 service 下界最大的 Work 类决定主导 workload；这个选择只依赖冻结 calibration，
不读取 TileOps 的 CUPTI 验收时间。同一 workload/grid bin 内按排序量选择最小值、中位数和最大值作为
short/medium/long，随后冻结具体 case ID、参数和 digest。若不足三个不同取值，先生成额外参数点；若
shape 合同确实不允许，必须在看实测误差前以结构证据登记该 cell 为 `not_applicable`。

- 每个 CTA 的逻辑计算量和访存量；
- work-unit 数量；
- wave 数量；
- 循环次数；
- 主要张量形状。

六类 primitive calibration 要求完整 `3 个 grid bin × 3 个 work-unit scale` 交叉覆盖。TileOps 验收
保留每个 kernel class 至少一个官方测例，并为 pointwise、reduction、LD/ST、TMA、SFU、WGMMA 和
至少一个复合 DAG 代表各冻结一套 3×3；结构上不存在的 cell 只能使用上述预先登记的
`not_applicable`，不能在看到结果后跳过。

具体参数和 case ID 必须在拟合前写入带 digest 的 acceptance manifest。最终门槛是 manifest 中每个
受支持且可比的 case 都不超过 25%，不是只要求分组平均值合格，也不允许看到误差后移除 case。

## 3. 原始结果

134 个目标中：

| 状态 | 数量 |
|---|---:|
| CUPTI 可比较 | 130 |
| 误差不超过 25% | 11 |
| 误差超过 25% | 119 |
| 捕获边界不明确 | 4 |

119 个超限测例中，114 个是模型低估，5 个是模型高估。误差不是随机散布：

- 全部 130 个可比候选中，110 个模型值小于 2 微秒，97 个是未占满 132 个 SM 的单 wave；
- 只看 119 个超限候选时，对应数字分别是 109 和 96；
- 130 个可比较结果全部使用 `resident_ctas_per_sm = 1`；
- 5 个高估测例是 GroupedGemm、GQA、Sinusoidal、GeluTanhAndMul 和 Tanh。

逐 kernel 的模型值、CUPTI 分布、误差、参数、work units、waves、主要 phase、实验产物摘要和
SHA-256 由同轮生成的 JSON/CSV/Markdown 基线保存。这里的“可比”仅表示满足旧版单 activity 合同；
在 exact symbol 和环境完整性合同补齐前，应称为“可比候选”。

## 4. 已确认的问题和待验证的假设

本节严格区分“代码和 graph 已经证明的事实”与“还要做实验的假设”。

### 4.1 已确认：GroupedGemm 的访存 cost 投影重复了 K-loop 次数

权威 graph 里的 A/B phase Work 已经是本地形状 `[64, 64]` 和 `[256, 64]`，不是带外层 K-loop 的
三维 Work。contraction 的 `[64, 256, 64]` 中最后一个 64 是 `block_k`，也不是循环次数。因此不能把
问题写成“Work shape 与 region 重复”。

真正被证明的是 access/memory cost 投影重复：

- A phase 的本地 payload 为 8192 B。按 132 SM、4.2 TB/s 的参考吞吐，对应约 0.25746 微秒，
  但 native phase memory service 是 16.4776 微秒，恰好放大 64 倍；
- B phase 的本地 payload 为 32768 B，对应约 1.02985 微秒，但 native phase memory service 是
  65.9105 微秒，也恰好放大 64 倍；
- periodic II 因而成为 82.3881 微秒，再由 64 次 K-loop 和 37 waves 组合，得到约 194 ms；
- CUPTI 中位数为 1.441 ms。

所以修复对象是“访存 projection 中每个 multiplicity factor 的归属”，不是修改已正确的 phase Work。
实现前必须为 access domain、region trip count、launch/grid 各自记录来源，并验证同一来源只被投影一次。

### 4.2 已确认：GQA 的 periodic DAG 基本正确，full-native 切换了成本上下文

GQA 的 K/V phase Work 在 periodic 与 native 请求中都是本地 `[64, 64]`，没有证据表明 16 次 KV-loop
被写进 Work。两个请求的对照为：

| 项目 | `periodic.primary` | `native.full_kernel` |
|---|---:|---:|
| K phase | 0.256263 微秒 | 1.502796 微秒 |
| V phase | 0.256263 微秒 | 1.502796 微秒 |
| steady II | 1.234309 微秒 | 未单独报告 |
| 16 次循环组合 | 约 19.749 微秒 | 完整 kernel 52.133 微秒 |

CUPTI 中位数为 18.192 微秒，所以 periodic DAG 的循环主体只高估约 8.6%。大偏差来自
`native.full_kernel` 在 cache/wave context 下把同一 K/V phase latency 放大约 5.86 倍，而不是次数双计。

修复必须审计：同一 phase Work 在 `calibration_reference` 与 `official_wave` context 中为何绑定不同
memory level/service time；full-native 应怎样复用 periodic scheduling 结果；边界时间应在何处组合。
不能为 attention 写名称特例，也不能通过删除 cache context 让数字偶然对齐。

### 4.3 已确认：完整 native 路径没有取得资源上限 residency

当前 130 个可比较结果的 `resident_ctas_per_sm` 全部是 1。原因可以沿接口直接追踪：

1. `LaunchModelBinding.residency` 写成 `auto`；
2. `NativeExecutionBinding.resident_ctas_per_sm` 为 `None`；
3. TileSight `model_native` 在没有整数 residency 时采用 `conservative_auto_fallback = 1`。

仓库其实已经有以下能力：

- 编译器保存 `n_regs`、`n_max_threads`、dynamic/static shared memory；
- `RuntimeOccupancyInput` 数据类型；
- `RuntimeOccupancyExtractor`；
- 从显式物理事实估算 occupancy 的后备路径。

缺口是正式用户路径没有在编译后查询目标函数由寄存器、shared memory、线程数等资源约束得到的
最大 active blocks/SM，并把该资源上限送进完整 native 请求。它不是观测到的运行时驻留数，也不是
TileSight 缺少接口；只是现有物理信息通路尚未接入正式入口。

### 4.4 已确认：现有 workload 定标主要保留斜率，没有保留短任务边界成本

pointwise 和 reduction 的 payload 中 `startup_s` 目前接近 0。此前的长链 microbenchmark 有意用斜率
标定吞吐，并把截距排除在模型外。例如 global-to-fragment 测量明确记录过 3.637 微秒拟合截距，
但没有把它作为 transfer cost。

这样做适合计算稳态吞吐，却不能单独解释一个 CTA 或少量 CTA 的完整 kernel activity 时间。现有
TileSight 已提供 `SmallTileLatencyConfig`：

- `fixed_load_latency_s`；
- `outstanding_credits`；
- `underfilled_admission_s`；
- `underfilled_efficiency`。

adapter 中也已有对应的 `SmallTileLatencyBinding` 数据类型，但 `_native_options()` 尚未把它转换并传给
TileSight，默认请求也没有根据 calibration 生成这项绑定。

### 4.5 已确认：四个 CUPTI 捕获不满足单 kernel 合同

| 目标 kernel | 同一捕获窗口中的额外 kernel |
|---|---|
| `Conv2d1x1Kernel` | PyTorch half fill |
| `Conv2dKernel` | PyTorch half fill |
| `ReciprocalFwdKernel` | PyTorch direct copy / conversion |
| `LogicalReduceKernel` | PyTorch bool direct copy / conversion |

它们不是数值模型失败。当前严格拒绝是正确行为，但正式工具需要从已编译 TileLang artifact 取得目标
函数身份，并以该身份选择 CUPTI activity；不能依靠“名字像 main_kernel”或把捕获窗口内所有 kernel
相加。

### 4.6 待验证：单 wave 和短 workload 的执行边界

114 个低估测例里，94 个是单 wave，20 个是多 wave。单 wave 中既有约 1 微秒的简单 elementwise，
也有 7–8 微秒的 softmax/logsumexp。这说明不能给所有 kernel 统一加一个常数。

需要验证的模型形式是：

```text
完整 wave 时间
= TileSight 计算出的 graph/resource 时间
+ 由 workload 形态和 active CTA 数决定的设备侧边界成本
```

“边界成本”必须用独立 microbenchmark 标定，不能从这 130 个验收测例反推。测量维度至少包括：

- active CTA 数：1、2、4、8、16、32、64、96、132；
- threads/CTA：32、64、128、256；
- workload：空/最小算术、普通 LD/ST、TMA、reduction/barrier、SFU dependency chain、WGMMA；
- resident CTA 数；
- 单 wave、满 wave 和尾 wave。

这些是 workload 粒度的定标，不是逐条指令拟合。

### 4.7 待验证：不规则访存和谓词裁剪

`EngramDecodeKernel` 模型为 3.342 微秒，CUPTI 为 23.232 微秒。模型报告明确声明普通 global LD/ST
按理想合并访问处理；而该 kernel 含索引/gather 访问。应从 semantic access 的地址表达式估算实际
transaction amplification。若不能证明合并访问，就应报告范围，不能仍标成精确的理想访存时间。

`SinusoidalFwdKernel` 的输出只有 64 个元素，但主要 Work shape 是 `[256, 8]`，模型为 4.114 微秒、
CUPTI 为 1.536 微秒。这里要检查 predicate 是否只激活 64 个 lane-item；不能按完整并行域 2048 个
item 计费。

### 4.8 待验证：其余较大误差

- `GroupConv2d/3d`：分别低估 63.1% 和 64.5%，要在次数与 occupancy 修复后检查 tensor/边界组合；
- `GemmKernel`：模型 9.362 微秒，CUPTI 14.528 微秒，差 35.6%，与此前发现的首轮/排空边界低估一致；
- `GeluTanhAndMul`、`Tanh`：高估 60.1% 和 28.3%，要复查 tanh workload 的 active domain 和
  dependency-chain 定标；
- reduction、pool 和 recurrence：先应用编译产物的资源上限 residency 与 underfilled 定标，再判断是否仍有
  reduction/barrier 成本缺失。

## 5. 系统修正方案

### Stage 0：先加固 CUPTI 证据链

目标：正式数据必须能证明“测的是哪一个编译产物、在哪种环境下测、断点恢复没有换实验”。

冻结两个身份：

```text
ValidationCaseIdentity
= kernel_class + test_id + specialization_digest + model_request_digest

CompiledKernelIdentity
= compiled_artifact_digest + exact_lowered_symbol + launch_signature
```

实现：

1. fresh run 创建不可变 `run_identity_digest`；其 canonical payload 固定包含：adapter/TileOps/TileSight
   source digest、runner/plugin/analyzer digest、calibration manifest digest、GPU UUID 与 SM/显存锁频
   合同、按 case identity 排序后的完整列表、warmup/capture/input-address/budget/timeout/CUPTI 工具设置；
   resume 只重算并校验该 payload，不覆盖原 environment；
2. resume 事件写入 append-only 文件；复用 result 前校验 case identity、payload digest、文件和哈希；
3. override 以完整 case identity 合并，核对 GPU UUID、SM/显存时钟和 model request digest；
4. 从同一次 compiled artifact 保存 exact lowered symbol、grid/block/dynamic-SMEM 等 launch signature；
5. CUPTI 按 symbol 和 launch evidence 确认唯一一种 target identity，再要求恰好 20 个 matching
   instances；target identity 为 0 种或多于 1 种、instance 数不等于 20 都 fail closed；
6. 每个 case 保存 GPU before/after 状态，并在捕获期间监控外部 compute PID；发现竞争或锁频漂移即失效。

Gate：

- wrong test ID、wrong specialization/model digest、wrong GPU UUID、重复/不完整 override 全部被拒绝；
- 篡改 resumed result 或 artifact 后无法复用；
- environment 首次创建时间在 resume 后不变；
- 用受控辅助 CUDA 进程做干扰注入测试：捕获前、捕获中、捕获后进入时都必须使 case 失效；
- 无干扰的同设备重跑不应误报，case-level before/after/monitor 样本和 PID 判断可审计；
- 原来含 PyTorch 准备 kernel 的四个 case 能按 exact symbol 选中目标，不能靠同名或求和；
- 当前探索性基线明确不冒充通过此 gate 的正式基线。

### Stage A：修复 GroupedGemm 的访存 multiplicity ownership

目标：让 Work、access projection、periodic region 和 launch grid 对同一重复因子只计费一次，同时不改坏
已经正确的 phase-local Work。

实现：

1. 为 access-domain factor 记录来源 loop/parallel/grid/predicate fact；
2. 明确 phase-local payload、region trip count、launch work-unit 分别由谁拥有；
3. `MultiplicityLedger` 按来源关系检查，而不只比较生成后的 axis ID；
4. cache/memory projector 只投影尚未由外层 region 拥有的因子；
5. analyzer 同时保存 Work binding、region membership、每个 timing context 和选择依据。

Gate：

- GroupedGemm A/B Work 仍为 `[64,64]`、`[256,64]` 对应的本地 payload；
- A/B memory service 不再额外乘 64，K-loop 仍由 periodic region 重复 64 次；
- 每个 loop/grid/predicate factor 恰有一个计费负责者；
- GQA 的 phase Work 与 periodic II 不因该修复发生变化；
- 191-class semantic 覆盖不下降，且不按 kernel 名注册规则。

### Stage B：统一 periodic 与 full-native 的 phase cost context

目标：full-native 使用 DAG 已解析出的依赖和 II，不因切换 wave/cache context 无解释地替换同一 phase 的
成本。

实现：

1. 为每个 request 明确 phase timing 的 selected context，而不是默认取列表第一项；
2. 定义 periodic calibration context 与 official-wave/cache context 的转换规则；
3. 同一 Work 若 memory level/service time 改变，报告必须给出 cache/traffic 证据和转换公式；
4. full-native 组合显式区分 steady II、first/drain/post 边界和 grid/wave；
5. 若两个 context 无法一致解析，返回范围或 incomplete，不悄悄选较大的 timing。

Gate：

- GQA K/V 的两个 request 使用同一 Work digest；
- `periodic.primary` 仍给出约 1.234309 微秒 II，16 次主体约 19.749 微秒；
- full-native 的每个额外成本都能追溯到边界或有证据的 cache/traffic 变化；
- GQA 完整预测对 Stage 0 加固重测所得、与 `CompiledKernelIdentity` 绑定的 CUPTI 中位数误差不超过
  25%；18.192 微秒只作为当前探索性参考，不进入正式 gate；
- 普通 GEMM 的 periodic/native 组合语义不倒退。

### Stage C：接入 compiled-function 资源上限 residency

目标：用户仍只提供文件和函数，但完整 kernel 时间使用该编译函数的资源上限 residency，而不是统一
fallback 到 1 CTA/SM。

实现：

1. 正式入口复用现有 `Compiler`；
2. 查询 compiled function 的最大 active blocks/SM；
3. 构造 `RuntimeOccupancyInput` 并经 physical overlay 合入请求；
4. 查询不可用时用 threads/registers/shared memory 估算并标成 estimate；
5. 仍无法确定时输出范围，不冒充运行时真实驻留点值。

Gate：

- 简单 pointwise 不再无条件报告 1 CTA/SM；
- 高寄存器/高 shared-memory GEMM 仍可得到 1 CTA/SM 资源上限；
- `ir_only=True` 保持可用，并清楚标注 residency 的来源与可信度。

### Stage D：补齐少量 CTA 的 workload 定标并接入 TileSight

目标：让吞吐斜率和短任务完成延迟各自有来源，且不重复计费。

实现：

1. 在锁频 H200 上测 active CTA、threads/CTA、LD/ST、TMA、reduction/barrier、SFU、WGMMA 等矩阵；
2. 拟合前冻结互不重合的 train/held-out manifest 和 digest；TileOps acceptance case 不参与拟合；
3. 保存原始样本、拟合式、适用范围与 digest；
4. 将 `SmallTileLatencyBinding` 映射为 TileSight `SmallTileLatencyConfig`；
5. projector 根据 workload、active CTA 和 residency 产生绑定；
6. 若现有配置表达不了 held-out 曲线，接口扩展是硬 gate，不能把公式藏进 kernel 特例。

Gate：

- 独立 held-out microbenchmark 每组误差不超过 25%；
- 每类 workload 至少覆盖低/中/高 active CTA 和短/中/长 work-unit；
- 一旦根据 held-out 结果改模型，该 held-out 作废并轮换新集合；
- phase service time 与 completion latency 分开报告且不重复增加。

### Stage E：补齐可证明的地址访问和有效域

目标：修复共同的地址问题，不增加 Engram/Sinusoidal 特例。

实现：

1. 地址投影区分 contiguous、strided、gather/unknown；
2. contiguous 使用合并访存，strided 使用 transaction amplification；
3. gather/unknown 在无对应 workload 定标时输出上下界；
4. 把 predicate 的可证明有效范围同时投影到 Work 和 memory bytes。

Gate：

- Sinusoidal 的 logical elements 与有效写入域一致；
- Engram 不再把 gather 默认为理想合并访问；
- 无法证明地址时不静默输出理想点值。

### Stage F：重跑并处理剩余公共误差

先应用 A–E，再按 phase/Work/multiplicity/physical binding 重新归因剩余 case。重点检查 GEMM/GroupConv
边界、reduction/barrier、tanh/SFU chain、recurrence 和量化 GEMM 组合。只允许增加可复用 workload model
或共同结构投影；禁止按 kernel class 名加 cost。

Gate：每个剩余超限 case 都有具体可审计的归因；新增 calibration 有独立 train/held-out 证据；无法
解释的 case 保持 incomplete/range，不伪造点值。

### Stage G：最终全仓与规模验收

实施前冻结三个 manifest：

1. `acceptance_inventory`：191-class 官方 case 与额外小/中/大矩阵；
2. `unsupported_allowlist`：只含实施前已知且有明确技术证据的不可支持项；
3. `calibration_split`：训练和 held-out 点，且与 acceptance inventory 分离。

随后从空缓存重跑模型与 CUPTI；每个目标仍采 20 次。点预测按绝对相对误差验收；范围预测必须在
manifest 中预先声明，并要求整个预测区间都落在 CUPTI 中位数的 `[0.75 倍, 1.25 倍]` 内。仅仅让
中位数落入一个很宽的区间不算通过。

完成条件：

- acceptance inventory 中所有受支持点预测 case 的绝对相对误差不超过 25%；
- 最终重跑后不允许把超限 case 移出 inventory 或追加到 unsupported allowlist；
- 不可比 case 为 0；预先冻结的 unsupported 项只报告能力边界，不进入数值通过率；
- 不靠放宽阈值、删除失败 case 或改用 CUDA event 通过；
- CPU 全量、wheel 安装和 H200 端到端测试全部通过；
- 条件、原始 CUPTI 产物索引、身份、状态、样本和 digest 完整保存。

## 6. 审阅后实施顺序

```text
探索性基线
  → Stage 0 证据链与验收清单
  → Stage A GroupedGemm 访存次数归属
  → Stage B periodic/native cost context
  → Stage C residency
  → Stage D 短 workload calibration
  → Stage E address / predicate
  → Stage F 剩余公共问题
  → Stage G 全仓与小中大验收
```

Stage 0 是正式实验可信性的前提；A/B 是 graph cost 组合正确性的前提；C 完成后才知道实际 wave
容量。只有这些通过后才允许拟合 D，避免把结构错误吸收到经验参数里。E/F 处理剩余公共问题，G 只做
冻结验收，不再选择性调整 case。

本方案经独立 session 审阅通过后才进入实现。实现完成后再开新的独立 session 审计代码、测试、
证据链和 25% 门槛。

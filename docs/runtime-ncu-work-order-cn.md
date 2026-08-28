# 工作任务书：H200 NCU 与运行时 kernel 计时 v0.2

文档状态：`ready-for-assignment`

关联主计划：[H200 性能分析工具交付计划](performance-analysis-delivery-plan-cn.md)

## 1. 任务目标

本任务独立交付 NVIDIA H200 上的 NCU/CUPTI 运行时计时与 runtime-only 性能指标能力。与静态项目的
必需接缝从一个可执行 kernel workload 开始，以规范化、可离线消费的 `KernelLatencyObservation` 结束：

```text
executable workload
  -> controlled warmup/repeats
  -> NCU device-kernel duration
  -> optional CUPTI timing cross-check
  -> immutable raw artifacts
  -> KernelLatencyObservation 0.1
```

静态建模项目只消费该 observation，按下式完成 phase 级关联：

```text
scale = observed kernel latency / modeled kernel latency
NCU-correlated phase timing = predicted phase timing * scale
```

RT0–RT4 主交付不需要理解 TileSight phase，也不等待静态项目的 Phase 3–7。Phase 级运行期证据作为
独立探索方向推进，不得反向阻塞 kernel/session 级交付。

除该薄接缝外，本任务还独立交付技术协议中 runtime-only 所需的 kernel/session 级 compute、occupancy、
stall、memory/cache、traffic 和 metadata 报告；这些产物由 runtime 项目自行定义稳定 schema 和发布，不扩大
静态项目的必需输入。

## 2. 明确范围

### 2.1 本期必须交付

- H200 NCU collector 与可重放命令；
- 只选择目标 kernel/launch 的 selector；
- device-kernel duration 采集，不混入 host launch 或 Python preparation；
- warmup、repeat、timeout 和失败保留机制；
- clock/cache/replay policy 显式记录；
- `.ncu-rep`、stdout/stderr、manifest 和 digest；
- 原始 duration samples、统计值和离散度；
- `KernelLatencyObservation 0.1` writer/reader/validator；
- 至少一个 CUPTI 交叉验证入口；
- `RuntimeMetricSnapshot`：规范化 timing、occupancy、compute、scheduler/stall、L1/L2/DRAM
  traffic/cache 和 kernel/session metadata；
- `RuntimeOnlyAnalysisReport`：kernel/session scope 的运行时指标、瓶颈候选、coverage 和 diagnostics；
- GEMM、elementwise、reduction、persistent Attention 四类 evidence pack；
- 安装、使用、指标口径、排障和验收文档。

### 2.2 可独立扩展但不阻塞本任务

- source/SASS/PC 粒度的高级指标视图；
- PM/warp sampling timeline；
- 基础集合之外更丰富的 canonical NCU metric dictionary；
- 多 session 对比和批量管理；
- runtime UI。

### 2.3 Phase 级运行期证据的探索性实现

以下方向作为独立实验任务探究，不作为 RT0–RT4 的发布 Gate。每项实验必须保留原始证据、适用条件、
扰动分析、失败结果和 attribution 等级；在没有直接证据时，不得把推断结果命名为 phase 实测时间。

- 探究 generated source、PTX/SASS、PC/source marker 和 instruction fingerprint 到 physical group、
  `ResolvedPhase` 的分级关联，形成独立 `RuntimeCorrelationBundle`，不由 runtime observation 创建或改写
  phase 边界；
- 探究通过 device-side marker、低扰动时间戳或其他可审计插桩记录 phase/actor/occurrence 的
  start、issue、completion 事件，并量化插桩本身对 kernel latency、寄存器和调度的影响；
- 探究 NCU source/PC instanced metric 到 phase 或 phase-set 的关联；只有唯一证据允许 `exact`，候选集合、
  kernel aggregate 和无法归因结果分别保留为 `candidate`、`aggregate` 和 `unresolved`；
- 探究在时间戳覆盖、actor/CTA/warp scope 和 occurrence identity 完整时构造实验性
  `RealizedExecutionTrace`；普通 `.ncu-rep` 或无时间戳 source metric 不得单独生成 trace；
- 比较直接插桩、受控变体差分、microbenchmark 和 sampling 等 phase timing 方法，明确区分
  `instrumented_exact`、`controlled_delta`、`sampled` 与 kernel-latency proportional correlation；
- 探究由外部 correlation schema 引用静态 stable ID 的方式；如确需扩展 semantic、physical、schedule
  或 cost schema，必须由静态项目 owner 独立评审和版本化，不由 runtime 项目直接修改；
- 探究从可信 observation 生成 calibration candidate 的审核流程、适用域和回滚机制；候选只有经独立验收
  后才能进入 calibration registry。

## 3. 双方唯一接口

外部 runtime 项目可以拥有更完整的 `RuntimeMetricSnapshot` 和 runtime-only report；静态建模项目必须消费的
唯一接口是下述 `KernelLatencyObservation`。这样 runtime 交付可以覆盖协议要求，又不会把 NCU 私有 metric、
report reader 或 phase 归因逻辑引入静态主链路。

建议冻结如下 JSON 语义；字段名可在 T0 联合评审中微调，但不得加入 TileSight phase 类型：

```json
{
  "schema_version": "kernel-latency-observation/0.1",
  "observation_id": "...",
  "status": "complete",
  "kernel": {
    "compiled_kernel_name": "main_kernel",
    "binary_hash": "sha256:...",
    "source_hash": "sha256:...",
    "workload_identity": "sha256:...",
    "shape_and_specialization": {},
    "grid": [1, 1, 1],
    "block": [256, 1, 1],
    "cluster": null,
    "dynamic_smem_bytes": 0
  },
  "device": {
    "name": "NVIDIA H200",
    "uuid": "...",
    "compute_capability": [9, 0],
    "driver_version": "...",
    "cuda_version": "..."
  },
  "measurement": {
    "canonical_metric": "device_kernel_duration_s",
    "tool": "ncu",
    "tool_version": "...",
    "raw_metric_name": "...",
    "samples_s": [],
    "statistic": "median",
    "value_s": 0.0,
    "dispersion_s": 0.0,
    "warmup_launches": 0,
    "repeat_count": 0
  },
  "conditions": {
    "clock_policy": "externally_locked",
    "observed_sm_clock_mhz": 0.0,
    "cache_policy": "recorded-policy",
    "replay_mode": "kernel"
  },
  "artifacts": {
    "ncu_report": {"path": "profile.ncu-rep", "digest": "sha256:..."},
    "manifest": {"path": "collection-manifest.json", "digest": "sha256:..."},
    "stdout_log": {"path": "ncu.stdout.log", "digest": "sha256:..."},
    "stderr_log": {"path": "ncu.stderr.log", "digest": "sha256:..."}
  },
  "diagnostics": []
}
```

规则：

- `value_s` 必须来自保存的 `samples_s` 和声明的 statistic；
- public seam 使用 canonical metric，原始 NCU metric 名只保存在 provenance；
- binary hash 缺失时必须说明退化身份和原因；
- raw artifact 永远不由 normalizer 修改；
- partial/failed 仍写 observation/manifest 和 diagnostics；
- 任何静态/runtime identity 冲突都不能静默覆盖。

## 4. 发布方式：一个 Epic，五个子任务

不建议按 NCU metric 或 kernel 类型拆成大量零散 issue。建议建立一个 Epic，并发布以下五个可独立验收的子任务。

### RT0：接口与基准工作负载冻结

负责人：runtime owner + 静态项目接口 owner。

工作量建议：1–2 人日。

交付：

- `KernelLatencyObservation 0.1` JSON Schema；
- identity、scope、clock/cache/replay 口径；
- success/partial/failed 状态和 diagnostics；
- 一个足够长的 H200 GEMM workload 与预期选择器；
- 最小 observation 正例和 identity mismatch 负例。

Gate：保存的最小 observation 可在无 GPU 环境 strict validate；双方 owner 对字段 ownership 无歧义。

### RT1：NCU collector 与统计

负责人：NCU/系统工程师。

工作量建议：4–6 人日。

依赖：RT0。

交付：

- argv 数组形式的 collector；
- kernel name/launch skip/count selector；
- warmup/repeat/timeout；
- clock/cache/replay option 和 manifest；
- `.ncu-rep`、日志、digest 和原始 duration samples；
- median/dispersion 统计；
- 失败也保留完整 provenance。

Gate：183 锁频 H200 上只命中目标 kernel；连续重复产物结构一致；duration scope 明确为 device kernel。

### RT2：Observation normalizer、validator 与 CUPTI 对照

负责人：数据接口/GPU 性能工程师。

工作量建议：3–5 人日。

依赖：RT0；可与 RT1 前半段并行，随后用其 artifact 收口。

交付：

- `.ncu-rep`/manifest 到 observation 的 deterministic normalizer；
- JSON writer/reader/strict validator；
- NCU version 和 raw metric provenance；
- 可选 CUPTI device duration observation；
- NCU/CUPTI 同 scope 比较报告。

Gate：同一 artifact 多次 normalize 得到相同 digest；对足够长的代表 kernel，NCU 与 CUPTI 差异达到双方在 RT0 冻结的阈值，否则输出可复核 diagnostic，不能篡改样本。

### RT3：Runtime-only 指标与报告

负责人：GPU 性能工程师。

工作量建议：4–6 人日。

依赖：RT1、RT2 的最小 snapshot；可与 RT2 后半段并行。

交付：

- canonical runtime metric dictionary；
- `RuntimeMetricSnapshot`；
- `RuntimeOnlyAnalysisReport`；
- timing、occupancy、compute、scheduler/stall、memory/cache/traffic 和 metadata summary；
- 面向协议 1.2 的 runtime findings：pipeline bottleneck、transfer anomaly、cache-utilization issue、
  overlap failure candidate、load imbalance，以及在提供 model summary 时的 model prediction gap；
- metric coverage、unsupported 和 replay/cache/clock diagnostics；
- JSON/CSV 导出，供通用可视化工具消费。

Gate：不给 static report 也能从保存的 runtime artifact 离线生成报告；所有结论保持 kernel/session scope，
不伪造 phase identity 或 phase latency。

Runtime finding 的最小证据映射如下：

| 协议问题 | NCU/runtime evidence | 输出语义 |
|---|---|---|
| Tile pipeline 瓶颈 | compute/memory throughput、scheduler、stall | compute/memory/sync bottleneck candidate |
| 跨层级搬运异常 | DRAM/L2/L1 request、sector、byte、throughput | traffic/transaction-efficiency anomaly |
| 缓存利用异常 | L1/L2 hit rate、miss traffic、cache throughput | threshold-based cache issue |
| 计算–IO 重叠失败 | PM/resource activity、scoreboard/memory-dependency stall | overlap/latency-hiding failure candidate |
| 负载不均 | theoretical/achieved occupancy、grid/block、active warps、branch/predication/barrier | underfill/tail/divergence candidate |
| 模型预测偏差 | device-kernel duration + optional model summary | absolute/relative kernel-level model gap |

前五类可以在 runtime-only 模式下输出；模型预测偏差必须有外部 model summary。所有 finding 都必须保存
scope、metric refs、threshold/rule、coverage 和 confidence。

### RT4：Evidence pack、用户文档与发布

负责人：runtime owner，静态项目只做接口验收。

工作量建议：3–5 人日。

依赖：RT1–RT3。

交付：

- GEMM、elementwise、reduction、persistent Attention evidence pack；
- 每类包含 request、manifest、raw report、observation、logs 和 digests；
- 无 GPU 离线 validator/replay tests；
- 安装、采集、结果解释、排障、已知限制；
- 版本与发布清单。

Gate：四类 observation 均可由原始 artifact 重建；静态项目可以只依赖 schema/package 读取，而不安装或调用 NCU。

## 5. 并行计划

```text
第 1 周：RT0 冻结；RT1 collector skeleton；RT2 schema/validator skeleton
第 2 周：RT1 H200 vertical；RT2 normalizer + CUPTI cross-check
第 3 周：RT1/RT2 hardening；RT3 runtime-only vertical；RT4 evidence 启动
第 4 周：RT3/RT4 兼容、文档、独立验收和发布
```

静态项目可以同时推进 Phase 3–5。唯一汇合点是：

```text
runtime team                         static/model team
KernelLatencyObservation 0.1   ->   comparability validator
                                     -> global scale
                                     -> NCU-correlated phase timing
                                     -> TileSight re-solve/report
```

## 6. 验收矩阵

| 能力 | 验收要求 |
|---|---|
| Scope | 只包含目标 device kernel duration，不包含 host launch/preparation |
| Identity | kernel、workload、binary/source、launch 和 device identity 可审计 |
| Reproducibility | 保存原始 samples、median、dispersion、repeat policy |
| Conditions | clock/cache/replay 和 NCU/CUDA/driver 版本完整 |
| Failure safety | partial/failed 仍有 manifest、logs、digests 和 diagnostics |
| Offline use | 无 GPU 环境可读取、验证和比较保存 observation |
| Cross-check | 代表大 kernel 的 NCU/CUPTI 同 scope 结果满足冻结阈值或明确失败 |
| Runtime metrics | timing、occupancy、compute、stall、cache/traffic 和 metadata 有 canonical 输出与 coverage |
| Runtime-only | 无 static report 可离线生成 kernel/session scope 报告和通用格式导出 |
| Independence | 不导入 adapter phase schema，不等待 Phase 3–7，不修改静态 facts |
| Integration | 静态项目可只用 observation JSON 完成比例校准 |

## 7. 派工时必须提供的材料

发布 Epic 时一并附上：

1. 本任务书和主交付计划；
2. 183 H200 登录、conda、锁频状态和 NCU/CUPTI 版本说明；
3. 一个大 GEMM 的明确运行命令、kernel selector 和预期 duration 数量级；
4. `KernelLatencyObservation 0.1` 正例/负例；
5. artifact 目录命名和保留策略；
6. static owner/runtime owner 名单及接口变更审批方式；
7. 每周 Gate 与最终 evidence pack 模板。

任务描述中应明确：外部团队交付的是可信、可复现的 kernel latency observation，不负责解释或构造 TileSight phase。Phase 级比例关联由静态模型项目完成。

# H200 性能分析工具交付计划

状态：`design-accepted / phase-3-complete / phase-4-next`

本文补充 vNext 架构提案，围绕技术开发协议中的六类性能分析问题重新组织后续工作。Phase 3 的
ResolvedScheduleGraph、`PhaseFactView` 与 `PhaseFactIndex` 已经完成；Phase 4–9 相关代码完成并通过验收后，
再将稳定结论合入正式架构说明。

## 1. 范围与责任边界

本项目负责 NVIDIA H200 上的 TileLang 静态性能建模、TileSight DAG 分析和性能问题报告。

独立 runtime 项目负责所有 NCU、CUPTI 和运行时计时工作，包括采集、统计、产物保存与运行条件记录。本项目不解析 `.ncu-rep`，只消费其规范化输出：

```text
KernelLatencyObservation
  kernel/artifact/workload identity
  device-kernel duration samples and summary
  H200/device/clock/cache/replay provenance
  artifact refs and diagnostics
```

Phase 只由静态模型定义，runtime 主交付提供 kernel 级 device duration，不以 phase–SASS 自动关联作为
必需接缝。双方可以在独立实验路径中探究 source/SASS/PC、插桩时间戳与 phase 的分级关联，但实验结果
不得创建或改写 phase 边界，也不得反向阻塞主交付。

技术协议要求的 runtime-only compute/occupancy/stall/cache/traffic 指标与报告也由独立 runtime 项目自行
交付；它们不作为本项目 Phase 3–7 的依赖。双方用于模型交叉校准的必需接缝仍只有
`KernelLatencyObservation`。

## 2. 交付问题

最终报告必须能处理以下六类问题：

1. Tile pipeline 瓶颈；
2. 跨层级搬运异常；
3. 缓存利用异常；
4. 计算–IO 重叠失败；
5. CTA 内数据依赖 divergence，以及 CTA/cluster 数量与 SM/wave 不适配造成的负载不均；
6. 模型预测与 kernel 实测的偏差。

producer/consumer 的 CTA 内结构性分工属于 pipeline 分析，不重复计入负载不均。

## 3. 唯一主链路

```text
TileLang PrimFunc
  -> SemanticProgramTree
  -> PhysicalExecutionOverlay
  -> ResolvedScheduleGraph
  -> PhaseFactView / PhaseFactIndex
  -> phase cost binding and composition
  -> CostedScheduleGraph
  -> TileSight scheduling and kernel aggregation
  -> PerformanceEvidenceBundle
  -> PerformanceFinding[]
  -> report renderer
```

禁止形成第二条 legacy graph、cost 或 report 推导路径。

## 4. Phase 的所有权与边界

TileSight 定义 `Phase` 这一调度节点抽象；adapter 负责根据 TileLang semantic/physical facts 决定 phase 边界。

Phase 是具有单一 actor、单一 completion event，并且不能再被 TileSight 独立排序或 overlap 的最小工作单元。Phase grouping 必须先于 cost，calibration 和 runtime observation 都不得改写 phase 边界。

Phase 3 冻结：

- phase identity、split/fusion 和 grouping evidence；
- actor、region/loop containment；
- semantic action、access、control 和 physical group refs；
- dependency、carry、pipeline buffer 和 compiled order constraints；
- stable ID、正反向索引和 coverage；
- `PhaseFactView` 查询接口，以及到 TileSight Phase 的一对一投影边界。

## 5. Phase cost 是核心

Phase latency 不是从代码或 NCU 中读取，而是从统一事实、H200 calibration、capacity 和 cache/traffic model 中计算：

```text
ResolvedPhase + PhaseFactView + execution context
  -> WorkloadModelComponent
  -> CostEvidence[]
  -> CostComposer
  -> ResolvedPhaseTiming
```

```text
ResolvedPhaseTiming
  phase_id
  context_id                    # full/tail wave 等
  completion_latency_s
  resource_services[]           # resource/service/offset
  fidelity
  uncertainty_s
  evidence_ids
  assumptions
```

每个 phase 必须产生 `resolved` 或显式 `unresolved` 结果。验收范围内 kernel 的关键路径不得包含 unresolved cost；未知 phase 不允许被静默遗漏或强填伪精确数值。

`CostedScheduleGraph = ResolvedScheduleGraph + ResolvedPhaseTiming[]` 是 TileSight 和 diagnosis 的共同、唯一输入。

## 6. H200 内存与缓存模型

内存模型位于 TileSight 之外，消费 phase 对应的 access/address/buffer/transport/allocation、loop/grid context 和 H200 cache configuration，输出：

- 预测 L1/L2 hit rate；
- DDR/L2/L1/SMEM 分层流量；
- memory phase 的 completion/resource-service `CostEvidence`；
- coverage、assumption 和 confidence。

第一版缓存异常按配置阈值判断：

```text
predicted hit rate < configured threshold
  -> predicted cache-utilization issue
```

跨层级搬运异常比较 minimum useful bytes 与预测分层 physical traffic，报告 traffic amplification。

## 7. NCU kernel 延迟的比例关联

NCU 不定义 phase，也不用于推导 phase 边界。独立 runtime 项目提供可比的 kernel device duration：

```text
T_model_kernel = TileSight 预测的同 scope device-kernel latency
T_ncu_kernel   = NCU 规范化观测的 device-kernel latency
scale          = T_ncu_kernel / T_model_kernel
```

对模型内所有具有时间单位的 phase timing 分量统一缩放：

```text
correlated completion latency = predicted completion latency * scale
correlated resource service   = predicted resource service * scale
correlated resource offset    = predicted resource offset * scale
```

iteration distance、buffer capacity 和 graph topology 不变。缩放后的 timing 重新送入同一个 TileSight DAG；所得 kernel latency 应与 NCU observation 闭环。

输出名称统一为：

- `predicted phase timing`；
- `NCU-correlated phase timing`；
- `kernel-latency proportional` attribution method。

不得称为“NCU 直接测得的 phase latency”。由于 phase 可以 overlap，phase latency 也不要求相加等于 kernel latency。

存在 fixed/compiled schedule 时，以其 kernel estimate 计算 scale；只有 best/worst envelope 时分别保留折算区间，不静默选择中点。

## 8. 六类问题的消费关系

| 问题 | 必需输入 | 主要结论 |
|---|---|---|
| Tile pipeline 瓶颈 | CostedScheduleGraph、TileSight resource/recurrence/credit bounds 和 witness | compute/memory/sync/dependency limiting constraint |
| 跨层级搬运异常 | useful bytes、memory hierarchy prediction | 各层 traffic amplification |
| 缓存利用异常 | predicted hit rate、threshold policy | hit rate、阈值与低命中告警 |
| 计算–IO 重叠失败 | model-best 与 compiled/fixed witness | lost overlap、II gap 和约束来源 |
| 负载不均 | divergence facts、grid/block/cluster、occupancy、waves/tail | divergence、idle-SM ratio、tail penalty |
| 模型预测偏差 | model kernel estimate、KernelLatencyObservation | global scale、absolute/relative error、correlated timing |

## 9. 后续阶段与 Gate

### Phase 3：Resolved phase 与完整 schedule graph（已完成）

完成 resolver、`PhaseFactView`、`PhaseFactIndex` 和完整拓扑。此阶段不计算 cost、不调用 TileSight、不消费 runtime observation。

Gate：所有 executable actions、accesses、physical groups 和 transports 均能正反向追溯到 phase，或明确 unresolved；GEMM、elementwise/reduction、FFT 和 persistent Attention 保持完整结构。

完成证据：GEMM fresh compile 得到 20 phases、31 execution regions；persistent Attention 得到 234 phases、
354 execution regions 和 4 actors。两者均为 `cache_hit=false`，Phase 1–3 postcondition 与 strict round-trip
通过；elementwise/reduction/FFT 等结构合同由 Phase 3 实现 gate 覆盖。详细证据见
[`vNext Phase 3 实现报告`](internal/vnext-phase3-implementation-report-cn.md)和
[`Stage B B6 H200 非回归报告`](internal/maintainability-catalog-stage-b-b6-implementation-report-cn.md)。

### Phase 4：单一路径重构与 legacy 删除（下一阶段）

将 public API、cost component 和 bridge 迁到 vNext；随后删除旧 graph producer、旧 schedule plan 生产路径、legacy projector 的生产用途和第二套 validation/serialization 路径。

Gate：全仓只有一个 semantic producer、一个 schedule resolver 和一个 TileSight bridge 输入；GEMM/Attention 端到端不回归。

### Phase 5：Phase Cost Core

- 5A：冻结 phase-cost request/evidence/timing/composition contract；
- 5B：迁移 WGMMA、CUDA/SFU、sync、TMA/SMEM 和 capacity components；
- 5C：接入 H200 cache/traffic provider；
- 5D：形成 `CostedScheduleGraph` closure gate。

Gate：验收 kernel 关键路径 phase 全部具有可审计 cost；full/tail context 不混用；TileSight 与 diagnosis 消费同一 timing。

### Phase 6：TileSight 求解与完整 kernel aggregation

纯映射 `ResolvedPhase/Timing` 到 TileSight，计算 best/worst/fixed II、phase starts、resource order、first/steady/drain、grid waves 和 kernel total。

Gate：模型结果的 scope 为 device kernel；所有边界成本、假设和 envelope semantics 可追溯。

### Phase 7：负载与六类问题 Diagnosis

实现 divergence、grid/wave/tail 分析和六类 `PerformanceFinding`。Report renderer 只消费 findings，不重新解析 TIR、CUDA、TileSight 或 NCU 私有产物。

Gate：每类问题返回 `predicted_issue / not_detected / insufficient_evidence`；提供 runtime observation 时额外产生 kernel 级偏差与 NCU-correlated timing。

### Phase 8：Runtime 薄接缝与比例校准

本项目只实现 `KernelLatencyObservation` validator、comparability gate、全局 scale 和 correlated timing；NCU/CUPTI 采集、统计、日志及原始产物均由独立 runtime 项目交付。

Gate：不同 binary、shape、device、scope、clock/cache policy 明确拒绝比较；匹配输入可复现相同 scale 和 correlated result。

### Phase 9：代表性 kernel 与 TileOps 验收

覆盖 GEMM、elementwise、reduction 和 persistent Attention，随后扫描单-kernel TileOps。多-kernel Op composition 延后处理。

## 10. Runtime 并行任务

独立派工入口为 [runtime-ncu-work-order-cn.md](runtime-ncu-work-order-cn.md)。双方唯一启动依赖是共同审阅并冻结 `KernelLatencyObservation 0.1`；runtime 团队无需等待 Phase 3–7，也不得依赖或修改 adapter 内部 phase schema。

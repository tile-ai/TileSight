# TileSight for TileLang：NCU 运行期证据接入计划

> 状态：`superseded-by-runtime-work-order-v0.2`。本文保留为研究过程资料，不再作为当前派工或验收依据。
> 当前方案不实施 phase–SASS/source 关联，也不从 NCU 构造 phase 级 runtime trace；请以
> [H200 NCU 与运行时 kernel 计时工作任务书](runtime-ncu-work-order-cn.md)和
> [H200 性能分析工具交付计划](performance-analysis-delivery-plan-cn.md)为准。

状态：`draft-for-task-distribution`

目标版本：`runtime evidence schema 0.1`

派工入口：[NCU 运行期证据接入工作任务书](runtime-ncu-work-order-cn.md)

## 1. 目标与结论

本计划建设两条可以并行、最终在交叉校准模式汇合的路径：

```text
路径 A：NCU-only
deterministic runtime launch
  + versioned NCU collection profile
    -> immutable NCU report and collection manifest
    -> NcuProfileSnapshot
    -> TileSight runtime-only analysis
    -> RuntimeOnlyAnalysisReport

路径 B：完整 runtime schema / 交叉校准
validated static analysis artifacts
  + NcuProfileSnapshot
    -> RuntimeProfileBundle
    -> semantic/physical/runtime correlation
    -> TileSight model-versus-observation analysis
    -> RuntimeModelComparisonReport
```

路径 A 不依赖完整 runtime/correlation schema，可以先完成“只用 NCU 接入 TileSight”的独立交付；路径 B
同时冻结稳定 schema、静态关联和交叉校准边界。两条路径只共享一个很薄的采集产物约定：request identity、
NCU report、collection manifest、tool/device/action identity 和 artifact digest。

本阶段的交付目标不是图形界面，而是先冻结：

1. NCU 需要采集哪些原始信息；
2. 原始信息如何转换为稳定、版本化的 adapter-owned schema；
3. 运行期 observation 如何关联到 kernel、physical group、resolved region/phase；
4. 哪些信息可以送入 TileSight 做验证、诊断或校准候选；
5. 对无法归因或不同口径的数据如何显式降级，而不是生成伪 tile 结论。

最终形成四类可独立消费的产物：原始采集包、NCU 规范化快照、runtime-only 分析报告、静态模型—实测比较报告。后续热点、时间线和层级视图只消费这些稳定产物，不重新解析 NCU 私有输出。

## 2. 本阶段范围

### 2.1 包含

- NVIDIA Nsight Compute CLI 的受控启动、筛选、replay 和报告持久化；
- `.ncu-rep` 的版本化读取，以及 raw CSV 作为诊断/兼容旁路；
- kernel/range/action、launch、device、metric、source marker 和采集环境的规范化；
- 不依赖 TileLang 静态 plan 的 NCU-only → TileSight 分析；
- timing、occupancy、compute、scheduler/stall、memory/cache、instruction/source 六类指标；
- static artifact、NCU action、physical group 与 resolved phase 的分级关联；
- TileSight 预测和 NCU observation 的同 scope、同单位、同 cache/clock 条件比较；
- 模型验证、差异诊断和 calibration candidate 生成；
- 可重放 provenance、coverage、diagnostic 和 artifact hash。

### 2.2 不包含

- 国产芯片或非 NVIDIA profiler 适配；
- 热点 UI、timeline UI、HTML/Perfetto/Chrome Trace 输出；
- 由 NCU kernel 聚合指标反推未经证明的逐 tile 时间；
- 把一次 NCU 实测直接写回静态 semantic/physical facts；
- 自动接受 calibration candidate；
- 数值调试和数据访问错误调试工具；
- 用 NCU 替代 TileSight 的静态 pipeline、dependency 和 cost model。

## 3. NCU 能力边界

NCU 的第一版定位是 **runtime counter/profile evidence provider**，不是默认意义上的 tile timeline provider。

NCU 可以：

- 按 kernel name、kernel ID、launch 序号或 NVTX range 选择采集对象；
- 按 section 或 metric 选择计数器；
- 以 kernel、application、range 或 application-range 方式 replay；
- 导出 `.ncu-rep`，或输出 `raw/details/source` page 和 CSV；
- 通过 Python Report Interface 读取 range、action、metric、NVTX 和 source marker；
- 提供 kernel/range 聚合指标，以及部分 SM/source/SASS 等 instanced metric。

NCU 默认不能证明：

- 一个 kernel 内各 resolved phase 的实际开始/结束时间；
- warp scheduler 的完整实际交错顺序；
- kernel 聚合 cache hit rate 应如何无损分配给各 tile operation；
- 多个语义操作映射到同一 physical instruction group 时的唯一贡献比例。

因此，NCU 结果只有在存在 source/SASS、instruction fingerprint、独立 range 或受控差分证据时才能形成 phase/group 级 observation。其余指标保留在 kernel/range scope，不能按 FLOPs、bytes 或 phase 数量比例硬摊。

第一版不从 NCU 生成 `RealizedExecutionTrace`。只有未来获得带时间戳、能够覆盖 resolved phase 且具有可重放来源的直接 observation，才能进入该类型。

参考：

- [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [Nsight Compute Python Report Interface](https://docs.nvidia.com/nsight-compute/PythonReportInterface/index.html)

## 4. 缓存问题的责任边界

当前缓存缺口不能简单归类为“TileSight 模型错误”，它跨越三个边界。

### 4.1 TileLang adapter 的静态事实缺口

adapter 必须从 semantic access、index expression、grid mapping 和 physical transport 中提供：

- 每 CTA 请求和交付的字节量；
- 全 grid 的唯一地址 footprint；
- 哪些 grid/loop axis 改变地址，哪些 axis 保持地址不变；
- reuse domain、reuse distance 或无法证明 reuse 的 explicit unknown；
- global → L2 → L1/TEX → SMEM/register 的预期传输边界；
- cache policy、eviction/residency assumption 及其来源。

没有这些事实，任何后端都无法仅凭 `bytes` 正确推导跨 CTA 复用和缓存层级流量。

### 4.2 TileSight 的模型职责

TileSight 消费访问需求、资源能力、cache/communication 模型和 calibration evidence，产生：

- 每层级的预测 request/sector/byte demand；
- cache hit/miss 或等价的上下层流量关系；
- memory service cost 与 pipeline 关键路径影响；
- 无足够输入时的 bound/unknown，而不是伪精确值。

如果 adapter 已提供充分访问事实，但 TileSight 仍无法表达需要的 cache policy 或层级关系，才属于 TileSight backend/model capability gap。

### 4.3 NCU 的运行期证据职责

NCU 提供与一次实际运行绑定的观察值，例如：

- L1/TEX、L2、DRAM 的 request、sector、byte 和 throughput；
- 可用时的 hit rate、miss traffic 和 source/SASS 关联；
- 与 cache-control、replay mode、前序 workload 相关的 cache state；
- memory stall、scheduler stall 和 achieved utilization。

NCU observation 用于验证预测、暴露缺失事实和形成 calibration candidate。它不能替代静态地址等价分析，也不能单独证明“某个 tile 的缓存命中率”。

## 5. 架构与数据流

```text
Runtime target adapter
(TileLang entry or explicit argv)
          |
          v
    NcuLaunchPlan
          |
          v
    NCU collector
.ncu-rep + logs + manifest
          |
          v
   NCU report reader
          |
          v
  NcuProfileSnapshot
       /        \
      /          \
     v            v
NCU-only      Runtime correlator <--- AdapterProfileReport / vNext bundle
TileSight            |             Physical overlay / resolved graph
bridge               v
     |        RuntimeProfileBundle
     v                |
RuntimeOnly           v
AnalysisReport  TileSight cross-evidence bridge
                      |
                      v
          RuntimeModelComparisonReport
```

### 5.1 分层原则

1. NCU 原始报告是 immutable source artifact；normalize 不修改原报告。
2. `NcuProfileSnapshot` 只依赖 NCU report/manifest，不依赖完整 runtime schema 或 TileLang 静态 plan。
3. `RuntimeProfileBundle` 是 snapshot 与静态 facts/correlation 的可选富化层，不保存模型结论。
4. runtime-only 分析不得声称 tile/phase 归因；它只在 NCU action/range/source 可证明的 scope 上工作。
5. TileSight 预测不反填 runtime observation。
6. comparison report 可以同时引用 static fact、model estimate 和 runtime observation，但三者保持不同来源。
7. calibration candidate 是显式候选产物；只有通过独立 benchmark、重复性和适用域 gate 后才进入 calibration registry。
8. 无法归因的 metric 仍保留在 kernel/range scope，并降低 attribution coverage。

## 6. 输入接口

### 6.1 `RuntimeCollectionRequest`

公共输入采用 JSON。collector 实现只依赖 `target`、`selector`、`collection`、`environment` 和输出约定；
`static_artifact` 是交叉校准模式的可选附件，不是 NCU-only 采集的前置依赖。第一版建议如下：

```json
{
  "schema_version": "0.1",
  "request_id": "h200-gemm-k4096-001",
  "mode": "cross",
  "static_artifact": {
    "report_path": "profile-report.json",
    "facts_digest": "sha256:...",
    "kernel_stable_id": "kernel:...",
    "compiled_kernel_name": "main_kernel",
    "source_hash": "sha256:...",
    "binary_hash": "sha256:..."
  },
  "target": {
    "kind": "tilelang_entry",
    "file": "examples/kernels/gemm.py",
    "function": "build_kernel",
    "factory_args": {"m": 128, "n": 16896, "k": 4096},
    "specialization": {
      "block_M": 128,
      "block_N": 128,
      "block_K": 32,
      "num_stages": 3,
      "thread_num": 128
    }
  },
  "selector": {
    "device": 0,
    "kernel_name_base": "mangled",
    "kernel_name": "main_kernel",
    "launch_skip": 3,
    "launch_count": 1,
    "nvtx_include": []
  },
  "collection": {
    "metric_profiles": ["runtime-core-v1", "runtime-memory-v1"],
    "replay_mode": "kernel",
    "cache_control": "all",
    "clock_control": "none",
    "warmup_launches": 3,
    "repeat_count": 5,
    "timeout_s": 900
  },
  "environment": {
    "cwd": ".",
    "env_allowlist": ["CUDA_VISIBLE_DEVICES"]
  },
  "output_directory": "artifacts/runtime/h200-gemm-k4096-001"
}
```

NCU-only 使用 `"mode": "ncu_only"` 并省略 `static_artifact`。因此 collector、report reader、metric
discovery 和 NCU-only TileSight bridge 可以与完整 `RuntimeProfileBundle` schema 并行开发。

### 6.2 支持的 target

第一版支持两类 target：

- `tilelang_entry`：复用现有 FILE:FUNCTION、factory args 和 specialization 约定；
- `command`：显式 `argv: list[str]`、cwd 和受控环境变量，用于已有 runtime driver。

所有 command 必须以 argv 数组保存并以 `shell=False` 执行。collector 不接受一条未经解析的 shell command 字符串。

### 6.3 Static artifact binding（仅交叉校准模式）

交叉校准模式必须优先从已验证的静态 report/bundle 读取 identity，不允许用户用自由字符串覆盖。至少校验：

- `facts_digest`；
- compiled kernel name；
- generated source hash；
- binary/compiled artifact hash（存在时）；
- target architecture、device identity 和 launch geometry；
- TileLang/TVM/CUDA/adapter version。

runtime driver 在启动时写出一份 handshake manifest，说明本次实际执行使用的 artifact identity。静态 report、handshake 和 NCU action identity 不一致时，本次 correlation 失败，但原始 NCU 报告仍保留。

NCU-only 模式只要求 manifest 与 NCU action 的 tool/device/kernel/launch identity 自洽；它不等待
`facts_digest`、physical group 或 resolved phase schema。

### 6.4 Collection policy

`replay_mode`、`cache_control` 和 `clock_control` 是结果语义的一部分，必须写入每个 observation 的 provenance。

建议提供两个明确 profile，而不是混用：

- `isolated-cold`：kernel replay + cache control all，用于可重复的隔离测量；
- `application-state`：application replay + cache control none，用于保留应用建立的缓存状态，要求 workload 和 kernel matching 可重复。

模型校准所需频率应由外部锁频契约提供，NCU 使用 `clock-control=none`，并记录实际 clock observation。无法证明频率时不得命中 exact calibration。

## 7. Metric 信息模型

### 7.1 不冻结原始 NCU metric 名为公共 API

NCU metric 名、section 内容和芯片支持集合可能随版本/架构变化。公共 schema 使用 canonical metric identity，具体 NCU 名称由版本化 metric profile 映射：

```text
canonical metric
  -> ncu version range
  -> chip/architecture predicate
  -> requested raw metric(s)
  -> normalization formula
  -> unit and aggregation rule
```

每次采集都保存：NCU version、report reader version、chip、请求的 section/metrics、实际展开后的 raw metric 和 unsupported metric。

### 7.2 第一版 canonical metric categories

| 类别 | 需要整理的信息 | 主要分析用途 |
|---|---|---|
| action/launch | process、context、stream、kernel names、launch index、grid/block/cluster、register、SMEM | identity、scope 和 occupancy 对齐 |
| timing/cycles | duration、elapsed/active cycles、SM clock、memory clock | kernel/range latency 和时钟归一化 |
| occupancy | theoretical/achieved occupancy、active warps、resident blocks、limiting resource | 编译 occupancy 与运行期 occupancy 对照 |
| compute | SM/Tensor/SFU/LDST throughput、instruction mix | compute-bound 与执行单元利用率 |
| scheduler/stall | eligible/issued warps、issue efficiency、warp stall reasons、sampling coverage | 同步、依赖和 issue bottleneck |
| memory/cache | global/local/shared traffic、L1/TEX、L2、DRAM request/sector/byte、hit/miss/throughput | 搬运、cache 和复用偏差 |
| source/instruction | CUDA/PTX/SASS source marker、PC/address、opcode category、source-level instances | physical group/phase 关联 |

### 7.3 `RuntimeMetricObservation`

每个规范化 observation 至少包含：

```text
id
canonical_metric
raw_metric_name
value / instanced_values
unit
metric_type / subtype / rollup
scope_kind = kernel | range | sm | source | sass | unknown
scope_ref
repeat_index
collection_profile
replay_mode / cache_control / clock_control
source_ref / report_digest / reader_version
```

禁止在 reader 中做性能诊断。reader 只负责 lossless normalize；派生比例、预测比较和规则判断在后续 analyzer 中完成。

## 8. 运行期关联接口

### 8.1 关联层级

`RuntimeCorrelation` 使用以下 attribution 等级：

| 等级 | 含义 | 是否允许 phase 级比较 |
|---|---|---|
| `exact` | 唯一 source/SASS marker 或唯一 instrumented range 与 physical/resolved ID 对应 | 是 |
| `candidate` | instruction fingerprint、source span 和 actor context 能缩小到候选集合 | 只做集合级比较 |
| `aggregate` | 只能绑定到 kernel/range/region | 否，不拆分到 phase |
| `controlled_delta` | 通过受控变体或 microbenchmark 差分得到，且适用域明确 | 仅在证据契约允许时 |
| `unresolved` | 无法可靠归因 | 否 |

### 8.2 所需静态扩展

为实现 source/SASS 关联，physical overlay 后续需要补充或引用独立的 correlation evidence：

- generated CUDA source span/line；
- PTX/SASS instruction address 或稳定 instruction marker（可获得时）；
- physical instruction/control/transport group ID；
- semantic operation/access ID；
- resolved phase/actor/region ID（Phase 3 完成后）；
- compiler/source/binary identity。

这些字段是 correlation evidence，不改变 physical fact 本身的含义。

### 8.3 守恒规则

- 一个 NCU action 必须恰好绑定到一个 compiled kernel identity，或显式 unresolved；
- 一个 observation 可以关联一组 physical/resolved IDs，但必须保留 attribution level；
- kernel aggregate observation 不能同时伪装为多个 exact phase observation；
- source/SASS metric 的 instance 数和值必须原样保存；聚合后仍能回溯到原始 instance；
- correlation 冲突不能按优先级静默覆盖；保留候选和 diagnostic；
- NCU observation 不创建 semantic operation、physical group 或 resolved phase。

## 9. 送入 TileSight 的接口

### 9.1 两个消费接口

TileSight bridge 不直接解析 `.ncu-rep`，而是消费两个不同层级的 adapter-owned view。

NCU-only 路径：

```text
NcuRuntimeEvidenceView
  = action/range identity
  + normalized metrics and source instances
  + collection conditions
  + metric coverage and diagnostics
```

交叉校准路径：

```text
TileSightRuntimeEvidenceView
  = NcuRuntimeEvidenceView
  + static/model subject identity
  + comparable execution scope
  + correlation refs and attribution level
  + static/model refs
```

### 9.2 三种工作模式

1. **model-only**：现有静态 TileSight 路径，不要求 NCU。
2. **ncu-only**：只消费 `NcuProfileSnapshot`，输出 kernel/range/source scope 的 runtime 指标、瓶颈和规则诊断；不声明 semantic tile/phase 归因。
3. **cross**：组合静态 model 与 runtime observation，完成同 scope 比较、偏差诊断和 calibration candidate 生成。

`ncu-only` 是独立交付路径，不等待完整 correlation schema。`cross` 在其上增加 identity、scope 和
attribution gate，而不是重新实现 NCU collector/reader。

### 9.3 可比性检查

比较前必须同时满足或显式记录：

- kernel body、range 或 phase scope 一致；
- cold/application cache state 一致；
- replay mode 和并发语义可比较；
- 设备、频率和功耗状态可解释；
- shape、dtype、specialization、grid/block 和 binary identity 一致；
- metric unit、rollup 和 instance aggregation 一致；
- 多次采样的稳定性达到配置阈值。

不满足时报告 `not_comparable`，不因为数值接近而接受比较。

## 10. 输出结果

### 10.1 原始采集包

```text
collection-request.json
ncu-launch-plan.json
runtime-handshake.json
collection-manifest.json
profile.ncu-rep
profile.raw.csv
ncu.stdout.log
ncu.stderr.log
artifact-digests.json
```

`.ncu-rep` 是权威原始来源；CSV 用于人工排障和 reader 兼容回归，不作为唯一事实源。

### 10.2 `NcuProfileSnapshot`

NCU-only 路径的最小规范化产物：

```json
{
  "schema_version": "0.1",
  "session": {},
  "environment": {},
  "collection_policy": {},
  "actions": [],
  "metric_observations": [],
  "source_markers": [],
  "coverage": {},
  "diagnostics": [],
  "artifacts": []
}
```

它不包含 `facts_digest`、physical/resolved ID 或静态模型结论，可以在完整 runtime schema 冻结前独立实现和发布 fixture。

### 10.3 `RuntimeProfileBundle`

```json
{
  "schema_version": "0.1",
  "ncu_snapshot_ref": "sha256:...",
  "subject": {},
  "correlations": [],
  "coverage": {},
  "diagnostics": []
}
```

### 10.4 分析报告

`RuntimeOnlyAnalysisReport` 至少包含：

- NCU action/range/source identity；
- timing、occupancy、compute、stall、memory/cache 和 source 指标；
- NCU-only bottleneck/rule diagnostics；
- metric/replay/cache/clock coverage；
- 明确的 `tile_attribution=unavailable`，除非 source instance 自身具有直接证据。

`RuntimeModelComparisonReport` 至少包含：

报告至少包含：

- subject、static/model/runtime artifact identity；
- kernel/range/region/phase 各 scope 的可比较性；
- predicted latency/resource demand/cache traffic；
- observed duration/counter/utilization/stall/cache traffic；
- delta、ratio、样本分布和置信状态；
- attribution 和 metric coverage；
- `compute_bound`、`memory_bound`、`latency_or_sync_bound`、`mixed`、`unknown` 等诊断候选及证据；
- cache/traffic、occupancy、overlap、stall 和 model-gap diagnostics；
- calibration candidates；
- 不支持、缺失和冲突项。

第一版只输出严格 JSON 和简短文本摘要。后续可视化直接消费上述 schema。

## 11. CLI 与 Python API 草案

为便于任务独立开发，collector、normalize、NCU-only analyze、correlate 和 cross analyze 不合并成一个不可拆分命令：

```text
tilesight-tilelang runtime collect REQUEST.json
tilesight-tilelang runtime normalize COLLECTION_DIR
tilesight-tilelang runtime analyze-ncu NCU_PROFILE.json
tilesight-tilelang runtime correlate STATIC_REPORT.json NCU_PROFILE.json
tilesight-tilelang runtime compare STATIC_REPORT.json RUNTIME_PROFILE.json
```

对应 Python API：

```python
collect_ncu(request) -> RuntimeCollectionResult
normalize_ncu_report(report_path, manifest) -> NcuProfileSnapshot
analyze_ncu_profile(snapshot) -> RuntimeOnlyAnalysisReport
correlate_runtime_profile(snapshot, static_bundle) -> RuntimeProfileBundle
compare_runtime_profile(static_bundle, runtime_bundle) -> RuntimeModelComparisonReport
```

API 必须允许从已有 `.ncu-rep` 开始 normalize/analyze，便于远端采集、本地分析和离线复现。

## 12. 任务包与依赖

任务分为两条并行泳道：

```text
NCU 泳道：WP1 collector -> WP2 reader -> WP3A NCU-only TileSight
Schema/交叉泳道：WP0 schema -> WP3B correlator -> WP5 cross analysis
共享 metric 工作：WP4
发布收口：WP6
```

WP0 与 WP1/WP2 同时启动。WP1/WP2 只需要提前约定最薄的 collection envelope 和 artifact 命名，不等待完整
`RuntimeProfileBundle`、correlation 或 comparison schema 冻结。

### WP0：完整 runtime/correlation schema

交付：

- `RuntimeProfileBundle`、`RuntimeModelComparisonReport` schema；
- correlation、scope、attribution 和 comparability vocabulary；
- NCU version/chip → raw metric mapping contract；
- 正负 JSON fixtures 和 strict validator。

Gate：raw metric 不泄漏为公共语义；scope、unit、provenance、attribution 和 coverage 均不可省略。

### WP1：NCU collector

依赖：无完整 schema 依赖；启动前只约定最小 `NcuCollectionEnvelope`、目录结构和 artifact digest 规则。

交付：

- target adapter 和 `NcuLaunchPlan`；
- 最小 `RuntimeCollectionRequest`/collection manifest；
- kernel/NVTX/launch selector；
- replay/cache/clock policy；
- `.ncu-rep`、CSV、日志和 manifest 原子持久化；
- timeout、退出码、权限和部分失败处理。

Gate：同一请求可重放；任何失败均保留 command、日志和 artifact 状态；不使用 shell 拼接。

### WP2：NCU report reader 与 normalizer

依赖：无完整 schema 依赖；可与 WP0、WP1 并行，使用保存的 `.ncu-rep` fixture。

交付：

- Python Report Interface reader；
- range/action/metric/source marker lossless normalize；
- 独立 `NcuProfileSnapshot`；
- raw CSV 诊断 reader；
- unit、instanced metric、rollup 和 unsupported metric 处理；
- reader/version compatibility matrix。

Gate：同一 report 重复 normalize 得到相同 digest；所有原始 metric 可回溯；未知 metric 不丢失；不需要 static report 即可完成。

### WP3A：NCU-only TileSight bridge

依赖：WP2；不依赖 WP0、static plan 或 Phase 3。

交付：

- `NcuRuntimeEvidenceView`；
- NCU-only metric/bottleneck analyzer；
- `RuntimeOnlyAnalysisReport`；
- 明确的 kernel/range/source scope 和 tile-attribution boundary。

Gate：单独给定 `NcuProfileSnapshot` 即可完成 TileSight runtime-only 分析；报告不伪造 tile/phase identity。

### WP3B：Runtime/static correlator

依赖：WP0、WP2；与 Phase 2/3 identity contract 对齐。

交付：

- action ↔ compiled kernel identity；
- source/SASS ↔ physical group；
- physical group ↔ resolved phase/region；
- exact/candidate/aggregate/controlled-delta/unresolved attribution；
- coverage 和冲突 diagnostics。

Gate：kernel aggregate metric 不会变成伪 phase metric；identity mismatch fail closed。

### WP4：Metric profiles 与缓存/流量证据

依赖：WP2；可与 WP0、WP3A、WP3B 并行。canonical 名称先在 NCU 泳道形成 draft，WP0 冻结公共契约。

交付：

- `runtime-core-v1`、`runtime-memory-v1`、`runtime-source-v1`；
- cold/application-state 两种 collection policy；
- cache、traffic、occupancy、stall canonical observations；
- NCU 不支持项和 replay/cache perturbation diagnostics。

Gate：所有派生量有 raw metric refs、单位和公式；cache state 不明时不声称 exact hit behavior。

### WP5：TileSight runtime evidence bridge

依赖：WP0、WP3B、WP4，以及可消费的 resolved/model ID mapping。NCU-only bridge 已由 WP3A 交付，本包只负责 cross 模式。

交付：

- cross-mode `TileSightRuntimeEvidenceView`；
- scope comparability validator；
- predicted/observed comparison；
- bottleneck/model-gap diagnostics；
- calibration candidate builder。

Gate：runtime evidence 不修改 static facts；不可比较项明确拒绝；candidate 不自动进入 calibration registry。

### WP6：验证、发布与维护资料

依赖：WP1、WP2、WP3A、WP3B、WP4、WP5。

交付：

- GEMM、reduction、elementwise、persistent Attention 四类 fixture/evidence pack；
- 单 pass、多 pass、cold cache、application cache、source correlation 覆盖；
- 用户指南、metric dictionary、排障和版本兼容文档；
- schema changelog 和最小发布清单。

Gate：离线重放不依赖原始运行环境；报告可追溯到 static facts、NCU action、raw metric 和原始 `.ncu-rep`。

### WP7：可视化（延期）

本任务不阻塞 runtime evidence 发布。后续只基于稳定 schema 实现热点、timeline、层级流量和缓存视图，不允许 UI 建立第二套 NCU parser 或诊断逻辑。

## 13. 里程碑

| 里程碑 | 完成条件 | 可并行任务 |
|---|---|---|
| M0 薄边界 | collection envelope、目录和 digest 约定完成；不等待完整 schema | WP1、WP2 |
| M1 NCU 可用 | 可采集并离线生成 `NcuProfileSnapshot` | WP1、WP2、WP4 |
| M2 NCU-only 可分析 | snapshot 可直接进入 TileSight 并生成 runtime-only 报告 | WP3A、WP4 |
| M3 完整契约/关联 | schema 冻结；kernel/source/physical/resolved 分级关联可审计 | WP0、WP3B |
| M4 可交叉分析 | TileSight 预测与 NCU observation 同口径比较 | WP5 |
| M5 可发布 | 四类 workload evidence、文档、兼容矩阵和发布清单完整 | WP6 |

## 14. 第一版验收矩阵

| 能力 | 最低验收结果 |
|---|---|
| 采集选择 | 唯一 kernel launch 或 NVTX range 可稳定命中 |
| 原始产物 | `.ncu-rep`、manifest、日志和 digest 完整 |
| NCU-only | 不提供 static report 也能生成 `NcuProfileSnapshot` 和 runtime-only 分析 |
| 规范化 | action、metric、unit、instance、source、provenance 不丢失 |
| 身份绑定 | static、handshake、NCU action 三方一致；冲突 fail closed |
| 指标覆盖 | timing、occupancy、compute、stall、memory/cache、source 六类有明确 coverage |
| 关联 | exact/candidate/aggregate/unresolved 可区分，不做伪 phase 分摊 |
| 模型比较 | 只比较相同 scope/cache/clock/shape/binary 的数据 |
| 缓存分析 | 同时展示静态需求、NCU 层级流量和差异；未知 reuse 不伪造 |
| 校准 | 只生成 candidate，带样本、适用域、版本和 raw evidence |
| 离线复现 | 无 GPU 环境可从保存产物重建规范化和比较报告 |

## 15. 风险与必须提前冻结的决定

1. **NCU 版本漂移**：section/metric 可能变化；必须版本化 metric profile，并保存展开后的 raw metric 清单。
2. **replay 改变语义**：kernel replay、cache flush 和 launch serialization 会影响 observation；collection policy 必须进入结果身份。
3. **多 pass 不确定性**：应用或 kernel 不可重复时不得合并为精确结果；报告重复性和 matching coverage。
4. **锁频口径**：NCU 自己的 clock control 与既有 1500 MHz calibration 不能混淆；采用外部锁频契约并记录实际状态。
5. **tile 归因过度**：大部分 counter 是 kernel/range aggregate；没有 source/range/delta proof 时保持 aggregate。
6. **Phase 3 依赖**：没有 `ResolvedScheduleGraph` 时，允许关联到 kernel/physical group，但 phase-level analysis 必须 partial。
7. **私有报告兼容性**：优先使用官方 Python Report Interface；`.ncu-rep` 与 reader 版本组合必须进入兼容矩阵。
8. **metric 采集开销**：section 不求一次全收；按 core/memory/source profile 分组，并记录 replay pass 和开销。
9. **缓存结论口径**：clean-cache 和 application-state 结果必须并列保存，不能互相替代。
10. **后续可视化**：现在先保证 schema 能表达 instance、scope、hierarchy 和 correlation；不提前绑定具体图形格式。

## 16. 发布完成定义

本阶段只有同时满足以下条件才可以标记为 `runtime-evidence-v0.1`：

- 公共 request/profile/comparison schema 已冻结并有 strict validator；
- collector、reader、NCU-only bridge、correlator、cross-mode TileSight bridge 均可独立运行；
- 没有 static report 时可以完成 NCU-only 分析；提供 static report 后可以在同一 snapshot 上增加 cross 分析；
- 保存的 `.ncu-rep` 可以在无 GPU 环境完成 normalize 和 analyze；
- 所有 model/runtime 比较均通过 scope、cache、clock 和 artifact identity gate；
- aggregate metric 不会生成伪 tile/phase observation；
- 四类代表性 workload 形成可重放 evidence pack；
- metric dictionary、用户指南、排障、兼容矩阵和 changelog 完整；
- 后续 UI 无需读取 NCU 私有格式即可实现热点、层级和 timeline 视图。

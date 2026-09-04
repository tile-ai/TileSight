# H200 访存 Phase 代价修订计划

日期：2026-09-04
状态：v0.4；设计已通过，T0 实现于 2026-09-04 通过独立 `CODE_PASS`。

T0 已冻结以下边界：

- 只有当前 operation 的 region 祖先链能够证明 `threadIdx.*` 与 `T.Parallel` 分布时，direct global LD/ST stream 才标为 exact；无关、缺失、歧义 thread binding 均保留为 unresolved；
- actor/warp-specialized execution domain 必须等待正式 physical-overlay resolver，T0 不接受调用者手写的 physical thread count；
- cache provider 只提供逐层 bytes 与 service time；每个层级的 blocking/deferred、offset 及其 owner 由独立绑定给出；
- blocking projection 的 provenance 只能由 resource service 派生；正式 v2 evidence 同时保存 local completion、逐资源 service、完成关系、owner 链与 `max(local, blocking intervals)` 组合结果；
- 锁频 H200 真实 TileOps ReLU TIR gate 为 `35 passed`；本地相关回归为 `112 passed, 1 skipped, 137 subtests passed`，独立审阅结论为 `CODE_PASS`。

## 1. 为什么需要修订

H200 P3 v2 使用 204 个未参与拟合的 coalesced-store 案例验证：

```text
CUPTI kernel activity
≈ device admission
 + TileSight scheduled body
```

结果的整体中位绝对误差为 11.741%，但 44/204 个点超过 25%，最大误差 98.131%。失败同时包含低并发下的严重低估和 2 KiB 分区内的高估，不能通过一条最终 residual 修正。由于三个 payload 分别完整分配给三张不同 GPU，2 KiB effect 与 GPU 个体 effect 尚未分离，必须先做 crossover 复现。

现有 transfer cost 的核心公式是：

```python
service = startup + bytes * active_physical_sms / device_bandwidth
latency = max(service, one_clock_period)
```

它把 `semantic_threads` 声明为不影响代价的不变量；启用 cache provider 后，又使用层级 service 重新构造 latency，原有 completion 信息不会被保留。P3 已经证明这两个边界不足以描述当前 TileOps 需要的 direct LD/ST workload。

完整证据和失败分布见 [P3 v2 验证报告](validation/h200-admission-additivity-v2-20260904-cn.md)。

## 2. 本轮只解决什么

本轮只修订普通、理想合并的 global LD/ST Phase 代价，先闭合 `fragment -> global` store，再以同一接口扩展其他 direct-access 路径。

不在本轮处理：

- Phase 如何从 TIR 建立；
- 地址冲突和非合并访问；
- shared-memory bank conflict；
- 特定 kernel 名或算子类别的经验修正；
- target TileOps kernel 的完整时间拟合；
- device admission surface 的重新拟合。

“Phase 中包含什么 Work”仍由 semantic tree 和 lowering 决定。本文只规定一项已知 Work 怎样获得可供 TileSight 消费的时间。

## 3. 三个建模问题

### 3.1 完成延迟和资源服务必须分开

对同一个 transfer Work，内部先产生三类量：

```text
local_completion_s
    该 CTA 从开始执行访问循环，到最后一个必要结果可用或写请求可退休的时间

blocking_resource_service
    必须在当前 Phase 完成前结束的共享资源服务

deferred_resource_service
    当前 Phase 返回后仍可继续排空的流量；只有有限容量造成的 backpressure
    才能重新阻塞后续 Phase
```

现有 TileSight `Timing` 直接支持第一、二类：

```python
Timing(
    latency=phase_completion_s,
    resources=(
        ResourceTiming(resource=..., service_time=...),
        ...
    ),
)
```

现有 `PhaseCostEvidence` 还要求每个 resource interval 都不能超过 phase latency，因此不能把第三类伪装成当前 Phase 的 `ResourceTiming`。adapter 内部先使用可审计的结构：

```python
@dataclass(frozen=True)
class LocalCompletionContribution:
    latency_s: float
    calibration_id: str
    source_id: str
    payload_digest: str
    assumptions: tuple[str, ...]

@dataclass(frozen=True)
class ResourceServiceContribution:
    resource: str
    service_time_s: float
    offset_s: float
    completion_relation: Literal["blocking", "deferred"]
    calibration_id: str
    source_id: str
    payload_digest: str
    assumptions: tuple[str, ...]

@dataclass(frozen=True)
class TransferCostContribution:
    local_completion: LocalCompletionContribution
    resource_services: tuple[ResourceServiceContribution, ...]
```

每项 service 与自己的 owner、source、digest 和 offset 直接绑定，不使用两个位置无关的 tuple。最终投影分两种：

```text
blocking service
  → 保留在当前 transfer Phase
  → phase latency 至少覆盖 local completion 和全部 blocking interval

deferred service
  → 不进入当前 PhaseCostEvidence
  → 若会限制持续执行，则投影为独立异步 memory actor/phase
  → 通过有限 buffer/token 与 producer 建立 backpressure
```

只有被实验识别为 blocking 的 service 才允许使用现有规则：

```text
phase_completion_s = max(
    local_completion_s,
    max(offset_s + blocking_service_s),
)
```

如果 HBM writeback 被识别为 deferred，当前 store Phase 可以在 L2/写队列接受后完成；HBM drain 由独立异步 Phase 占用 `memory.ddr`，有限 buffer 只在容量耗尽时对 producer 形成依赖。这样既不把 drain 无条件计入短 kernel completion，也不从长流水的资源约束中删除 HBM。

deferred Phase 的 kernel-completion 端点语义同时冻结：

- 默认不连接 `kernel_completion_sink`；
- producer 只通过 buffer credit 耗尽产生的 backpressure edge 等待它；
- 最后一轮 producer 完成后，不为了模型中的 HBM 物理排空而人为增加 terminal drain；
- 只有 CUDA/H200 completion 合同或独立实验能够证明必须等待的 drain，才允许显式连接 sink；
- `model_native` 的 kernel body 计算必须只等待 sink 可达的 Phase，不能因为某个异步 Phase 存在就把它的结束时间自动计入总 latency。

如果当前 TileSight 不能表达 `kernel_completion_sink` 可达性，或仍无条件等待所有 Phase，deferred 路径必须明确返回 unsupported。不得用删除 HBM demand 或把全部 HBM service 塞回 store Phase 的方式绕开。

T0 不预先决定某条 memory service 是 blocking 还是 deferred。若 T2 实验需要 deferred 路径、但现有 TileSight DAG 无法表达相应 async phase 与有限 buffer，则该路径保持数值不支持，不能退回“全部 service 取 max”。

CUPTI 的 zero/nonzero 配对用于从测量中剥离 device admission并得到总 body observation，是进一步分解 `local_completion_s` 与 service slope 的前提；配对本身不能完成二者分解，也不成为第三个 timing owner。

### 3.2 代价必须消费真正影响它的参数

现有 Work key 已有 `bytes`、`request_bytes`、`dtype`、`engine`、source/target scope 和 semantic threads。普通理想合并访问改用结构化 stream，不能用一组字段同时概括不相同的 read 和 write：

```python
@dataclass(frozen=True)
class ExactAccessStreamFact:
    direction: Literal["read", "write"]
    total_logical_bytes: int
    participating_threads: int
    semantic_access_bytes: int
    total_access_count: int
    max_accesses_per_thread: int
    coalescing_policy: Literal["ideal_contiguous"]
    source_access_ids: tuple[str, ...]

@dataclass(frozen=True)
class UnresolvedAccessStreamFact:
    direction: Literal["read", "write"] | None
    known_fields: tuple[tuple[str, int | str], ...]
    unresolved_fields: tuple[str, ...]
    source_access_ids: tuple[str, ...]
    reason_code: str
```

定义：

- `participating_threads`：该 Phase 中至少执行一次该 stream 访问的线程数；
- `semantic_access_bytes`：TIR 中一次语义访问在一个参与线程上搬运的连续字节数，不声称等于最后一条 SASS 的宽度；
- `total_access_count`：该 stream 在一个 Phase occurrence 中执行的动态访问总数；
- `max_accesses_per_thread`：任一参与线程在一个 Phase occurrence 中执行的最大动态访问次数；
- `ideal_contiguous`：仅声明本项目的可实现性能上界假设，不声称分析访存冲突。

read 和 write 具有不同线程数、访问宽度或轮数时，分别保存两个 exact stream；`read_write` 不作为模糊的单项值。对 `ExactAccessStreamFact` 必须满足：

```text
total_logical_bytes == total_access_count * semantic_access_bytes
participating_threads <= execution-domain threads
max_accesses_per_thread >= ceil(total_access_count / participating_threads)
```

字段来源合同：

- direction、访问 dtype/lanes、循环次数和 predicate 来自 semantic tree；
- actor/execution-domain threads 来自 resolved schedule graph；
- warp specialization 等由 lowering 新增的线程绑定只能来自 physical overlay；
- `participating_threads` 和 `max_accesses_per_thread` 由上述事实的交集计算，必须保存 source IDs 与证明；
- predicate、循环或线程绑定不能证明时，产生 `UnresolvedAccessStreamFact`；未知字段不填 0、1 或任何猜测值，也不进入 v2 calibration。

calibration 使用同一种 `semantic_access_bytes` 定义，并绑定 TileLang/TVM 版本；SASS 只验证编译器确实生成目标方向的访问并记录实际 lowering 结果，不把事后观察的 SASS 宽度偷偷改写为 semantic key。

禁止把 `grid`、算子名、kernel 名或 P3 case ID 加入 Work identity。grid、resident CTA、active SM 和 wave 已经由 `WorkCostContext` 提供，只能作为 context variables 使用。

### 3.3 必须区分内存层级的两种作用

普通 store 至少包含：

```text
线程发出请求
  → L2 / 写队列接受请求
  → 数据最终写回 HBM
```

短 kernel 的 CUPTI completion 可能主要受前两步限制；持续、多 wave 的吞吐又可能最终受 HBM 限制。不能把“逻辑写入字节”无条件转换成同一个 HBM service，也不能把 HBM writeback 永远从 DAG 中删除。

本轮不预先写死二者的转折公式。独立实验先排除 GPU 个体效应，再判断以下两个假设：

1. **并发饱和假设**：service rate 主要由 participating threads、active CTA 和 resident CTA 决定；
2. **有限缓冲假设**：短 grid 主要表现为 L2/写队列接受，累计流量超过容量后才出现 HBM steady slope。

只有测量能够区分后，才决定 v2 contribution 是单一 blocking 有效带宽曲面，还是“L2 blocking service + deferred HBM async phase + finite buffer”。不能从当前 44 个失败点直接选择实现。

## 4. 独立 microbenchmark 设计

### 4.1 数据集职责

冻结三套实验刺激互不重叠的数据，并让工具机械限制其用途：

| 数据集 | 用途 | 是否允许拟合 |
|---|---|---|
| calibration | 拟合 completion 与 service 参数 | 是 |
| holdout | 检验同一 workload 的插值和外推边界 | 否 |
| P3 replacement | 验证 admission + TileSight body 的最终可加性 | 否 |

现有 204 个 P3 v2 点永远只保留为失败验证证据，不进入 calibration 或 holdout。T1 同时冻结三套具体 case inventory；其中 P3 replacement 只冻结样本配置和 `SampleStimulusIdentity`，不需要提前知道未来 model digest。模型拟合工具只接受 `role=calibration` 的 index；holdout 和 P3 analyzer 都要求一个已经冻结的 model/pack digest，并拒绝把自己的测量输出写回 pack。

身份分成两层：

```text
SampleStimulusIdentity
  = workload facts and parameters
  + launch topology
  + target architecture/SKU
  + relevant source/SASS contract digest

ObservationIdentity
  = SampleStimulusIdentity
  + dataset role
  + GPU UUID / replication label
  + repetition index
  + run identity
```

`SampleStimulusIdentity` 明确不包含 dataset role、repeat index、run identity、测量结果或模型预测。calibration、holdout 和 P3 的正式 acceptance stimulus 集合必须两两不相交，才能真正检查训练—验收泄漏。

同一个 stimulus 可以在多张同型号 GPU 或多个 repetition 上复测，但这些 observation 必须登记为该 stimulus 的 replication，不能冒充新的 holdout/P3 参数点，也不能用于证明未见输入的泛化能力。若为了 GPU×payload crossover 有意跨数据集复测同一 stimulus，它必须预先列入 `replication_only` 集合，从三套 acceptance 集合中排除，只用于检验 GPU 个体效应。

benchmark source、runner 和 SASS verifier应由三套数据共同复用并绑定同一 digest，不能为了制造“source 不相交”而写三份行为可能漂移的程序。

### 4.2 Completion 实验

目标：测得单个物理 wave 内 direct LD/ST 的局部完成时间，而不是整机饱和带宽。

使用成对的、可识别的实验设计：固定总逻辑字节和预期资源流量，只改变 CTA 内发射形态。扫描维度：

- participating threads：8、32、64、128、256、512；
- semantic access bytes：4、8、16；
- max accesses per thread：1、2、4、8、32、128、512；
- dependency chain：无跨访问依赖、显式串行依赖；
- direction：先 write，随后 read；
- 地址：lane-major、连续、互不重叠；
- grid：小于一 wave与恰好一 wave，用于确认跨 SM 并行后 latency 是否稳定。

每个点使用同 topology 的 zero-work twin，CUPTI 交替采集。设计矩阵必须包含“总字节相同但 threads/访问次数/访问宽度不同”的正交对照；拟合前检查设计矩阵满秩，否则不能声称区分 completion、issue 与 service。根据独立的重复次数扫描拟合每轮斜率与固定部分；保留原始 tuple 和置信区间。

### 4.3 Service 实验

目标：固定 CTA 内访问形态，只改变并行 CTA、总字节和 wave，测量 shared/L2/HBM 的持续服务能力和饱和转折。

扫描维度：

- 总 launch bytes 从明显小于 L2 到明显大于 L2；
- active CTA 数与 resident CTA 数分别变化；
- full wave、multi-wave 与 tail；
- write-only、read-only；
- 地址不复用；另设明确复用案例只用于验证 cache projector，不混入 direct streaming calibration。

每张参与实验的 H200 都必须覆盖多个 payload；用于比较 payload 趋势的配置要么全部在同一张 GPU 上运行，要么使用完整 crossover，使 GPU 和 payload 不再一一绑定。service 对照必须保持参与线程、语义访问宽度、每线程访问轮数和 dependency chain 不变。所有结果同时记录 CUPTI activity、TileSight cache projection、总逻辑字节和预测的逐层物理字节。实验判断依据是跨 GPU 可复现的变化趋势和独立 holdout，不用单个点决定模型。

### 4.4 数据选择与一次揭盲

流程固定为：

```text
只读取 calibration 数据
  → 选择字段、公式和参数
  → 冻结公式、支持域、源码与 calibration-pack digest
  → holdout analyzer 核验冻结 digest 后一次揭盲
  → PASS：允许进入产品实现
  → FAIL：保存诊断并废弃该 holdout；修模后必须生成新的 holdout manifest

产品实现与 pack 再次冻结
  → P3 replacement 一次揭盲
  → P3 永不参与模型选择
```

三个预冻结 case manifest 不只绑定 case ID，还绑定 `SampleStimulusIdentity`、完整配置、角色、GPU×payload crossover、测试源码、runner 和 SASS 规则。实际采集时，每套数据分别生成 run envelope，以 `ObservationIdentity` 绑定 stimulus、case-manifest digest、model/pack digest（若该角色需要）、binary/SASS 和 run identity。拟合程序、holdout analyzer 和 P3 analyzer 分别拒绝不属于自己角色的输入，并共同验证 acceptance stimulus 跨角色不相交、observation 唯一以及 replication 不进入精度点计数。

### 4.5 编译与设备证据

沿用已经通过审阅的 H200 harness：

- 锁定 SM 1500 MHz、显存 3201 MHz；
- CUPTI activity 作为唯一 GPU kernel 时间；
- 每次保存 GPU UUID、时钟样本、占用、编译命令、source/binary/SASS digest；
- SASS 证明目标访问存在，且没有未声明的 load、store、TMA 或 atomic；
- 每次 launch 使用不重叠地址，避免把地址复用误作 throughput；
- 不启动 PowerPoint、GUI 或其他占用 GPU 的程序。

## 5. 代码边界

### 5.1 不改变的接口

- `LogicalWorkSpec` 继续表达 Phase 的逻辑工作；
- `CalibrationRequirement` 继续冻结 Work 与 context 字段；
- blocking `PhaseCostEvidence` 继续记录最终 `latency_s` 和逐资源 service，并增加向后兼容的逐资源 provenance；
- TileSight 的单 Phase 接口继续消费 `Timing` 与 `ResourceTiming`；若实验证明需要 deferred service，则通过独立 async Phase 与有限 buffer 表达，不破坏单 Phase 不变量；
- cache projector 继续只负责层级流量，不负责线程访问循环的 completion。

### 5.2 需要版本化修改的接口

1. 为 direct LD/ST Work 增加第 3.2 节的可证明字段；
2. 增加新的 transfer completion calibration model；旧 `transfer_bandwidth` 不原地改义；
3. oracle 先得到 `TransferCostContribution`，再按 blocking/deferred 关系组成一个或多个 `PhaseCostEvidence`；
4. cache provider 可替换层级 resource services，但不得覆盖 `local_completion_s`，也不得自行决定 blocking/deferred；
5. `PhaseCostEvidence` 增加 `resource_provenance`，每项 service 按 resource 精确绑定 calibration ID、source ID、payload digest 与 assumptions；新路径要求 resource 集合一一相等，旧 evidence 可使用明确的 legacy schema/default；
6. 若需要 deferred service，新增 async memory actor/phase 与 finite-buffer relation 的版本化 lowering，不把它塞回原 Phase。

建议的正式 evidence 记录为：

```python
@dataclass(frozen=True)
class ResourceCostProvenance:
    resource: str
    calibration_id: str
    source_id: str
    payload_digest: str
    assumptions: tuple[str, ...]

@dataclass(frozen=True)
class PhaseCostEvidence:
    # 既有字段保持
    resource_provenance: tuple[ResourceCostProvenance, ...] = ()
```

新 transfer 路径必须满足 `resources.resource == resource_provenance.resource` 的集合和唯一性完全一致。异步 memory Phase 也生成自己的 `PhaseCostEvidence` 与逐资源 provenance；owner 不得只留在 oracle 临时对象或 audit sink 中。

建议使用新 model kind，例如：

```text
transfer_completion_service
```

并发布新的 calibration pack 版本。旧 pack 保留用于重放历史报告，不修改原文件。

## 6. 实施阶段与 Gate

### T0：冻结字段与贡献接口

交付：exact/unresolved access-stream 类型、结构化 contribution/provenance、blocking/deferred 分类、kernel-completion sink 和两种 DAG 投影合同。

Gate：

- 每个 blocking Phase 的 `PhaseCostEvidence -> TileSight Timing` 结构不变；
- completion、每个 resource service、offset 与 owner 可以逐项审计；
- deferred service 不得违反 `resource interval <= phase latency`；
- deferred Phase 默认不连接 kernel-completion sink，只有 backpressure 可进入 producer critical path；
- cache provider 替换 resource 后 completion 不消失，也不能擅自改变 blocking/deferred；
- 真实 TileOps TIR 正例、predicate 反例、混合 read/write 和 unresolved stream 的 contract tests 通过；
- unresolved stream 不含伪造数值且绝不生成 calibration key；
- 新 transfer evidence 的 resource 与逐资源 provenance 一一对应并长期保存在正式结果中；
- 既有测试保持通过。

### T1：冻结独立实验清单与 runner

交付：calibration、holdout、P3 replacement 三份 digest 固定的具体 case inventory，以及三者共用的 CUPTI runner/SASS verifier。

Gate：

- 三套 acceptance `SampleStimulusIdentity` 集合两两不相交且角色不可互换；`ObservationIdentity` 在每套采集中唯一；共用 source/runner/verifier digest 完全相同；
- 跨 GPU/重复 observation 只作为 replication；预声明的 crossover stimulus 不进入 holdout/P3 acceptance 点数；
- 不读取现有 P3 latency 生成任何模型参数；
- payload 与 GPU 使用 crossover 分配，不再完全混杂；
- completion/service 设计矩阵通过满秩检查；
- 本地编译 smoke 和证据完整性测试通过。

### T2：只用 calibration 数据采集与冻结模型

交付：completion/service calibration 原始证据、拟合结果、公式、支持域与冻结 pack digest。

Gate：

- 所有 calibration 点均满足设备和 SASS 合同；
- completion 与 threads/request rounds 的趋势可复现；
- service 实验能区分第 3.3 节的候选假设；若不能区分，则停在报告，不写入产品模型；
- 模型选择和拟合过程没有读取 holdout 或 P3 结果。

### T3：一次揭盲独立 holdout

交付：绑定冻结 pack digest 的 holdout 报告。

Gate：

- 每个受支持点绝对相对误差不超过 25%；
- 每个参数分组的最大误差不超过 25%；
- GPU×payload crossover 结论一致；
- 失败时该 holdout 立即退役，不允许查看结果后修改同一 pack 再重用。

### T4：接入正式 oracle

交付：新 calibration pack、versioned resolver、cache composition 和审计证据。

Gate：

- 正式入口仍走 `TileLangWorkloadCostOracle -> TileSight model_native`；
- 没有 kernel/family/case 特例；
- 缺少新字段或超出 calibration domain 时明确降级或停止，不静默套用；
- CPU contract 与 H200 定向回归通过。

### T5：重新进行独立 P3 验证

模型和代码冻结后，使用 T1 已冻结的 P3 replacement case inventory；只生成绑定该 inventory digest、最终 model/pack digest 与实际 binary/run identity 的采集 envelope，不得新增、删除或替换样本，然后一次采集 CUPTI。

Gate：

- 每个点、每个物理域、每个 payload 最大绝对相对误差均不超过 25%；
- aggregate 与逐 payload 的 signed-error CI 完整落入 ±12.5%；
- admission、completion 和 resource owners 互不重复；
- 独立 session 完成实现审计。

只有 T5 全部通过，才允许把 device admission 与新 transfer body 正式组合进产品 kernel latency。

### T6：回到 TileOps 全仓验证

按既定目标扫描所有可分析的单 kernel 大、中、小参数；模型 latency 走正式通用路径，实测 latency 走 CUPTI。扫描期只记录超过 25% 的案例，不现场修改模型。完成全量归因后再形成下一轮系统方案。

## 7. 审阅问题

1. blocking service 留在原 Phase、deferred service 进入不连接 completion sink 的 async Phase/finite buffer，是否与现有 TileSight DAG 能力相容？
2. 结构化 contribution 是否完整保留每项 service 的 offset、owner 和 provenance？
3. exact/unresolved stream 是否能无伪值表达未知；exact 的数值字段能否按来源合同稳定取得，混合 read/write 是否不再丢失差异？
4. 固定总字节的 completion 对照、固定 CTA 形态的 service 对照和满秩 gate，是否足以识别两个成本部分？
5. cache provider 只提供层级流量与 service、不能覆盖 completion 或决定阻塞关系，是否保持唯一 owner？
6. T1 冻结具体 P3 case inventory、role-restricted tooling、冻结 digest、一次揭盲和失败即退役，是否足以避免 validation 回拟？

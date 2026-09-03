# TileSight 缓存与 shared memory 接入计划

状态：`stage-0-to-5-implemented-reviewed`

适用版本：

- TileLang `0.1.12`；
- TileSight 官方仓库 commit `c8be8db`；
- NVIDIA H200；
- 本项目当前通用依赖图分析路径。

本文同时保存设计约束和 Stage 0–5 的实施结果。Stage 0–5 已完成实现、独立代码审查和 H200 gate；Stage 5 的 191 个 TileOps kernel class 全仓复扫也已通过最终独立复审。Stage 6 是后续 NCU/CUPTI 数值验证工作。稳定的用户接口、架构边界和支持状态已同步到正式文档。

## 0. Stage 0–3 实施状态

截至当前版本，以下链路已经实现：

```text
正式 profile_primfunc 入口
  -> semantic facts 与 resolved schedule
  -> 原有 _prepare / _assemble
  -> 可选 CacheProblem 投影
  -> 原有 TileLangWorkloadCostOracle
  -> 原有官方 TileSight Stage 6
  -> periodic / native 数值结果
```

cache 接入不是第二条数值后端。正式入口把完整 `AnalysisPlanBundle` 交给原有 Stage 4/6；cache evidence 只在原有 oracle 内替换同一 phase 的旧整段访存带宽。正式入口还会记录实际导入的 TileSight commit 或 package version，不能用旧固定 revision 标记新代码。

已经冻结以下回退边界：

- 同一请求的多个 periodic region 只要有一个投影不完整，整个请求不启用 cache provider，继续走原有成本路径；
- 多个 resolved phase 合入一个官方 phase 时，只接受完全相同的需求；没有分支频率合同就不平均不同需求；
- cache hierarchy 只拥有 global 侧的 DDR/L2/L1.5；shared 侧从同一 phase 的精确 access facet 取得，以无 bank conflict 假设产生 `memory.smem`；
- shared footprint 不完整或 guarded alternatives 不一致时，不替换旧整段访存成本；
- cache demand、实际 `MemoryHierarchyEvidence`、shared-memory evidence 和 capacity 分别保存 digest，不使用含义不符的字段代替。

当前 H200 自动门槛已经证明：

- GEMM 从正式 `profile_primfunc` 入口真实调用官方 TileSight，native 与 periodic 都完整；
- GEMM 的正式结果实际消费 DDR/L2/SMEM phase cost，并保留相应证据数量；
- persistent Attention 在 cache 分支因缺少分支频率证明而退出时，原有 TileSight periodic 路径仍完整返回 14 个 steady-region 结果；
- CPU 合同、Stage A/B 发布清单及目标 DAG 回归均保持可验证。

独立复审结论为 `CODE PASS`。复审覆盖核心 cache 合同、lowering/API、Stage 3 DAG/cost 回归、Ruff、compileall、diff-check 和恶意修改报告的校验。最终候选快照随后通过 Stage A/B 冻结合同和 H200 正式 GEMM/Attention gate。当前顺序不跳过 Stage 4：先让正式报告稳定公开每个 request 的 cache 状态和证据，再在 Stage 5 运行 TileOps 全仓扫描；否则扫描只能从内部对象猜测状态，不能形成可长期比较的结果。

## 1. 设计时要解决的问题

接入之前，程序已经能够从 TileLang TIR 中取得 buffer、访问、循环、工作网格、phase 和依赖关系，也能为 global/shared memory 访问计算一个理想带宽时间。但是当时的通用路径没有调用 TileSight 已有的缓存模型，因此：

- 普通 global load 和 TMA load 都没有根据复用关系计算 L2 命中率；
- DDR 与 L2 都可能按完整逻辑字节数计算，无法区分真正到达 DDR 的流量；
- 性能报告无法给出按输入、输出和 phase 划分的 L2/DDR 流量；
- “缓存利用异常”和“跨层级搬运异常”缺少模型结果；
- shared memory 已有访问量、带宽和容量信息，但尚未形成统一、可审计的报告。

TileSight 官方版本已经提供 `tilesight.tilesight_new_api.cache`。本项目不再另写一套 L2 算法，而是负责把 TileLang 事实转换成 TileSight 的 `CacheProblem`，调用 `model_cache()`，再把结果接回现有 phase cost 和性能报告。

## 2. 本轮范围

本轮实现：

1. L2/L1.5/DDR 的逻辑复用和分层流量预测；
2. 每个 global access 与所属 phase 的结果对应；
3. 使用预测流量计算 DDR、L2 和 L1.5 服务时间；
4. 汇总 shared memory 访问量、容量、占用和带宽时间；
5. 形成缓存利用和跨层级搬运问题所需的稳定证据；
6. GEMM、streaming elementwise、广播复用、reduction，以及 persistent attention 可表示子区域的代表性验证；
7. TileOps 全仓覆盖扫描，只记录未支持的地址或调度形式，不增加按 kernel 名称判断的特例。

本轮不实现：

- 精确重建任一时刻 L2 中驻留的全部 cache line 或 tile；
- shared-memory bank conflict 预测；
- 非合并 global LD/ST、地址冲突或实际指令交错造成的额外损失；
- 从 SASS 恢复访存顺序；
- 根据目标 kernel 的 NCU/CUPTI 时间反填缓存命中率；
- 多 kernel 算子的联合缓存状态。

普通 global LD/ST 继续采用理想合并访存假设；普通 shared LD/ST 继续采用无 bank conflict 假设。两项假设必须进入结果，不能被描述成实测事实。

## 3. 设计原则

### 3.1 只保留一棵程序事实树

缓存接入不能再建立一套与 `SemanticProgramTree` 或 `ResolvedScheduleGraph` 竞争的程序表示。缓存输入转换只读取现有事实，不改变：

- semantic operation；
- phase 边界；
- actor；
- dependency；
- periodic region；
- pipeline buffer；
- TileSight DAG。

缓存结果只改变访存相关 phase 的 cost evidence，也就是“为什么这一 phase 需要多少 DDR/L2/shared memory 时间”的证据。

### 3.2 TileSight 拥有缓存算法，本项目拥有输入转换

职责分为三部分：

```text
TileLang facts
  -> 本项目：CacheProblem 输入转换与访问/phase 对应
  -> TileSight：复用距离、命中率和物理流量计算
  -> 本项目：结果审计、phase cost 和性能问题报告
```

本项目不复制 TileSight 的 reuse-distance、采样、写策略或流量守恒算法。

### 3.3 缓存结果和 phase cost 使用同一批事实

一个 global access 的以下信息必须只有一个来源：

- buffer 身份；
- 读、写或 atomic；
- 地址表达式；
- 访问区域；
- 所属循环与 phase；
- TMA 或普通 LD/ST；
- 元素类型和字节数。

缓存转换器、访存 cost 和最终报告都通过稳定 access ID 查找这些事实，禁止各自重新解析 TIR。

访问次数和 payload bytes 还必须复用现有的 `MultiplicityLedger`、`WorkDomainOwnership`、`PhaseWorkProjection` 和 `AccessProjectionSet`。缓存投影器只新增“工作 tile 坐标到 allocation tile identity”的转换，不能根据 `region_shape`、work grid 和 enclosing axes 再写一套乘法，否则容易重复计算 thread、loop 或 grid multiplicity。

### 3.4 不静默伪造命中率

如果无法证明 tile 身份或遍历顺序，缓存状态返回 `insufficient_evidence`，并说明缺少什么。现有 latency 路径可以继续使用明确标注的 streaming/no-reuse 访存假设，但不得把该假设报告成 TileSight 预测的 L2 命中率。

## 4. 总体数据流

```text
SemanticProgramTree
  + ResolvedScheduleGraph
  + PhaseFactIndex
  + PhysicalExecutionOverlay
  + H200 architecture
          |
          v
CacheProjectionRequest
          |
          v
CacheProblemProjector
          |
          +--> TileSight CacheProblem
          +--> CacheAccessBinding[]
          +--> CacheProjectionReport
                         |
                         v
                  TileSight model_cache()
                         |
                         v
                MemoryHierarchyEvidence
                    /             \
                   v               v
          phase cost binding   performance findings
                   |
                   v
             TileSight DAG scheduling
```

`CacheProblemProjector` 的中文含义是“缓存输入转换器”。它不预测缓存，只生成 TileSight 所需输入。

## 5. 适配层入口

建议新增内部入口：

```python
def project_cache_problem(
    request: CacheProjectionRequest,
) -> CacheProjectionResult:
    ...


def evaluate_cache_problem(
    projection: CacheProjectionResult,
) -> MemoryHierarchyEvidence:
    ...
```

第一步是纯转换，不运行缓存模型；第二步才调用 TileSight。这样可以分别审查“我们提供了什么”和“TileSight 算出了什么”。

### 5.1 `CacheProjectionRequest`

```python
@dataclass(frozen=True)
class CacheProjectionRequest:
    schema_version: str
    bundle: AnalysisPlanBundle
    modeling_region_id: str
    architecture: CacheArchitectureSnapshot
    model_config: CacheModelConfigSnapshot
    policy: CacheProjectionPolicy
```

字段含义：

- `bundle`：唯一事实输入，其中已经包含 semantic facts、physical overlay 和 resolved schedule；
- `modeling_region_id`：一次请求只分析一个明确的 whole-kernel 或 periodic execution region；
- `architecture`：保存本次使用的 H200 容量和 cache 配置快照；
- `model_config`：保存 pinned TileSight cache 算法的 associativity、line 和距离单位等非硬件默认值；
- `policy`：保存采样、遍历 fallback 和 reduction 近似选择。

入口首先对 `AnalysisPlanBundle` 执行正式后置条件验证，并在内部通过 `PhaseFactIndex.build(bundle)` 产生索引。调用者不能同时传入 `facts_digest`、semantic、schedule、physical 或现成的 `PhaseFactIndex` 副本，避免同一事实出现多个可漂移版本。request digest 从 bundle 的 `facts_digest`、region、architecture、model config 和 policy 机械产生。

请求不能接收 Python 源码、CUDA 文本、kernel family 名称或手工填写的 L2 命中率。

### 5.2 `CacheArchitectureSnapshot`

```python
@dataclass(frozen=True)
class CacheArchitectureSnapshot:
    architecture_id: str
    source_revision: str
    sm_count: int
    l2_capacity_bytes: int
    l1_5_group_size: int | None
    l1_5_capacity_per_group_bytes: int | None
    l1_5_associativity: int | None
    l1_5_cacheline_bytes: int | None
    smem_capacity_per_sm_bytes: int
```

该对象只保存 `CacheProblem`、shared capacity 和 traversal 实际需要的结构/容量量，不保存 cost 带宽。它从 TileSight H200 architecture 对象生成，是审计快照，不成为第二份手工维护的硬件数据库。生成时记录 TileSight revision 和每个字段的来源。

当前 `WorkCostEnvironment` 没有分层带宽，现有 transfer calibration 也是 global-to-shared 等整条路径的有效带宽，不能把它拆成 DDR/L2/L1.5 capacity。第一版的分层数值容量直接来自 pinned TileSight `H200_SXM().set_to_microbench()`，cost binding 时生成只读快照：

```python
@dataclass(frozen=True)
class MemoryServiceCapacitySnapshot:
    tilesight_revision: str
    architecture_profile: Literal["H200_SXM.set_to_microbench"]
    architecture_payload_digest: str
    clock_policy: str
    ddr_effective_bytes_per_s: float
    l2_effective_bytes_per_s: float
    l1_5_effective_bytes_per_s: float | None
    smem_effective_bytes_per_s: float
    resource_sources: tuple[tuple[str, str], ...]
```

第一版逐字段读取 pinned architecture profile 中的 `ddr_bandwidth`、`l2_bandwidth`、`l1_5_bandwidth` 和 `smem_bandwidth`。该 profile 的 `max_util` 已设为 1，因此快照值就是 TileSight microbenchmark preset 的 effective bytes/s；禁止再乘一次 `max_util`，也禁止从现有 path-level transfer slope 反推任何分层 capacity。`resource_sources` 对每个字段记录属性名和 derivation。

现有 `WorkCostEnvironment` 和设备事实只用于校验 target arch、SM 数、TileSight revision 与声明的 clock/profile policy 是否相容，不作为带宽来源。该快照不进入 `CacheProblem` 或 cache request digest，只进入 phase-cost context/evidence digest。未来若 `WorkCostProfile` 正式增加 resource-specific capacity records，可以通过新版本 provider 替换来源，但不能改变本版本快照语义。

L2 associativity、cache-line 大小和 reuse-distance 单位不是当前 H200 architecture 对象的字段，不能伪称为硬件对象输出。请求使用单独的配置快照：

```python
@dataclass(frozen=True)
class CacheModelConfigSnapshot:
    model_revision: str
    backend: Literal["tile_reuse_distance"]
    distance_unit: Literal["tile_allocation"]
    reuse_unit_policy: Literal["minimum_enabled_allocation"]
    l2_associativity: int
    l2_cacheline_bytes: int
    field_sources: tuple[tuple[str, str], ...]
```

访问投影完成后，再形成包含本次实际 reuse unit 的模型假设快照：

```python
@dataclass(frozen=True)
class CacheModelAssumptionSnapshot:
    model_revision: str
    backend: Literal["tile_reuse_distance"]
    distance_unit: Literal["tile_allocation"]
    reuse_unit_bytes: float
    reuse_unit_policy: Literal["minimum_enabled_allocation"]
    l2_associativity: int
    l2_cacheline_bytes: int
    field_sources: tuple[tuple[str, str], ...]
```

第一版的 `8-way/128-byte` 来自 pinned TileSight cache helper 的默认值，不来自 `H200_SXM`。`reuse_unit_bytes` 在访问投影完成后取所有 enabled allocation 的最小 `allocation_bytes`；其他 allocation 按该单位计算权重。该选择、候选 allocation 和来源全部进入 digest。GEMM 对齐 gate 另外检查它等于官方 helper 的较小输入 tile 单位。

### 5.3 `CacheProjectionPolicy`

```python
@dataclass(frozen=True)
class CacheProjectionPolicy:
    sample_budget: int | None = 512
    seed: int = 0
    reduction_mode: Literal[
        "auto", "stable_shadow_cohort", "anonymous_inner"
    ] = "auto"
    unknown_traversal: Literal["reject", "row_major_if_proved"] = "reject"
    transaction_policy: Literal["ideal_aligned", "payload_only"] = (
        "ideal_aligned"
    )
```

默认分析不能把未知 scheduler 猜成 row-major。只有事实明确证明普通线性遍历时，`row_major_if_proved` 才能生效。

测试和基准生成器可以使用 `sample_budget=None` 执行完整遍历；普通用户默认使用固定预算。

## 6. 官方 TileSight `CacheProblem` 的字段合同

投影成功后必须构造官方对象：

```python
CacheProblem(
    grid=...,
    accesses=...,
    traversal=...,
    l2=...,
    l1_5=...,
    l1_5_group_size=...,
    inner_iterations=...,
    reduction=...,
    sampling=...,
    backend="tile_reuse_distance",
)
```

各字段只允许按下表产生：

| TileSight 字段 | 含义 | 本项目来源 |
|---|---|---|
| `grid` | 逻辑工作 tile 网格 | selected region 的 work grid 和逻辑轴 |
| `accesses` | 每个工作 tile 中按顺序发生的 global 访问 | phase 顺序、`BufferAccessFact` 和 transport facts |
| `traversal` | 工作 tile 分派顺序 | scheduler、swizzle、raster、wave 和 persistent assignment facts |
| `l2` | L2 容量、组相联、line 大小和 reuse unit | hardware snapshot + `CacheModelAssumptionSnapshot` |
| `l1_5` | TileSight 所称的 L1.5 配置 | H200 architecture；字段不全时整体关闭 |
| `inner_iterations` | 同一输出 tile 的 reduction/temporal 迭代次数 | periodic region trip count |
| `reduction` | 对未完整展开 reduction 访问的近似方式 | loop 均匀性和地址映射证明 |
| `sampling` | 确定性采样策略 | `CacheProjectionPolicy` |
| `backend` | TileSight 官方 tile reuse-distance 算法 | 固定为 `tile_reuse_distance` |

禁止把 CUDA physical grid 直接当作 logical work grid。普通 kernel 两者可能相同；persistent kernel 中 physical CTA 数量和逻辑工作 tile 数量通常不同。

官方 `CacheProblem` 还要求：同一 `TensorTileRegion.value` 的所有访问必须拥有完全相同的 `index_map` 和 `allocation_bytes`。投影器按 canonical allocation identity 分组并验证这个条件；不能通过给同一 allocation 换名字来绕过冲突。partial access 可以有不同的 `payload_bytes` 和 `transaction_bytes`。

## 7. 单个访问如何转换

每个进入 cache model 的访问由一个 `TensorTileRegion` 和一个 `CacheAccessIR` 表示。

### 7.1 逻辑 allocation 身份

```python
TensorTileRegion.value
```

取 global allocation 的稳定 buffer identity。多个读写 phase 如果访问同一 allocation，必须使用相同 `value`；经过明确 alias 证明的 view 也必须归并到同一 allocation。shared/local/fragment buffer 不进入 `CacheProblem`。

当前 schema 没有完整的 global view/alias proof。第一版只有直接 global buffer 使用 semantic buffer ID；遇到可能共享底层 allocation 的 view 时返回 `CACHE_ALLOCATION_ALIAS_UNRESOLVED`，不能按名称相等或 shape 相等归并。

### 7.2 tile 身份映射

```python
TensorTileRegion.index_map
```

它回答：给定一个逻辑工作 tile 坐标，这次访问对应哪个 tensor tile。

第一版只支持两种可审计映射：

1. `Projection`：只保留部分工作轴。例如 GEMM A tile 保留 M，B tile 保留 N；
2. `AffineIndexMap`：工作轴经过整数线性组合、固定偏移和可选正整数取模后得到 tile identity。

推导输入为：

- `BufferAccessFact.index_root_ids`；
- `ValueExpressionFact` 地址树；
- `region_shape`；
- `enclosing_axis_ids`；
- `LogicalDomainFact`；
- `LayoutMappingFact`；
- 已绑定的参数值。

数据依赖的 gather、无法解释的 page table、非整数仿射表达式和未知 layout 返回 `insufficient_evidence`。不能仅因两个访问具有相同 shape 就宣称它们复用同一 tile。

### 7.3 tile 大小与字节数

```python
TensorTileRegion(
    tile_shape=...,
    element_bytes=...,
    payload_bytes=...,
    allocation_bytes=...,
)
```

- `tile_shape`：一次逻辑工作 tile 访问的 tensor 区域；
- `payload_bytes`：程序实际需要的数据量；
- `allocation_bytes`：一个 schedule-visible tile identity 参与缓存容量和复用距离计算的 footprint，不是整个 global buffer 的 allocation 大小；
- `element_bytes`：由 dtype registry 得到。

`payload_bytes` 和 `allocation_bytes` 不得从 phase latency 或实测流量反推。

### 7.4 read、write 和 atomic

```python
CacheAccessIR.load(...)
CacheAccessIR.store(...)
CacheAccessIR(..., mode="atomic", ...)
```

访问模式来自 `BufferAccessFact.access_kind`。一个 `read_write` 事实必须转换为有明确顺序的 read 和 write 两个 cache event；如果现有 phase 事实不能确定顺序，则不能构造完整 cache trace。

store/atomic 的 `WritePolicy` 由一张带版本的 H200 policy table 决定。第一版与 TileSight general GEMM 保持一致，普通 global store 使用 `write_through`。任何偏离必须有 transport 或 intrinsic 事实，不能按 kernel 名称选择。

### 7.5 transaction bytes

`transaction_bytes` 表示物理事务总字节数，不能简单等同于一个 cache line。

第一版规则：

- TMA：根据已知 tile 区域和连续段计算；当前缺少可靠 base-address alignment 事实时，128-byte 对齐只能记为 `ideal_aligned` 假设；
- 普通 vector/scalar LD/ST：按理想合并访存计算已证明的连续段；
- 无法证明连续段：允许 `payload_only` 作为可实现性能上界，但必须记录 `ideal_transaction_packing` 假设；
- 不能把 bank conflict 或未合并访问惩罚塞入该字段。

## 8. 工作 tile 遍历顺序

缓存命中率不仅由访问地址决定，也由 CTA/work tile 的执行顺序决定。

`CacheProblem.accesses` 还要求每个 work tile 内有一条确定的 cache-event 总顺序。投影器只能使用 compiled/resource order 或依赖闭包证明该顺序；两个会影响复用距离但互不可比的 access 不能按 phase ID 排序。第一版不搜索多个 access order 的命中率范围，此时返回 `CACHE_ACCESS_ORDER_UNRESOLVED`。

第一版支持：

### 8.1 `PanelTraversal`

用于事实中明确存在二维 panel/raster 调度的情况，输入：

- `row_panel`；
- `column_panel`；
- `raster_axis`；
- `sm_count`。

GEMM 可以从当前 `row_panel`、`column_panel` 和 `raster_axis` 事实直接转换。

### 8.2 `RowMajorTraversal`

只用于已经证明按逻辑网格线性遍历的 kernel。`wave_size` 必须由 work assignment、SM 数量和 occupancy 规则产生，不能写死。

### 8.3 当前不支持的遍历

- 无法解释的用户自定义 swizzle；
- data-dependent persistent work queue；
- TileSight `PanelTraversal` 无法等价表达的 scheduler；
- 一个请求中存在多个独立 launch domain。

这些情况返回 `unsupported_traversal`。如果仅缓存分析失败，原有 DAG 和非缓存 latency 分析仍可继续。

部分现有 persistent kernel 尚未提供完整 `work_assignment_expr_id`。这时不能由 physical CTA 数量猜测 logical traversal，必须返回 `CACHE_TRAVERSAL_UNSUPPORTED`。

## 9. reduction 和 persistent kernel

TileSight cache model 允许不完全展开 reduction 轴。

第一版可表示范围严格冻结为：

```text
一个 logical work grid
+ 每个 work tile 具有同构、有确定顺序的 access tuple
+ 至多一个 uniform inner loop
```

选择规则：

- 循环 trip count concrete、每个 work tile 的 reduction 范围相同、地址 key 为已证明的 affine map：使用 `stable_shadow_cohort`；
- 只知道内层迭代次数，但无法保留跨 wave reduction key：使用 `anonymous_inner`，并标记为近似；
- causal/ragged reduction 或不同 CTA 进度无法用现有接口表达：缓存结果为不完整，不将普通平均命中率伪装成精确结果。

persistent kernel 的 logical work grid、physical CTA 数量和工作分派方式必须分别保存。只有工作分派可以转换成 TileSight 已支持 traversal 时才运行 cache model。

一个官方 `CacheProblem` 不能同时表达 attention 中通用的 Q pre-loop、K/V inner-loop、O post-loop，也不能表达 data-dependent persistent queue。第一版不把完整 persistent attention 成功投影作为 gate：

- 如果 K/V inner region 满足上述可表示范围，可以只对该 `modeling_region_id` 建一个问题；
- Q 或 O 可以在自身独立 region 上分别建问题，但不同问题不共享 cache state，不能直接相加后声称是 whole-kernel cache trace；
- whole-kernel attention cache coverage 因此可以是 partial；
- 不满足 uniform traversal 的情况返回 `insufficient_evidence`，现有 DAG latency 路径继续工作。

## 10. 投影结果与对应关系

### 10.1 `CacheAccessBinding`

TileSight 的结果按 cache access 名称返回，因此必须保存稳定对应关系：

```python
@dataclass(frozen=True)
class CacheAccessBinding:
    cache_access_name: str
    semantic_access_ids: tuple[str, ...]
    phase_id: str
    buffer_id: str
    allocation_id: str
    mode: Literal["read", "write", "atomic"]
    transport: str
    payload_bytes_per_request: float
    semantic_placement: Literal["inner", "pre_loop", "post_loop"]
    tilesight_placement: Literal["tile", "legacy_wave_boundary"]
    modeled_occurrence_scope: Literal[
        "once_per_inner_iteration", "once_per_outer_tile"
    ]
    cache_events_per_phase_occurrence: int
    inner_expansion_factor_for_kernel_report: int
    repetitions: int
    frequency_weight: float
```

`cache_access_name` 从稳定 access ID 和读写角色产生，不使用 phase 的显示名称，也不使用遍历次序编号。参与 numeric cost 的一个 cache event 必须恰好对应一个 phase。一个 semantic access 如果被 split 到多个 phase，必须生成多个有独立名称的 cache event；无法证明 split 后事件次数守恒时拒绝投影。多个 phase 不能共同认领同一个流量结果。

`modeled_occurrence_scope` 与 `inner_expansion_factor_for_kernel_report` 用来区分：

- periodic body 中每个 inner iteration 发生一次的 load；
- 每个 outer work tile 只发生一次的 prologue/epilogue/boundary 访问。

这两个字段从 resolved region containment 和 multiplicity ledger 产生，不能根据读写名称猜测。

普通通用路径冻结以下守恒关系：

```text
frequency_weight == 1.0
cache_events_per_phase_occurrence == repetitions
CacheAccessResult.request_count == outer_tile_count × repetitions
```

`frequency_weight` 是 TileSight 为 legacy/statistical adapter 保留的直方图权重，不表示真实事件次数；本项目的通用投影禁止用它表达 multiplicity。采样可以改变内部 histogram 权重，但 `model_cache()` 返回的 request count 必须恢复为上述逻辑请求数。任一等式不成立都拒绝结果，不能在 phase cost 或 whole-kernel report 中再次补乘。

`semantic_placement` 保存访问在原程序中的位置；`tilesight_placement` 保存本次官方 `CacheProblem` 中的表示。官方接口没有通用 pre-loop placement：pre-loop 访问只有在被选为单独 `modeling_region_id`、从而成为该独立问题的普通 `tile` event 时才能投影。不能在 inner-loop 问题中把它伪装成 inner event。`legacy_wave_boundary` 只用于 pinned TileSight 已定义的兼容 store 语义。

所有选中 global accesses 另有一张唯一计时归属表：

```python
@dataclass(frozen=True)
class AccessCostOwnership:
    semantic_access_id: str
    phase_id: str
    owner: Literal[
        "cache_hierarchy", "legacy_direct_stream", "unresolved"
    ]
    evidence_ids: tuple[str, ...]
```

只有 `cache_hierarchy` owner 会产生 `CacheAccessBinding`。同一 semantic access 在同一 phase/context 中只能有一个 owner；cache 投影不完整但原有 streaming 计算可用时选择 `legacy_direct_stream`，两者不能共同提供 numeric cost。

一个 global-to-shared transfer 同时有 global source 和 shared target。为防止 shared 写入被两个组件计时，再冻结资源级归属：

```python
@dataclass(frozen=True)
class MemoryResourceCostOwnership:
    phase_id: str
    semantic_access_id: str
    resource: Literal[
        "memory.ddr", "memory.l2", "memory.l1_5", "memory.smem"
    ]
    owner: Literal[
        "cache_hierarchy", "shared_memory_binder", "legacy_direct_stream"
    ]
    evidence_ids: tuple[str, ...]
```

第一版固定：cache hierarchy 只拥有 global side 的 DDR/L2/L1.5；所有 shared read/write numeric service 只由 `shared_memory_binder` 拥有。cache-aware component 可以引用同一 shared access evidence 说明传输终点，但不得再次产生 `memory.smem` Timing。

### 10.2 `CacheProjectionReport`

```python
@dataclass(frozen=True)
class CacheProjectionReport:
    status: Literal["complete", "approximate", "insufficient_evidence"]
    cache_problem_digest: str | None
    covered_access_ids: tuple[str, ...]
    uncovered_access_ids: tuple[str, ...]
    assumptions: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]
```

`complete` 和 `approximate` 都要求 selected region 内所有会影响该 cache state 的 global events 已覆盖；区别只是 reduction、sampling 或理想 transaction 等已声明近似。只要有一个相关 global event 无法表示，`problem=None` 且 status 为 `insufficient_evidence`，不能把未知访问从 trace 删除后仍计算命中率。只有 semantic fusion 明确消除的访问才允许在 histogram 构造前删除。

### 10.3 `CacheProjectionResult`

```python
@dataclass(frozen=True)
class CacheProjectionResult:
    request_digest: str
    problem: TileSightCacheProblem | None
    model_assumptions: CacheModelAssumptionSnapshot | None
    bindings: tuple[CacheAccessBinding, ...]
    cost_ownership: tuple[AccessCostOwnership, ...]
    resource_cost_ownership: tuple[MemoryResourceCostOwnership, ...]
    report: CacheProjectionReport
```

`TileSightCacheProblem` 只是类型说明，实际对象必须是 pinned TileSight 提供的 `CacheProblem`。它不进入公共 JSON；公共产物保存可重建的输入摘要、digest 和 bindings。

## 11. TileSight 结果如何进入本项目

调用：

```python
cache_result = tilesight.tilesight_new_api.cache.model_cache(
    projection.problem
)
```

之后立即转换为本项目拥有的稳定结果，不能让下游直接依赖 TileSight 私有 dataclass：

```python
@dataclass(frozen=True)
class AccessCacheEvidence:
    cache_access_name: str
    semantic_access_ids: tuple[str, ...]
    phase_id: str
    semantic_placement: Literal["inner", "pre_loop", "post_loop"]
    tilesight_placement: str
    modeled_occurrence_scope: str
    request_count: float
    l1_5_hit_rate: float
    l2_served_rate: float
    l2_hit_rate_of_l1_5_misses: float
    ddr_miss_rate: float
    payload_read_bytes: float
    payload_write_bytes: float
    l1_5_request_bytes: float
    l2_request_bytes: float
    ddr_read_bytes: float
    ddr_write_bytes: float
    rfo_bytes: float
    transaction_amplification_bytes: float


@dataclass(frozen=True)
class MemoryHierarchyEvidence:
    schema_version: str
    request_digest: str
    cache_problem_digest: str
    tilesight_revision: str
    status: Literal["complete", "approximate"]
    per_access: tuple[AccessCacheEvidence, ...]
    aggregate_l1_5_hit_rate: float
    aggregate_l2_hit_rate_of_l1_5_misses: float
    aggregate_ddr_miss_rate: float
    total_traffic: MemoryTrafficEvidence
    model_assumptions: CacheModelAssumptionSnapshot
    assumptions: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]
```

字段名必须区分：

- `l2_served_rate`：所有请求中最终由 L2 服务的比例；
- `l2_hit_rate_of_l1_5_misses`：只有到达 L2 的请求中的命中率。

禁止都简称成含义不清楚的 `l2_hit_rate`。

## 12. 如何映射回 phase cost

TileSight cache result 不是一概意义上的“完整 kernel 流量”。当 `inner_iterations > 1` 时，stable-shadow/anonymous-inner 模式中的 read traffic 表示 outer grid 上一个代表性 inner iteration；官方 general-GEMM 也是在结果外部把代表性 read 乘以 K-tile iterations，而 output boundary store 只计算一次。

因此必须分别定义 phase occurrence、outer work tile 和 whole-kernel report 的换算。

### 12.1 单次 phase occurrence

1. 通过单一 `phase_id` 把 `per_access` 结果归回 phase；
2. `per_access.traffic / request_count` 得到一个 cache event 的期望物理流量；
3. 再乘 `cache_events_per_phase_occurrence`，得到一次 phase occurrence 的期望流量；
4. periodic phase 的一次 occurrence 就是一轮 inner iteration，不能在这里再次乘 `inner_iterations`；
5. outer-tile boundary phase 同样只计算该 occurrence 自己的 event 数。

### 12.2 whole-kernel 流量报告

whole-kernel 汇总由 region multiplicity 产生，不从 cache result 猜测：

```text
once_per_inner_iteration
  = per-event traffic
    × cache_events_per_phase_occurrence
    × inner_iterations
    × outer work tiles

once_per_outer_tile
  = per-event traffic
    × cache_events_per_phase_occurrence
    × outer work tiles
```

结果必须与 `inner_expansion_factor_for_kernel_report` 和现有 multiplicity ledger 相同。read、write、atomic 分别守恒。

### 12.3 full/tail context

一次 official TileSight cost query 已经提供当前 `WorkCostContext`。访存 service 只按该 context 现有的设备共享缩放规则计算一次；第一版沿用已经验收的 `active_physical_sms` 语义。resident CTA、多实例 actor 和重复迭代由现有 DAG、execution domain、multiplicity 和 resource order 表达，cache binder 不再泛称并额外乘一个“active work item count”。

若后续证明某种 memory resource 需要 `active_logical_slots` 或 resident work units，必须先修改并验收 `WorkCostContext` 合同，不能在 cache component 内临时放大。

### 12.4 唯一的访存 cost 组成者

当前 `transfer.tma.global-shared.v1` 的 5.662 TB/s 是完整 global-to-shared workload 的有效带宽，已经包含 memory path，不是纯 TMA issue engine。它不能与新算出的 DDR/L2/L1.5/shared-memory service 同时使用，否则会重复计时。

第一版冻结为以下选择：

- cache projection 完整的 global transfer phase 使用新的 `cache_aware_transfer/v1` component；
- 该 component **替换**旧 `transfer.tma.global-shared.v1` 的带宽 slope，不叠加旧结果；
- 它只产生 global side 的 `memory.ddr`、`memory.l2` 和可选 `memory.l1_5` 独立 service；
- 目标/来源 shared read/write 的 `memory.smem` service 始终由第 13 节的 `shared_memory_binder` 唯一产生；
- 旧 transfer calibration 的回归截距只能作为无共享资源的 fixed transfer startup，并明确标为 workload intercept，不能称为 engine-only TMA service；
- 第一版不产生单独的 `tma.issue` resource；只有新增并验收真正 engine-only 的 TMA microbenchmark 后，才允许增加该资源；
- cache projection 不完整时继续使用原有 transfer component，并在缓存报告中返回 `insufficient_evidence`，两条 cost 路径对一个 phase 互斥。

新的 resource 集合必须在 component selection、`CostBindingDescriptor` 和 resource-order 生成之前确定。不能等 oracle resolve 时临时加入资源。`CostBindingDescriptor.logical_resources`、resource order 和最终 `ResourceCostEvidence` 继续执行精确集合一致性检查。

fixed startup 是一次 transfer completion 上串行发生的固定成本，不是可以与带宽 service 竞争的共享资源。第一版公式冻结为：

```text
hierarchy_service = max(DDR, L2, optional L1.5, SMEM)
memory_completion = fixed_startup + hierarchy_service
phase_latency = max(memory_completion, other_compute_completion)
```

只有 DDR/L2/L1.5/SMEM service 进入对应 `ResourceTiming`；fixed startup 只增加 phase completion latency，不生成 resource reservation。若某类 transfer 没有经过验收的 startup，第一版取 0 并在 evidence 中明确记录，不能借用另一条路径的截距。

各层 service 作为独立证据进入 TileSight，才能判断限制来自哪一层；各层彼此取最大值，而不是机械相加。

第一版使用整个请求的平均命中率计算每个 full/tail context，不声称重建 first wave 到最后一 wave 的时变命中率。该假设进入 `MemoryHierarchyEvidence.assumptions`。

## 13. shared memory 接口

shared memory 不进入 `CacheProblem`，因为 TileSight cache package 只负责逻辑 global access 到 L1.5/L2/DDR 的被动缓存过程。

本项目在现有事实上形成：

```python
@dataclass(frozen=True)
class SharedMemoryEvidence:
    phase_id: str
    read_bytes_per_work_item: float
    write_bytes_per_work_item: float
    semantic_allocation_lower_bound_bytes_per_cta: int | None
    proved_peak_live_bytes_per_cta: int | None
    compiled_static_smem_bytes_per_cta: int | None
    compiled_dynamic_smem_bytes_per_cta: int | None
    capacity_bytes_per_sm: int
    smem_only_resident_ctas_per_sm_limit: int | None
    read_service_s: float
    write_service_s: float
    bank_conflict_policy: Literal["ideal_conflict_free"]
    evidence_ids: tuple[str, ...]
    assumptions: tuple[str, ...]
```

来源：

- 读写量：phase 对应的 shared/dynamic-shared access；
- semantic allocation lower bound：能够证明的 semantic buffer shape 和 slots；
- compiled total：物理 static/dynamic shared memory；
- lifetime：pipeline buffer acquire/release 和 region containment；
- 容量：H200 architecture；
- 时间：现有 H200 shared-memory calibration/带宽；
- occupancy：现有 physical occupancy 计算。

TileSight generic DAG 继续通过 phase 的 `ResourceTiming` 消费 shared memory service，通过 buffer lifetime/capacity 报告空间问题。第一版只报告理想无 bank conflict 服务。

现有 pipeline acquire/release 只覆盖已识别的 pipeline buffer，因此不能保证所有 shared allocation 都有精确 peak lifetime。`proved_peak_live_bytes_per_cta` 只有在 lifetime coverage 完整时才有值。semantic lower bound、compiled total 和 proved peak 必须分列；由 shared capacity 单独得到的 CTA 上限也不能冒充考虑寄存器、线程和 barrier 后的总 occupancy。

## 14. 性能问题报告如何消费

### 14.1 缓存利用异常

输入：

- aggregate 和 per-access L2 命中率；
- 配置阈值；
- projection status 和假设。

输出至少包括：

```text
访问对象
L1.5 命中率
到达 L2 后的命中率
DDR 未命中率
阈值
结论：predicted_issue / not_detected / insufficient_evidence
```

第一版按用户配置阈值判断，不引入复杂的“理论最优复用机会”分类器。

### 14.2 跨层级搬运异常

输入：

- payload bytes；
- L1.5/L2/DDR 物理流量；
- transaction amplification；
- phase 和 buffer 对应。

输出：

```text
DDR amplification = DDR physical bytes / useful payload bytes
L2 amplification  = L2 request bytes / useful payload bytes
```

读写、RFO 和 writeback 必须分别展示，不能只给一个总字节数。

### 14.3 shared memory 压力

报告：

- 每 CTA allocation 和 peak live bytes；
- shared memory 导致的 resident CTA 上限；
- 各 phase 的读写量和 service time；
- shared memory 是否成为 II 的限制资源；
- `ideal_conflict_free` 假设。

## 15. 错误与不完整结果

新增稳定错误码建议：

| code | 含义 |
|---|---|
| `CACHE_GRID_UNRESOLVED` | logical work grid 不是 concrete |
| `CACHE_ACCESS_ORDER_UNRESOLVED` | 无法确定 global cache event 顺序 |
| `CACHE_ALLOCATION_ALIAS_UNRESOLVED` | 无法证明 global view 的底层 allocation 身份 |
| `CACHE_INDEX_MAP_UNSUPPORTED` | 地址不能转换为 Projection/AffineIndexMap |
| `CACHE_TRAVERSAL_UNSUPPORTED` | 调度顺序不能转换为 TileSight traversal |
| `CACHE_REDUCTION_UNSUPPORTED` | reduction/ragged 范围超出现有接口 |
| `CACHE_ARCH_INCOMPLETE` | H200 cache 配置不完整 |
| `CACHE_TILESIGHT_REJECTED` | 官方 `CacheProblem` 或 `model_cache` 拒绝输入 |
| `CACHE_RESULT_INVALID` | 结果无法通过守恒和 binding 验证 |

`boundary` 使用开放命名空间：

```text
adapter.cache_projection.grid
adapter.cache_projection.access
adapter.cache_projection.traversal
adapter.cache_evaluation.tilesight
adapter.cache_evidence.validation
```

外部异常只按类型和边界归类，不解析 TileSight 日志文本决定错误码。

## 16. 实施阶段与 gate

### Stage 0：冻结接口

实现本文件中的 adapter-owned request/result/binding/evidence 类型和序列化后置条件，不调用 TileSight。

Gate：

- frozen dataclass；
- digest 确定性；
- request 只接受一个 `AnalysisPlanBundle` 和一个 `modeling_region_id`；
- `PhaseFactIndex` 只能在入口内部从该 bundle 建立；
- hardware snapshot 与 cache-model assumption snapshot 分开；
- 每个 cache event 恰好一个 phase owner，每个选中 semantic access 恰好一个 cost owner；
- 每个 `(phase, semantic access, memory resource)` 恰好一个 numeric owner；
- phase occurrence、inner iteration、outer work tile 和 whole-kernel report 的每个乘数都有唯一来源；
- 同一 access 不能跨 kernel/事实快照绑定；
- covered/uncovered access 守恒；
- 不改变现有 phase、DAG 和 latency。

### Stage 0.5：收敛正式入口

缓存模型不能挂在实验脚本或另一条只读取 semantic tree 的旁路上。正式
`profile_primfunc()` 必须在编译后依次完成 physical overlay 和 schedule
resolution，并把同一个完整 `AnalysisPlanBundle` 交给 readiness、cache
projection 和 numeric lowering。

这一阶段不替换已经跑通的 TileSight 链路。完整 bundle 进入后仍调用原有
`_prepare -> _assemble -> TileLangWorkloadCostOracle -> TileSight`；cache 只是
在后续阶段替换它明确拥有的 global-memory service cost。

Gate：

- `profile_primfunc()` 传给 Stage 4 和 Stage 6 的都是完整且已 resolution 的 bundle；
- semantic-only 兼容入口与完整 bundle 入口在 cache 接入前产生相同的分析报告、请求图和 numeric result；
- 原有 GEMM/attention 端到端测例继续通过正式入口，不允许只在 reproducer 中通过；
- cache 接入后，除 cache 明确拥有的访存 cost 外，phase、dependency、periodic region、非访存 cost 和 TileSight 调度结果保持不变；
- fact resolution 失败时 numeric model 必须停止，不能退回另一棵内部重建的图。

### Stage 1：GEMM 投影与 TileSight 结果对齐

从现有 GEMM `SemanticProgramTree + ResolvedScheduleGraph` 自动构造 `CacheProblem`，同时调用 TileSight `gemm_cache_problem()` 作为只读参照。

Gate：

- A、B、C 的 tile identity、tile bytes、grid、traversal 和 reduction 选择相同；
- `reuse_unit_bytes`、access placement、`inner_iterations`、repetitions、write policy 和 model assumptions 相同；
- 两条路径的 aggregate/per-access 命中率和分层流量在浮点容差内相同；
- representative inner traffic 与 whole-kernel expansion 分别对齐，output store 不乘 inner iterations；
- 不要求 problem digest 相同，因为稳定 access 名称可能不同；
- 禁止从 GEMM shape 旁路构造 adapter 结果，测试必须证明输入来自事实树。

### Stage 2：通用访问投影

覆盖：

1. streaming elementwise：无跨 CTA 复用；
2. 广播 elementwise：一个输入沿部分工作轴复用；
3. reduction：uniform inner loop；
4. persistent attention：只验证能够由一个官方 `CacheProblem` 表达的 uniform K/V inner region；whole-kernel coverage 允许 partial。

Gate：

- streaming 访问得到低复用且流量守恒；
- 广播访问的投影轴和 per-access 命中率变化符合构造事实；
- reduction 的近似种类明确；
- attention 子区域不按 kernel family 选择规则；
- 不支持的 paged/ragged/custom scheduler 返回稳定的不完整原因。

### Stage 3：接入 phase cost

将 cache evidence 绑定到现有 `TileLangWorkloadCostOracle`。第一版 numeric resources 只有 DDR/L2/可选 L1.5/SMEM；TMA 只作为 transport provenance，表示使用了 TMA 搬运，不产生独立数值 resource。

Gate：

- 每个 cache event 恰好消费一次；
- 每项流量恰好归属一个选定 phase 和一个 cost owner；
- cache-covered access 不再进入旧 direct-stream/TMA 端到端 bandwidth cost；
- cache hierarchy 与 legacy direct stream 对一个 phase 互斥；
- DDR/L2/L1.5/SMEM capacity snapshot 与 pinned `H200_SXM().set_to_microbench()` 字段、profile digest 和 revision 完全一致；
- 分层 capacity provider 不读取现有 path-level transfer bandwidth；
- 不重复计算 global payload、DDR miss 和 L2 request；
- `inner_iterations=1` 与 `inner_iterations>1` 分别通过流量守恒测试；
- 通用路径 `frequency_weight == 1`；
- `cache_events_per_phase_occurrence == repetitions`；
- `request_count == outer_tile_count × repetitions`；
- post-loop store 不乘 inner iteration；
- full、tail、resident CTA 大于 1 分别证明没有重复放大；
- full/tail context 只使用现有 `WorkCostContext.active_physical_sms` 缩放一次；
- 新资源在 component binding 和 resource-order 生成前进入合同；
- `memory_completion == fixed_startup + max(hierarchy services)`，fixed startup 不生成 `ResourceTiming`；
- TileSight 官方 DAG 能消费新的多资源 timing；
- 原有非访存 phase cost 完全不变。

### Stage 4：shared memory 与性能报告

Stage 4 已实现。正式 `profile_primfunc()` 的每个数值 request 现在都返回一个
`RequestMemoryAnalysis`，而不是让扫描器读取 oracle 或 cache provider 的内部字段：

```text
NumericRequestResult
  └─ memory_analysis: RequestMemoryAnalysis
       ├─ status
       ├─ used_for_latency
       ├─ hierarchy[]
       │    ├─ evidence schema/digest、TileSight revision 与模型参数来源
       │    ├─ aggregate hit/miss rates
       │    ├─ per-access hit/miss rates、semantic placement 与 TileSight placement
       │    └─ payload/L1.5/L2/DDR/RFO/writeback traffic
       ├─ phase_bindings[]
       ├─ cache_findings[]
       ├─ shared_memory_phases[]
       └─ per-CTA allocation、per-SM capacity 与 shared-only CTA limit
```

`status` 使用四个互斥值：

- `cache_complete`：完整 cache evidence 已进入本次 latency；
- `cache_approximate`：带已声明近似的 evidence 已进入本次 latency；
- `cache_fallback`：证据不足，cache 没有参与 latency，原有 TileSight 路径仍返回结果；
- `cache_failed`：非预期 cache 失败；该状态不能伪装成 fallback。

`used_for_latency` 与状态有强制后置条件。complete/approximate 必须带完整 hierarchy evidence、
resolved-phase 到 TileSight-phase 的显式绑定和非空命中率/流量；fallback/failed 不得携带伪造的
命中率或流量，必须带稳定 reason code 和说明。

缓存利用问题目前使用公开参数 `cache_l2_hit_rate_threshold`（默认 `0.5`）。报告同时保存阈值、
观察到的“到达 L2 后的命中率”和 `predicted_issue/not_detected/insufficient_evidence` 结论。
更换阈值只改变问题结论，不改变 TileSight cache 结果。

跨层搬运报告分列 payload read/write、L1.5 request、L2 request、DDR read/write、RFO、dirty
eviction、terminal flush 和 resident dirty bytes，并直接给出 L2/DDR 相对有效 payload 的放大率。
分母为零时放大率返回 `None`，不制造无穷大或零。dirty traffic 目前只能在 hierarchy 汇总层完整
归因，因此单个 access 的四个 dirty 字段返回 `None`，不能用零冒充已知事实。公开内容可以重算
hierarchy evidence digest；合法范围内修改命中率或流量也会因 digest 不一致而被拒绝。

shared-memory 报告使用实际进入 oracle 的同一份 phase evidence，给出每次 phase occurrence 的
read/write bytes、所有 full/tail context 上的 service-time 范围，以及 shared service 是否决定该
phase completion latency。phase 字段明确命名为 `tilesight_phase_id`；cache access 则保存
`resolved_phase_id`，二者通过 `phase_bindings` 关联，避免把两个命名空间混为一谈。

空间报告区分：

- semantic TIR 中声明的 shared bytes；
- 编译产物中可证明且不存在复用歧义的 static shared bytes；
- launch 中的 dynamic shared bytes；
- H200 每 SM capacity；
- 仅由 shared memory 推出的 resident CTA 上限。

如果物理 allocation 有 reuse 关系，compiled static total 返回未知，不把逻辑 allocation 相加冒充
物理 peak。当前没有完整 lifetime proof，因此不发布 `proved_peak_live_bytes_per_cta`。shared-only
CTA limit 的依据同时标为 `compiled`、`semantic_declared`、`none` 或 `unknown`，不能冒充综合
occupancy。bank conflict 明确标为 `ideal_conflict_free` 假设。

Gate：

- CPU 报告合同、cache 投影、CLI 和公开接口：`48 passed, 5 subtests passed`；
- 更广的 DAG/lowering 回归：`265 passed, 59 skipped, 90 subtests passed`；
- Stage A/B 冻结清单已重发，对应合同：`38 passed, 4 subtests passed`；
- 独立复审：`CODE PASS`，复审环境目标测试 `94 passed, 11 skipped`；
- 本机完整测试：`679 passed, 78 skipped, 273 subtests passed`；
- Ruff 与 compileall 通过；
- 183 锁频 H200（GPU0，SM 1500 MHz、HBM 3201 MHz）正式 GEMM/Attention gate：
  `6 passed in 227.39s`；
- GEMM native/periodic request 都返回 complete/approximate、非空 hierarchy/shared evidence，且
  `used_for_latency=True`；
- persistent Attention 仍返回 14 个 periodic 结果，同时明确报告 `cache_fallback`、reason code 和
  `used_for_latency=False`；
- 原 latency payload 和 TileSight 调用路径未被报告器替换。

Stage A/B 冻结 source-digest 清单只在 Stage 4 代码定稿后统一重发，未在开发中间态反复刷新。

### Stage 5：TileOps 全仓扫描

对所有能够取得单一 PrimFunc 的 TileOps kernel 运行 cache projection 和现有 latency 路径。

扫描单位固定为“每个 kernel class 选择一个官方 concrete specialization”。它不是 Op 数量，也不表示穷举了全部 shape、dtype 和调度参数。统计同时保留 kernel class、所属 Op、test ID、specialization 和正式 request ID。

对每个能够输出 latency 的 kernel/request，cache 结果使用下列互斥分类：

```text
cache_complete       TileSight cache problem 完整，分层成本进入正式结果
cache_approximate    使用了已声明近似，分层成本进入正式结果
cache_fallback       cache 证据不足，latency 来自原有成本路径
cache_failed         非正常异常；不得伪装为 fallback
```

最终必须同时报告两个分母：

1. 能够从正式入口输出 latency 的 kernel class 数；
2. 这些 class 中至少一个正式 request 实际消费 cache/shared 分层成本的数量。

另行报告 request 级统计，不能把一个 kernel 的 periodic 与 native request 重复算成两个 kernel。`cache_complete` 与 `cache_approximate` 都算“正常调用 cache 模块得到内存分析结果”，但必须分列；`cache_fallback` 不算。

Gate：

- 输出 complete/approximate/insufficient 数量和原因分布；
- 输出上述 kernel-class 与 request 两套分母及 cache 成功比例；
- 每个计入 cache 成功的正式数值结果都必须带非空 demand、hierarchy evidence 和 capacity digest；涉及 shared 的 phase 还必须带 shared-memory evidence digest；
- fallback kernel 仍能输出与 cache 接入前同类型的 latency payload；
- cache exception 与证据不足分开统计；
- 原有能算 latency 的 kernel 不因缓存输入不完整而消失；
- 新发现的问题只记录，不按 kernel 名增加临时修复；
- 形成可复查的 kernel、access、traversal、cache status、latency status 表。

实施结果：

- 191 个代表 kernel class 全部闭包，172 个进入正式 profiling，137 个输出 latency；
- 历史 137 个 latency class 全部保留；
- 136/137 个 latency class、146/151 个 latency request 实际消费 cache/shared-memory 分层成本；
- 146 个 `cache_approximate`、5 个 `cache_fallback`、0 个 `cache_failed`；
- 191 个独立 worker 无硬超时、无合同错误、无缓存或临时目录清理失败；
- 原始证据、独立重算和剩余边界见 [Stage 5 最终收口报告](tileops-cache-stage5-final-closure-report-cn.md)。

### Stage 6：H200 验证

在锁频 H200 上选择 streaming、广播复用、GEMM 和 attention 测例，由独立 runtime 工作读取 NCU cache/traffic counters 和 CUPTI kernel 时间。

实施 Stage 6 前先冻结独立的 `CacheCounterObservation` 合同和 metric mapping 版本，至少明确：

```text
L1.5 served rate               = 哪些规范化 counter 的比值
L2 hit rate of L1.5 misses     = 哪些 L2 hit/request counter 的比值
DDR read/write bytes           = sector/byte counter 如何换算
L2 request bytes               = request/sector counter 如何换算
```

每个换算保存 NCU 版本、metric 名称、单位、分母和零请求规则。runtime 项目提供规范化 observation；本项目不解析 `.ncu-rep`，也不在报告器中临时拼公式。

Gate：

- runtime 数据不改变 cache problem 和 phase 边界；
- 比较 predicted hit/traffic 与规范化 counters；
- 比较接入前后 kernel latency 误差；
- 记录 workload、clock、cache policy、TileLang/TileSight revision；
- 误差不能通过目标 kernel 专属参数修正。

## 17. 测试分层

CPU contract tests：

- 地址树到 Projection/AffineIndexMap；
- alias/value identity；
- traversal 选择；
- request/result digest；
- TileSight 输入拒绝和异常边界；
- 访问、phase 和流量守恒。

TileSight integration tests：

- 直接运行官方 `model_cache()`；
- GEMM helper 对齐；
- histogram 复用和 capacity sweep；
- write/store/atomic/fusion 行为。

H200 tests：

- 只验证需要编译或 runtime counters 的部分；
- cache 数学本身不要求 GPU；
- 不把 H200 实测值写进某个 kernel 的静态规则。

## 18. 完成定义

本轮只有同时满足以下条件才算完成：

1. 通用路径能从现有事实生成 TileSight `CacheProblem`；
2. GEMM 与 TileSight 官方 general-GEMM cache 结果对齐；
3. elementwise/reduction/attention 不依赖 kernel family 也能生成结果或明确说明缺失证据；
4. cache 结果通过稳定 access ID 回到 phase；
5. DDR/L2/L1.5/shared memory 资源时间进入现有 DAG；
6. 缓存利用、跨层搬运和 shared memory 压力有统一报告；
7. 所有假设、近似和不支持项可审计；
8. TileOps 全仓扫描不出现为单个 kernel 添加的临时分支；
9. 正式 README、架构说明、支持状态和 roadmap 已按真实实现更新；
10. 本计划归档，不继续作为用户文档。

## 19. 需要审查者重点回答的问题

1. `CacheProjectionRequest` 是否只消费现有事实，还是仍有字段会迫使下游重新解析 TIR？
2. logical work grid 与 physical CTA grid 的边界是否足够严格？
3. `CacheAccessBinding` 能否无歧义地把 TileSight per-access 结果映射回 phase？
4. whole-grid 平均流量到 full/tail phase context 的换算是否会重复放大？
5. DDR/L2/L1.5/shared memory 是否保留了足够独立且唯一归属的资源证据，TMA 是否只保留 transport provenance？
6. GEMM helper 对齐是否真正验证通用输入转换，而非形成 GEMM 旁路？
7. persistent、ragged、paged 和 custom scheduler 的不完整边界是否诚实且可扩展？
8. `MemoryHierarchyEvidence` 是否足够支持计划书中的缓存利用和跨层搬运报告？
9. shared memory 与 cache model 分开是否清楚，是否仍存在重复计算？
10. 错误处理和 fallback 是否会把未知信息伪装成有效命中率？

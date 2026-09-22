# 性能分析报告与技术开发协议的对应说明

> 对外技术路线与协议快速索引改在[公开文档仓库](https://github.com/superAngGao/tilelang4tilesight-doc)维护。
> 本页只保留历史报告设计，不再更新为当前使用说明；下文完成状态和字段须按原日期解释。

> 历史模型报告说明，不是当前 runtime 验收结论。当前实现见[支持边界](support-status-cn.md)。2026-09-14 的 NCU 组件及实际验证见
> [runtime 指南](../runtime/README.md) 与 [验证记录](validation/ncu-runtime-joint-20260914-cn.md)。
> 下文旧稿“按总时间比例折算阶段耗时”的方案不适用于当前联合路径；当前只向正式模型
> 反馈已匹配执行条件和访存需求，实测 kernel duration 不产生 Phase 时间。
> 汇总 NCU 不证明协议中的真实 tile/Phase 代价、重叠时间线或精确 CTA 负载分布。

> 日期：2026-09-03
> 报告格式：`tilesight-for-tilelang-profile/1.4`
> 范围：NVIDIA H200、单个 TileLang kernel、模型分析报告

## 1. 结论

当前报告已经能够完整承载技术开发协议中由模型分析工具负责的内容：Tile 操作与元数据、流水结构、阶段耗时、关键路径约束、硬件资源用量、分层内存流量、缓存预测、完整网格时间和六类性能问题诊断。

协议中要求的运行时实测和模型—实测对照仍由独立的运行时采集工作补齐。模型报告不会把模型阶段耗时写成“实测阶段耗时”；CUPTI 提供完整 kernel 时间后，比较层才会按模型阶段时间的比例生成明确标为“折算值”的阶段时间。

JSON 是唯一完整的数据合同。CSV 表格和单文件 HTML 都从同一份已经校验的 JSON 投影，不重新分析 TIR，也不重新调用 TileSight。

## 2. 报告中的三个基本对象

### 2.1 Tile 操作

Tile 操作表示程序在一个逻辑数据区域上完成的计算或搬运，例如矩阵乘、逐元素运算、归约或一次显式数据搬运。报告记录：

- 操作类别、稳定编号和来源；
- 逻辑区域与形状；
- 读写的缓冲区、数据类型、存储层级和访问形状；
- 请求的搬运方式，例如 TMA；
- 相关布局；
- 该操作绑定到哪些流水阶段，以及绑定是一对一、合并还是拆分。

Tile 操作是协议所说的“tile 操作”和“tile 元数据”的正式报告形式。

### 2.2 流水阶段

流水阶段是可以独立排序或与其他工作重叠的最小模型单位。一个阶段可以包含多个 Tile 操作，一个 Tile 操作也可能拆到多个阶段。因此，操作和阶段不是固定的一对一关系。

阶段记录其执行者、所属区域、前后依赖、跨轮依赖、流水缓冲区、资源执行顺序、模型耗时和各硬件资源的服务时间。

### 2.3 模型请求

同一个 kernel 可以产生不同用途的模型请求：

- 周期流水请求：用于计算稳态周期、资源下界、依赖下界和流水容量下界；
- 完整网格请求：用于计算每个工作单元、并发驻留组、尾波、kernel 主体和总时间。

报告按请求保留上下文，避免把稳态周期误写成完整 kernel 时间。

## 3. 协议要求与报告字段

| 协议要求 | JSON 中的正式位置 | CSV/HTML 中的主要视图 | 当前状态 |
|---|---|---|---|
| Tile 操作类别与元数据 | `request_reports[].tile_operations` | `tile_operations`、`tile_operation_accesses`、`tile_operation_buffers` | 已完成 |
| Tile 操作与流水阶段对应 | `tile_operations[].phase_ids`、`phase_relation`、`cost_attribution` | `tile_operation_phase_bindings` | 已完成 |
| 流水结构与依赖 | `official_graph`、`phases` | `phases`、`actors`、`regions`、`dependencies`、`carries`、`pipeline_buffers`、`resource_orders` | 已完成 |
| 阶段耗时与资源用量 | `phases[].timings` | `phase_timings`、`resources` | 已完成 |
| 稳态周期与关键约束 | `periodic_regions` | `periodic_regions`、流水时间线 | 已完成 |
| 热点排序 | 由阶段耗时按请求和执行上下文排序 | `hotspots` | 已完成 |
| 硬件层级汇总 | 由阶段资源服务时间汇总 | `hardware_hierarchy` | 已完成 |
| 不同规模的耗时 | `whole_kernel` | `scale_unit_timings`、`native_grid` | 已完成 |
| 分层访存流量 | `memory.hierarchy[].traffic` | `memory_traffic` | 已完成；证据不足时明确退回基础访存成本 |
| 缓存命中率 | `memory.hierarchy[].accesses` | `cache_accesses` | 已完成；无法分析时报告原因，不填零 |
| 六类性能问题 | `diagnoses` | 页面顶部“性能问题”与 `diagnoses` | 模型侧已完成 |
| 完整 kernel 实测时间 | 未来的 runtime observation | 未来的运行时与对照视图 | 尚待运行时工作 |
| NCU 硬件计数器 | 未来的 runtime observation | 未来的硬件实测视图 | 尚待运行时工作 |
| 模型与实测偏差 | 未来的 comparison | `model_deviation` 将由 `not_evaluated` 变为正式结论 | 尚待运行时工作 |

## 4. 耗时归属规则

报告严格区分“阶段耗时”和“操作耗时”：

| 操作与阶段关系 | `phase_relation` | 可否给出独立操作耗时 |
|---|---|---|
| 一个操作对应一个阶段 | `one_to_one` | 可以；等于该阶段耗时 |
| 多个操作合并为一个阶段 | `composite_phase` | 不可以；只报告复合阶段耗时 |
| 一个操作拆为多个阶段 | `split_operation` | 不可以；报告阶段集合，不把它们简单相加 |
| 同时存在合并和拆分 | `composite_split` | 不可以；报告完整对应关系 |

`tile_operation_phase_bindings` 中始终保留 `bound_phase_latency_s`。只有 `one_to_one` 时，`attributed_operation_latency_s` 才有值；其余情况为空，并由 `cost_attribution` 说明原因。

这样既满足协议按 Tile 操作查看的要求，也不会伪造模型没有独立计算过的数字。

## 5. 各张表的用途

面向一般用户，HTML 使用固定的五层结构：报告概览、发现的性能问题、性能分析结果、程序结构、审计附录。
页面首部明确标注“模型估计，不是运行时实测”。性能结果层展示：

- `tile_operations`：操作类别、逻辑形状、来源、对应阶段和使用的资源；
- `phases` 与 `phase_timings`：流水阶段及模型耗时；
- `periodic_regions`：稳态周期及决定周期的约束；
- `hotspots`：同一请求、同一执行上下文内的阶段耗时排序；
- `hardware_hierarchy`：按资源汇总的服务需求；
- `scale_unit_timings`：工作单元、驻留组、尾波、kernel 主体和总时间；
- `memory_traffic` 与 `cache_accesses`：分层访存流量和命中率；
- `native_grid`：网格、驻留、波次和尾波的完整字段。

操作的逐条访存、缓冲区、操作—阶段对应关系、依赖、诊断指标、证据和假设放在审计附录并默认折叠，供需要审计的人展开查看。
相同诊断问题可跨分析范围合并展示，但原始诊断记录不合并、不删除。CSV 额外提供 `overview` 和
`table_catalog`，让表格使用者能先读核心结果，再按目录定位完整事实。

## 6. 数字的含义与限制

- `modeled_latency_s` 是模型值，不是 CUPTI 或 NCU 实测值。
- `service_demand_s` 是各阶段对某类资源的服务时间之和。由于阶段可能重叠，它不是完整 kernel 的经过时间。
- `selected_ii_s` 是 TileSight 为周期区域选出的稳态启动间隔；它不是完整 kernel 时间。
- `limiting_bound` 由资源、依赖和流水容量三个下界中的最大值产生；并列时保留全部限制项。
- 缓存分析失败时，报告保留 `reason_code`、blocker、assumption 和 diagnostic，基础延迟路径仍可继续，但不会伪造命中率。
- 六类诊断中的“证据不足”和“尚未评估”不是“未发现问题”。HTML 分别以灰色折叠区域展示。

## 7. 可追溯性

模型报告同时保存：

- `semantic_facts_digest`：本次 Tile 操作与程序事实的摘要；
- `model_evidence_digest`：不含诊断结论的模型证据摘要；
- `report_digest`：完整报告摘要；
- 定标、TileSight 结果、内存模型和依赖关系的证据编号与摘要；
- TileLang、TileSight、adapter、设备和编译产物身份。

公共入口会检查 `semantic_facts_digest` 与嵌入的 semantic plan 是否一致。任一 Tile 操作元数据、阶段绑定、耗时或证据变化都会使报告摘要变化。

## 8. 验收检查

报告整理工作的最低验收条件是：

1. JSON 严格往返校验通过，未知字段和缺失字段均拒绝；
2. Tile 操作集合与实际发送给 TileSight 的图中操作集合完全一致；
3. 操作—阶段、工作类别和资源类别可双向核对；
4. 合并或拆分关系不生成虚假的独立操作耗时；
5. CSV 和 HTML 使用同一份视图数据，表的行数和字段一致；
6. HTML 离线可打开，问题按红色、灰色、绿色分组，详细证据默认折叠；
7. 原有 GEMM、Attention 和 TileOps 正式入口仍调用同一条报告生成路径；
8. H200 真实测例重新生成报告后，`semantic_facts_digest`、Tile 操作、阶段和 TileSight 请求能够互相闭合。

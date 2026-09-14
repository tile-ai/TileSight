# Stage 4：source-pipeline 排程的 Perfetto 结构化出口

状态：独立 DESIGN PASS；实现、68 项测试、真实 GQA 官方导入与最终 wheel 隔离验证完成，交 root 最终代码 review/提交。详见[验证记录](../validation/perfetto-source-schedule-export-20260914-cn.md)。Stage 3 基线为 `6fc4e0a`。目标是在既有 Perfetto 报告中显示 GQA 已经由官方 TileSight 求得的局部周期排程。成本、同步约束、流水构造、候选搜索、finite/grid 计算均保持现有语义。

## 已核查的事实

官方目录：`C:/Users/AG/新建文件夹/TileSight_author`，实际 HEAD 为 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。本设计依据该目录实际代码，不假设存在尚未提供的导出 API。

| 边界 | 已有签名或字段 | 导出意义 |
| --- | --- | --- |
| `tilesight/fused_op_pipeline_wave/periodic_schedule.py` | `schedule_periodic_dag(dag, config=None, *, extra_orderings=()) -> ScheduleEnvelope` | 直接消费既有结果，报告不得再次调用 |
| 同文件 `ScheduleWitness` | `ii`, `phase_starts: Mapping[str, float]`, `resource_orders`；`to_dict()` 原样返回三项 | 官方周期起点已存在，单位沿调用链为秒 |
| 同文件 `Phase` / `ResourceUse` | `name`, `latency`, `resources`, `iteration_offset`；`resource`, `service_time`, `offset` | latency 是完成延迟，service 是资源预留时长，不能互换 |
| 同文件 `Dependency` | `source`, `target`, `iteration_distance=0`, `min_delay=None`, `name` | start-to-start 约束；`None` 表示等待源 latency，显式 0 表示源 start；官方允许有符号距离 |
| `tilesight/tilesight_new_api/native_executor.py` | `_finite_periodic_boundary(dag, iterations, witness, anchor_phase) -> _FinitePeriodicBoundary` | 内部计算 `starts`，但返回值只含 warmup/steady/drain/makespan、event/constraint count，不含各节点起点 |
| 本仓库 `model/backends/tilesight/source_pipeline.py` | `_schedule_finite_dag` 调用上述官方 helper；`FinitePipelineSchedule` 留存 makespan、anchor times、orders、计数等 | anchor 是指定 join 的时间，不是所有阶段起点；不能逆推 finite 时间线 |

本仓库 `source_pipeline_costs.py:OfficialPipelineSchedule.payload()` 在周期分支已有 `best_periodic_witness`、`worst_periodic_witness`、`costs.periodic_projection` 和 `costs.timing_instances`。`assemble_source_pipeline_dags()` 已检查每个映射实例的 Timing 与代表节点一致，构造的 `_template_dag` 正是官方 scheduler 消费的 DAG；结构化出口应使用这些既有对象，不在报告重新折叠图或重新绑定成本。

`report/perfetto.py` 当前只消费 `tilesight_periodic.loops`。没有 loop 时只输出 metadata，这是旧行为的正确边界，却遗漏了另一条已有排程来源。其 `_loop_slices` 用 `source_phase_id` 作节点键，并限制非负距离；新 source-pipeline 数据不能未经适配塞入该路径。

## GQA 证据与数量口径

实查文件：`C:/Users/AG/新建文件夹/stage3-finite-pipeline-20260914/gqa-fixed-replay-dgO2vD17/result/joint.json`，SHA-256 为 `d43b37d1092ce03c135ac5766ca441c16161e4514e60af7d5489fa59d725338a`。

以下数值来自 `joint.tilesight_periodic.source_pipeline`，属于这份 Stage 3 重放证据，不作为实现中的硬编码参数：

| 项目 | 实际值 |
| --- | --- |
| `joint.tilesight_periodic.loops` | 空数组 |
| source-pipeline schema | `source-pipeline-official-schedule/v1` |
| best / worst witness starts、模板 nodes | 各 132 个 |
| workload-owner nodes | 56 个；其余 76 个是无工作同步/生命周期节点 |
| 不同 `source_phase_id` | 全部节点 48 个；workload-owner 节点 28 个 |
| 模板依赖 | 168 条：112 条源 start、56 条源 done |
| logical iterations per period | 2 |
| combined II，best / worst | 均为 `1.9297522841018454e-6 s` |
| native `periodic_best_order.periodic_ii_s` | `9.648761420509227e-7 s`，是 logical II |
| verified windows | 2 至 31，共 30 个；有 3 个 actor/axis coordinate 记录 |
| finite projection instances / boundary instances | 4255 / 83 |
| 每个已接受 finite candidate | 4257 events、9477 constraints；额外 2 events 是 completion joins |
| search complete | false；只可称 searched best / worst |

132 是一个折叠模板的排程节点数，不是 132 个不同的 source phase，更不是 56 个 source phase。多个节点可指向同一个 source phase，必须保留 `periodic:xxxx` 节点 ID。重复 N 个周期对应最多 `132 * N` 个节点 occurrence，其中 `56 * N` 个 workload occurrence；此数与 finite event count、全 kernel Work occurrence count 分别报告。

独立审阅补充：56 个 workload owner 中有 16 个 latency 为零，ownership 必须取显式字段，不能以 `duration > 0` 判定。每周期有 68 个资源预留，4 周期为 272 个；168 条边包含 159 条 distance=0 和 9 条 distance=1，4 周期为 663 条 flow、9 条窗后省略。本例 native 两个排序槽的 `ii_mode` 都是 `periodic_best`，worst witness 不能被标成 selected。

该文件外层为 `tilesight-joint-result/v1`，不能直接交给只接受 source-profile 的现有 Perfetto API。`baseline` 是完整 source-profile，可直接提取；`joint` 只保存部分模型结果。联合模型图的正式输入应是产生联合结果的同一次模型调用的完整 source-profile payload，保留其自己的成本、排程和 native 结果。可用已有 fresh model payload 重放并保存该结果，不需重新采 NCU。本文不扩展 joint envelope 的报告入口，也不将 baseline 的 `results` 原样嫁接到 joint 的 native 结果。

## 最小结构化出口

在 `OfficialPipelineSchedule.payload()` 增加可选、独立版本的 `report_schedule`，嵌套在现有 `tilesight_periodic.source_pipeline` 下。旧 witness、成本及有限候选字段继续存在；不要伪造 `loops`。新增值为既有官方 witness 和已消费模板的序列化视图，不产生新的计时模型。

建议最小契约：

```text
report_schedule:
  schema_version: source-pipeline-report-schedule/v1
  schedule_id: <稳定ID，来源为现有projection identity，不用显示名称拼凑>
  status: available | unavailable
  kind: periodic_template | finite_source_order_candidate
  unavailable_reason: <仅不可用时>
  provenance:
    upstream_revision / architecture / official_callable
    projection_digest / template_digest / operation_cost_digest / memory_cost_digest
    witness_source_paths: {best: ..., worst: ...}
  period:
    unit: combined_period
    logical_iterations_per_period: <正整数>
    verified_window_ids: [...]
    coordinates: <既有actor/axis/offset身份>
    time_scope: local_periodic_steady_state
    finite_time_origin_s: null
  nodes:
    - node_id / source_phase_id / representative_instance_id
      actor_id / kind / position / workload_owner
      latency_s
      resources: [{resource, service_time_s, offset_s}]
      timing_source_path
  dependencies:
    - edge_id / source_node_id / target_node_id
      source_endpoint: start | done
      target_endpoint: start
      iteration_distance: <有符号整数，单位为combined period>
      min_delay_s / reason / evidence_ids / source_path
  scenarios:
    best:  {witness_path, witness_digest, combined_ii_s, search_complete}
    worst: {witness_path, witness_digest, combined_ii_s, search_complete}
  counts:
    template_nodes / workload_nodes / dependencies / boundary_instances
  finite_placement:
    status: unavailable
    reason: official_finite_result_has_no_phase_starts
```

字段细节可在 review 后收敛，但必须保留以上语义。为控制体积，`scenarios` 引用同一 payload 内已经存在的 `best_periodic_witness` / `worst_periodic_witness`，不重复复制两份 starts/orders。引用是固定契约字段或结构化 JSON 路径，由消费端查找同一文档；不得解析任意表达式、访问外部路径或网络。验完整后建立内部只读 schedule view。

`nodes` 从 `_template_dag.phases` 直接复制 Timing，再与 `costs.periodic.nodes` 按 node ID 一对一关联。不要在报告用 source phase ID 从 native phase_timings 找 duration：那里是 finite instance 列表，同 source phase 可有多个记录。非 workload 节点只有当官方模板实际给出零 latency、零 resources 时才标成零工作，不能用缺省零补缺失数据。

`dependencies` 同时来自已提交官方的模板 dependency 与 source endpoint/evidence 映射；要求节点、距离、effective delay 对得上。源 start 的有效 delay 为 0，源 done 的有效 delay 为该官方源节点 latency。若出现无法表达的显式 ready offset，标为不支持该依赖端点并保留原证据，不能把它改成 done。resource order 与 source dependency 是不同证据，不把资源次序冒充 source completion 边。

`report_schedule` 不包含自身 payload digest，防止自引用。现有 native `periodic_schedule_digest` 若覆盖 `schedule.payload()`，新运行应自然引用新增字段后的同一份 payload digest；两个位置必须一致。原图、成本、witness、finite candidate 等独立 identity 应保持一致；不能为了旧整包 digest 不变而保留陈旧引用。旧 payload 缺少出口仍可解析，不能谎称已有新出口。

在 finite-only 分支，出口只写 `status=unavailable`、`kind=finite_source_order_candidate`、原因和已有 provenance/counts；不写周期节点位置，`period` / II 明确缺少。Stage 3 的最终 BMM finite 结果允许这种状态。不得借用其他执行类的周期 II，不得将合法 source 拓扑顺序累加为阶段开始时间。

## 报告消费与选择

保持现有 source-profile 输入、`loop_id`、`scenario=best|worst`、`iterations`、原子写入及覆盖规则。可以增加可选 `schedule_id` 专门选择 source-pipeline 出口；它不能与 `loop_id` 同时指定。只有一个可用来源时自动选择；旧 loops 与新 schedule 同时存在而未明确选择时，报歧义，不悄悄切换。多个 pipeline/partition schedule 需要显式 ID；不将各类串到一个时间轴。首轮不必支持分区 schedule 内部结构，未知 kind 返回明确的 metadata-only 原因。

旧 `loops` 路径保留原选择和输出兼容行为。source-pipeline 的 `best` / `worst` 始终表示该周期 witness；不因为 native kernel 总时间排序而换成另一份 starts。

`source_pipeline_grid.py` 按完整 kernel body 选择 `periodic_best_order` / `periodic_worst_order`，保留真实候选身份在 `ii_mode` 中。因此报告 metadata 应分别列出：

- `requested_witness_scenario`、实际 `witness_path` / digest、searched best/worst。
- source-profile `results.kernel_body_latency.selected_order`（缺省规则沿既有契约）以及所选 native result 的 `ii_mode`。
- `matches_selected_native_candidate` 为 true / false / unknown，只有候选身份能验证时才给布尔值。

不要把名字为 `periodic_best_order` 的槽位当作必然来自周期 best witness。若 best/worst 候选总时间相同，min/max 可选中同一候选；保留事实，不人为分配。只显示 native 总数值与选择依据，无 native 总量 slice，无 CTA、wave 或 kernel 绝对起点。

## 周期窗口、单位和图中端点

报告只允许仿射展开官方已经给出的周期解：

```text
phase_start_s(node, r) = witness.phase_starts[node] + r * witness.ii
phase_end_s = phase_start_s + official_template.latency
resource_start_s = phase_start_s + official_resource.offset
resource_end_s = resource_start_s + official_resource.service_time
```

这里的 `r` 是局部显示重复索引，II 必须为该 witness 的 combined II。`logical_ii_s` 只作注明，不能用于以上公式。禁止将 phase durations 相加、按源代码次序安放、按 makespan 或实测时长缩放、重新运行 scheduler。

请求计数保留 1..32 上限；新路径的单位明确为 combined periods，不沿用逻辑 loop trip count。默认从 `verified_window_ids` 第一项选择不超过请求数的连续窗口，遇缺口停止；每个显示 occurrence 带 `repetition_index` 与所对应的 `verified_window_id`。GQA 默认 4 对应验证窗口 2..5，显示时间仍从 witness 的局部坐标展开，不表示 finite 启动后的真实 2..5 窗口起点。verified windows 不存在或无法确认单位时，不跨周期展开，返回明确不可用原因，不能从 finite instance 数除出周期数。

保留 node ID、source phase ID、representative instance ID、actor、kind、窗口和 source path。该局部重复不覆盖 startup/drain 的 boundary instances；后者只计数。无工作同步节点仍有已知时间：用零时长 slice 或 instant 显示并单独计数，不能丢弃后再把依赖直接跨接到下一 workload。

依赖连接 `(source_node_id, r)` 与 `(target_node_id, r + distance)`，距离允许负数。只有两端均落在展示窗口且可定位才输出 flow；分别统计窗前、窗后、缺失端点导致的省略。源 `start` flow 锚在源开始，源 `done` flow 锚在源完成，目标锚在 target start；metadata 中保留 effective delay 与原始语义。不能复用旧 `_loop_slices` 将所有 flow 起点画在 phase start 的行为来表示 done。若 Chrome Trace 导入不能准确绑定完成边界，必须先以官方端点时间的显式 instant 锚点验证，不挪动任何节点时间。

JSON trace `ts` / `dur` 使用微秒值；`displayTimeUnit=ns` 只是显示提示。原始秒值留在 args。校验非 bool 的有限数、合法正 II、非负 latency/service/offset 和 signed-int64 ns 范围；还需校验展开及相加后的时间。官方不保证其他未来 witness 起点域时，不擅自裁零/归一化，先明确不支持并保留原因。

实现期真实导入发现 Perfetto 57.2 对部分很长的小数 duration 解析失真：`0.00037948925274577185` 微秒导入成 5 ns，而模型值为约 0.379489 ns。经独立 review 同意，新 source-pipeline 路径在展示边界将每个 start/end 按 nearest integer ns、half-up 量化，再以 `ns / 1000` 输出；duration 是量化后的 end-start。lane 与 flow 锚点使用同一整数坐标，args 同时保留原始秒及 `display_start_ns` / `display_end_ns`。这只定义显示精度，不改任何模型输入、输出或 witness，旧 loops 路径保持原行为。真实反例和半 ns 碰撞须通过官方导入验证，不放宽误差断言。

## 未知与序列化处理

新增只用 JSON 基础类型，稳定排序，不泄漏 dataclass、MappingProxyType、私有 loaded 对象。`json.dumps(..., allow_nan=False)` 后可读回；报告不导入或加载 TileSight、TileLang、GPU 环境。schema/shape 错误、重复 node ID、unknown node reference、错误 witness identity/单位或成本 digest 不一致应报契约错误；输入明确报告 unavailable、缺 starts/latency 等覆盖缺失，则产生 metadata-only 或带逐节点省略原因的 partial 图，不能静默补齐。

每份图应有 `coverage=periodic_window|partial_periodic_window|metadata_only`、所用来源版本、input/projection/witness digest、模型修订、成本来源、搜索状态和省略数量。starts 覆盖模板 ID 才能称完整模板覆盖；各类数量分开记录 `template_nodes`、`expanded_nodes`、`workload_slices`、`zero_work_markers`、`resource_slices`、`flows`。阶段标签来自 ID 和可验证的源映射；无映射时显示原 ID，不凭 kernel 名猜 QK/PV 等语义。

对于旧 source-pipeline payload，没有新出口时明确 `missing_structured_schedule_export`，可重放同一份 source 输入得到新出口；不要在渲染时重跑模型。对于 finite-only、串行 summary、unsupported class、失败模型，保留已有 native 总数与原因，拒绝伪造排程。

## 实施范围与 gates

预期修改仅限 `source_pipeline_costs.py` 的结构化序列化、必要的小型契约定义/验证、`report/perfetto.py` 的 source-pipeline 消费路径及相关测试。必要时从已有成本对象传递 revision/architecture 字段，不引入计算。不要修改官方目录、成本绑定、source graph、finite scheduler、grid policy 或运行时观测映射。不增加 joint envelope 支持、CLI 或新的 NCU 采集步骤。

独立 review 通过后按以下 gate 实施；每一步失败先定位，不扩大模型修改范围：

1. **身份和数值不变。** 同一份模型证据导出前后，原始图/成本/witness/finite candidate 的规范化数据一致；II、全部 starts、latency/service/offset、native kernel 秒数不变。允许整包 digest 因附加报告字段变化，但所有引用必须同步一致。新字段生成不得增加官方 scheduler 调用次数。
2. **GQA 真实契约。** 用上述 replay 的正式 source-profile 模型结果验证 132 node IDs 与 starts 一对一，56 workload nodes、168 依赖及所有端点/窗口映射；保存 joint model payload 的路径及 digest。默认 4 周期应覆盖 528 node occurrences、224 workload occurrences、304 zero-work occurrences（若有省略必须解释），使用 `1.9297522841018454e-6 s` 扩展；资源和 flow 数从证据推导并核对，不硬编码模型数据。
3. **消费安全与兼容。** 旧 GEMM loops 输出保持兼容；测试 source start/done、负距离及两侧边界、缺失节点、未知 scenario/ID、双来源歧义、非有限数、零时节点。至少一个候选排序交换的证据测试，证明 native selected 与 witness best/worst 没有混淆。finite BMM 无 II/starts 时只能 metadata-only。
4. **离线序列化。** 新 payload round-trip 后产物确定，无模型/GPU依赖；未知 schema 清晰失败；输出数量/单位、atomic write 与 overwrite 行为保留。
5. **真实 Perfetto 导入。** 用既有 trace processor/导入验证方法检查 GQA 图能导入、实际节点/资源数量、量化后的时间、依赖端点和 metadata。特别验证 done flow 与零时锚点，无意外 slice 嵌套、端点错绑或视觉拉长。保留可打开的 trace JSON 和验证摘要。
6. **独立代码 review。** 确认本轮仅增加事实出口与消费，不出现 duration 累加、定时求解副本、finite 起点推断、模型成本或流水行为变化，再提交实现。

finite 各阶段起点的完整导出另需官方结构化返回契约，在当前修订不具备该能力。本轮只把真实可用的周期排程接到 Perfetto，并将其余覆盖边界写清楚。

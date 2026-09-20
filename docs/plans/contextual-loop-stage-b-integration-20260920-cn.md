# 上下文循环 Stage B：正式有限 DAG 与成本接线

> 2026-09-20 更新：本文 B2/B3 的全 CTA 建图与取最大完成时间方案已由[按计算量选择一个代表 CTA](max-compute-cta-20260920-cn.md)替代；以下保留设计过程。B1 的同步、覆盖和数据证明继续用于选中 CTA。旧全量批次已停止，不计为完成。

日期：2026-09-20。版本 v0.3，状态：B1 CODE PASS；B2/B3 DESIGN PASS，代码已接通、正在独立代码审阅及完整正式入口验证；C 旧测试迁移尚未实施。

工作分支：`fix/contextual-loop-execution-20260920`；原始基线：`9065a328a9357d7da33cbabb89b61f8361a0e2d0`。本方案建立在同一工作树已实现、独立审阅通过的 Stage A 和 named-barrier 修正上，不回退或覆盖其未提交改动。

上位方案：[按 CTA 上下文递归求值的循环执行分析](contextual-loop-execution-20260920-cn.md)。本篇细化其 B，不替代 A 的执行语义，也不提前执行 C 的旧测试迁移。

## 1. 目标与当前证据

目标：让上下文相关循环通过正式 `profile_source_primfunc` 入口，得到真实发生的完整 CTA 有限 DAG、官方 TileSight 成本和 kernel latency。整体时间取完整 CTA 结果的最大值；不把不同执行路径的阶段最大值拼接起来。

本轮只读取 Python/高层 TIR。TileSight 仍固定 `48e4158`，不在这里切换预览版接口。

当前真实输入为固定 TileOps `95ba6cae` 的旧 persistent Attention。以下是主 session 在 183 对原始高层 TIR 的新探针结果，不是已完成全 CTA 验收：

| 项目 | CTA 0 | CTA 124 |
| --- | --- | --- |
| 实际内层次数序列 | 1、16、5、12 | 5、12 |
| 逻辑 KV 次数合计 | 34 | 17 |
| 同步证明 | complete | complete |
| 事件投影实例数 | 2775 | 1398 |
| 修正前覆盖及数据证明 | 完成覆盖后实例 2783，data complete | 覆盖处报 `active_operation_missing_events:phase:78846781c5cbcdb5b70c` |

更正早期探针口径：2783 是完成覆盖后的实例数，不是 coverage 记录数；实际 coverage 记录为 213。不得将实例数与 KV 次数、源操作数或累计工作量混用。

主 session 已核对 CTA 124 的缺失 phase：producer 每个 query 收尾处，`region0068` / `control0014` 的 `gi_vp % 2` 分支中，else 的 `T.tma_copy` 写 `v_smem_1`。该 CTA 的两段 KV 为 5、12，收尾前状态 `gi_vp` 分别为 4、16，均选择 `v_smem_0`，所以该 else phase 合法地从未执行。CTA 0 的两个 assignment 会执行到这个 phase。这不是缺少同步，也不能补出一次搬运。以上名称和状态只用于说明真实反例，不作为实现规则。

已知通用缺口是：当前覆盖检查仅认识静态零次轴及可全局求值的未选分支，尚不完整消费真实执行中的零次访问、退出后缀和上下文分支证据。修正须建立正面证据，不得以“没有事件”推导“不活跃”。

九个时间轴外置后，目标的 129 项单次 compute Work 已完整；这不代替全 CTA 覆盖、访问独立性或正式 latency 验证。

## 2. 改动范围

| 模块 | 本轮职责 |
| --- | --- |
| `contracts/source/iteration.py`、`contracts/source/synchronization.py` | 集中定义执行跳过及覆盖证据；沿用 frozen dataclass 和已有 payload 机制 |
| `model/graph/synchronization.py` | 在同一次 walk 中记录已进入 region 和明确跳过范围；不改变 barrier 协议 |
| `model/graph/pipeline.py` | 消费上述证据完成 phase 覆盖，不补造未执行操作 |
| `model/graph/cta_execution.py` | 保留固定轴快速分组；增加基于完整执行计划的上下文 partition |
| `model/graph/cta_memory_independence.py` | 必要时从实际 action 坐标和操作前状态求地址，复用现有冲突判断 |
| `model/backends/tilesight/source_pipeline_costs.py` | 区分上下文时间量与未知单次 Work；完整传递外部时间轴 |
| `model/backends/tilesight/source_pipeline_classes.py` | 复用预构执行计划和现有官方成本、有限 DAG、最大完整 CTA 组合 |
| `contracts/source/cta_execution.py` | 如需增加外部时间轴/执行证据引用，集中维护，旧记录保留缺省兼容 |

不增加第二套表达式解释器，不按 kernel 名称、变量名或 CTA 编号取模识别结构。不修改成本公式、官方硬件能力表、寄存器/驻留估计、缓存模型或多波策略。

## 3. 同一次 walk 的执行与未执行证据

### 3.1 保留已有 LoopVisit

继续使用 Stage A 的 `LoopVisit`：CTA、actor、外层时间坐标、入口状态序号、原边界表达式、精确次数和退出位置。

`executed_iterations` 表示进入 body 的次数，包括进入后立即 break 的当前轮；不能据此认定该轮内所有操作都执行了。

### 3.2 新增最小跳过记录

在 `contracts/source/iteration.py` 集中定义记录，建议接口如下；最终命名可由实现审阅统一，字段职责不变：

```python
InactiveRegionVisit(
    actor_id,
    cta_coordinates,
    iteration_coordinates,
    state_sequence,
    region_ids,                 # 本次决定实际跳过的子树根/顺序后缀根
    reason,                     # zero_trip / unselected_branch / loop_exit
    cause_fact_id,              # loop/control 身份，不是自由文本
    loop_visit_index=None,
    omitted_iteration_range=None,  # 如退出后的未来轮次，半开区间
    participant_coordinates=(),    # 作用范围；不能把部分线程跳过当成整个 actor 跳过
)
```

记录装入同步结果的可选字段；来源由原 semantic、schedule、quantity-context digest 绑定。引用 LoopVisit 时按同一结果中的稳定位置/身份关联，不重新求值边界。记录有以下产生位置：

- 循环入口次数为零：记录 body 子树未执行，保留零次 LoopVisit。
- 分支精确求值：记录未选择的子树和当前 actor/参与线程、时间坐标、状态；已选择子树继续原 walk。
- break：沿专用退出信号传播时，记录当前迭代尚未访问的顺序后缀；由所属 loop 记录剩余迭代范围。不得把退出后仍会执行的外层后缀标为不活跃。

不能列出不存在的坐标来伪装一次执行，也不逐个展开被跳过的未来迭代。部分线程未选分支只在其参与域内有效，不能抹掉其他线程的 Work；原线程分歧支持边界保持不变。

### 3.3 同时记录进入过哪些 region

仅保存一条未选分支不能证明某 phase 在整个 CTA 从未执行。同一次 walk 还需记录实际进入的 `(actor_id, region_id)` 集合；参与线程为空的子树不登记为进入，而登记明确 skip。记录在同步结果的可选字段中，例如：

```python
entered_regions=((actor_id, region_id), ...)
inactive_region_visits=(InactiveRegionVisit(...), ...)
```

集合表示“该 CTA 的这个 actor 在完整执行中至少进入过一次”，不声明次数，也不替代已有 action/实例记录。不新增第二份 Work 或逐操作状态容器。实际累计工作量继续由已有 workload-owner 实例统计。

仅在同步计划有限展开完整、相应 actor walk 正常完成时消费这些证据；失败或预算截断不能发布完整覆盖。进入集合、未执行记录与动作必须来自同一次遍历，不能在后处理中根据事件缺口补一份“证明”。旧固定路径不发布新增可选字段，避免无关 payload 身份变化。

`complete_source_phase_instances` 消费规则：

1. 已有实例保留现有事件来源/投影证明，不因某次访问被跳过而删除其它访问发生的 Work。
2. 没有实例的 phase，只有在本 actor 的完整 walk 中对应 region 从未进入，且自身或祖先有明确匹配 skip 时，才能标为上下文不活跃。
3. region 曾进入但操作没有 action 仍报错；删除真实 action 不能被另一次外层访问的 skip 掩盖。`fact_dispositions` 的 `outside_expanded_actor_or_inactive_region` 兜底字符串不是未执行证明。
4. 旧普通入口未携带新证据时沿用原覆盖规则，不将空缺省值解释为“已证明未执行”。
5. 源入口初始化和零工作元数据沿用已有规则；不得将缺失有成本操作改归元数据。

必要验证包括：证据引用存在、所属 CTA/actor 一致、跳过子树位于相应控制范围、记录与当前源身份一致。某 phase 在多个外层访问中只有部分未执行时，entered 集合仍包含它，不能因为存在一条 skip 就把整个 phase 抹掉。采用现有编解码/摘要，不新建复杂证明框架。更深的恶意篡改防护可列 open question，不在这里无限扩张。

## 4. 数量准入：只放行有执行证据的时间差异

现有 `_require_uniform_time_counts` 同时承担时间量和非时间量拒绝，本轮需要明确分流，不能整体关闭。

建议用专用结构化结果/异常 `ContextualCTAExecutionRequired` 表示需要进入上下文路径。正式入口只捕获此项和已有 CTA 分支分类；不得解析错误文案或捕获任意 `ValueError` 后兜底。

准入顺序：

1. 校验 quantity context 与 bundle 身份、原动态表达式和归一化记录。继续保留 `maximum_workload` 原含义。
2. 非 exact 项若对应已确认的 `serial/unrolled` 时间轴 extent，可申请上下文执行；实际接纳还要等完整 walk、同步和访问证明。
3. 空间轴 extent、访问形状、单次操作数量等非时间 Work 信息未知，不能用本路径放行。
4. 显式循环退出可能使实际发生量不同于固定上界，同样需要上下文执行证据；不能只看 normalized extent 已是整数。
5. 动态起点仍遵守 A 的范围：只有固定或绑定输入后全局可确定的起点。未知输入、未解码控制、线程间不一致的循环次数继续明确拒绝。

单次 Work 必须在使用同一 Timing 的实例之间一致，包括形状、dtype、参与域及影响工作量的操作属性。仅地址变化不自动等于 Work 变化；但影响有效访问大小或参与量的谓词不能当作纯地址忽略。

先沿现有表达式依赖查询证明 Work 根不依赖 CTA、实际时间轴或变化的有限标量状态；若有依赖而仍希望复用，必须在各真实 action 的 before-state 中精确求值并比较这些数量/属性。比较对象包括 primitive 中影响 Work 的非访问参数、访问形状、空间参与域等；不能只检查 CTA 依赖而漏掉随时间迭代变化的量。无证明时拒绝，不把同一份静态投影自比当作不变性证据。

实施入口复用 `cta_execution.py` 已有 `work_roots` 收集和 `_Dependencies.get`，补上返回的 state 依赖以及时间轴集合，不能继续只取 `axes & block_ids`。需要按实例求值时复用 `finite_state_queries(resolver, sync)` 和现有 resolver，按 action 身份取得操作前状态；不新增解释器或用更新后的最终状态替代。

第一版不增加逐实例重定价。发现单次 Work 随上下文变化且不能证明等价时，明确报告不支持；不能将最大 Work 复制给所有实例。已有静态成本 digest 相等只证明“提交的输入相同”，不能代替这一语义证明。

### 4.1 B2 的 Work 根：只检查数量，不解释矩阵值

复用现有数量投影的语义信息，按以下范围收集每个源 phase 的 Work 条件。该表是语义字段分类，不是 kernel 分类或变量名称规则。

| 条件 | 处理 |
| --- | --- |
| 空间 tile、线程参与域的 extent/shape | 检查其常量/原表达式；时间轴和 block 轴不混入单次倍率 |
| buffer/access 的有效区域 shape、dtype | dtype/固定 shape 来自原事实；动态 shape 使用原表达式，不只看 normalized 整数 |
| primitive 的 extent、布局、指令意图及影响数量/访问模式的控制属性 | 按已有 primitive 参数角色和 Work 投影实际消费字段检查，不通过参数名字猜作用 |
| 操作级 access predicate、有效参与范围 | 若改变单次访问数量则检查；不能作为“仅地址”丢弃 |
| 整个操作是否进入的结构分支 | 由 B1 实际执行证明决定次数，不要求未选择的路径也发生 |
| 已外置的时间次数 | 归执行实例，不再作为单次 Work 不变量 |
| 普通矩阵元素、fill 的数值、普通算术输入值 | 不读取/比较内容；其运算种类与表达式结构已由 Work 提取负责 |
| 纯地址 offset、tile 位置、buffer 槽位 | 不要求取值相同；访问关系与范围由原数据/跨 CTA 证明负责 |

不能沿所有 `operation.value_root_ids` 追矩阵数值。也不能将所有非 read/write primitive 参数不加区分地都当作数量；同步 token 由同步合同负责，普通 `value` 由数值计算语义负责。未能按已有参数语义区分的、确实可能影响 Work 的字段明确拒绝，不隐式忽略。

依赖遍历统一走 `SemanticValueIndex.children()` / `value_dependencies()`。目前 `_Dependencies.get` 的手写遍历没有显式消费 `definition_id` 合同；B2 修改时必须接到中央 value index，使定义引用、操作数和定义一致性由同一个入口维护。局部 scalar load 的 writer/state 依赖继续沿已有 `_Dependencies`/FiniteScalarState 逻辑处理，不另建名称绑定。

### 4.2 B2 的最小不变性算法

1. 一次按 phase 收集数量根与固定属性。没有 CTA/实际时间轴/可变 scalar-state 依赖时，使用现有 resolver 的精确结果和静态事实形成签名。
2. 存在上述依赖时，仅在该 phase **真实发生的 Work 实例**上绑定 CTA、时间坐标及 `finite_state_queries` 提供的操作前状态，精确求相关数量根；不访问矩阵内容，不遍历不存在的迭代。
3. 同一个 phase 的所有这些数量/属性必须相等，且与将被复用的静态 Work 输入一致。实际值虽彼此相等但与 normalized 最大值不一致，也不能直接复用原成本。本轮返回明确不支持，不增加逐实例重定价。
4. 实际参与域也必须一致：核对 actor 线程轴身份以及每次 Work action 的 `participating_coordinates`（空值按现有合同展开为完整 actor 域）。不能只比较线程数量，更不能有的实例半个 actor、有的完整 actor，却共用一份成本。数量签名也必须与静态 Work 所使用的源参与域一致。
5. 同步/控制 action 不因为参与者变化就被额外当成 Work。Work occurrence 的判定复用现有事件投影 `workload_owner` 规则，不维护另一套 kernel 特例。
6. 某 phase 在部分 CTA 不发生是合法的；只比较实际发生处。全 launch 均不发生的 phase 没有累计 Work，不能为其制造一次样本。

实现可先用结构不变性快路解决目标输入；仅实际遇到必要依赖时使用上述已有状态求值能力。求不出、值不同、参与域不同分别给明确拒绝原因。无需概率分布、矩阵解释器或更细线程成本模型。

跨 CTA 成本签名比较保留，但它处于上述语义校验之后。签名相同不能证明原始数量根不变；反过来，只有次数不同不意味着单次成本不同。

## 5. CTA partition 与倍率归属

### 5.1 固定轴路径不受影响

原 `partition_source_cta_execution` 的固定轴 skeleton 分组继续保留。上下文路径以 Stage A/B 的完整执行计划为输入，例如增加可选 `synchronization_plans` 参数，而不是删除旧函数对未知状态的拒绝条件。

新 partition 验证完整 CTA 域、无重复或遗漏坐标、每份计划的源身份及完成状态。CTA 来自 block-binding fact ID 与 launch，不从循环变量名或逻辑 assignment 数推导。

第一版允许每 CTA 一个 singleton group，全部真实计划均保留。完整动作/时间轨迹、同步参数、必要控制状态和单次 Work 条件证明一致后才可压缩分组；仅 34/17 总次数相等不是等价证明。等价压缩不是 B 的验收前提。

### 5.2 sync 只建一次

执行计划按 CTA 构建一次，在本次分析的局部映射中复用，传给 partition、phase 覆盖、数据版本证明、地址证明及成本绑定。`_bind_official_pipeline_costs` 已有 `synchronization` 参数，优先复用，不新增全局缓存。

序列化证据保留源身份和各 CTA 的证明摘要；运行期对象复用不是静默读取历史分析缓存。

### 5.3 全部时间轴只计一次

partition/执行证明显式提供 `externally_iterated_axis_ids`，来自该路径负责实例化的语义时间轴全集；不能仅取已出现 action 的坐标，也不能仅取 `constant_time_axis_bounds`。

包括本 CTA 零次、因外层退出未进入的内层时间轴；排除 block/thread/空间 tile 轴。backend 已有 `external_time_axes` 参数，接线后继续由 Work 的唯一倍率 owner 检查负责。

累计 Work 只按实际 `workload_owner` 实例求和；没有实例的不活跃 phase 不产生一次默认 Work。同步、控制和辅助 join 不增加实际计算/搬运量。

### 5.4 中央合同和调用接口的最小增量

保留 `SourceExecutionPartition` / `CTAExecutionGroup`，不建立第二套 Work IR。建议在 `contracts/source/cta_execution.py` 增加一条纯数据证明类型和 partition 的缺省字段：

```python
@dataclass(frozen=True)
class CTAPhaseWorkProof:
    phase_id: str
    quantity_expression_ids: tuple[str, ...]
    proof_method: str             # structural_invariance / exact_occurrence_values
    quantity_signature_digest: str
    participant_signature_digest: str
    checked_occurrences: int

# SourceExecutionPartition 的新增可选成员
externally_iterated_axis_ids: tuple[str, ...] = ()
execution_plan_digests: tuple[tuple[Coordinates, str], ...] = ()
phase_work_proofs: tuple[CTAPhaseWorkProof, ...] = ()
```

摘要引用已有 semantic、quantity 和实际参与域信息；具体 Work 值继续在现有 source Work/成本证据中保存，不重复另一份工作量容器。固定旧路径的缺省字段没有“已证明”的含义；上下文路径必须有完整执行身份和显式 Work 证明。

模型侧接口最小扩展为：

```python
partition_source_cta_execution(
    source_dag,
    *,
    resolver=None,
    synchronization_plans=None,  # None: 原固定 skeleton 路径
    max_ctas=4096,
    ...,
)

check_contextual_work_preconditions(
    source_dag, *, resolver=None,
) -> tuple[str, ...]  # 空 tuple 表示无已确定阻断，不等同完整 Work 证明
```

上下文调用输入必须是整个 launch 的完整同步计划集合，不由该函数偷偷重新构建 sync。逐项核对源/graph 身份、CTA 唯一完整覆盖及 finite/synchronization complete；消费 B1 的实际控制证据。外部调用方负责先执行空间准入，再构建一次计划并复用。

`check_contextual_work_preconditions` 复用同一根收集器，在昂贵 sync 前排除未知空间 shape、无法识别的数量属性等确定性缺项。有必要的时间/state 依赖而尚未实例化时，只留待实际 before-state 检查，不猜值、也不提前声称不变。完整函数返回 partition 中的证明与明确失败原因。

上下文分组第一版固定为 singleton，每组 `representative_coordinates == member_coordinates[0]`、`member_count == 1`。`execution_signature` 使用真实计划身份；不把 normalized `constant_time_axis_bounds` 写成实际次数证明，不按总次数合并。

`constant_time_axis_bounds` 在此路径不作为倍率源；新增 `externally_iterated_axis_ids` 为唯一外置时间轴清单。`work_context_status` 使用明确新状态，例如 `context_invariant_per_occurrence_work`；backend 仅在证明记录与当前执行计划匹配时接受，不把它伪装成旧 `block_invariant_declared_work_quantities`。

已有 fixed skeleton 分组、旧状态含义和调用者不改变。新的结构化不支持原因直接返回 partition 的 `unresolved/work_context_unresolved`，不靠异常文案路由。

### 5.5 B2 新增的必要测试

- 两个/三个 CTA 的完整计划输入产生 singleton，缺 CTA、重复 CTA 或源身份不匹配拒绝；不能在 partition 中重复调用 sync builder。
- definition 引用链里的时间/CTA/局部状态依赖不会漏检；非法 definition 引用保持中央 value index 的拒绝。
- 时间次数不同、单次 tile 数量相同可以复用；空间量、dtype 或数量属性变化不得冒充次数变化。
- 普通矩阵数值未知、纯地址随迭代变化不阻塞数量检查；真正影响数量的输入缺失仍拒绝。
- 同一 phase 真实实例的参与线程集合变化，即使集合大小相等，也不得共用静态参与域。
- 有状态数量使用操作前快照；不使用最终状态或另一个 actor 的私有值。
- 没有实例的内层时间轴仍在外置清单；真实 Work 不重复乘全局次数，不按 actor 数重复计数。

只补这些职责的独立小 fixture 和实际两 CTA 验证，不扩成新的对抗测试框架。

## 6. 跨 CTA 地址独立性与成本上下文

本轮只消费现有保守范围证明；若失败则明确拒绝，不在 B2 实施实际 footprint 扩展。全局最大时间范围、未执行后缀或缺少有限状态造成的保守失败，可在后续独立方案中使用同一执行计划的实际 action 坐标及操作前快照改善，但不是这轮授权范围。

2026-09-20 补充真实核查：当前未修改的 `prove_cta_memory_independence` 对整个 132 CTA 域已返回 complete，`projection_points=1056`、`unique_rectangles=1024`、`pairchecks=0`；两个 global 输出 access 各有 512 次投影覆盖。因此本轮不修改 footprint 模块，直接复用该完整证明。下面的实际访问扩展保留为遇到真实阻断时的边界说明，不属于当前实施清单。

现有 `prove_cta_memory_independence` 输入必须覆盖整个 launch，而不只是两个代表 CTA。共享只读输入允许复用；写/读写跨 CTA 冲突、未知访问、atomic 及不支持的别名继续遵守现有边界。暂不增加可选执行计划参数。

现有保守范围可以包含未实际发生的访问，证明仍成功时是可用的保守独立性证明；它不能被当成实际请求量累计。若后续实施实际范围改进，则只对真实发生的内存操作求范围；不能用 normalization 的最大循环范围补出访问。actor 参与线程域继续进入地址求值，不能只取一条 lane 就声称全部线程有效。

本轮记录静态证明方法、源身份、保守投影计数和拒绝原因；计数不得标成实际访问次数。未来“静态证明失败后改用实际访问证明”也必须是明确的证明选择，不是失败后默认独立。

成本继续使用当前全 grid 的官方静态 cache 及 nominal per-SM service。同一 phase 的每次实际发生消费已证明可共用的 Timing。报告注明不模拟逐 CTA/逐轮实时缓存状态；不得为各 CTA 分别调整带宽来对齐结果。

这里是需要验证的复用条件，不是已保证成立：现有成本绑定在有实际 occurrence/回灌输入时，会将 occurrence 投影交给内存组件；不同 CTA 的访问实例证据可能使 `memory.digest()` 不同。不能删除记录、修改 digest 或绕过静态签名检查来制造相等。

实际调用条件已核对：当前只有 `source.observed_inputs is not None` 才构造上述 occurrence 回灌记录。本轮 source-only 输入为 None，不应为了这条未走到的联合路径扩大 B 的设计；不宣称非均匀 CTA 的 runtime 回灌已经得到支持。

先分别完成 CTA 0/124 的正式有限绑定，记录官方 cache 事实、单 phase Timing 和实际 occurrence 用量证据各自的身份。若只有实际发生量证据不同而名义 Timing 来源相同，可在审阅后明确比较“被复用的静态成本输入”与“每 CTA 实际用量”两种身份，完整保留后者；若 cache/Timing 本身不同，或当前公开合同无法区分，先报明确阻断并补充方案。本轮不预先搭建新的 cost context 架构，也不承诺带 runtime 回灌的不同 CTA 已可共用成本。

## 7. 正式执行与组合

进入昂贵枚举之前先验证：有限 launch 域、预算、单驻留、CTA 数不超过 SM 数、singleton cluster，以及可判明的非时间 Work 条件。不符合者尽早返回明确原因。

通过每 CTA 的同步、phase 覆盖、访问版本、单次 Work 和跨 CTA 独立性证明后，复用：

```text
完整 CTA 执行计划
→ phase instances + dependencies
→ 官方 operation/memory costs
→ 显式有限 DAG
→ TileSight 有限 source-order 分析
→ 每个完整 CTA 的 completion
→ max(所有完整 CTA completion)
```

本路径继续设置 `finite_execution_class=True`，不要求强行折成一个周期模板。有限候选输出不宣称最优流水、周期 II 或搜索完整。

`model_partitioned_pipeline_grid` 已实现完整 class 最大值，复用即可。输出所有 CTA/组的成员数、发生量、完成时间和临界 CTA/组；禁止按 phase 分别取最大值。

约 132 次、每次 6–7 秒的初次 sync 枚举可以接受，但不能在下游再重复构建。先完成代表 CTA 的有限链路验证，再做一次全 CTA 验收。成本/缓存静态绑定若重复成为实际瓶颈，只在相同已证明输入下复用本次对象，不另建历史缓存或改变定价范围。

## 8. 分步实施与验收

### B1：实际覆盖证据

- CPU：零次 body、入口即 break、内层 break 后外层继续、当前迭代后缀、未来轮次、同 phase 在部分外层访问活跃而在其他访问未执行。
- CPU：上下文分支未选、线程参与域不串扰、嵌套三层循环；来源和 payload 往返。
- 负例：删除真实 phase 的动作后 entered 证据仍在，不能被另一轮 skip 当作不活跃；删除必要跳过证据、把证据放到另一 CTA/actor/无关控制范围，均不得放行。
- 两个真实代表 CTA：CTA 124 收尾 `v_smem_1` phase 有精确未选分支证据，CTA 0 同 phase 保持活跃。CTA 0、124 data proof 均完整，实际 Work 次数不变。

### B2：准入、Work 与访问接线

- CPU：上下文时间 extent 可以进入证明路径；未知访问形状、空间 extent、单次 Work 差异仍拒绝；缺失/过期 quantity context 仍拒绝。
- CPU：时间轴完整外置，包括完全未进入的内层循环；零次不产生默认 Work，空间 Work 不被错误外置。
- CPU：实际访问排除已退出的假迭代；真实跨 CTA 冲突仍拒绝；CTA 域遗漏、重复、身份错误拒绝。
- CPU：空间准入失败发生在展开前；预算失败保持失败，不返回截断 latency。
- 代表 CTA 正式成本路径得到有限正 completion，使用官方真实 Timing，不以合成 Timing 代替产品验收。

### B3：全 CTA 与正式入口

- 一次完整 CTA 枚举和累计核对：132 CTA、256 assignment、512 query 子工作，KV 长度 1…16 各 32 次，总计 4352。以上是固定输入验收常数，不进入实现路由。
- 一/二 assignment 的 CTA 分布及完整实例符合原方案独立手算。不能把 body-entry 次数直接当有效 assignment 数。
- 累计 logical Work、请求字节与上位方案 §8 的单次公式对账；不与 cache 后的 DRAM 流量混淆。
- 正式 `profile_source_primfunc` 返回有限正 kernel latency；结果等于独立单波完整 CTA 最大值，并披露静态内存近似和有限 source-order 范围。
- 相同总次数、不同执行顺序的反例不能被合并；singleton 实现则直接保证不错误合并。
- GEMM、WS GQA、Sum、GELU 四个正式示例与本轮冻结基线预测数值不变；如发生变化，先解释来源，不更新 expected 做绿。
- 独立代码审阅覆盖证据、倍率、访问独立性、旧路径回归及官方输入一致性，通过后才确认 B 完成。

不在每个小步骤重跑全仓。CPU 定向验证先行，代表 CTA 用同一份 fresh 证据复用；最终正式完整依赖环境测试显式限定产品 `tests/`，tools fixture 的硬件/上游环境失败另行列明。

## 9. 后续 C：13 条旧失败的职责迁移

B 正式链路成立后，再按上位方案 §8 独立处理旧 13 条 failure。保留真实成功断言；不提前改成 unsupported、skip、xfail，也不以私有 helper 的退出掩盖当前正式路径失败。

本篇不修改旧 persistent 成功测试，不改旧 class/region 名称 expected 来推动 B。C 的测试迁移、旧 helper 保留/退出、完整测试结果和发布记录单独提交、独立审阅。

## 10. 范围与待核实项

- CTA 124 的真实未选分支已定位，实施后须以同一源和实际状态验证证据；不按其 phase ID、变量名或两个特定 CTA 写规则。
- 当前跨 CTA footprint 是否需要实际状态路径、哪些表达式仍不可证明，由同一真实探针核实；不承诺未验证的证明已经完整。
- 更复杂的逐实例 Work 变化、多波非均匀调度、动态起点、动态缓存和精确寄存器不在本轮。
- 完整执行轨迹压缩、跨 CTA 的可证明等价分组和更深 JSON 对抗防护可记录为 open question，后续按实际问题增量完善。

本轮完成标准是正式 source 路径正确接入，证据与真实实例一致，原四例不回退；不是新增大量互相重复的验证门槛。

## 11. B1 实施记录

独立 reviewer 已对 §3 的最小合同给出 B1 DESIGN PASS。批准范围只包括同 walk 的 entered/skip、覆盖和 data requirement 接线，不等同批准 B2/B3 的成本复用。

已实现：

- `InactiveRegionVisit` 中央 frozen 数据类型；同步结果可选 `entered_regions` / `inactive_region_visits`，旧固定路径 payload 不新增空字段。
- 同一次 walk 记录上下文分支、零次循环、break 的当前层剩余 siblings 及剩余迭代；不重新解释树或状态。
- 覆盖边界校验 source/sync/projection 身份；entered-but-no-action 在任何静态 inactive fallback 之前拒绝；只接受完整 actor 的明确 skip。
- 新 `contextual_inactive` disposition 供 data requirement 消费，不补出默认工作实例。

本地定向命令：

```text
PYTHONPATH=src;runtime/src
python -m pytest -q tests/test_contextual_phase_coverage.py tests/test_contextual_loop_execution.py tests/test_source_synchronization.py
```

结果：44 passed，6.39 秒；其中新增覆盖测试 10 项，无依赖跳过。

新增测试覆盖未选分支、同 phase 不同迭代、缺动作、缺证据、部分参与线程、错误 CTA/控制范围、stale source/projection、零次、嵌套 break、data disposition、旧 payload 和预算。真实来源与摘要检查是在独立 reviewer 提醒后补齐的最小边界检查，不重放解释器。

主 session 的 183 验证保留冻结高层 TIR SHA 校验，禁编译/设备调用：

| 项目 | CTA 0 | CTA 124 |
| --- | --- | --- |
| 同步 | complete | complete |
| 原始投影实例 / 边 | 2775 / 3406 | 1398 / 1711 |
| coverage 记录 | 213 | 213 |
| 完成覆盖后实例 | 2783 | 1406 |
| data proof | complete | complete |

同步和实际实例数没有改变，CTA 124 的原 missing 错误通过明确未选分支证据关闭。真实材料位于主 session 的 `contextual-b1-real-20260920/summary.json`；此处仅引用其结果，不宣称全 CTA 或正式 latency 已完成。B2/B3 和 C 仍 pending。

## 12. B2/B3 开工补充：先复用已有能力

主 session 的两个代表 CTA 已分别通过只读实验取得官方有限成本与调度结果；两份静态 cost digest 相同。CTA 0 的有限 makespan 为 `8.984180144532118e-05 s`，即约 89.8418 µs，含 1432 个 Timing 实例、213 个源 Work phase。这不是全 kernel latency，也尚未通过正式入口的全 CTA 组合。

现有全 CTA 地址独立性已通过，无须新增实际 footprint 路径。剩余产品接线集中在本篇 §4/§5 的 Work 证明与 singleton partition，以及主 session 设计的“本次分析只绑定一次静态成本、将同份 Timing 交给各 CTA 有限图”和明确的正式入口分流。

成本及正式路由单列为[Stage B2 静态成本单次绑定](contextual-loop-stage-b2-cost-binding-20260920-cn.md)，与本篇共同完成独立设计审阅后实施。实现分工按文件隔离：本篇的 Work/partition 增量拥有 `contracts/source/cta_execution.py`、`model/graph/cta_execution.py`（必要时单独轻量模块）和定向测试；backend 成本、类组合及报告接线由主 session 负责。

一次 CTA 的实验总耗时约 254 秒，必须先区分同步展开、静态成本绑定和有限调度耗时，避免把静态成本重复绑定 132 次。运行内复用只接受同一已证明输入，不是全局缓存；不删除不同 CTA 的实际发生量证据，也不跳过每个完整 CTA 的执行/覆盖证明。

本节及 §4.1–§5.5 的 B2/B3 增量已获独立 DESIGN PASS，并与[单次成本绑定补充方案](contextual-loop-stage-b2-cost-binding-20260920-cn.md)合并实施。B1 已有实现保持不变；13 条旧测试失败仍待 C 独立迁移，不通过修改成功断言推进本阶段。

## 13. B2 Work/partition 实施记录（代表范围）

独立 reviewer 随后对本篇和成本补充篇给出合并 B2/B3 DESIGN PASS；以下是 Work/partition 分工的实施记录，代码审阅正在进行，不代表全 CTA 正式入口已验收。

- 中央 `CTAPhaseWorkProof` 和 partition 的三项可选字段已落地；原 fixed skeleton 路径保持不变。
- `partition_source_cta_execution(..., synchronization_plans=...)` 消费传入的完整 launch 计划，逐 CTA singleton，不重建 sync；拒绝缺 CTA、重复 CTA、过期源、未完成执行及 launch/domain 数量不一致。
- 数量根覆盖 access/domain shape、空间轴、已有 primitive 数量属性；普通矩阵数值与纯地址不作为量值求解对象。中央 `SemanticValueIndex.children()` 维护 definition 引用边界。
- 不变量有结构快路；相关 state/时间/CTA 量在实际 Work action 的 before-state 求值，并与静态输入比较。尚需空间参与域投影才能判定的动态量明确拒绝，不任意选一条 lane。
- 实际 Work action 的参与线程必须与该静态 actor 域一致，跨实例集合变化也拒绝；不把同步事件的参与量当额外 Work。
- 时间轴全集外置，包括零次和完全未进入的内层轴；实际发生量以投影 workload-owner 实例为准。

本地定向命令及结果：

```text
PYTHONPATH=src;runtime/src
python -m pytest -q tests/test_contextual_cta_partition.py tests/test_cta_execution_partition.py
27 passed in 4.03s
```

其中新增 15 项、原 fixed partition 12 项，无依赖跳过。覆盖完整计划复用、定义链、不求矩阵值、移动地址、动态 shape 与最大值不一致、未知空间量、线程集合变化、零次轴、操作前而非最终标量状态等；没有修改旧 persistent 成功断言。

独立代码审阅补齐两项边界：当前 source 的 quantity context 摘要必须与每份同步计划一致；固定非上下文路径继续允许原来的 `None`。Work 证明消费完整 phase coverage 投影，包含补充的 `source_entry_operation`。这种无同步 action 的入口操作仅接受结构静态数量；需要 CTA、时间轴或标量状态的数量明确拒绝，不构造新的入口状态解释器。新增摘要缺失/篡改、固定兼容、常量入口成功及动态入口拒绝的回归。这两项为本地后验修订，未在完整 132 CTA 运行期间改写远端冻结代码；真实入口证明由主 session 复用既有计划后验验证。

183 代表验证在单独 `contextual-b2-checkout` 运行，保持 `CUDA_VISIBLE_DEVICES=`、禁 compile/lower/device init，并对 fresh `get_tir` 校验冻结 SHA：

```text
d636eb7b89fc69285fc8f0e4589133e71d4f5d0ee6d2ef5a47d0502fd397721d
```

- `contextual-b2-work-preflight-01/summary.json`：preflight 空错误，含源准备约 32.67 秒。
- `contextual-b2-work-cta0-124/summary.json`：CTA 0/124 同步动作 2129/1074，两个真实计划的单次 Work/参与域证明通过，明确 `all_ctas=false`，共约 48.28 秒。它没有将两个计划作为完整 launch partition 放行。
- `contextual-b2-work-preflight-02/summary.json`：补齐 LogicalDomain shape 检查后的最终 preflight 空错误，含源准备约 32.67 秒。

证据目录共同根为 `/home/ang.gao/tilesight-preview-20260920-r29R3c/`。代表探针不绑定成本、不产生 kernel latency。完整 132 CTA 只由主 session 的正式入口批次运行一次，避免另跑一轮等价枚举。B3 的正式结果及 C 的旧测试迁移另行记录。

最终复核：[B1 实施记录](../validation/contextual-loop-stage-b1-20260920-cn.md)记录远端 85 passed、四个正式示例数值不变及独立 CODE PASS。B2 的只读探针已经确认：现有静态跨 CTA 地址证明在完整 132 CTA 域上通过，当前输入无需增加 footprint 实现；两个代表 CTA 的官方有限候选分别为 89.8418/45.0942 µs，非完整 kernel 结果。耗时主要在重复静态成本绑定，后续设计应在明确 Work 不变、全 grid 官方输入相同的前提下复用本次分析的静态成本对象，不新建历史缓存、不按总次数合并执行。

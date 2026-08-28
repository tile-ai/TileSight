# vNext Phase 3 实施报告：ScheduleResolver

状态：`complete / independent-review-10-pass`

## 1. 交付范围

Phase 3 已把 Phase 1 的 semantic facts 与 Phase 2 的 physical facts 解析为可审计的
`ResolvedScheduleGraph`，并提供只读 `PhaseFactView` / `PhaseFactIndex`。本阶段不做
kernel family 分类、不计算 phase cost、不调用 TileSight，也不声称得到 runtime realized
order。

主链路为：

```text
SemanticProgramTree
+ CandidateScheduleAction / DerivedEvidence
+ PhysicalExecutionOverlay | None
+ CompiledScheduleConstraints | None
  -> ScheduleResolver
  -> ResolvedScheduleGraph
  -> PhaseFactIndex / PhaseFactView
```

## 2. 实现结果

### 2.1 schema 与序列化

- serialized schema 由 `1.26` 升级到 `1.34`；
- `1.27` 收紧 split phase、persistent periodic annotation 与 compiled witness 的关系；
- `1.28` 增加 typed unresolved carry/compiled-constraint IDs；
- `1.29` 增加 typed dependency 的 phase-internal/unresolved 守恒字段；
- `1.30` 增加 unresolved graph hint/state evidence 字段，并冻结 dependency、pipeline
  buffer、actor、hint、derived state 与 semantic execution-region tree 的共享投影契约；
- `1.31` 冻结 execution-region phase/physical ownership、actor role、authoritative periodic
  annotation 与 semantic-carry state/carry 的共享投影语义；
- `1.32` 增加 unresolved periodic loop 守恒字段，并把 phase semantic origin 回绑到
  candidate actions；
- `1.33` 进一步把 candidate action origin 回绑到 operation/access/control 的真实 owner，
  并冻结 loop kind、owning region kind、pipeline stages 与正迭代 periodic domain 的一致性；
- `1.34` 冻结 literal expression 的唯一表示，并要求静态整数 loop count 使用 `trip_count`，
  防止把零迭代 periodic domain 伪装成 dynamic expression；
- 所有 Phase 0 serialized fixtures 已重新生成，并保留前一 schema 的 strict rejection fixture；
- strict encode/decode round-trip 保持 `facts_digest` 不变。

### 2.2 binding 与 phase

- 一个 positive candidate 只有在自身完整证明 1:1、1:N 或 N:1 关系时，才能成为
  exact、split 或 fused binding；
- 多个独立 exact candidate 不能通过连通分量或 endpoint union 凭空组成 fusion；
- accepted binding 必须引用至少一个完整 joint witness；其余 evidence 只能是同关系或
  被该 witness 覆盖的冗余子证据；
- candidate 必须恰好进入一个 accepted binding 的 evidence，或进入显式 unresolved；
- 两个 maximal joint witness 冲突时，其自身及被其吸收的所有 subset candidate 一并
  unresolved，不会丢失；
- split action 形成多个 physical endpoint 不相交的 phase；fused action 形成一个 phase；
- 未绑定 semantic action 与未绑定 physical schedulable group 均保留为独立 phase。

### 2.3 actor

- compiled action-to-thread-group assignment 是最强的 exact actor 证据；
- explicit candidate actor 次之；普通 inherited actor 使用 semantic ancestor partial order；
- 只有唯一最具体 descendant 能覆盖其所有 container actor 时才选择它；
- 两个互不为祖先的 leaf actor，无论深度是否相同，都返回 generic actor、partial coverage
  与 `VNEXT_PHASE_ACTOR_AMBIGUOUS`。
- actor 选择由 schema-independent `actor_projector.py` 定义；resolver 与 validator
  消费同一投影。唯一 concrete actor 不能在结果中被 generic actor 静默替换。

### 2.4 dependency、state 与 pipeline

- typed dependency 与 derived dependency 保留其声明方向和 iteration distance；
- access-derived dependency 以每个 access 的 owning operation region 为顺序事实，不使用
  candidate tuple 顺序，也不使用 multi-region action 的最早 region 代表整个 action；
- [`semantic_order.py`](../../src/tilesight_for_tilelang/semantic_order.py) 集中实现 ancestor、
  presentation preorder 与可证明 execution order；resolver 和 schema validator 共用这一事实；
- dataflow 仅连接最近 writer frontier 与上一次 write 后仍 live 的 readers，避免产生传递
  冗余边；
- 无法从 sequential LCA child order 证明的 same-buffer hazard 不猜方向，合并报告为
  `VNEXT_ACCESS_ORDER_UNRESOLVED`；
- schema validator 会拒绝方向与 owning-region partial order 不一致的手工伪造 dependency；
- multi-source/multi-target semantic carry 展开为完整 endpoint Cartesian edges；任何声明端点
  找不到合法 phase owner 时，整个 carry 显式 unresolved；
- shared/tensor-memory producer-consumer 关系由已验证 RAW dependency 投影为 pipeline buffer。
- typed/derived dependency 按 `resolved external / consumed internal / unresolved` 三分守恒；
  非 `exact` 的 derived dependency 只能进入 unresolved，不能作为精确 DAG 边；
- dependency 与 pipeline buffer 的 validator 使用计数多重集比较共享 projector 结果，既拒绝
  删除，也拒绝通过新 ID 重复添加同一关系；
- exact `StateDerivationEvidence` 由 `state_projector.py` 映射到唯一 region、phase 与 access
  集合；symbolic/unknown 或端点不完整的 evidence 显式 unresolved。

### 2.5 compiled constraints 与 fact query

- fixed constraint 只有在每个 input 唯一映射到一个 phase 时才生成 preserved witness；
- best-effort split input 可映射到 phase set，但不伪造 dependency；
- witness 与 unresolved constraint 不允许重叠；
- resource-order 与 periodic hints 由共享 `hint_projector.py` 守恒；可应用的 hint 不允许静默删除；
- resolved execution-region tree 对 semantic region tree 做 1:1 topology-preserving 投影；只有
  有物理来源的 `physical_only` region 可以额外挂到 root 下；
- `PhaseFactView` 与 `PhaseFactIndex` 使用同一 canonical semantic closure；load expression、
  access leaf、enclosing control、dependency token expression 与 physical facts 均从同一 bundle
  引用，不复制或重新解析事实。

## 3. 独立审计驱动的系统修正

多轮独立审计发现并推动了以下通用修正，而非 case-specific hotfix：

1. 把 binding 从“连通分量推断”改为“完整 joint witness + candidate conservation”；
2. 把 actor 从“深度评分”改为 ancestor partial order；
3. 把 dependency 从“action 最小 preorder”改为 access owning-region proof；
4. 把 resolver 使用的结构证明提升为 schema validator 的后置条件；
5. 把 carry 与 phase fact closure 从计数检查提升为 endpoint/ownership 守恒。
6. 把单边 access order 提升为 phase-level DAG 后置条件；phase 压缩形成的 access-only
   零距离环显式 unresolved；
7. 把 conditional-branch exclusion 从 whole action 下沉到 access owning region；
8. 为 phase actor 增加全 semantic-origin / 全 explicit-assignment ownership 后置条件；
9. 将 typed dependency 纳入 `resolved external / consumed internal / unresolved`
   三分守恒；split endpoint 可展开为多条外部边，fusion 内部关系不会制造 self-edge；
10. 将 dependency projection 提升为 schema-independent pure component，resolver 与
    validator 单向消费同一个 projector，避免运行时循环依赖和两套 frontier 规则；
11. 对 phase compression 后的零距离环执行 fixed-point 处理：typed evidence 原子地转为
    unresolved，剩余 inferred cycle 显式诊断，绝不静默删除 typed fact；
12. validator 重建最小必需 dependency，拒绝删除已证明 RAW/control/typed edge，并禁止
    unresolved dependency projection 伪装为 complete；
13. pipeline buffer 与 dependency 一样由共享 pure projector 生成，schema 会拒绝删除由
    shared/tensor-memory RAW 唯一证明的 pipeline buffer；
14. conditional control 的 owning region 必须是 `branch`，且互斥判断贯穿 pairwise hazard
    与 writer/reader frontier。
15. 非 `exact` dependency evidence 不再作为精确 proof，而是进入 typed unresolved；
16. dependency/pipeline buffer 的后置条件由集合存在性提升为多重集完全相等，拒绝重复边和
    重复 buffer；
17. actor assignment 提升为共享 pure projector，拒绝把唯一 concrete actor 替换成 generic；
18. accepted graph hint 提升为 consumed/unresolved 守恒，拒绝删除 resource order；
19. execution-region tree 必须逐节点保留 semantic kind、parent 和 ordered children；
20. `StateDerivationEvidence` 增加正式 resolver/projector 路径，并验证 canonical endpoints。
21. phase 到 execution region 的 owner 以及 region 的 physical-group union 改由共享
    `region_projector.py` 生成，validator 拒绝移动 phase、清空或跨 region 注入 physical group；
22. actor projector 同时输出 canonical role，拒绝在 binding 不变时篡改 producer/consumer；
23. semantic pipelined/persistent loop 与 periodic hint 统一进入 `periodic_projector.py`，
    annotation、anchor、selection evidence 和 region backlink 执行精确守恒；
24. semantic carry 的 state 与 Cartesian carry edges 进入共享 `state_projector.py`，并以
    多重集完全相等拒绝重复 state/carry。
25. 新增 input-anchored `phase_projector.py`；phase semantic origins 必须等于其 candidate
    actions 的权威 region 投影，不能通过同步修改 phase 与 execution region 伪造自洽结果；
26. complete semantic tree 中每个 typed loop region 必须恰好拥有一个 `SemanticLoopFact`，
    partial tree 也禁止同 region 多重 loop ownership；
27. periodic projector 现在同时输出 annotations 与 unresolved loop IDs；缺 stages、anchor 或
    evidence 时生成 schedule-partial graph 和显式 diagnostic，而不是 resolver 自我验证失败。
28. candidate action 的 canonical semantic origin 改由 operation/access/control owner 投影；
    `semantic_region_ids` 只是必须完全一致的声明，只有 native/opaque region-only action 例外；
29. `finite/pipelined/persistent` loop 分别绑定 `loop/pipelined_loop/persistent_loop` region，
    非流水 loop 不得静默携带 pipeline stages；
30. 常量零迭代 finite loop 仍合法，但零迭代 pipelined loop 在 semantic schema 边界直接拒绝，
    不再延迟到 periodic resolver 中抛出异常。
31. `ValueExpressionFact` 强制 `expression_class == "literal"` 与 `literal is not None` 双向等价；
    loop count expression 若是静态整数 literal，必须规范化到 `trip_count`，不能用 reference/compute
    标签或 expression indirection 绕过 periodic domain 契约。

对应永久反例 gate 包括：伪造 fused binding、冲突 split/fused 对 subset candidate 的遗漏、
不同深度 incomparable actors、multi-region action 的错误 RAW 方向，以及手工伪造的反向
dependency。

## 4. H200 fresh-compile gate

环境：183 服务器锁频 H200，GPU 7；TileLang v0.1.12；所有 case 均重新编译，
`cache_hit=false`，并通过 schema 1.34 strict round-trip。

| case | phases | dependencies | states | carries | pipeline buffers | regions | periodic | accepted bindings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GEMM | 20 | 6 | 0 | 0 | 3 | 31 | 1 | 2 |
| Sum | 12 | 4 | 0 | 0 | 1 | 23 | 0 | 1 |
| tiled Sum | 14 | 7 | 0 | 0 | 1 | 28 | 0 | 1 |
| FFT C2C | 227 | 93 | 4 | 6 | 2 | 314 | 0 | 0 |
| persistent Attention | 234 | 239 | 8 | 8 | 2 | 354 | 3 | 3 |

证据目录：

- 全部五类最终 gate：`/home/ang.gao/workspace/vnext-phase3-final-<case>-r22/`

persistent Attention 的 3 个 periodic loop 当前均缺少完整 stage/anchor 证明，因此在 graph 中
保留 3 个 `unresolved_periodic_loop_ids` 并维持 partial；其 annotation 没有被删除或猜全。

Attention 相比旧 action-rank 算法的 210 条 dependency 增加到 239 条：RAW 保持 121 条；
新增 16 条 WAW 与 13 条 WAR。旧算法把 multi-region action 的后段 write 提前到 action 的
最早 region，过早清空 writer/reader frontier，因而漏边。新结果同时保留 56 组无法由
semantic tree 定序的 hazard，并合并为一条 typed unresolved diagnostic；它们没有被伪造为
已知 dependency。

## 5. 测试结果

- Phase 3 focused：`30 passed`；
- Phase 0 contract + semantic-order + Phase 3：`121 passed`；
- 远端完整回归：`311 passed, 8 skipped, 57 subtests passed`（共收集 319 tests）；
- Phase 3 相关源码、测试与 gate：Ruff 通过；
- 五个 H200 gate：fresh compile、strict round-trip 与结构后置条件全部通过。
- 独立 Review 10：`PASS`，未发现剩余 blocker；persistent Attention 的 3 个 unresolved
  periodic loops 被确认是证据不足时的正确 partial 降级。

全量仓库 lint 仍包含 Phase 3 之外的历史问题，本阶段没有批量格式化或修改无关文件。

## 6. 尚未进入 Phase 3 的工作

- phase cost、resource service time 与 TileSight scheduling backend；
- CTA 之上的 cache/traffic model；
- 六类性能问题的 diagnosis/report；
- runtime NCU/CUPTI kernel latency 采集与按模型 phase 比例折算；
- realized runtime trace。

这些工作应消费本阶段冻结的 graph 与 phase fact query，不应回到 TIR/CUDA 重复建立第二套
phase 边界。

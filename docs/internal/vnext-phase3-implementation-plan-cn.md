# vNext Phase 3 实施计划：ScheduleResolver

状态：`complete / independent-review-10-pass`

## 1. 本阶段只解决什么

Phase 3 把已有事实解析成可审计的执行拓扑：

```text
SemanticProgramTree
+ CandidateScheduleAction
+ DerivedEvidence
+ PhysicalExecutionOverlay | None
+ CompiledScheduleConstraints | None
  -> ScheduleResolver
  -> ResolvedScheduleGraph
```

本阶段不识别 GEMM/Attention family，不计算 cost，不调用 TileSight，不产生
runtime realized order，也不允许 calibration 改写 phase 边界。

Phase 3 还必须冻结后续 cost、memory 和 pipeline analyzer 共同使用的只读查询边界：

```text
ResolvedPhase + immutable bundle
  -> PhaseFactView
  -> semantic actions/operations/accesses/buffers/controls
  -> physical groups/transports/allocations
  -> enclosing regions/loops/execution context/unresolved facts
```

同时形成可重建的 `PhaseFactIndex`，支持 phase 到 facts 以及 semantic/physical fact 到 phase 的
双向查询。View/index 只能引用同一 bundle 中的权威 facts，不重新解析 TIR/CUDA，也不复制形成第二份事实源。

NCU/CUPTI 采集与 runtime 计时由独立项目负责。Phase 3 不实现 phase–SASS/source 关联；后续只通过
`KernelLatencyObservation` 的 kernel 级 device duration 做比例校准。

## 2. Phase 3 实施前的 schema 审计结论

当前 schema 1.26 有三个只有真正实现 resolver 才会暴露的矛盾：

1. 文档要求一个 semantic action 可以被 lowering split 成多个 phase，但 1.26 的守恒检查禁止
   action 和 split binding 出现在多个 phase；
2. persistent loop 可以没有静态 iterations，但 `PeriodicRegionAnnotation` 强制要求静态整数或
   expression；
3. `best_effort` compiled constraint 可以只包含 physical-only groups，但 witness 强制要求
   dependency/binding support，导致合法的 direct physical phase mapping 无法表达。

因此 Phase 3 先将 schema 升到 1.27，不新增任意字典字段，而是收紧上述三个关系的可验证语义；
实现审计随后以 typed unresolved carry/compiled-constraint IDs 将 schema 升到 1.28，
再以 typed dependency 的 phase-internal/unresolved 守恒将 schema 升到 1.29，并以共享
dependency/pipeline/actor/hint/state projector 与完整 region-tree 后置条件升到 1.30：

- split action/binding 可被多个 phase 共享，但每个 phase 必须拥有不相交的 physical endpoint，且
  endpoint 并集必须恰好等于 binding 的 physical side；
- exact/fused binding 仍只允许一个 phase/actor owner；
- persistent periodic annotation 的 iteration 数可为 unknown，但必须由引用的 persistent semantic
  loop 及其 work-assignment/exit facts 证明；
- compiled witness 可由 direct physical input-to-phase ownership 证明；引用 semantic action 时仍必须有
  binding/dependency support。
- resolver 与 validator 必须消费相同的 schema-independent projector；对可投影事实执行多重集
  完全相等验证，拒绝静默删除、替换或重复添加；
- semantic-backed execution region 必须与 semantic region 1:1 保持 kind、parent 和 ordered
  children，physical-only region 只能作为有物理事实来源的显式扩展。
- schema 1.31 进一步把 phase/physical region ownership、actor role、authoritative periodic
  annotation 和 semantic-carry state/carry 纳入 resolver/validator 共用 projector；
- schema 1.32 把 phase semantic origin 回绑 candidate actions，约束 semantic-loop region
  唯一 ownership，并为不完整 periodic facts 提供 typed unresolved/partial 路径；
- schema 1.33 把 candidate action 的 region 声明继续回绑 operation/access/control owner，
  并冻结 loop kind、owning region kind、pipeline stages 与 periodic trip count 的一致性；
- schema 1.34 冻结 literal expression 的 canonical 表示，并拒绝用 literal-backed expression
  绕过静态 trip count 与正迭代 periodic domain 契约；

## 3. Resolver 边界

### 3.1 可以做

- 1:1 保留完整 semantic region tree，并在 root 下添加有来源的 physical-only region；
- 只接受自身完整证明关系的 positive candidate binding；exact/split/fused 必须具有单一 joint
  witness，禁止从多个独立 exact candidate 的连通分量或 endpoint union 猜测 fusion；
- 从 accepted action binding 形成 exact/split/fused phase，未绑定 action 形成 semantic-only phase；
- 把未绑定的 physical instruction/control/unknown group 保留为 physical-only phase；
- 从 semantic access conflict、typed dependency/carry 和 paired physical control 形成 dependency；
  access 方向只由 owning semantic region 的可证明偏序确定，presentation preorder 不作为执行证据；
- 从 semantic carry 形成 state/carry，从可证的 shared-buffer producer/consumer 形成 pipeline buffer；
- 保存 fixed/best-effort compiled constraint witness，但不冒充 runtime realized order；
- 在 physical overlay 缺失时生成 semantic-complete / schedule-partial graph。

### 3.2 不可以做

- 不从 op family 名、变量名或 TileSight oracle 反推 topology；
- 不把 lexical sibling order 自动写成 hardware resource order；
- 不把 best-effort 候选集写成 fixed order；
- 不从 `__launch_bounds__` 或平均寄存器数反推 occupancy/actor assignment；
- 证据不足时不为了让 backend 能跑而删除 action/group/region。

## 4. 实施顺序

1. 修正 1.27 schema 的 split/persistent/witness 关系，增加 failure-first contract tests；
2. 实现 `schedule_resolver.py` 的纯函数 resolver 和稳定 ID/provenance；
3. 实现 region/phase/actor/binding 解析，再实现 dependency/state/carry/pipeline buffer；
4. 实现 `PhaseFactView`、`PhaseFactIndex` 及正反向 ownership/coverage 后置条件；
5. 实现 compiled constraint witness 与 semantic-only partial path；
6. 增加 strict codec round-trip、幂等性、单次赋值和负例测试；
7. 在 183 H200 从零编译 GEMM/Sum/FFT/persistent Attention 并生成 resolved graph；
8. 运行 Windows/H200 全量回归，然后开启全新独立 review session；FAIL 后修正并用新 session
   复审，直到 PASS。

## 5. Phase 3 gate

- synthetic exact/split/fused 必须分别产生 1/2/1 个 phase，且 action、physical endpoint 和
  accepted candidate 全部守恒；
- tiled Sum 的 `Serial(2)` 保留为 resolved loop；
- FFT 的 semantic action 与所有 physical control/unknown group 全部被 phase 消费，或有显式
  unresolved diagnostic；
- persistent Attention 保留 persistent loop、work assignment/exit control 与两个独立 consumer actor identity；
- GEMM 与 Attention 都输出可审计 DAG，但不调用 family classifier；
- 每个 phase 的 semantic action/access、physical group/transport、region/loop 可以通过统一 view/index
  正反向查询；共享、split、fused 或 unresolved 关系具有 typed evidence，不能用重复列表掩盖冲突；
- `ir_only` 输出 semantic-complete / physical-absent / schedule-partial；
- 整个 bundle 通过 schema 1.34 后置条件、strict JSON round-trip 和重复 resolve 拒绝测试；
- Phase 0/1/2 和 legacy 全量测试不回归。

## 6. 独立审阅必须优先证伪的问题

1. split 是否只改了计数器，却没有真正保留 physical endpoint partition；
2. fusion 是否在没有 candidate/typed grouping evidence 时发生；
3. actor assignment 是否从名称或角色数量猜测；
4. semantic-only path 是否误报 complete physical schedule；
5. persistent annotation 是否丢掉 work assignment/exit facts；
6. best-effort/fixed/realized 是否仍然严格分层；
7. unknown physical group 是否从 graph 中静默消失；
8. H200 gate 是否真正 fresh compile，而不是读缓存或预制 JSON。

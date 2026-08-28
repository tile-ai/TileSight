# vNext Phase 0 实施与 Gate 报告

日期：2026-08-27  
状态：`complete / twenty-first-independent-review-passed`

## 1. 本阶段目标

Phase 0 只冻结 Phase 1–3 共同使用的事实、physical overlay、resolved graph、迁移和校准兼容契约；不接管
公共 profiling 路径，也不实现第二条 adapter pipeline。

## 2. 最终交付

1. `vnext_schema.py` 冻结 schema `1.16`：
   - `KernelPlan` 是 observed semantic facts 的唯一 owner；`SemanticProgramTree` 是派生的非 owning view；
   - buffer/launch/expression/access/domain/layout/typed primitive payload/annotation/operation/control/region/loop/state-carry/explicit-dependency；
   - `DerivedEvidenceRecord`、`CandidateScheduleAction`、accepted/rejected graph hints；
   - 完整 physical evidence contract：compiled kernel、launch、instruction/control/thread/unknown group、lane、
     transport、reduction、memory allocation、register policy、occupancy 和 binding candidate；
   - `CompiledScheduleConstraints` 与 `RealizedExecutionTrace` 分离；
   - resolved root topology、actor/phase/dependency/state/carry/pipeline-buffer/resource-order、accepted binding 与
     periodic annotation；
   - 最终容器命名为 `AnalysisPlanBundle`，nested facts immutable，含 diagnostics-independent `facts_digest`；
   - 严格 tagged `vnext_codec`，反序列化时校验类型/字段/digest 并默认运行公共 postconditions。
2. 四项强制后置条件及公共拒绝入口 `require_valid_vnext_bundle`。
3. calibration compatibility projector：schema family/major、discriminating features、结构化 assumption、
   evidence-derived confidence、expiry 和 exact/capacity/rejected 三态。
4. order-policy 全 repo inventory：lowering/codegen 只能形成 compiled fixed/best-effort；只有 runtime trace 可以
   形成 realized。
5. 固定真实 GEMM TIR/census/current-plan、elementwise/reduction、persistent attention，以及 vNext 正负
   序列化 fixture 的 SHA-256；提供可复现 capture/generator。
6. 明确唯一迁移路径：Phase 1 替换现有 semantic producer，旧对象只作 read-only regression/compatibility
   输入，不能长期双轨解码。

## 3. 第一次独立 review 与修复

第一次独立 session 给出 `FAIL`。其问题均已转成实现或 regression test：

| 审计问题 | 修复 |
|---|---|
| semantic operation / unknown physical group 可被静默丢弃 | completeness 从 semantic facts 起算；所有 action/group 必须 consumed 或显式 unresolved/unknown |
| schema 缺 buffer/launch/loop/carry/dependency/root/hint/periodic/digest | 全部进入冻结 schema，并补 physical/resolved 完整字段 |
| Literal 可在运行时绕过；compiled/realized provenance 未验证 | dataclass runtime postcondition + 全局 reference/provenance validator |
| branch/break 只有非空检查 | predicate type、target、parent-child structure、distinct branch、loop target 全验证 |
| census/fact conservation 单向 | duplicate、集合相等、fact↔disposition 双向 ownership、state/type/schema/source 全验证 |
| projector assumption 未执行且 confidence 由调用方填写 | assumption 实际执行；confidence 从声明的 evidence inputs 计算 |
| 全局引用验证不足 | semantic、intermediate、physical、resolved、compiled、trace reference 全覆盖 |
| 新类型可能形成第二条 pipeline | `KernelPlan`/`AnalysisPlanBundle` 采用最终名称，迁移文档声明替换而非并行 |
| fixture 不含真实 GEMM TIR/census/plan 和序列化负例 | 新增真实 capture 与正负 JSON fixture |

对照 v0.3 设计又主动修正了 physical binding 的因果边界：overlay 只保存 binding candidates；resolver 接受后的
binding 进入 resolved graph，并必须引用输入 evidence。

## 4. 第二次独立 review 与修复

第二个全新独立 session 再次给出 `FAIL`。新增阻断项也已逐项闭环：

| 审计问题 | 修复 |
|---|---|
| opaque executable、重复 candidate、thread group 可漏记 | disposition 驱动 opaque conservation；semantic fact 单 action owner；thread group 必须 actor binding 或 unresolved |
| accepted binding 可自引用/无 candidate 伪造 | resolved evidence 排除自身；candidate evidence 验证；overlay/accepted kind 分层；candidate 与 accepted binding 双向 conservation |
| compiled constraints 在无 resolved 时跳过，且反向引用 phase | compiled schema 改为 action/semantic dependency/control/physical group/thread assignment 输入；early return 前验证 |
| persistent/periodic/coverage runtime 约束不足 | finite/dynamic count、persistent work assignment/targeted break、periodic loop/positive count/stage/anchor、coverage runtime guards |
| frozen dataclass 内 dict 可变导致 digest 漂移 | 所有 bundle/plan nested collection defensive-copy + immutable freeze；codec 重算 digest |
| semantic schema 仍依赖无类型 attributes | 删除 semantic operation/expression attributes；增加 typed call identity、side effect、BufferLoad access leaf、PrimitiveCallPayload、SemanticAnnotationFact |
| 四项 serialized negative gate 不成立 | strict tagged codec + purity/topology/layer-separation/completeness 四份负例；默认 decode 必须逐份拒绝 |
| projector 未知 assumption kind 走 else | `ProjectionAssumption` 构造期 runtime reject |

本次还为 candidate analyzer 与 schedule resolver 增加明确 producer/resolver identity/version，确保 derived graph 可审计。

## 5. 第三次独立 review 与修复

第三个全新独立 session 仍给出 `FAIL`，并主动构造了现有测试未覆盖的非法 bundle。本轮不放宽 gate，而是继续将
全部反例固化为契约测试：

| 审计问题 | 修复 |
|---|---|
| accepted binding 可复用 candidate ID、自引用或借用无关 candidate | overlay/resolved binding ID 跨层唯一；scope 两侧 typed target；accepted 端点必须等于 cited candidate 合并结果 |
| 同一 candidate 可被多个 accepted binding 重复消费；空 candidate 可伪装 partial | candidate 引用按 occurrence 检查唯一消费；所有 binding 两侧构造期强制非空 |
| producer 写入 error diagnostic 后公共 validator 仍返回 complete | 聚合 semantic/hint/physical/resolved 内嵌 diagnostics；任一 error 强制 failed |
| `FactSource.confidence` 可绕过 Literal | `FactSource` kind/confidence 与 `Diagnostic` severity/category 增加构造期 runtime guard |
| unknown transport/reduction 可声明 physical complete | false-complete physical gate 覆盖 unknown transport 与 reduction topology |
| `BufferLoad` 可无 access leaf；dynamic loop 可用 address expr 并挂到 operation region | load leaf、整数 value count expression、typed loop-region ownership 和 axis 一致性均加入后置条件 |
| periodic 仅靠 resolved region 的自由字符串 `kind="loop"` 即可成立 | complete periodic 强制 semantic loop、stage、region 内 anchor、selection evidence 与整数 iteration expression |

因此第三轮修复后 Phase 0 仍未进入 Phase 1，并继续交给第四个全新 session 审计。

## 6. 第四次独立 review 与修复

第四个全新 session 在 33 个 focused tests 与 155 个全仓 tests 均通过后，仍构造出六类非法 complete bundle，
正式结论为 `FAIL`。本轮按 schema 变更规则升级到 `1.1` 并重生成 fixture：

| 审计问题 | 修复 |
|---|---|
| 无 physical overlay 的 resolved graph 可自称 complete | complete resolution 强制 semantic 与 physical input 均为 complete；semantic-only schedule 只能 partial |
| opaque operation 可藏在 decoded disposition | disposition 与 operation kind 双向检查；任一 opaque operation 禁止 semantic complete |
| unknown/misspelled physical kind 或 transport 可绕过字符串等值检查 | instruction/control/thread、transport/direction、reduction 使用构造期 vocabulary；未知事实进入 unknown group/partial |
| codec 允许把 control dataclass 放入 instruction tuple | KernelPlan、overlay、resolved graph、bundle 等 owning container 验证父字段成员类型 |
| 重复 endpoint 可伪造 split/fused cardinality | binding semantic/physical/evidence IDs 构造期强制唯一 |
| periodic count/stage 可与 semantic loop 矛盾 | annotation 的 count/expression/stage 必须逐个等于 authoritative semantic loop |
| BufferLoad 仍依赖 opcode 后缀 | schema `1.1` 增加 `expression_class`；load class 与 typed access leaf 双向约束 |

Phase 0 继续保持打开，等待第五个全新独立 session 验收。

## 7. 第五次独立 review 与修复

第五个全新 session 在 39 个 focused tests 与 161 个全仓 tests 均通过后仍给出 `FAIL`。本轮将单点 guard
提升为递归类型与 origin 契约：

| 审计问题 | 修复 |
|---|---|
| 空的 complete overlay 可绕过“overlay 不得缺失” | complete physical 强制 compiled kernel、launch、execution group、thread group 均非空 |
| unknown control 与 semantic kind typo 可冒充 decoded | control/region/operation 及其余 scheduling-critical kind 使用运行时 vocabulary；unknown/opaque 禁止 complete |
| 空 action/phase 可注入 topology | CandidateScheduleAction 强制 semantic origin；ResolvedPhase 强制 candidate-action 或 physical-group origin |
| 嵌套 dataclass 类型替换导致 validator/codec 裸抛 | 构造期关键 guard + 公共 boundary 递归执行全部 dataclass field annotation 检查 |
| address-root BufferLoad、自环 expression 可通过 | load 仅允许 value root；access root 类型检查；operand 与 load-index 联合图必须无环 |
| memory/register 字段仍有 typo-as-known | scope/policy/occupancy resource 纳入 versioned physical vocabulary |
| 公共 encoder 可持久化非法 bundle | encode 前强制 `require_valid_vnext_bundle`；负例 generator 仅走私有测试路径 |

本轮还主动关闭 axis/buffer/dependency/completion、resolved actor/region 等影响调度的自由字符串；身份字段继续开放。
Phase 0 保持打开，等待第六个全新独立 session 验收。

## 8. 第六次独立 review 与修复

第六个全新 session 在 46 个 focused tests 与 168 个全仓 tests 均通过后仍给出 `FAIL`。本轮继续按失败优先原则
修复输出闭包、调度词汇和编译来源契约，并将 schema 升级到 `1.2`：

| 审计问题 | 修复 |
|---|---|
| access predicate 的悬空检查因缩进错误落在 expression loop 中 | 检查移回每个 access；expression 环检测不再引用残留 `access`，并覆盖无 access 自环反例 |
| `Any` mapping 可嵌入任意 dataclass，公共 encoder 成功但 decoder 无法重建 | derived/source/diagnostic payload 限定为 JSON-like；公共 encoder 强制 postconditions；任意 graph-hint value 被移除 |
| requested transport、graph hint 与 resource order 仍有自由调度字符串 | 全部改为 versioned typed vocabulary；resource-order 明确 target、resource 与 require/prefer policy |
| compiled constraint 只有 source kind，缺少可重放 artifact provenance | 每个 compiled source 强制 `source_ref` 与 `extractor_version` |

Phase 0 保持打开，等待第七个全新独立 session 验收。

## 9. 第七次独立 review 与修复

第七个全新 session 在 54 个 focused+calibration tests 与 172 个全仓 tests 均通过后仍给出 `FAIL`。本轮没有
把问题下推给 Phase 1–3，而是继续收紧 Phase 0 因果和扩展边界，并将 schema 升级到 `1.3`：

| 审计问题 | 修复 |
|---|---|
| phase 可并列 action/physical 而无 binding 因果 | complete physical phase 强制 action-scope mapping 与全部 physical group binding coverage；正 fixture 加入真实 action binding |
| compiled fixed constraint 可被 resolver 忽略 | constraint 增加 stable ID；resolver 必须产生唯一 typed witness，验证 fixed/selected outcome、phase 投影和 supporting dependency/binding |
| 可注入无证据或非 loop 自环 dependency | dependency 强制 evidence；仅 positive-distance loop-carried 允许 self edge |
| bundle/dataclass 子类可 encode、同版本无法 decode | 公共 root 与 recursive dataclass contract 使用 exact type，不接受未注册 subclass |
| layout 自由字符串可伪装 complete | closed `layout_kind` 与 open versioned `layout_identity` 分离；unknown kind 禁止 complete |
| derived evidence 仍可藏 analyzer 私有 dict | 删除 `kind + value[Any]`，改为 logical-multiplicity/access/contraction/actor/dependency/completion 的 typed payload union |
| calibration schema ID 未绑定权威 feature set | 新增带 identity/version/digest 的 `WorkloadKeySchemaRegistry`，projector spec 必须绑定该 registry digest |
| consumed bookkeeping 可重复 | resolved consumed/unresolved/unknown ID 构造期强制唯一，并增加 bundle 全局 owning-ID collision gate |
| realized trace 可用负数/NaN/无 artifact 来源 | trace 强制 source_ref/extractor_version 与 finite、non-negative、monotonic 时间戳 |

Phase 0 保持打开，等待第十二个全新独立 session 验收。

## 10. 第八次独立 review 与修复

第八个全新 session 在全部既有 gate 通过后仍给出 `FAIL`。本轮继续把反例提升为数据契约，而不是依赖 resolver
实现自觉：

| 审计问题 | 修复 |
|---|---|
| occurrence/disposition/unresolved 序列先转 set，重复被掩盖 | fact occurrence、disposition ownership、candidate refs 与 unresolved bookkeeping 全部在原始序列上检查唯一性 |
| typed derived payload 内部仍可自相矛盾 | concrete multiplicity/product、unknown completion、dependency kind/distance、contraction axis disjointness 等均成为构造期不变量 |
| dependency evidence 只做宽泛 ID membership | 按 explicit/derived/access/control/physical-control proof 类型验证 kind、semantic endpoints、phase ownership、buffer role、pairing 和 distance；loop carry 还需共同 loop context |
| 空 best-effort constraint 可由任意 witness 消费 | 新增非空 `best_effort_input_ids`；selected witness 必须覆盖恰好这些输入投影出的 phase，support 必须与输入相关 |
| semantic-only multi-action grouping 没有 schema 落点 | 新增独立 `PhaseGroupingEvidence`、phase refs 与 consumed/unresolved conservation；每个 grouped action 都必须有相关 support |
| access-only action 可重复借用同一 access | access 与 operation/control 一同进入 candidate action conservation |
| realized trace 可为空 | trace observation 强制非空，增加 partial/complete coverage；complete 必须覆盖所有 resolved phase |

Phase 0 保持打开，等待第十二个全新独立 session 验收。

## 11. Gate 结果

| Gate | 结果 | 证据 |
|---|---|---|
| accepted decisions 与 v0.11 无冲突 | 通过 | schema contract、三层单向依赖、candidate→accepted binding 边界 |
| 每组字段有 producer/consumer/provenance/unknown | 通过 | `vnext-phase0-schema-contract-cn.md` + runtime validators |
| 不依赖 GEMM/Attention family 分类 | 通过 | facts 只描述 primitive/access/control/region/physical evidence |
| semantic/topology/physical/resolution 无静默丢失 | 通过 | 四项 validator + `require_valid_vnext_bundle` |
| calibration 不会静默跨 schema 错配 | 通过 | projector contract tests |
| compiled 与 realized 不混用 | 通过 | runtime provenance test + order-policy inventory |
| 真实与正负 fixture 固定且可复现 | 通过 | manifest digest test + 两个 generator |
| 当前 repo 无回归 | 通过 | Windows 与 183 全套测试 |

## 12. 验证结果

本地 Windows（源码入口）：

```text
PYTHONPATH=<repo>/src
changed-file ruff: all checks passed
Phase 0 contract tests: 70/70 passed
Phase 0 + calibration regression: 75/75 passed
full unittest suite: 193 passed, 4 skipped
compileall: passed
```

183 H200、`tilesight-tl012`：

```text
changed-file ruff: all checks passed
Phase 0 contract tests: 70/70 passed
Phase 0 + calibration regression: 75/75 passed
full unittest suite: 193 passed, 8 skipped
compileall: passed
```

remote skip 是未安装/未配置 TileSight backend 的既有 contract skip；TileLang 可用，真实 GEMM fixture 由该环境的
`kernel.get_tir(...)` 生成。

Windows 中文路径和远端 workspace 都必须显式把 `<repo>/src` 加入 `PYTHONPATH`，因为 CLI contract 会启动新的
Python 子进程。遗漏这一环境前置条件会使子进程找不到源码包；这不是 vNext validator 的通过条件，也不能用
focused tests 掩盖，因此 gate 命令在两端均显式记录该设置。

## 13. 第九次独立 review 与修复

第九个全新 session 给出 `FAIL`，并构造了四个能够通过 schema 1.4 validator/codec 的最小反例。schema 1.5
将这些问题统一收紧为“proof 只能使用实际 typed origin”和“所有身份/reference 必须规范化”：

| 审计问题 | schema 1.5 修复 |
|---|---|
| grouping 可借 derived record 中未被 payload 使用的 padding input 支持第二个 action | 非 unknown derived input 必须与 typed payload refs 精确相等；grouping support 只投影 payload refs |
| 只把 resolved region kind 改为 loop 即可伪造 loop-carried context | loop-like resolved region 必须引用 semantic loop region 或 compiled physical loop-control；dependency 只认可 verified loop context |
| `lanes_per_axis` 可引用不存在 axis，或包含重复/非正映射 | axis 必须闭包到 semantic axes、唯一且规范化；lane count/vector width 必须为正 |
| 空 stable/owning ID 可进入公共 codec | 对完整公开 dataclass graph 递归执行 non-empty、trim-normalized identity gate；semantic/intermediate/physical/resolved 均有负例 |

上述四类均补充 validator、public encoder 和 serialized public decoder 拒绝测试。

## 14. 第十次独立 review 与修复

第十个全新 session 给出 `FAIL`，确认 schema 1.5 修复有效，同时找到六个关系型反例。schema 1.6 的修复为：

| 审计问题 | schema 1.6 修复 |
|---|---|
| access-only proof 可宣称任意 loop distance | access 仅证明 distance-0；loop carry 必须有 typed distance proof |
| physical loop-control 可跨 sibling 借用 | physical loop origin 必须由目标 region 子树 phase 消费 |
| physical control pair 可全部位于 target | proof 强制 source control 位于 source phase，paired endpoint 位于 target phase |
| grouping 仅靠共同 ancestor/origin 交集 | 按 rationale 校验定向 dependency、owned loop/axis 或 group-wide physical binding；拒绝 root-only phantom action |
| state/carry/pipeline buffer 可作为 ghost 注入 | 构造期非空约束，加 phase/fact ownership、carry distance/loop proof、producer-write/consumer-read proof |
| frozen calibration entry 内部 dict 可变 | nested JSON deep-freeze；register 从源文件重验 manifest/payload 并保存 immutable snapshot |

Phase 0 保持打开，等待第十二个全新独立 session 验收。

## 15. 第十一次独立 review 与修复

第十一个 session 给出 `FAIL`，确认第十轮的局部修复生效，同时发现 union/existential validator 仍未表达全称关系：

| 审计问题 | schema 1.7 修复 |
|---|---|
| shared iteration 可用不同 axis 的合集逐 action 命中 | 要求 cited support 与所有 action iteration facts 的共同交集非空 |
| 多个一对一 binding 可拼成 physical fusion | 至少一个 candidate 自身覆盖整组 action 且只有一个共同 physical endpoint |
| sequence 可由互不连通的 pair 拼接 | dependency proof graph 必须连通全部 grouped actions |
| state semantic fact 自证、phase 跨 sibling region | 新增 typed `StateDerivationEvidence`；state phases 必须属于 region subtree |
| semantic carry 可借 sibling loop origin | carry proof 的 semantic loop region 必须对应 endpoints enclosing verified loop，state access 位于该 semantic loop subtree |
| pipeline union 掩盖 ghost phase | 对每个 producer/consumer phase×buffer 独立验证 write/read |
| manifest subclass 伪造 equality/entries | register exact-type guard；authoritative reload 是 snapshot 唯一来源，不使用 caller equality/entries |
| codec 可输出 NaN/Infinity | models JSON-like guard 与 codec encode/decode 都拒绝 non-finite float |

Phase 0 保持打开，等待第十二个全新独立 session 验收。

## 16. 第十二次独立 review 与修复

第十二个全新 session 给出 `FAIL`。它确认 schema 1.7 的交集、state region、pipeline 全称量词和 registry snapshot
修复有效，同时找到五个仍可绕过公共边界的反例。schema 1.8 的修复为：

| 审计问题 | schema 1.8 修复 |
|---|---|
| carry 可借用同 distance/endpoints 的普通 dependency | carry 只接受 typed `SemanticStateCarryFact`，并要求 endpoints 属于引用 state phases |
| match 可直接消费未注册或同 ID 伪造 manifest | `match`/`match_workload` 只从 registry-owned immutable snapshot 读取；未注册 pack 返回 missing |
| stage/report/literal/serializer 仍允许 NaN/Infinity | constructor、递归 report validator 与 `json.dumps(allow_nan=False)` 共同封闭所有公共 JSON 出口 |
| grouping 把有向 relation 降成弱连通 | explicit sequence 按 action 顺序验证前向可达；producer-consumer 要求唯一 root 有向覆盖全组 |
| `unknown` physical binding 可证明 fusion 并被 accepted | fusion 和 accepted resolution 只接受正置信度 `candidate`，unknown 保持 unresolved |

上述五项均有 regression negative；serialized fixture 升级到 schema 1.8 并重新固定摘要。

当前双端 gate：

```text
PYTHONPATH=<repo>/src
Phase 0 contract tests: 71/71 passed
Phase 0 + calibration regression: 76/76 passed
Phase 0 + calibration + error-boundary focused tests: 92/92 passed
full unittest suite: 195 passed, 4 skipped
compileall: passed
```

183 H200、`tilesight-tl012`：

```text
PYTHONPATH=<repo>/src
Phase 0 + calibration + error-boundary focused tests: 92/92 passed
full unittest suite: 195 passed, 8 skipped
changed-file ruff: all checks passed
compileall: passed
```

## 17. 第十三次独立 review 与修复

第十三个全新 session 给出 `FAIL`。它独立确认 registry-owned match、directed grouping 与 unknown candidate 防护生效，
同时构造出三个新的公共 boundary 反例，并发现一处旧文档表述和一项 ruff gate 不一致。schema 1.9 的修复为：

| 审计问题 | schema 1.9 修复 |
|---|---|
| 零置信度 accepted/fused binding 仍可建立 fusion | accepted exact/split/fused 强制 `confidence > 0`；multi-action fused predicate 同样显式要求正置信度 |
| typed carry 只验证 source/target phase 并集 | 逐 endpoint 验证同 buffer 的 source write/target read，并验证可选 source/target control ownership |
| report validator 漏过 set/object/non-string key，StageResult coverage 构造期未检查 | 改为完整 strict-JSON 递归；StageResult coverage/artifact hashes 复用构造期 JSON guard |
| architecture 仍写普通 loop-carried dependency 可证明 carry | 删除旧分支，与 schema contract 和实现统一 |
| changed-file ruff 记录与复现不一致 | 消除 import/SIM102/B023；后续 gate 固定列出完整检查文件 |

serialized fixture 随 schema 升级到 1.9 并重新固定摘要。第十三次审计的完整结论是 Phase 0 继续阻断，不能进入
Phase 1。

schema 1.9 双端 gate：

```text
Windows: focused 92/92; full 195 passed, 4 skipped; compileall passed
183 H200: focused 92/92; full 195 passed, 8 skipped; compileall passed
183 ruff（明确列出 6 个核心模块 + 3 个 focused test 文件）: all checks passed
fixture manifest: schema 1.9，全部 SHA-256 匹配
```

## 18. 第十四次独立 review 与修复

第十四个全新 session 给出 `FAIL`。它确认 schema 1.9 的 binding、carry、registry、grouping 与 fixture 均已闭环，
但发现公共 report strict-JSON 在转换顺序与 mutation 防护上仍可绕过，并用 ruff 0.16.3 复现旧 gate 未发现的格式问题。
schema 1.10 的修复为：

| 审计问题 | schema 1.10 修复 |
|---|---|
| `require_valid_report` 先 `to_jsonable`，会把 set/object/non-string key 洗白 | 在转换前递归验证原始 dataclass/mapping/sequence graph；拒绝非 JSON leaf、非字符串 key、cycle 和 non-finite float |
| StageResult coverage/artifact hashes 可在构造后注入非法对象 | 构造期 strict validation 后 defensive-copy/deep-freeze |
| AdapterProfileReport lowering summary 可借外部 dict mutation 漂移 | 构造期 strict validation 后 defensive-copy/deep-freeze；原始 report graph gate 兜住其余 nested report mappings |
| ruff 0.16.3 报 I001/SIM102 | 使用该确切版本复现并自动整理 imports，重写 nested condition；固定完整文件清单 |

第十四次审计还独立构造了合法 cross-phase carry，并验证 reversed phase、异 buffer、self-phase read-only/write-only、
错误 control ownership 均被拒绝；这些不是遗留 blocker。

schema 1.10 双端 gate：

```text
Windows: focused 92/92; full 195 passed, 4 skipped; compileall passed
Windows ruff 0.16.3（6 个核心模块 + 3 个 focused tests）: all checks passed
183 H200: focused 92/92; full 195 passed, 8 skipped; compileall passed
183 ruff 0.14.13（同一文件清单）: all checks passed
fixture manifest: schema 1.10，全部 SHA-256 匹配
```

## 19. 第十五次独立 review 与修复

第十五个全新 session 给出 `FAIL`。它确认普通非法 JSON、StageResult/lowering summary freeze 以及全部 vNext 因果边界
生效，但发现合法 JSON 的外部 alias mutation、行为不一致的 Mapping subclass 和 artifact hash 类型仍可绕过。
schema 1.11 的系统修复为：

| 审计问题 | schema 1.11 修复 |
|---|---|
| ProfileOutcome、CompilationArtifact、AnalysisProvenance、Diagnostic 等 mapping 可由外部 alias 漂移 | 所有 public-report 可达 mapping dataclass 在自身构造期 strict validate、defensive-copy、recursive freeze；sequence 同步 tuple-normalize |
| raw validation 与通用 `to_jsonable` 二次遍历可被 `SplitDict` 洗白 | strict report 路径改为单次 canonical walk；只接受 plain dict、adapter-owned mapping proxy 和 plain list/tuple，不调用宽松 converter |
| StageResult artifact hashes 只满足 generic JSON | 构造期与 serialized payload 都要求 `str -> str`；AnalysisProvenance 要求 `stage -> artifact -> str` |
| immutable mapping 使 compiler cache 的 `asdict` 不兼容 | cache metadata 改用 mapping-aware adapter serializer；保留编译 cache 全套 regression |
| outcome coverage 原先直接嵌入 dataclass | producer 在 ProfileOutcome 构造前显式转为 JSON-shaped snapshot |

第十五次审计已确认 binding/carry/grouping/registry、71 项 vNext contract、fixture digest 与 ruff 0.16.3 均无新问题；
本轮只修 public report artifact contract。

schema 1.11 双端 gate：

```text
Windows: focused 92/92; full 195 passed, 4 skipped; compileall passed
Windows ruff 0.16.3（9 个 Phase 0 核心文件）: all checks passed
Windows compiler/outcome compatibility lint（忽略既有 BLE001/S110）: all remaining checks passed
183 H200: focused 92/92; full 195 passed, 8 skipped; compileall passed
183 ruff 0.14.13（同一 9 文件清单）: all checks passed
fixture manifest: schema 1.11，全部 SHA-256 匹配
```

## 20. 第十六次独立 review 与修复

第十六个全新 failure-first session 给出 `FAIL`。它确认全部 vNext 因果后置条件、calibration registry、artifact fixture
和 schema 1.11 的主要报告修复有效，但系统性枚举了 57 个公共 report 可达 dataclass 及其 collection 字段后，发现
sequence 冻结仍只覆盖人工挑选字段；同时证明内建 `MappingProxyType` 可以包装行为不一致的 dict subclass，因而不能作为
adapter-owned trust boundary。schema 1.12 的修复为：

| 审计问题 | schema 1.12 修复 |
|---|---|
| public-report 可达 collection 字段没有统一 owner 机制 | models 的统一 dataclass wrapper 在每个类自有 post-init 前后执行 trusted-container freezer；plain list/tuple 递归复制为 tuple，plain dict 递归复制为 adapter-owned frozen mapping；拒绝 collection subclass |
| 内建 mapping proxy 可包装恶意 backing mapping | 不再信任 `MappingProxyType`；引入 adapter-owned `_FrozenJsonMap`，外部输入只接受 exact plain dict，内部幂等路径只接受该自有类型；其构造器自身的信任缺口在第十七轮继续修复 |
| strict snapshot 接受任意 dataclass 和 Enum | 从 `AdapterProfileReport` 类型标注递归解析 57 个精确可达 dataclass 类型；只接受 exact registered type，拒绝 subclass、任意 dataclass 和 Enum |
| report 入口发生二次 canonical walk | 抽出 `_validate_canonical_report_payload`；object 与 payload 两个入口各自只 snapshot 一次，再验证同一 canonical payload |
| `analysis_provenance` 非 mapping 值被跳过 | 非 `None` 时强制为 JSON object，再验证 nested stage/artifact string maps |
| vNext 深冻结仍生成内建 mapping proxy | vNext 与 public report 统一使用同一个 adapter-owned frozen mapping，消除跨模块不兼容及第二种信任边界 |

新增 regression 覆盖 KernelPlan sequence alias、direct mutation、dict/list subclass、proxy-wrapped `SplitDict`、任意
dataclass/Enum、analysis provenance 类型及完整 public report snapshot。fixture 升级到 schema 1.12 并重新固定 SHA-256。

schema 1.12 双端 gate：

```text
Windows: focused 95/95; full 194 passed, 4 skipped; compileall passed
Windows ruff 0.16.3（下列精确 9 文件）: all checks passed
Windows compiler/outcome compatibility lint（忽略既有 BLE001/S110）: all remaining checks passed
183 H200: focused 95/95; full 190 passed, 8 skipped; compileall passed
183 ruff 0.14.13（下列同一精确 9 文件）: all checks passed
fixture manifest: schema 1.12，17/17 SHA-256 匹配
```

Windows 与 H200 的 pass 数相差 4，恰好对应 H200 多出的 4 个环境相关 skip；两端收集总数均为 198。旧报告中的
schema 1.11 数字是历史 gate 记录，不作为本轮计数来源。

本轮 ruff gate 明确检查下列 9 个路径，避免“核心文件”描述含糊：

```text
src/tilesight_for_tilelang/vnext_schema.py
src/tilesight_for_tilelang/vnext_codec.py
src/tilesight_for_tilelang/calibration_registry.py
src/tilesight_for_tilelang/models.py
src/tilesight_for_tilelang/report_validation.py
src/tilesight_for_tilelang/serialization.py
tests/test_vnext_phase0_contracts.py
tests/test_calibration.py
tests/test_error_contracts.py
```

## 21. 第十七次独立 review 与修复

第十七个全新 failure-first session 给出 `FAIL`。它确认 schema 1.12 对普通 dict/list/tuple、container subclass、内建
mapping proxy、57 个 registered report dataclass、single-walk snapshot、历史 vNext 因果反例及双端 gate 的修复均有效，
但构造出两个新的 strict-boundary 反例。schema 1.13 的修复为：

| 审计问题 | schema 1.13 修复 |
|---|---|
| `_FrozenJsonMap` 构造器直接保存 caller 的 mutable items | 构造器只接受 exact tuple；逐项要求 exact `(str, value)` tuple、拒绝重复 key、复制外层并递归 freeze 全部 nested collection；伪造 list backing 在构造期拒绝 |
| `IntEnum`/str-mixin Enum 先命中 primitive `isinstance` | models JSON guard、freezer 与 strict report canonicalizer 均在 primitive 分支前拒绝 Enum；primitive 只接受 exact `str/bool/int/float` |
| collection 统计写死为 101，随模型变化失真 | 文档不再把人工计数作为契约；权威覆盖来自 `AdapterProfileReport` 类型标注递归注册集合与统一 dataclass wrapper。第十七轮静态枚举当前为 57 个类型、106 个唯一 collection 字段 |

新增 regression 覆盖 forged frozen-map mutable backing、nested alias，以及普通 Enum、IntEnum、str-mixin Enum。Python 的
`object.__setattr__` 可以刻意绕过 frozen dataclass/私有容器，这属于显式破坏私有实现的不受支持行为；契约保证公共构造和普通
mutation API 无法造成漂移，不宣称 Python 对象可抵御反射式内存重写。

schema 1.13 双端 gate：

```text
Windows: focused 95/95; full 194 passed, 4 skipped, 29 subtests; compileall passed
Windows ruff 0.16.3（第 20 节精确 9 文件）: all checks passed
183 H200: full 190 passed, 8 skipped, 29 subtests; compileall passed
183 ruff 0.14.13（同一精确 9 文件）: all checks passed
fixture manifest: schema 1.13，17/17 SHA-256 匹配
```

## 22. 第十八次独立 review 与修复

第十八个全新 failure-first session 给出 `FAIL`。它确认 schema 1.13 已关闭 forged frozen-map outer/nested alias、普通 report
Enum、57 个 registered dataclass 的 plain collection ownership、single-walk 及历史因果后置条件，但进一步跨边界重放后发现：

| 审计问题 | schema 1.14 修复 |
|---|---|
| vNext typed literal/validator/codec 仍接受 IntEnum、str-mixin Enum 和 primitive subclass | `_collect_type_errors` 对 primitive annotation 与 Literal 使用 exact-type；三个 typed literal 构造器统一调用 `_require_json_literal`；codec encode/decode leaf 同样只接受 exact primitive |
| report JSON object key 接受 `str` subclass | canonical snapshot、artifact/provenance map 与 models JSON guard 全部改为 exact string key/value contract；vNext codec object/map key同步拒绝 subclass，不再 stringify key |
| `_FrozenJsonMap` 与 tuple 字段可保留 `UserList`/Sequence proxy | freezer 显式拒绝所有非 exact list/tuple 的 `Sequence`；统一 dataclass wrapper 还从 field annotation 缓存 tuple/mapping contract，因而 generator 等非 Sequence proxy 也无法进入声明的 collection 字段 |
| vNext deep freeze/JSON mapping 仍可能洗白 key 或接受 proxy | deep freeze 不再 `str(key)`，只接受 exact string key；vNext JSON mapping 与 codec 使用同一 strict container/leaf 规则 |

H200 完整 gate 首轮还发现 TileLang/TVM 的 `PrimFunc.script()` 与部分表达式文本使用 `tvm_ffi.core.String`。collection
freezer 因其实现 Sequence 而正确暴露了兼容边界，但不能把 scalar/opaque 字段误判为声明的 tuple 字段。最终修复是：wrapper
严格按 field annotation 决定 collection gate；`ir_utils` 在 TileLang ingress 将已知 TVM/FFI 字符串显式复制为 exact built-in
`str`。这既保留 strict fact contract，也不要求 adapter 的内部事实层接受后端字符串 subclass。

新增 regression 覆盖 report `str` subclass key、`UserList` nested alias、tuple 字段 generator、vNext IntEnum/str-mixin Enum/
int/str/float subclass literal，以及 codec subclass object key。

schema 1.14 双端 gate：

```text
Windows: focused 96/96; full 195 passed, 4 skipped, 34 subtests; compileall passed
Windows ruff 0.16.3（第 20 节精确 9 文件）: all checks passed
Windows ir_utils compatibility lint（忽略既有 BLE001）: all remaining checks passed
183 H200: full 191 passed, 8 skipped, 34 subtests; compileall passed
183 ruff 0.14.13（同一精确 9 文件）: all checks passed
183 ir_utils compatibility lint（忽略既有 BLE001）: all remaining checks passed
fixture manifest: schema 1.14，17/17 SHA-256 匹配
```

两端均收集 199 项；H200 多出的 4 个环境 skip 对应 pass 数减少 4。H200 的真实 TileLang GEMM vertical test 在修正
TVM-FFI string ingress 后重新通过。

## 23. 第十九次独立 review 与修复

第十九个全新 failure-first session 给出 `FAIL`。它确认 schema 1.14 已关闭 vNext primitive subclass、report key subclass、
Sequence proxy、annotation ownership 与 TVM String ingress，但证明 `_FrozenJsonMap` 自身仍把 generic freezer 的未知 leaf
原样保留，因此可直接保存 generator、object、primitive subclass 或 NaN。

schema 1.15 将两个 freezer 的职责彻底分开：

- 通用 dataclass collection freezer 可保留已构造的 adapter dataclass leaf，只负责声明字段的 container ownership；
- `_FrozenJsonMap` 构造器只调用 `_freeze_strict_json_value`，只接受 exact JSON primitive、finite float、plain dict/list/tuple
  与已验证的自有 frozen map；Mapping/Sequence proxy、generator、任意 object、Enum 和 primitive subclass 均构造期拒绝；
- 原有 `_require_json_mapping` 仍保留为字段语义 guard，strict freezer 则成为 ownership trust token 的唯一构造路径。

新增 regression 直接覆盖 frozen map 的 generator、object、int subclass、NaN，并保留 nested plain list defensive-copy 反例。

schema 1.15 双端 gate：

```text
Windows: focused 96/96; full 195 passed, 4 skipped, 38 subtests; compileall passed
Windows ruff 0.16.3（第 20 节精确 9 文件）: all checks passed
183 H200: full 191 passed, 8 skipped, 38 subtests; compileall passed
183 ruff 0.14.13（同一精确 9 文件）: all checks passed
两端 ir_utils compatibility lint（忽略既有 BLE001）: all remaining checks passed
fixture manifest: schema 1.15，17/17 SHA-256 匹配
```

两端仍各收集 199 项；真实 TileLang GEMM vertical test 位于 H200 全量通过集合中。

## 24. 第二十次独立 review 与修复

第二十个全新 failure-first session 给出 `FAIL`。它确认 schema 1.15 的两个 freezer 已分离、report/vNext/container 与全部
历史因果反例闭环，但发现 calibration exact-match 仍在 digest 前用 `dict(key)`，并经通用 canonical JSON 的 `str(key)`/
primitive `isinstance` 洗白 `str` subclass、MappingProxyType 和 nested numeric subclass；`match_workload` 同样受影响。

schema 1.16 的修复为：

- workload-model `FrozenJsonMap` 只接受 exact plain dict 或自身已验证实例；key 必须 exact string，leaf 必须 exact finite JSON，
  nested plain collection defensive-copy，所有 Mapping proxy/subclass 与 primitive subclass 拒绝；
- `CalibrationRegistry.match` 与 `match_workload` 在 digest 前显式构造 strict `FrozenJsonMap`，不再 `dict(key)`；typed
  `WorkloadExecutionKey` 仅接受 exact runtime type，raw mapping 统一走 strict constructor；
- 通用 canonical JSON 不再 stringify mapping key，primitive 与 float 同样采用 exact/finite contract，防止已经验证的
  calibration snapshot 在 digest 层再次被宽松转换；
- regression 同时覆盖 `match` 与 `match_workload` 的 key subclass、MappingProxyType 和 nested int subclass。

schema 1.16 双端 gate：

```text
Windows: focused 96/96; full 195 passed, 4 skipped, 38 subtests; compileall passed
Windows ruff 0.16.3（第 20 节精确 9 文件）: all checks passed
Windows calibration/contracts/ir_utils compatibility lint（忽略既有 BLE001）: all remaining checks passed
183 H200: full 191 passed, 8 skipped, 38 subtests; compileall passed
183 ruff 0.14.13（同一精确 9 文件）: all checks passed
183 calibration/contracts/ir_utils compatibility lint（忽略既有 BLE001）: all remaining checks passed
fixture manifest: schema 1.16，17/17 SHA-256 匹配
```

两端各收集 199 项；H200 全量继续覆盖真实 TileLang GEMM vertical test。

## 25. 第二十一次独立 review 请求

以全新 failure-first session 重放第二十轮 calibration 两条入口反例、此前全部 strict JSON/report/vNext/container 反例和历史
因果后置条件；重点确认 calibration snapshot→digest 没有第二条宽松 canonicalization，并核验 schema 1.16 双端 gate、fixture、
compiler/outcome 与真实 TileLang GEMM vertical。只有明确 `PASS` 才关闭 Phase 0，之后才进入 Phase 1。

## 26. 第二十一次独立 review 结论

第二十一个全新 failure-first session 明确给出 `PASS`，Phase 0 关闭并允许进入 Phase 1。该 session 独立重放并核验：

- calibration 两条 match 入口的 36 个 adversarial case 均拒绝，包括 key subclass、mapping proxy/subclass、primitive
  subclass、Enum、non-finite float、generator 与 arbitrary object；
- strict frozen-map 到 digest 的 11 类额外反例全部拒绝，不存在 snapshot 后的宽松 canonicalization；
- 57 个公共 report dataclass、106 个 collection field 的 ownership/strict-JSON contract 一致；
- 72 项 vNext contract 检查通过，schema `1.16`、17 个 fixture hash、双端 full/focused gate 与真实 TileLang GEMM
  vertical test 均保持通过。

审阅建议将完整 calibration adversarial matrix 永久扩入常规 regression suite。该建议记录为后续 hardening，不改变
Phase 0 已冻结的语义，也不阻断 Phase 1。

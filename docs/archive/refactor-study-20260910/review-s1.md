# S1 独立审阅

审阅基线：`819369d898c8ea0786e608f249dca7aa8a32e3dd`

审阅范围：`plan.md`、`mapping.md`、`contracts.md`，并交叉检查当前生产源码的实际导入与调用关系。本审阅不修改生产代码，不批准全面迁移，也不把现有实验工具宣称为已完成的 runtime 产品。

## 结论

**DESIGN PASS**

复审日期：2026-09-10。上一轮四个阻断均已在 `plan.md`、`mapping.md` 与 `contracts.md` 中闭合，可以启动受限的 S2 隔离原型。此结论只批准 `study/` 内的纯 Python wheel/契约/report 边界实验；不批准修改生产 `src/`、全面迁移、删除兼容入口、改变模型数值、实现 runtime 或 push。

总体方向成立：`contracts` 作为纯 Python 叶子、`model` 拥有 TileLang/TVM/TileSight 依赖、`report` 只投影已验证结果、`runtime` 当前只保留未来合同、`tools` 负责批量编排和实验，这些职责及依赖方向都合理。文档也正确识别了正式 source 路径仍在复用 vNext 语义树，因而不能按文件名盲删所谓 legacy。

上一轮识别的四项问题均属于设计边界；下文保留原问题与复审证据，作为后续实现不得退化的约束。

## 已解决的原阻断项

### 1. 必须拆开“纯合同校验”和“模型投影后置条件”

`mapping.md` 当前把 `vnext_schema` 的 “physical/compiled 及 validators” 整体映射到 `contracts/physical/` 与 `contracts/validation/`。这与 `contracts` 不依赖模型算法的目标冲突。

源码证据：`vnext_schema.py` 中的跨层校验会直接导入并运行 `phase_projector`、`region_projector`、`periodic_projector`、`actor_projector`、`branch_partition`、`access_relations`、`dependency_projector`、`state_projector` 和 `hint_projector`。这些检查不是单纯检查 JSON 类型、ID、引用完整性或树无环，而是在重新计算 canonical phase origin、execution-region ownership、periodic selection、actor binding、dependency、state、carry、pipeline buffer 和 resource order，再与结果比较。如果整体搬进 contracts，会形成明确的 `contracts → model` 回边，或者迫使 contracts 再实现一套建图算法。

文档必须把校验分为两类并逐项映射：

- contracts-owned：字段类型、枚举/单位、有限数值、稳定 ID、引用存在性、唯一性、树无环、codec/digest、同一结果内部不依赖推导算法的结构不变量；
- model-owned：需要重新运行 semantic/phase/region/dependency/state/hint projector 才能证明的 conservation、canonical projection 和 completeness 后置条件。

`validate_vnext_bundle` 可作为 model 侧聚合入口调用两类校验，但 contracts 不得导入 model。S2 的 import gate 也必须覆盖这一方向。

复审结果：**已解决**。`mapping.md` 现将纯类型、单位、ID、引用、无环及内部一致性明确归到 `contracts/validation/`；所有会重跑 phase/region/periodic/actor/branch/access/dependency/state/hint projector 的校验归到 `model/validation/`；聚合入口位于 model，纯 codec 只调用结构校验。`plan.md` 也显式禁止整体搬迁 validators，依赖方向闭合。

### 2. 需要定义现有 call 语义来源的收敛与对账规则

文档正确指出不能建立第二份 callee→effect 表，但还没有给出如何从现有来源得到唯一 catalog row 的可执行规则。

当前源码关系不是简单的一张表：

- `semantic_callees.CallSurface` 拥有 callee、effects、semantic/work/category/opcode 等字段；
- `call_semantics._surface_descriptor` 从 CallSurface 派生 `CallSemanticDescriptor`，又复制上述字段，并叠加 matcher、context、result/histogram projector；
- `call_match_catalog` 保存 surface 对应的冻结匹配上下文；
- `semantic_handler_registry` 保存 call identity→handler symbol 的运行注册；
- `decoder_registry` 是旧 `tilelang_decoder` 路径使用的另一套 decoder 注册表；
- `catalog/tilelang` 与 inventory 记录能力和覆盖证据，而不是另一份语义规则。

进入 S2 前需在文档冻结：

1. 新 catalog 的 canonical row 由哪些字段组成，各字段以哪个现有来源为权威；
2. descriptor 是引用 `surface_id` 后运行时派生，还是允许生成的 denormalized snapshot；若允许快照，必须绑定 catalog digest 并用 reconciliation gate 拒绝漂移；
3. handler registration 只保存行为绑定，不复制 semantic effects/work；
4. match-context 通过 surface ID 引用，不成为独立语义 owner；
5. `decoder_registry` 明确标为旧兼容路径，不能与新的 semantic registry 合并成双权威；其退出只依据正式 source 可达性与 M0 白名单；
6. 给出覆盖闭包 gate：每个被启用的 surface、descriptor、match context、handler 与 catalog/inventory evidence 的缺失、重复或字段不一致均可确定性失败。

仅机械抽取 `SemanticHandlerRegistration` 类型可以验证 schema/registry 分离，但不足以证明上述权威收敛已经成立。

复审结果：**已解决**。`contracts.md` 已给出 canonical row 的来源表，并明确：CallSurface 是 effect/work 等基础字段的权威；context 仅通过 surface ID 引用；descriptor 默认运行时派生，外部快照必须携带 catalog digest 并逐字段对账；handler 仅绑定行为；旧 decoder registry 保持 legacy 独立空间。closure gate 还正确处理了 CallSurface 可选 work/category/result 为空时由 `_category_for_effects` 产生默认值的现状，没有误要求空值与派生值直接相等。matcher/projector 的 ID/version 仍以 `call_semantics` 为来源。

### 3. S2 的隔离原型方法和验收证据必须写进计划

作者补充说明拟通过生成器从冻结源码 AST 机械提取现有 `ReportTable`/`ViewModel`、source validator/schema、source report view/HTML，以及 `SemanticHandlerRegistration`，建立独立 study wheels。这个方法作为隔离研究是可接受的，但当前三份设计文档尚未记录其约束，不能只存在于会话消息中。

计划至少应明确：

- 生成输入固定为基线 revision、源文件 canonical hash 和 AST 定义/source span；生成清单进入原型证据；
- 生成物只存在于 `study/`，不得被生产包 import，也不得成为第二份生产 schema；
- study report wheel 禁止导入 TileLang、TVM、TileSight 和原 `tilesight_for_tilelang` 产品包；study contracts 同样禁止导入 model/report/runtime/tools；
- 以冻结 source-profile payload 为输入，分别比较 payload canonical JSON、完整 view model、每个 CSV 字节和 HTML 字节，而不是只比较少数字段；
- 既有 `source_report_view` 中“默认采用最短周期”的文字与 `source_profile` 的 `maximum_workload_scenario` 选择不一致，作为已知旧输出问题原样保留并登记；本次重构研究不得顺手改报告数值或文字；
- 原型通过只说明依赖隔离可行，不说明正式生产类已迁移，也不替代 M1 的“旧新 import 指向同一 class 对象”验收。

这样可避免 AST 生成原型被误解成正式 schema 复制方案。

复审结果：**已解决**。`plan.md` 新增独立的 S2 方法与通过含义，绑定 baseline、canonical source hash、git blob、AST 名称/source span、生成文件 hash 和 import 改写；明确生成物只能位于 `study/`，不得被生产包导入。验收覆盖 canonical payload、完整 view、逐 CSV 字节和 HTML 字节，并保留完整/最坏场景/unsupported/failed 输入。已知的最短周期文字问题被如实冻结，不会混入重构修改。

### 4. Runtime 合同名称与已有采集事实需要统一

`plan.md` 使用 `CaptureRequest`，`contracts.md` 使用 `RuntimeRequest`。必须选择一个名字，并在所有文档统一。

此外，`tools/tileops_cupti_validation.py` 已经定义了未来 RuntimeResult 不应丢失的事实：trace 是 canonical duration 样本；summary 只核验 kernel identity 与 instance count；launch signature 包含 grid/block/register/static/dynamic shared memory；stable workload、prediction、measurement evidence 使用不同 identity seal；measurement identity 绑定 exact lowered symbol、launch signature、artifact 与 session。`contracts.md` 已开始登记这一点，但还应在 mapping 中明确“现有字段→未来合同字段”的迁移来源，避免另造一套不兼容的 runtime 采样语义。

当前 CUPTI 工具仍是实验采集设施；文档继续保持 `not_run/unsupported/failed/complete` 区分，不得把 contract 或历史 adapter 写成生产 runtime 已完成。

复审结果：**已解决**。三份文档统一使用 `RuntimeRequest`。`mapping.md` 已将 `CuptiKernelStatistics` 的 canonical duration samples、summary 身份/计数、launch signature、统计量，以及 stable workload/prediction/measurement 三层 identity seal 逐项映射到未来合同；同时明确这些只是已有实验事实来源，不是 runtime 产品实现。

## 已通过的设计点

- 目标依赖方向合理，且明确禁止产品反向导入 tools。
- `report` 不负责语义推断、成本计算或模型执行；结果一致性校验可由中心 codec/producer invariants 完成，展示只消费结果字段。
- `SourceDAG`、`SemanticValueIndex`、`PhaseFacts` 被识别为可重建 view/index，不会升级为第二事实树。
- `vnext_schema → semantic_order` 的纯 region 关系已正确规划为 `contracts/relations.py`；`Diagnostic`、`FactSource`、冻结 JSON 值也被识别为基础合同。
- 现有单文件 `contracts.py` 与目标包同名冲突已被识别；纯 digest/codec 与 `git_source_commit` 环境查询将分离。
- 首期保持单 distribution、内部按职责分包，并使用惰性 facade，比立即拆四个生产 wheel 更稳妥。
- runtime 未实施状态披露准确；模型值与实测值不会互相冒充。
- 正式 source 路径与兼容路径的可达性被记录，避免把仍被调用的 vNext 逻辑误删。
- M5 已保留全仓扫描、冻结清单、不 hotfix、单 kernel/launch 身份和 CUPTI 差异统计能力。

## 非阻断建议

1. `contracts/comparison.py` 最好只保存比较输入、单位和可比性政策；确定性的 join/relative-error 计算选择一个唯一实现 owner（推荐 report comparison adapter 或 tools compare），不要让 report 和 tools 各自实现一份。
2. M0 fixture 除完整/部分/失败与有限/周期图外，应固定至少一个含 call semantic descriptor/context/handler 的样本，专门守住第二项的 registry reconciliation。
3. 正式迁移时对 `__init__.py` 和 `api.py` 做 import-time smoke，而不只测子模块；当前顶层导入会同时拉入 report 与 model。
4. `catalog/` 当前还承担 hardening/coverage 元数据。目标 `model/semantics/catalog/` 应避免与其同名概念混淆，文档中可分别称为 semantic catalog 与 maintenance catalog，并明确后者只引用前者的 ID/digest。
5. `contracts.md` 顶部 SemanticMapping 摘要仍写有 `operand roles`，但当前 canonical row 表没有给出独立 operand-role 字段的现有权威来源；当前实现只有 `argument_role_policy_id`。S2 不迁移生产 catalog，因此不阻断；M0 冻结正式 schema 时应明确它是 policy 引用、未来可选字段，还是删除该摘要词，禁止凭想象补表。
6. canonical row 表中“matcher/context/version”一行可在正式 M0 前拆成两行：accepted context payload 来自 `call_match_catalog`，matcher/projector ID/version 来自 `call_semantics`。后续解释文字已经正确说明，当前不构成歧义性阻断。

## 复审通过条件

四项均已满足。S2 可以建立隔离 study 原型，但仍不得修改 `src/`、删除兼容入口、修正模型数值或宣称 runtime 已实现。S2 的通过标准是边界隔离与冻结输出等价，不是生产迁移完成。

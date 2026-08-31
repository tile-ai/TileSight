# Maintainability Catalog Stage B：自动 Inventory 与兼容 Manifest 实施方案

> 版本：v0.2，DESIGN PASS 后收紧实施细节
> 实施基线：`026c3c6`
> 实现状态：`B0–B6 complete / final CODE PASS`
> 代码权威：`958446d`；B5 artifact：`754f2f9`；B6 evidence：`a890a97`；状态闭环：`eff0348`
> 上游设计：[maintainability-catalog-design-cn.md](maintainability-catalog-design-cn.md)
> 本文是 Stage B 的冻结设计基线；实现结果和接受风险分别见 B0–B6 internal reports 与
> [Stage B Open Questions 与 Gate 预算](internal/stage-b-open-questions-and-gate-budget-cn.md)。

## 1. 目标

Stage A 已经建立可执行 catalog 和人工基线。Stage B 要回答的是：

> 当前代码中实际存在的 handler、artifact provider、diagnostic、test、projector 和 legacy reference，是否都能在
> Stage A catalog 中找到唯一、可审计的 owner？

Stage B 的交付物为：

1. 可扩展、确定性的 adapter source inventory；
2. inventory observation 与 catalog declaration 的对账报告；
3. 固定 TileLang v0.1.12 + Hopper profile 的兼容 manifest；
4. 基础 manifest diff，不在本阶段推断升级影响；
5. 从 catalog/manifest 生成的两份人类可读 Markdown；
6. 发布时可运行的 completeness、determinism 和 generated-file gates。

最终 gate：

```text
registered handler / extractor / executable provider / known fingerprint
    -> 100% unique owner

catalog-critical error diagnostic / reject-or-partial rule / permanent test
    -> closed ownership and evidence

other production error diagnostics
    -> complete Stage D ownership-debt inventory

same source + same catalog + same profile
    -> byte-stable payload and digest
```

## 2. 非目标

本阶段不做以下工作：

- 不修改 semantic、physical、schedule、cost 或 TileSight 路由；
- 不自动创建 surface、component、rule 或 test descriptor；
- 不把扫描启发式结果写回 catalog；
- 不自动分类任意函数是不是 GEMM、Attention 或 projector；
- 不实现 Stage C 的 upgrade impact traversal；
- 不删除、移动或重构 legacy 模块；
- 不做 CUPTI、NCU、runtime profiling 或新 microbenchmark；
- 不要求 GPU 才能运行 inventory、manifest capture 或文档生成。

Stage B 可以发现“疑似未登记对象”，但维护者必须显式修改 catalog 后才能赋予 owner。

## 3. 三层必须分离

### 3.1 Inventory Observation：代码中观察到了什么

Scanner 只报告事实，例如：

```text
semantic handler registry contains tl.tileop.gemm
module symbol _WGMMA is an ArtifactPatternProvider
function validate_analysis_plan emits VNEXT_* diagnostic
test method carries CatalogTestClaim(TEST....)
schedule_resolver imports/calls one projector symbol
api.py still references project_vnext_bundle_to_legacy
```

Observation 不是 catalog object，没有 `TL.*`、`SEM.*` 或 `RULE.*` 长期 owner ID，也不能决定 fallback。

### 3.2 Catalog Declaration：我们承诺支持什么

Stage A `CatalogRegistry` 仍是唯一权威表：

- surface 定义 selector、revision、fallback 和输出；
- component 定义 consumes/emits 与实现 symbol；
- rule 定义 authority、diagnostic、failure policy 和 tests；
- relation、gate 和 coverage 定义影响关系。

Scanner 不允许复制这些字段作为自己的配置。

### 3.3 Reconciliation：观察与声明是否一致

只有 reconciler 可以把 observation 和 catalog declaration 关联起来，并产生：

```text
matched
observed_unowned
declared_unobserved
ownership_ambiguous
payload_drift
evidence_unresolved
scanner_failed
```

Compatibility manifest 只能来自“catalog valid + required scanner complete + reconciliation 无 error”的结果。

```text
source tree / runtime registry
          |
          v
InventoryCapture -----------+
                            |
CatalogSnapshot ------------+--> ReconciliationReport
                                      |
                                      +--> CompatibilityManifest
                                      +--> generated Markdown
```

## 4. 数据合同

### 4.1 Schema 版本轴

新增两个独立版本轴：

```python
INVENTORY_SCHEMA_VERSION = "1.0"
COMPATIBILITY_MANIFEST_SCHEMA_VERSION = "1.0"
```

它们必须在 payload 中同时记录：

```text
catalog_schema_version
catalog_snapshot_digest
```

原因：scanner 输出形状和 compatibility profile 可以演化，而不应迫使 catalog descriptor schema 同步升级。
三种 schema 都采用 `major.minor`、逐 minor 纯数据 migration、未知 major 拒绝的规则。

### 4.2 Observation 类型

建议冻结如下类型：

```python
class ObservationKind(Enum):
    SEMANTIC_HANDLER = "semantic_handler"
    PHYSICAL_EXTRACTOR_REGISTRATION = "physical_extractor_registration"
    ARTIFACT_PROVIDER = "artifact_provider"
    ARTIFACT_PATTERN_CANDIDATE = "artifact_pattern_candidate"
    KNOWN_FINGERPRINT = "known_fingerprint"
    DIAGNOSTIC_EMISSION = "diagnostic_emission"
    PERMANENT_TEST_CLAIM = "permanent_test_claim"
    DECLARED_SYMBOL = "declared_symbol"
    PROJECTOR_REFERENCE = "projector_reference"
    LEGACY_REFERENCE = "legacy_reference"
    UPSTREAM_SOURCE_LOCATOR = "upstream_source_locator"

class ScanCompleteness(Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"

class CaptureMode(Enum):
    PREVIEW = "preview"
    PUBLISHED = "published"

@dataclass(frozen=True)
class SourceEvidence:
    repository: str
    revision: str
    path: str
    symbol: str
    file_digest: str

@dataclass(frozen=True)
class InventoryObservation:
    kind: ObservationKind
    subject_key: str
    normalized_payload: tuple[tuple[str, JsonScalarOrTuple], ...]
    evidence: tuple[SourceEvidence, ...]
    scanner_id: str
    scanner_version: str

@dataclass(frozen=True)
class ScannerRun:
    scanner_id: str
    scanner_version: str
    scope_id: str
    completeness: ScanCompleteness
    observation_keys: tuple[str, ...]
    diagnostic_codes: tuple[str, ...]

@dataclass(frozen=True)
class DisplayLocation:
    subject_key: str
    repository: str
    path: str
    line: int | None
    column: int | None
```

约束：

- `subject_key` 是观察对象的稳定自然键，不是 catalog owner ID；
- path 使用 repository-relative POSIX 形式；
- symbol 是 module/class/function/registration identity，不含行号；
- `file_digest` 使用整个权威文件的 SHA-256；
- line/column 只可作为 envelope 中的展示 hint，不参与 payload digest；
- `DisplayLocation.path` 仍为 repository-relative POSIX path；v1 不保存 snippet，展示端需要时从对应 revision 的文件读取；
- payload 不允许 float、`Path`、set、任意 object 或自由 `extensions`；
- observation、evidence 和 scanner runs 都按稳定键排序；
- 同一 scanner/scope 不得产生重复 `subject_key`；不同 scanner 产生同一 subject 时由 reconciler 合并证据，
  payload 冲突则报告 `payload_drift`，不能任选一个。

### 4.3 Capture payload 与 envelope

```python
@dataclass(frozen=True)
class InventoryCapturePayload:
    inventory_schema_version: str
    capture_mode: CaptureMode
    adapter_revision: str
    worktree_diff_digest: str | None
    catalog_schema_version: str
    catalog_snapshot_digest: str
    profile_id: str
    source_revisions: tuple[SourceRevision, ...]
    scanner_runs: tuple[ScannerRun, ...]
    observations: tuple[InventoryObservation, ...]

@dataclass(frozen=True)
class InventoryCaptureEnvelope:
    inventory_schema_version: str
    capture_digest: str
    payload: InventoryCapturePayload
    captured_at_utc: str
    host_summary: str | None
    display_locations: tuple[DisplayLocation, ...]
```

`capture_digest` 只覆盖 payload。时间、主机、绝对路径和行号只在 envelope，不能破坏重复 capture 的确定性。

### 4.4 Reconciliation issue

```python
class ReconciliationStatus(Enum):
    MATCHED = "matched"
    OBSERVED_UNOWNED = "observed_unowned"
    DECLARED_UNOBSERVED = "declared_unobserved"
    OWNERSHIP_AMBIGUOUS = "ownership_ambiguous"
    PAYLOAD_DRIFT = "payload_drift"
    EVIDENCE_UNRESOLVED = "evidence_unresolved"
    SCANNER_FAILED = "scanner_failed"

@dataclass(frozen=True)
class InventoryIssue:
    code: str
    status: ReconciliationStatus
    severity: str
    subject_key: str
    owner_ids: tuple[str, ...]
    observation_keys: tuple[str, ...]
    message: str
```

`message` 不参与 issue identity；identity 由 code、status、subject 和 owner/observation IDs 决定。

## 5. Scanner 架构

### 5.1 扩展接口

```python
class InventoryScanner(Protocol):
    scanner_id: str
    scanner_version: str
    scope_id: str
    observation_kinds: tuple[ObservationKind, ...]

    def scan(self, context: InventoryContext) -> ScannerResult: ...
```

`InventoryScannerRegistry` 负责：

- scanner ID 和 `(observation_kind, scope_id)` authority 唯一；
- frozen snapshot；
- 显式 builtin registration；
- 后续后端通过公开 `register()` 扩展。

Stage B 不实现 Python entry-point 自动发现。自动 import 任意第三方模块会扩大副作用和安全边界；后续需要时再在
独立版本中加入。

### 5.2 扫描根必须显式

Scanner 不执行无界 `pkgutil.walk_packages()`，也不 import 整个 repo。`InventoryContext` 显式提供：

```text
adapter repository root
adapter source package root
tests root
pinned TileLang source root
catalog registry
profile ID / target architecture
```

每个 scanner 声明自己扫描的文件集合。文件缺失、AST parse 失败、module import 失败必须使该 scanner
`PARTIAL/FAILED`，不能返回空集合冒充“没有对象”。

### 5.3 Stage B builtin scanners

#### B-S1 Semantic handler scanner

事实来源：`semantic_handler_registry._HANDLERS` 的只读 snapshot。

需要给 registry 增加公开、冻结的 inspection API，例如：

```python
registered_semantic_tileop_handlers()
    -> tuple[SemanticHandlerRegistration, ...]
```

该 API 从现有 `_HANDLERS` 生成结果，不维护第二份 handler 表。Observation 包含 call identity、handler module 和
qualname。Catalog owner 是 callable-membership `SelectorRef` 和对应 `TileLangSurface`。

#### B-S2 Physical extractor registry scanner

事实来源：`default_physical_extractor_registry()` 生成的真实 registry。给 `PhysicalExtractorRegistry` 增加只读
inspection API，从现有 `_extractors` 生成冻结 registration snapshot，记录 checkpoint kind、extractor ID/version、
priority 和实现 symbol；不增加第二份 extractor 表。

Catalog owner 是对应 `ComponentDescriptor`。所有默认 registry extractor 都必须有 component owner；runtime selection
仍由现有 `extractor_for()` 决定，inventory 不改变优先级和路由。

#### B-S3 Artifact provider scanner

对明确登记的 extractor modules 做 exact-type introspection：

```python
type(value) is ArtifactPatternProvider
```

不另建 provider 名单。Observation 直接来自 provider 对象的 surface ID、pattern、fallback、fingerprint families
和 emitted kinds。另用 AST 扫描同一 module 中剩余 module-level `re.compile` 或 regex-like pattern declaration，
把未 provider 化的对象记为 `ARTIFACT_PATTERN_CANDIDATE`。候选默认是 warning/review item，不等同于
`ARTIFACT_PROVIDER` 或 known fingerprint；只有维护者确认它表达稳定硬件 surface 并显式注册后，才进入 owner
闭包。Scanner 不自动包装。

#### B-S4 Diagnostic emission scanner

使用 Python AST 扫描 production package，不扫描 docs/comments。只把以下位置作为 emission：

- 已知 Diagnostic/DiagnosticPlan/CatalogIssue constructor 的 literal code；
- `_issue(...)` 等显式 diagnostic factory 的 literal code；
- 明确登记的 diagnostic helper 调用。

测试中的 expected code 单独记为 test evidence，不能冒充 production emission。动态 code、动态 severity 或无法解析
的 helper 产生 `evidence_unresolved`。

首版把下列情况统一归为 dynamic/unresolved，不尝试求值：f-string 或字符串拼接形成 code、变量/容器下标读取 code、
`getattr`/反射取得 factory、未登记 factory、经参数传递的 factory、lambda/closure 或无法静态绑定的间接调用。
Literal code 通过显式 import alias 传入已登记 factory 仍可解析。Scanner 只报告 completeness 和 evidence；required/optional
scope 及其 error/warning 映射由中心 `InventoryPolicy` 决定，不能散落在 AST visitor 中。

对账策略：

- 已被 Stage A catalog 声明为关键的 error diagnostic 必须恰有一个 `HardeningRule` owner；
- 尚未进入 catalog 的 production error diagnostic 必须完整出现在 inventory 中，并以 warning 标记为 Stage D
  ownership debt；Stage B 不提前伪造 rule；
- informational diagnostic 可以没有 hardening rule，但必须进入 generated inventory；
- 同一 diagnostic 可有多个 emission sites，但 owner 仍唯一；
- 同一 literal 只出现在测试而不在 production 时报告 stale expectation。

#### B-S5 Permanent test claim scanner

AST 枚举 `@covers_catalog_rules`，runtime 使用 unittest loader 验证真实 discovery、skip 状态和执行结果。它扩展
Stage A 的“从 catalog 找 test”，增加“从 tests 找所有 claim 再反查 catalog”，从而发现未登记 decorator。

#### B-S6 Declared component/symbol scanner

对所有 `ComponentDescriptor.entrypoint_symbol` 和 `implementation_symbols`：

- 验证 module/symbol 可 import；
- 记录定义文件和 file digest；
- 检查 symbol 类型与 component kind 的最低合同；
- 对 extractor registry、schedule projector 调用点做 bounded AST reference scan。

它不依据函数名猜测“这是 projector”。未登记 projector 候选只来自 resolver/validator 明确 import/call roots。

“Bounded” 在 v1 中冻结为：从 catalog 明确登记的 resolver/validator entry symbol 出发，解析其函数体内的直接调用，
并跟随显式登记的 local helper closure；不做任意深度 call-graph 推断。`from x import y as z`、module alias 和静态
attribute call 必须解析；`getattr`、`partial`、lambda、参数携带 callable 或动态 dispatch 产生 unresolved evidence。
可以额外按 `*project*`/`*canonical*` 名称生成 info-level suspicious candidate，但它既不赋 owner，也不参与发布闭包；
这条提示规则必须集中、版本化，不能成为 routing 事实。

#### B-S7 Legacy reference scanner

扫描 `src/tilesight_for_tilelang` 的 AST import/name/attribute reference，解析显式 import alias，追踪设计文档中已知
legacy symbols：

```text
tilelang_decoder / decoder_registry
project_vnext_bundle_to_legacy
models.KernelPlan
primitive_graph
gemm_schedule
```

Stage B 只输出 referrer inventory 和 unresolved alias；删除条件、替代路径与迁移顺序属于 Stage D。

#### B-S8 Pinned upstream locator scanner

使用显式 `--tilelang-root` 验证：

- checkout revision 等于 profile 声明的 `2d63708c...`；
- `SourceLocator.path` 存在；
- Python symbol、C++ registration literal 或明确 source symbol 可定位；
- 整个文件 digest 被记录。

没有 pinned root 时可以生成 preview capture，但 scanner 为 `PARTIAL`，不得发布 v0.1.12 baseline manifest。

## 6. 对账规则

| Observation | Catalog owner | 发布要求 |
|---|---|---|
| semantic handler | callable-membership selector + semantic surface | 恰好一个 owner |
| physical extractor registration | physical extractor component | 恰好一个 owner |
| ArtifactPatternProvider | artifact surface + extractor component | metadata 全等、恰好一个 authority |
| bare artifact pattern candidate | 无自动 owner | warning/review；不得自动升级为 provider |
| known fingerprint family | artifact surface | 至少一个且不得冲突 |
| catalog-critical error diagnostic | HardeningRule | 恰好一个 owner |
| unscoped error diagnostic | Stage D ownership debt | 必须被盘点；Stage B 为 warning |
| informational diagnostic | diagnostic inventory / optional rule | 允许零 owner，不允许错误声称 error 闭包 |
| permanent test claim | TestDescriptor + rule backref | descriptor/decorator/discovery/policy 全等 |
| declared component symbol | ComponentDescriptor | 可解析且 kind 合同成立 |
| projector reference | projector component + rule | scheduling-critical reference 必须闭合 |
| legacy reference | legacy component | Stage B 可 warning；Stage D 前不得据此删除 |
| upstream locator | surface authority ref | path/symbol/revision 可证明 |

Severity 不能分散在 scanner 中自由决定，由中心 `InventoryPolicy` 按 observation kind 和 reconciliation status 映射。
首版策略：

- required scanner failed：error；
- handler/extractor/provider/known fingerprint observed_unowned：error；
- bare artifact pattern candidate：warning；
- catalog selector/provider declared_unobserved：error；
- catalog-critical error diagnostic 无 owner或多 owner：error；
- 尚未进入 catalog 的 error diagnostic：warning，并明确 deferred to Stage D；
- permanent claim 未登记、悬空或 skip：error；
- scheduling-critical projector 不闭合：error；
- legacy reference：warning；
- informational diagnostic 无 rule：info；
- dynamic/unresolved evidence：required scope 为 error，optional scope 为 warning。

## 7. Relation condition evaluator

Stage B 增加纯函数 tri-state evaluator：

```python
evaluate_condition(condition, field_evidence)
    -> proved | disproved | unresolved
```

规则：

- 只消费 versioned field registry 中的字段；
- 缺字段或 evidence stage 不满足时返回 `unresolved`；
- 不允许 Python truthiness、`eval` 或字符串表达式；
- `AllOf/AnyOf/Not` 使用明确三态真值表；
- 结果仅用于 manifest 和文档展示，不改变当前分析路由。

Field registry 演化同时明确为：

- 新增可选 field：catalog schema minor；
- 仅新增 field descriptor 不要求 inventory schema bump；只有 observation/capture 的 wire shape、value vocabulary 或
  解释规则改变时，才升级 inventory schema；
- 修改 value kind、allowed operators 或 evidence stages：新 Field ID 或 catalog major；
- `added_in_catalog_schema` 用于 loader/renderer 判断旧 manifest 中字段缺失是合法历史还是损坏；
- evaluator 必须消费 manifest 所绑定 catalog snapshot 的 field registry：condition 引用该 registry 不认识的 Field ID
  是 catalog/schema error，不得降级为 `unresolved`；Field ID 已知但当前 evidence 缺失或 evidence stage 不足才返回
  `unresolved`；旧 manifest 经显式 minor migration 后遇到后来新增的可选 field，也返回 `unresolved`；
- 第一次真实 schema `1.0 -> 1.1` 时，必须保留真实旧 fixture；本阶段不为尚未发生的 migration 伪造发布 fixture。

## 8. Compatibility manifest

### 8.1 Profile

首个 profile 固定为：

```text
profile_id       = tilelang-v0.1.12-sm90a-v1
TileLang revision= 2d63708c8ad57196051c4636a1167c5453c73a48
architecture     = sm_90a / H200
catalog digest   = 8df7f224ec010c8f9dafba8fc779437fddaa380727e38ee66a9e8104f4dee7d7
```

该 digest 是 Stage B 入口处的 Stage A 人工基线。B1 inventory 证明默认 registry 中的
`LoweredTirCheckpointExtractor` 缺少 component declaration 后，按正规 catalog 变更补充 descriptor；后续正式 profile
绑定更新后的 catalog digest，不篡改这条入口审计记录。

TileOps 不属于兼容 profile 的权威 source；`TileOPs-tilesight-scan@f4e9c3...` 只作为 GEMM/Attention H200
real-kernel gate fixture。

### 8.2 Payload

```python
@dataclass(frozen=True)
class CompatibilityManifestPayload:
    compatibility_manifest_schema_version: str
    capture_mode: CaptureMode
    profile_id: str
    adapter_revision: str
    worktree_diff_digest: str | None
    catalog_schema_version: str
    catalog_snapshot_digest: str
    inventory_capture_digest: str
    target_architecture: str
    source_revisions: tuple[SourceRevision, ...]
    surface_proofs: tuple[SurfaceCompatibilityProof, ...]
    relation_evaluations: tuple[RelationEvaluation, ...]
    reconciliation_summary: ReconciliationSummary
```

Manifest 不复制完整 catalog；`surface_proofs` 只保存 catalog surface ID、selector observation keys、authority
evidence digests 和 reconciliation status。完整 descriptor 由 `catalog_snapshot_digest` 指向。

### 8.3 发布规则与 commit 身份

为了避免 manifest 文件与 `adapter_revision` 循环依赖：

1. 先提交 Stage B scanner/reconciler 代码；
2. 在 clean code commit 上 capture manifest；
3. 在后续 fixture/docs commit 中提交 manifest 和 generated docs；
4. manifest payload 的 `adapter_revision` 指向第 1 步代码 commit。

发布状态只由冻结字段表达，不再维护平行的 `publishable` 布尔值：

- `CaptureMode.PUBLISHED` 要求 adapter worktree clean，且 `worktree_diff_digest is None`；
- `CaptureMode.PREVIEW` 在 worktree dirty 时要求非空 `worktree_diff_digest`，clean preview 可以为 `None`；
- preview 不得覆盖 checked-in fixture；loader 和 publisher 必须拒绝把 preview 当作正式 baseline；
- 正式 capture 还要求明确 revision、全部 required scanners `COMPLETE`、reconciliation 零 error。

### 8.4 Determinism

- JSON 使用现有 `canonical_json` / `content_digest`；
- 所有 tuple 按稳定自然键排序；
- payload 禁止 timestamp、hostname、绝对路径、临时目录、行号和 non-finite number；
- 同一 code commit、catalog digest、TileLang checkout 和 profile 连续 capture 两次，payload bytes 与 digest 必须相同；
- loader 重算 manifest、capture 和 catalog 三层 digest，任一不匹配均拒绝。

## 9. 基础 Manifest Diff

Stage B 实现 structural diff：

```text
added / removed / changed observation
added / removed / changed surface proof
scanner completeness change
reconciliation status change
catalog digest change
```

Diff 只描述事实，不扩散到受影响 component/rule/test/gate；后者是 Stage C 的
`analyze_upgrade_impact.py`。

Diff identity 不比较 timestamp、行号或绝对路径。输出 JSON 为权威，Markdown summary 为派生展示。

## 10. Generated Markdown

Stage B 固定生成两份文件：

```text
docs/generated/tilelang-surface-matrix-cn.md
docs/generated/hardening-rule-catalog-cn.md
```

Surface matrix 展示：surface、revision、selector、provider、fallback、fact kinds、relation tri-state、components、gates
和 observation status。

Rule catalog 展示：family、rule、authority facts、producer/projector/validator、diagnostics、failure policy、negative tests
和 real-kernel gates。

规范：

- Markdown 只从 manifest/catalog 生成，不含手写数据表；
- 固定排序，不含 timestamp 和绝对路径；
- generator 提供 `--check`，若重新生成结果与仓库文件不同则非零退出；
- JSON manifest 是 compatibility 权威数据，Markdown 不是第三份事实源；
- 暂不另建第三份 compatibility Markdown，profile 状态并入 surface matrix，避免重复。

## 11. CLI 与文件布局

建议实现：

```text
src/tilesight_for_tilelang/catalog/inventory/
  types.py
  codec.py
  registry.py
  scanners/
    semantic_handlers.py
    physical_extractors.py
    artifact_providers.py
    diagnostics.py
    test_claims.py
    symbols.py
    legacy_references.py
    upstream_locators.py
  reconcile.py
  condition_evaluator.py
  manifest.py
  render.py

experiments/reproducers/
  capture_tilelang_surface_manifest.py
  diff_tilelang_surface_manifests.py
  generate_catalog_docs.py
  validate_catalog_inventory.py

tests/fixtures/compatibility/
  tilelang-v0.1.12-sm90a-v1.json

docs/generated/
  tilelang-surface-matrix-cn.md
  hardening-rule-catalog-cn.md
```

四个脚本仅是 Python API 的薄入口：所有数据合同、capture、reconcile、diff 和 render 逻辑都在 package 中，避免 CLI
与 API 漂移。

## 12. 错误与诊断

Stage B 使用独立稳定前缀，不复用外部异常文本：

```text
INV_SCANNER_FAILED
INV_SCANNER_PARTIAL
INV_OBSERVED_UNOWNED
INV_DECLARED_UNOBSERVED
INV_OWNERSHIP_AMBIGUOUS
INV_PAYLOAD_DRIFT
INV_EVIDENCE_UNRESOLVED
INV_UPSTREAM_REVISION_MISMATCH
INV_MANIFEST_DIGEST_MISMATCH
INV_GENERATED_DOC_STALE
```

外部 import、AST parse、Git query 或文件读取异常作为 evidence 附加，不能通过匹配异常 message 决定 adapter-owned
code。工具始终写结构化 JSON report；human stderr 只是展示。

## 13. 实施阶段与 Gate

### B0：冻结 inventory contracts（已完成）

实现 observation、scanner run、capture、issue、reconciliation、manifest 和 condition result 类型及严格 codec。

Gate：

- frozen/strict/non-finite/unknown-field negative tests；
- payload/envelope 分离；
- schema major/minor rejection；
- condition tri-state truth table；
- 不 import TileLang、CUDA 或 tests。

### B1：Scanner registry 与四类强事实 scanner（已完成）

先实现 semantic handler、physical extractor registry、ArtifactPatternProvider、permanent test claim scanner。

Gate：

- real Stage A repo observation 与 catalog 对账；
- 注入 unregistered handler/provider/test claim 能稳定报告；
- scanner authority 重复与 payload 冲突 fail-close；
- handler/extractor inspection 不建立第二份 registry；
- artifact scanner 能发现剩余裸 pattern candidate，但不自动注册。

### B2：Diagnostic、symbol、projector、legacy 与 upstream scanner（bounded implementation accepted）

实现 bounded AST/source scan 和 source-locator verification。

Gate：

- production emission 与 test expectation 分开；
- catalog-critical diagnostics 完整闭包，其他 error diagnostics 形成 Stage D debt inventory；
- 动态 code/alias/parse failure 明确 unresolved；
- scheduling-critical projector references 闭合；
- legacy ref inventory 可重现但不触发删除；
- pinned TileLang revision/path/symbol 全部验证。

### B3：Reconciliation 与 compatibility manifest（已完成）

实现中心 policy、manifest capture/load 和 structural diff。

Gate：

- observed-unowned、declared-unobserved、ambiguous、drift、scanner-failed 负例；
- required scanner 非 complete 时禁止 publish；
- 同 revision 连续 capture byte-for-byte identical；
- 固定 v0.1.12 manifest fixture 与 digest；
- manifest tamper、catalog digest mismatch、unknown major 拒绝。

### B4：Generated docs（已完成）

实现两份 Markdown renderer 和 `--check`。

Gate：

- 两次生成完全相同；
- 人工篡改 generated file 后 `--check` 失败；
- docs 中每个 surface/rule/test/gate ID 均来自 manifest/catalog；
- 不包含时间、主机、临时路径或手写计数。

### B5：全仓与安装态 Gate（已完成）

- catalog completeness 继续零 issue；
- Stage A snapshot digest 不发生非预期变化；
- 全仓测试通过；
- wheel 安装态能 capture adapter-only inventory、load manifest、运行 docs `--check`；
- public package exports 不因 inventory 内部类型意外扩大；
- inventory 不进入普通 `profile(...)` 路径。

### B6：H200 非回归与独立审计（已完成）

实际在 183 的 H200 与固定 TileOps source snapshot 上完成；101 fallback 未使用：

- GEMM Phase 1–3 fresh-compile gate；
- persistent Attention Phase 1–3 fresh-compile gate；
- graph counts、diagnostics 和 source structure 与 Stage A 基线一致；
- inventory/manifest 工具本身不要求 GPU。

每个阶段完成后先过对应 gate，再开启全新只读审计 session；FAIL 后修复并使用新的 session 复审，直至明确
`CODE PASS`。

## 14. 测试矩阵

| 维度 | 正向 | 负向 |
|---|---|---|
| observation codec | stable roundtrip | unknown field/type/non-finite |
| scanner registry | unique builtin scanners | duplicate authority/scope |
| semantic handler | six real handlers | removed/unregistered/duplicate handler |
| artifact provider | real provider payload | naked pattern/provider metadata drift |
| diagnostic | catalog-critical error owner exactly one | critical zero/multi-owner；unscoped debt；dynamic code |
| test claim | descriptor/decorator/discovery match | unregistered/skipped/stale expectation |
| symbol/projector | import and bounded reference | missing symbol/unresolved alias |
| upstream source | pinned revision and locator | wrong revision/missing symbol |
| reconciliation | zero-error baseline | all seven mismatch statuses |
| manifest | repeat capture deterministic | digest/schema/catalog mismatch |
| docs | regeneration identical | checked-in file stale |
| wheel | installed capture/load/check | source-tree fallback prohibited |
| H200 | GEMM + Attention Phase 1–3 | existing postconditions remain fail-closed |

## 15. Stage B 验收标准

- [x] 所有 inventory/manifest metadata 为 frozen、strict、versioned；
- [x] required scanner scope 明确，失败不会变成空 inventory；
- [x] 六个 semantic handlers、默认 physical extractors、所有 `ArtifactPatternProvider`、known fingerprint families
  有唯一 owner；
- [x] catalog-critical diagnostics、critical projectors、permanent tests 形成闭包；其他 error diagnostics 进入
  Stage D debt inventory；
- [x] legacy references 可审计但没有发生删除或路由修改；
- [x] pinned TileLang v0.1.12 source locators 验证通过；
- [x] 一次权威 PUBLISHED capture 与两次零扫描 replay 的 payload/digest 相同；
- [x] structural diff 能稳定报告 added/removed/changed；
- [x] 两份 generated Markdown 与 manifest/catalog 一致；
- [x] 本地、wheel、GEMM/Attention H200 gates 不回归；
- [x] B6 独立审计与 B0–B6 汇总审计均明确 `CODE PASS`。

B2 没有被表述为通用 Python 解释器，也没有取得无限语义边界上的独立 `CODE PASS`。最后一轮已知 blocker
已经修复；descriptor、动态 mutation、跨模块 alias 等剩余边界继续 fail-closed 为 unresolved/partial，并作为
Stage C/D 的增量输入，而不是阻塞已经闭合的固定 revision compatibility profile。

## 16. 已完成审阅的问题

以下问题已经经过设计审计、分阶段实现审计和最终汇总审计；结论体现在本文冻结合同与实际 gate 中。保留问题
列表是为了追溯设计决策，不表示 Stage B 仍等待设计验收。

1. Inventory、catalog 和 compatibility manifest 三层边界是否足够严格？
2. 单独的 inventory/manifest schema 版本是否必要，还是应与 catalog schema 共用？
3. “exclusive provider 才做反向闭包”的原则是否同样适用于 inventory reconciliation？
4. diagnostic scanner 的 emission/expectation 分离是否足够保守？
5. bounded projector reference scan 是否会产生无法接受的 false negative？
6. 正式 manifest 的两步 commit 发布方式是否可接受？
7. Stage B 是否应包含 tri-state condition evaluator，还是延后到 Stage C？
8. generated docs 固定为两份、compatibility 状态并入 surface matrix 是否合理？

# Middle-IR Analysis Pass Architecture

Date: 2026-10-21. Status: independently reviewed design (PASS for the current
entry/P0a/P0b milestone), with the staged entry implemented. Later checkpoints require
their own implementation-plan and code reviews.

Design revision (2026-10-21): section 11 specifies separate context and workload
interpreters over shared scoped expressions. It supersedes the coarse B/C plan
in section 10 and clarifies the proposed P0/P1 boundary in section 3. Section 11
passed independent architecture review after ownership and per-metric collective
accounting were clarified. It is not an implementation or coverage claim; each
implementation slice still requires its detailed plan/code reviews.

Current implementation priority: **entry and recursive structure only**. Complete
the structure-stage wiring, reports and fixed-catalog scan before advancing to
operation/work extraction, dependency resolution or Program conversion. See
sections 6 and 8 for the staged acceptance contract. Structure-stage completion
does not imply latency availability.

Implementation checkpoint (2026-10-21): the P0 foundation is implemented in
`semantics/structure_pass.py`, reusing the single recursive visitor through an
explicit `structure_only` contract. Public API, CLI, examples and catalog tools
accept `stop_after="structure"` / `--stop-after structure` and return before
operation/work extraction, residency or TileSight loading.
`analyze_structure(statement, context)` returns `StructureResult`;
`structure_report(result)` serializes both trees and contextual limitations.
No operation facts, dependency solve or TileSight analysis runs in this mode.
Raw tree/source IDs survive domain splitting; report occurrence paths identify
individual normalized instances. Unknown scope descendants retain syntax with
unknown context. `tl.assume` is retained without asserting it true. Symbols whose
effective range is unavailable are not assigned fabricated trip counts.

Independent static review passed for this bounded implementation. Native r4
focused/recursive regressions: 225 passed in 47.27 seconds. The preceding r3 run,
including the existing public-entry regressions: 238 passed in 244.28 seconds.
These are different selections/revisions, not additive test counts. Results are
preserved on tileops-jp at
`/data/home/ang.gao/development/structure-p0-r4.nrbud4/test-artifacts`
(r3 sibling: `structure-p0-r3.eoO0xR`).

The staged-entry slice passed independent code review after fixing attempt
identity checks, detached report snapshots, and output-failure classification.
Its final native checkpoint is `structure-entry-r3.J86Oxu`: 78 targeted tests
passed in 18.69 seconds. The real catalog case `abs-regcopy-bf16-67108864`
completed capture in 0.245 seconds and P0 in 0.094 seconds, retaining all 14
source nodes with complete contextual coverage. JSON, Markdown and HTML were
produced; all later passes were explicitly `not_run/requested_stage_stop`.
The fixed 273-case structure-only scan finished in that checkpoint's
`full-scan` directory (four workers, 300-second per-case timeout). Results and
the remaining P0/entry issues are recorded in section 9. This is not acceptance
of full contextual coverage or of any downstream semantic/latency pass.

| Example | Raw nodes | Missing source nodes | Structure time (s), excluding capture | Context coverage |
| --- | ---: | ---: | ---: | --- |
| GEMM | 53 | 0 | 0.408 | Limited: slot-selection predicates retained symbolically |
| GQA | 229 | 0 | 1.148 | Complete under the supplied shape bindings |
| GELU | 14 | 0 | 0.074 | Complete |
| Sum | 17 | 0 | 0.084 | Complete |

GEMM and GQA have recognized thread partitions; these counts are not actor
counts or proof of WS dependency closure. Unmarked thread partitions remain
WS candidates rather than being labeled WS solely from thread dependence.
Unknown operation meaning is intentionally outside P0 coverage. The tree
fixtures check actual ranges, lexical state, branch retention and source
attribution; raw node counts alone are not acceptance proof.

This design supersedes the incremental access-expansion order in
`on-chip-selected-read-plan.md` after its completed A1 slice. Preserve that slice
and its evidence; do not continue A2-A4 as isolated refusal fixes. The objective
is one maintainable semantic pipeline, with explicit pass boundaries and
retirement of competing interpretations. This is not another analysis route.

## 1. Decisions

P0 resolves structural context, not merely workload variables. Supplied shape
and configuration values, scalar bindings, CTA/thread domains and enclosing
loop context are propagated during recursion, because inner bounds and
predicates depend on them. The current loop's iteration variable remains
symbolic in its own scope. Context normalization is the final P0 product, not
a separate global substitution performed after traversal. P1 subsequently
combines operation meaning with these contexts to determine work; P2 resolves
address overlap and relative-iteration dependencies. Unknown ranges and values
remain symbolic and are recorded rather than assigned guessed values.

- Build structure directly from the selected Middle IR. Do not recover it from
  printed TIR or from flattened operation lists.
- Extract operation meaning, work, accesses and synchronization observations
  before resolving inter-operation data dependencies.
- Separate access quantity from overlap precision. A scalar access remains one
  element per execution even if its address cannot be compared with another.
- Treat unresolved address overlap as possible overlap, adding conservative
  dependencies in the applicable source order. Do not make exact address solving
  a prerequisite for known work or kernel analysis.
- Dependency analysis owns region versions and cross-iteration relationships.
  Target conversion consumes these decisions; it must not decide them again.
- Keep the official TileSight Program/analyze entry. Do not introduce a second
  PeriodicDAG construction path, a high-IR fallback, or a new cost model.
- Preserve source identity and limitations through model, joint and reports.
  No `all_gaps_empty` admission rule is introduced.

## 2. Current call chain and responsibility conflicts

The following are existing functions, inspected at the current working tree
based on `ea43e70` plus the reviewed gate and selected-access changes:

```text
api.profile_request
  capture.capture -> Capture.planned, Capture.device
  translate.translate
    analyze._Walker initialization -> structure.extract_structure
    source_input.collect_source
      recursive.interpret + VocabularyAdapter scope/binding/leaf callbacks
        _Walker operation methods + materialization
    queue_input.interpret_queues
    ordinary_input.interpret_ordinary -> _aggregate_source
    ordinary_input.aggregate_element_work -> _aggregate_source again
    recursive_program.lower_program -> RecursiveProgramInput.prepare
      program.prepare_program
        _structure / _apply_splits / _mark_carried / _ssa
  api.builder -> emit.emit_program
    official Builder calls -> Program
    protocols.supplement
    ordinary_projection.project_ordinary / product_bindings.bind_operands
  residency.solve_residency
  backend.estimate -> backend.analyze -> TileSight analyze
```

| Current owner | Mixed responsibilities | Required change |
| --- | --- | --- |
| `_Walker` / `VocabularyAdapter` | Source expression semantics, target-shaped buffers, full-access conditions and scalar-work extraction | Extract source facts independently of target representability |
| `AccessFact` producers / `materialization` | Known element counts can be blocked by exact footprint or target shape | Retain count and symbolic address separately; map later |
| `ordinary_input._aggregate_source` | Work counting, aggregation and interchange checks participate in dependency and target paths | Count once in P1; decide legal reordering in P2 without changing counts |
| `program._mark_carried/_ssa/_incoming_accesses` | Rediscover writer/version relationships from target-oriented lists | Consume authoritative dependency/version results instead |
| `protocols.supplement` and projection modules | Source synchronization reasoning and target endpoint attachment coexist | Separate source relation resolution from attachment to emitted endpoint IDs |
| `recursive_program.lower_program` | Structural projection, validation, counting ownership and live-product reconstruction | Consume a stable semantic artifact and an already resolved relation artifact |

The existing recursive context, region operations, barrier/queue logic and
official emitter are reusable. This is a responsibility refactor, not deletion
of all implemented algorithms and tests.

## 3. Target passes and public boundaries

The names below are **proposed internal interfaces**, not claims about current
callable functions. Public `profile_request` and example/tool entry points stay
stable. Pass results are frozen snapshots; later passes do not mutate earlier
facts. Multiple passes may traverse the same tree. Context and workload have
separate interpreters and results. They share expression representation and
primitive substitution/simplification, not an unrestricted evaluator or a
single policy for eliminating variables. P1 consumes the contexts built by P0;
it must not rebuild binding or branch semantics from source statements.

```python
# P0a: syntax only; the existing function can be retained.
extract_structure(statement) -> StatementNode

# P0b: structure/context only; no operation eligibility or target construction.
normalize_structure(tree, bindings) -> StructureResult

# P1: operation facts and work, preserving original execution order.
extract_semantics(structure, vocabulary) -> SemanticKernel

# P2: no operation recounting and no target Builder access.
resolve_dependencies(semantic, policy) -> DependencyResult

# Parallel input: launch/device facts, not a data-dependency pass.
build_environment(capture, semantic, options) -> ExecutionEnvironment

# P3: explicit representation choices, not source reinterpretation.
lower_to_program(semantic, dependencies, environment, sight) -> EmittedProgram

# P4: existing official analysis adapter.
backend.analyze(ts, emitted.program, arch, context=..., ii_mode=...) -> result
```

```text
Middle IR -> StatementNode -> StructureResult -> SemanticKernel -> DependencyResult
                                 |                   |
Capture.device -> ExecutionEnvironment                |
                                 +---------+---------+
                                           v
                               official Program conversion
                                           v
                                    TileSight analyze
```

### P0. Structural extraction

**Input:** `Capture.planned.body`. **Owner:** `structure.py`.

**Output:** existing `StatementNode` with ordered child roles and original
`SourceRef`: sequence, loop, branch, binding, block, attribute, store and call.
Keep loop headers, predicates, thread attributes and raw operands. This pass
does not choose branches, count work, resolve memory writers, or allocate
target buffers. Unknown calls still have nodes.

P0b uses the existing context engine to normalize structure: sequence order,
lexical bindings, loop axes/ranges, conditional activation and thread-domain
partitions. Thread-dependent branches are not automatically called WS. Record
general participant partitions first, then WS composition classification with
its reason; distinguish `identified`, `absent`, `unresolved` and `unsupported
composition`. Preserve every role/loop even when the existing joint-WS consumer
cannot compose it.

Resolve only available bindings and supported structural expressions. Retain
symbolic loop coordinates and data-dependent predicates. A value affected by
an uninterpreted operation is unknown, not the stale pre-operation value. Do not
run the old full semantic walker with an empty leaf callback to manufacture
contexts. P1 consumes these immutable definitions and domains; it cannot refine
P0 bindings, branch activation or loop domains. If additional supplied inputs
or supported scalar semantics permit refinement, the unique context owner must
produce an explicit new P0 revision before dependent passes are rerun. This is
not an implicit P1 fallback or a second context parser.

### P1. Operation and work extraction

**Input:** accepted structure/context result and operation vocabulary. Input
bindings have already been captured by P0; P1 does not rehydrate control values.

**Reuse:** definition identity, captured expressions, domain measurement,
operation counting and the source-call registry. Extract reusable operation
methods from `_Walker`; do not retain its old structural visitor or invoke
`recursive.interpret` to reconstruct contexts as an alternate parser.

Traversal order follows the accepted tree. Bindings, activation predicates and
symbolic coordinates are consumed from its snapshots. P1 interprets operation
values/access formulas and work, but does not resolve structural control state
again. Unavailable P0 values remain unavailable to consumers; neither P1 nor
the memory-hazard pass substitutes stale control values. Operation-value
semantics added in P1 do not retrospectively change the P0 result.

The leaf interpreter records operation kind/options, evaluation identity,
per-execution work, accesses and sync observations. A pure captured read has a
value-definition identity at its evaluation point, not an alias of mutable
storage and not an invented timed copy. Reuse of the value does not reevaluate
its expression. P2 subsequently connects its memory version and dependencies.

Compute work quantities **once**, retaining original element occurrences, axes
and execution order. Counting element work does not authorize loop interchange
or statement-major tile execution: the current `interchange_gaps` checks depend
on RAW/WAR/WAW and domain injectivity. P2 decides legal aggregation, interchange
or conservative serialization; P3 encodes that decision without recounting work.
Temporal loops stay in the execution tree; their trip counts are not multiplied
into per-iteration operation work. P2 and P3 consume the same P1 inventory.

Work quantities use their own dimensions:

| Quantity | Source | Independence requirement |
| --- | --- | --- |
| Compute operations | Operator semantics and active element count | Does not require a reaching writer |
| Executed access elements/bytes | Full region, scalar, or partial region extent, times actual executions and dtype size | Does not require exact address overlap or unique footprint |
| Unique address footprint | Address image, when computable | Optional precision; unknown footprint does not erase known access volume |
| Loop repetition | Symbolic/known trip count and selected scope | Not counted again in both operation work and loop representation |
| Cache transactions/hit rates | Later cache/runtime analysis | Not equated to source scalar access count |

For `S[f(i)]`, one scalar per active execution is known even if `f` cannot be
inverted. For a copy, region extents determine transfer size. Missing dynamic
extents or unknown operation semantics are different from uncertain overlap:
retain the expressions and quantity-specific limitation, not a zero count or a
fabricated maximum. Nonrectangular predicates remain part of the active domain;
do not silently count the surrounding rectangle as exact work.

### P2. Dependency and version resolution

**Input:** immutable `SemanticKernel`. **Output:** `DependencyResult`.

Reuse `regions`, `sequence`, `choices`, `loops`, `temporal` and participant
handling; separate their work-aggregation callers. Ordinary structures use one
region-state transfer over the semantic tree:

1. Identify storage/view and execution ownership. A private array's address is
   conceptually `(thread_owner, indices)`, not a register physical layout.
2. Compare access regions: `disjoint`, `overlap`, or `may_overlap`.
3. For relevant ordered read/write pairs, emit RAW/WAR/WAW. Read/read is not a
   data hazard. A `may_overlap` relationship adds a conservative dependency,
   with its reason, without changing either operation's work.
4. Definite writes replace only definitely covered writer regions. Possible
   writes add possible writers without killing older versions. Keep reader
   frontiers required for WAR. The may-access envelope is not a must-write set.
5. Branches preserve predicates and conditional exits; mutually exclusive arms
   are not forced into an artificial execution sequence. Loop entry/body/exit
   use the same region-state rules with relative iteration coordinates.

Whole, scalar, rectangular, diagonal/indexed and private accesses share these
rules. Precise geometry is an optimization of the same resolver, not a separate
eligibility path per expression family. A diagonal may remain indexed; if exact
intersection is unavailable, retain a conservative relation rather than replace
the diagonal with a dense write that kills untouched values.

Addresses invariant in a loop can still have loop-carried versions. Addresses
depending on `k` remain symbolic. For unknown overlap, source order constrains
which iteration pairs are candidates; do not guess distance 0 or 1. Retain a
relative-distance family until target projection. Where necessary, an ordinary
loop may use explicit conservative serialization preserving source order; that
is a labeled scheduling approximation, not more work. Do not serially flatten
WS roles or order concurrent roles by their textual order.

The recursive API is one state transfer, not separate parsers for nesting,
sequence and branches. Proposed helper responsibilities are:

```python
resolve_node(node, entry_state, scope) -> ScopeSummary
compare_regions(left, right, scope) -> RegionRelation
apply_access(access, state, scope) -> AccessTransfer
join_branch_exits(predicate, alternatives) -> ConditionalState
summarize_loop(axis, entry_state, body_summary) -> LoopSummary
resolve_barrier_handoffs(sync_events, role_summaries) -> SyncRelations
```

`ScopeSummary` contains entry requirements, conditional exit frontiers,
relationships and local issues. A sequence feeds each child's exit into the
next child. Alternative branches start from the same entry state and merge
conditional exits. A loop summarizes the body with symbolic iteration
coordinates and carries the exit state to the next iteration; it does not treat
the body as one unconditional overwrite. WS roles start from their applicable
entry state and are joined through barrier relationships, not by feeding one
role's exit into another. These helpers operate on P1 facts only.

WS cross-role handoffs remain barrier-driven under the agreed single-loop per
role / matching normalized trip-count boundary. Reuse barrier identity, element
address, slot/generation, initial state and contributions from all actors.
Queues and explicit waits retain their existing identities. Within each ordinary
role scope, data hazards and explicit blocking still apply. No register-layout
analysis, copied compiler pipeline, or reverse device-IR attribution is added.

### P3. Official Program conversion

**Input:** operations/work, relations/versions, environment. **Owner:** target
conversion modules and `emit.py`.

Construct official buffers, operations, loops, actor orders and relation inputs.
Use one `OperationId -> emitted operation endpoints` map, including one-to-many
lowerings. All edges are decided in P2; source relations use source operation
IDs and explicit source/target event kinds decided in P2, then this pass attaches
the corresponding target endpoints. P3 must not decide issue versus completion.
Endpoint
attachment after emission is necessary, but is not another semantic analysis.

Logical operand names/versions are generated from P2's value and region
ownership, not inferred anew from whole-buffer lists. Selected writes preserve
the untouched regions. Partial/diagonal write geometry cannot be replaced by a
full allocation write merely because the official buffer is full-sized.

Target-created casts/copies must be identified as either existing source work
or a documented representation requirement; prevent duplicate source work.
Retain mapping/source attribution when tile operations split or combine.

Official automatic dependencies may supplement supplied constraints. Deduplicate
only identical endpoint/event/scope/applicability/axis relations, including guards,
thread selections and endpoint iteration domains. Different guarded regions must
not be dropped unless their union is represented exactly. Never delete a supplied
ordering merely because operand renaming hid the physical reuse. If a source
relationship is enforced by official sequential structure, record that choice
instead of manufacturing a duplicate edge.

Unknown overlap is handled conservatively in P2. If P3 cannot encode a relation
family, report that specific backend representation limitation and the affected
scope; do not claim it is an address-parser failure. Establish legal conservative
projection in tests before calling it supported. Existing constructible qualified
predictions remain allowed, with omitted semantics visible; no all-gaps gate.

The current `ordinary_projection` verifies existing structural coverage rather
than adding all proposed edges. Extending it to consume P2 relationships is
future P3 implementation work, not an already supported capability.

### P4. Analysis and reporting

Keep existing architecture/residency, `backend.estimate/analyze`, cache binding
and model/joint report orchestration. Runtime feedback updates eligible measured
quantities/context, not the semantic tree or data-dependency decisions.

Reports consume the same P1/P2 artifacts even when target output is incomplete.
Separate unknown operation/work, conservative dependencies, target conversion
limitations and backend failures. A conservative edge is a modeling choice, not
an unresolved source operation. A returned latency need not imply all source
semantics were represented.

## 4. Core contracts

These are schematic field definitions for the new boundaries, not Python code
to paste verbatim. Prefer adapting the existing classes rather than retaining
parallel old/new registries.

```python
OperationId = (invocation_id, product_ordinal)  # not a printed name

StructureResult:
    raw_root: StatementNode
    normalized_root: StructureNode          # ordered children and context refs
    contexts: Mapping[ContextId, StructuralContext]
    origins: Mapping[NodeId, tuple[SourceRef, ...]]
    transformations: tuple[StructureTransformation, ...]
    issues: tuple[InterpretationGap, ...]
    traversal: TraversalCoverage            # visited, retained, not traversed

SemanticKernel:
    root: RecursiveNode                     # ordered scopes, roles, activation
    operations: Mapping[OperationId, OperationFacts]
    storages: Mapping[StorageId, SourceBuffer]
    values: Mapping[ValueId, ValueDefinition]
    sync_events: tuple[SyncEffect, ...]
    launch_facts: LaunchFacts
    issues: tuple[InterpretationGap, ...]

OperationFacts:
    id: OperationId
    source: SourceRef
    kind: str
    attrs: OperationAttributes              # dtype, GEMM transpose, copy options
    domain: EffectiveDomain
    work: tuple[WorkMeasure, ...]           # quantities with units/basis + consumed axes
    accesses: tuple[AccessFact, ...]
    value_uses: tuple[ValueUse, ...]         # use ID, value ID, operand position

AccessFact:                                 # evolve existing class
    storage: SourceBuffer                   # allocation/view identity, dtype
    value: ValueId | None
    mode: read | write
    indices: tuple[SymbolicExpr, ...]
    extents: tuple[SymbolicExpr, ...]
    participation: ParticipationDomain
    executed_elements: Quantity             # known or symbolic; not footprint
    footprint_elements: Quantity | None
    source: SourceRef

DependencyResult:
    relations: tuple[DataDependency | ValueDependency | SyncRelation, ...]
    versions: RegionVersionState            # existing frontier/state family
    value_bindings: Mapping[ValueUseId, VersionSelection]
    issues: tuple[InterpretationGap, ...]

DataDependency:                             # extend existing class
    source, target: AccessOccurrence
    kind: RAW | WAR | WAW
    source_event, target_event: EventKind   # issue/start/completion as applicable
    scope: ScopeId
    applicability: RelationDomain          # guards, selections, endpoint domains
    iteration_relation: AxisRelation | RelativeDistanceFamily
    certainty: exact | conservative
    reason: str

ValueDependency:
    definition: ValueDefinitionId
    use: ValueUseId                         # exact consumer and operand position
    source_event, target_event: EventKind
    applicability: RelationDomain
    iteration_relation: AxisRelation | RelativeDistanceFamily

EmittedProgram:                             # retain existing class
    program: OfficialProgram
    operation_endpoints: Mapping[OperationId, tuple[TargetEndpoint, ...]]
    relation_consumption: tuple[RelationConsumption, ...]
    source_limitations: tuple[Issue, ...]
```

`RelativeDistanceFamily` denotes a scoped symbolic/range relation, not an
unbounded collection of materialized iterations. The existing `AxisRelation`
and occurrence types should supply it where possible. `Quantity` is a known or
symbolic value with units/basis and a local missing-input reason, not a second
expression solver. A count is never derived from a conservative region envelope.

### Existing classes and their final owners

| Existing classes | Owner and action |
| --- | --- |
| `StatementNode`, `SourceRef` | P0a; retain |
| `RecursiveNode`, `ExecutionAxis`, `EffectiveDomain`, `DomainMeasure` | Reuse structural/context fields in P0b; P1 adds semantic quantities; remove downstream reinterpretation |
| `WorkMeasure`, `SourceBuffer`, `ParticipationDomain`, `AccessFact`, `CallFacts` | P1; separate raw/symbolic access facts from optional target projections |
| `ProducedDefinition`, `DefinitionValueUse`, `MaterializedValue` | P1 identity/evaluation; move memory-version decisions to P2, target buffer allocation to P3 |
| `SourceInput`, `AggregatedSource`, event collector snapshots | Consolidate as implementation of `SemanticKernel`; do not keep three authoritative operation inventories |
| `TileRegion`, `RegionRelation`, `AllocationFrontier`, `SequenceState`, `DataDependency` | P2; extend uncertain-overlap handling without all-candidate global search |
| Barrier/queue declaration, contribution and generation records | P1 observations, P2 resolved relationships; source-to-target IDs only in P3 |
| `Op`, `Buf`, `Slice`, `LoopN`, neutral `Program` | P3 representation classes; no requirement for P1 to construct them successfully |
| `EmittedProgram`, endpoint/source bindings | P3 output; retain attribution and reports |

## 5. Module organization and retirement

Do not reorganize every file before the pass contracts are exercised. Target
organization is small and follows the ownership above:

```text
semantics/
  structure.py               # P0 syntax tree
  context.py, operations.py   # shared expression engine and operation registry
  extraction.py              # P1 public pass; extracted source-only vocabulary
  materialization.py         # definition-time evaluation and uses only
  accesses.py                # source access/count normalization, no target gate
  dependencies/              # P2 region/order/barrier/queue resolution
  target.py                  # P3 maps, versions, representation decisions
  emission.py                # P3 endpoint attachment and attribution
  contracts/                 # only split when migrating owners; no duplicate classes
    structure.py
    semantic.py
    dependency.py
    target.py
translate.py                 # explicit pass orchestration
emit.py                      # official Builder calls
backend.py                   # official analyze and result combination
```

Required retirement in the same migration slices:

1. Remove `_Walker`'s target-buffer/full-access prerequisites from semantic
   extraction. Delete obsolete visitor methods once no production/test caller
   needs them; move retained numerical helpers to their owner.
2. Replace `VocabularyAdapter`'s general rectangle eligibility with actual
   domain facts and quantity handling. Do not replace it with another global
   "semantic completeness" condition.
3. Count work once in P1; keep order-changing aggregation decisions in P2 and
   encode them in P3. Retire duplicate counting, not dependence-sensitive checks.
4. Remove writer decisions from `_mark_carried`, `_ssa`, `_incoming_accesses`
   after P2 supplies versions. Keep only necessary naming/target encoding in P3.
5. Split protocol source resolution from emitted endpoint matching; preserve
   tested WS/queue behavior and compiler-plan attribution during the move.
6. Retire the legacy target-shaped operation inventory after all consumers use
   the same semantic IDs. No fallback to the old pass on an unsupported case.
7. Migrate tests to semantic obligations, not assertions that partial accesses
   must be rejected. Remove only tests of retired behavior, not counterexamples.

Temporary migration imports may re-export the same class identity, but they
must have a named removal step. Do not retain compatibility implementations,
independent parsers or shadow-analysis paths.

## 6. Migration and acceptance checkpoints

Each implementation checkpoint requires plan review, code review and a separate
commit when authorized. This document does not authorize a wholesale rewrite
before the contracts are agreed.

1. **Contract checkpoint:** agree this layer/interface inventory and conservative
   overlap policy. Freeze the current working snapshot, including uncommitted A1
   and gate changes, without overwriting unrelated local work. This turn changes
   documentation only; no baseline reset or commit is implied.
2. **Structure checkpoint (current milestone):** implement section 6.1, wire the
   entry to stop after P0b, emit stage reports, and run the unchanged whole catalog.
   Review the stage ledger before starting P1. No dependency/Program/latency
   requirement may prevent this scan from reporting the captured structure.
3. **P1 checkpoint (deferred):** produce the semantic tree and counts without target-shaped
   buffers. Use current examples plus partial/scalar/diagonal/private accesses.
   Existing known work survives intentionally unresolved overlap. Definition
   evaluation/uses preserve identity and count once. Keep old public behavior
   until the single new chain is ready; do not add a user-selectable second path.
4. **P2 checkpoint (deferred):** consume P1 read-only; exact disjoint vs overlap vs unknown,
   RAW/WAR/WAW, partial overwrites, conditional exits, nested-loop summaries and
   invariant/relative addresses. Test WS barrier handoff separately from ordinary
   ordering. P1 work digests must be identical before and after P2.
5. **P3 checkpoint (deferred):** wire the public path to these artifacts, map source IDs to
   actual official operands/endpoints, remove competing legacy decisions in the
   same patch. Trace all source/target work changes; do not silently update
   timing/work baselines to accept a regression.
6. **Product checkpoint (deferred):** four primary examples, JSON/HTML/CSV/Perfetto, model
   and matched-observation joint flows; precise limitations remain visible. Run
   the fixed catalog to reconcile exact case transitions. Backend failures and
   multi-kernel intake remain separate from source dependency precision.

### 6.1 Immediate milestone: entry and recursive structure

Implement in this order, with independent plan/code review at the relevant
checkpoints. This is the only active implementation scope:

1. **Extract the reusable structure boundary.** Inventory and reuse
   `structure.extract_structure`, recursive child traversal, source identity and
   context helpers. Remove the dependency on `_Walker` initialization for a
   structure-only request. Do not run operation materialization, access eligibility,
   ordinary/queue dependency solvers, Program preparation or TileSight analysis.
2. **Normalize structure without losing syntax.** Produce `StructureResult` with
   ordered sequences, nested loop axes/ranges, branch alternatives, bindings,
   thread partitions and WS classification. Keep unresolved branches and unknown
   calls as explicit nodes. Preserve child traversal for unfamiliar wrappers when
   available; report any unvisited region otherwise. Simplification has an origin
   map and reason, not silent node deletion. Retaining an unknown wrapper's
   children does not authorize propagation of known context through unrecognized
   scope semantics; test and report that distinction.
3. **Wire entry and reporting.** Add a staged execution option to the shared
   request/runner, provisionally `stop_after="structure"`, not a separate model
   implementation. Examples and catalog tools use the same capture and P0 path.
   Stage stop is intentional completion, not an interruption or a failed latency
   prediction. Actual CLI spelling must be documented and tested when implemented.
   The default full path remains usable while downstream migration is deferred.
4. **Validate focused structures and four examples.** Test sequence/branch/loop
   nesting, lexical shadowing, symbolic bounds, unknown leaves, thread partitions,
   WS and non-WS reductions. Check GEMM, GQA, GELU and Sum trees/reports without
   requiring timing. Verify the structure-only entry never invokes downstream
   semantic/target/backend functions. Keep the existing full-path smoke checks
   to detect accidental regressions, not as proof of new downstream capabilities.
5. **Run the fixed whole catalog at this boundary.** Keep all 273 case identities
   and TileOps revision `ec7637d9bc886aceb861a4c99782ac9b42c614cf`. Record adapter,
   TileLang and configuration revisions, input/catalog hashes and elapsed time.
   Generate per-case entry/P0 reports and one Markdown/JSON ledger. No NCU/CUPTI
   recollection or GPU kernel execution is required by this stage. Capture may
   still run configured lowering; report capture failures independently.
6. **Reconcile, review, then decide to advance.** Resolve recursive traversal and
   structural normalization defects found by this scan, with code review, then
   rerun affected cases and a final fixed-catalog structure scan. Present remaining
   capture/structural limitations explicitly. Do not advance to P1 merely because
   all processes exited successfully. Obtain checkpoint acceptance before resuming
   operation/work, dependency or target-conversion implementation.

Structure-stage acceptance is not a latency count:

- Every catalog case has an entry outcome and a P0 outcome or explicit
  `not_run` cause. The sum reconciles to the unchanged catalog.
- Every captured source statement occurrence is retained or has a recorded
  normalization/elimination mapping. Untraversed children are visible; a node
  count alone is not proof of correct nesting or order.
- Parent/child roles, order, binding scope, symbolic loop coordinates and thread
  domains are validated by focused expectations. Four example trees are reviewed.
- Unknown operation meaning does not fail tree construction. Unknown structural
  meaning remains an explicit structural limitation, not a claim of full coverage.
- Thread partition and WS classification are separate. A WS composition outside
  the eventual backend boundary still has a traversable, reportable tree.
- Multi-kernel inputs are not composed for latency. If capture exposes multiple
  bodies, report each under a distinct function identity; if the entry cannot
  expose them, record the capture limitation rather than omit the case.
- No unexplained recursive-structure failures or silent losses remain in the
  accepted scope. Unresolved source-dependent conditions can remain symbolic;
  their retention must not be mislabeled as a parser failure or a known branch.
- All nontrivial remaining entry/structure limitations are listed for checkpoint
  review. They cannot be silently waived to proceed to the next layer.

Minimum focused fixtures for the later checkpoints:

- Same buffer, full initialization followed by partial write then full read:
  keep two producer regions; changing alias precision changes edges, not work.
- Scalar or indirect read with unknown overlap: one element per execution,
  conservative dependencies, not allocation-sized traffic.
- Diagonal write: do not kill off-diagonal versions; indexed/conservative
  relationship shares the ordinary resolver.
- Private arrays with two different thread owners: no false cross-thread alias;
  unknown owner relationship may conservatively overlap, not require layout.
- Temporal `S[k]`, `S[k-1]`, invariant `S[:]`, and ring `S[k % stages]`:
  preserve relative coordinates and source order without unrolling the grid.
- Branch-dependent bindings and work: no duplicate evaluation, no sum of
  mutually exclusive work mislabeled as an exact executed total.
- Unknown operation: keep its occurrence/diagnostic and independently known
  operations; do not infer unknown operand directions or fabricated work.
- P3 cannot call P1's source visitor or P2's writer-selection routines; P2 cannot
  allocate target buffers or modify work. These are architectural test boundaries,
  not new runtime gates.

## 7. Capability boundary after restructuring

Source syntax retention, recognized operation/work extraction, dependency
precision, official representation, and timing availability are distinct axes.
The boundary becomes explainable by the pass that actually lacks an input or
consumer. "Addresses may overlap" is a supported conservative dependency mode,
not an unsupported kernel. Unknown operation semantics, unavailable execution
counts and unavailable backend encodings remain explicitly different issues.

The agreed WS composition limit and multi-kernel scope are unchanged. No claim
of full catalog latency coverage follows from this design alone.

## 8. Per-pass artifacts and reports

Every completed pass publishes its stable result plus a stage report. Reports
serialize the pass result; they do not traverse source IR again or reinterpret
semantics. One common renderer produces readable Markdown/HTML from stage JSON.
The immediate milestone requires JSON and readable Markdown; reuse HTML support
where available, without making UI work a prerequisite for the structure scan.

Proposed envelope fields:

```python
PassReport:
    schema_version, case_id, input_identity, revisions
    stage, execution_status                 # completed / failed / not_run
    coverage_status                         # complete / limited / unknown
    elapsed_seconds
    artifact, artifact_digest
    counts                                  # stage-specific, explicit denominator
    issues                                  # source node, scope, cause, impact
    unvisited_regions
```

`completed` means the pass returned; it does not mean that every interpretation
is known. A requested stage stop leaves downstream stages `not_run` with reason
`requested_stage_stop`. It never claims that downstream passes succeeded.
Preserve earlier reports if a later pass fails. Report generation must not
depend on a constructed Program, a latency, or target buffer allocation.

| Report | Owned information |
| --- | --- |
| Entry/capture | Selected case/kernel, bindings, selected IR snapshot, source/device identity availability, capture outcome and failure stage |
| P0a syntax | Original ordered tree, node kinds/locations, raw calls and explicit sync syntax, unknown nodes and unvisited children |
| P0b structure | Normalized tree, origin map, loop ranges/axes, predicates, structural bindings, thread partitions and WS classification/reason |
| P1 semantics | Recognized operations and options, per-operation counts and basis, accesses, value uses and sync effects, local interpretation gaps |
| P2 dependencies | Region versions, RAW/WAR/WAW, pure value edges, barrier/queue handoffs, endpoint events, applicability and relative iterations, conservative choices |
| P3 conversion | Source-to-official operation/operand/endpoint mapping, relation consumption and omissions, representation decisions |
| P4 analysis | Resource/cost binding, scheduling, latency and backend limitations |

In the structure-only report, list all operation/call occurrences under their
owning nodes. Workload and resolved synchronization effects are `not_analyzed`,
not zero. The full semantic tree report later enriches the same source IDs with
counts/accesses. Raw explicit-sync occurrences are visible immediately, but a
barrier's generation and dependency closure are P2 results. Thread participants
are not physical resource service times.

Catalog ledger columns are independent: entry, raw tree, normalized structure,
operation/work, dependencies, Program and timing. Keep `failed`, `limited` and
`not_run` distinct; do not collapse them into one kernel success/refusal number.
Reports record limitations for diagnosis and never serve as an all-gaps-empty
runtime admission gate.

## 9. Initial P0 scan triage

The scan uses a frozen implementation; findings are classified before further
parser changes. An issue occurrence is not necessarily a distinct defect, and
inherited context issues can appear on several descendants.

| Finding | Observed example | Interpretation and next investigation |
| --- | --- | --- |
| Non-rectangular or unresolved predicate | Lane-modulo predicates in reductions; boundary conditions in pooling | The branch and its symbolic predicate remain in the tree. Separate retained symbolic execution conditions from genuinely unavailable structure; do not require a rectangular partition merely to keep the branch. |
| Lexical value requires operation semantics | `tl.shfl_xor_sync` in Argmax/Argmin | P0 preserves the binding/call. Determine whether the value controls execution before classifying its unavailable value as a structural limitation. Collective operation semantics belong to P1. |
| Scalar data recurrence | MaxPool `has_nan[0] = has_nan[0] or isnan(val)` | The observed reduction value does not determine the fixed pooling loop bound. Distinguish unavailable result data from unavailable structural context. This is not evidence of an unparsed loop. |
| Capture expects exactly one device kernel | Symmetric Conv2d (two), NDHWC Conv3d (four) | No P0 attempt occurs. Record as an entry/capture boundary, not a recursive-tree failure; multi-kernel scope is unchanged in this milestone. |
| Factory compiles before returning a JIT builder | GatedDeltaNet prefill factories end in `return _func()` | The catalog builder calls the outer factory before `get_tir`. Observed failures occur under a default `sm_50` target, including attempts to run nvcc. Fixing factory acquisition is a separate entry concern; this does not establish an invalid kernel or a P0 failure. |
| Uninterpreted structural annotation | GEMV `reduce_scope` | The annotation and child syntax remain, with unknown child context. Decide the annotation's structural contract rather than dropping the node or adding a kernel-name exception. |
| Context-dependent loop range | Sliding attention uses `max(bx + 1 - max(0, bx * 128 - 1024) // 128, 0)`; grouped MoE uses `(num_blocks + 131) // 132` and `k_iters` | The current `loop_domain_not_constant_in_slice1` path retains the subtree but cannot normalize its execution domain. This is a real P0 contextual-domain gap, not a missing tree node. Preserve symbolic loop coordinates and resolve enclosing context without enumerating the current loop body. |

`missing_sources` compares the extracted raw tree with its normalized tree. A
zero count establishes source-node preservation across this transformation, not
complete operation semantics or proof that every possible TIR node is supported.
Likewise, `structure_limited` currently means that diagnostic records exist; it
is not a count of failed trees. Report actual scope/context gaps, retained
symbolic conditions, and deferred data-value interpretation separately.
`ws_classification=unresolved` can also result from unrelated diagnostics and
must not itself be counted as a WS parsing defect. P1 interprets the operation
and its symbolic result; it is not expected to evaluate runtime input data.

### Final frozen-scan results (2026-10-21)

Base commit: `ea43e705136c3735659e1e27792da090230ceab5` plus the reviewed r3
overlay. `run.json` fingerprints the actual Python sources and catalog; the
base commit alone does not identify the tested implementation. TileOps is fixed
at `ec7637d9bc886aceb861a4c99782ac9b42c614cf`. TileSight revision
`75428c41b7a1127497151a3db4316a1223d342cf` is recorded for environment provenance,
but its model is not invoked in this scan.

| Outcome | Cases |
| --- | ---: |
| Structure completed without diagnostics | 196 |
| Structure completed with diagnostic records | 56 |
| Entry/build/capture did not reach P0 | 21 |
| Total | 273 |
| Structure-stage exceptions | 0 |
| Report-output failures | 0 |
| Raw-to-normalized missing-source cases | 0 |

The scan loop took 882.07 seconds; the detached worker, including its setup,
took 890.16 seconds. All 273 cases have terminal results. No latency was
calculated. The 252 structure results are stage artifacts, not 252 validated
kernel performance predictions.

The 21 entry/capture outcomes comprise 14 multi-device-kernel cases, four
GatedDeltaNet factory cases that lower/compile under `sm_50` before reaching
the requested capture, two GatedDeltaNet factory cases requiring an available
CUDA device, and one DSA WGMMA lowering failure under `sm_90a`. These are not
classified as recursive parser defects or invalid kernels.

Within the 56 diagnostic-bearing results, 19 retain children with unavailable
context: 16 have context-dependent loop ranges and three have uninterpreted
attributes. The remaining 37 have diagnostics without retained unknown-context
subtrees, including symbolic predicates, unavailable lexical data values and
scalar-state interpretation. These groups are triage categories, not assertions
that the latter 37 are all fully resolved. Diagnostic reason counts overlap.

Cases needing the contextual-loop investigation:

```text
attention-nsa-compress-s8192-h16-d128
attention-nsa-topk-s8192-h16-d128
attention-paged-prefill-fp8-q8192-cache8192
attention-paged-prefill-plain-q8192-cache8192
attention-paged-prefill-rope_fwd-q8192-cache8192
attention-sliding-f16-s8192
attention-sliding-varlen-s8192
attention-varlen-s8192
fp8-lightning-indexer
moe-grouped-gemm-tight
shared-expert-dense-down
shared-expert-dense-gate-up
topk-selector
unmapped-gqa-general-prefill-8192
unmapped-gqa-ws-persistent-causal-8192
unmapped-mha-decode-nosplit-8192
```

Attribute cases: `attention-mla-decode-split1-k8192`,
`gemv-smallbatch-m1-n2048-k8192`, `gemv-smallbatch-m2-n2048-k8192`.
The MLA case contains `async_scope`; the two GEMV cases contain `reduce_scope`.

Evidence remains on tileops-jp:
`/data/home/ang.gao/development/structure-entry-r3.J86Oxu/full-scan`.
`coverage.md` is the human-readable per-case ledger; `coverage.json` and
`run.json` hold outcomes and run identity. Each reached case has its stage
report. SFTP report download was denied by JumpServer during this run; the
reports remain on the server. No transfer workaround or permission changes
were attempted.

The next checkpoint remains P0: clarify structural-value diagnostics, preserve
and interpret contextual loop domains, and register structural annotations.
Entry-factory acquisition is tracked separately. Do not advance to P1 or change
kernel fixtures as a shortcut around these findings.

## 10. Diagnostic-bearing P0 recovery plan

Scope approved on 2026-10-21: the 56 diagnostic-bearing results only. The 21
entry/capture outcomes are excluded from fixes and must retain their baseline
records. The 196 clean P0 results and four main examples remain regression
controls. No kernel changes, new fixtures replacing failed catalog cases,
dependency implementation, or timing analysis is part of this work.

### A. Recognized structural annotations (first implementation slice)

Register `reduce_scope` and `async_scope` in one P0 scope contract next to the
structural vocabulary. Both wrap the original body without adding an iteration
axis or selecting a branch. Traverse their body with the current lexical and
execution context, preserve the attribute node and its metadata, and do not
claim their operation or synchronization effects have been resolved.

Source basis in the installed TileLang tree:

- `src/transform/lower_thread_allreduce.cc`, `ThreadAllreduceBuilder::VisitStmt_`:
  `reduce_scope` pushes the `CommReducer`, visits the body, then pops it.
  The body `tvm_thread_allreduce` is processed separately.
- TVM `src/s_tir/transform/inject_software_pipeline.cc` wraps async stage bodies
  with `AttrStmt(..., async_scope, 1, body)`.
- TVM `src/s_tir/transform/inject_ptx_async_copy.cc` treats the attribute as a
  scoped async-copy lowering context, not a branch or loop.

Implementation boundary: extend only the explicit `structure_only` mode of
the existing recursive visitor. The ordinary semantic route keeps its current
behavior until its own later-pass migration. Do not add a second traversal.
For an async scope, do not export potentially written/escaped scalar values as
completed values; invalidate those values at scope exit through the existing
scalar-effects contract. Preserve unrelated bindings and ranges. This is an
unknown completion value, not a reason to retain the whole subtree.
Plan review approved A with explicit exit requirements: compute the normal body
exit and lexical export first, then invalidate only affected buffers still
visible in that exported context. Include first writes, not only entry-tracked
buffers. Preserve existing unknown/escape reasons; do not re-register inner
allocations or rebuild the exit from entry state. Test all four cases.

Tests: both wrappers retain source IDs, nesting, lexical substitutions and thread
domains; unknown attributes still retain unknown context; async scalar writes
cannot falsely choose a downstream branch; no operation/measurement/backend
hooks run; default semantic handling does not silently acquire these new P0
rules. Re-run the two GEMV catalog cases and MLA decode split1, plus the four
main structure examples and existing recursive regressions. Independent plan
review precedes code; independent code review follows native validation.

#### A checkpoint: validated implementation

The independent code review found an additional lexical shape: standalone
`AllocBuffer` declarations within a `SeqStmt`, unlike `SBlock.alloc_buffers`,
were not excluded from the sequence exit. P0 now excludes only direct,
body-less `AllocBuffer` declarations at that normal lexical exit. Nested scopes
own their exits; `DeclBuffer` aliases and external scalar writes are not
excluded. The ordinary semantic route is unchanged.

Validated candidate:
`/data/home/ang.gao/development/structure-scope-a2.Oa71qO/repo`.
Native regression selection (`test_structure_pass`, `test_structure_entry`,
`test_source_scopes`, `test_source_hydration`): **73 passed in 10.25 seconds**,
including the four main example structure tests. The independent reviewer
reproduced the allocation leak on a1, then verified that both scalar and
unknown-value leakage were absent on a2; final A code review: **PASS**.

The three unchanged catalog cases (both small-batch GEMV cases and MLA decode
split1) all report `structure_complete`, with no missing source nodes and no
report failures. Evidence is in the candidate's sibling `catalog-scope`
directory. These are structure-only results, not latency or workload results.
This closes the three attribute cases; the other 53 diagnostic-bearing cases
and the excluded 21 entry/capture cases have not been reclassified by this
checkpoint. A full-catalog reconciliation has not yet been repeated.

### B. Contextual loop domains (next slice)

Separate an exact symbolic loop domain from its optional numeric cardinality.
Keep the current iteration variable symbolic; resolve enclosing configuration,
CTA coordinates, scalar bindings and explicit input values only where available.
Visit the symbolic body once instead of retaining it wholesale because the
range is not constant. Nested scopes inherit symbolic bounds and predicates.
Never publish the exit state of one symbolic iteration as the exit of the full
loop, and preserve the zero-trip alternative when the count is unknown.

Before implementation, specify how symbolic bounds enter `ExecutionAxis` and
`ExpressionContext`, how constant-only helpers are avoided, and how unsupported
data-dependent loop exits remain explicit. Do not enumerate all CTA/iteration
combinations or add case-specific rules. Test nested dependent bounds, nonzero
origins, zero/one/multiple trips, scalar loop exits, WS role boundaries, and all
16 fixed contextual-loop cases. This slice requires its own detailed review.

### C. Structural diagnostics and symbolic values

Keep diagnostics, but identify their owner and impact: structural/context
limitation, retained symbolic condition, or deferred data-value semantics.
Only variables that determine bounds, predicates and thread/CTA structure need
structural evaluation. Calls such as shuffle/random generation and reduction
data do not need a concrete runtime value merely to preserve their operation.
If such a value controls structure, retain its symbolic use and distinguish
unavailable cardinality from an unparsed tree. Do not blanket-ignore diagnostic
strings or mark all unresolved predicates as resolved. WS classification must
depend on relevant thread/role evidence, not arbitrary diagnostic presence.

Acceptance: compare the fixed 56 against r3 without changing their IDs or
inputs; check raw/normalized shape, ranges, predicates, source attribution,
uninterpreted subtrees and report categories. Use the 196 clean results and four
examples for no-regression checks. No claim of 56/56 full interpretation is
made until supported by these checks. The final scan is for reconciliation,
not an opportunity for unreviewed fixes.

## 11. Scoped context and workload interpreters

Status: independent architecture re-review PASS (2026-10-21). The review closed
two issues: conflicting P1 context ownership in section 3, and collective
coverage granularity (per-metric domains and group multiplicity). This approval
is for architecture discussion, not implementation or full-catalog acceptance.
Scope: structure/context
first; workload follows only after the P0 checkpoint and discussion. The 21
entry/capture failures remain excluded. This design is not a new fallback or a
second permanent semantic route. The three A cases and their reviewed lexical
exit fix are retained.

### 11.1 Ownership and order

```text
Capture.planned
  -> extract_structure                 ordered, immutable source tree
  -> normalize_structure               scoped expressions and execution domains
       -> classify_ws_structure        role composition, before operation work
  -> extract_operations                operation facts and per-invocation work
  -> aggregate_work                    recursive summaries for explicit scopes
  -> resolve_dependencies              original coordinates remain available
  -> lower_to_program -> analyze       existing official target path
```

Both interpreters may recursively traverse the tree, but only P0 interprets
lexical scope, conditional activation, thread domains and WS membership. P1
follows these decisions; it does not scan original control flow to make them
again. Work aggregation does not flatten, interchange or schedule operations.
It creates side-table summaries, leaving source and contextual trees intact
for dependency analysis. Total work is not total latency.

### 11.2 Minimal contracts (proposed, not current Python signatures)

Reuse `SourceRef` and `StatementNode`. Source occurrence identity and normalized
occurrence identity remain distinct when contexts split a source occurrence.
Do not identify variables by their printed names.

```python
ScopedExpr(
    original,                 # original TIR expression, dtype preserved
    value,                    # normalized expression, or unavailable
    definition_refs,          # evaluation-time lexical/scalar definitions
    scope_id,
    status,                   # constant | symbolic | unresolved
    diagnostics=(),
)

LoopDomain(
    source, variable,         # opaque bound variable and its owning occurrence
    minimum: ScopedExpr,
    extent: ScopedExpr,       # TIR For extent, not an exclusive upper bound
    execution,               # temporal | element | physical thread/CTA
    numeric_extent=None,     # optional derived fact; never the body admission
)

ContextSnapshot(
    scope_id,
    bindings,                # immutable captured definitions, not a live dict
    axes,                    # LoopDomain and physical participation domains
    predicates,              # retained scoped conditions
    role_id=None,
    diagnostics=(),
)

ContextNode(
    source, occurrence, kind, context,
    children,                # ordered, named roles: body / then / else / item
    loop=None, branch=None,
    syntax,                  # reference to original StatementNode
)

BranchFact(
    condition: ScopedExpr,
    classification,          # uniform | participant_partition | unresolved
    arm_domains,
)

WSGroup(
    source, roles,            # each role owns a participant domain and subtree
    common_before, common_after,
    composition_status, diagnostics=(),
)

OperationFact(
    source, occurrence, context_ref, kind, operands,
    accesses,                # symbolic regions; exact overlap is not required
    sync_observation,
    work: WorkFact,
    diagnostics=(),
)

WorkFact(
    quantities,              # tuple of metric-specific WorkQuantity records
    diagnostics=(),
)

WorkQuantity(
    metric, value,           # FLOPs, elements, logical bytes...; no mixed units
    basis,                   # per-thread invocation | collective tile invocation
    covered_domains,         # axis identities AND subdomains already included
    collective_group=None,   # group identity, member domain, group domain/count
    diagnostics=(),
)

WorkSummary(
    scope_id, metrics, eliminated_axes,
    status,                  # exact numeric | exact symbolic | estimate | unknown
    assumptions=(), diagnostics=(),
)
```

These specify responsibilities, not a requirement for one module per record or an
independent symbolic algebra system. Reuse TIR expressions for scalar formulas;
only a small work-summary algebra (sum, guarded choice, and scoped reduction)
is needed when no closed form is available. Unit-labeled work is a vector, not
one scalar mixing bytes and FLOPs. Unknown work is not zero work.

Existing `RecursiveNode` mixes products, measurement and structure. Its P0
replacement should contain only the ContextNode fields; operation and summary
records live separately and reference occurrences. Mutable `ExpressionContext`
remains an interpreter scratch object, not a mutable shared pass artifact.

### 11.3 Shared expression facilities, distinct elimination policies

Proposed internal interfaces:

```python
capture_expression(expr, context, *, protected_axes) -> ScopedExpr
bind_definition(variable, expression, context) -> ContextSnapshot
enter_loop(header, context) -> (LoopDomain, ContextSnapshot)
partition_context(condition, context) -> BranchFact
join_exits(parent, child_exits, scope) -> ContextSnapshot

normalize_structure(tree, bindings) -> StructureResult
classify_ws_structure(context_tree) -> tuple[WSGroup, ...]
extract_operations(structure_result, vocabulary) -> SemanticKernel
aggregate_work(semantic_kernel, *, scope, policy) -> WorkSummary
```

Primitive substitution is capture-avoiding and respects opaque variable
identity, dtype and evaluation-time definitions. It can inline a lexical alias
such as `n = i + 1` without eliminating `i`. It must not evaluate random,
collective or unknown calls as pure compile-time values. Original operations
remain in the tree even when a value use is simplified; substitution must not
erase their later work accounting.

P0 protects all active loop coordinates in symbolic analysis. Selecting a CTA
or iteration is an explicit query with separate bindings, never an implicit
choice of iteration zero or the last iteration. A singleton loop still keeps
its variable identity in the canonical artifact, even if a derived query can
prove its value. The current `Analyzer.bind` singleton substitution must not
silently change that canonical contract.

Bounds are captured once at loop entry, under the parent context. A body write
to a scalar used in the original bound must not retroactively change the bound.
The numeric-range analyzer is an optional accelerator. Symbolic or unresolved
bounds stay in LoopDomain; they are not forced through `IntImm`, fabricated
numeric ranges, or unsafe machine-width simplification. Failure to normalize a
bound retains the original scoped expression and its reason, but does not hide
the body. A child expression that needs the unavailable value keeps that
limitation. It is not treated as a known value.

P1 per-invocation work also protects active coordinates: a tail copy can have
`bytes(k) = min(B, N-k*B) * element_bytes` on its valid execution domain. Only
explicit scope aggregation eliminates an axis through summation; it never
substitutes an arbitrary sample coordinate. Aggregating an inner loop leaves
outer coordinates free. No quantifier-heavy general dependence solver is
introduced for work counting.

### 11.4 Recursive context rules and exits

| Node | Entry/body rule | Exit rule |
| --- | --- | --- |
| Sequence | Visit children in source order, carrying the prior child's exported context | Export external updates; remove direct local definitions and allocations |
| Loop | Capture bounds in parent context, introduce protected axis, visit one symbolic body | Summarize external scalar effects; do not publish one iteration's exit as the loop exit |
| Uniform branch | Resolve when possible; otherwise fork with complementary predicates | Merge external values only when justified; retain conditional/unknown value otherwise |
| Thread branch | Form participant domains without removing roles that execute concurrently | No sequential scalar-state propagation between different thread domains |
| Binding/block/attribute | Preserve lexical identity and existing supported wrapper semantics | Lexical export, preserving async/escape limitations and excluding inner allocations |
| Operation/sync leaf | Preserve original operands and context | Only control-relevant scalar facts belong to P0; operation work is P1 |

Known zero-trip loops and dead branches keep their source subtree marked
inactive; they do not publish effects. Known one-trip loops and simple known
recurrences can use existing sound summaries. For unknown trip count, retain
the zero-trip alternative and invalidate affected external scalar values when
no summary is available. Unaffected bindings survive. First writes and address
escapes are included; inner allocations do not leak. No general phi/recurrence
solver is required to continue structural recursion.

The two nesting patterns have different preserved expressions:

```python
# Branch containing a loop: establish arm context before evaluating K.
if c:
    for k in range(K):
        op_a(k)
else:
    op_b()
# Work: Choice(c, Sum(k in [0,K), Wa(k)), Wb)

# Loop containing a branch: condition is evaluated in each symbolic iteration.
for k in range(K):
    if k < P:
        op_a(k)
    else:
        op_b(k)
# Work: Sum(k in [0,K), Choice(k<P, Wa(k), Wb(k)))
```

Partition a finite domain where supported, otherwise retain exact guarded
expressions. Never move a loop-dependent condition outside the loop, replace it
with a sample outcome, or add both mutually exclusive arms unconditionally.
Predicates are applied once: either the arm domain or its guarding Choice owns
activation, not both as separate multiplicative factors. Unknown input-driven
conditions remain symbolic. A maximum-arm estimate is an explicit optional
report policy, not the default structural interpretation or a latency bound;
estimates for different metrics need not describe the same execution.

### 11.5 Thread work and WS composition

Build raw syntax first, normalize thread contexts, then classify WS before P1
and dependency routing. Compiler WS metadata plus interpreted role domains is
the current identification basis. A thread predicate alone is not proof of WS
(reductions also partition threads). Uncertain classification is reported; it
does not authorize silently treating a possible WS group as a serial sequence.

WS roles use the same ordinary recursive context/work functions internally.
The special route owns role composition and, later, barrier-driven inter-role
handoff. It must not copy the expression or ordinary loop interpreters. Retain
common operations outside role branches exactly once. All executing roles
contribute work, but role work sums do not imply serialized execution. Existing
WS backend composition limits (at most one temporal loop per role and matching
round counts) remain explicit downstream limitations, not reasons to hide P0
subtrees. No barrier threshold/round solve is implemented in P0/P1.

For scalar `C[tx] = A[tx] + B[tx]` with `tx < 128`, a per-thread invocation can
aggregate to 128 additions. A collective tile GEMM's `2*M*N*K` already denotes
the cooperating group's work and must not be multiplied by its thread count.
Distinct groups performing distinct tile operations still contribute separate
invocations. Coverage is per metric and per domain, not one boolean per physical
axis. A 256-thread domain with two independent 128-thread collectives contributes
two tile invocations: covering each group's member threads does not eliminate
the group multiplicity. Each WorkQuantity records basis, group identity, member
domain, the domain/count of independent groups, and already-covered domains.
The group count is included exactly once, either by this quantity or by its
scope aggregation. Different metrics can have different covered domains (for
example, per-group arithmetic versus per-thread ancillary reads). Missing
collective ownership is reported rather than assigned an arbitrary multiplier.
Loops over elements likewise must not be counted once in the leaf and again in
the parent.
Input bytes are logical access quantities here, not cache-transaction traffic.

### 11.6 Reports and no global diagnostic gate

P0 reports raw/contextual trees, loop domains, variable ownership, arm predicates,
participant domains, WS groups, lexical exit limitations and source occurrence
coverage. Report separate dimensions: tree traversal, context-expression
interpretation, and numeric availability. Exact symbolic structure is not a
parse failure. Uninterpreted expressions still carry diagnostics; do not make
diagnostic counts disappear by renaming all unknown values to symbolic.

P1 reports operation vocabulary coverage, per-invocation quantities/basis,
covered axes and scope aggregation formulas, with independent numeric status.
Work unavailability cannot retrospectively fail P0. Reports serialize existing
facts only; they do not rerun normalization, choose branches or invoke solvers.
No `all_gaps_empty` gate is added. Existing reports and staged API preserve a
clear `not_run` for later passes. Any schema changes must be versioned and tested
with JSON/Markdown/HTML consumers; do not silently change old field meanings.

### 11.7 Implementation slices, retirement and acceptance

| Slice | Changes | Acceptance before proceeding |
| --- | --- | --- |
| B1: context contract | Scoped symbolic bounds and protected identities; numeric range queries separated from canonical domains | Nested/dependent/nonzero bounds, singleton identity, captured bounds, same-name variables, JSON round-trip |
| B2: recursive context | One P0 visitor consumes B1; sequence, loop, both branch nestings, thread domains, lexical exits and WS classification | Unknown and zero/one/multiple trips; first writes/escape/local allocation; branches with input values and without; compiler-marked WS, unmarked manual WS and reduction; unresolved roles must not silently serialize |
| B3: P0 integration | Existing structure-only API/tools/reports consume new context result | 16 loop cases, original 56 diagnostic cases, 196 clean controls and four main examples; full fixed 273-case reconciliation, 21 entry failures excluded from fixes |
| C1: operation work | Source operation records and basis-aware per-invocation formulas consume accepted P0 | Scalar vs collective accounting, tail regions, unknown operations, no target/dependency calls |
| C2: aggregation | One scoped reducer over accepted tree and OperationFact records | Both branch nestings, nested sums, thread domains/WS groups, no duplicate dimensions, unchanged source expressions |

Independent detailed plan review before each implementation slice, code review
and targeted native validation after it. B3 is the requested structural
checkpoint: inspect the scan and discuss it before C1. Final reconciliation is
read-only; findings produce a new reviewed slice, not unreviewed acceptance fixes.
Do not change catalog kernels or inputs to convert a failed case to a pass.

Retirement is owned by the same slices, not left as a second permanent path:

- B1/B2 replace P0's constant-only `loop_axis` admission and unconditional
  `with_range(IntImm(...))` requirement. Integer queries remain for consumers
  that genuinely need integers, but do not control structural recursion.
- B2 replaces P0 use of the product/lifecycle-coupled recursive visitor with the
  scoped context owner, extracting reusable scope helpers rather than copying
  the whole old visitor. Remove the displaced P0 branch and its `structure_only`
  special cases once the staged entry uses the new owner. Preserve the tested
  A behavior. The old full semantic route remains explicitly unmigrated until
  C1/C2, not a competing accepted interpretation of P0.
- C1 makes operation extraction consume P0 snapshots, retiring control-flow
  interpretation in vocabulary callbacks. C2 replaces duplicate workload
  aggregation in `ordinary_input._aggregate_source` and its dependent call sites
  once downstream consumers use the authoritative summaries. Dependency logic
  is not deleted merely because it currently shares a helper with counting.
- Migrate behavior tests to the owning pass; retire assertions that require
  a nonconstant range to hide its body. Keep regressions for honest unknown
  values, lexical isolation and source retention. No coverage or latency claim
  is inferred from retired test counts.

Module placement should remain small: `semantics/structure.py` for raw syntax,
`semantics/structure_pass.py` for orchestration/report facts, a scoped-context
owner under `semantics/` for normalization, existing `context.py` expression
primitives, and a workload owner for C1/C2. Contracts remain centralized;
dependencies consume, rather than own, structural interpretation. Exact helper
placement is decided in the B1/B2 reviewed implementation plan.

## 12. B1 implementation plan: captured expressions and symbolic loop headers

Status: independent implementation-plan review PASS. This slice introduces the contract and
tests only; it does not switch the public structure visitor, fix the 16 catalog
cases, or add operation/workload processing. User approved section 11 on
2026-10-21. B2 owns contextual-tree integration and B3 owns full-catalog checks.

### Changes

1. Add frozen `ScopedExpr` and `LoopDomain` to `semantics/contracts.py`.
   `ScopedExpr` stores original and captured value, owner scope, evaluation
   definition references, protected variables, status and diagnostics. No live
   ExpressionContext is exported. `LoopDomain` stores source/variable, captured
   minimum/extent, execution kind and optional physical tag. Numeric minimum
   and extent are derived only from captured integer literals, never guessed.
   Both records have identity equality (`eq=False`); matching scope/status or
   printed text does not establish expression or bound-variable equivalence.
2. Add `semantics/scoped_context.py` with `capture_expression` and
   `capture_loop_domain`. These are not another visitor. They use a private fork
   of the existing expression engine and reuse `domains.capture_value` for
   evaluation-preserving load/call checks. Existing helpers remain the single
   implementation; their current dependencies-folder location is temporary
   ownership debt for B2 extraction, not permission to copy them.
3. Remove protected-variable substitutions from the private fork and mark all
   protected coordinates for range-free symbolic normalization. Keep numeric
   range facts available only to existing safety checks. Lexical aliases must
   already have been captured without replacing their active coordinates; B1
   cannot recover symbols erased by an earlier caller. B2 must capture bindings
   through this owner before storing them.
4. Capture definition references before simplifying. Reuse the existing pure
   call and load-evaluation checks. On an unavailable capture, retain original
   syntax and the diagnostic with `value=None`; do not retry against later state.
   On success preserve the captured expression. Optional simplification uses a
   fresh, range-free analyzer only when the existing arithmetic-safety check
   permits it; otherwise retain the expression without simplifying away its
   evaluation. Symbolic status means retained expression, not proof of a
   concrete numeric value or of all arithmetic preconditions.
5. Capture both bounds under the same parent context before introducing the
   new loop coordinate. A subsequent scalar store cannot change either
   captured value. An unknown header does not define a guessed trip count.
   Physical binding checks and body/exit processing remain B2 responsibilities.
6. Add pure JSON-safe report projections for these records. They print captured
   facts and source scope only, without evaluating or importing TileSight.
   JSON round-trip tests refer to these projections, not reconstruction of live
   TIR identity from printed strings. Existing public report schema is unchanged
   until B2/B3 explicitly integrate the records.

### Validation and exclusions

- Native tests: constants; nonzero starts; zero/one/multiple numeric extents;
  nested `i+1` bounds; singleton ranges retain `i`; opaque variable identity
  despite equal printed names; lexical aliases preserve active coordinates;
  captured scalar bounds do not change after writes; unavailable scalar/input
  values remain explicit; unknown/effectful calls are not folded; unsupported
  arithmetic is not simplified into a fabricated constant; dtype retention;
  input scratch state is not mutated; report JSON round-trip.
- Run the existing 73-test A regression selection on the same native environment
  plus the new B1 tests. Four main structure examples are in that selection.
- Independent code review before proceeding to B2. No full-scan recovery count
  is claimed for a contract-only slice. No dependency, timing, WS handoff,
  launch/environment, entry/capture failure, or catalog input changes.
- Retire nothing callable prematurely: B1 adds the replacement contract; B2
  removes displaced P0 constant-only admission when the new visitor is wired.

### B1 checkpoint

Implementation and independent code review: PASS. The review closed two
contract issues before acceptance: implicit dataclass equality ignored opaque
expression/variable identity, and native FFI strings survived report projection.
The two records now use identity equality; both report projections reuse
`progress.fact`, with recursive exact-built-in JSON type assertions.

Final native candidate:
`/data/home/ang.gao/development/structure-context-b1-r3.xkGOok/repo`.
New contract tests plus the A regression selection: **84 passed in 11.34 seconds**.
The selection includes the four main structure examples. Local contract-only
checks: 2 passed, 9 skipped because TileLang is unavailable locally. Skips are
not native validation. B1 does not switch the public visitor or reclassify any
catalog case. Next: independently review B2's contextual visitor and retirement
plan before changing the recursive entry.

## 13. B2 implementation plan: standalone context traversal

Status: independent plan and bounded code reviews passed. Implement the replacement owner without
switching the public entry in this slice. B3 switches reports/entry and removes
the displaced `structure_only` route together, then performs the fixed scan.
The temporary coexistence is a migration checkpoint, not two supported parsers.

### Contracts and shared helpers

- Add frozen, identity-based `ExpressionSnapshot`, `ContextSnapshot`,
  `ContextNode` and `BranchFact`. ContextNode has no products, measurements,
  operation callbacks or target fields. Source syntax and normalized occurrence
  remain explicit. ContextSnapshot owns canonical LoopDomains and scoped
  predicates; numeric query ranges are separate facts, not the canonical tree.
- ExpressionSnapshot captures the existing engine's value/definition/scalar/
  range/input tables as immutable tuples and sets. Nested input arrays/maps are
  frozen recursively. Scratch reconstruction returns new tables/analyzer, not
  an alias to an exported snapshot. Native TIR nodes remain opaque immutable
  values, never deepcopy targets. No mutable engine appears in ContextNode.
- Move evaluation-preserving expression helpers from `dependencies/domains.py`
  to a shared semantics module; old imports re-export the same functions until
  dependency callers migrate. Do not duplicate the implementation. Existing
  arithmetic safety helpers can remain shared imports for this slice.
- Reuse scalar effect inventory, lexical export, merge and bounded numeric
  recurrence summaries. Add an optional explicit leaving-variable argument to
  scalar export so a symbolic axis without an analyzer range cannot leak out.
  Default behavior for the existing full-semantic path remains unchanged.

### Recursive owner

`normalize_context(tree, context) -> ContextNode` lives in a context-traversal
module under semantics. Private recursion returns `(node, exit_context)`;
public results contain snapshots only. Small handlers share lexical export and
child traversal; there is no semantic lifecycle callback or operation counting.

1. Sequence carries normal child exits; body-less bindings extend the remaining
   sequence, while nested scopes restore their parent bindings. Direct standalone
   AllocBuffer declarations are excluded at sequence exit (the reviewed A rule).
2. Binding uses B1 capture. An unresolved binding shadows the old value with
   an explicit unknown definition; it must not leave a stale value in vmap.
   Pointer aliases retain the existing escape inventory behavior. Scalar stores
   use existing value/effect interpretation only for control facts.
3. Loop captures min/extent before body entry and protects its variable even if
   numeric or singleton. Bind numeric ranges only when both bounds are safely
   known; otherwise retain the symbolic header without fabricating a Range.
   Visit the body once. Unknown/multiple trips invalidate potentially changed
   scalar entry values; bounded existing recurrence helpers may restore proven
   numeric-loop relations. Zero-trip bodies are retained inactive. Unknown-count
   exits include zero trips: start from parent, preserve unaffected values, and
   invalidate externally visible affected values rather than adopting one body's
   result. Known-count exits use existing summaries and explicit axis removal.
   The loop entry snapshot and generic-iteration body snapshot are distinct:
   for `s=0; for k in range(n): if s==0: A else: B; s=1`, symbolic/multiple trips
   must retain both arms before visiting the body, not discover the mistake only
   at exit. A proven one-trip loop can use the entry value; zero trips publish
   no effects. Add this exact regression.
4. Branch captures its condition before arm effects. Complementary scoped
   predicates survive when no rectangular partition exists. Existing exact box
   partitioning can narrow numeric query ranges, but cannot overwrite captured
   formulas. Each arm has isolated state; merge only reachable exits. A missing
   else is an identity arm. Classification records uniform/thread/unresolved at
   this boundary so the report never reinterprets the condition.
5. Physical thread/CTA attributes retain canonical domains, validate existing
   tag/binding identity metadata, and protect coordinates. Known numeric domains
   supply query ranges. Explicit selected-CTA input remains a separate selection
   predicate/range, not a rewrite of the canonical launch axis. Thread arms do
   not transfer scalar state sequentially to one another.
6. Known lexical wrappers preserve their children and metadata. reduce_scope,
   async_scope, WS markers, swizzle and assumptions retain the reviewed P0
   behavior. Async completion invalidates only affected exported scalar facts;
   older escape/unknown reasons survive. Unknown wrappers retain source syntax
   under unknown context and report the local limitation, not kernel invalidity.
   Their exits invalidate potentially written/escaped externally visible scalar
   facts; they must not restore stale entry values merely because the body was
   retained as unknown. Unknown effects and unavailable context remain explicit.
7. Compiler-marked WS and unmarked participant partitions are recorded during
   context traversal. A separate classification walk groups marked role branches
   by their actual enclosing marker, preserving common nodes outside them.
   Unmarked thread partitions remain unresolved WS candidates, including manual
   WS and reductions: no unproved producer/consumer or serial composition is
   created. Barrier interpretation and workload remain later-pass concerns.

### Validation and staged retirement

New tests inspect immutable contexts and actual expressions, not merely fewer
diagnostics: both nesting orders; nested symbolic and input-dependent ranges;
nonzero/zero/one/multiple trips; retained current coordinates; known and unknown
loop exits; unresolved shadowing; first writes, escaped pointers and allocation
exits; thread partitions, CTA selection, marked WS versus unmarked manual WS
and reduction. Four main examples run through the new context owner directly
without TileSight. The public entry stays on its reviewed implementation until
B3; existing B1/A regressions must also pass.

No workload/dependency/timing hooks may run. Every raw source occurrence must
remain represented, including inactive and unknown-context descendants. Context
facts must be detached from later mutations of the input engine. A diagnostic
does not globally stop sibling traversal. Independent code review closes B2;
B3 owns public schema adaptation and deletion of old P0 branches, with tests
explicitly preventing a call into the retired structure-only visitor.

### B2 review corrections

The implementation separates physical thread/CTA coordinates from temporal
iterations when carrying private scalar entry state. Unknown wrappers invalidate
only potentially affected visible scalar facts, preserving unrelated facts and
earlier unknown reasons. Negative extents retain a local diagnostic and an
unknown body, not an invented execution. A symbolic minimum with literal zero
extent retains an inactive body.

Loop-header and block-predicate evaluation apply the existing address-escape
inventory. When one loop bound can affect a scalar read by the other bound, the
dependent bound remains unresolved; an old constant cannot prune the body.
Runtime loads/calls that survive capture do not establish uniformity or a known
thread partition merely by lacking an explicit thread-index variable.

These corrections belong to context interpretation, not workload computation,
barrier analysis or kernel-validity checking. Independent code review passed
on 2026-10-21. Native validation of candidate
`/data/home/ang.gao/development/context-traversal-b2-r3.RiGm6C/repo`
passed **306 tests in 221.18 seconds**. The selection covers context capture and
traversal, structure/public-entry isolation, source scopes/hydration, recursive
scalar state/recurrences/domains, expressions, conditional domains and dependency
regions. The four primary examples passed direct new-context traversal without
calling TileSight; existing full-semantic example regression was also retained
in the dependency-region test selection. These are distinct checks: the public
entry has not yet switched to the new context owner.

Local validation passed 11 tests with 64 TileLang-dependent skips; those skips
are not counted as native passes. B2 does not establish full-catalog recovery or
new-path latency. No commit or push is included in this checkpoint.

## 14. B3 plan: public structure entry and retirement

Status: independent plan review passed on 2026-10-21; no public entry switch yet.

### Ownership and output

1. `normalize_structure` calls `normalize_context` directly. `StructureResult`
   stores the resulting `ContextNode`, not a compatibility `RecursiveNode`.
   There is no conversion back into the old context interpreter.
2. Collect issues, partitions, retained occurrences and source coverage from
   captured context facts. Rendering must not resolve predicates or recapture
   expressions. Use the recorded branch classification and WS marker grouping.
   Unknown context, inactive context and an interpreted symbolic domain remain
   distinct. A symbolic trip count alone is not failed structure parsing.
   WS status must not be inferred from the presence of unrelated diagnostics.
3. Publish structure schema version 2: original tree; contextual occurrences;
   canonical axes and captured loop headers; scoped predicates; separate numeric
   query ranges; branch classification; local diagnostics; compiler-marked WS
   groups and their common nodes. Preserve existing summary/count/status keys
   consumed by the scan tools. Explicitly label workload/dependencies not analyzed.
   Do not serialize the mutable expression engine or reconstruct compiler nodes
   from report strings. No latency or operation completeness claim is added.
   Use source/occurrence identities for axes and predicates, not variable names
   as identifiers. Raw-tree-only failure artifacts use the same schema version.
4. Keep `stop_after=structure`, raw-tree-on-failure behavior, bound-input records,
   report isolation and worker-attempt identity unchanged. Update Markdown output
   only to expose the new facts, never to reinterpret them.

### Delete the retired owner

Remove `structure_only` from `dependencies.recursive.interpret` and delete its
P0-only branches, declaration handling, optional measurement/selector bypasses
and P0-specific attribute interpretation. Preserve the ordinary full-semantic
behavior of the default branch; that downstream migration is not part of B3.
Remove `_partition`'s rendering-time expression resolution from structure_pass.
Keep shared arithmetic/scalar helpers as single implementations. There is no
legacy P0 fallback or runtime selector between two structure owners.

Migrate tests that inspect obsolete `RecursiveNode` fields to `ContextNode` and
test actual facts. Update old conservative-wrapper expectations only where the
new reviewed contract proves unrelated values preserved. Tests for full semantic
behavior remain unchanged. Add an entry-level test that makes the old recursive
interpreter, work measurement, semantic Walker and backend unavailable: P0 must
still complete using its own owner.

### Validation and stopping point

After plan review: implement, run native context/structure/entry and shared-helper
regressions; exercise one elementwise case through the public CLI and inspect its
JSON/Markdown; then run all 273 locked cases with `stop_after=structure` in the
background. Record entry/capture failures separately and do not repair those 21
baseline cases in this scope. Compare source preservation, structure diagnostics,
exceptions and report completion against the frozen P0 scan and the three A fixes.
Individually inspect the 16 contextual-loop cases; do not equate fewer diagnostics
with correct context facts. Four primary examples must preserve their actual
loop/thread/WS facts without invoking workload or TileSight.

Finish with independent code review and a structure-only scan ledger. Discuss
remaining context gaps before C1 (operation work facts) or C2 (recursive work
aggregation). This checkpoint does not claim full-kernel latency recovery.

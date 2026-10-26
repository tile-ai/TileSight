# Middle-IR Analysis Pass Architecture

## Current design direction (2026-10-26)

Dependency analysis is being redesigned as three consumer-aligned passes:
execution structure normalization, per-Pipeline analysis, and recursive region
composition. Each has an independent result and diagnostic report. See
[Dependency consumer pass design](dependency-consumer-pass-design.md).
This supersedes further expansion of the old monolithic staged dependency pass;
the historical checkpoints below are not the new implementation plan.

## Latest checkpoint: selected structural scenarios (2026-10-23)

The staged pipeline now has one explicit selection boundary:

```text
Middle IR -> StructureResult -> select_branches -> SelectedStructureResult
                                                  |-> operation workload
                                                  `-> ordinary dependencies
```

Both staged consumers receive the exact selected artifact; neither consumes the
other's result. Ordinary structural conditions are resolved where possible and
otherwise select the first arm as a recorded scenario assumption. The assumption
does not narrow a loop's iteration range. Thread partitions and WS roles remain
domain groups; numerical expression selects and conditional memory operands are
not structural branches to delete. Unknown physical thread ranges retain domain
identity and a limitation rather than causing role deletion.

Source, symbol, use and reference identities remain stable. Context occurrences
belong to the new scenario. Explicit domain-parent and normalization projections
prevent a query from borrowing a sibling domain's choice. Original structure
diagnostics remain separately visible. Pruning decisions authorize exclusions;
source and occurrence inventory audits are not disabled for selected trees.

Entry points accept `--stop-after selection`, `--stop-after workload` and
`--stop-after dependency`. Each JSON/Markdown/HTML report contains its stage's
result; downstream bundles retain the full selection artifact and its assumptions.
The default latency path still uses its existing translator. This checkpoint does
not migrate Program/analyze, modify workload formulas, or complete WS dependency
inference. See [the reviewed plan](branch-selection-pass-plan.md).

Independent code review passed. The frozen r3 native test subset passed 134 tests
in 62.34 seconds, including the four primary examples at all three stage stops.
Final native acceptance passed 142 tests. All three 273-case frozen scans are
complete: selection 242 complete/10 limited, workload 249 complete/3 limited,
dependency 10 complete/206 limited/36 WS skips, with the same 21 upstream failures
and no stage/report execution failures. See [validation results](branch-selection-pass-validation.md).

Date: 2026-10-21. Status: independently reviewed design (PASS for the current
entry/P0a/P0b milestone), with the staged entry implemented. Later checkpoints require
their own implementation-plan and code reviews.

Current checkpoint (2026-10-22): structure/issuer/shared-access and single-operation
workload stages are implemented and validated. The completed 273-case workload
scan and remaining gaps are recorded in section 18.14 and
[the capability ledger](recursive-capability-gaps.md#current-staged-checkpoint-2026-10-22).
Earlier priorities below are historical sequencing. The next milestone is an
independent dependency pass consuming StructureResult, not workload output.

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

## 15. Issuer and workload goal (2026-10-21)

### B3 implementation checkpoint while the issuer decision is pending

The separately approved B3 entry/report/retirement changes have been implemented
without choosing the pending role-grouping contract. Public P0 now consumes
ContextNode; schema 2 carries symbolic axes, occurrence references, branch and
activation facts. The old `interpret(..., structure_only=...)` owner and its
P0-specific branches are removed. The ordinary semantic interpreter's default
behavior is retained. Entry tests prohibit its use, semantic Walker and backend
calls on P0. Pure report helpers normalize native FFI values to built-in JSON
types; same-name axis references remain distinct.

Independent B3 code review passed after the JSON-type correction. Initial native
regression: 272 passed in 62.84 seconds. Final frozen candidate:
`/data/home/ang.gao/development/structure-b3-r2.WzUpNX/repo`.
Its expanded 12-file native regression completed: 309 passed in 217.30 seconds.
Local report/entry/tool tests: 22 passed, 29 skipped due to missing TileLang.

Final-candidate Abs public catalog smoke completed with 14/14 source nodes,
complete structure coverage, no issues/missing nodes and completed report output.
Capture took 0.149 seconds; structure took 0.045 seconds. All downstream stages
remained not_run. Reports are under the candidate's sibling `abs-smoke` folder.

The fixed 273-case structure scan finished under sibling `full-scan`, launched
by the existing detached runner with 4 workers and 300-second case timeout.
The exact worker PID 2507861 was absent at terminal reconciliation; coverage
state is `finished`, elapsed 834.62 seconds, all 273 outcomes present.

| Structure-only outcome | Old P0 | B3 candidate |
| --- | ---: | ---: |
| Complete | 196 | 216 |
| Completed with diagnostics | 56 | 36 |
| Entry/capture failures | 21 | 21 |

All 20 coverage changes are limited-to-complete; no complete-to-limited changes
or entry-status changes occurred. There were zero missing-source cases and zero
report failures. The read-only verifier inspected all 252 actual structure
reports and found no schema/occurrence/axis-reference contract failures. The 16
context-dependent-loop cases retain symbolic loop and branch facts, including
their unresolved conditions/bounds. This is not issuer-stage acceptance: 36
diagnostic cases require the agreed design discussion, and issuer binding is
not yet implemented. Read-only
reconciliation helper is `/tmp/ang-gao-tilesight-migration-20261015/inspect_structure_scan.py`.
No B3/issuer/workload commit is authorized by these results. No issuer
contract or workload implementation has changed in this checkpoint.

Initial diagnostic evidence, retained for design discussion rather than repairs:

- Conv1D: a condition resolves to pure bitwise boolean operations on CTA index
  `bx`, but branch classification treats every surviving TIR Call as unknown
  runtime data. This conflates expression representation with dependency on
  input values; structural classification and condition evaluation need distinct
  contracts.
- Mamba decode reproduces the same classification issue with the symbolic
  condition `nn < T.shift_right(32, _d + 1)`: a pure expression of active loop
  coordinates, not a missing runtime data value. This is not an operator-specific
  correction and does not require unrolling the symbolic loop coordinates.
- Argmax/Argmin: shuffle operations are registered, but their returned values
  cannot be substituted as pure scalar definitions. Subsequent data-dependent
  comparisons remain unresolved. Preserve runtime definitions and predicates;
  do not make a collective call pure merely to remove a diagnostic.
- Pooling: a store value can depend on a prior-iteration accumulator whose value
  is unavailable. Determine whether that value affects a structural condition,
  extent or participant domain before treating it as a structure failure. Data
  contents alone need not be solved to retain operation syntax and scope.

These observations do not establish complete issuer or workload coverage.
Any proposed interpretation change requires user discussion and renewed review.

The 226-case checkpoint adds a useful contrast: `attention-sliding-f16-s8192`
retains two symbolic loops, one thread partition and one uniform branch with
complete structure coverage. Both `shared-expert-dense-down` and
`shared-expert-dense-gate-up` retain three symbolic loops, six thread partitions
and 34 uniform branch occurrences, with zero unknown-context nodes and valid
axis references, yet remain diagnostic because scalar recurrence/branch-exit
values are unavailable. These are occurrence counts, not unique source branch
counts. They demonstrate why runtime-value diagnostics and structural facts
must be examined separately; they do not justify erasing either diagnostic.

Counterexamples prevent treating every remaining diagnostic as value-only:
NSA Compress retains conditions containing `logsum[i]`, so uniformity cannot be
inferred just from the absence of explicit thread IDs. FP8 Lightning Indexer
retains two loops whose extent is `(cu_k_e_max[0] + 63 - cu_k_s_min[0]) // 64`;
known-input load substitution fails its original-address bounds checks and the
dependent loop extent remains unresolved. The syntax and loop identity survive,
but workload cannot count these loops as though their bounds were evaluated.

Read-only independent diagnostic review confirms the distinction above. The
proposed contract separates structural retention, scope/participant association,
and runtime-value solvability. An unavailable accumulator must not regain its
first-iteration constant; a shuffle result must not become a pure substituted
expression. If an unavailable value actually prevents representation of a loop
domain or participation condition, retain that specific gap. This is a proposal,
not approval to relabel the current diagnostic results or change the parser.

The checkpoint before this goal is commit `419806e`. The user approved two
ordered stages: issuer analysis, then workload analysis. Each stage requires
an independently reviewed implementation plan, implementation and code review,
then the entire locked 273-case catalog. Commit only after that stage's catalog
acceptance. Do not push automatically. Keep the 21 previously excluded entry /
capture failures visible and separate; do not silently change the denominator.

If a catalog scan reveals a stage interpretation failure, retain the reports,
identify the cause, and discuss the design with the user before code changes.
Do not hotfix a scan failure or relabel a diagnostic result as a complete pass.
No latency claim is part of these two stage-specific acceptances.

### 15.1 Stage I: issuer binding and public context integration

Historical proposal, superseded by the approved decisions and implementation
plan in section 16. In particular, nested thread subsets may be distinct issuer
identities; the obsolete marker-only/elected-thread role requirements below are
not acceptance requirements. No stage commit yet.

Issuer identity and participation are distinct. The default issuer is the
current CTA's common execution role, not a thread identifier or a hardware
resource. Physical thread bindings describe its available participants. Sequence
and ordinary loop traversal inherit the role. Uniform conditions only change
activation. Thread predicates refine participation; an identified WS role
partition can additionally select a different role. A single elected thread
inside a producer remains part of the producer role. Scope exit restores the
parent binding. No completion-order edge follows solely from role equality.

Add frozen contracts beside ContextNode:

```python
IssuerScope(
    scope_id,                # kernel-local stable identity; not a display name
    kind,                    # cta_default | ws_role
    owner_source, owner_occurrence,
    ws_marker_ref=None,
    role_domain_ref=None,
)
IssuerBinding(
    source, occurrence,
    issuer_ref,              # absent if context/role association is unresolved
    context_ref,             # exact immutable ContextSnapshot, not new parsing
    status,                  # bound | inactive | unresolved
    diagnostics=(),
)
IssuerAnalysis(scopes, bindings, diagnostics)
```

The context reference supplies canonical physical axes, numeric query ranges,
scoped predicates and loop coordinates. It is the participation reference: do
not copy an independently interpreted participant domain. Each leaf occurrence
(including explicit sync and unknown operation syntax) receives a binding.
Later C1 attaches the exact binding to each OperationFact emitted from that leaf;
one leaf may produce multiple operations with the same issuer context. This
stage does not fabricate tile operations or infer their collective work basis.
Operation-specific elected-issuer semantics, when not already explicit in the
tree, belong to C1 vocabulary interpretation, not structural role guessing.

Implement `bind_issuers(context_root)` as a deterministic walk over accepted
context facts and WS classification. It must not call the old recursive visitor,
semantic Walker, expression capture, workload measurement or TileSight.
Publish binding/scopes through StructureResult and schema-2 reports as part of
the reviewed B3 integration/retirement in section 14, not an isolated debug path.
The raw/context tree remains unchanged; a source occurrence and normalized
occurrence are both retained. Output IDs must not depend on variable spellings.

Role grouping needs explicit tests before implementation:

- Common operations outside WS role arms use the default role exactly once.
- Nested uniform predicates and loops do not create roles. Nested election
  within an already established role only refines participation.
- Repeated compiler-split role predicates within one marker should reuse the
  same role when their thread domains are demonstrably identical. Scope/marker
  identity prevents unrelated groups from being merged.
- An else-if chain partitioning a WS domain into multiple roles must not turn
  all remaining consumers into one role. Before selecting the exact grouping
  algorithm, inspect recorded GEMM/GQA branch/marker/domain facts and compare
  nested role partition versus within-role election. Do not use operation kinds
  or producer/consumer display labels to decide identity.
- Unmarked thread partitions retain their actual participating domain, without
  claiming WS. Unknown contexts cannot acquire a guessed default role as though
  they were interpreted. Inactive syntax stays present and inactive.

Tests cover default CTA, nested thread binding, uniform branch, two-role WS,
three-role else-if, producer election, repeated role fragments, nested markers,
common nodes, unknown and inactive contexts, plus real four-example facts.
Reports must show issuer reference and participant-context reference for every
operation/sync leaf, with resolvable source/occurrence IDs. An entry test forbids
old interpretation and downstream callbacks. Existing default full-semantic
behavior is unchanged until its separately planned operation migration.

Run native targeted tests and an elementwise public CLI check first. Then scan
all 273 cases with structure/issuer output, reconciling missing source nodes,
missing/ambiguous bindings, stage failures, report failures and entry failures
separately. Every new issuer gap or unresolved context that prevents issuer
binding is a discussion item, not a successful bound operation. Full-scan
problems trigger the user-discussion boundary above before any repair/commit.

#### Stage I design evidence checkpoint

A read-only native probe of the accepted B2 context owner found no
`WS_SCOPE_ATTRIBUTE` marker in either the primary GEMM or GQA planned tree.
GEMM has a `tx < 128` partition of 256 threads. GQA has separate statement
fragments for `tx >= 256`, narrower setup fragments for `256 <= tx < 288`,
and body domains `tx >= 256`, `tx < 128`, `128 <= tx < 256` in a 384-thread
CTA. GELU and Sum have no thread-dependent branches in this probe.

Thus marker-only role binding is not an acceptable implementation of Stage I.
Review also notes that nested thread predicates alone do not generally tell
whether a child is a new semantic role or an elected subset of its parent.
Thread domains are available even when that semantic role grouping is not.

Proposal for discussion before implementation: bind the effective issuing
thread domain and lexical parent references as the mandatory facts. Treat
producer/consumer role grouping as separate optional metadata, not a condition
for retaining the binding or a new global gate. Preserve parent/subdomain
relationships without asserting that every nested thread branch is either a
new actor or the same semantic actor. Confirm this interpretation with the user
and revise/re-review the contracts above before implementing. No workload or
dependency behavior has been changed by this investigation.

### 15.2 Stage II: workload analysis

Detailed plan review follows Stage I acceptance, using the actual accepted
contracts. Implement C1 per-invocation operation work and C2 recursive work
aggregation from section 11, including operation binding to Stage I issuers.
Keep structural scope resolution, operation vocabulary and metric-specific
aggregation separate. Preserve symbolic loop variables for dependencies; scope
sums eliminate variables only in the workload result. Treat thread participants,
collective group multiplicity and already-covered domains explicitly. Neither
role equality nor a count of threads multiplies tile collective work blindly.

Publish independent operation/work reports and a public stage stop before
dependencies, Program or latency. Validate branch(loop), loop(branch), nested
loops, uniform and thread branches, WS roles, partial/scalar/full accesses,
collective and per-thread basis, numeric and symbolic input cases. Scan the same
catalog and stop to discuss failures before repairs. Unknown work is not zero;
diagnostics remain visible and cannot be counted as complete workload coverage.

## 16. Issuer and demand-directed context revision (2026-10-21)

Status: user approved the design direction. I-B/I-C, I-A0 and I-D1/I-D2 have
received bounded independent plan/code review; remaining I-A runtime-definition
encoding still requires its concrete design review. This section supersedes the pending decisions in
15.1, not the two-stage goal, fixed catalog, or stop-to-discuss policy.

### 16.1 Contracts and boundaries

1. Issuer identities are structural, not semantic producer/consumer names. Start
   with one CTA-default issuer; each branch arm refining physical participation
   can introduce a child issuer, including a nested elected subset. Keep source,
   normalized occurrence, parent issuer and exact context reference. Equal or
   overlapping participant domains do not require merging IDs. Repeated split
   fragments can retain separate IDs. WS markers are optional grouping metadata.
   Issuer inequality does not prove concurrency; equality does not imply
   completion order. Later launch-order analysis uses domain intersection,
   structural order, mutual exclusion and iteration coordinates together.
2. Structure owns lexical shape, symbolic loop headers, predicates and physical
   bindings. It does not solve general data results. Distinguish structure
   diagnostics from retained value-evaluation notes in typed fields, both public.
   A failed data-value substitution must invalidate stale scalar facts as before;
   moving a diagnostic must never restore a first-iteration value.
3. Required expression uses are loop bounds/steps, branch conditions, thread
   bindings/participation, and later C1 operation extents/reduction axes. Follow
   intermediate definitions needed by those uses. A branch can be represented
   without deciding its truth. Buffer loads/collective/random results are not
   automatically uniform. Unknown input-dependent bounds remain visibly
   unresolved; no kernel execution, inferred numeric default or unknown-as-zero.
4. Calls use the existing central operation vocabulary. Pure scalar arithmetic,
   bitwise, shifts and min/max are classified by their operands, not by the mere
   presence of a Call node. Collective/data-producing calls retain their source
   identity and result definitions, not duplicated evaluation. Effects/sync
   remain explicit leaves. Unsupported calls remain diagnosed.
5. Inputs include explicit scalar/tensor recipes. The FP8 case supplies uniform
   KS=0 and KE=1024, block_Q=4 and block_N=64. Its expected static result is 16
   iterations with valid indices bx*4+j in [0,128). Investigate and fix the
   general range/substitution/finite min-max summary chain, not its case name.
   Preserve outer loop/CTA symbols in the body; numeric query ranges may prove
   bounds but must not specialize canonical coordinates. Arbitrary reductions
   over unavailable data are out of the supported static solver, not an excuse
   to execute the kernel or silently omit workload.

### 16.2 Implementation sequence and core interfaces

Implement/review I-B and I-C first as the independently testable issuer slice;
they consume the existing context facts without changing classification or
diagnostic accounting. I-A runtime-definition encoding must receive a separate
concrete contract review before its implementation. This order does not permit
stage-I acceptance/commit before all required slices and catalog validation.

I-A. Separate context facts from value evaluation. Extend ContextNode with
retained value notes (definition source/occurrence remains resolvable). Stores
and ordinary value bindings keep unknown-value invalidation, but only failed
uses in structural sinks contribute structural gaps. Public JSON/Markdown/HTML
show both categories. Introduce a shared branch-expression classification helper
using pure-call semantics, physical axes and explicit runtime dependencies.
Retain unresolved required uses; do not relabel all 36 cases as complete.
For runtime definitions, ensure their identity and downstream reference survives
without treating a collective call as a pure expression or losing evaluation
scope. Inspect the existing definition contracts before choosing its encoding.

I-B. Add frozen IssuerScope(scope_id, kind, parent_ref, source, occurrence,
context_ref) and IssuerBinding(source, occurrence, issuer_ref, context_ref,
status), collected in IssuerAnalysis. Implement bind_issuers(ContextNode) as a
pure traversal, no expression re-evaluation or backend callbacks. Physical
thread bindings establish available participants; thread partitions create
child scopes per normalized arm; uniform branches/loops inherit identity.
Runtime/unresolved predicates retain a conditional binding, not an invented
fixed domain: introduce a `conditional` child issuer per arm and keep every
predicate in its referenced context. A classified thread partition uses kind
`thread_subset`; a uniform arm inherits its parent's identity. Binding status
is `inactive`, `unresolved_context`, `conditional`, or `bound`, in that precedence
order. `conditional` includes unevaluated data predicates and unknown condition
expressions, not ordinary supported symbolic coordinate predicates. An unknown
context has no issuer reference; inactive syntax keeps its inherited reference
without claiming it executes. Thread bindings remain in context axes and do not
create semantic producer/consumer identities. Non-If activation predicates
(e.g. BlockRealize) with no existing classification are conservatively conditional
unless literal; this slice must not run a new solver to classify them.
Inactive/unknown-context nodes remain explicitly marked. Every contextual node
has exactly one binding, including operation-bearing leaves, explicit sync and
the binding node itself when it has a body. Parent and context references are immutable and
resolvable; C1 will attach these references to emitted operations.

I-C. Integrate issuer tables and per-node references into the public structure
artifact (version the schema if required). Preserve raw tree and context IDs,
the public CLI stage stop, and no downstream analysis at this stage. Retire the
superseded 15.1 marker-only role logic rather than retaining competing paths.

I-D. Validate the general explicit-input index/loop-bound chain, including FP8
uniform-input static min/max. Use synthetic positive/negative cases before the
native FP8 case; no changes to fixture inputs or target. If bounded static
summarization needs an additional contract, document/review it before editing.
The candidate idempotent summary is an extension of the existing recurrence
owner, not a new interpreter: only a single unconditional self-update to a
tracked control scalar, invariant RHS over the loop, no competing write/escape.
For a known positive trip count the exit is min/max(entry, RHS); zero trip keeps
entry; an unknown trip count must retain the zero-trip alternative. Never feed
the exit summary into the generic-iteration body. Index-bound proofs may use
explicitly bound shape values without mutating buffer metadata or canonical
active coordinates. Test each exclusion and first/subsequent iteration behavior.

### 16.3 Tests, review and acceptance

- Structure: pure Call on CTA/loop/thread coordinates; nested loop and branch;
  runtime data condition retained without guessing truth or uniformity; unknown
  call; accumulator used only as data versus used as a loop bound; escaped
  scalar and cross-iteration invalidation; known-input symbolic index bounds.
- Issuers: default CTA, x/y/z bindings, uniform branches, nested thread subsets,
  else-if arms, repeated fragments, unmarked GEMM/GQA partitions, inactive and
  unknown contexts. All references resolve; no dependency or work is fabricated.
- Workload remains stage II: validate input-derived ranges and operation-sized
  expressions then, never interpret a P0 complete flag as workload completeness.
- Run local available tests and native targeted suites; independent code review;
  public elementwise smoke; four main examples' structure/issuer facts; then
  the fixed 273-case full catalog. Keep the immutable B3 scan as the baseline.
- Report syntax retention, issuer binding and required-expression solvability
  separately. Conditional-but-represented facts are not numeric workload claims.
  Retained value notes must remain visible and are not silently deleted.
- Any new full-scan failure or required-field gap triggers user discussion before
  further repairs. Commit only after stage acceptance; no automatic push. Only
  after stage I is accepted, finalize/review and implement stage II.

Independent review permits I-B/I-C implementation with the non-If activation and
body-bearing-binding provisions above. This approval excludes I-A and I-D and
does not authorize a stage commit or alteration of the existing diagnostic counts.

I-B/I-C implementation checkpoint: issuer tables and per-occurrence references
are now public in structure schema 3 and rendered in Markdown/HTML. Independent
limited code review passed. Local tests: 18 passed, 36 skipped (no TileLang).
Native r2 candidate `/data/home/ang.gao/development/issuer-slice-r2.8Rcbcs/repo`:
80 passed in 32.42 seconds, including all four primary examples through the public
structure entry. Three additional compiler-independent combination assertions
passed locally after that candidate. An earlier native run had three test
construction TypeErrors (omitted IfThenElse else_case), fixed without changing
production semantics. This remains an uncommitted partial implementation.

### 16.4 Pure-call classification substep (I-A0)

Plan for independent review: use the existing central `pure_value_call` contract
inside a scoped-expression branch classification helper. Traverse the captured
value and all nested arguments: any BufferLoad or non-pure Call remains runtime/
unresolved; physical thread variables imply participant_partition; otherwise
the captured expression is uniform. A missing captured value remains unresolved.
No binding, scalar state, diagnostic accounting or runtime-definition encoding
changes in this substep. Existing capture rejects opaque alias definitions, so
they cannot accidentally enter this path as untainted free variables. Tests:
pure bitwise/shift on CTA and loop coordinates; pure expression on thread IDs;
same expression containing BufferLoad; unsupported/collective binding followed
by pure arithmetic remains unresolved; original symbolic coordinates retained.
This isolates the confirmed Conv1D/Mamba classification defect without admitting
new calls, adding case-name rules, or claiming the remaining I-A design is done.

I-A0 checkpoint: independent limited code review passed. Native candidate
`/data/home/ang.gao/development/issuer-call-r2.yjELDp/repo` passed all 101
issuer, classification, structure-entry, structure-pass, context-traversal and
scoped-context tests in 26.81 seconds. An earlier test used an invalid TVM call
constructor for a TileLang operation; only the fixture constructor was corrected.

### 16.5 Explicit-input bound substep (I-D1)

The existing load-bound check examines a buffer's original shape expression but
does not substitute known shape parameters. Therefore an input with shape `(n,)`,
binding `n=128` and index `bx*4+j` can fail while the identical static shape passes.
Keep this separate from loop-exit summarization.

Proposed implementation: in the existing expression-context load-bound query,
substitute only available literal integer bindings into the shape expression.
Never substitute protected temporal variables or unavailable values. Use the
existing analyzer and original index expressions to prove the lower and upper
bounds. Do not mutate the buffer, indices, ranges, input recipe, dtype, definition
table or canonical expressions. Do not infer a missing shape binding from the
length of the input recipe. Existing non-constant, out-of-range and unavailable
cases retain their diagnostics; this is not a new arbitrary list interpreter.

Native tests must cover dynamic and static shapes, fill and explicit affine
lists, multidimensional bounds, missing shape input, out-of-range coordinates,
singleton protected axes and unchanged source metadata. Run the existing
expression/context and structure suites because ExpressionContext is shared.
Independent plan review precedes implementation; code review precedes acceptance.

I-D1 plan and limited static code review passed. Native r1 candidate
`/data/home/ang.gao/development/issuer-bounds-r1.NP8KWV/repo` passed 116 tests in
50.13 seconds. The review-requested additional public `input_context` int64-shape
test exposed a preexisting hydration limitation: ExpressionContext constructs an
int32 literal for an int64 variable, and TVM substitution rejects the type
mismatch before reaching the load-bound query. This is outside the agreed entry/
capture repair scope; the constructor is unchanged. Keep the exact mismatch as
a strict, narrowly matched known-limitation xfail, separately counted in results.
Unrelated failures remain failures; successful hydration becomes strict XPASS.
Do not claim public int64-shape input support from the manually typed unit tests.

Expanded native regression candidate
`/data/home/ang.gao/development/issuer-bounds-r3.N9YZBn/repo`: 360 passed,
1 narrowly matched known-limitation xfailed, 66.27 seconds. This includes existing
scalar/recurrence, loop/branch, expression-domain and kernel-context suites in
addition to the issuer/structure tests. The read-only symbolic-index probe now
reports no issues for either static or bound dynamic shapes; the min/max exit
probe remains unresolved as expected before I-D2. No new 273-case scan or
stage-level acceptance/commit has been performed for these incremental slices.

### 16.6 Idempotent loop-exit substep (I-D2)

Use a separate exit-summary proof type rather than pretending that min/max is a
constant-step recurrence. RHS invariance includes original buffer reads, aliases
and transitive definitions: folding an explicit input to a constant must not hide
an in-loop write or an address escape. A single unconditional direct update,
stable entry, compatible integer type and known positive count are necessary.
Only publish the result at the loop exit. The generic body remains symbolic and
must not receive the final min/max value. Zero iterations preserve entry; unknown
counts keep the zero-trip alternative.

First implementation slice: constant-RHS integer min/max, not an arbitrary
reduction interpreter. `recurrences.constant_extrema_exits(tree, axis, entry,
body)` returns immutable `IdempotentExitSummary` records (loop/store source,
buffer, operator, initial, RHS and final value). It does not modify either
context. The scoped visitor applies those summaries only after visiting and
exporting the symbolic body, retaining the records on the loop's public report.
The existing constant-step recurrence algorithm is unchanged.

Eligibility is deliberately syntactic and sufficient, rather than case-specific:

- Known positive serial trip count and initialized int32/int64 `local.var`
  scalar; one unconditional direct self min/max store with exact zero-index
  identity and true load/store predicates. No alternative view of that storage,
  local reallocation, or hidden/conditional additional update.
- For this first slice the complete loop body may write only that scalar.
  Inventory all original stores, including nested stores and alias views, not
  only stores found after simplification. All calls, including their annotation
  operands, must be centrally recognized value-only calls; any pointer escape,
  collective or opaque effect disqualifies this exit shortcut. This proves that
  external input buffers and their aliases cannot be modified by the loop.
- Resolve RHS against the generic-body context, with the modified scalar still
  invalidated and the loop/outer coordinates protected. Use the original RHS
  and the existing captured-definition chain, never just a pre-folded literal.
  Require a safe literal integer of the scalar's dtype after capture. Values
  captured in immutable pre-loop aliases remain frozen, not reread each round.
  A remaining coordinate, runtime read or unavailable definition gets no summary.
- A zero-trip loop retains the entry by existing behavior; one iteration uses
  the existing store/exit transfer. Unknown counts get no positive-count summary.
  Failure to qualify does not introduce a refusal or a new structural gate.

Tests include min/max and both operand orders, explicit filled-input indexed by
inner/outer coordinates, nested pure min/max, zero/one/many/unknown trip counts,
generic-body conditions not pruned with the exit value, RHS varying by iteration,
unavailable data, source-buffer writes (including alias views), target views,
conditional/multiple stores and opaque calls/address escapes. Verify the fixed
FP8 case only after these general tests. A successful exit-bound result does not
erase retained generic-body value notes or claim Stage I fully accepted.

Implementation checkpoint: independent plan and bounded code review passed.
`IdempotentExitSummary` uses identity equality; facts appear as exit-only records
in JSON/Markdown/HTML. Native r1
`/data/home/ang.gao/development/issuer-extrema-r1.SkFuc5/repo` passed 396 tests
with 1 known-entry xfail in 95.97 seconds. Native r2
`/data/home/ang.gao/development/issuer-extrema-r2.m00BwH/repo` additionally checks
int64 results and unsafe original RHS cancellation: its scoped suite passed
93 tests with 1 known-entry xfail in 9.91 seconds.

The unchanged fixed `fp8-lightning-indexer` case now derives both WS branches'
`cu_k_s_min=0`, `cu_k_e_max=1024` and `nbn_i` extent 16 from supplied inputs,
without executing the kernel. All 53 source nodes remain represented in 54
context occurrences; all 54 have issuer bindings, across 3 structural issuer
scopes. Structure time was 0.238 seconds (capture 1.423 seconds). Four generic
body accumulator-value diagnostics remain visible, so this is still reported
as limited, not silently relabelled complete. Workload/dependencies/latency were
not run. Their separation from structural required-use diagnostics belongs to
the remaining reviewed-before-implementation I-A slice.

Checkpoint scan started against the immutable r2 candidate: fixed 273 cases,
4 CPU workers, 900-second case timeout, `--stop-after structure`, output
`/data/home/ang.gao/development/issuer-extrema-r2.m00BwH/full-scan`, worker PID
2923354. TileSight remains `75428c41b7a1127497151a3db4316a1223d342cf` and the
TileOps catalog remains `ec7637d9bc886aceb861a4c99782ac9b42c614cf`. This is an
in-progress checkpoint, not final acceptance. Compare against the completed B3
scan, including all schema-3 issuer references, retained source nodes and entry
failures. New failures still require discussion before repairs. Do not commit
the stage before the remaining I-A contract and final catalog reconciliation.

## 17. Demand-directed expression analysis and definition identity

Current design authority: section 17.8 supersedes the initial global selection
strategy and eager runtime classification below. Sections 17.1-17.7 retain the
review/implementation history and failed-candidate evidence; they do not authorize
continuing the first implementation unchanged.

Status: proposed for independent review; implementation is not yet authorized by
that review. This section supersedes the remaining I-A proposal to evaluate every
binding. Existing completed slices and their evidence remain intact.

Checkpoint update: independent plan review passed, including the bounded
implementation as static demand selection plus the existing contextual
interpreter. A first candidate was implemented and tested, but has NOT passed
code review or stage acceptance. See section 17.7; the proposed status above
describes the plan's initial state, not an implementation approval claim.

### 17.1 Baseline and acceptance boundary

The immutable `issuer-extrema-r2.m00BwH/full-scan` checkpoint finished all 273
cases in 925.63 seconds: 219 structure-complete, 33 structure-limited, and 21
entry/capture failures. Compared with B3, the two explicit Conv1D cases and Mamba
Decode became complete; no case regressed. All 252 generated reports passed the
schema-3 reference checks. These are structure results, not latency results.

The user requires: review the plan, implement its agreed scope, run the catalog,
then summarize findings without fixing them. Once final catalog validation starts,
freeze the candidate. Do not repair production code, alter fixtures, relabel
unexpected failures, or start a follow-up fixing cycle on the basis of its results.
Entry/capture repairs remain excluded. No automatic commit or push is authorized.

### 17.2 Shared facts, different query roots

The structure pass must not evaluate ordinary data assignments as a side effect
of walking the tree. Building a definition index records facts, not values. Each
consumer selects its own query roots and uses the same position-aware lookup.

| Consumer | Query roots | Required result | Stop boundary |
| --- | --- | --- | --- |
| Structure/issuer | thread extents, loop bounds, branch/block predicates | symbolic structure, optional constants, participation classification | runtime computation or data content; retain the predicate, do not execute it |
| Workload (later stage) | operation sizes, multiplicities, count-relevant predicates and participant domains | symbolic/numeric workload | unavailable runtime-dependent count; report the affected quantity |
| Dependency (later stage) | access coordinates, synchronization operands, slot/generation/count expressions | symbolic access/synchronization relations | unsupported relation; report the affected relation |

`accum`, `logsum[i]`, shuffle results and random-number results are not independent
structure query roots. A predicate can reference them, but resolution stops at
the runtime leaf. The operation and original expression are still recorded. No
name-based special case is permitted. Cross-nested-loop counters such as Shared
Expert `gi` are retained, not solved by prefix sums or execution/unrolling in this
iteration. A known simple relationship may be reused only when already supported
and required by a selected query; do not broaden recurrence solving in this task.

### 17.3 Identity rules

Identifiers are local to one captured kernel snapshot. Report provenance supplies
the kernel/commit namespace. They are not cross-lowering or cross-version IDs.

| Identity | Rule |
| --- | --- |
| Source | existing `SourceRef.path`; two occurrences of the same compiler node have distinct source paths |
| Symbol | compiler Var/storage identity internally; deterministic declaration/first-reference source plus field ordinal in reports; names are display-only |
| Definition | source path plus definition kind and field ordinal; retain original RHS, dtype, lexical scope and incoming definition references |
| Use | source path plus operand field and expression-child path; a use is evaluated in that statement's entry environment |
| Context occurrence | existing normalized occurrence tuple; combines with a Use ID for a particular query, without changing the source definition |
| Query | stage, Use ID, occurrence and policy revision; never cache only by expression text or variable name |

Buffer identity is based on storage identity, with the original view and indices
retained. An exact private scalar cell can participate in scalar lookup. General
array contents, aliases and partial writes are not solved by this index; retain
them as memory references rather than choosing a writer by textual name. Do not
introduce a second data-dependency or region solver.

### 17.4 Contracts and recursive lookup

Use small immutable records in the central semantic contracts:

- `DefinitionRecord`: ID, source, symbol, kind, original RHS, dtype, enclosing
  scope, predecessor references and relevant branch/loop boundary references.
- `ExpressionUse`: ID, source, operand field, original expression and entry-state
  reference. No eager evaluation.
- `DefinitionIndex`: symbol/definition/use tables and structural entry/exit links.
- `ExpressionQuery`: stage, use, context occurrence, protected coordinates and
  policy. Structure policy owns the initial root selection.
- `ExpressionQueryResult`: retained expression, resolved expression when available,
  referenced definitions, classification, stop reason and affected output.

The exact records may be reduced during review if existing contracts can carry
the same facts. Do not duplicate `SourceRef`, `ScopedExpr`, loop domains or issuer
tables. Original compiler nodes remain internal; public records contain stable
references and printable expressions, not a TIR deserialization format.

Lookup rules:

1. Sequence: a use sees preceding definitions only. Definition RHS references
   the state before that definition, not a later reassignment. Immutable aliases
   therefore capture the correct old definition.
2. Lexical scopes: restore shadowed variables on exit; export only visible
   mutable scalar effects. Same textual names never merge distinct compiler Vars.
3. Branches: analyze both arms from the same entry. Retain a conditional join and
   both incoming definitions (including an unchanged arm); do not evaluate both
   arms as one sequence. A runtime condition stays runtime even through aliases.
4. Loops: keep the induction variable symbolic in the body. Distinguish entry,
   generic iteration and exit. Do not substitute an initial scalar value into all
   iterations or use a loop's final value in its body. Complex recurrence/join
   nodes are explicit stop points; zero-trip behavior remains visible.
5. Thread/WS partitions: identities and predicates remain scoped to their
   participant domains. A sibling role's stores are not earlier local definitions
   of the current role; cross-role synchronization remains a later-stage concern.
6. Calls: pure arithmetic may be represented/substituted; collective, random or
   opaque computation returns a runtime leaf. Never duplicate execution by
   substituting an effectful Call as though it were pure arithmetic. Preserve a
   result reference. Unknown effects cannot make a stale scalar constant valid.
7. Data reads: explicit supplied input contents may use existing safe lookup when
   requested; other array reads are runtime leaves. An address need not be solved
   merely to retain a data read in a structural predicate.

Query recursion is bounded by visited definition identities. Cycles terminate at
a retained loop/state reference, not by executing iterations. Existing compiler
substitution/simplification helpers remain shared; exact-region arithmetic checks
must not become requirements for syntactic expression retention.

### 17.5 Implementation sequence and retirement

1. Implement and test the immutable definition/use index and identity rules from
   the existing raw structure tree. No backend or normal-path switch yet.
2. Implement structure query-root selection and demand lookup, then route the
   existing context traversal's headers/predicates through it. Ordinary bindings
   and stores register definitions without eager RHS evaluation. Preserve existing
   supported constant-input/simple-bound behavior. Retire the eager structure-only
   binding/store evaluation route rather than retaining parallel competing paths.
   Legacy full-semantic consumers are not silently switched to the new query
   policy; their migration is a separate workload/dependency task.
3. Publish root queries, identity references and stop reasons through the existing
   JSON/Markdown/HTML structure report. Separate represented runtime conditions
   from missing structural interpretation. A retained runtime predicate is not a
   missing branch; a runtime loop count remains unavailable for numeric workload.
   No empty diagnostic list may be interpreted as complete workload or latency.
4. Independent code review, local tests and native focused tests; then freeze an
   immutable candidate and run the same fixed 273-case structure scan. Stop at a
   reconciliation report, including all unexpected failures and regressions.

### 17.6 Required verification

Identity tests: same names/different Vars, reassignment before/after a use, alias
capture, scoped shadowing, repeated source objects, different normalized
occurrences, stable IDs across repeat extraction, and every public reference
resolving within its report.

Demand tests: an unused shuffle/random/accumulator does not trigger a value query;
a used shuffle predicate retains a runtime result reference; data-dependent
branches retain both arms; pure parameter/thread arithmetic remains classified;
`logsum[i]` is a runtime leaf, never numerically interpreted; integer aliases of
runtime values do not become free uniform parameters.

State tests: sequential overwrite, branch joins including missing else, loop
entry/body/exit distinction, zero trip, nested-loop `gi` stop, protected loop
variables, sibling WS roles, opaque call effects and stale input bindings. No new
general recurrence, register layout, GPU execution, dependency inference or work
aggregation is introduced.

Catalog reconciliation: list all 273 outcomes, compare the 219/33/21 baseline,
inspect remaining diagnostics by selected query/affected output, and check all
source/occurrence/issuer/definition/use references. Show stage accounting changes
separately from genuinely newly resolved expressions. The 21 excluded entry
failures stay visible. The known public int64-shape hydration xfail stays separate.

### 17.7 First implementation validation: stopped without repairs

Candidate: `/data/home/ang.gao/development/expression-demand-r1.vQG77z/repo`.
The corresponding local changes are uncommitted. Local collection skipped all
11 new tests because TileLang is unavailable locally; this is not a passing
implementation result. Native `tests/test_expression_demand.py` ran 11 tests:
6 passed and 5 failed in 0.62 seconds.

All five observed failures hit the same implementation error: the existing
`handle()` local named `selected` (a selected CTA coordinate) shadows the new
outer demand-source set. Binding/store paths read an uninitialized local and
raise `UnboundLocalError`. Loops can also encounter the wrong local type. This
prevents the native run from validating later semantic behavior; six passing
tests do not establish correct integration.

Independent code review did not pass. Read-only native probes and static review
established the following additional findings (no source substitutions or patches
were used to bypass the integration error):

| Finding | Evidence and boundary |
| --- | --- |
| Supplied-input predicate loses existing constant resolution | A supplied fill-zero input tested against zero is classified runtime/complete with both arms active; the runtime shortcut does not consult supplied contents. Native confirmation. |
| Complex loop stop loses zero-trip entry demand | For initialization `s=4`, a zero-trip outer loop containing a nested write, and a later loop using `s`, the initializer is not selected. Index probe confirms the missing demand; final contextual behavior is blocked by the integration error. Simple zero-trip loops do retain their entry demand. |
| Predicated scalar store loses the unchanged alternative | Its definition omits the old scalar definition; initialization is absent from demand selection. Index probe confirms this, without establishing downstream execution. |
| Data reads through aliases have inconsistent stopping | `x=A[0]; if x>0` selects `x` for value interpretation with no runtime stop, whereas a direct `if A[0]>0` stops. Static/index confirmation; final contextual behavior is blocked by the integration error. |
| Public ordinary-memory identity is incomplete | Two distinct global storage objects with the same display name produce indistinguishable printed loads and empty reference lists. Native report confirmation. Original compiler objects remain distinct internally. |

No Call-annotation omission was confirmed in the native probe; it is not counted
as a defect. The review distinguishes confirmed inventory defects from final
contextual behaviors that could not be tested because of the integration error.

The user explicitly requested validation findings without fixes. No production
or test repair was made after this native validation. The known-failing candidate
has not been promoted to final catalog validation; the last completed fixed-273
baseline remains 219 complete / 33 limited / 21 entry-capture failures. No commit
or push was performed. Further implementation requires a subsequent agreed
fixing step; the candidate is retained for discussion, not accepted for release.

### 17.8 Revised strategy: position-aware queries before runtime classification

User agreement after the first review: keep a complete definition inventory,
select query roots per consumer, and resolve each root at its use position.
Do not compute a global selected-assignment set and then evaluate those
assignments opportunistically during structural traversal. Do not classify
BufferLoad, shuffle, or random results as runtime before checking applicable
facts and supported rules. This is a design revision, not a repair of candidate r1.

#### Ownership and identities

1. The immutable definition inventory records source definitions, references,
   lexical scopes, writes/effect boundaries, and branch/loop entry and exit
   alternatives. It does not compute values or discard definitions when a query
   stops. Ordinary array storage identities must also be recorded, not only
   private scalars; names and printed expressions are display-only.
2. A query request names the consumer stage, source use (statement plus operand),
   normalized occurrence, entry context, and policy revision. A whole-operand
   use may contain several symbol/storage references. Distinct references are
   resolved by compiler identity and source definition, not spelling. These are
   snapshot-local identifiers, not cross-lowering tracking IDs.
3. Structural traversal owns active axes, participant domains, predicates and
   CTA specialization. The query request and traversal state are separate
   objects; demand membership must not share mutable state with CTA selection.
4. Query results are separate from definitions. Memoization is scoped to the
   request context/policy. Cycle detection uses the active recursion chain;
   reuse of a completed definition is not a cycle. Stop reasons retain the
   affected target and its definition/reference chain.

#### One recursive rule for direct references and aliases

Start with a selected use, identify its definition at that position, follow the
definition's operands in its definition-time context, and apply the same source
rules regardless of the number of aliases. A captured read is not re-executed at
a later use: `x=A[0]; A[0]=...; if x>0` refers to the earlier read result.

| Reached source | Attempt | Retained outcome if not resolved |
| --- | --- | --- |
| Literal or bound parameter | Substitute the available fact | Unbound input remains an identified input reference |
| Loop/thread coordinate | Preserve symbolic identity and available domain; simplify without replacing the current loop coordinate by a representative iteration | Symbolic expression, not an unavailable runtime value |
| Alias or algebraic expression | Recursively query operands using their definition positions; use existing sound simplification | Preserve unresolved operands and reasons; aliases do not change stopping rules |
| Input-memory read | Consult explicitly supplied contents and supported index/bound evaluation, provided that fact still applies at the read position | Missing input content may imply runtime dependence; inability to establish address/validity is unresolved, not automatically runtime |
| Computed result | Try existing applicable facts and supported rules without executing or duplicating an effectful operation | Record runtime dependence only when established; unsupported operation semantics remain unresolved |
| Conditional definition | Retain written and unchanged alternatives; query the condition and applicable definitions | Keep conditional relation; do not discard the pre-write definition |
| Loop-carried state | Distinguish entry, generic iteration, zero-trip continuation and exit; reuse supported simple rules only when demanded | Complex nested `gi` remains unresolved in this iteration; stopping recurrence analysis does not erase its entry alternative |

Statuses distinguish constant, symbolic, established runtime dependence, and
unresolved analysis. Runtime is a result of attempted resolution, not a node-kind
admission rule. If unresolved semantics prevent deciding whether a result is
runtime-dependent, report unresolved rather than asserting runtime. Multiple
identified causes may be retained without masking implementation limitations.

The attempt is bounded: no kernel execution, simulation of tensor data, new
general recurrence solver, or prefix-sum solution for nested `gi`. No operation
result becomes an independent root merely because it appears in the syntax.
`accum` and `logsum[i]` are not structure roots; if a selected predicate refers to
them, the query checks applicable existing facts and stops with the appropriate
reference when those do not resolve the target. Classification must not depend
on variable names.

#### Consumers and reports

Structure selects thread ranges, loop headers and structural predicates.
Workload will select sizes/counts/participation-sensitive work. Dependency will
select access coordinates and synchronization operands. The latter two policies
are not implemented in this structure-stage change. They share definitions and
query machinery, not a single global required-variable set.

The shared machinery is explicitly consumer-neutral. The following interface
boundary is mandatory for later workload and dependency reuse:

| Component | Shared responsibility | Excluded responsibility |
| --- | --- | --- |
| Definition inventory | identities, definition-time references, source/operand/expression-child use locations, scopes and state alternatives for arbitrary recorded values | structure-specific filtering or deleting records not currently queried |
| Root selector | consumer chooses expression uses and requested outputs | a global assignment-evaluation list or separate copies of the resolver |
| Query resolver | position-aware lookup, recursive substitution, finite rule application, context-scoped results and stop reasons | workload aggregation, producer selection, overlap solving, or barrier state-machine analysis |
| Consumer | interpret shared results for structure, work or dependencies | mutate shared definitions or reuse a cached answer from a different context |

An abstract query accepts an expression/use reference, its entry context and
protected coordinates, and the requested form (for example, a retained symbolic
expression, constant, or a supported range). The stage label is attribution, not
a hidden switch selecting different definition semantics. With identical source
facts, context, requested form and rule version, different consumers must receive
equivalent resolution results. A downstream consumer may request an additional
fact without reimplementing alias traversal or the runtime/unresolved decision.

Do not equate a numeric interval with an exact access set. The dependency consumer
uses symbolic coordinates and reference identities to construct its own relations;
the workload consumer aggregates counts along the structural tree. These distinct
analyses do not turn the common resolver into a universal solver. Unsupported
requested forms are recorded explicitly rather than approximated silently.

The inventory distinguishes `A[0]` and `A[1]` by expression-child/use identities
while retaining their common storage identity; it also distinguishes equal names
with different storage. Repeated normalized occurrences retain their context
identity. Structural simplification must not destructively overwrite the facts
needed by a later consumer.

Acceptance includes a compiler-level reuse test: structure, workload-shaped and
dependency-shaped root requests address the same definition at the same use and
obtain consistent shared results without invoking workload/dependency engines.
Also test different roots, requested forms and contexts independently. This
validates the reusable boundary without claiming the later passes are implemented.

A retained conditional branch can be structurally complete while its truth or
active-thread count is unavailable. Report structural representation, query
outcome and affected downstream quantity separately. Do not hide an unsupported
definition rule behind a generic runtime label, or claim numeric workload from
structure completeness.

#### Revised verification and execution boundary

Before implementation, independently review this revision. Tests must pair direct
and alias-mediated uses with the same source facts, including bound/unbound input
contents, intervening writes, same-name distinct storage, runtime-result aliases,
conditional writes with unchanged alternatives, zero-trip nested loops, and
deferred `gi` state. Unused computation must not trigger value queries. Known
input controls must retain the baseline's supported resolution. Verify the
definition inventory independently of the query result.

The previous failed candidate and findings remain unchanged. This revision only
changes the plan. After a separately authorized implementation and code review,
freeze a candidate, run the fixed 273-case scan, and summarize findings without
post-validation fixes or fixture changes. No automatic commit or push.

Independent review of section 17.8 passed the revised design boundary (not the
failed implementation). It specifically requires per-expression reference
identities, finite query evaluation, and context/policy-safe caching. The additional
consumer-neutral interface requirements above reflect the user's subsequent
explicit reuse requirement; no production or test code was changed in this step.

### 17.9 Shared-query implementation slice (foundation verified; integration pending)

The first implementation slice is independent of structural normalization. It
introduces `QueryIndex`, position-specific `QueryReference` and `QueryDefinition`
records, `ExpressionQuery`, and `QueryResult`. `expression_index.py` inventories
the source tree; `expression_query.py` resolves an explicitly requested use.
Consumer labels are attribution only. Query memoization is local to one request.

State handling is part of the inventory rather than a second value interpreter:

- An alias records its operands' reaching definitions at capture time.
- Branch and predicated-write joins retain written and unchanged alternatives.
- Loop closure inventories the body once, collects its exported changes
  (including implicit pointer effects), and introduces entry/body/exit records.
  Only references captured inside the loop are rebound to generic-iteration
  state; aliases captured before entry keep their original definitions.
- Address aliases are followed through recorded definition references. Taking
  an address is not itself a write. Passing it to an uninterpreted effectful
  call records a possible modification, without attempting to execute the call.
- Allocation boundaries and buffer-view declarations are distinct. Scalar
  substitution requires a compatible definition view, not storage identity alone.
- Unknown or asynchronous scopes retain their internal records but do not
  publish their writes as known completed values.
- Simplification must not erase unchecked arithmetic intermediates. Input
  lookup uses supplied contents only at a compatible memory version and after
  index checks. Missing contents and unresolved addresses have different outcomes.

The initial static code review identified omissions in these boundaries. They
were addressed before candidate freezing. A subsequent independent static review
passed. Supplied-content view metadata is preserved by both context forks and
snapshot/restore; retained unresolved values are separated by result dtype/view.
The failed r1 structural integration has not yet been replaced. No new
full-catalog coverage result is claimed.

After independent review, validate the shared layer separately, record all
findings, and stop on failures without post-validation fixes. Only an accepted
shared layer proceeds to the atomic structural-entry migration: retire the old
global-selection mechanism, select structural query roots, and expose query
results in the per-pass report. Workload aggregation and dependency analysis
remain outside this slice.

#### Native validation of the frozen foundation candidate

Candidate: `/data/home/ang.gao/development/expression-query-r2.492eon/repo`.
Archive: `artifacts/expression-query-foundation-r2.tar`, SHA-256
`99ad201685687088dc361b987f75bfeca481fdbfc5a26d154c1ef1d655a8a47d`.
Validation used the existing remote TileLang environment, without GPU execution.

| Suite | Actual result | Duration |
| --- | --- | --- |
| `tests/test_expression_queries.py` | 36 passed | 0.44 s |
| `tests/test_scoped_context.py`, `tests/test_input_content_bounds.py`, `tests/test_expression_domains.py` | 73 passed, 1 expected failure | 24.17 s |

The expected failure is the already recorded input-hydration mismatch that binds
an int64 shape variable to an int32 constant. It was not introduced or repaired
in this slice. No new test failure was observed, and no source/test changes were
made after these native runs. The results validate the shared-query foundation
and the listed regressions only, not structural-entry integration, full-catalog
coverage, workload analysis, dependencies, or end-to-end latency. No commit/push
was performed. The next slice is the reviewed structural-entry migration.

### 17.10 Structural-entry migration plan

The shared foundation is verified, but replacing the call site alone would
retain two competing value interpreters. The migration therefore separates the
following responsibilities and retires the old assignment-selection path.

#### Interfaces and ownership

1. `build_query_index(raw_tree)` constructs one immutable inventory per captured
   kernel. It retains loop nodes needed by existing bounded summary rules as
   well as source/use/definition identities. It never evaluates tensor results.
2. `StructureQuerySession` owns the structural root selector, an
   `ExpressionResolver`, and recorded requests/results. It is local to one
   normalization run, not global or shared mutable state. Roots are loop bounds,
   physical-binding bounds, branch conditions, and block predicates. Bind/store
   RHSs are not independent structural roots. Descendant expression references
   are followed only when reached from one of these requests.
3. `normalize_context` owns recursive structure, active symbolic axes, range
   constraints, participant splitting, inactive children, and WS grouping. It
   requests each root at its normalized occurrence and supplies the contextual
   facts. It no longer evaluates ordinary Bind/BufferStore statements or merges
   mutable scalar values; their effects and alternatives already live in the
   definition index. Unknown structures remain represented with local issues.
4. `ExpressionResolver` owns all definition-time value resolution. Direct reads
   and aliases use the same rules. Canonical current-loop coordinates remain
   symbolic; CTA selection and participant ranges constrain a query without
   rewriting the canonical launch domain. Physical/thread coordinates are not
   temporal scalar recurrence axes.
5. `StructureQuerySession.finish()` returns an immutable `StructureQueries`
   record containing the shared index, declared roots, and actual per-occurrence
   results. Reports serialize these facts without re-running an analyzer.

Synthetic constraints used only to partition a known CTA/thread domain are
derived from already-resolved domain facts; they are not a second source-value
parser. Original physical binding minimum/extent expressions must themselves
have recorded use identities rather than bypassing the resolver.

The query-to-structure adapter carries status and reference provenance, not just
the returned expression. Runtime/unresolved placeholders are retained result
identities, not known parameters: they must not be classified as uniform merely
because their compiler representation is a `Var`. Only resolved constant or
symbolic results can enter truth/range pruning. Runtime and unresolved conditions
retain both arms and produce conditional/limited issuer facts as appropriate.
Test direct and alias-mediated predicates through both branch classification
and issuer binding.

Loop headers form one evaluation boundary. If one bound has a possible pointer
effect on storage read by another bound, their source uses must not both borrow
the old entry value and imply a false zero-trip loop. The index must retain that
common effect boundary; unknown operand evaluation order is not guessed. Test
`opaque(&s)` in either minimum or extent with the other bound reading an entry
`s=0`, including retention of the body and continuation. This protection belongs
to definition inventory, not a post-query syntax shortcut in structural traversal.

#### Bounded loop summaries must survive the ownership change

Before switching the entry, preserve the previously accepted constant-step and
constant-RHS min/max cases as demand-driven shared rules. Do not run an eager
summary sweep over every loop, and do not reconstruct a mutable context by
evaluating all preceding assignments.

- A loop-state query first resolves its entry definition, bounds, and relevant
  update operands using the same reference resolver. Use the existing bounded
  recurrence/exit rule predicates and arithmetic checks; factor their rule
  implementation if necessary, rather than adding a second general interpreter.
- Constant-step rules may produce a symbolic generic-iteration value and a
  distinct exit value. Constant-RHS min/max provides an exit fact only; it must
  not replace the generic iteration's incoming state with the final value.
- Zero and single iterations retain the verified foundation behavior. Unknown
  trip counts, nested/conditional recurrences, unsupported views, escapes and
  complex `gi` remain local unresolved results, with their entry alternatives
  intact. No simulation or new prefix-sum solver is introduced.
- A rule result is tied to its source definition, occurrence, context and read
  view. It must not leak through a query cache into another scope or query form.
- Existing helper tests that exercise bounded rules remain. Assertions about
  eagerly populated structural scalar tables are replaced by queries of the
  same semantic values at actual control uses, not by weakened expected values.

#### Retirement and reporting

Delete `expression_demand.py`, `DemandSelection`, and the obsolete
`DefinitionRecord`/`ExpressionUse`/`DefinitionIndex` contracts after replacing
their references. Keep only the new shared inventory. Remove the selected-source
set, runtime-syntax shortcut, selected-assignment evaluation, and eager scalar
state/recurrence ownership from `context_traversal.py`. Do not leave a legacy
fallback behind the new entry.

Update the structure report schema and text renderer together. Report declared
roots separately from executed occurrence queries (inactive roots need not run).
Each result includes its use, occurrence, status, retained expression, referenced
definitions, and stop reasons. Runtime dependence and unresolved analysis remain
distinct. A retained binding with no query is not a failed expression and does
not create a diagnostic. Expose loop summaries through the query that consumed
them, not as a promise that every loop has been analyzed for values.

The later workload and dependency engines are not migrated in this slice. Their
existing modules remain; the structure query session must not import them to
execute workload/dependency analysis. Reusing a small bounded arithmetic rule is
not permission to run those passes. Any downstream assumption about eagerly
populated structure snapshots must be identified explicitly, not silently fed
empty values or claimed to work.

#### Review and validation sequence

1. Independently review this plan before implementing the migration.
2. Implement/review the bounded shared loop-rule integration first, preserving
   the supported semantic examples without global assignment evaluation.
3. Replace structural traversal wiring and report projection atomically; retire
   old contracts and tests that specify the rejected global-selection design.
   Add direct/alias controls, supplied-input conditions, no-query accum/logsum,
   zero-trip effects, nested-loop symbolic headers, WS/participant scopes,
   occurrence-qualified identities, and report-reference closure tests.
4. Independently review the code before freezing a validation candidate. Run
   shared-layer and structural tests, then all four primary examples (GEMM,
   GQA, GELU, Sum) against the frozen baseline, then one elementwise example,
   then the fixed 273-case structure-only scan. The four-example gate precedes
   the elementwise and catalog gates. Check structure/report integrity and
   unchanged full-model outputs separately; no new NCU collection is required.
5. Compare the scan with 219 complete / 33 limited / 21 entry-capture failures.
   List case-level transitions and query reasons, separating entry failures from
   structural representation and numeric-value limitations. Stop and report
   failures/regressions; do not repair code or change fixtures after validation
   without further discussion. No automatic commit/push.

#### Entry-contract preparation and native verification

The section 17.10 plan passed independent review after explicitly adding query
status propagation and the common loop-header effect boundary. A preparatory
entry-contract slice has been implemented and independently reviewed:

- `structure_queries.py`: structural root selection, one session per run,
  per-occurrence capture, immutable `StructureQueryLog`, and pure report output.
- Runtime/unresolved results retain their identities in the query log but expose
  no value for structural pruning. Branch classification consumes status first.
- The shared index records physical-binding bounds and applies the common header
  effect boundary before recording loop-bound references.
- Report output passes through the existing exact-builtin `fact` normalization.
  A query reference links a contextual expression to its occurrence result.

This is preparation, not public-entry activation: `context_traversal` and
`structure_pass` still use the old unaccepted r1 wiring. No extra active runtime
route has been added. The bounded loop-rule migration and atomic replacement/
retirement remain required before structural-entry acceptance or a full scan.

Frozen candidate:
`/data/home/ang.gao/development/structure-query-entry-r3.O6GEWH/repo`.
Archive: `artifacts/structure-query-entry-r3.tar`, SHA-256
`7d272ba3a4a3327bf76a834e213325e781cd3ab5893b9666f4dae9444a41ec41`.

Native command scope: `tests/test_structure_queries.py`,
`tests/test_expression_queries.py`, `tests/test_scoped_context.py`,
`tests/test_input_content_bounds.py`, and `tests/test_expression_domains.py`.
Actual result: **123 passed, 1 expected failure in 26.28 s**, including 14 new
entry-contract cases. The expected failure remains the previously recorded int64
shape hydration mismatch. No new failure was observed. No source/test changes
were made after validation, and no commit/push or full-catalog scan was performed.

#### Bounded loop-rule integration: r4 validation failure

The next slice reuses the existing constant-step and constant-RHS min/max rules
inside the shared, demand-driven expression resolver. Query results carry loop
summaries and definition references. Generic-iteration step expressions remain
distinct from exit values; min/max summaries apply only at the exit. This slice
does not activate the new structural entry.

Independent static review required two additional boundaries before freezing:
an update must read the loop's incoming state rather than an intervening opaque
pointer effect, and temporary loop ranges must preserve the axis dtype without
mutating the caller's context. Tests were added for direct/aliased effects,
int32/int64 ranges, narrowed caller ranges, and repeated queries. Static review
then passed, authorizing native validation only.

Frozen candidate:
`/data/home/ang.gao/development/query-loop-rules-r4.lGKBPp/repo`.
Archive: `artifacts/query-loop-rules-r4.tar`, SHA-256
`1f68ff3fb9b52b33d0f4bca75c9b2de4f6e841254532498f1d098ed6c0d53485`.

Native validation ran `tests/test_query_loop_rules.py` together with the five
r3 test files listed above. Actual result: **14 failed, 141 passed, 1 expected
failure in 22.62 s**. All 14 failures reached the same confirmed adapter defect:
`expression_query.py` reads `ScalarRecurrence.store`, while the shared contract
defines `ScalarRecurrence.update`. Thirteen failures are new loop-rule cases;
one is an existing expression-query regression. The expected failure remains
the unrelated int64 input-shape hydration mismatch.

The exception prevents validation of the affected constant-step paths and their
later state/range checks. Passing min/max and other boundary tests does not
establish acceptance of this slice. Correcting the field reference alone has
not been tested and must not be presented as sufficient to pass the suite.

Per the agreed validation discipline, implementation stopped after recording
the failure. No source or test repair, public-entry switch, full-catalog scan,
commit, or push followed this validation. The r3 result remains the last passing
preparatory checkpoint; the old public-entry wiring is still pending replacement.

#### Authorized r5 correction and native verification

After review of the r4 findings, the user authorized a correction without changing
the query strategy. The sole source change relative to r4 is the step-proof
lookup from `p.store` to `p.update`. `prepare()` supplies the update's source in
that field; the separate min/max exit contract continues to use `store`.
Independent review passed before native validation. The test files are unchanged.

Archive: `artifacts/query-loop-rules-r5.tar`, SHA-256
`1073592c0407d381e33b67d7b9d99384937597737961a5f79c3d003af8ad5a44`.
An initial isolated extraction omitted the supporting `tools` directory and
produced 152 passed, 3 import failures, and 1 expected failure in 1.74 s. That
incomplete test environment is retained at
`/data/home/ang.gao/development/query-loop-rules-r5.QRfqCZ`; it is not an accepted
validation result.

The complete candidate copies the r4 repository and overlays the same r5 archive:
`/data/home/ang.gao/development/query-loop-rules-r5-full.NDeraN/repo`.
Source/test directory comparison confirmed that only `expression_query.py`
differs from r4. The same six-file native test scope produced **155 passed,
1 expected failure in 22.04 s**. All 14 r4 failures are resolved; the existing
int64 input-shape hydration expected failure remains unchanged. The sibling
`validation.log` and `exit-code` retain the run result.

This accepts the bounded loop-rule preparatory slice, not the public structural
entry or full-catalog coverage. Atomic structural-entry replacement, retirement
of the old demand mechanism, independent review, elementwise validation, and
the fixed-catalog structure scan remain subsequent work. No commit or push was
performed in this correction.

#### Public-entry cutover acceptance order

The user explicitly requires the four primary examples before the elementwise
smoke test. For the cutover, compare each example with the r5 frozen repository
using identical TileLang/TileSight versions and request parameters. Retain raw
structure coverage, issuer/WS classification, query/report references, and the
full-model latency and diagnostic outcomes as separate observations. The full
model still owns its existing workload/dependency path; successful structure
tests alone do not demonstrate unchanged model behavior. A pre-existing failure
in the baseline is not a successful example and must be reported as such.

Do not proceed to elementwise or the catalog scan if any primary example
regresses or cannot complete. Freeze and report a validation failure before
making further implementation changes.

#### Cutover implementation pending acceptance

The replacement `normalize_context` traverses domains and occurrences only. It
queries source controls through `StructureQuerySession`; ordinary bindings and
stores remain in the definition inventory without eager evaluation. The old
global-selected visitor, `expression_demand.py`, and its five obsolete contracts
are removed. The bounded scalar helpers remain available to their existing
consumers and to explicitly requested shared queries, not as a structural sweep.

Structure schema 4 publishes declared roots and executed occurrence queries,
with status, reasons and loop summaries attached to the query that consumed
them. `ContextNode.exit_summaries` is retired: an unqueried loop does not claim a
summary. Runtime and unresolved controls retain both arms and cannot supply a
pruning value. Source-use references and occurrence-qualified query references
remain distinct.

Tests of eager scalar tables are being replaced with demands at equivalent
control/value uses. Numeric expectations are retained. This includes the older
multi-iteration constant overwrite expectation; it must not be weakened merely
because the initial shared rule set concentrates on step and min/max summaries.
The old global-demand test file is retired; shared inventory tests plus the new
public-cutover tests cover identities, aliases, unused values, supplied inputs,
inactive roots and report-reference closure. This section records implemented
intent, not a passing review or acceptance result.

#### Cutover static review: three blocking contract gaps

Independent code review did not pass the cutover. No candidate native tests,
primary-example acceptance, elementwise smoke test or catalog scan followed it.
The following findings are static counterexamples, not measured scan outcomes:

1. **Constant overwrite at a loop exit.** For
   `s = 0; for k in range(3): ...; s = 1; after(s == 1)` (with `s = 1`
   unconditionally inside the loop), the last reaching definition is a scalar
   write but has no self-read. The shared step/minmax rule requires a self-read,
   so the query returns `loop_state_rule_unavailable` rather than the expected
   exit value 1. Preserve the existing numerical expectation. A future rule
   should resolve the final reaching write at the exit, keep zero-trip entry
   separate, and never use an exit fact as generic-iteration incoming state.
2. **Unsupported execution scopes disagree between owners.** Structural traversal
   retains blocks with unknown annotations, iterator/match-buffer binding or init
   as unknown context, while the definition index can export their scalar writes
   as definite. For `s = 0; unknown_block { s = 9 }; if s == 9`, the later query
   can incorrectly prune an arm. The structural scope classification and inventory
   exit treatment must share one support contract. Retain definitions and affected
   entry/body alternatives, but do not certify an unknown scope's body exit.
3. **Seed scalar definitions are retained but not consumed.** A caller's
   `ExpressionContext.assign_scalar(s, 7)` survives in snapshots but a use with no
   inventory definition currently returns `private_cell_entry_unavailable`.
   Seed values need an explicit entry-definition/view contract and must be used
   only if no intervening indexed definition/effect supersedes them. The same
   direct/alias rules and existing unknown-state reasons must apply.

The reviewer also requires actual read/control queries for allocation visibility,
scope non-escape and prior invalidation tests. Assertions against snapshot tables
alone no longer exercise these obligations after eager scalar mutation is removed.
The min/max tests' conversion to explicit queries retains their numerical and
negative-case requirements; no regression expectation is to be weakened.

Schema 4 reference projection and retirement of old demand call sites had no
additional static blocker in this review. They are not independently sufficient
to accept the cutover. These three contract gaps require a coherent follow-up
design/review before further implementation; no fixes were applied after this
review. The frozen r5 repository remains the passing preparatory checkpoint.

Four-example **baseline only**: the unchanged r5 repository passed the four
`test_estimate` cases for GEMM/GQA/GELU/Sum plus
`test_hand_written_warp_specialized_gemm`, `test_attention_roles_and_barriers`
and the two `test_memory_bound_kernels` cases: **8 passed in 171.59 s**.
Log: `/data/home/ang.gao/development/structure-cutover-baseline.bWrVzX/examples.log`.
These retain the existing latency, launch, roles, barriers and work assertions;
they do not validate the new cutover. An earlier invocation at
`structure-cutover-baseline.uHJncb` had a shell argument-quoting error and collected
no tests; the successful run used explicit test node IDs instead.

### 17.11 Close cutover contracts without reinstating eager interpretation

All three corrections belong to the shared definition/query contract, not to
separate structure, workload or dependency interpreters. Stage root selectors
remain independent. No global assignment replay or runtime execution is added.

1. **Loop exits use the final reaching definition.** Add a bounded exit-only
   constant-overwrite rule for known positive, representable serial/unrolled
   loops. The inventory's final reaching definition must be an unconditional
   exact private-scalar store with the requested view. Resolve its RHS through
   the same recursive query under the full symbolic iteration range; accept only
   a constant independent of any unresolved loop-carried state. Do not select a
   particular iteration or simulate the loop. Conditional stores, intervening
   effects at the exit, unknown scopes and nested-loop exits remain their own
   definition kinds, not scalar overwrites. Zero iterations still select entry;
   generic-body queries never consume the exit constant. Existing step/minmax
   rules remain distinct. Report the exit rule and source definition identity.
2. **One scope-support function.** Centralize syntax-level block/attribute support
   in a pure structural helper consumed by both context traversal and definition
   inventory. Unsupported block iterator/init/match-buffer/annotation forms and
   unknown body wrappers retain their subtrees, but all affected outward storage
   gets a scope-exit record with entry/body alternatives. `async_scope` remains
   traversable while its affected completion values are deferred. Unaffected
   storage remains usable. Local allocations are explicit inventory definitions;
   their values cannot escape scope or silently inherit an external seed value.
3. **Seed definitions are entry facts, never a fallback after a write.** Snapshot
   caller private-scalar values, views and invalidation reasons for each query.
   Read them only at a missing entry definition, including unchanged/zero-trip
   alternatives. An indexed write/effect always wins over a seed. Require the
   same private-cell view, index and predicate checks as source reads; preserve
   dtype and definition-time expression identity. Do not re-substitute a stored
   entry expression using later bindings. Propagate prior invalidation reasons.
   Ordinary tensor contents continue through their existing explicit-input path.

Test obligations include real queries (not just table snapshots): zero/one/many
overwrite exits, generic-body state, conditional overwrite and post-write escape,
unsupported block exits versus unaffected storage, local allocation visibility
and non-escape, direct/aliased seed reads, mismatched views, seed invalidation,
intervening writes/effects and unchanged/zero-trip seed alternatives. Retain the
older numerical expectations. Review this plan before implementation and review
the code before freezing native tests. A failed validation stops further fixes.
The four primary-example gate precedes elementwise and the full catalog scan.

#### Implementation and frozen r6 validation

The three contracts above were implemented and independently reviewed with a
limited static PASS before native execution. This is not acceptance of the
cutover. The shared scope helper is `semantics/scope_support.py`; the definition
inventory exports uncertain scope exits and explicit allocation definitions.
`ExpressionResolver` owns an immutable entry snapshot and reports consumed entry
facts separately from source definitions. Constant overwrites are an exit-only
summary and do not replace generic loop-body state.

Test monitoring was updated explicitly: a final unconditional `s = 3` is an
overwrite exit rather than a min/max exit; an unused pointer alias does not imply
an escape, while a subsequent effectful call through that alias remains a
negative case. Runtime private-array reads retain both branch arms.

Frozen candidate: `structure-query-cutover-r6.iuAmuJ`, under
`/data/home/ang.gao/development/`. The input archive SHA256 is
`f0b2ea7b1f4cfc1fba7ef37dc6077122b73f24161bfac8c08ff9dd1e755bd799`.
Supporting files came from the frozen r5 repository; `src` and `tests` were
extracted into a fresh directory, so retired files were not retained by overlay.

Native validation of 14 shared-query/structural test files, excluding primary
examples, returned **307 passed, 8 failed, 1 known xfailed, 12 deselected in
37.24 s**. The saved process exit code is 1. Evidence is in
`structure-query-cutover-r6.iuAmuJ/shared-structure.log` and
`shared-structure.exit`. Local `compileall` passed. Failure classification:

| Count | Finding | Interpretation |
| --- | --- | --- |
| 4 | New seed-contract tests construct a single-statement `SeqStmt`, prohibited by this TVM version | Test construction fails before the resolver; invalidation, view, index and predicate checks are not validated by these four cases |
| 1 | Escape test expects `definition_rule_unavailable:effect`, but receives `memory_version_unresolved` | Value remains unavailable and the loop is not pruned; the diagnostic assertion is stale |
| 2 | Symbolic inner bound `i + 1` becomes unavailable when the outer range is symbolic | Structural expression retention is incorrectly coupled to safe algebraic simplification |
| 1 | A known runtime shuffle value, through an alias and `+ 1`, becomes unresolved | The same simplification gate overrides runtime classification |

The last three failures point to `ExpressionResolver.finish`: failure to prove
that an algebraic rewrite is safe currently marks arithmetic as uninterpreted,
even when the original typed expression can be retained without that rewrite.
Expression retention, rewrite permission, and numerical/domain evaluation need
distinct contracts. This is a finding for discussion, not a repair applied to
the frozen candidate. Existing overflow-negative tests must remain meaningful.

No implementation or test repairs followed this validation. Candidate primary
examples, elementwise smoke and the 273-case scan were **not started**. The r5
four-example baseline remains valid only for r5; no r6 no-regression claim is made.

### 17.12 Separate expression retention from numerical interpretation

The r6 findings require a contract correction, not separate exceptions for a
loop bound or shuffle. The shared query resolver keeps the original typed
arithmetic after resolving definition references. `symbolic` means that this
expression is retained; it does not certify a mathematical-integer rewrite,
finite range, or constant value. Known runtime producers remain `runtime`
through pure arithmetic. Missing definitions and unsupported operations remain
`unresolved`, including through aliases and parent expressions.

Implementation scope, subject to independent plan review:

1. `finish` uses the existing finite-width safety check only to permit rewriting.
   If that check fails, preserve the rebuilt typed expression without adding an
   unresolved status. Safety is checked recursively before simplification, so
   an overflowing intermediate cannot disappear by cancellation in its parent.
2. Numerical consumers retain their own obligations. A requested range must pass
   the safety check before querying bounds. Supplied-input indexing/predicates
   must pass it before content lookup, including alias-expanded expressions.
   Constant requests cannot accept a merely retained symbolic expression.
   Existing branch partitioning checks original arithmetic before proving an
   arm; loop summaries still require a concrete result. No runtime execution,
   axis substitution, eager assignment replay or new solver is introduced.
3. Update the four tests that construct prohibited single-child `SeqStmt`
   objects to use the child directly when no prefix exists. Update the stale
   effect diagnostic assertion while retaining checks that the extent is
   unavailable and the loop body is not pruned.
4. Test the distinction explicitly: unbounded `i + 1` remains typed/symbolic;
   runtime arithmetic remains runtime; unsafe cancellation is retained rather
   than folded and cannot prune a branch, supply a constant/range, establish a
   recurrence summary or index supplied contents. Bounded safe arithmetic must
   still support numerical results. Run identical queries for all three stage
   labels to confirm consumer-neutral semantics.

Review implementation before freezing the next candidate. Validation remains:
shared/structural suite, four primary examples (structure plus end-to-end
latency/role/barrier/work assertions), elementwise smoke, then the fixed full
structure scan. Stop and summarize new failures rather than repairing them
during acceptance. The r6 snapshot and failure evidence remain unchanged.

#### r7 review and validation checkpoint

Both the §17.12 plan and implementation received independent static PASS. No
additional evaluation-state field was introduced: the retained typed expression
is the source for subsequent numerical checks. Runtime/unknown status remains
producer-derived; supplied-content and range consumers check safety before
invoking their evaluators.

The frozen native candidate is
`/data/home/ang.gao/development/structure-query-cutover-r7.xDwYFf/repo`.
Archive SHA256:
`2323f7b8489af53e24de9c697788bb4c3bc845c01c1de048d73888137ba1edce`.
Source/tests were frozen before validation; no implementation or test repair
was applied during this run.

- Shared/structural suite: **328 passed, 1 known xfailed, 12 primary-example
  cases deselected**, 37.92 s (`shared-structure.log`, exit 0).
- Four-primary-example structural checks: **12 passed**, 48.32 s
  (`primary-structure.log`, exit 0).
- Four-primary-example end-to-end checks: **8 passed**, 176.35 s
  (`primary-end-to-end.log`, exit 0). These are the same four latency assertions
  and launch/role/barrier/work assertions as the frozen r5 baseline, without
  changing expected values or tolerances. This is regression validation, not
  a new latency-accuracy claim or a new NCU collection.
- Elementwise smoke, `abs-regcopy-bf16-67108864`: structure complete, 14 source
  nodes and 14 normalized occurrences, no issues or missing sources; all 22
  executed structural queries constant. Workload/dependencies/backend were not
  requested by this structure-only run.
- The fixed **273-case structure-only scan** was started only after the above
  stages passed. Output: `structure-query-cutover-r7.xDwYFf/full-scan`, worker
  PID 1719831. At this checkpoint it is running; no full-catalog acceptance or
  coverage improvement is claimed yet. Compare its final results with frozen
  `issuer-extrema-r2.m00BwH/full-scan` (219 complete / 33 limited / 21 entry or
  capture failures). Summarize remaining findings without modifying the frozen
  candidate during validation.

#### r7 completed scan and input-view regression diagnosis

The r7 scan finished: **224 structure complete / 28 limited / 21 entry or capture
failures**, 273 cases, zero missing-node cases and zero report failures. Scan
time was 1061.29 s (worker lifetime 1071.19 s). Against the older 219/33/21
checkpoint, 11 cases improved and 6 regressed from complete to limited.

All six regressions were independently reproduced without changing resolver
answers: DSA basic decode, MHA paged no-split decode, NSA selected attention,
paged no-split decode, sliding varlen attention, and varlen attention. Their
provided input declarations and failing reads reference the identical Buffer
objects, with equal dtype, shape and offset. Explicit dense strides such as
`(1,)`, `(2,1)` and `(256,256,256,1)` trigger the query-specific blanket rejection
of any nonempty strides. This is an input-view compatibility regression, not
lost input contents or evidence of a changed kernel. Recovery after removing
that obstacle still requires validation; downstream gaps may remain.

### 17.13 Input views: coordinate equivalence without stale-value reuse

Input recipes describe values in the logical coordinates of their declaration,
not a raw physical-memory dump. The query resolver must not reject a declaration
merely because its layout is explicit. This slice does not add arbitrary view
remapping, tensor-write execution, or region-sensitive input-value updates.

Plan for independent review:

1. Centralize the query's coordinate-view comparison in a small view helper.
   An identical declaration uses its own logical coordinates directly. Distinct
   views must share the same data identity, scope, dtype, shape, offset and axis
   separators. Equal explicit strides are accepted. Implicit strides and explicit
   dense strides are equivalent for constant shapes with no axis separators;
   separated output axes must retain their existing exact layout. Symbolic metadata must
   already be structurally equal, with no new symbolic layout solver.
2. Reuse one constant-shape dense-stride constructor in this helper and the
   existing `accesses.storage_compatible` normalization. Keep the raw TIR Buffer
   and SourceBuffer representations: do not serialize TIR expressions to prove
   symbolic equality, introduce a second storage registry, or change the
   dependency engine's geometry/layout admission in this slice.
3. Remove the query-local nonempty-stride/zero-offset blanket check. Same-view
   nonzero offsets and strided layouts do not change a recipe's logical indices.
   Different offsets/strides/shapes requiring coordinate conversion remain a
   reported lookup limitation. Keep bounds, predicate and finite-width checks
   before input-content evaluation.
4. Preserve the source-position definition inventory without modification.
   An indexed write/effect takes precedence over entry contents. A scalar alias
   bound before a write retains its old value; a fresh load after a write cannot
   fall back to old input contents. Ordinary writes still invalidate the whole
   storage for value queries; partial tensor-state simulation is out of scope.

Tests must cover identical explicit dense/non-dense declarations and nonzero
offsets, implicit/explicit dense equivalence, distinct equivalent views, negative
   dtype/shape/offset/stride/storage/scope/axis-separator cases, and definition-time alias versus fresh
reads after writes through a different view. Include direct/aliased expressions
and all three query stage labels. Existing dependency layout and byte-alias
tests remain unchanged and must pass.

After plan PASS, implement and obtain independent code review. Freeze r8 before
native acceptance: shared/structural tests plus view/dependency regression tests;
the six real structure cases; the four primary examples (structure and the same
end-to-end assertions); elementwise; fixed 273-case structure scan. A diagnostic
in any of the six recovery cases stops later stages. No implementation or test
repairs during validation: summarize failures for discussion. No automatic
commit or push is authorized by this slice.

Static code review additionally required an equal-separator counterexample:
shape `(2,2)`, separator `(1,)`, implicit layout yields output coordinates
`(i,j)`, whereas explicit `(2,1)` yields `(2*i,j)`. The pinned native
`tvm/src/tirx/ir/buffer.cc`, `BufferNode::ElemOffset` lines 294–305, confirms this
distinction. Restrict implicit/explicit normalization to no separators; identical
declarations and already equal layouts still work. This refinement was applied
before native validation and returned for independent code review.

#### r8 validation checkpoint

Independent plan review and final static code review passed before freezing
`/data/home/ang.gao/development/structure-query-cutover-r8.0rcyC7/repo`.
Archive SHA256:
`86f5b62cc9a432b5ff48735beddb65938a50c695975cefedd4903c7c1e1e5818`.
No implementation or test changes are permitted during this acceptance run.

- Shared/structural and input-view suite: **376 passed, 1 known xfailed,
  12 primary cases deselected**, 23.76 s.
- Existing dependency/layout regression tests: **4 passed**, 0.42 s.
- All six real r7 regression cases recovered **complete structure coverage**,
  with no issues or missing source nodes; reports completed. Results are in
  `six-cases/acceptance.json`, and `six-regressions.exit` is 0.
- Primary-example structural checks: **12 passed**, 43.38 s.
- Primary end-to-end regression checks: **8 passed**, 177.59 s. Expected latency
  values and tolerances were unchanged (GEMM 1399.526 us, GQA 448.343 us, GELU
  67.970 us, Sum 36.049 us; relative tolerance 1e-4). This verifies regression
  stability, not agreement with newly collected hardware measurements.
- Elementwise smoke, `abs-regcopy-bf16-67108864`: structure complete, 14 source
  nodes and normalized occurrences, no issues or missing nodes; 22 constant
  structural queries.
- The fixed **273-case structure-only scan** started after all preceding checks
  passed: `structure-query-cutover-r8.0rcyC7/full-scan`, worker PID 2426625.
  Full-catalog results are pending. Compare against both the r7 224/28/21
  checkpoint and the older 219/33/21 checkpoint; summarize findings without
  repairing code during validation.

Structure completion is not a claim of complete workload or dependency
analysis for the six recovery cases or the structure-only catalog scan.

#### r8 final acceptance and deferred structure findings

The fixed scan completed all **273 cases** (worker exit 0): **235 structure
complete / 17 limited / 21 entry or capture failures**. Scan time was 984.36 s;
worker lifetime was 994.45 s. Against r7, 11 cases became complete, with no
regressions, missing-node cases, or report failures. The six recovery cases,
four paged-prefill variants, and FP8 Lightning Indexer account for the 11 gains.

The user accepted this checkpoint on 2026-10-22. A pass does not require every
catalog case to be complete before the next pass can be developed. Keep the
findings below attributable to the structure/query stage; revisit them after
the staged pipeline is connected. They are not new global admission gates.
The 21 entry/capture failures remain outside this slice.

| Deferred cases (exact case IDs) | Recorded query/structure limitation |
| --- | --- |
| `argmax-cta-f16-8192x8192`, `argmin-cta-f16-8192x8192` | Data-dependent comparisons, memory versions, and unavailable shuffle results |
| `attention-dense-fp8-s8192` | Loop-state rule and branch participation |
| `attention-nsa-compress-s8192-h16-d128`, `attention-nsa-topk-s8192-h16-d128` | Memory versions and branch participation |
| `grouped-gemm-nt-m8192-g8` | Supplied-input index, memory versions, and branch participation |
| `moe-align-count`, `moe-align-small`, `moe-contiguous-aligned-scan` | Memory versions and branch participation |
| `moe-fused-topk`, `moe-grouped-gemm-tight` | Loop state, memory versions, and branch participation |
| `rope-position-ids` | Supplied-input lookup reports `SCALAR_STATE_UNSUPPORTED`; branch participation |
| `shared-expert-dense-down`, `shared-expert-dense-gate-up` | Memory-version query for loop extent `k_iters` |
| `topk-selector` | Memory/loop state, allocation, `tl.access_ptr`, atomic return-value rules, and branch participation |
| `unmapped-gqa-ws-persistent-causal-8192`, `unmapped-gqa-ws-persistent-noncausal-8192` | Loop-carried control counters and branch participation |

These labels are observations, not 17 confirmed implementation bugs. Subsequent
triage must distinguish runtime-content dependence, unsupported static rules,
and reporting policy. Do not execute kernels to resolve data results, silently
zero unavailable work, or hide upstream diagnostics in later pass reports.
Continue with a separately reviewed workload-pass plan, then validate the four
primary examples, elementwise, and the same fixed catalog. Summarize new scan
findings before any repair.

## 18. Workload pass: implementation plan after structure acceptance

Status: overall direction and C1a detailed plan independently reviewed PASS;
C1b operation rules and C2/C3 retain their separate implementation reviews.
Base commit: `6b2656a`. This section
supersedes the earlier requirement that every structural diagnostic must be
resolved before Stage II. The accepted structure stage remains immutable during
this slice; its 17 limited cases are deferred, not reclassified as complete.

### 18.1 Input, outputs, and ownership

The workload pass consumes `StructureResult.normalized_root`, the existing
`QueryIndex`, contextual snapshots, and issuer bindings. It must not invoke
`Walker._stmt`, reconstruct control flow from a flattened operation list, solve
dependencies/barriers, assign hardware resources, or call TileSight.

Use a small `semantics/workload/` package with `operations.py` (local decoding),
`queries.py` (root selection), `aggregate.py` (recursive counts), and `pass_.py`
(orchestration/report projection). Public immutable contracts remain in
`semantics/contracts.py`:

- `OperationFact`: stable identity `(source, occurrence, expression_path)`,
  operation family, context/issuer references, operand facts, synchronization
  metadata, per-invocation quantities, and local diagnostics. One statement may
  produce several facts; helper expressions are not independent tile operations.
- `WorkQuantity`: metric and unit, formula, numeric value when available,
  basis (`scalar_invocation` or `collective_invocation`), owned axes/group domain,
  and status (`exact_numeric`, `exact_symbolic`, `runtime`, `unresolved`). Logical
  read/write bytes retain memory scope and operand identity; they are not cache
  transactions. An unknown quantity is never a numeric zero.
- `ScopeWork`: source/context identity, typed aggregate expressions, child/leaf
  references, local issues, and affected metrics. Aggregate forms are explicit
  `Sum`, `Repeat`, `Choice`, or `DomainSum`, not strings used as solver inputs.
- `WorkloadResult`: operation facts, scope summaries, independent query log,
  local findings, and references to inherited structure findings. Coverage and
  numeric availability are distinct, reported per metric and per subtree.

The formulas are workload results, not replacement source expressions. Loop and
thread symbols in the structure artifact remain unchanged. Initially report
per-CTA formulas; a grid-wide total must explicitly integrate CTA coordinates,
not multiply one sampled CTA by grid size. Kernel latency selection is deferred.

### 18.2 C1: local operation facts and workload queries

`extract_operations(structure)` visits each contextual occurrence once. Reuse
the existing `operations.py` call classification and tile-family vocabulary.
Move reusable local decoding/counting rules out of `analyze.py` callbacks into
pure helpers where possible; do not copy the Walker or inherit its full-region,
dependency, ring-binding, or hardware admission requirements.

Register root demands before resolution: operation extents/dimensions, dtype
widths, reduction axis/initialization flags, multiplicity-related loop bounds,
and execution predicates. Scalar expression syntax is counted, not numerically
executed. Do not recursively demand accumulator/data-result values merely to
count arithmetic. A data value may be demanded only when it reaches one of the
declared count/control roots, with the same shared resolver stopping rules.

The index currently records whole statement operands. Add consumer-neutral
subexpression-use projection identified by parent use and child path, preserving
definition-time reference IDs; querying one size argument must not evaluate its
entire enclosing tile call. The resolver already supports internal
`query_use(..., child_path=())`: expose a default-empty `ExpressionQuery.child_path`
and reuse that traversal, without cloning QueryUse or rebuilding references.
Include the path in query identity and reports; invalid paths produce an explicit
unresolved query diagnostic, never a fallback to evaluating the entire call.
Buffer dimension metadata not already indexed must
be captured at its declaration scope. No value lookup by display name, second
definition registry, or workload-specific expression evaluator is allowed.

Initial rule coverage targets GEMM, copy, fill, reduction, scalar/elementwise
expressions, and explicit synchronization records. GEMM records `2*M*N*K`
FLOPs per collective invocation. Reduction exposes its arithmetic convention
(e.g. N-1 combines for a fresh N-element reduction, accumulation separately).
Copy records source/destination logical element extents and dtype-sized bytes;
tail validity and issued tile size are separate quantities when they differ.
Scalar loads/stores and full/partial tiles do not require dependency overlap
solving. Synchronization is retained as metadata/events, not invented FLOPs or
an assumed zero latency. Unknown calls remain local operation gaps.

Source arithmetic counting must not call `_count_ops` or `env.subst`: those
currently combine value substitution, CSE, FMA fusion and engine assumptions.
Count a binding RHS at its definition occurrence once; a consumer Var references
the result and does not expand/recount that RHS. Distinguish eager `Select`
operand evaluation from lazy `if_then_else` arm evaluation. Arithmetic FLOPs and
operation-class counts have separate documented units; no hardware engine is
chosen by the source work pass. Reuse the vocabulary, not the old fused pipeline.
Address arithmetic is excluded from data FLOPs; if exposed later it must use a
separate address-operation metric. Shuffle is counted per participating lane
where appropriate, not automatically once per collective group. Unknown context
retains operation candidates without asserting execution; a retained binding
does not make syntactically countable RHS arithmetic unknown.

Issuer identity is not independent collective-group cardinality. Each operation
rule must declare its owned axes/group domain; unknown group multiplicity makes
only the affected quantity unresolved. Neither the number of issuer IDs nor the
number of member threads establishes independent collective invocations.

First implementation checkpoint (C1a) is deliberately bounded: expose and test
subexpression queries, request identities and report projection using the
existing resolver. Test direct/aliased arguments, definition-time bindings,
same-name variables, inactive sibling calls, protected loop coordinates, query
form/context isolation, invalid paths and round-trip report fields. No operation
extractor, source-counting convention, aggregation, or public stage cutover is
introduced in C1a. Review its code and run native tests before proceeding to
the per-family operation rules.

### 18.3 C2: recursive aggregation

`aggregate_work(structure, operations)` follows the accepted tree:

- Sequence sums executed work; it does not infer execution-time serialization.
- Loop sums a per-iteration formula over the captured range. Constant work uses
  multiplication; dependent/nested ranges retain `DomainSum` unless supported
  arithmetic resolves them exactly. Do not sample k=0 or enumerate tensor data.
- Branch uses the captured predicate. Known conditions select the live arm;
  symbolic conditions retain `Choice`/guarded sums. A loop-dependent condition
  remains inside the loop sum. Missing runtime values do not justify summing both
  mutually exclusive arms or using a default maximum-arm value.
- Physical participation refines the counting domain. Scalar per-thread work
  counts participants; collective work counts independent groups, not member
  threads. Each metric records axes already included in its invocation size.
  Logical tile lanes and physical thread distribution must not multiply twice.
- WS reuses ordinary recursion inside each role and sums executing role work.
  Common operations count once. Distinct role IDs alone neither duplicate work
  nor imply parallel timing; no barrier/round dependency solve occurs here.
- Inactive nodes contribute exact zero due to proved inactivity. Unknown nodes
  contribute a named unknown term; known siblings remain separately available.

Bounds, predicates and group ownership unresolved by current rules remain local
findings. The workload pass must not opportunistically repair the deferred
structure/query cases to improve this scan.

### 18.4 C3: public stage and migration

Expose `stop_after="workload"` in the API, example runner, case runner and
background scanner. Use the same capture/structure artifacts in sequence and
serialize recorded facts only. Add a workload report section in JSON and human
reports, listing quantities, source/issuer links, counting basis, formulas and
local/inherited findings. Dependencies, Program, and latency remain `not_run`.
No `structure.coverage_status == complete` prerequisite is introduced.

Keep the existing end-to-end route unchanged until this independent pass is
validated. Label that route as not yet migrated, not as an oracle for the new
pass. Later pipeline integration must replace duplicate legacy workload owners
and consume these facts, rather than maintain two permanent implementations.
Do not remove dependency logic merely because it shares old work helpers.

### 18.5 Acceptance and checkpoints

Obtain independent plan review before implementation and code review after
each C1/C2/C3 slice. Tests must cover source/occurrence identity, per-metric
unknown propagation, direct/aliased size roots, no eager tensor-value execution,
symbolic loop preservation, partial/scalar/full accesses, both branch/loop
nestings, overlapping predicates without double counting, zero/one/many trips,
thread subsets, collective vs scalar work, WS/common work, and dtype byte units.
Use hand-computed counts, not old/new-parser agreement as the correctness test.

Before the catalog scan: validate GEMM, GQA, GELU and Sum (new pass counts and
unchanged existing end-to-end assertions), then an elementwise smoke. Finally
scan the fixed 273 cases at the workload stage. Verify every eligible source
occurrence is accounted for, issues are local and visible, and downstream stages
did not execute. A completed scan with diagnosed limits is an acceptable
checkpoint; unknown work is not silently considered complete. Summarize results
and discuss any new failures before repair. Commit only reviewed/validated
checkpoints; do not change case inputs or kernels to manufacture success.

### 18.6 C1a implementation checkpoint

The shared query contract now accepts an optional child path, preserving the
original operand/reference/definition identities. Invalid paths produce a local
diagnostic; empty paths retain existing behavior and query identity. Paths are
included in query identities and report records. This adds no operation-work
extractor, aggregation, or public workload stage.

Independent static code review passed; its additional multi-level positive test
was included before native validation. Frozen candidate:
`/data/home/ang.gao/development/workload-c1a.vg4bxj/repo`.
Archive SHA256:
`eb3af0f939f41d31c8c51ed4fb217f2718468e80aa7683b032d1eb1c2790cf80`.
Shared/query/structure tests: **388 passed, 1 known xfailed, 12 primary cases
deselected**, 30.66 s. Primary structural checks: **12 passed**, 31.82 s.
Primary end-to-end checks: **8 passed**, 163.49 s, using the unchanged latency,
launch, roles, barriers and workload regression assertions. No source or test
changes were made after this candidate was frozen. This bounded checkpoint does
not claim workload-pass coverage; the C1/C2/C3 catalog acceptance remains pending.

### 18.7 C1b: explicit reduction and scalar-expression work

Status: plan and implementation independently reviewed; frozen native validation
is recorded below. This implements the user's
explicit-reduction versus scalar-expression distinction, not implicit reduction
recognition, aggregate workload, or the new public stage.

Add immutable `LocalWorkQuantity`, `OperationFact`, and `OperationWorkResult` to
the centralized contracts. An operation fact owns source, normalized occurrence,
expression path, context/issuer reference, execution status, explicit local
guard/predicate paths (including arm polarity), family, name,
quantities, and local diagnostics. Quantity fields are metric, unit, formula,
availability, basis, optional buffer identity/scope, and internally covered axes.
The result holds operations, inherited issues, and the workload query log.
Report projection is pure and JSON-compatible. Candidate facts under inactive
or unknown contexts keep that status; numeric single-invocation work is not a
claim that the operation executes.

`semantics/workload/operations.py::extract_operation_work(structure)` recursively
visits the accepted ContextNode tree without altering it. It obtains issuer
bindings by occurrence, not actor-name guesses. Count standalone binding RHS,
store RHS/store, and evaluated expressions; every binding occurrence includes
its RHS (including body-bearing LetStmt), followed by normal body traversal.
Loop/branch headers and address
arithmetic are control/metadata, excluded from these local data-work metrics.
Scalar Var references never expand definitions for counting.

1. Explicit `tl.tileop.reduce` is recognized by the central TILE_FAMILIES table.
   Query only region extents, reducer name, axis and clear flag through the
   existing index/resolver with protected scope axes. Decode region wrappers as
   metadata, never as reads of their pointer argument. No buffer layout or
   dependency admission is consulted. Each invocation reports logical reads,
   writes, combine count, optional absolute-value operations, and sum FLOPs for
   floating types. R is the original region extent at the reduction axis; O is
   the product of the other original region extents, including unit dimensions.
   Out-of-range axes, negative extents, or unverified/mismatched destination
   cardinality prevent exact combine counts; independently known source and
   destination access amounts remain available. O=0 has no output work. For
   R=0 and O>0, clear still writes O identities (no combines); accumulation
   retains the accumulator with zero combines and uses the documented logical
   read/write convention, not a claim about optimized machine instructions.
   For reduction length R and output cardinality O, a fresh
   reduction uses `O*max(R-1,0)` combines; accumulation uses `O*R`, with separate
   accumulator reads. The rule describes algorithmic work, not lowered shuffle
   or synchronization instruction counts. The scalar invocation case `R=1`
   and the valid zero-work cases require explicit tests.
2. Ordinary scalar expression nodes use source syntax: Add/Sub/Mul/Div/etc.,
   registered pure/math/shuffle calls, BufferLoad and BufferStore. Record one
   fact per expression occurrence, without CSE, FMA inference, `env.subst`, or
   executing scalar data. Basic floating Add/Sub/Mul/Div contribute one FLOP
   per scalar lane; comparisons/SFU/integer operations use operation counts,
   not arbitrary FLOP equivalents. Vector widths are explicit; unsupported
   widths are local unknown quantities. Reads/writes are logical dtype-sized
   bytes with scope/operand identity, not unique-address or cache counts.
3. Eager Select counts both value expressions and its condition. Lazy
   `tirx.if_then_else` records then/else expression facts with local guard-path
   references; it does not add both arms into an unconditional total. Predicated
   accesses retain their predicate reference. No lazy guard is evaluated here.
4. `acc[0] = acc[0] + A[k]` remains ordinary scalar work, including its read and
   write facts. No `_combiner`, recurrence, overlap, or implicit reduction pass
   is called. The later structure reducer supplies K invocations.
5. Explicit synchronization/register-control calls remain identified event
   facts without arithmetic work/latency assumptions. Other tile families are
   retained as `operation_rule_pending` until their own small rules land; do
   not recurse through their metadata as scalar math. Unknown scalar calls
   remain local gaps; preserve identifiable argument work without claiming
   unknown execution/evaluation semantics are fully known. Such argument facts
   carry an explicit unknown-call-evaluation guard through report serialization.

Reuse source identity and pure vocabulary classification only. Workload root
queries reuse the original index and restored contextual scratch; no second
symbol table, control traversal, or value interpreter. Add one query/report
helper under workload if needed, not a new general framework.

Validate with hand-computed local facts: explicit sum/max/min/abssum, clear vs
accumulate, scalar source/target, symbolic bounds, same-name bindings, dtype
widths, lazy vs eager arms, duplicate syntactic expressions, alias RHS counted
once, hand-written accumulation, inactive/unknown contexts, inherited structure
issues and unknown operation siblings. Test that the extractor never calls
legacy Walker, `_count_ops`, dependencies, or backend. Native validation includes
shared/query/structure regressions and the four unchanged example end-to-end
checks. Full-catalog workload acceptance remains at C3; C1b reports pending tile
families honestly and is not a coverage claim. Code review precedes frozen
validation; report failures rather than repairing the acceptance candidate.

### 18.8 C1b implementation checkpoint

`semantics/workload/operations.py` now produces occurrence-owned local operation
facts and a detached JSON report. Explicit reductions retain the original axis
and region cardinalities. Scalar expressions are counted from syntax without
expanding Var uses, inferring FMA/CSE, or executing tensor values. Handwritten
accumulation stays scalar. Loop/thread multiplicities and conditional selection
remain the responsibility of the next aggregation stage.

Independent review required two corrections before freezing: retained symbolic
extents must pass the shared finite-width arithmetic safety check before a
nonnegative proof, and report projection must normalize all fields through the
existing `fact` helper. Tests cover both, including an overflowing intermediate
hidden by algebraic cancellation and recursive exact-builtin JSON checks.
Quantities have identity equality, not partial value equality that ignores their
formula. The pinned TIRx IfThenElse fixture supplies its explicit else argument.
The production revision passed independent static review before native testing.

Frozen candidate: `/data/home/ang.gao/development/workload-c1b.wzUlni/repo`.
Archive SHA256:
`b162471d88debb19e9a539ef92114d08a1671cdd47e20f32cae00e1660f98807`.
Shared/query/structure/local-work tests: **423 passed, 1 known xfailed**, 29.89 s.
Primary structure tests: **12 passed**, 29.24 s. Primary end-to-end validation:
**8 passed**, 213.22 s. The unchanged regression assertions cover GEMM, GQA,
GELU and Sum latency, launch configuration, roles, barriers and workload-related
environment facts. Latency reference values remain 1399.526, 448.343, 67.970 and
36.049 microseconds respectively (relative tolerance 1e-4); these are model
regression references, not accuracy claims. No source or test changes were made
after this candidate was frozen. All three native stages exited successfully.

This slice deliberately has no public workload-stage entry or aggregate totals.
Other tile families remain explicitly pending. It does not change the existing
model/backend path or claim a full-catalog workload acceptance.

### 18.9 C1c: remaining single-invocation tile rules

User clarification: per-operation work is the immediate deliverable. Do not
make recursive loop/branch/thread aggregation a prerequisite of this stage.
Keep context/issuer references and protected iteration variables; do not replay
control flow, multiply by loop trips/threads, or rebuild dependency relations.
The C2 aggregation design remains separate, not part of this implementation.

Scope: add GEMM, copy and fill to the same local extractor and report. Reuse a
small region decoder for reduction and the new rules. It reads the original
region wrapper and resolves only extents through indexed child-path queries.
Direct scalar BufferLoad operands have one element per original dimension.
Vector-indexed BufferLoad/Ramp/Broadcast regions remain local unsupported region
forms; they are not treated as one cell. Scalar-coordinate vector-typed cells
retain their own dtype lane width.
It does not evaluate the region's pointer load, data values, strides or indices.
Unsupported region forms keep local diagnostics and independent quantities.

Pinned TileLang sources inspected on the validation host:
`tilelang/language/gemm_op.py::_gemm_impl` emits 19 arguments: A/B/C regions,
transpose flags at 3/4, M/N/K at 5/6/7, policy at 8, clear at 9, stride/offset/
packing/wait/barrier/C coordinates thereafter. `language.copy` normalizes two
regions; `language.fill` emits a destination region and fill value. Use this
call contract, not the old Walker's layout, full-buffer or dependency admission.
Native registry inspection confirms `gemm` and `wgmma_gemm`. The legacy vocabulary
also contains `gemm_py`, but it is not registered in this pinned compiler; do not
invent its ABI from the family name. Retain `gemm_call_schema_unverified` if met.

- GEMM: query M/N/K and retain transpose/clear attributes and the exact call
  spelling. Count `2*M*N*K` floating operations per declared matrix invocation,
  with nonnegative, integer-safe dimensions. Integer GEMM uses a separate
  arithmetic-operation count, not floating FLOPs. A/B declared reads and C
  declared writes are region-sized; C's declared read is zero for clear=true,
  region-sized for clear=false, or an explicit symbolic choice for symbolic
  clear. An exact symbolic selector must be a safe scalar bool or a safe integer
  expression proved to lie in {0,1}; retain its typed AST. Runtime/unresolved
  placeholders, constants such as 2 and unsafe flags make only C reads unknown.
  Do not execute the accumulator or infer its initialization from order.
  Unknown flags do not invalidate independently known matrix dimensions.
  Classify arithmetic from all A/B/C types: scalar floating inputs/accumulator
  yield FLOPs, scalar integer inputs/accumulator yield arithmetic-operation
  counts; mixed integer/floating, unknown or vector types remain unclassified.
  Multi-CTA annotations retain a local group-accounting limitation; do not claim
  per-CTA apportionment. No engine selection or hardware pricing.
- Copy: all three registered spellings share the region-sized rule. Record each
  side independently using its own dtype, including type-converting copies,
  partial regions and scalar operands. Report `declared_read_bytes` and
  `declared_write_bytes`, never physical traffic or bounds-clipped effective
  accesses. Different source/destination extents retain a local range-selection
  diagnostic rather than assuming broadcasting or inventing iteration space.
  Effective tail masking/clipping is explicitly not evaluated in this slice;
  retain the original operation reference for the later access analysis.
- Fill: report declared destination elements and write bytes. Do not query the
  fill value or count pointer metadata as reads. No FLOPs are invented for a
  constant assignment.

Add optional immutable attributes to OperationFact for rule parameters and
measurement interpretation; serialize through the existing detached `fact`
projection. Mathematical products and symbolic clear choices use LocalWorkFormula,
not finite-width source arithmetic. Keep existing reduction/scalar quantities
unchanged. Validate arity locally, with no global rejection of other operations.

Tests: known hand counts, all registered spellings, transpose and clear flags,
symbolic dimensions retaining loop coordinates, zero/negative/unsafe dimensions,
integer versus floating GEMM, partial/scalar/mixed-dtype copy, independent known
side with an unresolved opposite side, unknown fill data, unsupported arity and
region forms, same-buffer operands, inactive/unknown contexts and detached JSON.
Instrument no calls to legacy Walker, dependency or backend paths. Exercise
local extraction on the four captured primary structures before checking their
unchanged end-to-end results. Plan review precedes implementation; code review
precedes frozen native tests. A failed frozen run is diagnosed and recorded,
not patched in place. No full-catalog workload acceptance or public stage switch
is claimed here.

### 18.10 C1c implementation checkpoint

Plan review accepted the single-invocation scope after making the symbolic-clear
selector contract explicit. Independent implementation review passed after
scalar-coordinate checks were added to the shared region decoder. The vector
index limitation is not a demonstrated catalog failure: source inspection and
text searches over 267 saved r8 reports found no Ramp/Broadcast expression.
The user accepted retaining this local limitation without expanding this slice.

Implemented GEMM, copy and fill rules retain original occurrence/context/issuer
references. They do not aggregate loops/branches, infer dependency overlap,
choose hardware resources, or change Program/TileSight input. Declared operand
bytes are explicitly separate from effective or physical traffic. Unknown flags
affect only the relevant quantity; unknown regions do not erase known siblings.

Frozen candidate: `/data/home/ang.gao/development/workload-c1c.QajQFa/repo`.
Archive SHA256:
`3cae6c4390bca29842351fe1d26fb097107defca09975fb1efcecaaa8c887d8e`.
Native validation completed successfully:

- Shared/query/structure/local-work: **456 passed, 1 known xfailed**, 38.14 s.
- Primary structure/local-work: **16 passed**, 51.81 s. This includes the four
  new real-middle-IR local extraction checks, with the later backend disabled.
- Primary end-to-end: **8 passed**, 218.58 s. Unchanged latency references and
  launch/role/barrier checks all passed for GEMM, GQA, GELU and Sum.

No source or test changes were made after freezing. This accepts the bounded
single-invocation rule checkpoint, not recursive totals, public workload entry,
full-catalog workload coverage, or migration of existing latency consumers.

### 18.11 Single-operation workload stage infrastructure

Implement `stop_after="workload"` alongside the existing structure stop. The
execution chain is entry -> capture -> structure -> operation_work, then return.
The public artifact/pass/CLI name is uniformly `workload`; `operation_work`
denotes only the internal extractor function family, not a second stage name.
Reuse the exact accepted StructureResult, including issuer/query indexes; do not
rebuild or replay it in the workload extractor. Limited structure/input findings
do not block operation extraction. No aggregation, dependency interpreter,
Program construction, residency, TileSight loading, NCU or latency is requested.
The default full-model path remains unchanged and is not silently migrated.

Publish stage execution status separately from interpretation coverage. The
workload artifact contains single-invocation facts, queries, and a summary with
operation/quantity counts, family counts, local diagnostic codes and unresolved
quantity counts. Structure/input findings remain in their own artifact and in
an explicitly inherited-context summary, not counted as local workload bugs.
Local limitations do not fail execution; empty work is a valid completed result
only when extraction ran. An extraction exception marks workload failed while
preserving completed structure. Entry/capture/structure failures leave workload
not_run. Reports never fabricate zero work for failed extraction.

API and report changes: add workload artifact to Profile; distinguish active
stage in failures. Extend the existing staged bundle to JSON, Markdown and HTML
without a synthetic Perfetto timeline or latency tables. Markdown lists each
operation identity/path, context/issuer/status, quantities/formulas/units/basis,
conditions, attributes and diagnostics. Link to the same preserved structure
artifact. Rendering uses recorded JSON only. Keep owned-file cleanup behavior
when replacing a previous model bundle; do not remove unrelated files.

Tools: propagate workload through examples/run.py, explicit-case runner and
detached background scanner. Record requested scope, per-stage statuses, local
coverage, inherited structure/input limitations and report status in the case
ledger. Coverage outcomes distinguish completed/limited local workload,
entry-or-capture failure, structure failure, workload failure, timeout and worker
failure. Count report failures separately even if analysis completed. Do not
classify an intentional stop as missing latency. Preserve unique output folders,
attempt identity and source/catalog fingerprints. Add a readable coverage.md and
stage fields to coverage.csv; no new parser or alternate test catalog.

Validation: independent plan review -> implementation -> independent code review
-> frozen native candidate. Test stop-before-backend, limited inputs, empty work,
workload exception preserving structure, entry/structure failures, diagnostic
retention, detached JSON/Markdown/HTML, stale output cleanup, scan classification
and CLI forwarding. Run four primary examples through the public workload entry
and unchanged model checks, then Abs, then start the complete pinned 273-case
catalog in the background. Record scan findings without changing the candidate;
discuss parsing changes separately. No requirement of universal pass or latency.

### 18.12 Workload-entry acceptance record

Independent plan and code reviews passed. The code review closed main-CLI
forwarding, workload-import failure attribution, single-case stdout fields and
CSV inherited-context retention before freezing. The API, main CLI, example
runner and case/background tools use the single stage name `workload`.

Frozen candidate: `/data/home/ang.gao/development/workload-entry-r1.YZFOG7/repo`.
Archive SHA256:
`8451e460ba8c69b351b721af0f880513bf953d1f32680b771ee8e1646b5866f0`.
Native validation completed before the catalog scan was launched:

- Shared infrastructure/structure/workload/report tests: **487 passed, 1 known
  xfailed**, 42.93 s.
- Primary structure/local-work/public-workload-entry tests: **20 passed**, 45.95 s.
- Unchanged primary model end-to-end tests: **8 passed**, 203.65 s.
- `abs-regcopy-bf16-67108864`: structure and local workload complete, **5 operation
  facts / 7 quantity facts**, zero unresolved quantities and zero local diagnostic
  codes. Workload extraction took 0.01568 s. JSON, Markdown and HTML were written;
  aggregation/dependencies/Program/analysis correctly remained not_run.

Abs reports two declared copy operations (4096 bytes per side per invocation),
one scalar read (2 bytes), one abs operation and one scalar store (2 bytes).
These are not summed across loops/threads or presented as kernel totals.

The frozen **273-case** background workload scan is running at
`/data/home/ang.gao/development/workload-entry-r1.YZFOG7/full-scan`, PID 3287339.
The initial checkpoint had 7 results: 5 local-workload complete and 2 limited
(`copy_range_selection_unverified`), with zero report failures. This is not the
final scan result. Source/tests remain frozen; findings are recorded, not fixed.

### 18.13 Shared access descriptions and workload vocabulary (implementation plan)

The frozen scan finished: 273 cases, 170 workload-complete, 82 workload-limited,
21 entry/capture failures, no structure/workload execution or report failures.
Seventy cases contain 263 numeric copy pairs differing only in unit dimensions;
two of these also contain four symbolic NSA copy pairs. Twenty-six cases have
unclassified calls (14 overlap the copy cases). No changes were made to that run.

The accepted boundary is structure -> independent workload and dependency
consumers. Put syntactic operation/operand access records in StructureResult,
not in the workload module. Identity is source + contextual occurrence +
expression path + operand position. Preserve storage identity, original view,
indices, extents, strides/compact-layout marker, element offset, dtype, access
mode, predicates and context/issuer references. Do not flatten coordinates,
remove unit axes, substitute active loop coordinates, or solve alias overlap
while decoding. Unknown fields are local; they do not invalidate known lengths.
Represent scalar addresses, tile regions and linear access_ptr spans distinctly.
Address/descriptor arguments are metadata, not implicit data reads. Structure
reports expose these records without running workload or dependency analysis.

Workload queries only extent/control operands through the existing position-aware
resolver. Copy reports independent declared bytes; equality of operand shapes is
not an acceptance condition, and effective clipping/mapping remains not_evaluated.
Retain typed symbolic formulas separately from extent validation. Do not turn an
unsafe/unresolved expression into an exact quantity by algebraic cancellation;
unverified ranges remain visible instead of deleting the formula. No new general
address-overlap solver or dependency consumer migration belongs in this slice.

Centralize supplementary call descriptions with pinned TileLang source schemas:
address/descriptor metadata; loop-break and async-barrier events; tile/scalar
atomic add; inclusive cumsum; RNG initialization/generation; thread allreduce.
Count source-level operations, not physical lowered instructions. Atomic work
records updates and logical RMW bytes, not cache transactions. Cumsum records
logical scan combinations, not a guessed parallel algorithm. RNG records init
and sample counts, not guessed FLOPs. Thread allreduce preserves tuple arity,
predicate/reducer/participant information; report only quantities whose scope
is known, and keep missing collective details local. External calls retain
external_implementation_unavailable and are never guessed from helper names.
Do not broaden legacy parser acceptance accidentally by modifying shared legacy
validation tables; new descriptive schemas may live beside those tables.

Acceptance: independent plan review, implementation, independent code review,
then freeze. Tests cover shared structure records, scalar/partial/unit-axis and
mixed-dtype copies, symbolic/unsafe extents, control/address argument exclusion,
atomic RMW and return-value no-double-counting, scan axis/zero length, RNG counts,
allreduce scope and external gaps. Run four primary stage/model examples, Abs,
then the pinned 273-case workload catalog. Summarize frozen failures without
further fixes. No commit/push or latency-consumer change is included implicitly.

### 18.14 Shared access/vocabulary implementation checkpoint

The plan and implementation passed independent review. `StructureResult` now
owns `OperationSite` / `AccessDescription` records (structure report schema 5).
The workload pass iterates these sites; it no longer recursively inventories
scalar expressions or independently decodes region operands. Storage and view
identities are separate, original typed coordinates/strides/element offsets,
access masks and predicates are retained. Structure Markdown/HTML/JSON expose
the unsolved inventory. Dependency consumers remain unchanged in this slice.

Supplementary descriptive schemas are independent of legacy admission tables.
Atomic logical RMW counts, inclusive scan combinations, RNG initialization/sample
counts and scoped thread-allreduce counts are supported. Descriptor/address and
control/synchronization calls are recorded without invented arithmetic or zero
hardware-cost claims. External implementations remain explicitly unavailable.
Allreduce uses the same literal tuple-size schema in both passes; missing or
partial participant domains and undecodable outputs retain local diagnostics.
Collective-group counts are distinguished from per-thread result accesses.

Development verification found only report-version assertion updates in the
existing test set; the updated tests retain all other assertions. Review also
closed allreduce schema/participation/output-diagnostic handling and preservation
of store predicates. New positive/negative tests cover those boundaries.

The NSA diagnostic was localized with a read-only probe: the symbolic extent
`min(32, (i_c + 1) // 32 - i_loop * 32)` is successfully resolved, but the restored
workload context contains CTA/thread ranges and no range for `i_loop`. Both the
finite-width safety and nonnegative checks fail. The mathematical work formula
is retained with unresolved availability. Completing correlated symbolic-loop
range validation is a recorded gap, not guessed from a representative iteration.

Frozen candidate: `/data/home/ang.gao/development/workload-vocabulary-r1.SYnc4T/repo`.
Archive SHA256:
`eff2bd51167058f8d6af75f5ec5edf1dc35a0b4b0e8f4d7376ffbea19006e540`.
Native unit/infrastructure tests: **509 passed, 1 known xfailed**, 30.35 s.
Primary structure/workload-stage tests: **20 passed**, 46.76 s.
Primary model regression: **8 passed**, 164.20 s. Existing GEMM/GQA/GELU/Sum
latency, launch and role/barrier assertions passed unchanged. Abs also completed
with 5 operation sites, 7 quantities, zero unresolved quantities and zero local
diagnostics; workload extraction took 0.01690 s and reports were produced.

The **273-case** background scan finished successfully at
`/data/home/ang.gao/development/workload-vocabulary-r1.SYnc4T/full-scan`,
PID 4068541, exit code 0. Worker elapsed time was 962.24 s; catalog scan time
was 955.65 s. Final outcomes: **249 workload-complete, 3 workload-limited,
21 entry/capture failures**, zero workload execution exceptions and zero report
failures. Exact case-status reconciliation: 170 complete remained complete,
79 limited became complete, 3 limited remained limited, all 21 entry/capture
outcomes remained unchanged. This is a stage-status comparison, not proof of
unchanged numerical quantities for every catalog case or full latency coverage.

The three remaining workload-limited cases are FP8 attention (24 unknown external
implementations), NSA Compress and NSA TopK (symbolic extent range validation;
two copy sites and four unresolved quantities per case). Inherited structure
findings remain separate and are not erased by local workload completion.
Source/tests were unchanged after freezing; no scan-driven fixes were made.

### 19. Next milestone: clean dependency pass and staged infrastructure (not implemented)

Decision (2026-10-22): build a coherent replacement, not an adapter assembled from
the old dependency implementations. Do not extend the old ordinary/WS paths while
building the replacement. Existing algorithms/tests document useful behavior,
but are not a second inference engine, runtime fallback or correctness oracle.
The production structure/access inventory and position-aware expression service
remain shared infrastructure; this is a dependency-layer rebuild, not a rewrite
of structure or workload extraction.

Input is exactly StructureResult: normalized structure, operation sites, original
typed access operands, issuer/context/query identities and synchronization calls.
OperationWorkResult is not an input. Workload availability cannot gate relations.
Reuse the position-aware expression resolver with dependency-specific query roots;
do not reconstruct structure or operation semantics through the legacy Walker.

1. Define DependencyResult and its standalone report before wiring consumers.
   Record operation endpoints, relation kind (RAW/WAR/WAW, applicable issue order,
   explicit synchronization), loop/axis identity, relative iteration distance,
   condition/participation domain, origin and conservative/precise interpretation.
   Keep unresolved relations and affected scopes explicit; missing distance is
   not silently replaced by zero. No kernel latency or hardware cost is produced.
2. Ordinary structures: recursively transfer region state through sequence,
   branch and loop boundaries; compare regions rather than entire buffer names.
   Known nonoverlap removes an edge; unknown overlap is possible overlap in the
   applicable program order. Preserve symbolic current-loop coordinates, incoming
   versions and physical-slot WAR/WAW across iterations. Shared expression/range
   gaps are recorded, not solved by inventing values or discarding operations.
3. WS structures: consume StructureResult.ws_groups and issuer bindings rather
   than rediscovering roles. Reimplement the agreed addressed barrier/queue
   semantics within the new dependency pass. Keep barrier storage/element, slot, generation,
   initial state and all contributor amounts. Cross-role handoff follows barrier
   state; do not serialize branches by their printed order. Keep the agreed
   one-temporal-loop-per-role and matching-trip-count composition boundary.
4. Add the staged public entry/report, then validate four primary examples, Abs
   and the pinned catalog without calling workload, Program or TileSight.
   Program/analyze integration is a later separately reviewed step. Existing
   default latency consumers remain unchanged until that step is accepted.

#### 19.1 Replacement organization and relation semantics

Use a single new package, provisionally semantics/dependency_pass/, with contracts,
entry, access relations, recursive state transfer, temporal relations, WS handoff
and reporting modules. Avoid permanent v2/legacy-compatible public interfaces.
Define the concrete classes and signatures in the implementation plan before
coding. The public entry takes StructureResult and returns DependencyResult;
it must not invoke the legacy Walker, workload extraction or legacy dependency
inference. Shared expression resolution uses dependency-specific query roots.

Recursive transfer owns sequence, conditional alternatives and loop entry/exit
state. An access relation query returns disjoint, exact overlap or possible
overlap, separately from overwrite certainty. Possible overlap may add an edge
in the applicable order but cannot erase an earlier writer. Private storage
identity includes the applicable participant domain. Unknown operand effects
remain visible local gaps, not invented read/write facts.

Temporal relations cover fixed offsets/steps and constant-positive-modulus ring
coordinates. Preserve source axis identity and current-loop symbols. Address
equality or congruence yields candidate iteration relationships, not a final
reaching writer. State transfer resolves ordering, intervening writes, boundary
versions and physical-slot WAR/WAW. Do not enumerate all iterations or silently
turn unresolved distance into zero. Correlated branch conditions remain attached
to summaries; inner-loop summaries retain outer coordinates.

WS handoff uses the previously agreed addressed barrier model: all contributor
amounts, initialization, slots/generations, completion and waits. Ordinary
structures retain both data dependencies and explicit blocking constraints.
The new pass owns both paths under one result contract; no fallback to old
dependency inference is introduced when a relation is unresolved.

#### 19.2 Dependency-stage infrastructure

Build the infrastructure with the result contract, not after backend integration:

- API, CLI, examples and the centralized TileOps runner expose
  `stop_after='dependency'` / `--stop-after dependency`. The dependency-only path
  runs capture -> structure -> dependency, not workload -> dependency. Existing
  workload extraction remains an independent sibling consumer.
- Emit versioned JSON, readable Markdown and HTML stage reports. Include the
  structure tree/WS scope references, operation and issuer endpoints, access
  references, RAW/WAR/WAW/issue/synchronization kinds, axis/distance/conditions,
  precise versus conservative relations, source provenance and unresolved local
  facts. Report explicit empty relations separately from analysis not performed.
- Keep inherited structure diagnostics separate from dependency-local findings.
  Preserve entry/capture failures, stage execution failures, completed results
  with local gaps and complete results as distinct outcomes. A local gap does
  not erase other relations or become a global admission gate. Completion does
  not imply precise coverage of all semantics.
- Program construction, scheduling and latency remain not_run. Do not emit a
  fabricated Perfetto schedule or require TileSight analysis merely to inspect
  this pass. Capture still requires the configured TileLang environment.
- Reuse process isolation, timeouts, background execution and progress tracking
  in the existing catalog runner. Persist each case's report, commit, upstream
  versions, case/configuration identity and elapsed time. Aggregate diagnostics
  by source category and retain individual case paths for inspection.
- Test serialization, endpoint identity, diagnostic retention and stage-stop
  behavior; dependency results must be obtainable with workload absent or failed.
  No unsupported relation is silently converted to an exact edge or omitted from
  the stage report.

#### 19.3 Implementation, validation and retirement sequence

1. Independently review the concrete contracts, module responsibilities and
   infrastructure plan before implementation.
2. Implement the isolated result/report/entry scaffold, then recursive ordinary
   relations and WS handoff using that same contract. A scaffold with unexecuted
   relation analysis must say not_run, never complete.
3. Review implementation; validate focused relation fixtures, the four primary
   examples and their existing model regressions, then Abs, then the pinned
   273-case dependency-stage catalog. Four existing latency examples are a
   regression baseline, not proof that the replacement was exercised. Assert
   new stage endpoints, distances, slot reuse and barrier handoffs explicitly.
4. Freeze and summarize catalog findings without hotfixes. Entry/capture gaps
   remain separate. Record unsupported local cases in the capability ledger.
5. Review Program/analyze integration separately. After it consumes the new
   DependencyResult and passes regression, remove superseded old inference,
   projection/admission branches and obsolete implementation-coupled tests.
   Preserve behavior tests by porting them to the new contract. Remove dead
   imports/configuration/documentation and confirm only one production dependency
   implementation remains. The existing default model path is frozen until this
   cutover; temporary coexistence is not a permanent dual-path design.

This section records the approved direction and pending review/implementation;
it does not claim the dependency-stage infrastructure is already available.

#### 19.4 First implementation slice: contract and executable reporting scaffold

This slice implements no dependency inference. It makes the new stage observable
without pretending an empty edge list means independence. The entry can complete
inventory/report preparation while relation analysis remains explicitly not_run.

New package responsibilities and proposed interfaces:

- contracts.py: frozen DependencyEndpoint (operation ID, source node ID,
  contextual occurrence, expression path, issuer/context references, access
  references, local guards and activation status); DependencyRelation (ID,
  source/target endpoint IDs and explicit issue/start/completion event points, kind, typed
  axis-coordinate constraints, conditions, precise/conservative interpretation,
  provenance); DependencyIssue (code, scope, endpoints, explanation);
  DependencyResult (endpoints, relations, issues, structural/WS references,
  inventory status, relation-analysis status). Do not overload execution status
  with coverage. Exact relation/distance validation belongs in this contract.
  Inventory endpoints do not imply a chosen event point. A relation must supply
  both event points explicitly, never default an issue frontier to completion.
  IDs use full source identity + contextual occurrence + expression path, with
  access operand position/ordinal appended. Keep original OperationSite and
  ContextNode references internally for native guards/activation and later
  queries; report IDs must be resolvable in the same StructureResult. Do not use
  printed variable names or global list positions as semantic identity.
- entry.py: analyze_dependencies(structure: StructureResult) -> DependencyResult.
  For this scaffold it inventories endpoints and WS references only, and marks
  relation analysis not_run with reason dependency_inference_not_implemented.
  It does not synthesize dependency facts or infer an empty valid program.
- reporting.py: dependency_report(result) -> JSON-compatible dict, schema version
  1. Preserve operation/occurrence/operand identity, source structure links and
  issuer references. Native expressions remain native internally; report them
  as explicit display text, never round-trip them as inference input.

Public stage execution status is completed when the scaffold executes, coverage
is not_assessed, and relation_analysis.execution_status is not_run. The catalog
must classify this as dependency_not_assessed, not dependency_complete or limited.
The same remains true for an empty input until relation inference is implemented.
The Profile payload uses analysis_scope=dependency and a dependency report, with
the existing passes.dependencies key representing this stage; workload and
aggregation remain not_run. All entry/CLI/report/scan paths share this mapping.

A thin rendering extension reuses existing stage artifact writers for JSON,
Markdown and HTML. It shows inventory, WS references, explicit unexecuted relation
analysis and inherited structure/input diagnostics. Report-generation failure is
separate from successful analysis/inventory, and partial report files do not
count as successful reports. Background and isolated worker options must retain
the selected stage. The scan summary and CSV/Markdown ledger expose both stage
and relation execution status, local versus inherited findings, elapsed time and
artifact locations. No new CSV/spreadsheet artifact design is required.

Acceptance for this slice: pure contract/report tests without TileLang; fake
capture/structure entry tests guarding against workload, legacy translate and
TileSight calls; report and scan outcome tests for not_run, not_assessed,
limited/complete future results, upstream/stage/report failure and timeout;
native four-example stage smoke tests plus unchanged model regression, then Abs.
Do not run or advertise a full dependency coverage scan of an inference-free
scaffold. Full catalog dependency validation follows implemented relation passes.
Independent plan and code review are required. No commit/push is implicit.

#### 19.5 Agreed traversal and ordering boundary

Traverse sequences in source order while transferring regional reader/writer
state. Analyze ordinary mutually exclusive arms from the same incoming state,
then merge conditional exits. Recursively summarize a symbolic loop body before
closing inter-iteration relations; retain outer coordinates and loop-entry
versions. Do not flatten branches or enumerate iterations. Collect a complete WS
group before resolving addressed barrier contributions and generation handoffs.

Keep address conflict, issuer/program issue order and completion constraints
distinct. Actor labels alone neither establish disjoint participation nor impose
whole-phase completion order. For sequential W1 (threads 0..3 writing A[0:4])
and W2 (threads 2..5 writing A[2:6]) to common shared storage, the overlap concerns
threads 2..3 and A[2:4]. After both writes the latest regions are W1 for A[0:2]
and W2 for A[2:6]. This does not imply threads 4..5 wait for threads 0..1.
Record region/participant qualifiers on future inferred relations. Any target
projection that promotes a partial constraint to whole-phase completion order
must explicitly report that conservative approximation. Unknown cross-thread
ordering retains candidate versions and a local finding, not a source-order guess.
Conflicting constraints must retain their condition/distance/provenance; do not
delete edges to obtain a schedule. Scheduling itself remains TileSight's task.

Inventory-review clarification: ws_groups contains only compiler-marked scopes;
hand-written GEMM/GQA can instead retain thread partitions and issuer bindings
without a marked WS group. Preserve and report both categories, without asserting
that a thread partition proves WS. The subsequent WS interpretation design must
explicitly account for these already represented hand-written role structures;
the inventory scaffold must not fabricate a group to satisfy an example test.

#### 19.6 Dependency infrastructure checkpoint (2026-10-22)

The §19.4 scaffold is implemented and independently reviewed. Contracts and
inventory live in semantics/dependency_pass; existing dependency inference and
default Program/model analysis are unchanged. CLI/API/examples/catalog runners
accept the dependency stop. JSON/Markdown/HTML expose endpoints, original access
operands, activation/issuer references, marked WS scopes, thread partitions,
local findings and inherited context. Relation inference is still not_run and
coverage is not_assessed, including empty inventory. No new scheduling or latency
is produced by this stop, and no inference-free full-catalog scan was performed.

Frozen candidate: `/data/home/ang.gao/development/dependency-stage-r1.xcskd9/repo`.
Overlay SHA256:
`47b6dc2a9715f9490655d1281a0034d6ce937ffadc3741613c60712f7a4fb188`.
Local tests: 34 passed, 158 skipped because native TileLang is unavailable.
Native stage/infrastructure validation: **192 passed**, 85.52 s, including the
four primary dependency entries and generated reports. Unchanged primary model
regression: **8 passed**, 196.73 s, retaining existing estimates/role/barrier
assertions. An initial regression command had a shell argument quoting error and
ran no tests; the successful run used explicit pytest node IDs.

The isolated catalog runner also completed `abs-regcopy-bf16-67108864`:
5 endpoints, zero local diagnostics, JSON/Markdown/HTML report_status=completed.
The dependency inventory/report stage took 0.009006 s (not inference latency).
Relation analysis remained not_run; no estimate was returned. Evidence is in
`/data/home/ang.gao/development/dependency-stage-r1.xcskd9/abs-dependency`;
native logs are `stage-tests.log` and `model-regression-r2.log` in its parent.
Source/tests were unchanged after freezing; this record is documentation only.

Example commands in the configured TileLang environment:

```bash
python examples/run.py gemm --mode model --stop-after dependency --output-dir reports/dependency
python -m tools.tileops_cases.run model --case abs-regcopy-bf16-67108864 \
  --stop-after dependency --output reports/abs-dependency
```

Next: review and implement actual recursive ordinary relation transfer, symbolic
iteration closure and WS handoff against this contract. Stage execution success
above must not be cited as dependency correctness or expanded kernel coverage.

### 20. Ordinary dependency implementation plan (before WS migration)

Implement and review ordinary dependencies before migrating WS. Do not remove
the old production model until both replacement paths and the Program bridge
have passed their separate acceptance. The replacement never consults old
dependency answers as an oracle or fallback.

#### 20.1 Core state and transfer contract

Create a small, compiler-independent regional transfer core in dependency_pass.
Its input is AccessEvent: source endpoint/access reference, storage/view identity,
half-open regional box (or unknown geometry), read/write mode, occurrence-local
participation identity and conditions. Its output is RegionalSummary: entry
demands, first-write frontier, outgoing writers/readers and qualified relations.
A FrontierItem carries the original access event and the remaining regional
piece, remaining participant domain and choice conditions; splitting a piece must
not change its endpoint identity. Overwrite subtraction operates on their joint
applicability, not address alone, and requires an ordering basis. If a residual
cannot be represented exactly, keep the old candidate. A relation records
the overlapping region, source/target participation and conditions, plus the
separate ordering basis. Address overlap alone never chooses an event point or
asserts a cross-thread completion order.

The first-slice core produces QualifiedConflict candidates, not public
DependencyRelation edges. Candidates can have an absent ordering basis and never
choose issue/start/completion points. A later projection needs an explicit
ordering/event witness. For this pure core, an ordering callback is supplied by
the caller; it is not guessed from actor names. It states common-participant or
all-participant applicability and a provenance reason. Private instances always
retain participant identity even under all-participant synchronization.

For sequence composition, compare only incoming frontier state with the next
summary boundary, not all historical writes. Emit RAW/WAR/WAW for overlapping
pieces in their applicable order. Subtract only definitely overwritten pieces;
possible alias/overlap retains old candidates. First reads/writes remain explicit
for enclosing loop closure; do not lose entry demands when composing locally.
Treat a read-modify-write as one event transaction (reads before writes), excluding
self edges while preserving its incoming/outgoing effects.

Conditional summaries retain separate alternatives from the same incoming state.
Use a structural choice identity plus arm identity, not printed condition text,
to avoid linking mutually exclusive arms. The implicit unchanged arm of an if
without else must remain represented. A participant partition is not a coherent
choice: union its participant-qualified effects without feeding one arm's exit
into another. Subsequent source statements may overlap those participant sets;
ordering must be established for the common participants, not actor labels.

#### 20.2 Three implementation slices within the ordinary milestone

1. **Regional state algebra and recursive sequence/choice composition.** Implement
   pure rectangular intersection/subtraction and conservative unknown geometry;
   per-view exactness, same-storage alias conservatism and private-instance
   qualifiers. Unit-test partial overwrite, read-modify-write, unchanged branch
   arm, independent arm transfer and unknown-overlap retention. This first slice
   does not change the public stage from inventory-only; it is the tested core,
   not a claim that ordinary extraction is wired or complete.
2. **Native access projection and symbolic loop closure.** Query only dependency
   operands against the structure-owned definition index. Explicitly inventory
   any missing coordinate use paths rather than resolving expressions by name.
   Preserve symbolic iteration/outer coordinates. Handle invariant, affine-offset
   and constant-modulus slot maps with finite-domain conditions; use entry/exit
   regional summaries to choose reaching versions and retain physical WAR/WAW.
   Boundary versions and nested/conditional exits are part of the same transfer
   contract. Unsupported geometry remains a conservative candidate relation;
   unresolved iteration distance remains an explicit local finding.
3. **Ordinary stage integration and execution constraints.** Traverse the existing
   ContextNode tree and consume operation/access/issuer facts; retain local guards,
   intra-expression value flow and explicit non-WS synchronization. Distinguish
   required issue order, data/version relationships and completion blocking.
   Do not infer role/WS handoff in this slice; record that migration as pending.
   Report each analyzed scope, skipped WS scope and unresolved relation separately.

Do not extrapolate slice 1 numeric geometry into a claim of full symbolic index
support. Numeric coordinates are useful for invariant boxes and test fixtures;
slice 2 must not specialize active loop variables to representative values.

#### 20.3 Acceptance and handoff

Independently review this plan before implementation and each completed core/
integration slice before relying on it downstream. Use executable finite trace
oracles only in small unit tests, never production analysis or old inference.
Test the user's partial thread-overlap example with explicit address and
participant qualifiers, plus disjoint-participant conflicting-address examples
that must not invent an order. Include positive/negative offsets, modulo reuse,
zero/one/multiple trips, nested loops and branch entry/exit conditions in later
closure tests. Compare raw dependencies and qualifiers, not only latency.

After native ordinary-stage integration, run four primary stage/model regressions
and independently review the ordinary implementation, then run Abs and a frozen
full-catalog dependency scan BEFORE beginning WS migration. For this ordinary-only
scan, skip cases containing WS and record them separately as `skipped_ws`, with
the structural classification basis. Do not remove them from the catalog, count
them as ordinary successes, or route them through legacy WS inference. Preserve
capture failures and unresolved structure classifications separately; an unknown
classification is not evidence that a case is ordinary. Hand-written thread
partitions must be considered alongside compiler WS markers, without classifying
every thread-dependent branch as WS.

Report ordinary completions, completions with diagnostics, failures, WS skips and
unresolved classifications separately. Any ordinary success rate must state its
eligible denominator and exclude WS skips. Summarize findings and discuss design
changes rather than hotfixing cases during acceptance. WS migration follows this
ordinary-only catalog review, not merely the implementation's code review.
Existing four-example model regression success is not evidence that the new
ordinary pass has analyzed skipped WS examples.

#### 20.4 Regional core checkpoint (2026-10-22)

The first slice is implemented in dependency_pass/geometry.py, regional.py and
transfer.py, independently of old dependency inference. Independent plan review
required joint address/participant/condition residuals and a separate unordered
conflict contract; both were implemented. Independent code review passed the
pure rectangular state algebra. The suggested composition-grouping test was also
added and passed; no inference rules were changed after review.

Nine pure tests passed. Tests include 100 finite rectangular intersection/
subtraction comparisons and 60 randomized eight-event traces under both branch
outcomes. They compare entry reads, first writes, outgoing writers/readers AND
qualified RAW/WAR/WAW conflicts against an independent finite oracle. Differently
parenthesized sequence composition produces the same represented relations and
boundary states. Point enumeration is test-only; production uses rectangular
subtraction and conditional cubes. The A[t] overlapping-thread fixture explicitly
preserves the address-to-participant pairing; it does not pretend that the
Cartesian product of an address interval and a thread interval represents A[t].

Additional tests retain unknown alias/geometry/order, private-instance identity
under global handoff, RMW entry demand, unchanged conditional state and shared
conflicts without an order. Combined local dependency/stage/structure/workload
entry checks: 33 passed, 14 skipped (native TileLang unavailable locally).

This checkpoint is NOT completion of the ordinary milestone. Native operand
queries, symbolic loop closure, explicit blocking/issue constraints and public
stage inference remain pending. The stage still reports relation analysis not_run;
WS migration has not begun. The preceding four-example native regression belongs
to infrastructure acceptance and is not evidence of this core's native integration.

#### 20.5 Native operand query linkage (slice 2a)

Before symbolic loop closure, link the source access inventory to the existing
consumer-neutral expression resolver. Structure records an `OperandLocation`
(indexed statement operand plus child path) for each coordinate and optional
access predicate. A store destination references its `index:N` operands, not the
store value. A region/access-pointer coordinate references its nested BufferLoad;
casts must retain the additional child path. Extent paths keep their existing
meaning. These are source positions, not printed variable names or new solvers.

The dependency projection retains the original AccessDescription, endpoint,
context and issuer, and returns per-field values/status/query references. It
queries offsets, extents and access predicates only. Every active context axis
remains protected, including unit-length axes. Definition-time aliases and
explicit input contents use the shared resolver. Runtime/unresolved operands
remain local findings; they never remove an endpoint or invent a numeric address.
Buffer layout, strides and element offset remain native metadata: this slice
does not evaluate declaration metadata using an unrelated statement's bindings,
nor claim that a linear span is a multidimensional rectangular tile.

Reports add an explicit access-query substage and its query log. Relation inference
remains `not_run`; coordinate availability is not dependency coverage. Existing
workload/default model behavior must be unchanged. In particular, no tensor
arithmetic result is queried just because it appears beside an address.

Plan review precedes implementation. Acceptance includes real native store/read
positions, nested region/access-pointer paths, casts, aliases and shadowing,
protected loop coordinates, explicit contents and unknown indices/predicates.
Assert that every recorded location selects the original expression, not merely
an equal-looking expression. Run four native primary examples and existing
structure/workload/query tests. Review code before symbolic loop closure; do not
start WS migration or claim a completed ordinary dependency pass at this checkpoint.

#### 20.6 Access-query checkpoint (2026-10-22)

Independent plan and code reviews passed slice 2a. Structure schema version 6
adds source operand locations without changing operation/workload classification.
`dependency_pass/accesses.py` queries that inventory through the shared resolver;
it does not parse expression text, replay GPU computation, invoke workload, or
reuse old dependency inference. Original ASTs and resolved field results coexist.
`symbolic` is query availability, not a proof of arithmetic safety, legal bounds,
overlap, or a producer relationship. Layout metadata remains unevaluated.

Native acceptance on tileops-jp:

- First candidate: 42 access/query/vocabulary tests and 179 dependency/structure/
  workload/CLI tests passed, including all four primary dependency-stage entries.
- The unchanged default model path passed 8 example regressions in 186.86 seconds.
- Final candidate added stronger original-expression and public query-path
  assertions plus type annotations; 56 access/stage/query/vocabulary tests passed,
  including all four primary dependency-stage entries again. These test sets
  overlap and must not be added into a unique-test coverage count.
- Abs (`abs-regcopy-bf16-67108864`) completed capture, structure, access queries
  and JSON/HTML/Markdown reporting: 5 operation endpoints, 6 access descriptions,
  zero local dependency diagnostics. Capture took 0.1488 s, structure 0.0246 s,
  and the dependency inventory/query/report stage 0.0156 s. There is no latency
  at this requested stop and no asserted relation.

First candidate: `/data/home/ang.gao/development/dependency-access-r1.qjaQbK`;
logs `access-tests.log`, `stage-tests.log`, `model-regression.log`.
Final candidate: `/data/home/ang.gao/development/dependency-access-r2.XqOceK`;
log `access-stage-tests.log`, artifacts `abs-dependency`.
Final code archive SHA256:
`82f27bbd650f6c437105c4f6150c6edc8df65d4d02e41045935a5ccc05f3e4a4`.

The public dependency stage now reports access queries as completed, but relation
inference remains `not_run` and coverage remains `not_assessed`. The next slice
is symbolic cross-iteration closure and ordinary tree integration; WS migration
still follows acceptance of the ordinary dependency milestone. No full-catalog
dependency coverage increase or historical gap closure is asserted here.

#### 21. Relative iteration geometry (slice 2b)

The next building block solves access-region overlap in relative iteration
coordinates. It does not choose reaching writers by comparing every historical
write, and does not specialize a loop to individual integer iterations.

Let the source execute at `i`, the target at `j = i + d`, and restrict `d >= 1`
for cross-iteration queries. A loop's actual variable is `minimum + ordinal`;
distance is always in ordinals, not the address increment. A region describes
half-open element intervals, not a physical byte layout. Preserve the original
native fields and accept only resolved scalar integer coordinates with constant
nonnegative extents for this algebra. Vector coordinates, linear access_ptr
spans, different/unknown views and unsupported expressions remain explicit
unresolved geometry; they are not disjointness proofs.

Normalize scalar coordinates into an integer affine form (symbol identity to
coefficient plus constant), optionally wrapped in positive constant floor-mod.
Native variable identity comes from the structure query index, never its printed
name. The selected loop axis is distinguished from retained outer/thread/input
symbols. Retained coefficients cancel only when the caller supplies an explicit
same-value binding for those symbols across the two executions. In particular,
the same thread Var does not prove equal source/target threads: shared
`A[4*k+tx]` can overlap across rounds at different `tx`. Without that binding,
retain unresolved geometry before any distance pruning; later participant
qualifiers cannot recover pairs discarded by a false disjointness proof.
Different coefficients or
nonlinear forms remain unresolved in this slice; the existing original access
and context remain available to a later relational extension. Do not erase
narrowing/unsigned casts or assume machine arithmetic cannot wrap; native
recognition must have a range-safety basis for arithmetic normalization.

For affine intervals with equal loop coefficient `a`, overlap requires
`source_offset - target_offset - target_extent < a*d <
source_offset + source_extent - target_offset`. Solve the integer interval,
including negative/zero coefficients, and intersect across dimensions. For a
unit slot `(a*k+c) % m` on both sides with the same positive `m`, solve
`a*d = c_source-c_target (mod m)`. Combine multiple modular dimensions by
generalized CRT, not by enumerating slots or distances. Wider modular intervals
are retained as unresolved, not reduced to point equality. Static dimensions
can prove disjointness even if another dimension is unresolved.

The output is a relative-overlap result: empty, exact distance family, or
unresolved, with explicit reasons. An exact family is a bounded arithmetic
progression (or unbounded when loop trip count is unknown), together with the
source-iteration domain `0 <= i < trip_count-d` when known. Zero/one-trip loops
have no positive-distance instances. A family describes potential address
overlap, not a RAW/WAR/WAW edge or completion ordering. A static endpoint can
relate to itself across iterations; the same-invocation self-edge suppression
must not be reused here.

Branch conditions are occurrence-relative. Keep source and target condition
sets separately: `then(i)` and `else(i+d)` are not mutually exclusive merely
because their structural branch ID matches. Likewise participation/address
correlations and private-instance identity remain qualifications for subsequent
transfer. This geometry helper must not merge thread domains or remove frontier
state. Loop closure will apply it to the already summarized entry/exit frontiers
and choose reaching versions using ordering and intervening coverage, not label
every matching address pair a producer.

Implementation and acceptance:

1. A compiler-independent affine/modular region and distance-family algebra;
   finite test-only oracles compare all source/target iteration pairs, including
   negative offsets/slopes, nonzero loop minima, mixed dimensions and incompatible
   modular constraints. Production never enumerates iterations or residues.
2. A small native normalizer consumes ProjectedAccess and the shared structure
   index/context, with checked arithmetic and retained unresolved reasons. No
   second expression resolver or workload dependency is introduced.
3. Independent code review of this building block before using it for loop
   closure. Public relation analysis remains not_run until ordinary transfer and
   event projection are actually integrated. This is not WS migration.

A zero extent proves the region empty before applying positive-length overlap
inequalities. Unknown dimensions can retain necessary constraints from known
dimensions, but never turn a partially solved family into an exact result.

Code review identified a further required native boundary: logical indices may
only prove storage disjointness in an injective coordinate frame. Same Buffer/view
identity alone is insufficient (zero stride, overlapping two-dimensional strides,
or compact multidimensional coordinates extending outside their declared axes).
`SymbolicRegion` therefore carries an explicit frame basis. Without it, keep the
native dimensions but return unresolved before pruning on those dimensions.
Only distinct known storage or a known empty access can still prove emptiness.

For this slice the native basis is limited to a compact scalar/one-dimensional
view with constant element offset, or a compact multidimensional view with literal
positive shape and all accessed intervals proven within that shape using the
existing occurrence ranges. Explicit strides, symbolic view offsets and other
layouts retain their metadata and a local frame limitation; they are not input
errors or global admission failures. Physical affine view normalization is a
separate extension, not an implicit assumption of this helper. Regression tests
include zero/overlapping strides, out-of-axis compact aliases, symbolic offsets
and a valid compact multidimensional control.

#### 21.1 Reviewed implementation checkpoint (2026-10-22)

Implemented `dependency_pass/relative.py` (pure relative geometry) and
`dependency_pass/access_maps.py` (checked native recognition). Independent plan
review required explicit same-value qualifiers for retained symbols and zero-size
handling; independent code review required an injective storage-coordinate frame.
Those requirements were implemented and the code review passed on re-review.

The pure tests compare 500 randomized affine/modular rectangular access pairs
against a finite oracle over every source/target iteration pair and three outer
coordinate values. Test domains include negative slopes and offsets, nonzero loop
minima, zero/one trips, empty regions and non-coprime modular constraints. A
large-period test combines moduli 1,000,000,007 and 1,000,000,009 directly; the
implementation does not enumerate their residues. Other tests retain unresolved
shared-thread coordinates, possible view aliases and unknown geometry.

Native tests verify offset and modulo queries, retained thread coordinates,
overflow/narrowing/nonlinear/runtime limitations, safe casts, access_ptr retention,
zero/overlapping strides, symbolic view offsets, compact multidimensional domain
bounds and branch conditions kept on their separate source/target endpoints.
No operation, context, participation qualifier or original query result is
discarded by map recognition. Conditional activation is not decided by this
geometry helper.

Frozen native acceptance:
`/data/home/ang.gao/development/dependency-relative-r3.6K7Ncw` on tileops-jp;
`geometry-stage-tests.log`: **89 passed in 14.04 seconds**, including four primary
dependency-stage entries. Archive SHA256:
`399c7b72cffa17f809b24a6e494ed19d95b6d9d29ae3efc583f18bf8b1614b2f`.
Local selected stage/core checks: 43 passed, 36 skipped (native environment absent).
No default latency path was modified by this slice; its preceding regression
evidence remains the access-query checkpoint, not a new latency result here.

This component is not yet invoked by public relation inference. `exact` means
the represented, qualified address geometry is solved; it does not mean an
actual producer or execution edge has been selected. Next, ordinary loop closure
must use entry/exit regional state to retain intervening coverage, conditional
versions and physical WAR/WAW. After ordinary tree/event integration and review,
run the ordinary-only catalog acceptance defined in section 20.3 before WS
migration. No full-catalog dependency coverage claim is made.

#### 22. Loop-boundary carry selection

Close a loop using its body summary, not an all-history write search. The input
is `LoopBoundary`: the existing entry-read, first-write, outgoing-writer and
outgoing-reader frontiers, each paired with its residual SymbolicRegion. The
region must describe the frontier piece, not the original pre-subtraction access.
Preserve endpoint, access, participant and branch-condition identities. A helper
can lift invariant rectangular frontiers directly; symbolic frontiers must be
supplied explicitly until the native tree transfer supports their residuals.

Generate qualified carries from outgoing writers to entry reads (RAW), outgoing
writers to first writes (WAW), and outgoing readers to first writes (WAR). Query
relative geometry at positive ordinal distances. Same static endpoint is allowed
on both sides; no same-invocation self-edge filter applies. Keep source and target
conditions separately and retain absent/partial ordering, possible aliases and
unknown geometry as candidate relations. Distinct private participants can be
disjoint; shared addresses cannot be discarded merely because issuers differ.

The first exact-selection rule is deliberately small: a mandatory repeated write
that fully covers the opposite frontier at the nearest possible distance can
replace farther candidates, but only when no competing write can occur sooner or
at the same distance. For RAW/WAW, group by target boundary piece and choose the
nearest outgoing writer; for WAR, group by source reader and choose the earliest
future first write. This is a regional rule, not a kernel-name or operator pattern.

The nearest selector requires all of:

- The candidate geometry is exact; finite iteration/initial ranges are retained.
- At the selected distance, the repeated write contains the entire read/target
  write region, not merely a partial overlap. Compare affine interval bounds or
  congruent unit slots algebraically; do not sample an iteration.
- The repeated writer is unconditional (source for RAW/WAW, target for WAR).
  A read or target WAW condition remains attached to its own iteration.
- Participation is fully known and equal for the two frontier pieces, private
  storage qualification agrees, and an explicit ordering basis applies. Partial
  participant overlap is retained as a candidate for later subdivision.
- The order covers every aliasing participant pair used for elimination. For
  shared storage this requires all-participant order, or the same known singleton
  issuer domain. Equal multi-thread boxes do not establish cross-thread order.
  A known participant box must contain every issuer axis; an omitted unresolved
  axis cannot establish a singleton. Private storage still uses participant
  intersections, even with all-participant order.
- Every competing candidate is ruled out at or before this nearest distance.
  An unresolved competitor cannot be silently treated as absent. Ties or only
  partial coverage keep the full candidate families and an explicit limitation.
- Every removed farther family has a complete overwrite-order chain on the same
  applicable domain: farther writer -> mandatory covering writer -> target for
  RAW/WAW, or reader -> mandatory first write -> farther write for WAR. This also
  applies to farther recurrences of the selected static write itself. The caller
  must supply ordering for the symbolic distance family between these events;
  a smaller ordinal alone is not the witness. If a competitor cannot be removed,
  retain the group as candidates rather than claim a unique nearest predecessor.

The `covers_alias_pairs` policy is shared with regional frontier subtraction:
ordinary body summaries must not delete shared cross-thread candidate versions
before loop closure receives them. The policy is applied to the chosen carry and
every overwrite chain, including self-recurrences of a static writer. Weaker
same-thread order remains attached to conflicts; it is not discarded merely
because it cannot eliminate a version. No global rejection is added. A future
address-to-thread injectivity rule may support more precise subtraction, but is
not assumed by this contract.

Conditional writes may skip arbitrarily many rounds. Do not force their distance
to one or the first slot period. Preserve their distance family plus separate
iteration conditions; no global refusal and no quantified historical-write solver
is introduced. Likewise preserve partial-region alternatives when the above
whole-piece rule cannot select a unique predecessor. This stage's `nearest`
relations are version/order facts, not completion-to-start scheduling edges.

For a selected RAW distance d, retain an incoming read requirement for target
ordinals [0,d), intersected with the actual loop domain even when the trip count
is unknown. If no exact producer is selected, retain the unsolved incoming
requirement over the full loop domain. A zero-trip loop has no carries or read
requirements. A one-trip loop retains its original entry reads and has no positive
distance relation. Do not summarize all loop output as the last body execution:
the closure result retains the body boundary and trip count as a repeated
transfer; outer-scope footprint composition remains a separate integration step.

Review before implementation. Tests compare selected RAW/WAR/WAW against a finite
trace oracle for invariant and unit-slot loops, include multiple writes/reads,
same-endpoint RMW, positive offsets, conditional writes, partial participants,
unknown geometry, short loops and no-body-write input requirements. The oracle
may enumerate tiny traces; production may not enumerate iterations or residues.
Independent code review precedes native tree integration. Public relation
analysis stays not_run until the new transfer actually owns that path.

Plan-review acceptance additionally requires a farther shared-memory writer from
an unordered participant domain to survive selection, and a same-participant,
fully ordered positive control. The helper may conservatively decline selection
for unequal participant domains even when a later subdivision could prove it.
Code review additionally identified shared same-address, same-multi-thread-domain
counterexamples. Regression checks retain these candidates under same-thread
order, select only under full handoff or a known singleton, and check overwrite
ordering separately from carry ordering. This does not require a new barrier for
ordinary shared operations; it limits claims of unique version selection.

#### 22.1 Reviewed helper checkpoint (2026-10-22)

Implemented `dependency_pass/loop_closure.py`, independently of the old inference
path. Plan review and code review passed after unifying alias-pair ordering with
regional frontier subtraction. Pure tests cover invariant and unit-modular loops,
constant offsets, conditional writers, partial coverage, same-endpoint cross-round
relations, and missing carry/overwrite order. A test-only finite trace oracle
checks 150 generated loops; production does not expand iterations.

Local selected dependency tests: **42 passed, 28 skipped** (TileLang absent).
Frozen native candidate on tileops-jp:
`/data/home/ang.gao/development/dependency-loop-r1.MP6xSe`.
`loop-stage-tests.log`: **70 passed in 21.22 seconds**, including four primary
dependency-stage entries. Archive SHA256:
`dae97352f110c03c41344a074f6add148de40129b6abdad410811031a9c87f37`.
Two native bridge tests preserve query-owned endpoint/symbol identities and select
RAW distance 2 for an offset, and distance 3 for slot reuse. Their body frontiers
and single-issuer order are explicit fixtures, not an automatic tree-transfer
implementation.

The same frozen candidate passed **8 existing model regressions in 185.71 seconds**
(`model-regression.log`): four primary examples plus hand-written/compiler-planned
GEMM and attention role/barrier checks. This confirms the existing model path's
tested behavior, not the new dependency pass's end-to-end latency coverage.

Remaining integration is explicit: native structure recursion must construct
qualified frontier summaries, retain repeated loop transfers at outer boundaries,
add issue/blocking facts, and publish relations and limitations. No public relation
analysis or WS migration is claimed by this helper checkpoint. The model entry
continues to use its existing implementation until the new pass is integrated
and independently accepted.

### 23. Native ordinary-stage wiring and scan plan

Consume the existing ContextNode tree, OperationSite inventory, issuer bindings
and projected access queries. Do not call workload extraction or legacy relation
inference. Traverse children recursively; sequence transfers state, coherent
branches start from the same incoming state, participant partitions combine
qualified effects without serializing their arms, and temporal loops retain a
repeated body transfer plus relative carries. Inactive nodes contribute no work
or relations. Unknown nodes retain their known children and local findings.

The native bridge first supports exact constant rectangular frontiers. Symbolic
accesses retain their full normalized map and unknown rectangular footprint;
they must not be evaluated at a representative iteration. Loop closure consumes
the retained symbolic maps. For enclosing-scope composition, a varying repeated
footprint remains unknown rather than becoming the last iteration. Record this
limitation locally while retaining candidates. Predicated/conditional writes
cannot unconditionally erase versions. Unknown effects remain diagnostics, not
invented reads or writes.

Each scope report records its kind, source/occurrence, active endpoint identities,
frontier counts, loop domain and local limitations. Relation records distinguish
data candidates (RAW/WAR/WAW), required issue order, and explicit blocking. Data
candidates retain regional, participant, condition and relative-distance facts;
an unresolved family is not reduced to an arbitrary integer distance. Only
relations with explicit event semantics are published as event constraints.
Candidate-only interpretation is retained in the report, not hidden as an empty
dependency list. The report must distinguish completed traversal from complete
relation/event interpretation.

Before ordinary traversal, identify compiler-marked WS and hand-written role
partitions with barrier handoffs. Skip these kernels as `skipped_ws`, preserving
the structural basis. A thread partition alone is not WS; uncertain handoff
classification is separately reported, not silently treated as ordinary. The
default model path is unchanged. This scan tests the new dependency-stage output,
not latency or the Program bridge.

Review this wiring contract before implementation. Add native sequence, branch,
loop/offset/modulo, private/shared participation, unknown-effect, explicit-sync
and WS-skip tests. Run primary regressions and independent code review before
launching the frozen full catalog directly. Preserve all fixed case identities;
record and discuss scan findings without modifying cases or hotfixing inference.

Plan-review refinements: each native summary retains its source scope, regional
frontiers, piece-to-symbolic-map association, optional repeated-loop transfer,
and local findings. An `opaque_effect` boundary propagates when an unknown effect,
unsupported activation/control or unprojected synchronization is encountered.
Composition across that boundary retains candidates but does not eliminate
versions or assert completion order; loop closure cannot select a unique writer
through it. If the affected storage cannot be determined, the boundary applies
to the containing transfer, without inventing a write or guessing a storage class.

Public data candidates are distinct from event constraints. Inventory order does
not order expression siblings. Ordinary statement sequencing contributes only
qualified common-participant issue order. In this slice, synchronization calls
are retained with an explicit `synchronization_projection_pending` finding; no
source-order-only completion or all-participant ordering is generated. This is a
reported coverage limitation, not a traversal refusal or silent omission.

Compiler WS markers are sufficient skip evidence. For hand-written WS screening,
require a participant partition plus role-handoff vocabulary (mbarrier, named
barrier, addressed barrier arrival/wait). Do not solve generations or contributions
to make this decision. Ordinary CTA storage sync, sync_threads, shuffle and
register-control calls alone are not hand-written WS evidence. Handoff calls with
unclassified participation remain `unclassified_ws`, not ordinary completion.
Record the decision basis and endpoint identities in the report.

Native tests must include opaque write/read boundaries, symbolic inner-loop
exports, shared same-thread order, expression siblings, and separate ordinary
partition / CTA sync / explicit WS / uncertain WS cases. Completion of traversal
does not mean every candidate has become a schedulable event edge.

Issue-order state uses the same conditional participant-region algebra as memory
frontiers, with a separate synthetic private state key (not a memory access or
hardware resource). This preserves the incoming issuer on an implicit empty arm,
on unmodified thread subdomains, and when a symbolic-trip loop executes zero
times. Expression siblings are combined without issue sequencing; operand-value
relations follow expression ancestry instead of inventory order.

Participant partitions are concurrent, not coherent alternatives. Their known
scoped effects are compared across arms for unordered shared-address conflicts,
including intermediate writes that another arm could observe. This is local
concurrent-arm conflict discovery, not a global historical-write producer search.
Runtime and unclassified branch activation propagates an opaque boundary into
children; neither may fall through as an unconditional participant partition.

#### 23.1 Native candidate-discovery checkpoint (2026-10-22)

The dependency entry now runs the native ordinary transfer, independently of the
workload and legacy model paths. It reports scope summaries, qualified data
candidates, loop carries, issue-order/value constraints and retained explicit
synchronization. Compiler-marked WS and structural role-handoff partitions are
skipped; unresolved handoff classification is counted separately.

Independent code review identified and resolved four integration defects before
scan acceptance: runtime branch activation, conditional/partial-thread issue
frontier preservation, unordered cross-arm shared conflicts, and side-effecting
expression siblings. Same-operation RMW and actual expression ancestry have
explicit order; inventory siblings do not. The regression suite includes unknown
effects between write/read, symbolic loop exports and zero-trip identity paths.

Frozen native candidate:
`/data/home/ang.gao/development/dependency-native-r4.HAeRC4` on tileops-jp.
`native-tests.log`: **84 passed in 21.85 seconds**. Archive SHA256:
`fc2adca8aac01e32cb2848018c5b28a402e45e5a44e14bb50d4fe14be2816467`.
Independent production-code review passed; the atomic-expression fixture uses
the pinned native Op registry and passed in the frozen environment.

Coverage is intentionally separate from traversal completion. Qualified data
candidates are not yet published as completion edges (`data_event_projection_pending`).
Explicit synchronization is retained without guessed blocking edges
(`synchronization_projection_pending`). Scalar definition flow and symbolic loop
exit event projection also have named local findings. These are implementation
gaps for the catalog to expose, not claims that ordinary event projection or
Program integration is complete. The default latency/model path is unchanged.

The same frozen candidate passed **8 existing model regressions in 214.11 seconds**
(`model-regression.log`), covering the four primary examples and GEMM/attention
structure checks. After review and these tests, the ordinary-only dependency
catalog scan was started directly with four CPU workers and a 900-second per-case
timeout; output is `dependency-native-r4.HAeRC4/ordinary-catalog`, launch PID
2193385. `run.json` records source hashes, pinned TileOps revision and environment.
The scan is in progress, not yet accepted or counted as full-catalog success.
No inference or case changes are permitted during this frozen acceptance run;
findings will be summarized before any subsequent fixes or WS migration.

### 24. Ordinary dependency projection increment (2026-10-23)

The completed r4 scan has 273 cases: 214 ordinary limited, 2 ordinary complete,
36 intentionally skipped WS, and 21 entry/capture failures. The following
increment addresses agreed common mechanisms, not operator-specific exceptions.

1. Add affine (constant, add/subtract, constant multiplication) range envelopes
   using identity-bound contextual domains. Keep the original symbolic map.
   Disjoint envelopes prove disjointness; an exact full region may contain an
   envelope. An envelope is never a must-write footprint and cannot erase older
   versions. Preserve temporal axes for relative-iteration analysis.
2. Export ordinary loops as qualified repeated-access summaries, not the last
   body. Record explicit scope-boundary iteration selectors when converting
   ordered RAW/WAR candidates. Distinguish semantic conservative constraints
   from observed compiler synchronization. Cross-loop, cross-thread shared WAW
   remains reported without an edge per the agreed probe exception. Unknown
   direction/distance, async completion and WS inference are not guessed.
3. Register scalar definition/use effects by QueryIndex definition identity and
   contextual occurrence. Reuse the regional dependency transfer with private
   unit regions. These are logical values, not physical memory traffic or new
   workload operations. Do not evaluate scalar values to connect their uses.

Changes remain inside the new dependency pass, apart from additive reporting
and tests; no legacy inference, workload totals or default Program behavior is
changed. Keep local diagnostics for unsupported facts rather than kernel-wide
refusal. Review the plan before implementation and the code after focused tests.
Run the four primary model regressions before the elementwise/dependency
catalog validation. Freeze the candidate for the scan; report findings without
unplanned fixes. No automatic commit/push is included in this increment.

#### 24.1 Reviewed implementation and validation snapshot

The independent code review passed after checking three additional boundaries:
element loops need explicit instance selectors; scalar uses in addresses must
be connected while unsupported control uses remain diagnosed; and lazy operand
guards/metadata must not become unconditional scalar reads. Async completion is
checked across every repeated scope, not just temporal loops. Synchronous fill
is recognized explicitly; other unresolved call completion remains pending.

The final focused native suite passed **99 tests in 24.62 seconds**. The source
archive is `dependency-projection-r5.tar.gz`, SHA256
`0aa5e0e028362dd2eefa3779e4a034058ded290557ffad0cfd4b3fe24bf6dcc4`.
The frozen remote checkout is
`/data/home/ang.gao/development/dependency-projection-accepted.kVp3NT/repo`,
based on `55a333d03eea4560f784fa8c9a3782a900bb5ab4` with the archived overlay.
Per-file hashes, rather than the base commit alone, identify the scanned code.

These tests validate dependency-pass results, not consumption by Program or new
latency estimates. Relative-iteration candidates, unresolved explicit sync,
conditional activation and unsupported scalar control uses remain reported.
The earlier ordinary r4 catalog remains the comparison baseline. An initial
elementwise invocation from an archive-only directory failed during Git revision
capture before parsing; it is retained separately and is not a parser regression.

The repeated Abs case (`abs-regcopy-bf16-67108864`, `elementwise-r2`) completed
entry, capture, structure, dependency analysis and report generation. Dependency
coverage is **limited**, with `data_event_projection_pending`; successful stage
execution does not imply complete dependency coverage. The frozen ordinary-only
catalog is running in `dependency-projection-accepted.kVp3NT/ordinary-catalog`
with four CPU workers (launch PID 2239783). WS is skipped explicitly. No catalog
coverage improvement is claimed until the complete, case-aligned comparison.

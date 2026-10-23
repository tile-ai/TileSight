# Branch Selection Pass

Status: the initial participation revision passed review and frozen scans.
The coordinate-aware revision below passed independent plan and code review and
is implemented; final frozen validation is not yet complete.
See [validation results](branch-selection-pass-validation.md).

## Scope and frozen baseline

Freeze workload, dependency inference and Program/analyze construction while
this structure-stage revision is developed. The latest dependency scan is
`dependency-projection-accepted.kVp3NT/ordinary-catalog`: 273 cases, 9 ordinary
complete, 207 ordinary limited, 36 WS skipped and 21 entry/capture failures.
This is a dependency-stage baseline, not kernel-latency acceptance.

Insert one explicit pass after contextual structure analysis:

```text
Middle IR -> StructureResult -> select_branches -> SelectedStructureResult
                                                -> workload
                                                -> dependencies
                                                -> Program (later wiring)
```

Do not add a second interpretation of branches in downstream consumers. Keep the
original structure and its diagnostics available for provenance. Do not modify
the frozen scan or change catalog cases to improve coverage.

## Selection policy

### Coordinate-aware revision (2026-10-23; supersedes the broad first-arm rule)

The r6 full scans completed with the same overall outcomes as r3. Inspection of
the main GEMM revealed a semantic hole not caught by report-success tests: nine
`stage == s` gates were selected as true while the three-slot enumeration loop
remained. The legacy latency route has a selector normalization, but the new
staged structure path did not consume it. No latency regression result certifies
the new staged scenario's semantic equivalence.

Implement the following order, using the existing position-aware query result
and its definition/reference provenance, not a second alias/value interpreter:

1. A constant condition selects its actual arm.
2. Attribute nonconstant conditions to all referenced execution coordinates:
   temporal/parallel loop variables at every enclosing level, physical threads,
   and CTA coordinates. Preserve source/symbol identities, not variable names.
   Follow aliases through the shared resolver, respecting selected definition
   joins, updates and shadowing. Loop-carried values may introduce a dependence
   on their owning loop even when it is absent from the original predicate.
3. Preserve coordinate-dependent conditions as execution-domain constraints.
   Pure thread conditions remain participation groups. Loop/CTA and mixed
   conditions use explicit execution-condition groups. Mixed conditions such as
   `tx < k` remain joint predicates; never force factorization. Do not infer WS
   roles solely from mixed predicates.
4. If the query cannot establish complete provenance (unresolved state, effect,
   unknown call or implicit runtime computation), preserve both guarded arms and
   record incomplete attribution. Absence of an observed coordinate is not proof
   of independence. Known external scalar inputs and direct input-content reads
   may remain unknown values without constituting a broken definition chain.
5. Only an established coordinate-independent ordinary condition may use the
   recorded first-arm scenario. Operation-internal numeric selects stay intact.

Contract additions: coordinate provenance records, condition-attribution status
and explicit execution-condition metadata. Keep `preserve_domain` in the query
scenario so downstream definitions retain conditional joins. Context predicates
on child operations remain the common input to workload and dependency stages;
consumers must not independently select another arm. The dependency adapter may
read the new group kind but its inference algorithms remain frozen. Unresolved
or mixed-domain inference remains a reportable gap rather than a fabricated edge.

This revision preserves slot-enumeration guards and their symbolic coordinates;
it does not claim that the new dependency pass already folds every selector or
that the default Program/latency route has migrated. Exact selector lowering can
be integrated separately, consuming the retained execution-domain information.

Milestones:

1. Independent review of this plan and contract boundaries.
2. Implement shared query-provenance attribution, selection policy, domain
   metadata and report/consumer wiring. Retire the separate transitive thread-only
   scanner; do not maintain two competing recursive attribution algorithms.
3. Test alias chains, reassignment/shadowing, nested outer-loop conditions,
   mixed loop/thread predicates, CTA conditions, constant resolution, incomplete
   provenance, input-dependent scenarios, and the actual GEMM slot guards.
4. Review implementation; run the four primary examples before an elementwise
   smoke test. Check selected structure semantics, not just successful reports.
5. Freeze and scan selection/workload/dependency across the catalog. Summarize
   gaps and changes without scan-driven fixes. Do not commit or push implicitly.

Review refinements: query definition IDs are visited evidence, not by themselves
a completeness proof. Attribution must also inspect the resolved expression for
coordinate identities introduced by caller/entry substitutions. Unindexed
substituted symbols, unknown calls, deferred memory/state and implicit runtime
computation remain incomplete. Register coordinate identities in the shared
query index; preserve owning-loop provenance of loop-carried definitions.
Execution-condition groups must not silently enter the old `uniform` dependency
rule: retain both guarded summaries, mark projection pending, and do not invent
cross-iteration edges. Pure loop/CTA filters do not create new thread issuers.

The shared resolver returns coordinate identities, attribution completeness and
attribution reasons separately from numerical status. Each recursive return
combines these fields. Captured substitutions are inspected at definition time,
never reevaluated against later mutable bindings. Only explicitly declared input
symbols/storage qualify as external leaves. Input reads retain their index and
predicate provenance. Unknown free symbols and zero-argument runtime calls remain
incomplete. A loop-body state retains its owning coordinate even on failure;
loop-exit state does not introduce that completed loop as an active coordinate.
Selected joins follow the actual scenario, not every inventoried alternative.

Execution-condition groups are guarded alternatives, not sequential children.
Their metadata records query/use identity, source/occurrence, coordinate kinds,
completeness and reasons. Dependencies retain an opaque guarded-arm union and a
projection-pending diagnostic until this relation is supported; no fabricated
sequence edges or implicit ordinary/uniform treatment is allowed. Tests include
captured aliases, `A[tx]` versus `A[0]`, unknown calls, carried state, selected
joins, outer-loop references and downstream nonserialization.

### Historical initial policy (superseded where inconsistent with the revision)

- Resolve a condition from existing contextual facts when possible, selecting
  the established arm.
- For an ordinary condition not determined in that context, choose `then` by
  the explicit `first` policy. An absent selected arm is an empty sequence;
  never silently substitute the other arm. The choice is a modeling assumption,
  not evidence that the original predicate is true and not a worst-case bound.
- Preserve identified WS roles and statically established thread partitions as
  execution-domain groups. Selection applies recursively inside each role.
  Do not discard a producer/consumer or serialize disjoint thread roles merely
  to obtain a branch-free tree. This grouping is not a residual ordinary branch.
- Operation-internal numeric selection remains operation semantics, with its
  operand uses preserved. It is not another structural execution path to choose.
- Address uncertainty, dynamic trip counts, unsupported break effects and
  synchronization meaning are not solved by selecting an arm. Keep their local
  findings without inventing values or advancing the frozen downstream passes.

## Output contract

### Participation clarification (2026-10-23)

Thread filtering is not control-path selection. A selected execution-domain
group owns a `ParticipationFact`, not a `BranchFact`; its child operations keep
their predicate and issuer scope. Unknown membership preserves both domains and
is reported under `thread_participation`. Following operations recover the
parent domain. WS role groups remain parallel domain groups, not a sequential
flattening. Domain identities alone do not establish launch/completion order.

Control selection, participant resolution and residual context (including loop
bounds) have separate report statuses. Overall coverage still includes all
limitations; this change must not hide gaps or claim improved inference.
Workload and dependency algorithms remain unchanged; their shared domain-fact
input accepts the explicit participation contract. Neither reevaluates branch
choices. Transitive thread-dependence remains conservative: this revision does
not discard data-dependent lane predicates or simulate their numerical values.

Validation includes thread-subset scope restoration, unresolved membership,
unresolved loop bounds, concurrent-domain conflicts, WS routing and all four
primary examples. The previous scan remains immutable evidence; new results
must identify the revised contract/schema.

Use a distinct `SelectedStructureResult`, not an in-place mutation of the raw
`StructureResult`. Its execution tree has leaves, sequences and loops within
each execution-domain/role group; no unresolved ordinary branch nodes remain.
Compiler attributes and source metadata are retained as needed. Source and
source identities survive pruning. New contextual occurrences belong to the
selected scenario; an explicit source projection lists their original occurrences
without asserting that sibling domains are interchangeable.

Each selection records source, occurrence, condition/use identity, chosen arm,
resolution basis (`resolved` or `assumed_first`), removed occurrences and policy.
The report states that predictions downstream describe the selected scenario.

The selected product must be internally consistent:

1. Prune operation sites and issuer bindings with the execution tree; preserve
   valid source identities rather than renumbering by remaining list position.
2. Project branch-exit definitions onto the chosen arm, including unchanged
   incoming values for an empty arm. Queries after a branch must not still join
   both original arms. Reuse expression/index infrastructure, not a new parser.
3. Recompute affected context facts and subsequent binding/loop-bound queries.
   Original branch predicates remain provenance; an assumed choice must not be
   mistaken for a proved narrowing of a thread or loop domain. Preserve unrelated
   unresolved facts. Do not merely change `unknown_context` to `interpreted`.
4. Keep original diagnostics separately from selected-path diagnostics. Removed
   operations are intentionally excluded, not missing-source extraction failures.
5. Query caches/results must belong to the selected scenario, not silently reuse
   results computed from the unselected branch join.

Proposed public functions are `select_branches(structure, policy="first")` and
`branch_selection_report(result)`. The exact data fields and minimal query-index
projection should be finalized in review before implementing them. This phase
does not change the default latency route or its branch interpretation.

### Review amendments and consumer requirement (2026-10-23)

The user requires both staged consumers to receive the same selected artifact
at completion of this revision. Freezing their algorithms does not forbid the
minimal entry/type/report wiring needed to change their common input. Current
staged calls are `extract_operation_work(result)` and
`analyze_dependencies(result)` in `api.py`; neither consumes the other's output.
The default latency path still invokes `translate(capture, bindings)` and is a
separate, explicitly unconverted consumer. Do not call it migrated by implication.

The initial independent review requested these implementation refinements:

- Reuse contextual normalization in a fresh scenario rather than editing old
  snapshots. Selected-path queries may affect subsequent branch choices and
  loop bounds; determine each choice once in structural order.
- Selection applies to contextual occurrences. Source-indexed join definitions
  must not be globally overwritten when a source has multiple domain instances.
  The selected query view must resolve a use against its applicable definition
  context. Preserve original IDs and record specialization mappings explicitly.
- Retain evaluation of a branch condition and its effects before the selected
  arm. A single-child selection record can preserve the original condition use
  without presenting alternative execution branches downstream. An unknown
  effect must not disappear just because its branch was chosen.
- Protect thread/WS execution domains based on their context and referenced
  coordinates, not solely successful existing branch classification. An
  unclassified role/domain remains an explicit domain limitation, not silently
  a selected ordinary branch. Numeric expression selection and store predicates
  are outside the structural-arm selection policy.

Before implementation, review the concrete scenario-query representation and
tests. Do not claim that pruning alone fulfills these amendments.

The concrete design passed independent review: an explicit `scenario_domain`
is inherited through sequences, loops and ordinary selected arms. Only an actual
thread/domain split creates a child domain. Join queries look up the same source
in that exact domain or its registered ancestors, never siblings or nearest path
prefixes. A choice not yet recorded remains unresolved. Loop scenarios do not
reselect their arms under ordinal overrides. Conditions remain evaluation leaves
referencing their original use and reference identities; effects remain in the
original immutable definition inventory.

## Implementation and review checkpoints

1. Review the selection contract, role-group representation and definition/context
   projection. Confirm no downstream algorithm changes are needed in this phase.
2. Implement the standalone pass and its JSON/Markdown/HTML report. Add a staged
   entry stopping immediately after branch selection, using existing entry/report
   infrastructure. Leave later passes `not_run` at that stop point.
3. Independently review the code; run focused native tests and the four primary
   example regressions, then an elementwise case and the fixed full catalog.
4. After standalone validation, wire both staged consumers through one common
   selection point, without changing their inference algorithms. Record selection
   assumptions in both reports. Repeat staged acceptance and freeze the snapshot.
   Summarize scan findings without unplanned fixes. Default Program migration is
   not included and needs its own later acceptance checkpoint.

## Required tests

- Constant true/false and unresolved ordinary branches; if-without-else.
- Sequence, branch-in-loop, loop-in-branch and nested branch selection.
- A selected assignment consumed after the branch, including a later loop bound;
  unselected definitions cannot remain live in the query result.
- Identical predicate text at different uses/versions/occurrences is not merged.
- An assumed symbolic predicate does not manufacture a numeric range or remove
  iterations; the modeling choice is visible in the report.
- GEMM/GQA role preservation, non-WS thread-domain preservation and recursive
  selection inside each role without introducing cross-role sequence order.
- Numeric `if_then_else` operand uses remain present as operation semantics.
- Removed diagnostics remain traceable, independent address/loop gaps survive,
  and original structure snapshots are unchanged.
- Both staged entry modes invoke selection and pass its exact output to the
  respective consumer; neither re-normalizes the original input or bypasses
  selection. Standalone APIs make the selected input requirement explicit when
  promoted, rather than silently falling back to the raw artifact.
- Preserve condition-side effects, independent domain instances and unchanged
  incoming definitions when the selected arm is empty.

Acceptance is branch-selection consistency and attributable reports, not a claim
that unresolved addresses or dynamic control are newly understood. No automatic
commit, push, WS dependency migration or default-model cutover is included.

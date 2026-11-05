# Workload lineage and selected-domain projection plan

Status: independently reviewed and accepted, 2026-11-04.  Implementation,
targeted validation and the final pinned 269-case regression are complete.
The first scan found one false requirement for a P1-proved empty logical
domain; the detached projection now carries it as inactive zero work without
changing P1, P2 or P3, and the final scan confirms the correction.

## 1. Scope and non-goals

Repair the join between source workload facts and operations produced after
more than one structural normalization.  The change is limited to branch
selection, P1-owned provenance and the P1-to-instance-work adapter.

P2 and P3 are frozen.  In particular:

- `OperationInstance.source_operation_id` keeps its current meaning: the ID of
  the current `PlannedOperation` consumed by P2;
- P2 endpoint construction, operation lookup, participant logic, dependency
  inference and output schemas do not read workload lineage;
- P2 does not classify workload, choose a charging owner or recompute a count;
- P2-output continues to carry the ordinary `ExecutionStructure` required by
  P3, but neither P2-output nor P3 may read workload lineage or instance-work
  projection;
- P3-A/B/C retain their existing P1 dependencies and semantics.  Lineage must
  not change region reduction, access/dependency projection, hard boundaries,
  chain analysis, participant handling or final assembly;
- main-Pipeline-axis work averaging remains an open question and is not part of
  this implementation.

### 1.1 Existing P3 dependency on P1

P3 is not independent of P1.  The common `PipelineOutput` intentionally embeds
the P1 `ExecutionStructure`, and the current P2-output/P3 implementation
consumes these established fields:

- P2-output: `root`, `instances`, `ws_scopes`, P2 scope/body ownership and the
  derived outside-instance inventory;
- P3-A: every `ExecutionNode`'s `kind`, `source`, `occurrence`, `children`,
  `operations`, `original` and `effective_domain`; instance `disposition`;
  `outside_instances`; and each P2 plan's header/body IDs, resolved domain and
  boundary;
- P3-B: `execution.operations`, `PlannedOperation.site/context`, current
  `source_operation_id`, instance bindings/participants/disposition, selected
  query inventory, conditional-value facts, and root ancestry;
- P3-C: A/B ownership, boundaries and dependencies, P2 plan operations, the
  original P1 instance ordering, and instance participants used as the
  participant fallback during assembly;
- reporting only: P1 diagnostics, operations and instances.  The
  representative CTA may be forwarded as report/ledger context, but is not
  reinterpreted as a dependency or workload fact.

Those reads are part of the existing P1/P3 interface and are not redesigned in
this work.  The new workload side product is outside `ExecutionStructure`; P3
must not be able to discover it merely by following `PipelineOutput.execution`.
The added selection lineage is audit-only for P3 and must not participate in
P3 equality, ownership or routing decisions.

## 2. Failure being repaired

Workload is bound from the first selected structure.  P1 may later choose a
representative CTA and select the original structure again.  Removing a wrapper
can change a placement from `then/body` to `then`.  Both placements denote the
same source operation, but the current exact `operation_identity` join treats
them as unrelated and reports `workload_fact_missing`.

This is not solved by ignoring occurrence fields, matching printed paths or
rerunning workload.  The same raw operation can have several contextual
occurrences, and later transformations can clone an occurrence.

## 3. Two-level projection contract

### 3.1 Selection-owned operation projection

Add an operation-level projection to `SelectedStructureResult`:

```text
OperationProjection
  current_operation_id
  parent_operation_id | None
  workload_ref
  current_placement
  parent_placement | None
  current_domain_ref
  parent_domain_ref | None
  transformation
  domain_relation
  charging_relation
  lineage
```

`workload_ref` is immutable after the selected structure on which workload is
bound.  For the first selection it equals that selection's operation identity.
Every later transform copies it.  `lineage` is append-only and contains the
ordered placement transformations; consumers do not walk it to find work.

Later selection accepts the previous `SelectedStructureResult` as its lineage
parent even if normalization still starts from `parent.original.raw_root`.
Lineage is emitted by the traversal, not reconstructed after
`assemble_structure`:

1. Every frame carries a stable `DomainRoute`, a tuple of traversal-owned edges
   such as `(branch SourceRef, arm role, partition ordinal)` and any explicit
   transform clone ordinal.  Every selected arm contributes an edge even when
   its wrapper is removed.  Wrapper/sequence occurrence numbers and generated
   scenario-domain strings are not part of this key.
2. Every selection publishes a `PlacementTransition` when `visit()` registers
   a raw `SourceRef` on a `DomainRoute`.  It records current occurrence,
   current route, exact parent occurrence/route (if any), child role and the
   structural transformation.
3. The first selection has no parent and establishes the workload-owned
   placement.  Its transition table becomes the parent-placement table for a
   later selection.
4. A later traversal carries the route/cursor in its frame.  Retained wrappers
   keep it.  Selecting an arm or partition extends it with the explicit edge.
   The exact parent placement is the unique prior transition keyed by
   `(raw SourceRef, DomainRoute)`.  Removing a wrapper changes only the current
   occurrence; it does not change the route or search for a similar parent.
5. At an operation site, `(SourceRef, use_id, expression_path)` validates that
   current and parent placements refer to the same raw operation.  The parent
   placement itself comes only from the cursor/transition table.

If `(SourceRef, DomainRoute)` is missing or non-unique, lineage is unresolved.
A post-hoc search by occurrence, generated domain string, prefix or printed
path is forbidden.  `current_domain_ref`/`parent_domain_ref` are stable IDs of
the corresponding routes, not the temporary `domain:<occurrence>` labels used
by query evaluation.

The stable syntactic anchor is `(SourceRef, use_id, expression_path)`.  It
restricts candidates but never decides between repeated contextual occurrences.
The final decision also requires the explicit parent placement and parent-domain
relation published during traversal.

Supported relations are:

- `retained`: one parent, one child; inherit `workload_ref`;
- `disjoint_clone`: one parent, several children with proved disjoint execution
  domains; each inherits `workload_ref` and is charged only on its own domain;
- `alias_clone`: several placements denote the same execution domain; exactly
  one is the charging owner and all others carry an explicit `charge_ref`;
- `inactive`: retain provenance but charge zero;
- `merge`: more than one source operation contributes to one result; report
  `workload_aggregation_required` in this slice.

Multiple possible parent placements produce `workload_lineage_ambiguous`.
Selecting the first candidate or falling back to `(SourceRef, expression_path)`
is forbidden.

The current traversal is not known to create semantic aliases or multi-source
operation merges.  Those relations remain explicit in the contract: unless a
future transform emits `alias_clone` or `merge` during traversal, the adapter
reports ambiguity/aggregation rather than inferring one afterward.  A disjoint
clone proof is the exact `DomainPartition`/domain edge emitted by traversal;
different occurrence strings alone are not proof.

### 3.2 P1-owned instance-work projection

P1 keeps its existing `OperationInstance` objects for P2.  A separate builder,
called only by the workload adapter after P1, emits:

```text
InstanceWorkProjection
  instance_id
  current_operation_id
  workload_ref
  work_scope_ref
  logical_count | logical_count_formula | None
  logical_count_status
  participant_domain
  activation
  charging_relation
  charge_ref | None
  lineage_ref
```

`work_scope_ref` is explicit.  It replaces the current derivation based on
slicing `instance_id` after `source_operation_id`, which is not valid for clones
or aliases.  It contains the owning pipeline/outer region, selected scenario
domain, exact participant-domain key, iteration bindings and segment.  Two
branch or participant clones with equal bindings therefore remain distinct.
Only an explicit `alias_clone` may share a charging owner through `charge_ref`.
Reuse/fused lookups use `(workload_ref, work_scope_ref)` and reject duplicate
charging owners instead of overwriting a dictionary entry.

`instance_inputs` is the only ordinary adapter that consumes this detached
side product.  It sends `workload_ref`, scope, bindings, weight and
selected-domain facts to instance-work.  The side product is not stored on
`ExecutionStructure`, `PipelineAnalysis`, `PipelineOutput`, or any P3 product.
P2 and P3 continue to receive the unchanged execution structure and current
operation IDs.

## 4. Selected-domain counting

Local workload classification remains authoritative.  P1 supplies only neutral
execution-domain facts.  The selected-domain builder uses the exact ranges and
predicates already captured on the owning `ContextNode`; it may use the common
exact domain partitioner to count a finite union of disjoint boxes.  It does
not infer counts from addresses, buffer shapes or operation names.  If the
predicates do not form an exact finite partition, the logical count remains
unresolved.

For a scalar-invocation quantity:

- logical-element work uses
  `LocalWorkQuantity.formula * selected logical count`;
- physical-thread work uses
  `LocalWorkQuantity.formula * selected participant count`;
- collective work is charged once per selected operation instance.

If the pre-P1 `SourceWork.formulas` lost a count because an unresolved branch
made `scalar_count=None`, an exact P1 selected domain authorizes recomputing the
aggregate from the original `LocalWorkQuantity.formula`.  This is numeric
projection, not workload reclassification.  Counts are never inferred from
buffer shape, access extents or operation names.

An unavailable selected domain preserves the existing unresolved quantity.
Inactive/unselected projections, including a selected logical domain proved to
contain zero elements, retain operation identity but charge zero.  This fact is
carried through the detached instance-work product and is not inferred again by
P3 or tile binding.  Main-Pipeline-axis-dependent
formulas remain symbolic and retain their current requirement; their finite
round average is deferred to the shared ordinary/persistent open question.

## 5. Conservation and validation

For every source workload fact and `work_scope_ref`, validation checks:

- at most one charging owner for an alias domain;
- disjoint clones have proved non-overlapping domains or explicit conserving
  weights;
- inactive placements contribute zero;
- no instance has an unknown or ambiguous parent projection;
- a multi-source merge never enters the single-source projection silently;
- reuse/fused references resolve to exactly one instance in the same explicit
  work scope.

Reports expose the current placement, immutable workload reference, selected
domain, charging relation and full lineage.  These audit fields are not added to
P2 reports or used by P2 decisions.

## 6. Implementation sequence

1. Add traversal-owned `PlacementTransition` and operation-projection contracts
   plus report serialization; no behavior change.
2. Make repeated selection accept a lineage parent, thread a lineage cursor
   through `normalize_context`, and emit exact operation projections during
   traversal.  Keep normalization and branch policy unchanged.
3. Add a detached `build_instance_work_projection(p1)`
   adapter, including
   explicit work scope and selected logical/participant domains.  Do not attach
   its result to P1 or any P2/P3 contract.
4. Change `instance_inputs(p1, projection)` and workload projection to consume
   only this side product.  Do not change P2/P2-output/P3 call sites or
   contracts.
5. Add conservation validation and explicit ambiguity/aggregation diagnostics.
6. Remove no legacy path until before/after reports show that all normal joins
   use the new exact projection.

## 7. Acceptance tests

- conditional store changing `then/body` to `then` retains its workload fact;
- AvgPool wrapper removal retains scalar work;
- two or more consecutive wrapper removals compose lineage;
- ordinary selection followed by representative-CTA selection;
- one-to-many disjoint clone conserves total work;
- alias clone has one charging owner and no duplicate work;
- repeated occurrences with the same syntactic anchor use parent placement to
  select the correct fact;
- ambiguous parent placement reports `workload_lineage_ambiguous`;
- multi-source merge reports `workload_aggregation_required`;
- reuse/fused operations resolve correctly in cloned scopes without dictionary
  overwrite;
- logical-element and physical-participant counts remain distinct;
- a selected arm closes a logical count without rerunning workload;
- inactive/unselected operations charge zero;
- a structurally retained operation whose selected logical domain is exactly
  empty reaches final binding as an inactive zero-work endpoint, not as an
  unresolved positive-byte operation;
- representative ordinary and WS cases have byte-for-byte identical P2 input
  key fields and P2 output before and after the change;
- metamorphic P3 tests run A/B/C with ordinary and WS P1/P2 products while
  changing only workload lineage metadata, and require identical reductions,
  dependencies, boundaries, ownership and assembly;
- a static contract test rejects imports of the new workload-projection module
  and reads of `operation_projections`, `work_scope_ref` or
  `InstanceWorkProjection` from P2, P2-output and P3 modules.  Existing P3
  fields historically named `workload_ref` but equal to the current operation
  ID are not this new lineage contract and remain unchanged;
- the four primary examples pass, followed by the pinned full-catalog scan.

The full scan must separately retain the documented zero-trip-loop issue and
main-Pipeline-axis nonuniform-work open question; neither is closed by lineage.

## 8. Validation record

The first frozen post-refactor scan completed all 269 non-deferred cases in
1244.57 seconds.  Relative to the preceding compact baseline it changed five
cases from partial to complete and initially changed one Paged Attention case
from complete to partial.  The latter was not a P3/P1 regression: P1 proved an
`else` store's selected logical count was zero, while final tile binding still
required a positive byte count.  The zero-domain contract above removes that
false requirement; the real case again completes with latency in both focused
and final full-catalog reruns.

The final post-fix scan completed all 269 cases in 2318.3 seconds with 203
complete, 29 partial and 37 failed.  It produced complete-semantic latency for
201 cases, latency with documented gaps for 2, and no latency for 66.  Relative
to the first scan, complete increased from 202 to 203, partial decreased from
30 to 29, failures remained 37, and requirements decreased from 30 cases / 275
records to 29 cases / 272 records.  The one timeout remains the existing
`attention-mla-decode-split1-k8192` backend-search limitation.

The same frozen source also passed the four primary examples (GEMM, GQA, GELU
and Sum), the lineage/P3-freeze targeted suite, ordinary and WS poison tests,
and an independent implementation review.  Four documented persistent-WS cases
and the independent MLA backend-search timeout remain deferred from
full-catalog acceptance.

## Open question: move all structural control normalization before workload

The current public route selects branches once after Structure, binds workload,
then lets P1 choose a representative CTA and invoke branch selection again.
That second structural rewrite is why workload lineage currently has to bridge
placements created on opposite sides of workload binding.

A future refactor should make the post-Structure selection pass the sole owner
of semantic branch and loop normalization.  Its final product should include
representative-CTA binding, ordinary branch selection, thread-participant
partitioning, loop-variable interval splitting, and zero/single-trip wrapper
simplification.  Workload and P1 would then consume the same stable normalized
tree.  P1 would retain only scheduling/modeling transformations: Pipeline-scope
location, inner-serial `full`/`cap16` planning, representative instances,
weights and segments.

This refactor is deliberately deferred.  It must preserve the existing P3-to-P1
contract documented in section 1.1, keep WS structural nodes explicit, and
distinguish structural loop simplification from Pipeline representative-round
planning.  Acceptance requires removing the P1 call to `select_branches`,
binding workload only after the sole normalization result is final, proving
ordinary and WS P2/P3 reports unchanged, and then simplifying—rather than
silently bypassing—the cross-selection lineage machinery.

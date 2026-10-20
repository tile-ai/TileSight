# Recursive Vocabulary Adapter

Status: step 1 independently reviewed and approved; implementation pending.
Parent: `conditional-entry-retirement-plan.md`.

## Objective

Connect the existing operation vocabulary to `collect_source` without invoking
the old structural traversal. This is the next integration checkpoint, not a
second public analysis mode. The public entry changes only after operation
aggregation and target projection pass their own checks.

The recursive tree supplies execution context. The vocabulary registers
buffers, accesses, work and effects. It must not select branches, bind source
variables again, advance scalar state or visit child statements.

## Context conversion

Build one invocation frame from the node's effective domain and its ancestor
snapshots. Do not read stale mutable traversal state from a previous leaf.

| Vocabulary input | Source and conversion |
| --- | --- |
| Expression environment | Fork of the interpreted entry context |
| Source occurrence | Original `StatementNode.source` |
| Grid metadata | Original physical CTA axes and declared extents |
| CTA activation | Effective coordinate ranges, retained separately from grid size |
| Thread identity | Original physical thread axes and effective participation domain |
| Actor/thread selection | Exact supported projection of the participation domain; no guessed interval |
| Temporal loop identity | Original loop source and variable; preserve symbolic round coordinates |
| Selected slots | Explicit selector records, not restored temporal axes |
| Element lanes | Interpreted element axes; the aggregation consumer declares consumed axes |
| Predicates | Original and interpreted conditions, without assuming a narrowed range erased a guard |
| Definition scope | `scope_for(domain)` |
| Binding definitions | Existing `binding_output`; no reevaluation or replacement witness |
| Compiler pipeline metadata | Original loop annotations and statement identities |

SourceLoop construction and execution-class naming conversion have one
implementation. Temporary lane normalization used by the existing operation
vocabulary belongs to its scratch environment; it must not change original
source variables or the recursive tree.

The callback must receive the current leaf snapshot, without children or
products, in addition to ancestor snapshots. Its occurrence order contains
the current choice role even when a branch directly contains a leaf.
Ancestors alone are insufficient: do not reconstruct then/else ownership by
reevaluating the condition. Migrate internal callback callers and tests
together; this is not a new public interface.

Scope entry sees the parent domain, not the domain after introducing its own
axis. Retain the already constructed `ExecutionAxis` on its owning
RecursiveNode as explicit introduced-axis metadata. It survives the
children/products-free snapshot and includes zero-extent loops. This records
the interpreter's existing result; it does not parse a header again.
Retained/unresolved boundaries have no invented axis. A selected-slot node
also retains its selector: its original axis metadata must not be mistaken
for an active temporal axis. Scope registration reads this field to register
launch/loop facts before descendant callbacks.

The existing actor tuple describes one x-thread interval. If a domain cannot
be represented by that contract, retain the precise domain and an adapter
gap; do not silently collapse a union, strided set or multidimensional
participation into a larger interval.

The invocation frame explicitly saves, sets and restores `env`, `_source`,
`current_source_event`, `path_predicates`, `_access_predicate`,
`_access_guards`, `_element_guards`, `thread_select`, `loop_stack`,
`loop_sites`, `loop_vars`, `loop_extents`, `source_loop_context` and the
invocation evaluation-scope override. Original launch metadata is registered
separately; buffer/name/view registries intentionally persist. Audit any
additional temporary attributes read by the selected vocabulary methods
before implementation, rather than relying on this list as exhaustive.
Install empty values explicitly as well; an absent predicate or loop list
must not inherit the preceding invocation's state.

The real `_evaluation_scope` consumer must read the frame's explicit
`scope_for(domain)` value while the adapter is active, including calls from
`_elementwise` and definition-domain validation. An unused scope field on a
frame is insufficient. The old public traversal retains its existing scope
only until its callers migrate; remove that alternative at cutover.

## Collection lifecycle

The adapter has a leaf callback and a scope context manager:

1. Scope entry installs its invocation frame and validates expressions owned
   by that scope once. Block annotations register barrier declarations once
   per actual scope invocation. Launch registration records metadata without
   rebinding source variables.
2. A binding scope may expose its recorded definition to definition-use and
   aggregation consumers. A missing successful output remains a localized
   gap; it is not an invitation to recompute the RHS.
3. Each leaf reserves one event, validates owned expressions, attaches
   CallFacts when applicable, invokes `_evaluate` or the data-store vocabulary,
   stamps products and finalizes the event. A control-scalar store retains
   effects but has no vocabulary state update.
4. Scope-owned expression effects have finalized zero-product events.
   No event is attributed to an arbitrary descendant leaf.
5. Scope exit restores vocabulary lexical state. It does not export scalar
   values, repeat effects or swallow a callback failure.

Refactor shared validation/CallFacts/finalization helpers rather than copying
the relevant part of `_stmt`. Existing operation schemas remain authoritative.
The adapter must never call `_stmt`, `_if`, `_for`, `_parallel`, `_flatten`,
`LoopState`, `bind_value` or `assign_scalar` to reinterpret source semantics.

Parameterize `_store_work` with supplied element lanes (empty by default for
unchanged existing callers) instead of its current hardcoded empty list.
The adapter passes the interpreted axes through the existing lane-normalization
and element vocabulary. `_elementwise` performs lane-work accounting once;
the callback must not multiply emitted work again by the domain measure.
Step 1 tests these leaf facts only. It does not claim that target aggregation
has consumed the axes: that projection and its duplication checks belong to
step 2.

Registration mutations are not transactional today. This checkpoint must not
catch a leaf failure and continue emitting a supposedly complete target from
partially mutated registries. Preserve progress and the localized diagnostic;
failure recovery needs an explicit registry transaction design if introduced.

## Compatibility audit before public cutover

The recursive binder currently uses the control-expression resolver. Audit
floating-point lexical definitions and data expressions against the existing
vocabulary before claiming its coverage is equivalent. If the binder cannot
retain a valid definition, improve the shared binding contract in a reviewed
change; do not call the old binder as a hidden fallback.

Likewise, catalogue block bindings, declarations, assertions and attributes
accepted by the old entry but not yet interpreted by the recursive route.
These are genuine compatibility gaps, not reasons to leave two permanent
structural parsers.

## Implementation and retirement sequence

1. Introduce the frame conversion and shared lifecycle helpers. Exercise real
   tile calls, ordinary stores, control stores, effects-only scopes and
   declaration metadata through `collect_source`.
2. Connect element-definition and element-work aggregation to interpreted
   nodes and exact witnesses. Remove its reliance on `_flatten`; document
   the consumed axes and multiplicity of every aggregate.
3. Connect recursive structure to existing loop/ordinary/WS target consumers.
   Verify conditional reaching writes and target selectors separately.
4. Switch the public entry once. Delete replaced structural traversal,
   independent scalar merge and replay call sites; keep no per-kernel switch
   and no silent old-parser fallback.

Each step requires plan and code review. Approval covers step 1 only;
steps 2–4 need concrete contracts before implementation.

## Acceptance for step 1

- Callback tests fail if the old structural visitor or scalar assignment is
  called.
- Real native fixtures verify work, access extents, original loop identity,
  predicate/participant identity, effects, CallFacts and event finalization.
- Direct branch-to-leaf fixtures preserve both choice roles without a
  condition reevaluation. Adjacent invocation fixtures detect stale frame
  predicates, selections, loops and evaluation scopes.
- Element-store leaf fixtures verify supplied lanes and exact work counts;
  they do not treat an unprojected element axis as a target loop.
- Multiple invocation domains for the same source retain distinct events and
  exact product bindings.
- Declared grid/thread extents do not shrink to a selected branch range.
- Binding witnesses and their parent links are identical at creation and use.
- Scope-owned unknown/effect diagnostics survive population and partial-report
  conversion.
- Four primary examples and existing source/protocol/report tests remain
  unchanged through the public entry.
- No new full-latency coverage is claimed until the public switch and frozen
  catalog comparison.

## Independent review

The first review required current-leaf choice identity, scope-introduced axis
metadata, an actual element-lanes interface, and a real evaluation-scope
consumer override. The revised plan also specifies temporary-state cleanup.
The independent reviewer approved step 1 after these corrections. Acceptance
must exercise real `_elementwise` definition validation, neighboring
invocation isolation and scope-owned zero-product effects, not only frame
field assertions. No later step or coverage gain was approved implicitly.

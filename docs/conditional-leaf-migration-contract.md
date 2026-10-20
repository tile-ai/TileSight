# Conditional Leaf Migration Contract

Status: store-work checkpoint independently reviewed and implemented; native
regression passed. Later public-entry checkpoints remain unapproved.
Parent: `conditional-entry-retirement-plan.md`, step 2.

## Single interpreter and identity

The existing StatementNode tree remains the structural input. Recursive
interpretation owns sequence order, branch domains, lexical bindings, temporal
axes and scalar state transitions. Operation extraction consumes that context;
it does not visit child statements or select branches.

Preserve three identities separately:

- Source owner: the original statement occurrence, not its printed text.
- Invocation case: the owner's activation domain and scalar-context version.
- Vocabulary product: the operation ordinal within that invocation.

One owner may have different products in different cases. Do not merge them
by SourceRef alone or multiply their work by the number of partition boxes.
The current `source_input` replay bridge cannot be used unchanged for this
entry: it rejects multiple vocabularies at one source. The recursive leaf
result must carry its own invocation/product associations directly.

## State ownership

| State | Authoritative owner | Vocabulary access |
| --- | --- | --- |
| Syntax traversal, sequence/branch/loop ordering | recursive interpreter | No child traversal |
| Lexical/control scalar values, writes, branch exit and escape | recursive/scalars | Scratch context only; no authoritative assignment |
| Effective domain, ranges and physical CTA/thread identity | recursive interpreter | Read identity; scratch simplification may bind temporary lanes |
| Element axes already aggregated | recursive aggregation boundary | Explicit consumed-axis list; no second `_flatten` traversal |
| Tensor/buffer/view declarations, generated product names | vocabulary registry | Explicit registration, not hidden structural interpretation |
| Event reserve/finish, CallFacts, effects, provenance | collection lifecycle | One lifecycle for one invocation case |
| Barrier declarations | block scope hook | Record once with its declaration domain |
| LoopOccurrence and target loop mapping | structure projection | Original source and target selector identities stay distinct |
| Progress/partial diagnostics | public analysis progress | Preserve finalized versus interrupted products |

The current Walker vocabulary mutates `names`, `bufs`, `tensors`, views, split
records, counters and definition-use registries. Its expression substitutions
may record unknown values. Therefore the callback context must be a fork,
not the recursive interpreter's live outgoing state. A fork alone is not a
transaction for shared registries: a failed vocabulary invocation must not
be followed by target emission that treats its partial mutations as complete.
Continuation across such failures requires the later explicit registry
transaction/local-gap checkpoint; do not silently catch and continue here.

## Audited call-site migration

| Existing entry | Retained responsibility | Responsibility moved or retired |
| --- | --- | --- |
| `_stmt` | Leaf validation, facts, stamping, collection lifecycle | Structural dispatch stays out of callback |
| `_evaluate` | Tile operation vocabulary and synchronous marker classification | No recursive child execution |
| `_store` | Store-expression facts and data-work extraction | Control scalar assignment belongs to recursive/scalars |
| `_elementwise` | Existing operation/traffic vocabulary | Runs on scratch context with supplied lanes/predicate |
| `_parallel` / `_flatten` | Work aggregation semantics | Retire second structure visitor after recursive aggregation is wired |
| `_branch`, `_if`, `_predicated` | Existing participant classification facts | Retire branch traversal and independent scalar merge after cutover |
| `_for`, LoopState | Existing operation loop metadata | Recursive traversal/state transition and source-loop ownership |
| `_barrier_declaration` | Declaration record | Called by block hook, not replayed per leaf |
| `_bind_launch` | Capture launch facts | Must not rebind the recursive live context |

No callback may invoke `_stmt`, `_if`, `_for`, `_parallel`, `_flatten` or
LoopState to reinterpret a subtree. Migration includes constant and thread
branches; do not leave a second permanent public parser for ordinary cases.

## First implementation checkpoint: isolate store work

Before changing public admission, separate the store operation vocabulary from
control-scalar state updates:

1. Centralize the existing control-store classification used by `_store` and
   `_element_body`; preserve its current semantics in this mechanical slice.
2. Add a store-work extraction method that emits element/data work only and
   never validates effects or assigns a control scalar. A classified control
   store produces no tile operation here; recursive/scalars remains responsible
   for its state transition.
3. Keep the existing `_store` public traversal wrapper behavior unchanged:
   validate exactly once, apply its existing scalar update when applicable,
   otherwise call the shared work extractor. Remove duplicated scalar/data
   classification expressions from those call sites.
4. Test that direct work extraction does not call scalar assignment or effect
   validation; ordinary data stores still call the existing element vocabulary
   once, while the old wrapper retains its exact validation/state behavior.

This checkpoint is a dependency of the recursive callback, not E1 coverage
acceptance. Its temporary old wrapper will retire at the public entry cutover.
It does not introduce an alternative branch parser or a fallback execution.

## Remaining contracts before public entry cutover

- Supply the callback's complete context: source occurrence, activation domain,
  participants/thread selection, original loops, element lanes, predicates,
  guards and operation-definition use. A bare ExpressionContext is insufficient.
- Unify definition ownership. Walker uses evaluation-scope identities whereas
  recursive scalar updates currently use SourceRef; conversion must preserve
  guarded definition provenance, not swap these identity types implicitly.
- Specify source choice → target selector domains and conditional SSA
  reaching writes. Official carried-buffer touches are not write proofs.
- Replace source replay with direct invocation associations, then migrate
  structural hooks and element aggregation in reviewed checkpoints.
- Remove the old traversal/merge call sites once their consumers migrate;
  test both old successful examples and the fixed refusal cases through the
  single final public entry. Intermediate refactoring alone is not success.

## Store-work checkpoint review

The implementation adds `_control_store` as the unchanged classification and
`_store_work` as the data-work extractor. `_store` keeps its validation and
scalar-update order, and `_element_body` reuses the classification.

Independent static code review passed. Twelve focused tests pass locally;
the local suite reports 217 passed and 457 skipped. Native scalar, definition,
element, loop, target-contract and four-example/report regressions passed
231 tests in 243.93 seconds. The old traversal remains the public entry at this
checkpoint, and no additional catalog case is claimed as complete.

## Next checkpoint: direct invocation-to-product collection

Status: independently reviewed, including the zero-product and classifier
clarifications below; approved for this checkpoint only.

Reuse `recursive.interpret` without introducing a second structural visitor.
Add a collection adapter whose leaf callback receives the existing syntax node
and effective domain and returns the ID of one finalized EventCollector event.
The adapter returns that event's original products directly to the recursive
node. Event identity, not SourceRef or printed expressions, connects each
domain-specialized invocation to its products.

Retain a lightweight `(event_id, invocation domain)` list including finalized
zero-product events. Snapshot that domain before invoking the vocabulary so
scratch-context mutations cannot alter the record. This is not another
structural tree or a claim that all effects are consumed by the target.
The direct collector accepts the existing loop-classification callback before
interpretation; without it, use recursive.interpret's documented default
(parallel loops are element axes, serial loops temporal). Never classify by
events that have not yet been collected and then repeat traversal. The old
replay bridge keeps its current event-based classification unchanged.

- A distinct nonempty-domain invocation must return a distinct event ID.
  Several invocations of the same source are valid. Empty domains do not
  invoke the callback. A finalized zero-product event is valid.
- The callback owns registration/finalization of its one leaf event and must
  not perform structural recursion or authoritative scalar updates. Its full
  Walker vocabulary/context adapter remains a subsequent checkpoint.
- Verify event ID, source ownership and finalization as internal callback
  contract invariants. A broken callback is an implementation error, not an
  unsupported kernel or a fabricated empty operation.
- Reuse one source-index constructor for both the current replay bridge and
  the direct collector. Preserve the replay bridge until the public collector
  is replaced; it is not a new analysis mode or fallback.
- Replace ordinary aggregation's source-position uniqueness lookup with the
  product's exact `(event_id, product_ordinal)` binding. Validate that the
  original product object and event source agree before using event facts.
  Do not select the first event sharing a SourceRef.
- Retain the existing current-bridge handling of ambiguous replay; do not
  guess which old event belongs to which newly partitioned domain.

Test real recursive partitioning where one source branch has two disjoint
CTA intervals. Each invocation retains its own products and event identity,
with no duplicate scalar update. Also test multiple products, finalized
zero products, empty domains, and callback mistakes (wrong source, unfinished
or reused event). Ordinary aggregation must select the actual event by product,
even when another event has the same source. Existing queue and ordinary
consumers must continue to work on the old public path.

This removes a source-identity ambiguity from downstream consumption and
provides the direct collection seam. It does not yet migrate public Walker
traversal, infer conditional target SSA, or count additional catalog latency.

### Direct collection implementation and review

`collect_source` now calls the existing recursive interpreter and associates
each invocation with a newly finalized event. `SourceInput.event_for` uses
the original product object plus its event/ordinal binding. Ordinary aggregation
uses that binding even when another event shares the source location.
The public replay bridge still uses its original loop classification.

Independent static review passed. The initial native invocation and ordinary
wiring bundle passed 58 tests in 19.84 seconds. The subsequent scratch-context
isolation test verifies that invocation domains retain the pre-callback
snapshot. Local full tests report 220 passed and 468 skipped.
The broader native invocation, ordinary/queue/barrier wiring, four-example,
progress, report and joint regression passed 128 tests in 377.82 seconds.
Two tests were skipped because their historical joint observations target a
different TileLang version; those observations are not counted as validated.
No new full-catalog latency is claimed.

## Two-stage collection checkpoint

Plan independently approved. Recursive interpretation first produces the
contextual tree with empty vocabulary products. Collection then walks that
already interpreted tree: it does not reevaluate conditions, update scalars,
classify loops again, or partition domains.

`hydrate_source` accepts an unpopulated tree and an empty event collector.
Only nonempty store/evaluate nodes with a participation measure receive a
vocabulary invocation. This identifies actual interpreted leaves, including
zero-work leaves and leaves with localized gaps; retained descendants and
empty domains do not receive invented work. Existing products or collector
events are internal API misuse, not kernel refusals.

The callback receives original syntax, a scratch domain, and root-to-parent
scope snapshots. Ancestor snapshots retain source, order, selection and
domain, but omit children and products: they expose context, not a second
tree to reinterpret. Their expression contexts are forked. Hydration replaces
products/children only and preserves the interpreted domain, order, measure,
selection and gaps. Finalized zero-product invocations remain recorded.
Failure propagates immediately; later structural interpretation does not
mean later vocabulary was collected, and no partial registry is emitted.

Tests compare this seam with an interleaved test-only oracle and exercise
scalar transitions, disjoint domains, empty and retained scopes, selected-slot
ancestors, zero products, preserved gaps, scratch isolation and interruption.
The public Walker remains unchanged. Non-leaf effect/declaration hooks,
definition ownership and conditional target wiring remain prerequisites for
public entry replacement; this checkpoint alone restores no catalog latency.

Independent static review passed. The first native bundle recorded 219 passed
and two test-oracle failures: its comparison attempted to force an escaped
scalar to a constant. The oracle now compares the unresolved state explicitly
and requires `private_scalar_address_escaped`; no production handling changed.
The corrected complete bundle passed 221 tests in 208.96 seconds without skips.
Local full tests passed 220 and skipped 485 due to unavailable native
dependencies. The original failed run remains retained separately.

### Public wiring prerequisites identified by source audit

The eventual population traversal needs scope-entry registration as well as
leaf vocabulary. Each scope invocation validates its own non-leaf expressions
once, using its saved entry context. This includes loop bounds, branch
conditions, lexical RHS values, thread extents and block-realize operands.
Validation records effects and definition uses; it must not repeat the
recursive interpreter's value binding or scalar-effect transitions.

Block allocation/view metadata and barrier declarations belong to scope
registration, not every descendant leaf. Launch metadata uses declared axis
extents, not the narrowed ranges of a conditional execution domain.
Original loop syntax supplies compiler-pipeline annotations; selected-slot
ancestors retain their selection identity rather than becoming temporal axes.
SourceLoop/ExecutionAxis naming conversion must have one definition.

Non-leaf hook eligibility cannot be inferred from participation measures
(which identify leaves), node kinds or gap strings. Recursive interpretation
must explicitly distinguish interpreted nodes, empty domains, retained syntax
and reached-but-unresolved boundaries before these hooks are enabled.
This is collection-state metadata, not another kernel admission policy.

Definition ownership must also be unified when definitions are first created.
Currently lexical binding, scalar assignment and Walker vocabulary use
different evaluation-scope identities. A shared scope contract must preserve
definition identity and parent links; population cannot reconstruct those
definitions afterward. These prerequisites need their own implementation
review before public cutover. Existing unsupported block/attribute semantics
are not automatically resolved by adding hooks.

## Scope population checkpoint

Plan independently approved. Add explicit recursive interpretation status:
`interpreted`, `empty`, `retained`, or `reached_unresolved`. Actual traversal
sets the status; retained syntax defaults to `retained`. This describes which
interpretation steps occurred, without changing evaluation or admission.
Localized gaps and deferred annotations do not erase an interpreted status.

Population accepts an optional scope context-manager hook. It is invoked once
at each interpreted actual non-leaf syntax boundary, including a standalone
binding without children. Synthetic missing-else identities are excluded.
Selectors use their original loop boundary once, without recreating that loop.
Hooks receive isolated entry contexts and ancestor snapshots.

Scope entry may register declarations and finalized zero-product effect
events. Every new event must have its fresh index, matching source and a
finalized empty product set; retain its invocation domain. Scope exit restores
only vocabulary lexical state: it may neither add events/work nor suppress a
child failure. Leaves require interpreted status, a measure and a nonempty
domain. The original structure and scalar-state algorithms remain unchanged.

Tests cover lifecycle order, entry scalar snapshots, standalone bindings,
selector and synthetic-identity eligibility, localized gaps, empty/retained
subtrees, declaration extents versus partition ranges, zero-product events,
failure cleanup and invalid hooks. This is not the public Walker cutover.
The actual effect/declaration adapter and unified definition ownership remain
subsequent reviewed work.

The next ownership checkpoint must address three connected facts found by
source audit, rather than only sharing a scope helper:

- A standalone binding is currently bound during its visit and again when its
  containing sequence continues. Preserve the first actual definition witness
  and propagate it to siblings instead of creating a second definition.
- Expanding a RHS before constructing its witness can lose references to
  original parent definitions. Validation of the resolved value and capture of
  raw-RHS provenance must remain distinct, for lexical and scalar definitions.
- Store the successful variable/witness pair as a lightweight binding output.
  Later vocabulary may install that same pair in a scratch context; it must
  not rebuild the definition. Body-local bindings must not escape their scope.

Unified scope creation must preserve loop/selector, participant/selection and
guard context on both definition and use. These changes are not part of the
scope-population implementation and require their own reviewed patch plan.

Scope-population code review passed. The native regression bundle passed
280 tests in 471.37 seconds without skips, covering scope/invocation
collection, recursive domains and scalar/selector state, ordinary and protocol
wiring, all four primary examples, progress retention and report schedules.
Local full tests passed 220 and skipped 500 without the native dependencies.
Public entry replacement and full-catalog coverage gains remain unclaimed.

## Unified definition ownership checkpoint

Plan independently approved. The recursive route uses one immutable
`scope_for(domain)` contract for definition creation and vocabulary use.
It captures original execution axes, effective ranges, selected-slot bindings
and predicates, not statement position or mutable scalar values. Variables
compare by original identity; expressions compare structurally; range-map
insertion order is irrelevant. Only literal true predicates are removed:
facts proved under a narrowed execution range must not erase real guards.

Selected-slot bindings are retained in EffectiveDomain even after their loop
axis is eliminated. Successful lexical bindings expose a lightweight
variable/actual-definition output on RecursiveNode. A standalone binding
passes its already computed lexical context to the next sibling once; scoped
bindings retain existing exit rules. No definition is reconstructed in
population: `binding_context` installs the recorded pair in an entry-context
fork and reports absence explicitly.

ExpressionContext accepts optional raw provenance when binding a validated,
expanded value. Parents are captured from that original RHS before the
destination is overwritten. Scalar assignment uses the same contract.
Default callers retain their current behavior. The old Walker's scope remains
temporary until public cutover and is not substituted for the new contract.

Validation covers creation count, alias parent identity, frozen scalar
versions, scoped shadowing, distinct invocation domains, selectors, scratch
installation without rebinding, and actual definition-domain consumers.
Existing guards and lane-range constraints are not weakened by this patch.

Independent code review identified diagnostic propagation lost when removing
the second standalone-binding evaluation. The continuation now carries both
the original child context and its localized gaps. Pointer and unresolved
binding tests cover the subsequent sibling. The reviewer approved the
corrected implementation.

The corrected native regression bundle passed 384 tests in 439.31 seconds,
without skips. It covers definition ownership, expression domains, source
scope/hydration/invocation metadata, recursive scalar/selector/recurrence
state, ordinary/queue/barrier wiring, the four primary examples, progress
retention and report schedules. Local full tests passed 220 and skipped 514
because the native dependencies are unavailable locally.

The initial focused run had one test-construction failure from using LetStmt
on the pinned TileLang version; the test now covers its actual Bind/SBlock
form and the existing body-scoped structure contract separately. An earlier
regression run was deliberately terminated with exit 143 after the code-review
correction superseded it; it is not counted as validation. The final r3 log
and exit code are retained in the remote integration checkout.

No public-entry replacement or new full-catalog coverage is claimed by this
checkpoint. The next reviewed step is recorded in
`recursive-vocabulary-adapter-plan.md`.

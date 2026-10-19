# Participant-Qualified Scope Transfers

Baseline: `c207ed5`. Status: plan and bounded implementation independently approved. This implements
checkpoint C of `middle-ir-participant-state-plan.md`, within milestone 2 of
`middle-ir-cutover-goal.md`. Addressed synchronization is the next reviewed
checkpoint, not an assumed consequence of thread partitioning.

## 1. Current seam and required outcome

`recursive.interpret` already preserves physical thread axes, exact branch boxes,
source occurrence order, slot bindings and scalar/temporal coordinates. The
transfer interpreter in `choices.py` currently rejects all physical axes.
`sequence.py` only admits synchronous logical-register operations. Consequently
role-local data flow and shared boundary requests are not yet available to the
barrier resolver. Do not remedy this by serializing role branches or treating a
shared read in a consumer as an external input.

This change provides participant-qualified local transfer summaries, shared
boundary requests, and a single registry of original work owners. It does not
invent cross-role completion edges or activate a second parser. Unsupported
operation semantics stay named gaps; explicit synchronization is retained for
the next checkpoint rather than silently treated as an ordinary data operation.

## 2. Domain partition, not per-thread execution

Use the existing `RecursiveNode` as the sole input. Inspect its already-resolved
domains to obtain physical axis identities and interval boundaries. Partition a
physical scope at those boundaries; do not enumerate thread IDs, temporal rounds,
CTA grids or logical elements. For the examples the partition is a handful of
role intervals, not 128/256/384 individual threads. Multidimensional thread scopes
use Cartesian boxes with independently identified physical axes.

Different opaque Vars with the same printed name do not identify the same axis.
The partition must exactly cover the declared physical scope, including inactive
participants. Unknown/non-rectangular predicates retain their existing local
gaps. Partitioning does not convert them into a guessed interval. Multiple
distinct physical launch scopes are retained as an explicit boundary in this
checkpoint rather than unioned into one launch.

For each participant box, reuse the existing recursive transfer visitor with a
fixed participant selection. Source nodes, expression interpretation and work
are not rebuilt. The selection is applied only after its axis is bound. Existing
branch partitioning then keeps the appropriate role fragments and identity arms;
existing loop closure handles temporal scopes. No second source-tree evaluator
or flattened operation list determines dependency order.

These are concurrent participant summaries, not alternative whole-kernel runs.
Traversal order of the boxes is irrelevant. Common statements may be referenced
by several participant summaries, but remain one original operation/work owner.
Dependency state scales with source partition boundaries, not launch thread count.

## 3. Central contracts

Add immutable contracts to `semantics/contracts.py`:

- `ParticipantBox`: original physical `ExecutionAxis` identities and effective
  half-open intervals. This is a state qualifier, not a workload multiplier.
- `OperationOwner`: stable local owner ID, original source/product index,
  original effective domain, original product and measure. Different source
  occurrences or different original effective domains remain distinct; repeated
  references created by participant state refinement reuse their owner.
- `ParticipantCell`: one box and its `ConditionalTransfer`; coherent/temporal
  case alternatives remain inside this cell. Shared entry requests remain open.
- `ParticipantTransfer`: the physical scope, disjoint cells, owner registry,
  original recursive root, deferred scope/effect records and interpretation
  gaps. Retain all interpreted shared access endpoints, including accesses that
  already acquired a cell-local data relation, not only remaining entry reads.
  Distinguish local extraction, temporal closure and synchronization completion
  through existing gap categories and documented completion properties; do not
  create three competing parsers or state machines.

Append optional owner/participant qualifiers to `AccessOccurrence`; loop/scoped
summary transformations must preserve them. Existing source/product keys remain
available but cannot by themselves identify two differently qualified work
owners. Do not change original Op work, access extent or source attribution when
creating a participant reference. The registry, not the number of state cells,
is the source of executable work for later projection.

Append an explicit `participant_semantics` to AccessFact, defaulting to
`unspecified` for existing clients. The vocabulary declares `collective_tile`
for a whole tile owned by its original participant group, or `thread_indexed`
when source indices describe one access per physical participant. Absence is not
permission to guess. Only the participant entry point consumes this field;
existing coherent-only access interpretation keeps its current contract.

For `thread_indexed`, add the bound physical axes to the existing region-image
calculation and normalize in the selected cell, using the same contiguous-image
rules as element coordinates. An unsupported/nonrectangular map stays a local
access gap. Do not infer register layout. For `collective_tile`, a cell equal to
the original owner group can reference its whole access. A strict subset retains
an owner reference and a `collective_participant_join_required` obligation; it
does not independently overwrite or cover the whole tile in its local frontier.
Common collective work remains one owner despite this deferred state join.

If branch normalization splits one collective source occurrence into multiple
original participant boxes at overlapping nonphysical coordinates, retain its
records but report `collective_owner_domain_union_not_interpreted`. Those records
are not independently countable full tiles. This checkpoint does not implement
a union-domain work contract. Exact thread-indexed partitions and disjoint
coherent/temporal instances remain distinct. Physical binding occurrences must
form one nested scope chain; sibling bindings (including different thread tags)
cannot be combined into a Cartesian launch or acquire cross-scope data edges.

The aggregate `thread_indexed` image is admitted only for common-address-space
shared/global storage. Private/local/register accesses must also retain each
thread's logical ownership coordinate; this checkpoint does not collapse that
coordinate into an address union. Record `private_participant_image_not_interpreted`
until that mapping is supported. Test private `L[tx % 2]` write followed by
`L[(tx + 1) % 2]` read: equal aggregate element sets must not invent a RAW edge.
This is logical thread ownership, not a physical register-layout model.

## 4. One transfer interpreter and existing region algebra

Extend `choices.py` with an explicit participant-selection context, propagated
through the same `_visit` and `_loop`. The default coherent-only public helper
keeps its contract. The participant entry point invokes the same implementation;
it must not create a second implementation of sequence, branch or loop transfer.

Physical binding wrappers introduce the selected range at their body and export
only parent-scope coherent coordinates in their case domain. Access endpoints
retain their participant qualifier. Plain supported wrappers reuse child scope
transfer; block allocation identity and `layout_map`/`barrier_init` records are
retained in the participant result. No unknown wrapper/gap is dropped. Deferred
metadata is not evidence of completed barrier interpretation. Scope-private
allocation state must not escape its declaring block; internal dependencies and
source records remain inspectable.

An unsatisfied read of a local allocation stays a local demand/diagnostic on
scope exit. Removing its externally visible frontier is not evidence that the
demand was satisfied. Likewise, equal-only scalar merges that have already lost
a participant-specific value retain their scalar/address gap; this stage does
not replay source syntax to reconstruct that value. If a real required example
needs participant-qualified scalar alternatives, extend the same recursive
scalar-state machinery in a separately reviewed change, not the barrier solver.

Inside one cell, synchronous known elementwise/reduction transactions reuse the
same region/frontier algebra for logical-register and shared-memory regions.
Shared memory uses allocation identity and element address, not a printed name.
The ordinary public path's admission is not broadly relaxed. Async copy/GEMM,
atomic/unknown effects and barriers require their separate operation/effect
contracts; they are not admitted as immediately completed ordinary operations.

Cell membership does not prove single-thread order or collective completion.
Shared RAW/WAR/WAW here are data relations, not a statement that software
synchronization has been closed. Even `S[tx]` followed by a different-thread
read in the same 32-thread cell must retain its addressed access records and
synchronization obligation. The subsequent barrier stage examines these records
whether or not a local data producer was found. No `ParticipantTransfer` with
such pending shared obligations may claim complete synchronization.

The current invariant-only loop closer can leave slot-varying shared loops
unclosed. Preserve the exact closure gap, original structured body, owner and
participant identities, temporal coordinates and selector binding. The barrier
stage consumes those facts, not an empty/failed summary masquerading as a closed
loop and not only a truncated list of remaining entry reads.

Entry reads are scope demands. Shared reads with no cell-local producer remain
open for addressed synchronization. There is no cross-cell writer search,
frontier overwrite or fabricated source-order edge. Register/local-fragment
frontiers are also cell-qualified and do not become shared merely because their
allocation Var is the same. At common operations, each cell can contribute a
dependency to the same owner; later projection deduplicates equivalent endpoint
relations without dropping distinct slot/reuse constraints.

## 5. Integration and validation

Implementation locations: the central contracts, a small participant-domain and
owner-registry module beside `participation.py`, and extensions to the existing
`choices.py`/`sequence.py` transfer seam. Do not modify cost binding, cache models,
runtime identity or report schemas in this checkpoint.

Required tests:

1. Actual physical AttrStmt and thread-bound For; two roles, leader thread,
   complement, repeated role fragments, and x/y boxes. No per-thread enumeration.
2. Same-participant RAW/WAR/WAW; no source-order edge between disjoint cells.
   Reversing independent role traversal preserves semantic relations.
3. Partial participant overlap refines only state; a common operation has one
   owner and unchanged work. Source callbacks are not reinvoked by transfer.
4. Shared consumer read before producer's source fragment remains an open shared
   demand; barriers are not fabricated. Different allocations and addresses stay
   distinct. Private/logical state never crosses participant boxes accidentally.
5. Temporal loop and coherent conditional cases within a selected participant
   retain existing closure and boundary semantics; no thread/temporal multiplier.
6. Unsupported wrappers/effects remain explicit, and known deferred metadata is
   visible. Local allocations do not leak boundary frontiers across their block.
7. Frozen four-example source inventory uses the new participant entry point to
   demonstrate actual participant partitions and original work ownership. It may
   still report synchronization/vocabulary gaps; this is not latency acceptance.
8. A supported real Program/analyze probe consumes the unique work owners and
   explicit local relations, checks unchanged total work/costs, and demonstrates
   that multiple participant references do not multiply a common tile operation.
9. All 449 existing tests plus the new cases pass in a clean candidate. Independent
   code review follows validation; commit before implementing barrier matching.

Include negative tests for same-cell cross-thread shared access without a sync,
common collective accesses narrowed into two cells, unknown participant mapping,
previously lost participant-specific scalar values, slot-varying temporal closure,
and unsatisfied scope-local reads. These must preserve the corresponding facts
and obligations rather than invent a completed relation or delete a demand.

The next checkpoint consumes these open shared demands and participant-local
effect streams in one declaration-scoped addressed barrier table. It must retain
initial tokens, slot/generation equations, async completion and physical reuse.
Only after this closure and production/report integration can the four exact
examples satisfy the goal's end-to-end and reasonable-result completion gate.

## 6. Validation and review

The clean R4 candidate passed **484 tests in 60.57 seconds**, with no skips,
on the pinned TileLang 0.1.12 / TileSight 75428c41 environment. This comprises
the previous 449 tests and 35 participant-transfer tests. Independent review
passed 111 focused tests in 27.56 seconds and checked 30 randomized interval-role
programs against a separate memory-state oracle for RAW/WAR/WAW relations.

Review found and the implementation corrected two counterexamples: disjoint
physical boxes of one collective source must not count as multiple whole tiles;
and sibling thread bindings with different tags must not become a Cartesian
launch. The retained union-domain gap and nested-binding rule are covered by
negative and positive tests. Independent final code review: **PASS** for this
checkpoint. Addressed barriers, slot-varying temporal closure and the four
end-to-end example latency/report requirements remain subsequent work.

# Unified Recursive Interpretation of Middle IR

Date: 2026-10-19. Status: architecture and revision-1 acceptance scope passed
independent review after revision; implementation remains pending.

Review resolved three issues: explicit ExecutionDomain transfer rules, ordered
cross-role scope closure, and fixed acceptance inputs with real target consumers
at every slice. This approval does not approve the existing R1a prototype, the
not-yet-specified R1b mappings, or arbitrary loop/WS algorithms. Each concrete
implementation slice still requires plan and code review.

This document refines the dependency rebuild roadmap. It specifies the shared
architecture before implementing sequence, loop, branch and synchronization
features separately. Type signatures below are proposed internal contracts,
not existing public APIs or claims of completed support. No production code is
changed by this document.

## 1. Objective and observed mismatch

Interpret tile operations and their execution relationships through one scoped
structural traversal. Preserve nesting, conditional execution and participant
identity until their effects have been resolved. Do not reconstruct structure
from flat operation lists, actor names or generated buffer names.

Current reusable components and required changes:

| Component | Current behavior | Required responsibility |
| --- | --- | --- |
| `structure.extract_structure` | Preserves statement occurrences, named children, original conditions and loops | Remain the only structural extraction from TIR |
| `ExpressionContext` | Substitutions, ranges, branch snapshots and private scalar values | Separate lexical assumptions from mutable private-state transfer; expose one effective-domain view |
| `_Walker._if` | Thread intervals can immediately set `ws=True`; unresolved ordinary conditions refuse | Preserve conditional structure; classify execution domains without deciding WS from syntax alone |
| `_tag_roles`, `_structure_tagged` | Collect role lists before full dependency interpretation | Become a projection of already interpreted participation/order, not a source of dependency truth |
| Region `normalize` prototype | Rebinds declared lane ranges and builds images from original extents | Consume the effective scoped domain; never reinterpret surrounding control |
| `_reroll`, `_offsets`, `_ssa` | Contain iteration/version decisions | Consume resolved mappings/bindings; retire independent decisions |

The new region prototype is not production-connected. Its narrowed-context
counterexample demonstrates an ownership defect: declaration ranges and effective
ranges have two authorities. Do not fix this by introducing another range-merging
algorithm inside region algebra.

## 2. Representations and ownership

```text
Middle TIR object
  -> existing StatementNode tree (lossless structural occurrences)
  -> structured semantic tree (tile operations, choices, execution domains)
       + recursive scope summaries and explicit relationships
  -> projection plan (role streams, periodic grouping, coordinate/product maps)
  -> existing TileSight Program / Pipeline / operation representation
  -> official analyze; model and joint reporting
```

These are three owned representations: source tree, semantic tree with analysis
results, and the official target. The projection plan is a mapping, not a fourth
semantic interpreter. Do not keep a parallel legacy resolver.

### 2.1 Source tree: retain the existing contract

```python
StatementNode(
    kind,                 # sequence, loop, branch, binding, attribute, ...
    source: SourceRef,    # occurrence path within the captured snapshot
    statement,            # opaque original TIR node
    attributes,           # opaque loop bounds, condition, declaration, etc.
    children,             # named: item:N, body, then, else, init
)
```

Do not use printed expressions as identities. The same TIR object appearing at
two positions has two occurrences. A loop variable is identified by its bound
object and defining scope, not its spelling. Preserve block initialization,
allocation/alias scopes and lexical bindings. Unknown nodes remain recorded.

Example source shape (illustrative, not a dump of a particular kernel):

```text
Sequence
  Declare shared S and barrier arrays
  Initialize barriers
  If tid < P
    For kp in [0, N): producer operations and synchronization
  If tid >= P
    For kc in [0, N): consumer operations and synchronization
  Common suffix
```

The outer Sequence is source order for each participating thread. It is NOT a
global completion chain between disjoint thread groups.

### 2.2 Semantic tree: minimal structured node family

Reuse `Op`, `AccessFact`, `EffectRecord`, `SourceRef` and buffer identities.
Extend the neutral structure centrally in `semantics/contracts.py`; the names
below describe required shapes and may be reconciled with existing type names.

```python
Sequence(children, scope, sources)
Scope(bindings, allocations, body, sources)
Loop(axis, trip_domain, body, schedule_annotations, sources)
Choice(condition, arms, classification, sources)
ExecutionDomain(participants, element_axes, body, sources)
Operation(op_id, op, accesses, effects, sources)

Arm(guard, body)  # absent else is an identity/no-op arm
LoopAxis(axis_id, variable, start, extent, step)
```

`Loop` represents temporal repetition. Logical element iteration and physical
thread binding belong to `ExecutionDomain`, not a serial time loop. Preserve
serial element order where it exists; do not flatten mixed serial/parallel
element nests into an unordered tile. An element nest is aggregated into a tile
operation only under the existing reviewed element-group rules and with a
source/product map. Otherwise preserve its structure and report the local gap.

`Choice.classification` is `uniform`, `participant`, `element`, or
`mixed/unresolved` at the current scope. It is not a user-facing actor name. A thread-dependent
predicate does not automatically create a WS role. The same semantic tree
supports reduction leaders, masked elementwise operations and WS producers.

### 2.3 Context and state are different

```python
ScopeContext(
    lexical_bindings,       # immutable snapshots; opaque expressions
    axes,                  # scoped CTA, temporal and element coordinates
    assumptions,           # path predicates; not just independent intervals
    participants,          # physical-thread set expression
    allocation_scope,
)

ExecutionState(
    private_values,         # values keyed by allocation and participant domain
    data_frontiers,         # region definitions + outstanding readers
    sync_frontiers,         # barrier/group states and deferred handoffs
)

InterpretResult(
    node,                  # structured semantic subtree
    transfer,              # guarded entry requirements / exit updates
    relations,             # symbolic source/target coordinates and events
    gaps,                  # scoped interpretation or target limitations
)
```

Reuse `ExpressionContext` as the expression engine behind a read-only effective
context view; do not introduce a second expression language. Lexical scope exit
removes local bindings but does not discard writes to enclosing allocations.
Private stores change `ExecutionState`, not an immutable lexical binding.
Expressions using mutable scalars are captured at their evaluation point.

The structural interpreter owns domain extension/refinement. Entering a loop
declares its range once. Entering a branch adds its predicate; an exact interval
refinement is optional, while the full predicate is mandatory. Region algebra,
work counting and synchronization all consume that same effective domain.
They must not fall back to the original loop extent as an effective extent.

For `i in [0,8)` under `2 <= i < 5`, the image of `S[i]` is `[2,5)`.
For `i+j < 8`, independent interval bounds do not establish a rectangular image.
Preserve an indexed guarded image rather than enlarging it. Empty execution is
explicit, including zero-dimensional scalar regions; rank zero is not emptiness.

### 2.4 Participant domains, not per-thread cost models

Represent a participant set by its launch/thread coordinate identity, enclosing
domain and predicate. Canonical forms may be intervals, finite interval unions,
or congruence/progression domains; retain the original predicate otherwise.
Intersection, complement and equality operate within the parent domain.

No per-thread register layout or per-thread cost simulation is introduced.
Cardinality is needed only where workload or arrival counts consume it. A tile
operation already counted over its logical elements is not multiplied again
by its participant count. Per-thread scalar work and collective tile work have
different existing operation contracts.

## 3. Recursive rules

Classification follows scoped value dependencies after substitution, not a
text search for `threadIdx`. First resolve a constant condition. Otherwise,
record whether it varies over temporal/CTA coordinates, physical participants,
logical element axes, or unresolved input values. A logical element predicate
is an element mask, not a CTA-wide branch and not a physical-thread role. No
register/lane layout is required to make this distinction. A buffer load is
not assumed uniform merely because its printed expression lacks a thread name;
its address and private/shared value provenance matter.

`Uniform` means uniform over the current participant/element domain for one
dynamic occurrence; it can still vary by CTA or loop iteration and need not be
numerically known. Preserve this scope in the classification. Mixed predicates
retain their joint domain when they cannot be factored exactly.

Conceptual signature:

```python
interpret(node, context, entry_state) -> InterpretResult
```

An implementation can use persistent snapshots/deltas rather than copy all
state at every node. A summary is evaluated/composed under its scoped inputs;
it is not an unbounded trace of past operations.

| Node | Context rule | State/result rule |
| --- | --- | --- |
| Sequence | Same enclosing context; lexical bindings extend only their scope | Feed each child transfer into the next for affected participants; record issue order, not unconditional completion |
| Scope | Enter allocation/binding scope | Export mutations to enclosing storage; local identities do not escape without an explicit alias |
| Temporal loop | Add a distinct symbolic axis | Interpret body symbolically; summarize first entry, recurrence and exit, including zero trips |
| Uniform choice | Add condition / complement | Both arms start at the same entry snapshot; merge guarded exits, including unchanged state for missing else |
| Participant choice | Restrict each arm to its thread subset | Keep private state and per-participant order separate; shared accesses become deferred handoff/reuse requirements |
| Element choice | Restrict logical element coordinates | Retain per-element conditional reads/writes and count only active elements; do not assign a physical role |
| Mixed choice | Retain both coordinate and participant predicates | Refine known factors; do not invent a fixed role or mutually exclusive CTA scenario |
| Execution domain | Bind the declared parallel/thread axes and restrict participants/element coordinates once | Interpret a symbolic family, not sequential lane visits into one shared state; retain serial element axes as ordered coordinates |
| Operation | Consume effective context | Read before write; emit accesses/work/effects; update only affected regions and participants |

For an element group `for i serial: A(i); B(i)`, occurrence order is
`(i, leaf_position)`: A(i) precedes B(i), which precedes A(i+1). It is not
all A instances followed by all B instances. For parallel `i`, leaf order
applies within the same participating element/thread; no inter-element order
is invented. Keep mixed domains as ordered serial coordinates and unordered
parallel coordinates, without enumerating either. If a reviewed tile-aggregation
rule has already replaced the group with one tile operation, interpret/count
that operation once; do not also interpret the source group as executable work.

Sequence composition is a semantic state/order operation. It does not emit
`previous.done -> next.start` for every pair. Synchronous data requirements,
explicit synchronization, and issue constraints select the appropriate event.

For shared storage, a write only supersedes an earlier definition on the region,
predicate and participation domain for which the ordering is established. A
lexically later write by another role is not automatically the current value.

### 3.1 Ordinary conditions

Resolve bound configuration/input scalars first. Retain symbolic CTA/loop
conditions as coherent partitions. If actual input contents determine work,
use the explicit-input interface; do not fabricate a probability or sum both
mutually exclusive branches. Interpret other supported portions even when the
numeric scenario remains unavailable; no claim of complete latency is made
without a consumable workload and structure.

Predicates are evaluated at their source point. Mutable values written in one
arm cannot alter the other arm's entry predicate. Participant-private scalar
merges retain participant qualification, not a single CTA-wide value.

### 3.2 Symbolic loops and nested exits

```python
ScopeTransfer(
    entry_demands,         # accesses requiring incoming definitions
    updates,               # region + predicate + participants + writer coordinate
    exit_definitions,      # parameterized by trip domain and requested region
    recurrences,           # symbolic source/target iteration relations
    sync_transitions,
)
```

For writer `S[i]` and reader `S[j-2]`, first derive `i=j-2`, then intersect
iteration domains and structural ordering. For ring slots, retain congruence
and generation; equal slots alone do not select a producer. Nested loops have
separate coordinates and compose summaries; do not flatten into one counter.
The last lexical write is not necessarily the final definition of every region.

The map classes and bounded symbolic algorithms remain those in roadmap section
5.2. This contract does not approve arbitrary fixed-point solving or numerical
expansion over CTA/iteration products.

## 4. WS and synchronization without flattening

### 4.1 Separate syntax, participants and projected roles

A `Choice` occurrence identifies syntax; an `ExecutionDomain` identifies who
executes; a projected role identifies a stable execution stream within a scope.
These are not interchangeable identities.

Separate `if tid < P` fragments can belong to the same stream when their domains
and enclosing execution scope agree. They retain original relative issue order
and intervening common operations. Do not merge only because their printed
conditions or operation kinds match. Producer/consumer are display labels, not
rules for detecting identity or inferring dependencies.

Nested or overlapping domains require domain-qualified order. A full-CTA
operation between role fragments belongs to every participating stream for
ordering purposes, but remains one source operation and is counted once. A
common suffix is not automatically a global join. Its data/sync semantics must
establish completion where required.

### 4.2 Two directions in one recursive contract

The example in section 2 becomes the following semantic structure. `Choice`
keeps source control; the domain wrapper on each arm supplies effective
participants and is not a second execution of that arm.

```text
Scope(CTA, allocations=S/full/empty)
  Sequence
    Operation(init_barriers)
    Choice(participant, tid < P)
      then: ExecutionDomain([0,P))
        Loop(kp, N)
          Sequence(wait_empty, copy, notify_full)
      else: identity
    Choice(participant, tid >= P)
      then: ExecutionDomain([P,T))
        Loop(kc, N)
          Sequence(wait_full, compute, notify_empty)
      else: identity
    Operation(common_suffix, participants=[0,T))
```

After interpreting it, an eligible periodic projection has stream references
and explicit relations, not a source-tree rewrite that serializes the streams:

```text
Periodic group G, canonical coordinate k
  stream R0 ([0,P)): references producer operation occurrences
  stream R1 ([P,T)): references consumer operation occurrences
  maps: kp -> k, kc -> k (only for the matched example)
  relations: copy.done(k) -> compute.start(k)
             compute.done(k) -> copy.start(k+2)
  boundary: initialization and common suffix retain resolved boundary relations
```

These role streams are projection views; operation records/work are not copied.
A consumer before a producer in tree traversal produces the same relationship
set. A different source iteration offset must be represented by its actual map,
not forced to `kp=kc`. Projection of the common suffix must respect its resolved
dependencies; the display above does not imply an unconditional global join.

Top-down interpretation supplies contexts and records operation accesses and
sync transitions. Bottom-up scope composition resolves transfers. Cross-role
resolution occurs at their nearest common execution scope after all participating
subtrees have summaries, not while visiting whichever role happens to be first.

This is a bounded local composition step of the same interpreter, not a second
TIR parser or a global all-writer solver. Deferred requests are indexed by
allocation/region or sync object/slot and scoped coordinates.

Scope closure has a fixed order:

1. Collect preserved region frontiers, outstanding reads and entry requirements
   from all participating subtrees. Only already-established within-domain order
   can replace a definition. Do not classify a read as external merely because
   its producer subtree has not been visited yet.
2. Resolve explicit synchronization transitions using object/slot, generation,
   contributions and covered asynchronous operations. Values needed by these
   transitions come from the scoped expression/private-value interpretation.
3. Use the resulting order to resolve overlapping data handoffs and slot reuse,
   then compose the scope's exit transfer. Data-region overlap must not invent
   the synchronization order used to justify that same handoff.

If a protocol parameter depends on an unresolved value whose producer would
itself require the pending handoff, retain a local gap: do not circularly assume
both relationships. Apply these rules equally to common operations and partially
overlapping participant domains, not just two disjoint WS roles. Delay final
external-entry classification until the enclosing scope has been closed.

```python
SyncKey(namespace, launch_scope, allocation_or_named_id, slot_expression)
SyncTransition(source, participants, loop_coordinates, guard,
               action, generation, contribution, covered_async_operations)
Handoff(storage_region, reader_coordinate, writer_requirement, sync_key)
```

Track initialization, expected/contributed arrivals, asynchronous completion,
waits, reusable slots and generation. Parity is only an encoding of generation,
not a globally unique generation identifier. Named barriers and memory-backed
barriers have separate namespaces. Keep multiple groups in the same array
distinct by their element addresses.

Do not infer completion from commit/arrival/fence alone. The call's existing
semantic contract determines what it contributes and which event it covers.
Wait-group counts can leave newer groups pending. A rendezvous can constrain
operations even without intersecting data accesses.

### 4.3 Worked symbolic pipeline

Illustrative two-slot protocol, not executable TileLang syntax:

```text
producer kp:
  wait(empty[kp % 2], generation_for_reuse(kp))
  async_copy A[kp] -> S[kp % 2]
  full[kp % 2] becomes ready on the covered copy completion

consumer kc:
  wait(full[kc % 2], generation_for_data(kc))
  compute using S[kc % 2]
  signal empty[kc % 2] after the required consumer completion
```

For the matched protocol, data handoff is copy(k) completion -> compute(k)
start; slot reuse is compute(k) completion -> copy(k+2) start. Initial empty
slots satisfy the first two producer acquisitions; no fictional negative-round
producer is emitted. Actual calls determine arrival/completion semantics.
Changing the traversal order of the two role subtrees must not change relations.

For this round, periodic WS composition remains limited to at most one temporal
loop per role and equal trip counts across looping roles. Source syntax may be
retained outside that projection boundary; do not silently flatten unsupported
multi-loop or unequal-count cases into a single periodic graph.

## 5. Simplification and transformation rules

| Transformation | Allowed action | Information that must survive |
| --- | --- | --- |
| Constant branch | Select reachable arm | Source record of inactive arm; no work/edges from it |
| Symbolic branch | Refine context and simplify expressions | Full condition, conditional exits and workload partition |
| Participant branch | Restrict execution domain | Domain-qualified issue order and per-domain private state |
| Empty domain | Remove executable work from projection | Explicit empty state transfer and source mapping |
| Sequence flattening | Flatten adjacent sequences only within equivalent scope/domain | No crossing bindings, conditionals, sync boundaries or lifetime changes |
| Tile aggregation / split | Reuse reviewed operation rules | Original evaluation multiplicity, read/write regions and source-to-product mapping |
| WS grouping | Construct stream views over the semantic tree | Common operations counted once, source order per participant, cross-role relations |
| Pipeline reroll | Fold peeled/drained occurrences only with an exact occurrence/iteration map | First/last operations, initialization, slots and synchronization generations |
| SSA naming | Rename operands from resolved version bindings | Physical slot WAR/WAW and all established relations |

Each transform records actual source/product identities and coordinate maps.
Operation-kind/shape similarity is not an exact reroll mapping. No transformation
can silently delete a synchronization event because it has no compute workload.
If a target transformation is unavailable, retain the source semantic result and
record that target limitation; do not guess an offset or call the retired solver.

## 6. Relation result and official target projection

```python
DependencyRelation(
    source_event, target_event,   # operation identity + start/done
    source_coordinates, target_coordinates,
    condition, participants, scope,
    kind,                        # RAW, WAR, WAW, issue, explicit synchronization
    origin_sources,
)

ProjectionPlan(
    operation_products, coordinate_maps, periodic_groups,
    operand_bindings, relation_routes, target_gaps,
)
```

The semantic relation is richer than a target integer distance. Projection
converts a supported periodic relation into the official Pipeline dependency
endpoints/distance. Prologue/epilogue and nested summaries are routed through
the actual supported target structures. Every relation has an explicit route
or a recorded target limitation; do not simply drop cross-scope edges.

The neutral `Program` is distinct from TileSight's official `Program`. Retain
one emitter and `analyze` entry for model/joint paths. Existing workload, cache
access metadata, slot declarations, resource settings and provenance remain
inputs; this refactor does not redefine their costs.

R0's public-Pipeline probes establish a candidate route, not blanket automatic
inference compatibility. Inspect effective target dependencies: adding explicit
edges must not leave an unwanted automatic distance-zero edge or lose buffer
capacity. Operand naming and explicit-edge selection are mechanical consumers
of the one semantic result, with real cache/workload regression checks.

## 7. Gaps and reporting

Unknown overlap is not disjoint; unknown participants are not all threads; an
uninterpreted condition is not both branches executing. Preserve local indexed
expressions/conditional alternatives and a gap with source, scope and affected
output. These are interpretation limits, not kernel-error verdicts or new
whole-kernel evidence gates. Independent work can still be reported. Complete
latency is only labeled complete when its required relations/work are projected.

For an operation whose operand effects are not interpreted, retain the original
operation, source and known parameters as an explicit vocabulary gap. The
preferred extension is to implement that operation's semantics, not to infer
read/write directions or introduce a general opaque side-effect recovery
engine. Known access semantics and missing cost semantics are distinct gaps.
An opaque operation is neither an identity transfer nor a kernel-error verdict.
Partial summary edges/frontiers are subfragment diagnostics, not a complete
scope version graph; they must travel with completeness and source records.
No later known write alone establishes completion of an unknown asynchronous
effect or makes the whole scope complete.

Expose the same path, source mapping and limitations in model/joint JSON, HTML,
CSV and Perfetto. Do not fabricate missing phase schedules. Diagnostic events
remain auxiliary rather than polluting the primary pipeline view.

## 8. Implementation order and retirement

This design inserts an architecture checkpoint before the old R2a cutover.
Earlier approval of the roadmap/R1a does not approve these new contracts.

1. Review this document, then implement the central structured-node/context
   contracts and one recursive skeleton. Preserve both ordinary and participant
   choices from the existing visitor; test composition without production cutover.
2. Adapt region normalization to consume the effective context. Cover narrowed,
   disjoint and zero-dimensional empty domains. Remove its local range binding.
3. Implement sequence, loop and branch transfers as reviewed incremental slices
   over the same contracts. Carry participant-qualified deferred requests from
   the beginning; do not postpone the WS data model until after cutover.
4. Implement synchronization-table composition and supported WS projection.
   Exercise GEMM/GQA role fragments, common operations and slot generations.
5. Connect official target emission, mechanical naming, workload/cache/runtime
   consumers and reports; independently review effective dependencies.
6. Cut over once replacement consumers cover the agreed acceptance set. Delete
   superseded production algorithms and their dead tests/contracts in that
   integration change; remove temporary migration code before final acceptance.

The versioned cutover set is fixed in
`middle-ir-recursive-acceptance-manifest.md` (revision 1). It includes the four
primary examples and enumerated semantic counterexamples; a later removal or
configuration change requires explicit review and preserves the prior result.
This does not promise complete TileOps coverage.

Each slice must test its new interpretation through the real emitter and
official `Program/analyze`, using a test-only assembly seam until cutover:

- sequence/domain slice: ordered serial and unordered parallel element examples,
  plus concrete tile operations with real work/timing;
- loop/choice slice: same-round and cross-round relations, selected coherent
  branch scenarios and scope exits;
- synchronization/WS slice: matched multi-generation protocol and the real
  GEMM/GQA paths;
- integration slice: all four examples, reused compatible runtime observations,
  and JSON/HTML/CSV/Perfetto products.

For source semantics outside the target boundary, inspect the retained semantic
result and explicit target limitation instead of pretending `analyze` succeeded.
The test seam is not a second resolver or public analysis mode. It uses the same
emitter and new interpreter that replace production at cutover, then is removed
or reduced to an ordinary fixture. Every slice records backend edges, workloads
and elapsed time; unit algebra tests alone cannot complete a slice.

Steps 3-5 can be delivered in reviewed vertical slices, but no partial slice
changes the sole production authority while required accepted cases depend on
unimplemented replacement semantics. The frozen baseline is external evidence,
not a product fallback or selectable second engine.

Retirement inventory includes old global candidate/shadow queries, duplicate
value/version engines, independent `_mark_carried`/SSA version decisions,
name/ring-offset barrier pairing, and role grouping as an ordering authority.
Reuse mechanical helpers only after removing their semantic decisions. Existing
capture, operation vocabulary and device facts are not rewritten unnecessarily.

## 9. Acceptance matrix

| Risk | Required test and expected observation |
| --- | --- |
| Context ownership | Loop -> narrowed branch -> access; correct image, no duplicate bind; parent domain restored |
| Nested structure | Branch-in-loop, loop-in-branch, sibling loops, zero/one trips; correct incoming and exit definitions |
| Conditional overwrite | Missing else and partial write preserve unaffected incoming regions |
| Participant semantics | Reduction leader, strided thread subset, interval-union else; not automatically WS |
| Mixed predicates | `tid < P and k < N-1`; loop guard is retained, not erased by role grouping |
| Fragmented roles | Repeated role predicates with an intervening common operation; stable per-domain order, no duplicate work |
| Cross-role order | Permute role traversal order; identical handoff/reuse edges and work |
| Barrier identity | Two arrays/groups, indexed slots, named IDs, >=3 generations/parity wrap; no accidental pairing |
| Async events | Issue/commit/arrival not treated as completion; nonzero wait-group leaves pending operations |
| Reroll attribution | Every retained/folded/split occurrence and endpoint has a coordinate/product map |
| Target semantics | Inspect actual Pipeline dependencies, slots, carries; no unintended automatic edge |
| End-to-end | GEMM/GQA/GELU/Sum model and reused-runtime joint paths, all report formats; document intended changes |
| Complexity | Symbolic large trip counts do not cause round expansion; fragmented states measured and coalesced only when equivalent |

Small explicit executions are test oracles only. Final acceptance is read-only:
compare workloads, relations, coverage, latency and elapsed analysis time; report
differences rather than silently changing expected values. No new GPU collection
is required solely for this design/refactor.

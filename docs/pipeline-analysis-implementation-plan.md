# Pipeline-local dependency analysis

## Current composition policy

The 2026-10-27 decision in [pipeline-composition-design.md](pipeline-composition-design.md)
supersedes earlier whole-loop boundary-transfer plans. P2 solves only Pipeline-local
relations. External regions remain serial Sequence/Loop composition; prologue and
epilogue are not inferred. Whole-loop boundary analysis remains `not_applicable`
inside P2. The revised [P3 plan](region-composition-plan.md) now owns recursive
boundary summaries and outer-chain relations, without reopening P2 inference.
Earlier statements below that omit all P3 boundary relations are superseded;
historical checkpoint records retain their then-current scope and test results.

The public P2 stop and fixed-catalog scan are now wired and validated. See
[pipeline-analysis-validation.md](pipeline-analysis-validation.md) for the
2026-10-27 scan: 273 cases accounted for, no P2 execution failures, and 13
analyzed Pipeline cases retaining diagnostics. This is not P3 or end-to-end
latency acceptance.

## Scope and baseline

The P1 baseline is `c5cae6c`. P2 replaces the pipeline-local part of the old
dependency pass. Its sole semantic input is `ExecutionStructure`; workload
results and the old dependency visitor are not inputs. The immutable source
facts referenced by that product remain available through it.

Analyze ordinary identified Pipeline scopes first. Do not fix external branch
projection, representative-CTA selection limitations, or WS normalization in
this milestone. Preserve those findings for P3 and the later WS milestone.
Multiple sequential Pipelines and P1 segments remain separate scopes. P2 never
inserts edges between them.

The previous scan produced 252 P1 reports from 273 catalog entries (192 without
diagnostics and 60 with diagnostics). It is not an end-to-end latency result.
Six generated-CUDA hash changes remain pending review; their status must not be
silently converted into an accepted baseline equivalence claim.

## Backend contract checked

The pinned TileSight revision is
`75428c41b7a1127497151a3db4316a1223d342cf`. Inspection of
`tilesight/modeling/program/contract.py` and `program/lowering.py` establishes:

| Public object | P2 responsibility |
| --- | --- |
| `Loop(loop_id, trip_count, body=Pipeline(...))` | Preserve the scope's axis/domain; P3 binds the enclosing Loop |
| `Actor(name, ops, sequence, order)` | Preserve issuers and partial issue constraints; never use inventory order as an implicit completion sequence |
| `Dependency(source, target, distance, lag_s)` | Output explicit source start/done and target start events, with integer relative distance |
| `Carry(state, source, target, distance, storage)` | Name actual recurring state; an arbitrary positive-distance edge is not automatically a logical Carry |
| `BufferSlots(buffer, acquire, release, capacity)` | Require identified lifetime endpoints; a modulo address alone does not establish a FIFO lifetime |

`Pipeline` contains operations rather than nested Loop bodies. P1 owns internal
serial expansion/approximation. Program emission and numerical analysis remain
later milestones. P2 does not construct `PeriodicDAG` directly.

## Output ownership and identities

Use `semantics/scheduling_plan/` for the implementation. Add modules only as
their stage is implemented:

- `pipeline_contracts.py`: immutable P2 products and local diagnostics.
- `pipeline_analysis.py`: scope ownership, orchestration and instance inventory.
- `pipeline_relations.py`: scope-local state traversal and event relations.
- `pipeline_reporting.py`: detached report projection, without interpretation.

Reuse expression queries, access descriptions and mathematical address helpers.
Do not call the old `analyze_dependencies` or `analyze_ordinary` orchestration.
Do not relocate unrelated code merely to eliminate an import of a pure helper.

`PipelineAnalysis` holds the exact P1 `input_identity`, per-scope plans, and
inherited versus new diagnostics. Each plan records its target scope/segment,
source loop, symbolic axis, effective domain, stages, operation instances,
actor references, relations, serial-composition policy, and per-component execution
status. No Pipeline is synthesized for a function without a Pipeline.

An endpoint is keyed by P1 `OperationInstance.instance_id`, not source name or
inventory position. It references `source_operation_id`, the original site,
issuer/context, inner iteration bindings, aggregation reference and cost weight.
These are semantic sites (including expression loads, scalar operations and
stores), not yet one-to-one backend Phase or Program-operation bindings. The
later projection must preserve attribution without double-counting work.
An instance's cost weight never scales an address, allocation, slot index,
synchronization count or iteration distance.

Each occurrence stays owned by exactly its P1 scope. Deferred and inactive
instances remain accounted for, but are not executable endpoints. An identified
scope containing a deferred subtree retains its usable siblings and local
diagnostic. A deferred nested scope does not leak into its enclosing plan.
Only an `identified` PipelineScope must have a corresponding `pipeline_loop`
target node. A deferred scope may exist only as a source-side scope record;
its absence from the target tree is valid. Deferred instances may be accounted
for under the containing scope, but never become executable endpoints there.
This includes genuinely nested Pipelined loops; ordinary serial loops inside a
Pipeline already use P1's full/cap16 expansion. Inactive source occurrences are
accounted for through P1 source mapping, even when no inactive instance exists.

## Traversal and event rules

1. Traverse the target P1 tree within a selected Pipeline. The Pipeline axis
   remains symbolic. Apply only exact P1 inner-instance bindings. Compressed
   representative indexes are not substituted as original coordinates.
2. Use expression producer/use relationships inside a statement. The sequence
   of loads and arithmetic sites in the inventory is not an issue schedule.
3. Compose sequential statements using thread participation and region state.
   Same/overlapping issuers establish applicable issue order, not universal
   completion order. Participant branches are not serialized by traversal.
4. Track reads, writes and partial updates by storage/view/region. Derive RAW,
   WAR and WAW where the direction is justified. Unknown overlap with a known
   direction may use the agreed conservative overlap policy, with provenance.
   Unknown direction is reported locally rather than invented.
5. Close one symbolic iteration against the next using relative coordinates.
   Cover constant shifts and modulo slots. Preserve the loop minimum and use
   ordinal distance, not the printed variable name. Resolve reaching state
   rather than connecting every historical write to every read.
6. Associate explicit ordinary sync with its actual participant domain and
   completion mechanism. A CTA barrier is not automatically completion of an
   async copy. Data readiness and issue order are distinct constraints.
7. Emit event relations only with explicit supported endpoints. Source `issue`
   maps to a start event; source data completion maps to done; target is start.
   Lag is zero unless the source semantics explicitly supply one. Deduplicate
   by endpoints, event kinds and distance while retaining all provenance.

Unknown operations/accesses remain in the inventory and diagnostic report.
They do not discard unrelated statements or become zero-cost complete semantics.
No global "all diagnostics must clear" admission gate is introduced.

## External region composition

P2 retains single-round frontiers only for internal recurrence closure. It does
not project those into whole-loop transfer summaries or cross-region event edges.
P3 preserves external source order and iteration scope using Sequence/Loop.
The eventual Pipeline Loop has `prologue=None` and `epilogue=None`; preparation
and cleanup operations remain in their original external positions. Report the
boundary dependency component as `not_applicable` with reason `serial_regions`.
P3 execution and Program emission remain separately `not_run` until implemented.

## Implementation checkpoints

### A. Instance inventory and report foundation

Implement immutable contracts, exact P1 scope/instance membership, original
source and issuer links, local deferrals, and detached JSON reporting. Event and
internal inference explicitly reports `not_run`; boundary analysis is `not_applicable`. Validate multiple sequential
scopes, segments, exact/cap16 expansion, deferred nested scopes, WS exclusion,
no-Pipeline inputs and report detachment. This checkpoint is a library-level
foundation, not a complete P2 acceptance run.

### B. Ordinary Pipeline relations

Implement same-round scalar/data/issue relations, relative-round constant and
modulo relations and ordinary synchronization under the
rules above. Review the detailed traversal/state implementation before coding
this checkpoint. Keep each solver's local findings separate from inherited
P1 diagnostics. Do not revive global candidate cross-products or opaque gates.

### C. Staged entry, validation and audit

Expose `--stop-after pipeline-analysis` through API, CLI, examples and catalog
tools, including both internal-loop modes. JSON, Markdown and HTML must contain
P1 identity, scope instances, relations, serial-composition policy, local and inherited
diagnostics, elapsed time and downstream-not-run status. All failure paths must
name their actual stage. Empty ordinary scope sets must say not applicable,
including a separate WS-deferred count where relevant.

Before full scanning: independent code review, native focused tests, all four
primary examples (and the existing extra GEMM variant), then one elementwise
catalog case. Compare default model results to the frozen P1 run because this
milestone must not silently switch the default latency path. Use a new remote
snapshot; do not modify the frozen P1 validation repository.

Run the fixed 273-entry catalog at the P2 stop. Retain entry/capture failures
separately, and separate ordinary-scope findings from deferred WS and external
P1 findings. Summarize the scan's problems for discussion without hotfixing
them. Commit only the reviewed checkpoint and its documented validation status.

## Review record

The independent `p2_plan_review` session approved the overall direction and
checkpoint A on 2026-10-26, with the deferred-scope ownership clarification above.
This approval does not cover checkpoint B's detailed relation/state algorithm.

The user subsequently clarified that P2 should directly consume P1's normalized
single-iteration sequence. It must not repeat Pipeline identification, serial
expansion, or source branch selection. Genuinely nested Pipelined records are
not a priority: inherit P1's deferral without expanding this milestone's scope.
Element/participant metadata and symbolic axis-dependent addresses remain
available as operation context; inventory order still does not imply completion.

Checkpoint A code review passed after two corrections: retain the selected
structure's specific issues/retained/missing sources in the report, and disable
implicit dataclass value equality for products owning native scope/context
objects. The first native run found one incorrect new-test expectation: P1
retains condition-evaluation sites in both segments in addition to the selected
stores. The test now checks source and instance identities for both categories.
No P1 implementation change was required.

The final focused native run passed **74 tests** (P2 inventory, P1 execution
structure, segments, multiplicities and representative CTA). Evidence is
`/data/home/ang.gao/development/p2-inventory-20261026-r1/native-tests-r2.log`,
using the `c5cae6c` baseline plus the reviewed checkpoint-A overlay. The frozen
P1 validation repository was not modified. This is library-level validation:
P2 relation/boundary inference, public staged entry, example reruns and the full
P2 catalog scan have not run yet. The default model path remains unchanged.

## B: forward state traversal and loop closure

### Agreed strategy

P2 consumes each ordinary P1 Pipeline's normalized single-iteration sequence.
For each operation, data, issue and explicit synchronization state are updated
independently. A data edge does not suppress an issue edge from a different
predecessor. The Pipeline coordinate stays symbolic. Fixed-address reuse is also
checked across rounds; recurrence is not restricted to self-updates or addresses
containing the loop coordinate.

Generated edges are an output only. No state update reads the dependency graph,
recursively traces edge provenance, or runs a graph fixed-point iteration.
An edge key consists of source instance, source event, target instance, target
event and ordinal distance. Reasons are accumulated as a finite set on that key.
Start/start and done/start are not merged into one relation. A zero-distance
self-edge is omitted; a positive-distance self-edge is a valid recurrence.

### Local state

| State | Meaning | Update |
| --- | --- | --- |
| Current writes by storage | Most recent definite writes for disjoint regions; possible alternatives where geometry/effects are uncertain | Read queries this state; a definite write subtracts only its covered region and installs the new writer |
| Outstanding reads by storage | Reads since the last covering write | A write emits WAR then subtracts its covered region; reads append their region |
| Entry requirements | Portions read before a covering in-round write, and first-write portions needed for reuse closure | Record during the same forward traversal; an uncertain write cannot erase an entry requirement |
| Issue frontier | Last issue events for the applicable participant subsets | Apply structural order to overlapping participants; preserve frontiers for untouched threads |
| Synchronization table | Mechanism, logical object/address, participant range, slot/generation and outstanding contributions | Register explicit events and match only the corresponding wait/completion requirement |

Regions use the shared storage/view/access facts. Intersections and subtraction
are performed in a common symbolic frame; affine terms may remain, so a constant
offset relative to `k` does not require evaluating `k`. Equal-period unit-slot
modulo accesses can be compared without enumerating iterations. Unknown overlap
with established direction produces a conservative relation, but never removes
old state. Unknown or conditional write coverage likewise does not kill state.
Different known storage identities are disjoint; unknown storage must stay in a
separate wildcard bucket consulted by every affected access, not disappear.
Region comparisons receive an explicit `equal_symbols` set. Matching symbol IDs
alone do not equate the source/target values: shared accesses `S[tx]` and
`S[tx+1]` can overlap between different threads. Only equal coordinates (such as
the same Pipeline round) may cancel; otherwise keep the result unknown or use
an already-projected full participant-domain footprint. Private storage identity
must include its thread owner before declaring different owners independent.

Process all reads of one operation before its writes. Workload weights are not
used. Keep scalar definition/use relations at expression sites, but establish
issue order from statement/issuer structure rather than the operation inventory.
Unordered sibling expressions are not serialized just to obtain a flat list.

### Cross-round closure

After the forward traversal, close the recorded entry demands against the exit
frontiers using relative addresses and ordinal distance:

- incoming reads against outgoing writes for RAW;
- first-write regions against outstanding reads for WAR;
- first-write regions against outgoing writes for WAW;
- the relevant last and first issue frontiers for cyclic issue order;
- explicitly matched synchronization slots/generations for blocking relations.

Use storage indexing before geometric matching. For a target region, resolve the
nearest applicable prior write by distance and in-round position; retain uncovered
pieces. Do not emit stale writers merely because they intersect at a larger
distance. An unresolved distance stays diagnostic rather than becoming distance
one. Unknown direction is not repaired by traversal order across participants.
Modulo reuse must preserve physical WAR/WAW even when logical values are renamed.

Keep frontiers as internal recurrence facts. Initialization remains an external
source operation; it is not invented by closure. P3 preserves the external
sequence and zero-trip behavior without a separate boundary dependency graph.
A missing sync match stays diagnostic, not a fabricated barrier or a reason to
erase unrelated relationships.

### Implementation and validation sequence within B

1. Implement the common same-round region/state kernel and event-key accumulator.
   It accepts already projected access facts with established traversal direction;
   it does not inspect source branches or invoke the old dependency engine.
   Boundary outputs at this substep are single-iteration frontiers only, not a
   claimed whole-loop summary. Validate partial overwrite, self-update, symbolic
   affine/modulo overlap, conservative unknown overlap, unknown storage, and edge
   deduplication. This substep does not set P2's internal relation status complete.
2. Bind that kernel to P1 operations and expression relationships. Implement issue
   frontiers and ordinary explicit synchronization, with separate event types.
3. Implement relative-round closure, then public P2
   report/entry wiring. Verify fixed-address reuse, shifts, ring periods, multiple
   prior writers, finite iteration domains and deferred diagnostics.

Use `access_regions/geometry.py` for pure region intersection/subtraction and
`pipeline_state.py` for the forward memory/event state. Reuse the existing
mathematical `Affine`, `Modulo`, `SymbolicRegion` and `Box` primitives, without
calling the old dependency orchestration. No second source-expression parser is
introduced. The later adapter owns native queries and exact P1 instance binding.

Acceptance examples must include A async-writes S, B touches unrelated T, C reads
S: retain A-done to C-start and B-start to C-start independently. Also include
A writes S[0:8], B writes S[0:4], C reads S[0:8]: retain B and A as sources of the
two disjoint pieces. The full scan remains a later checkpoint; summarize its
findings without opportunistic repairs.

### B.1 implementation evidence

Historical checkpoint record; follow the current composition policy for active scope.

The independent `p2_forward_design_review` session approved the design and code
on 2026-10-26. The implementation explicitly distinguishes must/may access and
requires equal-coordinate facts for symbolic cancellation. Wildcard storage
queries work in both directions and cannot kill known state.

The focused native suite passed **95 tests**: the previous 74 P1/P2 inventory
tests plus 21 same-round state tests. The log is
`/data/home/ang.gao/development/p2-inventory-20261026-r1/native-state-tests-r1.log`.
Independent review additionally compared 300 random traces of 30 operations
each, including multiple read/write regions per operation, against a scalar
per-element reference model; RAW/WAR/WAW edge sets agreed in every trace.

This checkpoint implements event-key deduplication and the forward memory
frontier only. Native access projection into that state, issuer/synchronization
state, cross-round closure and whole-loop boundary emission remain to be wired.
The P2 public report still identifies its inventory checkpoint and reports those
analyses as `not_run`. No latency path was switched and no full P2 scan is claimed.
An isolated unresolved access must retain its original diagnostic during native
projection even if it never participates in a pair comparison; empty state
`findings` alone do not establish complete access interpretation.

### B.2 native projection and single-round orchestration

`pipeline_projection.py` projects the existing access descriptions with the
position-aware query service, applies exact inner-instance bindings, and creates
`MemoryUse` facts. It does not re-extract operations or choose branches. Reuse
`project_accesses` and `normalize_access`, which are expression/geometry helpers;
do not call the old dependency visitor or its admission/ordering logic.

Keep the Pipeline coordinate and outer temporal coordinates symbolic and equated
within this scope. Physical thread/element coordinates are not equated for shared
accesses. A compressed inner representative is not a real coordinate: retain
the source expression and mark affected access geometry as unresolved instead
of substituting the representative index. This prevents an approximate work
weight from becoming a false exact overwrite. Access predicates and effect
selectors are evaluated from existing query results: known false effects are
inactive, unresolved effects are may-accesses. Unresolved description/query
fields are reported even if the access has no matching predecessor.

`pipeline_relations.py` traverses only the P1 target tree, stopping at scope
boundaries and deferred regions. Within each source statement, derive expression
producer-to-consumer links from expression paths, with the root value feeding
the store. Process complete expression subtrees; sibling operand evaluations do not acquire
issue edges merely from their inventory order. Scalar definition/use references
use the structure query index and exact instance context; outside-scope values
remain entry bindings, not cross-Pipeline edges. Ambiguous/missing binding facts
remain localized diagnostics.

Expression subtrees, rather than equal-depth levels, form fork/join units. A
shallow effectful operand cannot become a predecessor of a deeper sibling solely
because the latter needs more evaluation steps. Join complete operand subtrees
before evaluating their parent operation.

Statement issue order uses the issuer's physical participant range. Keep a
frontier per disjoint participant box: a new statement takes issue edges from
overlapping prior boxes and replaces only their covered parts. Multiple operand
entry sites receive predecessor-start to entry-start constraints; outgoing roots
form the new statement frontier. Conditional membership cannot kill a frontier.
Unknown participant ranges retain a local diagnostic, rather than inventing a
whole-CTA order. There is no implicit issue edge between sibling branches.

If P1 retains a participant/guarded group, process its arms from the same incoming
state and join the possible exits. Do not choose the source condition again and
do not create sibling-arm edges. Treat unqualified conditional effects as may
effects; preserve residual incoming state. Ordinary simplified sequences remain
the normal path. This does not implement WS role handoff.

For an explicit unconditional full-CTA `tvm_storage_sync(shared/shared.dyn)`,
retain a synchronization endpoint, add completion constraints for preceding
ordinary synchronous memory effects, and release subsequent statements from
that endpoint. Only known synchronous loads/stores/fill participate in this
completion rule. Generic copy, TMA/cp.async and asynchronous compute are not
completed by a CTA rendezvous by assumption. Other synchronization mechanisms
retain structured facts and a local pending diagnostic until their queue/object
matching is implemented. Do not infer a zero-latency completed sync from a call
name alone. Participant/conditional barriers require their own matching logic.

The plan/report now distinguish access projection, same-round analysis, explicit
sync interpretation and cross-round closure. Single-round edges/frontiers can
be displayed while cross-round analysis remains `not_run`; the aggregate
internal dependency status must not be reported complete. Whole-loop dependency
analysis is `not_applicable` under the serial composition policy.
Default model/runtime/joint paths remain unchanged until Program emission.

Validate native partial updates, array/scalar expression chains, independent
operand reads, exact versus cap16 instances, conditional destination reads,
separate data/issue predecessors, participant splits and explicit CTA rendezvous
versus async copy. Native tests use the remote TileLang environment. Review code
before adding this checkpoint to the staged catalog entry.

B.2 design review approved implementation with two explicit additions: private
memory projection includes the physical thread-owner domain as additional region
dimensions (unknown owner means unresolved geometry, never a definite kill);
unordered expression siblings with effects fork from the same memory state and
join their possible exits, just like retained alternative groups. They are not
fed sequentially into the state kernel. These rules also receive native tests.

### B.2 validation and review

Independent code review passed after correcting unordered effectful operands of
unequal expression depth, scalar constant/instance binding, direct store operand
consumption, and per-scope deferred-subtree coverage. The final native regression
passed **151 tests**. Evidence is stored under
`/data/home/ang.gao/development/p2-native-20261026-r1/`:
`final-native-tests.log`, `examples-check/summary.json`, and `ordinary-smoke.json`.

GEMM, the additional GEMM variant, GQA, GELU and Sum all produced complete default
model bundles. Their estimates and source coverage payloads equal the frozen P1
example results. These inputs have no identified ordinary Pipeline scope at this
checkpoint (WS deferrals remain in inherited P1 diagnostics); these checks prove
default-path stability, not ordinary P2 dependency completeness.

The real TileOps case `gemv-smallbatch-m1-n2048-k8192` exercised native projection
and same-round inference: one Pipeline, 67 endpoints and 120 event relations.
Its report retains 16 `coordinate_values_not_equated` findings. These are recorded
coverage gaps, not silently equated thread coordinates or an accepted complete
analysis. The smoke test asserts entry and nonempty relations, not correctness of
every inferred relation. No scan-driven fixes were made.

B.2 remains a library checkpoint: relative-round closure, whole-loop boundaries,
public staged entry, full catalog P2 scanning and Program emission are pending.

### B.3 relative-round closure: reviewed design

Implement a pure `pipeline_recurrence.py` over the B.2 single-round frontiers.
Reuse `relative_overlap` strictly as address geometry, not the old version or
edge-selection visitor. Match by storage first. The source is at ordinal `i`,
the target at `i+d`; retain the original symbolic axis identity and positive
integer `d`. An operation weight is never an address or distance multiplier.

For each incoming read (RAW) or first-write region (WAW), resolve the nearest
outgoing writer. Query positive distance families for the still-uncovered target
region, choose the smallest feasible distance, shift the source axis by `-d`
into the target round's coordinate frame, and intersect/subtract exact covered
pieces. At equal distance preserve all possible frontier alternatives. Subtract
only definite coverage; a may-write does not erase other possible producers.
Recompute geometric distances for remaining pieces instead of enumerating all
loop rounds. A farther writer must not be emitted for pieces already overwritten
by a nearer definite writer. No generated edge is traversed by this procedure.

Use a finite emitted-piece budget for exceptionally large fragmented relations;
report an incomplete remainder explicitly. Unknown relative geometry must not be
turned into distance one. May-write families with multiple feasible distances
must retain an unresolved family record unless a later definite covering source
bounds all relevant possibilities. An initial implementation may keep such a
family diagnostic rather than claiming complete closure.

WAR requires a separate first-future-write query: for each outstanding reader,
find the nearest first-write coverage in future rounds. Do not select just the
nearest reader for a writer: multiple prior reads can all constrain a write.
Preserve shared/private coordinate rules and positive-distance self edges.
Filter distances using known trip counts (zero/one round produce no cyclic edge).
Symbolic trip counts retain domain-qualified relations; they are not evidence
that a positive distance actually occurs in every invocation.

Close issue frontiers independently with start/start distance-one constraints
only for explicitly matched physical participant domains. Preserve conditional
participation diagnostics; do not equate a round-dependent participant domain
without a coordinate argument. Explicit async queues, counted barriers and WS
handoff stay separate and are not made complete by memory recurrence.

This checkpoint will first expose pure recurrence results (edges, unclosed
families and coverage status). Native orchestration follows its review/tests.
Single-round frontiers remain internal recurrence inputs; no whole-loop boundary
projection is required by serial region composition.

Tests: fixed-address RAW/WAR/WAW, constant shifts of one/two rounds, modulo-three
slot reuse, disjoint shifts, overlapping partial regions with nearer writer
replacement, multiple readers before a future write, unknown thread geometry,
conditional writers, finite trip counts and independent issue recurrence.
Validate against finite per-element forward traces for small supported cases;
compare non-transitive dependencies carefully because frontier closure may omit
relations already enforced by same-round/recurrence chains.

### B.3a pure memory recurrence checkpoint

Historical checkpoint record; follow the current composition policy for active scope.

Design and code review by `p2_forward_design_review` passed. The pure
`pipeline_recurrence.py` closes RAW/WAW from target regions to preceding writers
and WAR from readers to future first writes. It indexes storage, uses relative
geometry, subtracts only definite nearest coverage and requeries residual pieces.
It never traverses emitted edges. Multi-distance conditional families, unresolved
geometry and a finite fragmentation budget remain explicit local findings.
Budget exhaustion preserves both the current region and all pending fragments.

The result carries a source ordinal domain (`0 <= i < trip_count - distance`).
Its coverage status concerns this memory closure only. It does not alter the
single-round frontier, and in particular does not erase initialization required
by early rounds. Remaining regions are not yet a complete loop boundary summary.
Zero/one-trip inputs produce no cyclic memory edges.

Tests cover constant shifts, fixed storage, modulo slots, nearest partial-writer
replacement, multiple readers, unresolved coordinates, conditional families and
budget retention. One hundred deterministic finite traces are compared with a
per-element reference in both directions: all reference completion constraints
must be reachable in the emitted event graph and emitted edges must be justified
by reference paths. Nodes distinguish `start` from `done`; issue edges cannot
stand in for data completion. Independent review additionally checked 500 finite
traces with multiple storage objects, positive/negative slopes and partial writes.

The final remote regression passed **169 tests**; local pure state/recurrence
validation passed **42 tests**. Evidence:
`/data/home/ang.gao/development/p2-recurrence-20261026-r1/native-tests-final.log`.
The new module is not yet called by the native P2 orchestrator. Its implementation
therefore does not change the B.2 example/model results. Native recurrence binding,
issue/synchronization closure, scalar recurrence and whole-loop boundary emission
remain next steps; no full P2 catalog scan or final P2 completion is claimed.

### B.3b native closure binding and ordinary cyclic ordering

Add `pipeline_closure.py` as the native adapter. Resolve the axis identity from
P1's existing query index by native variable identity, never by printed name.
Read effective minimum/extent from the selected segment when present, otherwise
from the original loop header. Preserve symbolic domain expressions; only a
known integer extent clips relative distances. An unavailable axis/domain is a
local diagnostic and does not erase the single-round result. Keep the single-
round product immutable and store closure as a separate `PipelinePlan` field.

Bind the reviewed memory recurrence kernel to that axis and domain, preserving
local findings, symbolic-domain qualification and early-round initialization
requirements. The kernel does not claim to close scalar state, async queues or
counted barriers. Report those components separately; aggregate P2 remains
partial until the required internal semantics have been addressed. External
region composition does not resolve missing internal semantics.

Close issue order from the last to first physical-participant frontiers using
start/start distance one. Match identical physical frames and intersect boxes;
only definite invariant domains establish this cyclic edge. Unknown/conditional
participation remains a local finding. Zero/one-trip scopes have no cyclic edge.
Never match endpoints from two P1 scopes, even when their source text is shared.

For ordinary unconditional full-CTA `tvm_storage_sync`, retain three additional
facts during the same forward traversal: first interpreted rendezvous, last
interpreted rendezvous, and statement-entry events preceding the first one.
The final ordinary-memory frontier already records synchronous memory operations
after the last rendezvous. Across the boundary, connect that tail's completion
to the first rendezvous in the next round, the last rendezvous's completion to
next-round prefix entries, and last-to-first rendezvous completion at distance
one. This is a rendezvous protocol, not completion of an async operation. Other
sync calls keep their existing pending records. No barrier is invented in a
scope without an interpreted rendezvous. The added facts must fork/join with
state if traversal does, and conditional/participant rendezvous remain pending.

Expose `same_round`, `cross_round.memory`, `cross_round.issue`, and
`cross_round.synchronization` results independently in the detached report. A
single-round frontier continues to be labelled single-round; whole-loop dependency
analysis is `not_applicable` under serial region composition. Deduplicate aggregate event relations by the existing
event key with finite provenance, without graph reachability. No Program/default
latency path changes in this checkpoint.

Validation covers native fixed/shifted/modulo accesses, nonzero loop minima,
segment-local extents, zero/one/symbolic trips, separate sequential Pipelines,
physical participant overlap/disjointness, cyclic CTA rendezvous versus async
copy, pending scalar/queue semantics, report detachment and retention of original
P1/same-round products. Use a fresh remote snapshot, native regressions, and a
real ordinary Pipeline probe; preserve prior example stability evidence unless
new changes touch the default model path.

B.3b design review required explicit source attribution for participant invariance
and state-local rendezvous tracking. Both are implemented. Original nonliteral
`ScopedExpr.query_ref` values are resolved through the recorded query log back to
their original request before requerying; they are not operand use IDs. Tests
include an invariant nonliteral thread extent and a k-dependent alias even when
a caller supplies a constant box and definite flag.

P1's derived representative-CTA predicates have no original source query. These
are checked solely with the explicit P1 CTA coordinate bindings and an independent
analyzer, restricted to integer/Boolean coordinate expressions. Runtime reads,
unknown calls, unbound coordinates and the Pipeline coordinate cannot use this
route. TileLang's deferred equality object is converted to its native EQ before
checking. The report preserves the bindings alongside participant query results.
A blockIdx-based selected-CTA example verifies actual issue and rendezvous closure.

### B.3b validation checkpoint

Historical checkpoint record; follow the current composition policy for active scope.

Independent code review passed after the two query-binding corrections above.
The final native regression passed **184 tests**; the focused closure/native
suite passed **89 tests**. Evidence is stored under
`/data/home/ang.gao/development/p2-closure-20261026-r1/`, including
`native-tests-final.log` and `ordinary-smoke.json`.

The real TileOps case `gemv-smallbatch-m1-n2048-k8192` reached the new cross-round
report with one scope, 67 endpoints and an effective trip count of 8. Its 120
same-round relations were retained; closure added 3 memory event edges and one
issue-order edge, producing 124 aggregate relations. The memory component retains
33 `retained_coordinates_not_equated` findings. Issue closure completed for this
case; no explicit rendezvous was present. These are diagnostic smoke results,
not full dependency or latency acceptance. No scan-driven repair was performed.

No default Program/model path was changed. The previously verified five example
bundles remain evidence for default-path stability at B.2, not evidence that this
new P2 path is an end-to-end backend replacement. Whole-loop boundary projection,
remaining async/scalar protocols, public P2 stage wiring and its catalog scan
remain outstanding.

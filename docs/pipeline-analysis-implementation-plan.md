# Pipeline-local dependency analysis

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
- `pipeline_boundaries.py`: input/output and open-completion summaries.
- `pipeline_reporting.py`: detached report projection, without interpretation.

Reuse expression queries, access descriptions and mathematical address helpers.
Do not call the old `analyze_dependencies` or `analyze_ordinary` orchestration.
Do not relocate unrelated code merely to eliminate an import of a pure helper.

`PipelineAnalysis` holds the exact P1 `input_identity`, per-scope plans, and
inherited versus new diagnostics. Each plan records its target scope/segment,
source loop, symbolic axis, effective domain, stages, operation instances,
actor references, relations, boundary summary, and per-component execution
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

## Boundary summaries

The final summary distinguishes entry requirements, possible reads/writes,
outgoing updated regions, preserved entry regions, and open asynchronous
completion requirements. A partial write must not kill the rest of a buffer.
The summary names source endpoints and iteration selectors (entry, first,
last, symbolic), rather than only the first/last listed operations. For a
zero-trip loop, outgoing state preserves entry and no body access is required.
P3 composes summaries without reopening a Pipeline body.

Until boundary inference is implemented, report it as `not_run`; do not expose
an empty boundary as an identity transfer. The same rule applies to event and
cross-round inference. Inventory completion is not dependency completeness.

## Implementation checkpoints

### A. Instance inventory and report foundation

Implement immutable contracts, exact P1 scope/instance membership, original
source and issuer links, local deferrals, and detached JSON reporting. Event and
boundary inference explicitly report `not_run`. Validate multiple sequential
scopes, segments, exact/cap16 expansion, deferred nested scopes, WS exclusion,
no-Pipeline inputs and report detachment. This checkpoint is a library-level
foundation, not a complete P2 acceptance run.

### B. Ordinary relations and boundaries

Implement same-round scalar/data/issue relations, relative-round constant and
modulo relations, ordinary synchronization and boundary transfer under the
rules above. Review the detailed traversal/state implementation before coding
this checkpoint. Keep each solver's local findings separate from inherited
P1 diagnostics. Do not revive global candidate cross-products or opaque gates.

### C. Staged entry, validation and audit

Expose `--stop-after pipeline-analysis` through API, CLI, examples and catalog
tools, including both internal-loop modes. JSON, Markdown and HTML must contain
P1 identity, scope instances, relations, boundary state, local and inherited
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

### Cross-round closure and boundary product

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

Keep entry requirements and outgoing/preserved regions as symbolic boundary
facts for P3. Loop initialization comes from outside and is not invented by the
closure. Zero-trip loops preserve entry. A missing sync match is an open state
record, not a fabricated barrier or a reason to erase unrelated relationships.

### Implementation and validation sequence within B

1. Implement the common same-round region/state kernel and event-key accumulator.
   It accepts already projected access facts with established traversal direction;
   it does not inspect source branches or invoke the old dependency engine.
   Boundary outputs at this substep are single-iteration frontiers only, not a
   claimed whole-loop summary. Validate partial overwrite, self-update, symbolic
   affine/modulo overlap, conservative unknown overlap, unknown storage, and edge
   deduplication. This substep does not set P2's relation/boundary status complete.
2. Bind that kernel to P1 operations and expression relationships. Implement issue
   frontiers and ordinary explicit synchronization, with separate event types.
3. Implement relative-round closure and whole-loop summaries, then public P2
   report/entry wiring. Verify fixed-address reuse, shifts, ring periods, multiple
   prior writers, first/last iteration selectors and deferred diagnostics.

Use `pipeline_regions.py` for pure region intersection/subtraction and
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

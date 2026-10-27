# P3 recursive boundary composition

## Separate-solver amendment

The latest [separate dependency solvers plan](pipeline-dependency-solvers-design.md)
replaces the shared-kernel proposal. P2 prioritizes explicit Pipelined regions
and additionally analyzes innermost temporal Serial loops outside them. P3
recursively composes analyzed loops and uses its own solver for new loop-free
segments. P2/P3 reuse products and pure utilities, not dependency inference.
Earlier candidate-coverage statements below are superseded by that plan; the
boundary/async principles remain. No shared-solver extraction will be implemented.

Status: revised design independently reviewed; boundary and completion-state
corrections incorporated. Protocol-specific transfer rules require the probes
below before implementation. This revision replaces the earlier
composition-only approval: P3 now summarizes child boundaries and analyzes
relations along the enclosing execution chain. It does not reopen P2 scheduling.

## Baseline and scope

The frozen `p2-treatment-20261027-r3` scan and artifact/delta audits passed:
273 catalog cases; 29 applicable ordinary-Pipeline cases / 34 scopes, including
26 completed with assumptions and 3 without reported diagnostics. The remaining
outcomes are 36 deferred WS, 187 without applicable Pipeline, 15 capture failures
and 6 build failures. This is P2 acceptance, not backend latency acceptance.

P3 processes the program tree recursively. A P2 Pipeline is an atomic child at
this level. Ordinary loops retain serial repetition; P3 does not search for
cross-iteration overlap or choose new Pipeline scopes. All items on a chain can
participate in dependencies, including nonadjacent items. Traversal order alone
does not order parallel alternatives or unordered expression operands.

## Inputs and ownership

```text
structure -> branch selection -> workload product ------------------|
                            -> P1 -> P2 -> P3 boundaries/relations --|-> binding -> Program -> analyze
```

P3 analysis accepts `PipelineAnalysis`, including its exact P1 execution product
and already extracted operation/access/issuer facts. It does not call upstream
parsers, P2 closure, the old dependency visitor or the old recursive Program
builder. Workload joins later; it is not an input to dependency inference.

The runner supplies capture/launch metadata and workload to emission, using the
same capture/selection identity. Workload currently needs an explicit provenance
bundle for this join. Reports are detached views, never semantic input strings.
Missing producer fields remain attributed to their owner stage.

## Recursive algorithm

1. Create leaf summaries from existing operation effects, issuer domains and
   explicit synchronization descriptions. Preserve expression groups and their
   evaluation facts; an inventory tuple is not an execution schedule.
2. Recursively summarize a child structure before processing it as an item in
   its parent's chain. Preserve local operations on non-leaf nodes and their
   owning evaluation site; do not drop loop-header or binding occurrences.
3. At each ordered sequence, walk forward with current writes, outstanding reads,
   issuer frontiers and pending asynchronous effects. Resolve current-item
   requirements against this state, emit relations, then update the state.
4. Export the resulting boundary summary to the parent. Relations retain their
   source items and event identities for attribution; no fixed-point walk over
   the dependency graph is needed.

For example, `A writes S; B computes unrelated values; C reads S` retains the
A-to-C completion requirement. Connecting only adjacent launch events is wrong.
RAW, WAR and WAW have separate reasons. Issue order remains independent of data
completion; an edge to another producer cannot erase a required issuer edge.
Index state by storage/view and issuer identity to avoid a default all-pairs
candidate matrix. Deduplicate by source/event, target/event and scope.

## Boundary contract

Proposed immutable products:

| Product | Contents |
| --- | --- |
| `RegionPlan` | Kind, ordered/parallel children, local instance groups, loop domain or P2 scope reference, source identity and disposition |
| `BoundarySummary` | Incoming reads, first overwrite requirements, externally visible writes, outstanding reads, issuer entry/exit facts, synchronization effects and pending asynchronous effects |
| `BoundaryEffect` | Storage/view identity, region, read/write mode, participants, originating instance/event, condition, precision and source references |
| `RegionRelation` | Source/target item and event, launch/completion reason, precise/assumed status and evidence |
| `CompositionResult` | Input identity, tree, summaries, relations, treatments and unresolved local requirements |

Entry/exit means an interface, not simply the first and last operation. Retain
unmodified portions of earlier writes after a partial overwrite, plus reads
needed for later WAR. A whole-node start/complete projection is separate from
source events: coarse completion may impose stronger ordering than required.
Effects distinguish `may_read`, `may_write` and `must_overwrite`. Only an
established overwrite under the modeled path may remove covered prior state;
a possible write or a bounding region is not a full overwrite.

### P2 Pipeline child

Retain a reference to the P2 scope. Build its external effect summary from the
produced access/event facts and effective iteration domain. This is a reduction
of existing facts, not a second internal dependence analysis. Current P2 does
not already export a public whole-loop boundary summary; do not relabel its
single-round frontier as that product.

Cover effects across the whole finite loop domain. Preserve symbolic regions or
an explicit conservative envelope when an exact union/final visible region is
not available. Do not substitute one representative iteration for all effects.
The minimal representation is an original effect plus its loop domain. It need
not enumerate iterations or solve an exact union. Use directly established must
coverage for state truncation and otherwise retain a may envelope.
P2 internal relations and distances remain unchanged. Internal reads satisfied
inside the scope need not become external inputs when the product establishes
that fact; otherwise retain a possible external requirement with its assumption.
Never subtract the union of writes from the union of reads to infer inputs:
`read S[k]; write S[k]` has an incoming read on every iteration despite equal
unions. A distance-d recurrence also leaves initialization requirements in the
first d iterations. Keep these possible inputs rather than rebuilding P2 closure.

### Ordinary loop and other structures

Ordinary loops use the same recursive body summarizer with their count/domain.
Zero trips have no executed effects; one trip uses the body summary. For multiple
trips, project effects over the loop domain and preserve visible/outstanding
state. Do not infer a final writer by taking an arbitrary representative round.
Unknown counts and regions remain symbolic or conservative as appropriate.
P3 does not expand outer loops or compute a periodic II.
The zero-trip rule applies to body execution, not header evaluations or local
once-only effects. When an unresolved count may be zero, exported body effects
carry `count > 0`; they cannot unconditionally kill prior state.

Element domains belong to operation work/access metadata, not temporal loops.
Selected branches retain P1 decisions. Resolved participant groups retain their
parallel domains; do not connect siblings based on visitation order. Unresolved
alternatives can export a union of possible effects, with the union recorded as
an assumption, without claiming both paths execute or assigning both full cost.
WS remains explicitly deferred. No-Pipeline kernels remain applicable to P3.

## Initial conservative policy

Use a P3-local policy operating on boundary relation questions. Share immutable
record formats and pure geometry utilities where useful; do not call P2 parsers
or copy its relative-round closure policy.

| Situation | Initial treatment |
| --- | --- |
| Direction established, address overlap unknown | Assume overlap and preserve the required data relation |
| Known effects, uncertain region union or final write | Keep possible region effects; avoid dropping prior state outside an established overwrite |
| Retained unresolved alternatives | Union their possible boundary effects, preserve conditions/provenance |
| Ordered items, issuer overlap uncertain | Record assumed possible issue order; this does not prove completion |
| Direction absent between parallel items | Record the local unresolved relation; do not invent direction |
| Unknown operation read/write semantics | Preserve the operation and missing-effects finding; do not invent a complete interface |
| Unknown async protocol or completion coverage | Preserve pending effects and the specific missing protocol fact |

Every treatment records its subject, purpose, rule, original reasons and resulting
relations. Adopted assumptions do not count as blocking diagnostics. Pending
requirements and original source findings remain separate. The first frozen
catalog scan will determine whether additional policy rules are needed; do not
preemptively rebuild every possible fallback or introduce a global admission gate.

## Asynchronous effects: explicit investigation boundary

See the [submission/wait pattern inventory](p3-async-pattern-inventory.md) for
mechanisms, structural patterns, source anchors and the native probe checklist.

Serial source control does not by itself wait for asynchronous execution. A
commit submits a group; the matching wait/completion protocol is a distinct
operation. The CUDA asynchronous-copy guide documents this distinction:
https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html

Before implementing completion transfer, inspect the pinned TileLang call
semantics and existing products for ordinary copy, cp.async commit/wait and
barrier-associated transfers. Record issuer/queue or barrier identity, submitted
effects, wait coverage and release event. Do not treat every barrier as draining
every copy mechanism. The current P2 same-round path interprets only a restricted
ordinary CTA storage synchronization; other protocols can remain pending. A zero
pending count in the applicable catalog cases is not general protocol coverage.

Boundary summaries retain effects issued but not established complete. An
ordinary loop backedge or exit is not an implicit source wait. If effects remain
pending between iterations or leave a child region, report that fact and preserve
their ownership. This phase does not solve a new cross-iteration async pipeline.
Pending effects also retain their loop domain; N submissions cannot be collapsed
into one supposedly completed operation.
An inferred data completion edge is a required ordering, not evidence that a
completion protocol executed. It cannot clear pending asynchronous state; neither
can backend Sequence serialization. Only an interpreted matching completion
operation can discharge the corresponding pending source effects.
Any bounded serial approximation must be recorded separately from source-derived
completion, and must not fabricate barrier arrivals or shared visibility.

Use small native probes before accepting protocol-specific transfer rules:
async issue followed by a matching wait, wait after a serial loop, partial-group
wait, and an ordinary CTA barrier without a matching async completion operation.
Scan the catalog to identify which such patterns actually occur. Unsupported
protocol details remain local findings for discussion after the scan.

## Backend projection and later binding

The pinned backend uses serial `Sequence` and ordinary `Loop`; only a Pipeline
loop is periodically scheduled. Preserve P3 launch/complete relations in its
report. Serial projection can strengthen launch ordering to node completion;
report `serialized_by_region_model` rather than claiming native launch overlap.
If a requirement has no valid projection, retain the specific emission gap.
Do not create a new Pipeline or silently drop requirements to force emission.

Setup/cleanup stay external Sequence children. Pipeline-loop prologue and
epilogue are None. No name-based recognition or dependency-reachability movement.

Later emission joins each source work fact to P1 instances, applies each domain
and weight once, and binds semantic endpoints to official operations/events.
Work scaling never enlarges buffer allocation, addresses, slots or barrier
counts. Nonuniform metrics use per-operation domain averages, not a kernel-wide
average. The current Builder emitter uses buffer shapes: verify the official
cost-binding API before promising arbitrary workload/weight support. Verify
operation splits, inferred dependencies and remaining expression-cost choices
in that checkpoint. P2 currently has no lag field; use verified backend defaults.

## Files and public entry

```text
semantics/scheduling_plan/composition/
    contracts.py   # tree, boundary effects, relations and result
    compose.py     # recursive child summaries and forward sequence composition
    boundaries.py  # leaf/P2/ordinary-loop effect summaries
    policy.py      # P3-local conservative decisions
    reporting.py   # detached stage report
    __init__.py    # compose_regions and region_composition_report
```

Add binding/emission modules only at the later backend checkpoint. Keep one
active P3 parser. Reuse upstream products, not their inference implementations.

`compose_regions(pipeline_analysis) -> CompositionResult` is exposed through
`stop_after=region-composition` in API, CLI and catalog workers. Produce JSON,
Markdown/HTML, CSV and ledger summaries. Show the tree, per-node boundary,
chain relations, async outstanding state, treatments and local gaps. Mark work
binding, Program emission and backend latency as not_run until actually executed.

## Checkpoints and acceptance

1. Independently review this revised plan, including async investigation scope.
2. Implement recursive summaries, forward relation processing, initial policy and
   reports. Review code before native validation. Tests cover nonadjacent RAW,
   WAR/WAW, partial overwrite, nested ordinary loops, whole-domain Pipeline
   effects, zero/one trips, local non-leaf operations, issuer domains, parallel
   alternatives, assumptions, explicit WS deferral and pending async state.
3. Run four primary examples as stage-report checks, then an elementwise smoke
   and the frozen catalog. Existing default-route regression remains separate;
   WS-deferred examples do not claim new end-to-end success. Audit the new reports
   and summarize failures/assumptions. Do not hotfix after scanning. Discuss
   conservative-policy and protocol gaps before another change round, then commit
   the reviewed checkpoint as appropriate.
4. Separately review and implement cost/event binding and Program projection;
   then connect analyze and model/joint reports. Validate work, event semantics,
   timelines and latency. The complete four-example milestone still requires WS
   integration. Occupancy refinement and TopK optimization remain outside scope.

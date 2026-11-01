# WS persistent task templates

Status: candidate, finite task-domain, task-query and exact task-view checkpoints
implemented and reviewed. P2 task-view wiring, exact mbarrier continuity,
named startup credits, CTA synchronization and causal read-mask handling are
validated for both fixed Persistent GQA fixtures and Shared Expert. Per-operation
workload averaging and downstream timing projection remain outstanding.

## Exact task view before workload approximation

The next checkpoint has passed independent design review. P1 recursively
reduces finite task-envelope axes into each role's source-ordered sequence of
prefix, integer inner loop and drain. It retains setup/finalization once,
and preserves the original nesting ownership: an operation at the outer task
level executes once per outer task, not once per leaf sub-task. The inner
pipeline is never expanded by this reduction.

The result is an exact protocol view with unique operation/loop instance IDs,
original source-work identities, exact task-coordinate bindings, rebound
conditions/operand guards/protocol scalars, and unchanged barrier storage and
declarations. It is distinct from the later averaged performance template.
Every task remains in one scope. P2 must accumulate source-local integer ranks
across tasks and retain that normalized scope in its output. It must not invoke
an independent barrier solver for each task or reset generations at a boundary.

Implementation checkpoints:

1. Export the normalized P1 view and its instance map. Re-query indexed
   conditions under the same prepared task-domain facts as protocol operands;
   retain inner coordinates, actor domains and source guards. Preserve unknown
   conditions as concrete local issues. Keep the original scope/report as the
   source record until this view passes focused inspection and code review.
2. Have P2 consume the normalized scope, including later-bound incoming inputs,
   and verify integer generation closure for both persistent GQA fixtures.
   Nested-axis restrictions remain for structures not normalized by P1.
3. Build the separate per-source-operation execution and workload ledger. Its
   weights affect timing projection only; no arrival, transaction, threshold or
   generation count is scaled. Select a representative task only if it covers
   every operation with nonzero represented work, or retain additional template
   components. Validate totals and report load nonuniformity explicitly.

Required checks include ownership at every task level, operation/loop reference
closure, no remaining nested P2 axes, unchanged ordinary examples, and exact
cross-task counter/phase continuity. Generating a report does not establish
barrier closure or timing readiness.

## Scope and ownership

This replaces the proposal to make full historical counter expansion a
prerequisite for persistent recognition. It applies only within a recognized
WS scope. Ordinary structure, branch selection and dependency policies remain
unchanged. Workload analysis precedes P1; P1 preserves source work identities
and computes execution multiplicities, not arithmetic costs or byte counts.

P1 identifies repeated task envelopes around barrier-connected role loops.
P2 consumes the resulting P1 contract and solves integer protocol occurrences.
Later projection consumes both protocol results and separate workload weights.

## Recognition and staged implementation

1. Inspect the captured structure and addressed cross-role handoff associations.
   Find outer temporal task loops enclosing the inner cooperative loops. A
   task-level contribution/wait may lie before or after the inner loop. Retain
   that order, including each role's prefix and drain. A loop name, equal trip
   count, or the presence of nesting alone is not a persistent classification.
2. Produce an explicit candidate contract before rewriting any structure.
   Record role-local task and inner-loop identities, common handoff component,
   enclosing task coordinates, source-order prefix/body/suffix regions and
   task-validity conditions. Distinguish a fully associated candidate from an
   incomplete one. Candidate recognition alone does not remove diagnostics.
3. Resolve finite task domains using the selected CTA context and existing
   supplied inputs. Do not execute tensor computation. Record CTA selection,
   valid task coordinates and inner trip counts. Any unresolved domain remains
   a specific preparation gap, rather than silently choosing zero or one.
4. Normalize a representative, legal task template. Preserve integer inner
   rounds, source coordinates, actor-local issue order, startup and drain.
   An additional task selector (the causal pair's two sub-tasks) belongs to the
   task envelope, not a second P2 periodic axis. Retain its task correspondence.
5. Bind per-source-operation multiplicities to the representative template.
   Prefix and suffix work are counted once per applicable task; inner work is
   counted over its actual active rounds. The mean is a rational number. Store
   represented count, representative count and scaling separately; report
   within-CTA nonuniformity and possible inter-CTA load imbalance.
6. Bind protocol entry state and task-to-task state transitions independently.
   Do not multiply arrivals, transactions, thresholds, phases or generation
   counts by workload weights. Counter offsets must come from P1's indexed
   definitions and finite task summary, never variable names. Do not reset a
   barrier at task boundaries. A template may be repeated only when its drain
   and next entry agree, including slot/phase renaming.

The first implementation checkpoint is the candidate contract and its report.
It must distinguish the two real GQA variants and leave ordinary/main examples
unchanged before any candidate is used to rewrite the solver input. Subsequent
checkpoints implement domain binding, template normalization and P2 consumption.

## Workload approximation

For invariant per-execution work, let a source operation have total execution
multiplicity `M` over `T` valid tasks,
and `R` executions in the representative task. Its representative per-execution
weight is `M / (T * R)`. Task repetition remains a separate `T` factor. An
operation with `R = 0` and `M > 0` cannot be omitted; another representative or
template component is required. Preserve each original operation and resource
class. This approximation preserves totals but does not claim an error bound
for latency or exact resource overlap.
If the operation's own dimensions vary, use the workload pass's expression
under each task context when calculating the mean. Averaging execution counts
alone is not sufficient in that case.

The noncausal fixture has fixed 64-round inner work. The causal fixture pairs
query blocks with different inner counts; a single mean trip count must not
become a fractional protocol loop. Its preparation, conditional inner work and
drain must remain separate in the multiplicity ledger.
In the fixed causal fixture, the two counts are `pair_idx + 1` and
`64 - pair_idx`: each pair advances K/V by 65 and Q by two. K/V parity therefore
changes between pairs; the protocol cannot restart from phase zero each time.

## Candidate review requirements

Independent review approved the non-mutating candidate checkpoint. Preserve
all role-local enclosing task axes, including loops absent from the final
handoff carrier list. Address-overlap associations remain candidate evidence,
not a proof of task correspondence. Regions retain condition paths and actor
ownership; an alternative branch is not a prefix or suffix merely because it
appears earlier in traversal. Recognition, domain readiness, state alignment
and solver readiness are separate states.

## Files and validation

New WS-specific modules belong under `scheduling_plan/ws/persistent/` with
contracts, recognition, preparation and reporting separated as they become
necessary. P2 changes belong under `ws_dependency`; P2 must not query source IR.
Do not copy the ordinary parser or introduce a second workload evaluator.

Required checks: three barrier-connected roles; exact source-loop ownership;
prefix/body/drain order; no false classification of ordinary WS or unrelated
nested loops; retained source work identity; no averaged protocol credit; no
invented reset at task boundaries; full versus averaged work totals.

Run focused tests, four primary example regression checks, Shared Expert and
both persistent GQA fixtures. Inspect P1/P2 semantic outputs and barrier state,
not merely successful report serialization. Independent design and code review
precede each checkpoint's acceptance. Full-repository scans are deferred until
the WS integration stage is ready.

## Candidate checkpoint results (2026-10-31)

Independent code review passed. Five candidate tests passed locally; the
native focused suite passed 51 tests and the four primary example baseline
checks passed. Both GQA persistent fixtures preserve three role inventories:
noncausal `w -> n_idx`, causal `w -> sub_idx -> n_idx`. The union of each role's
regions, setup and finalization equals its original operations without duplicates.
All prior P1 fields and the complete P2 reports are unchanged (unordered
`protected_variables` lists are canonicalized for comparison).

Shared Expert also has a legitimate candidate: its source is the persistent
grouped GEMM template and its outer `w` happens to execute once. This is not a
false positive and must not be excluded to simplify recognition. Its complete
P2 result is unchanged. Main GEMM/GQA have no persistent candidates.
Artifacts: `/data/home/ang.gao/development/ws-persistent-candidates-20261031-r1`.

## Finite task-domain checkpoint

Enumerate only finite outer task coordinates from candidate axes and already
prepared expression values; never expand inner operations or run tensor values.
Use the same representative CTA context as P1. Preserve all task levels and
source-variable identities, including single-trip outer loops.

Each task-domain entry records coordinates, task-path disposition and integer
inner-loop minimum/extent. Participant selection remains distinct from task
validity. An unresolved execution guard, negative/unknown bound or exhausted
enumeration budget produces a local domain issue. Known-inactive paths need no
inner-bound evaluation. Do not publish a complete mean from a partial ledger.

Complete per-role ledgers provide task counts, total inner rounds and a rational
mean inner count, plus a nonuniformity flag. These are execution-domain facts,
not workload weights or barrier generation counts. No solver tree, protocol
credit, prior diagnostic or backend readiness changes at this checkpoint.
The selected CTA's task counts do not imply all CTAs perform equal work.

### Finite domain validation (2026-10-31)

The final native snapshot is
`/data/home/ang.gao/development/ws-persistent-candidates-20261031-r3`.
Its focused suite passed 61 tests. All four primary example baseline checks
passed with unchanged statuses; GELU/Sum retain their complete timing outputs,
while main GEMM/GQA retain their previously pending downstream WS projection.
The three-case run and `persistent-candidate-audit.json` verify:

| Fixture | Active tasks per role | Inner rounds per role | Mean inner count |
| --- | ---: | ---: | ---: |
| Noncausal persistent GQA | 8 | 512 | 64 |
| Causal persistent GQA | 8 sub-tasks | 260 | 65/2 |
| Shared Expert dense down | 1 | 2 | 2 |

The causal task ledger retains `1,64,2,63,3,62,4,61`, rather than replacing the
protocol domain with a fractional loop. Three roles independently give the same
counts; that agreement is not treated as proof of barrier generation alignment.
The full previous P1 payload, excluding the new candidate field, and P2 outputs
remain unchanged. No P2 diagnostic was removed at these checkpoints.

Independent review caught a thread-predicate classification error before
acceptance: `flags[tx]` and unknown `f(tx)` must not be treated as pure thread
selection. The implementation now checks memory reads and the central pure
value-call vocabulary; both counterexamples pass native tests. Mixed task/thread
conditions, runtime predicates and budget exhaustion do not publish a partial
mean. Template normalization, per-operation weights and protocol entry-state
mapping are the remaining implementation checkpoints.

### Template-query probe

A read-only native probe bound the first legal task coordinates in the existing
WS resolver context without changing persisted P1/P2 outputs. Of the nine
previously unresolved protocol scalar queries in the noncausal fixture, six
became symbolic; the three V drain queries still reached the finite-state
expansion budget. In the causal fixture all nine still reported unresolved
loop bounds, despite the separate task ledger correctly resolving those bounds.

This experiment does not implement template normalization. It demonstrates
that binding an outer coordinate alone is insufficient: normalization must
provide a consistent task-local domain and entry/exit state contract to all
protocol queries. The implementation must not silently replace unresolved
drain state with zero, reset phases, or hide the remaining P2 diagnostics.

## Task-local protocol query contract

The next checkpoint consumes the completed P1 task-domain ledger during WS
protocol preparation. It does not change the ordinary resolver path or make
the stage name select semantics.

1. Supply immutable loop-domain facts keyed by WS scope, source loop identity
   and the exact outer task coordinates. Each fact includes the actual loop
   minimum and extent. Historical queries select the fact matching their
   overridden coordinates; a current-task bound must never leak into an earlier
   task with a different extent. No matching fact means the existing header
   query remains authoritative.
2. A task scenario binds its outer coordinates at query entry while leaving
   the inner pipeline axis symbolic. Retain use-site and memory definition
   identity. The query result records which domain facts it consumed.
3. For a finite same-cell conditional recurrence, compile the indexed state
   updates into an exact increment summary. Conditional joins must preserve
   the same cell's loop-body version on every arm. Lexically nested serial
   exits compose their entry, inner increments and drain in source order.
   Retain intermediate minima/maxima as well as the net increment, so a
   cancelling update cannot conceal overflow. Do not derive a formula by
   variable name, raise budgets or evaluate unrelated tensor operations.
   Constant overwrite and unrelated state retain their existing demand path.
4. Keep these additions scoped to WS persistent task queries. The prepared
   candidate records per-task query results; the original solver view remains
   intact until template normalization has supplied a single-axis event plan,
   operation weights and protocol state mapping together.

Required counterexamples include differing task extents, historical coordinate
selection, nonzero minima, same-named distinct variables, runtime branch values,
unrelated/aliased cells, and final constant overwrite. Native verification must
check all three roles' K/V/Q protocol expressions at task boundaries, including
the odd 65-round causal pair transition. A report existing is not acceptance.

### Query checkpoint findings and counter-summary refinement

The domain-input implementation passes 70 native tests. It resolves both
fixtures' first-task protocol queries, including the previously missing V drain
state. The last-task probe still reaches the existing query budget because
ordered historical evaluation reconstructs preceding inner iterations.

Replace the conditional-history warming proposal with an exact counter-step
summary for prepared persistent domains. Inspect the immutable definition graph
for an exact-cell constant add/subtract update or a conditional join whose
branches are only such updates or an unchanged value. Validate every branch.
Evaluate the finite control predicate over the known inner domain and record
each increment. Construct the body's symbolic prefix sum and the exit total
from that sequence. No tensor values are executed, no sample is extrapolated,
and protocol counts are not averaged. Constant overwrite, runtime-dependent
increment, alias or unsupported state remains on the existing demand path.

The summary must retain the original entry version and coordinate mapping,
handle nonzero minima and preserve integer overflow semantics. It is enabled
only for a matching prepared WS domain. Ordinary queries remain unchanged.

### Task-query reporting

Candidates carry a task-local protocol table in addition to their existing
solver view. Each row retains candidate/role/task-coordinate identity, original
operation and source-work references, execution predicates, integer inner
domain, rebound scalar/address facts and local failures. Only task-envelope
operations appear here; setup, finalization and incoming work are not copied
per task. Rebinding reuses the original protocol registry's request and storage
identities rather than identifying calls or barriers a second time.

`operands_prepared` means that this table's operands are available. It does
not mean that the predicates are unconditionally true, generations are closed,
or P2 has consumed a normalized template. Incomplete structural candidates and
partial domains retain a partial query status. Compact domain records expose
the source loop and historical coordinates behind each consumed fact ID;
query-index objects are never serialized.

### Task-query checkpoint validation (2026-10-31)

Native snapshot:
`/data/home/ang.gao/development/ws-persistent-candidates-20261031-r11`.
The focused native suite passed 78 tests. Independent review approved the
counter summaries and task-query adapter after adding predicated-read,
intermediate-overflow, exact symbolic-prefix and constant-division checks.

`python -m tools.validate_ws_persistent_queries --output-dir <directory>`
checks the original integer counters and wait phases at every valid task and
inner round, rather than only comparing parity at endpoints:

| Fixture | Role/task records | Phase queries | Counter queries | Numeric checks |
| --- | ---: | ---: | ---: | ---: |
| Noncausal persistent GQA | 24 | 88 | 88 | 6,176 |
| Causal persistent GQA | 24 | 88 | 88 | 3,152 |

Both passed. Shared Expert's three role/task records have prepared protocol
operands and the expected two-round inner domain. Its check does not claim the
GQA-specific phase oracle applies to Shared Expert. Query-domain references in
all three reports resolve to the accompanying compact fact tables.

The noncausal failure ultimately involved a resolved expression such as
`0 + Div(0, 4) < 256` remaining symbolic. A local, restricted integer-constant
fold now handles it before summary selection. It accepts no variable, memory
load or call, and requires every divisor to be nonzero. The ordinary resolver's
policy and query budgets remain unchanged.

Four primary example regression checks passed with unchanged statuses and
workload. GELU remains 126.7032036458077 microseconds and Sum remains
43.63539435386268 microseconds. Main GEMM/GQA remain pending downstream WS
projection, as at baseline. The original P1 scope fields also match the prior
snapshot after removing candidate metadata. Three incoming-binding fields are
excluded from this comparison because this audit captures the scope before
that later binding step; no full P2 equivalence claim is based on this check.

Artifacts are `query-validation/summary.json`, the three task-query reports,
`query-validation/input-regression.json`, and `examples/summary.json` under the
native snapshot. Template normalization, per-operation workload weights and
P2 consumption remain separate, unfinished checkpoints. No protocol credit has
been averaged and no barrier state has been reset at a task boundary.

## Exact task-view checkpoint (2026-11-01)

Independent code review passed. The focused native preparation suite passed
82 tests. The normalization audit passed on both persistent GQA fixtures and
Shared Expert in snapshot
`/data/home/ang.gao/development/ws-persistent-candidates-20261101-n3`.

| Fixture | Prepared operation instances | Inner loops | Retired preparation findings |
| --- | ---: | ---: | ---: |
| Noncausal persistent GQA | 4,118 | 24 | 17 |
| Causal persistent GQA | 3,670 | 24 | 17 |
| Shared Expert | 189 | 3 | 0 |

These are source-instance inventories, including inactive alternatives, not
dynamic execution counts or workload totals. The audit checks each source
operation's replication against its strictly enclosing task axes; this prevents
duplicating an outer prefix for each nested sub-task. It also checks unique IDs,
retained loop headers, handoff and protocol references, active conditions and
operand guards, and unchanged barrier declarations and incoming inputs. No
nested role axis remains for P2 registration in these three fixtures.

Finalization runs after incoming binding so the normalized view uses the final
registry. Previously expanded serial coordinates are stored on prepared nodes
and survive condition queries. Noncandidate loops retain their domains. Partial
normalization keeps a local gap and must not replace the source solver input.

P2 selects a complete exact view once, solves all tasks together, and retains
the source-to-instance maps in its report. Independent review approved this
wiring; 32 native tests passed, including a three-round task followed by a
two-round task and a deliberately reset-phase counterexample. Real generation
counts and task-boundary relations still require inspection before accepting
P2 completion. Per-operation workload averaging and timing projection remain
separate checkpoints.

### P2 task-view validation and remaining boundaries

Snapshot `ws-persistent-candidates-20261101-n5` passed 47 native focused tests
and independent code review. The final task-bound predicates now refresh the
derived participant domain inside persistent P1 preparation. Previously the
operation's predicate was resolved while its cached membership still referred
to an unresolved source predicate. This prevented TMA and WGMMA event creation.
The refresh preserves source context reliability, thread ranges, else polarity,
unknown conditions and mixed thread/round conditions. Ordinary preparation is
unchanged.

`validate_ws_persistent_normalization --p2` checks the P1 contract and records
the complete P2 result. Audit exceptions are rethrown outside profiling; a
missing `closed_generations` remains null rather than silently aborting a
summary. A partial P2 result is reported as partial, not accepted by this tool.

`validate_ws_persistent_generations --report-dir <directory>` independently
checks each fixture's source task and iteration against the solved mbarrier
generation and phase. It also checks every free-barrier handoff from the last
generation of one task to the next task's first wait.

| Fixture | K/V generations per barrier | Q generations per barrier | Numeric checks | Cross-task free handoffs |
| --- | ---: | ---: | ---: | ---: |
| Noncausal persistent GQA | 512 | 8 | 7,216 | 14 |
| Causal persistent GQA | 260 | 8 | 3,688 | 14 |

All six mbarrier groups close and these checks pass. Shared Expert's complete
P2 result has six flips and 666 protocol/data relations, with no findings.
The four primary examples retain their previous statuses and model results;
main GEMM/GQA still await downstream WS projection, while GELU/Sum complete.

The GQA findings are not suppressed:

| Remaining boundary | Noncausal findings | Causal findings | Current interpretation |
| --- | ---: | ---: | --- |
| Incoming CTA-wide synchronization | 3 | 3 | One source CTA synchronization is partitioned into three thread events; the protocol normalizer explicitly lacks the CTA meeting contract. |
| Named barrier 1 | 1 | 1 | The first consumer has one initial arrival plus N recurring arrivals; the second has N. Current fixed-strand generation grouping leaves the final requested generation uncovered. Inspect startup-credit and wait mapping before changing the rule; this is not a kernel-validity conclusion. |
| Causal local-data conditions | 0 | 138 | Element-coordinate masks such as `n_idx * 128 + j <= i` remain symbolic. The local-data occurrence query cannot select these domains; effects propagate to consumers including GEMM. These are not missing TMA/WGMMA registrations. |

Counts above are diagnostic records, not case counts. The causal condition
records occur on 16 accumulator reads, 32 conditional expressions, 32 `exp2`
operations and 58 downstream GEMM occurrences. Preserve these findings pending
their semantic design review. No protocol threshold or credit has been averaged.
Per-operation workload averaging and timing projection are still outstanding.

## Follow-up implementation boundaries

1. Normalize full-CTA synchronization from the original operation's exact
   full-CTA domain. Event shards contribute their actual sizes to the same CTA
   rendezvous, with a threshold taken from that original domain. A partial or
   unknown domain cannot establish the full CTA size. Keep this identity distinct
   from an explicitly addressed named-barrier ID.
2. Add a local-data occurrence adapter. Attempt exact domains first. For known
   read-only value operations with lazy operand guards, an unresolved guard may
   be modeled as a possible read across the existing structural execution domain.
   Retain the condition and record the assumption; do not alter workload,
   barrier contributions, protocol occurrence queries, writes or thread domains.
3. Revisit named startup credits using the actual ordered protocol. The fixture
   primes barrier 1 from consumer A, then A executes sync-1 before arrive-2 and B
   executes sync-2 before arrive-1. A fixed contribution from every strand in
   every generation cannot represent a startup generation with two ordered
   contributions from A. Determine generations from the blocking protocol state;
   do not remove the initial arrival or shift a wait solely to equalize counts.

The PTX barrier contract signals an arrival for both arrive and sync; sync also
waits for the barrier to complete. The model must retain each instruction and
its execution order. See the [NVIDIA PTX barrier specification](https://docs.nvidia.com/cuda/archive/12.5.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar).
Protocol-state coverage is distinct from a claim about kernel validity.

### Ordered named-barrier membership

The reviewed startup extension retains the fixed-strand fast path and repairs
incomplete named components. Components connect barrier identities through
physical thread-cell source order. A bounded candidate trace contains only
named protocol instances; it does not expand tile computation. Arrive submits
credit without blocking. Sync submits at start and waits for its generation's
flip before completion.

An independent certificate validates the candidate: exact credits for each
closed generation, strictly insufficient credits in an unawaited tail, complete
instance accounting, an acyclic source-order/sync-release graph, and a preceding
flip ancestor for every later-generation contribution. The last check includes
tail credits. It prevents a contribution released through another named barrier
from racing into an earlier generation. Unknown effects, ambiguous membership,
incomplete awaited generations or exceeded budgets remain local findings.
Limits are 65,536 protocol instances and 32 MiB of flip-ancestry bit payload.

This proves membership conditional on execution. Existing external mbarrier,
WGMMA and copy constraints remain unchanged; it does not establish whole-program
liveness. Reports distinguish certified membership from the existing fixed-
strand grouping assumption. A general audit of the latter is an open question:
two strands issuing repeated nonblocking arrivals need not contribute exactly
once each per generation. The new certificate rejects this ambiguity, but the
unchanged fast path is not claimed to have that stronger guarantee.

The incoming P1 protocol adapter must retain synchronization arguments as well
as scalar protocol inputs. Otherwise a source `storage_sync("shared")` loses
its storage kind before P2. CTA requirements use a separate CTA identity even
when incomplete, so they cannot contaminate explicitly numbered barriers.

### Completed protocol checkpoint: 2026-11-01

Independent design and code review passed. Native snapshot
`ws-persistent-candidates-20261101-n11` passed all 270 WS tests. The focused
63-test subset and the three real preparation/P2 audits also passed.

| Fixture | P2 findings | Flip identities | Named barrier 1/2 generations | CTA rendezvous |
| --- | ---: | ---: | ---: | --- |
| Persistent GQA, noncausal | 0 | 11 | 512 each | 384 threads, three 128-thread cells |
| Persistent GQA, causal | 0 | 11 | 260 each | 384 threads, three 128-thread cells |
| Shared Expert | 0 | 6 | Not applicable | No new CTA meeting required |

The original 10,904 mbarrier numeric checks still pass, including 14 cross-task
free handoffs per GQA fixture. The independent named/CTA oracle adds 2,065 and
1,057 named-action checks respectively. It verifies source task/round formulas,
every closed generation's credit total, sync-start contribution and flip-to-sync
completion edges, and the final 128-credit unawaited tail. The tail has no
arrival-to-flip edge for an uncompleted generation. Named barriers 3 and 4 each
close eight output rendezvous. The causal mask policy retains assumption records
while eliminating the 138 local-data precision findings.

The final oracle in snapshot `n12` validates the `n11/p2-validation` artifacts.
An initial oracle assertion compared the entire serialized Series dictionary
and failed on its metadata `type` field; it was corrected to check the three
numeric fields before rerunning. No solver changes were required for this test
correction. Reproduce with:

```sh
python -m tools.validate_ws_persistent_normalization --p2 --output-dir reports/ws-persistent
python -m tools.validate_ws_persistent_generations --report-dir reports/ws-persistent
python -m tools.validate_ws_persistent_named --report-dir reports/ws-persistent
```

The four-example baseline comparison in `n12` also passes: GELU remains
126.7032036458077 microseconds and Sum 43.63539435386268 microseconds. Main GEMM
and GQA retain pending downstream WS projection status; this is not a claim of
four-example end-to-end timing completion. Next, implement the already specified
per-source-operation workload ledger/averaging and WS-to-Program projection.

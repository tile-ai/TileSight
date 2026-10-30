# WS P2: prepared role structure to event dependencies

Status: design reviewed and approved by the user. P1 protocol inputs and P2
event/role-order products are implemented and independently reviewed. Local data,
round closure and barrier generation solving remain subsequent P2 stages.
Baseline: `25a1eb0`, frozen examples in `ws-operand-20261029-r1/examples-r1`.

## Scope

Implement a separate P2 WS solver consuming P1 products. Preserve the ordinary
P2 implementation. Do not call the historical WS parser, reconstruct source IR,
or build a PeriodicDAG directly. P3 remains responsible for composition and the
Program/analyze handoff; workload remains responsible for numeric operation cost.

Initial acceptance is the main GEMM and GQA examples, not the two catalog
Persistent GQA variants. The remaining P1 cases retain their specific findings.
As of `9fe47d3`, WS-only shared-value publication, bounded loop queries and
same-thread upstream reads are implemented. Grouped Tight's remaining
binary-search/derived-row queries, persistent/nested WS limitations and FP8
call_extern semantics remain outside initial wiring acceptance, as recorded in
[WS preparation open questions](ws-operand-condition-plan.md).

## 1. Complete the P1 input contract before solving

Current `WSPreparedScope` contains the role-ordered tree, instance ownership,
original and effective loop headers, symbolic coordinates, physical participants,
operand guards, synchronization arguments and handoff association candidates.
The inventory tuple is not a program-order list. Associations are not edges.

Two facts need an explicit P1-owned handoff:

1. Barrier declarations: the structure-owned block `barrier_init` annotation is
   captured, but thresholds are not explicit fields of `WSPreparedScope`.
   Add immutable declaration records containing scope/storage identity, element
   count, per-element arrival threshold, initial phase convention, provenance
   and any unresolved fields. Match captured storage objects, not printed names.
   Named barriers use a separate identity space and their call count arguments.
2. Resolved protocol operands: current `sync_arguments` can still contain local
   aliases such as `phase`. Prepare use-site argument/annotation query results
   through the existing index, protecting primary loop coordinates and applying
   only actual bindings. Export query identity, expression, status and reasons.
   Cover barrier addresses, parity, count, wait depth and copy-barrier attachment.
   Do not introduce the deferred shared/array value resolver here.

Barrier operands are addresses/handles, not requests for the stored uint64
barrier value. Construct address keys from captured storage/view/index facts;
query only the address indices and scalar parity/count/wait-depth/annotation
expressions. Never send the complete `barrier[k]` BufferLoad to a memory-content
value query. Copy-barrier attachments use the same address contract.

P1 must also publish references to captured incoming initialization/prime events
and their ownership. Outside operations remain owned/charged outside; they are
not cloned into WS work. These facts are gathered from the existing contextual
structure product, never by P2 revisiting raw source or parsing report strings.
Any added field must appear in P1 JSON/HTML and preserve existing work/identities.

## 2. Proposed solver organization

Keep preparation in `scheduling_plan/ws/`. Add a dependency-only package:

```text
scheduling_plan/ws_dependency/
  contracts.py       # inputs/views, event endpoints, round maps, result
  analysis.py        # ordered orchestration, no source parser
  rounds.py          # role-local -> logical round and finite domains
  roles.py           # forward role issue, expression and local data relations
  protocols.py       # addressed barriers, named rendezvous, async queues
  generations.py     # contribution groups, generation/slot/wait matching
  reporting.py       # conversion evidence, assumptions and local findings
```

Use existing leaf access/region arithmetic, expression-site descriptions and
event-edge value types where their input contracts fit. Do not call ordinary
P2's whole-tree parser or reuse legacy WS projection. No topology-based
fixed-point or all-operation-pairs algorithm is required.

Entry point: `analyze_ws_scope(prepared_scope) -> WSDependencyPlan`.
The input is self-contained P1 data; P2 may interpret captured expressions but
must not issue new source value queries or inspect `original` TIR statements.

## 3. Conversion steps

### A. Register endpoints and role order

Every active prepared instance retains its source-work reference, actor/domain,
bindings, guards and expression operand paths. Preserve inactive and unresolved
instances as separate records. Give executable source endpoints `start` and
`done` events. A source operation is not yet a backend Phase; later binding must
retain its event projection if several primitive phases implement it.

Traverse the prepared tree in source order within each role. Expression child
paths, not inventory order, establish value-use order. Thread subdomains retain
their own issue frontiers. Disjoint roles receive no artificial sequential edge.
Expression paths establish child-to-parent value dependencies; they do not
order sibling operands. Side effects between unordered operands require their
own access/conflict treatment, not a fabricated left-to-right issue sequence.

Track the last relevant issuer events and current local access state. Emit
start-to-start issue constraints, done-to-start value/data constraints, and
explicit completion constraints. Async issue does not imply completion.
Use conservative potential reads only where the P1 operand policy permits;
retain guards and do not treat alternatives as two definite executions.
Unknown address overlap with established direction may use the existing
relation-specific conservative policy. Never invent cross-role order from
possibly overlapping shared addresses.

### B. Preserve logical rounds and boundaries

Maintain each role's original coordinate `k = minimum + local_ordinal` and its
finite domain. A wait's slot/parity expression and addressed protocol determine
which contribution generation it observes; loop ordinals alone do not.

The main GEMM has producer and consumer `ki=0..127`. The main GQA has producer
`k=0..63`, consumer startup for tile 0, recurrent consumers `k=1..63`, and final
PV work for tile 63. The zero-length tail loops stay inactive. Do not force 64
and 63 to match by truncation, padding work, or treating startup as an iteration
of the steady body.

Represent one-shot startup/drain endpoints and recurrent endpoint templates
separately, with explicit finite validity domains. P2 solves their connections
inside one WS scope. Role-local startup containing waits cannot be serialized
globally before all producer work. Ordinary code outside the scope keeps its
existing P3 ownership. No operation-name heuristic assigns startup/drain.

### C. Decode explicit protocol actions

Register protocol actions in role order, using captured semantic identities:

- mbarrier initialize, arrive, expect/complete transaction, parity wait;
- TMA copy completion attachment to the addressed barrier;
- WGMMA issue/commit boundaries and `wait_wgmma(n)` queue completion;
- named barrier arrival and blocking synchronization, including initial primes.

Use the pinned middle-IR intrinsic contract for implicit actions such as tile
TMA transaction accounting and tile WGMMA commit behavior. Document each rule
against the pinned implementation; do not guess from a call spelling. A tile
payload needed by a protocol is a transfer fact with units, not a second FLOP
or timing estimator. Reuse recorded region/payload facts where available.

WGMMA waits cover the ordered committed groups they actually retire. In GQA,
`wait_wgmma(1)` after QK then PV must not be replaced by wait-all: the older QK
can complete while the newer PV remains outstanding. Preserve completion-owner
IDs. Named arrival itself does not wait for an outstanding GEMM to finish.

A blocking named synchronization contributes its own participating arrivals as
well as waiting; an arrive-only call contributes without blocking its issuer.
Count both according to the captured intrinsic contract and actual participant
sets. For GQA, preserve the initial consumer-1 prime and the per-generation
128+128 rendezvous. Do not borrow mbarrier initialization/parity rules for
named barriers or charge a second contribution for the same call.

### D. Build the barrier table and flip endpoints

Key a barrier family by declaration/storage identity plus element address;
retain physical slot and generation separately. Equal parity is not sufficient
to equate generations. Maintain role-local protocol occurrence indices and
initial/prior state, not one global execution counter.

For each addressed generation collect arrival contributions from all participating
roles and attached asynchronous completion obligations. Arrival units and
transaction-byte units have independent accounts. A TMA completion is not an
extra software-thread arrival. Participant subgroup expansion must not count
the same contributing thread twice.
Contribution identity includes the static action/occurrence, logical iteration,
addressed generation and contributing thread. Only duplicate representations
of that same contribution are deduplicated. Different explicit arrive actions
executed by the same thread are distinct contributions. Event-edge deduplication
never changes arrival totals or transaction obligations.

Create a typed zero-cost flip endpoint only with its explicit contributors and
completion requirements. Contributions that arrive immediately depend on their
arrival event; attached copy completion depends on copy `done`. The flip is
released when all modeled arrival and transaction obligations are met. A matched
wait constrains the waiting role's following issue frontier, not every role.
Keep protocol contradictions/missing facts as local report findings; this tool
does not diagnose the source kernel as invalid or fabricate missing contributions.

### E. Derive recurrence distances

Solve address equality, generation progression and wait phase against the role
round maps. Express repeated edges as:

```text
source.event(k) -> target.start(k + d), d >= 0
```

The full edge identity is `(source, source_event, target, target_event, d)`.
Keep reason/provenance unions on duplicate identities. Initialization-satisfied
waits and finite startup/drain matches are boundary records, not fake negative
distance edges. Retain every contributor; deduplication never sums or removes
distinct arrival obligations.
The WS result wraps each edge with its validity domain and execution conditions.
Duplicate edge keys union their guarded domains while retaining the association
between each domain and its condition; do not widen them to unconditional edges.
The bare `EventEdge` record alone is insufficient to carry that metadata.

### F. Export dependencies and unresolved facts

`WSDependencyPlan` contains:

- stable WS/P1 identities and source endpoint inventory;
- round maps, recurrent domains and one-shot endpoint placement;
- typed zero-cost control endpoints, separate from workload rows;
- same-round and recurrence `EventEdge` records;
- finite boundary relations and initialization-satisfied waits;
- barrier declaration/generation accounts and async completion-owner mappings;
- consumed/inactive/unresolved dispositions, assumptions and diagnostics.

It is a WS sibling of `PipelinePlan`, not a call to the ordinary inference path.
Add explicit WS plans to `PipelineAnalysis`; do not drop boundary fields while
adapting its common event constraints. P3 may consume this product without
re-solving protocols. The existing bare `Loop(Pipeline)` representation is
insufficient by itself for GQA's finite startup/drain endpoints; their concrete
Program encoding is a separate, mandatory downstream design/validation item.
Do not advertise latency readiness merely because P2's report is complete.
No unconditional global prologue/epilogue concatenation or full-loop expansion
is approved by this plan.

## 4. Worked dependency contracts

### GEMM: three physical slots

For logical round `k`, slot is `k % 3` and phase is `(k // 3) % 2`.
Two TMA operations load A/B, followed by the explicit full-barrier arrival.
The full threshold is 128, read from the declaration, and copy completions are
separate obligations. Consumer WGMMA is followed by wait-all and empty arrival.

```text
copy_A.done(k) ─┐
copy_B.done(k) ─┼─> full_flip(k) -> consumer_GEMM.start(k)
full_arrival(k) ┘
consumer_GEMM.done(k) -> completed_wait(k) -> empty_arrival(k)
empty_arrival(k) -> empty_flip(k) -> producer_copy_A.start(k+3)
```

Producer issue order also reaches copy B; role-local accumulator recurrence
remains a data relation. Empty waits for the first three rounds use initial
barrier state, not nonexistent consumer rounds -3,-2,-1. The causal release
distance is three; neither parity recurrence nor FIFO list order changes it.

### GQA: two consumer contributions and shifted V use

The producer has threads 256..287 (32); consumers are 0..127 and 128..255.
Ready thresholds are 32, free thresholds 256, each from `barrier_init`.
Both 128-thread consumer contributions are needed for a free flip. There are
two physical K and V slots.

Using the source logical coordinate k (not zero-based consumer local ordinal):

| Relation | Logical target/source alignment | Distance |
| --- | --- | ---: |
| K copy completion -> QK consumer | producer k -> consumer k | 0 |
| V copy completion -> PV consumer | producer k -> consumer k+1 | 1 |
| Both consumers release K -> K slot reuse | consumer k -> producer k+2 | 2 |
| Both consumers release V -> V slot reuse | consumer k -> producer k+1 | 1 |

These are schematic aggregate relations through flips/waits, not permission to
skip explicit contributors or async waits. Tile-0 QK and final tile-63 PV use
boundary endpoints. The two named barriers that alternate consumers form an
additional issue/rendezvous protocol; they cannot be replaced by full/empty
barrier edges or by serializing the entire consumer roles.

## 5. Validation milestones

1. Review this design. Present the P1-to-dependency mapping to the user.
2. Complete the P1 protocol-input handoff and its report; independently review;
   verify four examples preserve work, ownership and existing latency results.
3. Implement/report role-local events and barrier-generation solving in stages;
   review before broad validation. Tests cover multiple arrays, slot wraparound,
   initial free waits, multiple consumers, WGMMA wait-depth, named primes,
   false/conditional events, duplicate references and missing protocol facts.
4. Validate GEMM/GQA finite startup/recurrent/drain coverage. Small test-only
   concrete traces may check symbolic edge distances and counters; production
   solving remains symbolic and does not unroll the kernel globally.
5. Scan all 273 cases through P2, retaining the existing entry failures and
   local unresolved cases. Distinguish not-run, completed, completed with
   assumptions and incomplete relation products. Investigate/report failures
   without unrelated hotfixes. Then design/review P3 and backend emission.

At each stage assert source-work conservation, unique operation ownership,
exact synthetic-zero-work accounting and unchanged ordinary P2 results. Complete
WS protocol coverage and backend latency/report acceptance are separate checks.

## Independent design review

The review confirmed the GEMM three-slot recurrence, GQA two-consumer release
and shifted V consumption, and separation of finite boundary products from
later Program encoding. Incorporated clarifications distinguish barrier handles
from memory values, retain validity-domain unions during edge deduplication,
identify arrival contributions by action as well as thread, and avoid imposing
operand-sibling order. No architecture blocker remains for presenting this plan.

## P1 protocol-input milestone (2026-10-29)

The preparation product now carries lexical barrier declarations, indexed scalar
protocol queries, addressed storage/view identities, and fence resource references.
Actual `barrier_init` annotations use storage variables as keys; matching uses
object identity, including when two allocations have the same printed name.
Barrier contents and accumulator resources are not scalar value queries. Phase
queries use the current path assumptions and retain primary loop coordinates.

Preceding protocol operations, including TMA attachments, retain their original
instance and workload ownership. A separate ordered incoming structure preserves
their placement around external loop boundaries. These boundaries are explicitly
pending external state, not one-time arrivals. Internal and incoming operand
findings both contribute to the protocol-input report status. JSON and HTML
snapshots include the declarations, operands, incoming structure and guards.

Native validation in `ws-protocol-20261029-r1`:

- 124 focused tests passed, covering use-site conditions, aliases, lexical storage
  identity, resource pointers, inactive operands and external completion owners.
- 111 downstream regression tests passed (overlap with the focused set exists).
- Four-example source workload and existing latency comparison passed against
  `ws-operand-20261029-r1/examples-r1`. GELU remains 126.7032036458077 us and Sum
  remains 43.63539435386268 us at the current one-CTA residency setting.
- GEMM and GQA still report pending WS dependency/backend work. This milestone
  does not assert barrier generation closure or a WS latency result.

Review findings were addressed before freezing: native annotation key shape,
fence pointer classification, path assumptions, inactive diagnostics, external
TMA attachments, incoming ordering and incoming diagnostic/guard reporting.

## P2 event and role-order milestone (2026-10-29)

`ws_dependency` now consumes `WSPreparedScope` directly. It registers each source
operation exactly once, including inactive and locally unresolved instances,
preserves role-specific round domains, and emits expression-child completion and
role-local launch constraints. No raw-IR traversal, expression-query invocation,
legacy WS parser or ordinary P2 tree parser is used by this stage.

Loop boundaries remain a separate product. Their selectors are `first_active`
and `last_active` over an endpoint's guarded finite domain, not unconditional
numeric loop bounds. Empty selected sets produce no occurrence. Concrete
selector binding remains pending; P3 must not treat these records as ready-made
ordinary loop edges. Unknown trip counts preserve the incoming bypass state.

Branch exits are combined as a set with thread-domain coverage. Replaying them
as sequential statements would incorrectly erase an alternative; the review's
two-branch loop-exit counterexample is now a regression test. Disjoint physical
thread groups receive no traversal-order edges. Expression siblings remain unordered.

`PipelineAnalysis.ws_plans` and the P2 JSON/HTML reports publish these products.
Ordinary statistics keep their established scope; separate WS fields report the
event inventory and role-order stage. `round_issue_closure`, `local_data` and
`barrier_generations` are explicitly `not_run`, and backend readiness is pending.
No zero diagnostics count is interpreted as completed WS dependency analysis.

Validation uses `ws-events-20261029-r1`: 132 focused tests passed, including
finite boundary preservation, expression sibling order, alternative exits,
zero/unknown trip bypasses, endpoint accounting and edge/domain deduplication.
Four-example snapshots include separate `P2.json` and `P2.html` artifacts.
The 111-test downstream batch also passed. Four-example source-work comparison
passed; GELU and Sum retain the latency values recorded above, while GEMM and
GQA remain pending until the remaining WS solver and backend stages are wired.

## Rejected whole-event prototype

**Experimental; semantic acceptance withheld.** The expanded WS audit found
a cross-thread transitivity defect in the single-frontier proposal below.
See [the issue-stage audit](ws-p2-issue-audit.md). Neither the initial design
review nor passing local tests establishes correctness of the composed graph.

Role ownership does not partition physical participation. A common operation
may execute on threads belonging to several roles. Issue analysis therefore
walks the prepared tree once, maintaining the current issue frontier by physical
thread domain. A common operation has one endpoint and one workload record;
overlap connects the relevant preceding and following frontiers. Unknown domains
retain the existing conservative interpretation rather than asserting an exact
intersection. Disjoint domains do not acquire launch-order edges.

Alternative branches still fork and join without ordering siblings. Each loop
retains its own round map and finite first/last-active boundary relations.
Common operations inside a role loop are recurrent; operations outside remain
one-time events. This change does not supply data dependencies, barrier flips,
cross-round closure, or backend readiness.

The independent design review approved these boundaries. Validation includes
public-to-role and role-to-public transitions, partial thread intersections,
alternative branches, zero-trip bypasses and single workload ownership. The
real GQA register-control operation on threads [256,384) must precede Q TMA
on [256,288), while imposing no order on the disjoint consumer domain.
After the four-example regression, audit every WS case in the pinned catalog
through this P2 stage, including operation accounting, source-order reachability,
physical participation, expression order and loop-boundary placement. Existing
unresolved P1 regions and unimplemented P2 stages must remain explicit; report
generation alone is not semantic acceptance.

The GQA counterexample is producer-last -> common `tx < 128` evaluation ->
consumer-start. The two issue edges intersect different subsets of the common
operation. A single start/done event conflates these subsets and can incorrectly
serialize disjoint roles. The independent reviewer withdrew semantic acceptance.
The replacement design must distinguish single source-work ownership from event
participation: an event projection must preserve the actual frontier subdomain,
including finite boundary guards. Merely attaching overlap metadata while
retaining one global timing variable is insufficient. The following event
partition contract supersedes this prototype.

## Independent thread events

The follow-up design replaces the unpartitioned common-event proposal. A source
endpoint remains the unique operation/workload record. P2 registers separate
`ThreadEvent` identities over disjoint physical participant cells, each retaining
its endpoint reference, role attribution, loop domain and predicate ownership.
Issue edges, expression-value edges and finite selectors reference these events,
not a shared source endpoint time. Events are never merged or assigned equal
times merely because they have the same source-work reference.

Cell boundaries come from the P1 participant boxes in the same physical frame.
Scalar operations, scalar loads/stores and central-vocabulary pure value calls
can be projected into these cells. Parent/child expression relations stay in the
same cell; independent thread cells never acquire sibling ordering. A sequence
such as producer[P] -> common[P union C] -> consumer[C] therefore contains two
independent common events and cannot introduce a P-to-C issue path.

For precise conditional membership, `participation_fraction` records each
cell's share of the source participant count. It may allocate per-thread counts
only. It does not multiply tile FLOPs, TMA transaction bytes, barrier thresholds
or latency, and P2 does not modify the workload-pass product. Unknown or sparse
membership is not assigned a fraction derived from its bounding envelope.

Non-pointwise calls whose participation spans multiple cells retain a local
`event_call_partition_pending` record. No whole-domain join is fabricated from
the mere presence of a synchronization or collective name. Calls contained in
one cell retain their existing single operation event. Future protocol work must
define the relevant collective granularity before connecting multiple cells;
arrive-only contributions must not be mistaken for a completed rendezvous.
Source and protocol records remain available while this event mapping is pending.

Reports distinguish source-operation count, event count, event-partition status
and independent timing identity. Local pending partitions make the role-issue
stage partial, without rejecting the kernel or discarding its operation inventory.
The ordinary parser and workload pass are unchanged.

Independent design review approved these boundaries. Validation must check the
three-node counterexample, multiple common operations, per-cell expression
relations, finite loop selectors, exact fraction sums, pending non-pointwise
calls and preservation of all source work. Then repeat four-example regression
and the 36-case WS audit, including multi-edge cross-domain reachability.

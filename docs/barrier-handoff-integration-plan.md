# Barrier-Centred Pipeline Handoff

Status: contraction, source-family assembly and explicit two-role GEMM Program
integration independently reviewed. GQA handoff migration remains pending.
Baseline: `4f49504` (`refactor/tile-dependency-rebuild-20261019`).

## Scope and decision

The adapter consumes middle IR and emits TileSight Program for `analyze()`.
This change unifies explicit WS barrier handoffs; it does not change occupancy,
timing calibration, the tile vocabulary, or the backend entry point.

Ordinary sequential, loop and uniform-branch structures continue to use data
dependencies together with explicit blocking. The same applies within each WS
actor. Barrier-driven handoff primarily connects different WS actors; it does
not replace ordinary data analysis. Cross-actor source branch order is not
execution order. Address/region analysis still identifies the actual buffers
and operations involved. Explicit synchronization without a data hazard, such
as GQA consumer issue alternation, also remains meaningful.

In the frozen GEMM and GQA examples, shared-buffer reuse is already controlled
by ready/full and free/empty barriers. Buffer slots identify addresses and
versions, not a second independent scheduling protocol. Derive the resulting
reuse dependencies from barrier generations rather than adding a separate
guessed ring-capacity constraint.

Keep ordinary data dependencies. Keep WGMMA commit/wait queues as queues:
their completion events can precede a barrier arrival, but a queue commit is
not itself an mbarrier arrival. Named barriers share the handoff representation,
but retain their distinct arrive and arrive-and-wait semantics.

## Existing inputs, not a new parser

Use the shared `source_input` recursive tree and original product identities.
Reuse participant domains, slot selection, symbolic stream ordinals, memory
and named-generation associations, transaction-source associations and queue
completion results under `semantics/dependencies/`.

Do not copy these analyses into another barrier parser. In particular, reuse
the identities and coordinate relations already carried by `SyncEventFamily`,
`SyncGenerationAssignment`, `TransactionSourceAssociation` and queue witnesses.
If an existing helper imposes an unnecessary protocol-wide admission condition,
review that condition separately; do not introduce a second implementation to
work around it.

## Neutral handoff contract

One logical flip has identity:

    barrier declaration identity + element slot + epoch + logical generation

The epoch preserves enclosing launch/loop context. Generation remains symbolic
in source iteration coordinates; hardware parity is a projection of generation,
not its unique identity. Object identities must not be replaced by printed names.

A handoff records:

- the barrier key and applicable source domain;
- arrival contributions, with the correct participant weight;
- transaction expectations and completion contributions, in bytes;
- source endpoint references and their issue/completion meaning;
- waits associated with this generation, including initial-state satisfaction;
- local uninterpreted facts and source provenance.

Arrival counts and transaction bytes are separate accounts. Arrival weight is
not multiplied by thread count again. One original TMA transaction referenced
from multiple participant cells is counted once in its whole-source domain.
Deduplicate repeated evidence for the same original effect. An explicit
expectation in the source is an additional operation, not automatically an
alias of a copy's implicit expectation. Only established lowering provenance
can identify two records as the same expectation.

A flip is a zero-work conjunction event: all required arrival contributions
and transaction completions precede it. It does not add compute, bytes or
latency. Its wait successors become eligible after completion. A wait does not
consume a token and several consumers may observe the same completed generation.
An arrive-and-wait contributes as well as waits.

The initial barrier state and pre-loop contributions are explicit input.
An initially satisfied free wait has no fictitious prior tile producer.
Finite startup/drain operations retain their actual source-to-loop mappings.

## Interpretation and projection

1. Collect per-actor ordered events from the recursive structure. Do not impose
   a global actor execution order.
2. Associate arrival, transaction and wait occurrences with a barrier slot and
   generation using the existing symbolic coordinate machinery.
3. Assemble handoffs. Count closure is local bookkeeping, not kernel validation
   or a new whole-kernel refusal guard. Preserve unresolved domains explicitly;
   do not label an unresolved handoff complete or invent missing contributions.
4. Connect operation issue/completion endpoints to arrivals and transaction
   completion, then connect each satisfied wait to its actual following work.
   Reuse queue completion for `wait_wgmma(n)` before an arrival.
5. Project through original source/product identity and actual Builder sites.
   Keep a neutral flip in the analysis records. Prefer eliminating its
   zero-time conjunction into predecessor-to-successor edges if the public
   Program API does not provide a suitable zero-work event. Do not add fake
   tile work or bypass Program with an adapter-owned PeriodicDAG.
6. Emit each actual relation once. Structural/officially inferred dependencies
   may already consume a relation; record that consumption rather than adding
   an independent buffer-capacity constraint.

An arrival after async issue orders the issue, not necessarily completion.
For GQA, named-barrier alternation must preserve this distinction. Ready TMA
handoffs instead include the copy completion obligation. Free handoffs depend
on the queue completion observed before their arrival.

## Frozen-example expectations

### GEMM

For S stages, ready/full joins A(k) and B(k) completion before MMA(k).
Free/empty joins MMA(k) completion before A(k+S) and B(k+S) issue.
The first S writes use initial free state. Both buffers share one barrier
generation; do not allocate one independent generation per copy.

### GQA

K and V have independent slot arrays. Producer arrivals have weight 32.
Free barriers require both consumer warpgroups, with combined weight 256.
Neither consumer can independently release a slot for overwrite.

QK completion observed by `wait_wgmma(1)` releases K; PV completion observed
by `wait_wgmma(0)` releases V. Keep the overlap between PV and softmax.
Q's one-shot ready barrier and the named barriers alternating consumer issue
are separate handoffs. Handle the prologue, body and final PV in the existing
canonical source coordinates, without assuming identical source loop counters.

## Bounded implementation and retirement

Each step has independent plan/code review and a separate commit.

1. Add the minimal neutral handoff contract and pure projection/accounting
   tests. Prove that a zero-work flip can be eliminated without changing
   endpoint meaning, generation distance or multiple-contributor semantics.
2. Feed existing memory-generation and transaction associations into that
   contract. Integrate GEMM full/empty with actual Program consumption.
3. Integrate GQA multi-consumer K/V and Q handoffs, then named handoffs with
   issue-order semantics. Reuse the existing queue and peeled-loop mappings.
4. Retire migrated production consumers, update reports, and run the combined
   four-example acceptance. Do not retain competing old/new production
   implementations or silently fall back to old rules for a migrated handoff.

Retirement inventory:

| Existing consumer | Replacement |
| --- | --- |
| `tma_completion_ready_group`, `matched_ready_buffer_flow` | transaction completion to ready-generation wait |
| `matched_free_slot_lifetime`, `free_arrival_issue_frontier` | observed consumer completion to free-generation wait |
| ring initial-free special handling | explicit initial wait satisfaction |
| `normalized_named_barrier_hint`, `named_finite_boundary_closure` | named-generation handoff with finite source coordinates |

Retire helpers only when no other supported path still uses them. This change
does not claim to retire `_ssa`, `_mark_carried`, ordinary data transfer, or
compiler operand-fence handling; any relationship with these consumers must
be accounted for during integration, not erased by assumption.

## Acceptance

- Distinct barrier objects with equal names remain distinct; independent slots,
  epochs and generations never merge.
- Two copies feeding one ready barrier and two consumers feeding one free
  barrier preserve all contributors without duplicated work.
- Initial free waits, pre-loop priming, parity reuse, partial final iterations
  and repeated non-consuming waits are represented explicitly.
- Issue-order named handoffs do not become completion-order handoffs.
- QK/PV waits release the correct buffer generation; no blanket whole-iteration
  completion requirement is introduced.
- Missing/unknown semantics remain local diagnostics, including in reports.
  No new generic evidence/validity rejection is added.
- Actual Program/analyze integration, not just a sidecar, consumes the
  relations; old consumers cannot mask missing new wiring.
- GEMM, GQA, GELU and Sum all produce model reports. Work and access accounting
  remain unchanged; pipeline relations, startup/drain and expected overlap are
  checked. Whole-kernel latency is recorded, not fitted to measurements.
- No occupancy/residency, calibration, runtime collection or NCU changes.

## Checkpoint

The preceding ordinary Sequence wiring is already committed as `4f49504`.
Unrelated legacy experiments in the main working tree are not part of this
plan. Implement on a clean snapshot/worktree of that commit so review and tests
cannot accidentally consume those experiments.

### Stage 1 projection boundary

The first implementation is a small contraction helper, not a new barrier
resolver. Its inputs are already resolved incoming and outgoing endpoint legs
on one canonical iteration axis, with the original handoff's applicability
retained. All required predecessors connect to all wait successors; distances
are summed only in that shared coordinate system. Preserve `start` versus
`done` exactly. Do not infer arrival weights, bytes, generations or coordinates
from endpoint names.

The helper produces scoped candidate relations with their applicability, not
unconditionally executable periodic edges. The integration layer must consume
finite/conditional applicability correctly before installing any such relation
into Program. A missing coordinate mapping or unresolved contributor remains a
local diagnostic; no arbitrary relation is emitted. An empty predecessor set
is a source seed only when initial-state satisfaction is explicit.

Tests cover all-predecessor/all-successor contraction, independent barriers and
slots, issue/completion preservation, shared canonical axes, finite/conditional
applicability retention, explicit initial satisfaction, unresolved contributors,
and no mutation of upstream associations. Arrival and byte accounting itself
remains in the existing source interpretation until Stage 2.

### Stage 1 result (2026-10-20)

The neutral handoff and contraction helper are implemented. Independent code
review passed; 27 local tests passed. Candidate envelopes retain their identity
and applicability even when their edges compare equal. Signed distances are
preserved, as supported by the pinned TileSight backend; graph-cycle validation
is not duplicated here. No production scheduling path has changed.

### Stage 2 source inventory and implementation boundary

A read-only probe of the frozen real examples reused the queue interpretation's
participant summary and synchronization inventory. It ran existing stream,
cohort, memory-generation, transaction-generation and transaction-obligation
functions, without a new tree walk.

- GEMM: six addressed cohorts (full/free across three slots); six wait
  assignments, two original TMA copies, no memory/transaction association gaps.
  Slot visit totals are 43, 43 and 42, not three equal rounded counts.
- GQA: eleven cohorts including named barriers; eighteen memory wait
  assignments and four original TMA copies, no memory/transaction association
  gaps. Free cohorts retain two contributions of 128 threads each. The Q
  one-shot handoff is separate from K/V rings.
- Probe wall time including source capture/translation: GEMM 27.62 seconds,
  GQA 53.83 seconds. These are diagnostic runs, not new production overhead.

Before Program installation, assemble a source handoff-family table keyed by
the existing cohort object (barrier identity, slot, epoch and symbolic ordinal).
Each row references its existing arrival contributions, memory wait assignments,
and transaction association cases plus their original byte obligations.
Do not sum the case list: cases describe applicability, not more transactions.
Keep the case conditions and generations in their original coordinates.

This small assembly step reuses the exact inventory/participants from
QueueInterpretation. It does not rerun capture or rebuild a second tree, infer
count closure, pair full/free by names, or produce unconditional edges.
Unassociated waits and local diagnostics remain accessible at the top level.
Named cohorts remain explicitly outside the memory-family projection until
the subsequent named-handoff integration.

Tests must exercise the real GEMM and GQA table, assert original object identity
and byte-account preservation, and check unresolved associations remain visible.
Then bind operations through source-product identity and the established
canonical-loop mappings, contract the handoffs and install them into actual
Program. The source table alone is not a migrated scheduling consumer.

### Next integration boundary: GEMM-shaped WS handoffs

Select by the resolved structure (addressed barriers, temporal coordinates and
actual source products), never by kernel name. Start with the frozen GEMM's
single temporal producer/consumer shape; the broader GQA mapping follows.

For each memory family:

1. Join source arrival occurrences and copy association cases to the same
   symbolic generation. Reuse occurrence inverses; do not enumerate iterations
   or reconstruct generations from parity alone. Association is not completion:
   consume the cohort's existing `count_satisfied` on each projected domain and
   account for all original expected-byte additions against matching completion
   payloads. Initially project known paired implicit TMA effects. Extra explicit
   expectations, unknown amounts and residual domains remain local unresolved
   facts unless their completion is accounted for; they cannot disappear from
   the conjunction. This is local accounting, not a new general solver.
2. Resolve original owners through queue bindings, neutral source-product
   bindings and actual Builder sites. Map their iterations through the existing
   canonical-loop mapping. Carry slot/condition/finite-domain applicability.
3. Incoming legs include every required copy completion and the ordered arrival
   frontier. A later issue before arrival can matter even when the earlier
   asynchronous copy has already finished. For free handoffs, use the existing
   queue's observed completion plus the actor's arrival frontier, not a generic
   "consumer loop finished" event.
4. Outgoing legs target the actual work frontier following the corresponding
   wait. Do not discard a barrier constraint because that frontier reads a
   different buffer: explicit blocking is meaningful independently of RAW.
5. Combine source-domain cases only when their union covers the target
   relation's finite applicability. Initial free waits record source-state
   satisfaction; they do not require a producer at a negative iteration.
6. Install resulting relations into Program. Remove the superseded buffer-slot
   lifetime and legacy channel consumer for migrated handoffs together.
   Generated release gates can be removed only after all their consumers and
   provenance/report references have been accounted for. Record migration
   ownership of original effects and lifetimes before changing either scheduling
   or validation consumers. Preserve nonmigrated uses of the same storage.
   A selected but unresolved handoff stays diagnostic: no silent legacy fallback
   and no fallthrough to the old final unchecked-effect refusal.

The existing queue projection currently consults the channel arrival witness
map. Replace that map's source with the same barrier/queue association; do not
run legacy `verify_channels` as a prerequisite to the replacement. The new
witness must retain source occurrence, generation and canonical applicability,
not just the old set of operation IDs. Equal IDs from different iterations are
not interchangeable.

Acceptance must assert source-derived A/B completion to MMA at distance zero
and MMA completion to both subsequent writes at the actual stage distance,
initial-state coverage, actual Program dependencies, and absence of the old
consumer for the migrated family. Unrelated ordinary data dependencies,
compiler-scheduled non-WS GEMM, named barriers and nonmigrated protocols must
remain unchanged. This endpoint projection needs its own pre-implementation
review; source-family assembly alone does not authorize a production cutover.
Additional tests cover an explicit unmatched expected-byte addition, a selected
unresolved effect remaining diagnostic, and a queue release witness with the
correct operation ID but a mismatched generation.

### Source-family assembly result (2026-10-20)

Independent code review: PASS. The final isolated remote snapshot passed all
104 tests in 167.47 seconds (handoff contraction, real-example family assembly,
transaction obligations and memory generations), with no skips.

The first run passed 103 tests and failed one manually transcribed GQA count:
the actual eighteen wait associations had been recorded as seventeen. The
correct decomposition is Q=2, K-ready=6, V-ready=6, K/V-free=4. The final test
also checks the nine memory families' wait counts, not only the total.
No product logic was changed to address that test failure.

The assembler stores one queue reference and one existing transaction ledger;
per-family views preserve original object identities and predicates. It is not
called by production scheduling yet. The next Program cutover plan above has
passed its separate independent pre-implementation review.

### Program cutover implementation boundary

The first production slice selects two WS roles with explicit addressed arrival
and wait calls, one retained temporal loop per role, and no named-barrier
protocol. Selection is structural, not based on a kernel name. Compiler-generated
implicit `emit_arrive` frontiers and GQA's named/peeled protocol keep their
existing consumers until their respective migration steps.

The projection uses the original transaction ledger and ordinal inverses.
Integer casts are eliminated only through the existing checked affine algebra:
both coordinates must be representable over the full domain. A periodic edge
is installed only after dense ordinal images, canonical residue classes,
finite endpoints and cardinalities account for its full applicability. No
iteration sampling or parity-only generation reconstruction is introduced.

For the explicit GEMM shape, the source relationships are:

- A and B TMA completion, together with the arrival's issue frontier, precede
  the MMA following the ready wait in the same iteration.
- Observed MMA completion and the free-arrival issue frontier precede the
  next use of the slot. The source generation maps this to a distance of three
  for the frozen three-stage example.
- The free wait immediately precedes A. B is covered through the public
  actor's same-iteration A-to-B issue order, not an invented second barrier.
- Initial free generations have no negative-iteration producer.

Slot retirement checks the actual public acquire/release endpoints, capacity
and complete reader/writer set. Only the exact owned lifetime is removed.
Unsupported lifetimes are not silently removed based on buffer names alone.

A selected unresolved memory handoff leaves local diagnostics, while independent
queue completion, register-control and other effect accounting continue.
Existing official slots are then explicitly reported as
`retained_official_unverified_unmigrated`; they are not presented as an
interpretation of the unresolved memory barrier. Shapes outside the structural
selection retain their existing handling.

This step changes dependency consumption only. It does not change workload,
cache costs, timing binding, CTA residency or the Program/analyze backend.

The report preserves each complete handoff conjunction, not only the deduplicated
periodic edges: barrier identity and slot, source epoch, generation expression,
ordinal interval, original slot visit and incoming/outgoing endpoints. Initial
free intervals are separate satisfied records. In the frozen GEMM there are six
memory families and nine records, including three initial intervals.

Negative tests monitor interpretation, not kernel correctness:

- A data-slot offset changes the canonical operation window. Unsupported
  full-loop mapping remains diagnostic, with no partially installed handoff
  or retired slot lifetime.
- A tail queue wait that leaves live groups does not establish completion.
  Both the unresolved queue and affected memory handoff remain visible.
- Real source `expect_tx` and combined arrive-expect calls preserve their
  unmatched byte obligations and local diagnostics, without erasing independent
  queue completions.
- Missing owner bindings, sparse ordinal images and unowned slot capacities
  cannot silently use legacy interpretation in the selected migration.

The same rule applies to queue integration: when the selected memory migration
is unresolved and a queue stream cannot be projected, that stream records its
precise reason as `unresolved`. Successful streams remain consumed; only
uncovered waits/fences in the affected stream are marked uninterpreted.
Nonselected protocols retain their existing behavior.

### GEMM Program cutover validation (2026-10-20)

Independent plan and code review: PASS. The final isolated remote snapshot
passed **146 tests in 428.93 seconds**, with no skips or failures:
handoff contraction/projection, protocols, queue wiring, ordinary dependency
wiring, examples and report schedules. The run directory was
`/tmp/barrier-cutover-r12.cAfrPd` on `tileops-jp`; the transfer artifact was
`barrier-cutover-r12.tgz`.

The actual GEMM Program and lowered TileSight DAG consume five source barrier
relations plus the existing queue recurrence. The two owned buffer-slot
lifetimes are removed, and the legacy channel consumer is not called.
Source-product attribution verifies matrix multiplication work remains
`2 * 8192^3 = 1099511627776` FLOPs. Other operations retain their separate work.
With an explicitly fixed residency of one, the test reports a kernel body of
1765.156983 microseconds. This is a regression observation, not a measured
accuracy claim or a change to the default residency policy.

The normal example regressions for GEMM, GQA, GELU, Sum and compiler-scheduled
GEMM retain their existing latency baselines. This does not claim that GQA has
already migrated: its multiple consumers, fixed boundaries and named handoffs
remain the next implementation step.

Intermediate runs exposed and corrected overly broad compiler-shape selection,
unresolved queue fallthrough, and missing expectation-effect diagnostics.
Tests that formerly required kernel rejection now check the approved local
diagnostic contract and absence of incorrect installed relations. The final
run includes real-source expectation variants, not only modified ledger data.

### GQA integration plan: coordinates before consumer replacement

A read-only source-to-Program audit at `984eaca` took 74.83 seconds, including
capture and translation. It confirms nine memory families and two independent
consumer contributions of 128 to each free-barrier threshold of 256. No
production consumer was changed by this audit.

The source coordinates are not interchangeable:

| Work | Source occurrence | Existing canonical occurrence |
| --- | --- | --- |
| Producer K/V copy | full loop, 0 through 63 | mapping currently absent |
| Consumer QK | peeled first operation | 0 |
| Consumer QK | body, 1 through 63 | k |
| Consumer PV | body, 1 through 63 | k - 1 |
| Consumer PV | drained last operation | 63 |
| Q copy | one-shot prologue | remains outside the periodic body |

The missing producer mapping is a coordinate-admission defect: role merging
shifts all operation windows, while the retained-loop shortcut requires window
zero. A window is not itself a source iteration. Do not remove that condition
without accounting for the transformation that assigned it.

#### G1. Complete the shared occurrence map

Use the existing `RerollCandidate` snapshots, original `(event, product)` keys,
retained paths and merged loop source identities to recognize an unchanged,
full-length role loop. Its source iteration maps to `k - source_start` only
when the retained role operations have local window zero. Record this
identity transformation independently of the global window translation.
Do not admit an unrelated equal-sized loop, a removed source product, a
different role, or a multi-window loop merely because the trip counts match.
Uniform nonzero role-local windows are also outside G1: they may represent
source data-slot retiming rather than the common role-merging translation.
The existing retiming diagnostic remains unchanged.

Keep the established peeled/drained mappings and their explicit approximation
records unchanged. Do not change Program operations, workloads, dependencies,
costs or public buffer lifetimes in G1. Tests cover the actual GQA producer,
both consumers, boundary points, nonzero source starts, global window shifts,
and negative identity/retention/multi-window/local-retiming cases. Run the queue and GEMM
handoff regressions because they share this coordinate service.

#### G2. Project memory handoffs over those coordinates

For each wait generation, query each required contributor's existing source
occurrence family. Prologue, body and drain are alternative source domains,
not three simultaneous arrivals. Use the common occurrence lookup and
generation associations; do not add a counter simulator. Intersect contributor
domains before contraction so a free handoff always retains both consumers.

Use the queue's observed QK completion for K release and PV completion for V
release. Preserve the arrival issue frontier as well: for example, a K-free
arrival may follow PV issue while observing QK completion. Do not replace both
with completion of the most recently issued GEMM.

Install a periodic relation only from a complete union of its finite source
domains. Initial free waits remain source seeds. Q's one-shot copy/waits must
be represented by the existing prologue-to-body ordering, not repeated Q
traffic or a fictitious periodic dependency.

Retire the K/V public slot lifetimes only after checking every actual reader
and writer. Their synthetic multi-reader release Sync nodes require a separate
consumer inventory: scheduling edges, source attribution and report references
must all be migrated consistently. No node may be deleted just because its
name starts with `release_`. Memory-effect ownership must be distinct from
named-barrier ownership, so the unmodified named path remains accountable.

#### G3. Named handoffs and combined acceptance

Use existing named-generation associations for consumer issue alternation.
Issue endpoints must not turn into completion endpoints. Retire the named
hint and finite-boundary consumers only when the replacement consumes all
their source occurrences and boundaries.

G1, G2 and G3 each require independent pre-implementation and code review.
G1 alone is not a GQA barrier migration. G2/G3 acceptance must prohibit their
retired consumers, inspect actual Program and backend dependencies, retain
PV/softmax overlap, and verify all four examples without changing occupancy
or calibration. Missing source semantics remain local diagnostics, never
fabricated complete handoffs.

G2's source joins have the following concrete reuse points:

- Query `_Index.locate` for the same generation in each contributor's
  participant summary. The existing `in_summary` operation changes only the
  lookup source, not the waiter's coordinate assumptions. Share that operation
  rather than duplicating ordinal inversion or writing a new interpreter.
  Source-family pieces are mutually exclusive alternatives for one contributor;
  pieces from different contributors are intersected to form the conjunction.
- For Q, check `ProtocolIndex.completion_covers(copy, frontier, 0)` for both
  original copy products and both actual wait successors. Preserve the original
  arrival, copies, wait and fixed-point evidence in `EffectCoverage`, with
  structural/official consumption. This is completion by real prologue work,
  not an initially satisfied barrier and not a repeated periodic load.
- A finite queue-arrival witness must retain original product/wait identities
  and their established `QueueOccurrenceMapping` records. A missing temporal
  axis does not itself prove a common occurrence; comparing two absent axes is
  not a boundary mapping.

### G1 coordinate validation (2026-10-20)

The final isolated snapshot passed **113 tests in 477.75 seconds**, with no
skips or failures, on `tileops-jp`:
`/tmp/barrier-gqa-coordinates-r2.sIY7nQ/regression.log`. The source artifact was
`barrier-gqa-coordinates-r2.tgz`. The suites cover occurrence coordinates,
barrier projection, queue wiring, protocols, examples and report schedules.

The actual GQA producer now maps both full source loops to `[0, 64)` despite
their merged window value of one. Existing consumer mappings, fixed first/last
points and PV/softmax overlap pass unchanged. GEMM, GQA, GELU, Sum and
compiler-scheduled GEMM retain their established model-latency regressions.
The GQA memory consumer is still `not_selected` by the new handoff projector;
this checkpoint is coordinate preparation, not G2/G3 completion.

An intermediate implementation accepted uniform nonzero role-local windows.
Independent review identified the distinction from global window translation;
the existing real-source data-slot retiming test reproduced the over-admission.
The final implementation restricts this identity mapping to local window zero,
adds a separate uniform-nonzero counterexample, and passes the unchanged
retiming regression. No baseline or diagnostic expectation was relaxed.

### G2 contribution join implementation boundary

Independent plan review: PASS. The original design already supports multiple
contributors. This step removes the temporary single-contributor/single-family
restrictions from the production memory projector; it does not create an
attention-specific protocol.

Start from the wait's required domain. Check the existing `count_satisfied`
there, before source lookup; never restrict demand by that predicate to hide
a missing contribution. For each contributor, reuse the existing occurrence
lookup for the wait's generation. Preserve that source piece's own frame and
guard. Alternatives within one contributor are OR; contributors are AND.
Initial free state remains separate. Transaction byte accounting stays keyed
by original effects, not the number of joins or observers.

Contract each resulting conjunction with its actual applicability. Periodic
installation unions integer progressions without enumerating iterations;
overlapping or repeated intervals cannot fill missing occurrences. A fixed
point can establish a distance only on that point, never a whole periodic edge.

This checkpoint consumes the common join in the already-migrated production
path and tests it against actual GQA generations. It does not activate GQA
until one-shot Q, fixed boundary endpoints and multi-reader gate retirement are
also integrated. Tests must retain missing-tail/second-contributor diagnostics,
alternative-family uniqueness, original transaction accounting, repeated waits,
initial satisfaction and exact finite-domain coverage.

Nonblocking arrivals without an observing successor remain recorded source
effects (`recorded_no_successor`). They are not initial tokens and do not
create a completion dependency. Existing observed arrivals retain their
relations. An actual-IR regression adds an independent, unobserved arrival
to GEMM and checks that its source effect survives without changing the
five existing barrier relations.

### G2 finite-domain handoff representation

Independent inspection of the pinned official Program implementation confirms
that `Dependency` has no applicability interval, while a `Sync` has zero cost
by default. Signed iteration distances are retained; finite execution clips
each edge against the legal target iteration range. Consequently, contracting
a flip into a direct edge is valid only when the contracted relation covers
the full finite domain of that direct edge, or when a retained stronger
relation already covers the missing boundary obligation.

The actual V-free source illustrates why a flip may need to remain:

```text
sum.start(i) -> flip.start(i - 1)    distance -1
PV.done(j)  -> flip.start(j)        distance  0
flip.done(j) -> Vcopy.start(j + 2)  distance  2
```

Both consumers contribute their own issue and completion prerequisites to the
same flip. The intermediate index must satisfy `0 <= j < N`. Therefore the
first path reaches Vcopy only from target iteration two onward. Replacing
that path with an unconditional distance-one edge would incorrectly add
`sum(0) -> Vcopy(1)`.

The next implementation must preserve necessary zero-work flips in the
official Program. Existing derived release nodes may be reused only after
their source ownership, incoming edges and actor order have been checked.
The old `BufferSlots` lifetime inference must then be retired for the same
buffer; retaining a node is not permission to retain an independent old
constraint system. Preserve source barrier identity, slot, generation and
original contribution provenance. This is a common finite-domain rule, not
an attention-specific dependency pattern.

For K-free, a fixed first-QK issue prerequisite may be covered by the retained
QK completion relation at the same actual generation and finite occurrence.
An operation name alone is insufficient to establish that coverage. This
section records the next integration design, not completed GQA activation.

The synthetic release actor needs explicit migration as well. Its current
single-element issue sequence adds a distance-one flip-to-flip ordering edge.
That is not implied merely by identifying a barrier conjunction. Use an empty
sequence and no resource for a migrated, purely synthetic flip actor; retain
the real producer/consumer actor orders. Official steady-state lowering
accepts signed edge distances; a negative-total-distance cycle remains an
official scheduling diagnostic and must not be hidden by changing signs.

Before GQA activation, test the following at the public Program/lowered DAG
boundary:

- Vcopy iteration one does not acquire a spurious sum iteration zero
  predecessor; iteration two waits for both contributors' actual prerequisites.
- A late second consumer prevents release; PV issue does not replace PV
  completion.
- No synthetic flip-order self-edge or old token lifetime remains after
  migration.
- Short loops and the final generation do not introduce nonexistent
  successors.
- Retained flips have zero latency and no resource demand; buffer capacity,
  operation work and the established PV/softmax overlap remain unchanged.
- The complete graph, not merely each signed edge, is accepted by the official
  scheduler.

### G2 contribution join validation (2026-10-20)

The isolated remote snapshot passed **221 tests in 687.33 seconds**, with no
skips or failures, on `tileops-jp`:
`/tmp/barrier-conjunction-r2.eS49GI/regression.log`. The source artifact was
`barrier-conjunction-r2.tgz`. The suites cover barrier occurrences, handoffs,
source interpretation and projection, transaction generations and obligations,
queue coordinates and wiring, protocols, examples and report schedules.
The local pure occurrence/handoff suites also passed 42 tests.

Actual GQA memory wait generations resolve through the shared contribution
join, including the two 128-thread contributions to a 256-arrival free
barrier. Repeated observation does not consume the contributions or multiply
transaction obligations. Split source families remain alternatives. Missing
contributors, incomplete tails, ambiguous source alternatives, duplicate
intervals with holes and unobserved terminal arrivals have regression tests.
GEMM, compiler-scheduled GEMM, GQA, GELU and Sum retain their existing model
estimates; these are model-regression checks, not measured-accuracy claims.

The first remote run found two new test-oracle failures: ordinal sampling had
created an analyzer without the original CTA parameter ranges. Reusing the
query context fixed the assertions without selecting a particular CTA or
changing production semantics. Independent code review also required
unobserved terminal arrivals to remain recorded rather than causing a global
refusal; the final snapshot includes that correction and its actual-IR test.

GQA projection activation remains pending. Passing its source-ledger join
checks is not equivalent to replacing its existing memory/named-barrier
consumer. The remaining integration follows the finite-domain plan above.

### G2 boundary preparation

Independent plan review approved a bounded preparation step before finite-domain
flip installation:

- Arrival witnesses retain original completion-product occurrence mappings,
  source identity, participant domain and actual observing wait identities.
  The queue interpretation supplies the completion cut; a wait is not assigned
  a fictitious Builder product. Fixed boundaries use the established reroll
  mappings, not equality of absent loop axes or canonical operation names.
- A pure helper on the existing projector evaluates one-shot publication.
  It checks the original transaction inventory, every arrival contributor and
  every wait successor, then asks whether public prologue completion already
  covers all copy-to-successor pairs. It returns existing `EffectCoverage`
  candidates without changing the Program or taking coverage ownership.
- The eventual memory cutover commits these candidates together with K/V
  handoffs and slot retirement. Until then GQA remains `not_selected`; the
  helper must not compete with the existing consumer's coverage records.

Tests use actual GQA source/Program objects. Negative cases include changed
fixed points, wrong original products or wait identities, a retained product
aliasing the same canonical tile operation, omitted copies/waits, unknown
transaction amounts and unrelated launch/loop scopes. Successful one-shot
publication is recorded as prologue completion, never initial barrier state.

Code review required one additional placement condition: a publishing arrival
must itself belong to the verified pre-loop prefix. The ordinary source stream
helper filters temporal epochs and is therefore insufficient for that check.
Inspect the original event order, including earlier temporal events whose
thread intervals intersect the arrival's interval; then verify the actual
prologue work frontier is structurally complete before each successor.
A real planned-IR test moves the publication after the producer loop and
confirms that no structural coverage is committed. A separate partial-thread
overlap case prevents narrower thread loops from being ignored.

Final boundary-preparation validation passed **55 tests in 360.86 seconds**
with no skips or failures on `tileops-jp`:
`/tmp/barrier-boundaries-r2.PuZHsE/regression.log`, source artifact
`barrier-boundaries-r2.tgz`. Suites cover actual GQA boundary evidence, the
production GEMM barrier projector, queue wiring, examples and report schedules.
The local pure handoff/occurrence suites passed 42 tests. Independent final
code review: PASS. All existing example estimate assertions remain unchanged.

The GQA-specific source checks establish eight completion-qualified release
arrivals, including four actual fixed boundary occurrences (two at iteration
zero and two at iteration 63). One-shot publication covers both original
copies and both consumers, plus the publication's actual source frontier.
These candidate records do not yet replace GQA's existing consumer.

### G2 complete source-domain flip projection

Independent plan review approved reusing `_Frame`, `_Index` and
`arrival_conjunctions()` for the next integration step. The query need not
originate at a wait:

1. Build incoming legs from every actual arrival family's ordinal frame,
   querying its real generation and image. Project each contributor's own
   completion owner and issue frontier with the existing `_project()`.
2. Determine the flip coordinate from the contributors' common canonical
   completion coordinate. Preserve slot, epoch and generation identity;
   different slots' generation zero must not collapse into one occurrence.
3. Build outgoing legs independently from actual wait generations. Initial
   free state remains separate. No wait means no invented successor.
4. Union repeated source/endpoint applicability before installing edges.
   Re-querying a conjunction from a second contributor does not add counts
   or transaction bytes. Check each leg's finite domain independently.

For two stages, the final two tile releases may have no later producer wait.
For V, the full source-domain relations are:

```text
sum.start(i) -> flip(i - 1)   i in [1, N)
PV.done(j)   -> flip(j)       j in [0, N)
flip(j)     -> Vcopy(j + 2)   j in [0, N - 2)
```

The last body release and the drain release are both real source work. They
cannot be recovered by extrapolating a wait-only query. Preserve their incoming
legs even when no outgoing wait exists. Test missing drain contributions,
misaligned fixed points, odd trip counts, non-divisible slot periods and loops
no longer than their stage count. This plan adds no counter interpreter and
does not yet claim production GQA cutover.

### G2 integrated consumer

The implementation now activates the memory handoff consumer for GQA.
Selection considers the participating wait/arrival domains, not unrelated
initialization-only thread domains. It reuses the existing ledger and cohort
join; there is no second GQA counter interpreter.

The existing zero-work release node may become a source barrier flip only
when its lifetime dependencies, storage-slot references and actor-sequence
references are owned by this migration. Retirement precedes relation injection,
so equal old and replacement dependencies cannot accidentally remove new
completion edges. Publication coverage, slot retirement, flip attribution and
new edges are committed as one immutable Program update.

The first remote integration checkpoint passed 13 tests in 274.54 seconds:
`/tmp/barrier-flips-r2.nHGfJw/regression.log` (`barrier-flips-r2.tgz`).
Actual GQA used the new consumer with legacy memory-channel interpretation
disabled and returned 448.343187 microseconds. The residency-one GEMM test
returned 1765.156983 microseconds. Both match their respective prior baselines;
no occupancy or timing calibration was changed.

Expanded finite-boundary regression covers real two-, three- and five-iteration
GQA programs, a missing drain contribution, unowned gate references, public
completion edges and the broader example/report regressions.
A loop no longer than storage capacity
has real release arrivals but no subsequent slot-reuse wait; validation must
not require an outgoing reuse edge for that empty finite domain.

### Scoped symbolic coordinates

Short-loop validation exposed an expression-lifetime problem before barrier
projection: binding a singleton loop variable to its start and simplifying
stored addresses erased the iteration coordinate. Restoring that coordinate
later in individual ring or boundary consumers is not the intended solution.

The shared expression context must distinguish persistent symbolic expressions
from temporary range-aware evaluation:

- Resolve loop bounds in the parent context before entering the loop.
- Retain active temporal variables in stored addresses, slot expressions and
  lexical aliases, including singleton loops.
- Continue to use actual ranges when evaluating conditions, checking accesses
  or obtaining a required constant. Such queries must not overwrite the stored
  symbolic expression.
- Branches inherit active temporal coordinates and merge symbolic exit values.
  Loop exits substitute their final coordinate when exporting private state.
- Explicit selector-loop elimination remains a distinct structural transform;
  a selected concrete occurrence is not a retained temporal loop.

Implement this distinction in the shared context and loop entry, then route
coordinate consumers through it. Remove the uncommitted singleton-coordinate
recovery in the ring consumer. Do not add boundary-specific reconstruction.
Review and test aliases, branch joins, nested bounds, singleton/non-singleton
loops, scope exits and the real short GQA cases before accepting the change.

The implementation provides `ExpressionContext.symbolic()` for stored
coordinates and retains `subst()` / `const()` for actual-domain queries.
Known-content expansion follows the same distinction. `LoopState` records the
active temporal variable without inserting its singleton value into lexical
bindings. Only the exiting coordinate is substituted at a loop boundary;
outer coordinates survive nested exits.

Persistent call/effect operands also use symbolic capture. Protocol consumers
that require an integer explicitly evaluate it in the original event's loop
and participation ranges. A parameter that varies over that domain is not
replaced by a representative iteration. No scheduler, cost or residency
assumption changes are part of this correction.

Independent final code review: PASS. Remote validation checkpoints:

- `barrier-flips-r8`: 133 loop/context/access tests passed; actual two-iteration
  GQA completed public `Program` / `analyze()` in a separate 33.07-second test.
- `barrier-flips-r9`: 155 context/access/example/report tests passed in
  203.86 seconds, including unchanged estimates for all four primary examples.
- `barrier-flips-r10`: 22 symbolic-coordinate/protocol tests passed in
  177.92 seconds. This includes the final event-domain integer consumer and
  both int32 and int64 singleton coordinates.
- `barrier-flips-r10`: all three real short/odd GQA cases (two, three and five
  iterations) passed end to end in 246.09 seconds, with the superseded
  memory-channel consumer disabled.

- `barrier-flips-r9`: all 46 expanded barrier/occurrence-boundary/queue-wiring
  tests passed in 915.53 seconds. They include actual scheduler feasibility,
  tensor/CUDA overlap, complete consumer contributions, missing-drain and
  unowned-reference cases, plus unchanged ordinary queue behavior.

This completes the G2 model-path cutover and its scoped-coordinate prerequisite.
It does not claim completion of the remaining runtime/report entry-point
migration or retirement of every historical dependency mechanism. No GPU
runtime measurements, occupancy assumptions or estimate baselines were changed.

# WS periodic timing projection

Status: compact GEMM conversion reaches the common backend. GQA window and
boundary conversion remains pending; WS timing has not passed acceptance.
This change must not introduce a second P3
or Program/analyze implementation.

## Problem and scope

The former experimental timing adapter consumed `build_finite_mapping`,
materialized every source round and barrier generation, and passed a `Loop(1)`
to P3. This is not the intended representation. The finite mapper introduced in
`35468d5` is an independent validation artifact; its output must not be the normal
timing input. The mistake is downstream of P2 and is not caused by persistent
task preparation.

P2 continues to export thread-event templates, role loop coordinates, guarded
relative-distance edges, affine protocol coordinate pairs, initial satisfactions
and one-time boundary relations. Preserve those products and the independent
finite reference. Do not reparse compiler IR or invoke the legacy WS parser.

## P2 checks before translation

Check the following against source protocols and P2 relation endpoints, not only
the absence of diagnostics or acyclicity of the projected graph:

| Example | Required relation | Boundary |
| --- | --- | --- |
| GEMM | Producer full at k releases consumer k | Both role loops cover 0..127 |
| GEMM | Consumer free at k releases producer k+3 | First three free waits use initial state |
| GQA K | Two consumer contributions of 128 close threshold 256; free at k releases producer k+2 | Producer covers 0..63; consumer bodies cover 1..63 |
| GQA V | Body consumer k uses V[k-1]; its release permits producer k+1 | Final V[63] release belongs to the suffix |
| Both | Same-thread issue closure preserves start versus done | Disjoint actors do not gain issue edges by list order |

All active event templates, including public operations split by participant
domain, must remain accounted for. Barrier generation is a protocol coordinate,
not a workload repetition count. An initial satisfaction is not an arrival from
a fabricated negative iteration.

Independent audit on 2026-11-02 checked the real GEMM/GQA P2 reports against the
example source and independently enumerated action coordinate pairs. All
registered arrival, transaction and wait pairs were found in the exported
MappedRelation records. The handoffs in the table above matched. GQA named
barrier 1 retains WG1's one-time prime and WG1 k -> WG0 k+1; named barrier 2
retains WG0 k -> WG1 k. The two GEMM and three GQA role issue closures retain
start-to-start order. No P2 correction was identified for these checked
protocols; this is not a proof of complete P2 correctness for every kernel.

## Translation boundary

The WS adapter consumes P2 and the workload ledger and produces the common P3
analyzed-loop contract. A normal timing template has explicit repetitions and
relative-distance constraints; its operation inventory must not scale with the
main-loop trip count.

1. Preserve source-event identity, physical participants, source work ownership,
   and the affine relation between source coordinates and normalized loop rounds.
2. Map barrier generations onto their associated logical rounds. Keep every
   contribution to a flip; joining producer/wait coordinates must not turn a
   multi-contributor rendezvous into a choice of one contributor.
3. Normalize phase/parity-split coordinate maps algebraically. Equal source and
   target strides yield a constant relative distance; retain finite activation
   ranges and one-time endpoints separately. Preserve signed distances; the
   backend checks causality of the complete graph, not the sign of an individual
   relation. Do not replace all distances by zero.
4. Fold slot variants or peeled/drained operations only through an explicit
   equivalence mapping that preserves actor, work, operands and event relations.
   Matching operation names or equal costs alone is insufficient. Refer to the
   old reroll design for its representation, not its parsing implementation.
5. Bind per-template work from ledger quantities. Preserve each source total,
   per-thread partitions and the agreed per-operation averaging. Do not multiply
   a per-kernel total by the loop count a second time.
6. Submit the common loop product to P3. P3 owns structural composition and the
   common event-to-public-API conversion. No WS flag may select a separate backend
   path or modify solver search settings.

One-time events need an explicit placement/rebasing result. They must not be
silently repeated in the steady body or discarded. In particular, do not split
GQA into globally serialized prefix/body/suffix merely to avoid its shifted role
iterations: that can add synchronization absent from P2. Any remaining finite
boundary representation limitation must be reported before adopting another
timing assumption.

Persistent task preparation remains separate. It may enumerate outer task
contexts for interpretation and workload integration; the retained main pipeline
must still be translated as a periodic template. This repair does not extend
persistent assumptions to the ordinary path.

## Implementation and acceptance order

1. Independently audit the real GEMM/GQA P2 handoffs and role issue closures.
   Record discrepancies before changing P2.
2. Review the symbolic coordinate/operation-equivalence contract. Implement it
   without calling the finite mapper and retain a detached conversion report.
3. Compare the compact representation expanded only by a test oracle with P2's
   finite reference: endpoints, start/done kinds, distances, initial state,
   boundaries, and workload totals. Test larger trip counts to establish that
   template size remains bounded.
4. Review code, then use the existing P3/Program/analyze path. Run GEMM/GQA timing
   and verify GELU/Sum do not regress. Inspect scheduling output and numerical
   plausibility, not merely successful report generation.
5. Retire the finite timing adapter from the default route. Keep finite graph
   generation as an explicitly requested validation tool. Do not claim completion
   from public-interface construction alone.

## Coordinate conversion checkpoint

`ws_projection/coordinates.py` implements the first projection component. It
consumes a published P2 mapped relation and explicit exact affine axis mappings,
returning logical coordinate domains and a relative distance where defined.
This component does not select mappings, fold operation templates, or emit public
Dependencies. A single observed point is not labeled periodic. Zero-stride paired
maps remain degenerate; signed distances are retained. Original
axes and progressions are retained even when conversion is unresolved.

Independent code review passed; 12 focused tests cover three-slot reuse, GQA
K/V offsets and multi-consumer identities, parity residues, exact rational maps,
finite boundaries, empty/singleton/degenerate domains, missing coordinate maps,
negative distances, and a trillion-round progression without materialization.
The finite reference, P2 solver and default timing adapter are unchanged at this
checkpoint. Compact operation-template construction and end-to-end timing are
still outstanding.

## Symbolic relation checkpoint

`ws_projection/templates.py` registers candidate event families and explicit
coordinate maps. Family coverage and operation equivalence are separate fields:
complete coverage does not authorize merging distinct inner-loop instances.
Inactive events, one-time sites, original domains, assumptions and upstream
diagnostics remain in the report. Candidate construction is not backend readiness.

`ws_projection/relations.py` converts P2 guarded and boundary relations into
paired finite progressions without enumerating loop iterations. Each validity
alternative is processed independently. Event/guard intersection precedes
distance translation; first/last selects the global extremum of the complete
intersection. Unknown and empty domains remain distinct. Overlapping relation
fragments have union semantics and are not counted as independent extra edges.

Independent code review passed and 49 related local tests passed (29 for the
new coordinate, candidate and relation components). The explicit test
oracle in `tools/validate_ws_periodic_projection.py --check-finite` compares
normalized relation sets with the finite reference in original source axes.
The 2026-11-02 native run produced the following exact matches:

| Example | Symbolic relation fragments | Finite event instances | Distinct edge pairs | Initial satisfactions | Missing/extra edges |
| --- | ---: | ---: | ---: | ---: | --- |
| GEMM | 190 | 6,926 | 11,138 | 3 | 0 / 0 |
| GQA | 762 | 5,755 | 16,008 | 4 | 0 / 0 |

These are representation checks, not new performance predictions. Normalization
has no unresolved relations for either example. GQA's one-time Q-ready flip
now has an explicit one-time coordinate classification rather than a recurrent
anchor. This classification requires a closed single generation and resolved
one-time peers for every associated relation; single generations connected to
a real loop do not qualify. Native revalidation retained the exact edge sets
above and produced no coordinate-conversion issues in either example.
Periodic operation equivalence remained outstanding at this checkpoint. The
entry replacement described below does not establish a complete timing result.

The final native checkpoint is saved at
`/data/home/ang.gao/development/ws-timing-20261102-r12/candidates`.

Reproduction on the pinned native environment:

```sh
python -m tools.validate_ws_periodic_projection --output-dir reports/ws-symbolic --check-finite
```

Omit `--check-finite` for bounded symbolic construction only. Original P2 relation
IDs and validity indices are provenance, not unique fragment keys; one validity
can produce several progressions.

## Symbolic workload binding

`ws_projection/work.py` binds existing ledger quantities to P2 event templates.
It does not compute workload formulas or create one node per main-loop iteration.
One record retains each event's source endpoint, ownership, original coordinate
domain, invocation quantities, aggregate quantities, and assumptions. Inactive
records remain visible. Barrier flips own no work; external references retain
their external ownership.

For each ledger endpoint, the allocation support is the union of its event
domains. Its size is checked independently against `WorkRow.invocation_count`
on the same source axis. This is essential: total-cost conservation alone would
not detect every shard losing the same iteration. `multiplicity` is provenance
and must not be applied again to quantities that already include it.

Per-thread records use their declared participation fraction; collective
records own the full invocation. Exact progression intersections calculate the
first and second moments of the weight sum over the support. A zero value of
the sum of squared deviations from one establishes per-coordinate allocation,
not just aggregate conservation. All-zero known quantities do not require a
cost partition; unknown quantities are kept unknown. Unknown domains prevent
complete allocation, and preserve their original reasons.

The union representation uses deduplicated signed intersection terms. It is
independent of the trip count; excessive fragment complexity produces an
explicit local diagnostic rather than iteration expansion or approximate
counting. Possible-read domains are labeled as allocation support, not a claim
that all such operations actually execute.

For a nonuniform ledger row, quantities are averaged per operation over its
support, with the existing averaging assumption retained. One-time rows retain
one-time domains. This binding does not authorize folding a first/last operation
into a recurrent operation, or repeating it in a backend loop.

Design and code review cover this contract. Validation includes manually
specified allocations, collective duplication, simultaneous missing rounds,
unknown domains, axis mismatch, all-zero versus unknown quantities, and a
trillion-round domain with constant event-record count. The explicit finite
oracle additionally compares each finite local event occurrence with its
symbolic per-invocation allocation, including quantity metadata.

Independent review of the workload binder passed. The focused regression set
passed 64 tests. Native verification at
`/data/home/ang.gao/development/ws-timing-20261102-r14/candidates` confirmed:

| Example | Ledger rows | Symbolic event records | Finite local occurrences compared | Per-occurrence quantity differences | Allocation issues |
| --- | ---: | ---: | ---: | ---: | ---: |
| GEMM | 77 | 84 | 6,670 | 0 | 0 |
| GQA | 309 | 384 | 5,370 | 0 | 0 |

The event count includes preserved inactive records. No event records are
created per main-loop iteration. The exact relation-set checks from the prior
checkpoint also passed unchanged. This validates quantity allocation, not
execution-template equivalence or a new timing result.

A source-level spot check distinguished two GEMM families that must not be
conflated: the three slot-specific copies/GEMMs have disjoint modulo-three
domains, whereas the three comparisons introduced by the static slot loop
execute in every iteration. They are three distinct source evaluations even though
they share a source site. The later dispatch projection described below excludes
these identified control evaluations from tile timing; it does not merge them
into one arithmetic operation. GQA still requires explicit alignment of the peeled
QK and drained PV with body operations; one-time normalization/store costs must
remain separately owned. Operation mappings remain pending after replacement
of the default finite timing route.

## Default entry replacement

The staged entry invokes `ws_projection/timing.py` uniformly for every P2 WS
plan. It now constructs symbolic coordinate, relation and workload products.
The old adapter resides in `finite_reference.py` for explicit verification only;
there is no finite fallback in the default projection.

An unconstructed backend template has `pipeline=None`, `trip_count=None` and
specific requirements. The common P3 input and finalizer retain it as a deferred
region, with original header/body ownership and external references preserved
in the ledger. This is a generic incomplete-input representation; P3 does not
contain a second WS assembly algorithm. Any such requirement prevents a partial
program time from being reported as complete latency.

Reports distinguish upstream semantic findings from pending backend work:
operation variant mapping, one-time event placement, and conversion of finite
validity domains into backend periodic constraints. Successful symbolic
construction does not clear these pending implementation steps. Ordinary
Pipeline/Loop inputs retain their original trip counts and cross-round edges.

## Public-contract audit after output unification

Commit `f97bb9d` unified the P2 output and retired the source-specific P3 intake.
It did not construct the WS periodic body. The following audit used the pinned
TileSight checkout `75428c41b7a1127497151a3db4316a1223d342cf`.

- `program/contract.py::Dependency` accepts signed integer distances. The
  projection and detached ProgramTable now preserve them. Completion-marker
  normalization also preserves negative distances. Forty native focused tests
  passed, including a two-operation recurrence with distances -1 and 2 passed
  through public Program lowering to the periodic graph.
- `Actor.sequence` supports operation window offsets. The current common binder
  supplies an empty sequence. A future window mapping must carry the already
  established actor issue order; populating sequence from arbitrary inventory
  order would introduce new constraints. This field is not implemented yet.
- Every operation in a public periodic Pipeline repeats each round. Its public
  contract has no per-operation finite activation domain. Loop prologue and
  epilogue are serial regions, not attachment points for cross-region event
  dependencies. This distinction matters for genuinely one-time work.

The saved native example products at `ws-timing-20261102-r23/examples` were
inspected without re-running their parsers. GEMM has 18 multi-member candidate
families; nine have disjoint dense coverage. Coverage alone does not certify
operand equivalence. Its one-time inventory includes accumulator initialization
and final read/conversion/store. GQA has no multi-member families under the
current same-source grouping: peeled and drained operations require explicit
cross-source equivalence mapping. Its one-time inventory also includes two TMA
copies and four WGMMA operations; this inventory must be separated into recurring
boundary instances and genuinely one-time operations before placement.

The remaining implementation order is operation mapping, relation-domain
projection, numeric binding, and then common Program/analyze execution. Do not
interpret the signed-distance repair as completed WS timing. Do not silently
serialize actor-local initialization with all actors' first iterations to make
the remaining boundary records fit the API.

`tools/validate_ws_default_entry.py` exercises the production staged path with
both finite mapping and finite-reference timing replaced by exceptions. It
checks the four examples and accepts additional fixed-suite `--case` selections.

The focused regression set passed 67 tests. Native default-entry checks at
`/data/home/ang.gao/development/ws-timing-20261102-r16/default-entry` completed
the four examples with the finite adapters disabled. GELU and Sum retained
126.7032036458077 us and 43.63539435386268 us, respectively, and generated
their report bundles and Perfetto traces. GEMM and GQA produced pending
reports with no latency: their P1/P2 diagnostics, coordinate inventory and
relation normalization were clear, and symbolic workload allocation completed;
backend periodic template construction remains pending. These checks establish
default-route isolation and ordinary-path stability, not completed WS timing.

Additional targeted checks are tracked separately. Conv1D exposed unmapped
coordinate axes; Shared Expert exposed unmapped axes and six workload partition
issues. These are retained as projection diagnostics rather than triggering
finite main-loop expansion. Persistent GQA checks were still running when
this checkpoint was recorded.

## Compact conversion checkpoint (2026-11-02)

`ws_projection/periodic.py` consumes the existing event families, relation
domains and numeric binding. It merges disjoint slot variants only when actor,
operation semantics and storage facts agree. It binds the sum of their actual
work divided by the retained trip count. Differing numeric quantities therefore
do not determine dependency equivalence. Barrier flips retain all contributors;
their folded domains and the domains of periodic edges are checked explicitly.

`ws_projection/dispatch.py` contracts only comparison heads identified by P1's
slot-selector records and the structure's condition-use identity. Contraction
intersects the intermediate event coordinate domains before joining edges.
This restores the previous tile-level dispatch abstraction: selector comparisons
are control-only and are not charged as arithmetic work. Ordinary comparisons
remain operations. The report preserves the excluded records and their edge
projection audit.

The common `PipelinePlan` carries optional one-time preparation and finalization
pipelines. P3 assembles them with existing Sequence and Loop nodes, each executing
once around the periodic body. This is an explicit sequential-boundary model;
it does not claim cross-region overlap. There is no WS-specific Program binding.
In particular, these fields do not authorize treating GQA's peeled QK or drained
PV as unrelated globally sequential work.

Native GEMM at `ws-timing-20261102-r26/compact/gemm` retains 128 body iterations,
with 30 body operations and 79 event edges after common completion projection.
The per-round matrix work is 2,097,152 FLOPs; the two TMA inputs each carry
16,384 bytes. Preparation and finalization each execute once. The finite mapper
is replaced with an exception in this validation run. JSON, HTML, CSV and Perfetto
outputs are generated through the common route.

The resulting 2,990.919558 microseconds is a candidate timing, **not an accuracy
acceptance result**. The periodic search reports `search_complete=False`: its
selected initiation interval is 0.720775289 microseconds, versus a resource lower
bound of 0.339032450 and a recurrence lower bound of 0.300566681 microseconds.
The public search status and bounds are now included in JSON and HTML reports.
No WS-specific solver settings have been introduced.

The initial implementation passed independent code review and 62 native focused
tests. A subsequent regression test covers the actual split condition/domains
structure used by selector heads. The resulting 63 native focused tests passed.
Final four-example checks at `ws-timing-20261102-r27/examples` confirmed the
GEMM result above, GQA pending without latency, and unchanged GELU/Sum results
of 126.7032036458077 and 43.63539435386268 microseconds. Each analyzed table's
digest matches the detached table reported to the user. These checks validate
the current conversion scope, not complete WS coverage or timing accuracy.
Incremental independent review passed with 26 focused tests. A detached-table
reanalysis at `ws-timing-20261102-r28/reports` reproduced GEMM/GELU/Sum timing
and verified the final report changes: the HTML summary flags incomplete search,
the compact scheduling summary omits duplicate witnesses, and Perfetto metadata
retains the projection assumptions.

## GQA boundary conversion and identification

The existing P2 facts support this event-coordinate correspondence, separately
for each consumer actor:

| Source event | Logical coordinate |
| --- | --- |
| Producer K/V copy(k) | k, covering [0,64) |
| Peeled QK | 0 |
| Body QK(k) | k, covering [1,64) |
| Body PV(k) | k-1, covering [0,63) |
| Drained PV | 63 |

This requires an event-specific mapping rather than one offset for an entire
role axis. Existing P2 relations can then be rebased with
`distance' = distance + target_offset - source_offset`. No protocol reanalysis
or main-loop expansion is required. The mapping must retain actor issue order
and window offsets: the backend uses windows when constructing resource-order
edges, even when explicit P2 launch edges already retain the issue order.

Independent source review also found that the old reroll was not lossless. It
matched GEMM signatures, discarded the peeled/drained regions and increased the
body count. The first softmax uses `logsum=ss`; subsequent iterations use
`logsum*alpha+ss`, and include additional alpha-update operations. Those regions
cannot all be declared operation-equivalent. The user approved the uniform-body
approximation with actual per-operation execution counts averaged into workload
and an explicit boundary-approximation report. This approval does not authorize
guessing which source operations belong to the peeled or drained round. Until
the identification and conversion are implemented, GQA remains pending without
a complete latency result.

Matching must be bounded by the corresponding QK/PV anchors and existing
definitions. In particular, the multiplication before drained PV must not be
confused with final normalization after `alpha=1/logsum`. They have similar
operation and buffer signatures but different definitions and placement.

### Boundary identification contract

Identify the logical stage and its coordinates before averaging work. Source
position before or after a role loop identifies candidates only; it does not
establish that a candidate is a peeled or drained invocation.

1. Retain each role's published loop interval and event domains. Normalize the
   already resolved access and protocol coordinates to the common logical round.
   In this example QK covers [1,N), whereas body PV covers [0,N-1).
2. Match candidate boundary tile operations by actor, operation semantics,
   input/output storage and views, dimensions and types. Require agreement with
   the existing ready/consume protocol association and its generation-to-round
   mapping. Physical slot or parity alone is insufficient: both repeat. Free
   slot release relations must not be mistaken for same-round data readiness.
3. Check that the candidate fills the corresponding missing boundary coordinate:
   QK(0) or PV(N-1), without duplicate ownership. P2 first_active/last_active
   markers help check execution boundaries but do not alone identify the logical
   stage. Do not assign every once event to round zero.
4. Use the matched tile anchors and existing definition/use and issue relations
   to delimit the associated boundary computation. Preserve unrelated
   initialization, normalization and stores as one-time operations. Do not
   greedily match all operations with equal buffer signatures across the role.
5. Produce an explicit table containing original event, actor, source position,
   canonical stage, coordinate mapping, boundary classification and referenced
   P2 relations. Apply the approved uniform-body approximation only after this
   ownership table is established. Retain the differences between first-round
   specialized arithmetic and the regular body in the workload/report ledger.

Ambiguous association is a local conversion finding, not a fabricated stage
mapping or a new kernel-wide semantic refusal. Test the mapping with unrelated
prefix/suffix operations, final normalization sharing buffer/op signatures,
multiple consumer actors, and repeated slot/parity values. Verification must
check mapped event identities and coordinates, not just report completion.

## GEMM comparison with the legacy example (diagnosis only)

The user requested comparison before further production changes. Experiments
below modify detached Program copies only. No production binding, dependency or
solver policy was changed. `tools/compare_gemm_binding.py` reproduces the checks.

Both routes use TileSight `75428c41b7a1127497151a3db4316a1223d342cf`, H200 SXM
microbenchmark parameters, and identical example configuration and kernel files.
The kernel source-file SHA-256 is
`534c696e3362865468041fd8a623f1866e87b3100d11e3c570212420eedd3927`.
The original legacy estimate, 1399.525955 us, uses two resident CTAs; its
single-residency result is the appropriate comparison for the staged route.

| Experiment | Kernel time (us) | Main II (us) | Search complete |
| --- | ---: | ---: | --- |
| Legacy, residency one | 1765.156983 | 0.419202823 | Yes |
| Staged, residency one | 2990.919558 | 0.720775289 | No |
| Staged: zero the eight integer control costs/resources; preserve nodes and dependencies | 1764.870114 | 0.419115710 | Yes |
| Staged: reverse launch axes only | 2990.919560 | 0.720775289 | No |
| Staged: contract zero-duration endpoints only | 2990.919558 | 0.720775289 | No |
| Staged: scale integer work to 0.001, retain CUDA resource participation, reverse launch axes | 2977.503481 | 0.717499879 | No |

Sixteen extra topology proposals and a separate increase from beam width 64 / 120
orders per resource to 128 / 240 did not improve the full-cost result. These are
diagnostic experiments, not recommendations to alter default search settings.

### Confirmed launch-coordinate defect

Official `KernelBuilder.work_axes` reverses the input CUDA grid because the public
contract places the fastest axis last. The new common Launch binder passes
`blockIdx.x, blockIdx.y, blockIdx.z` directly. As a result, the A/B cache reuse
patterns are exchanged. Reversing axes in the experiment restores their intended
roles, while barely changing total time in this symmetric example. It is a
genuine common binding defect, but does not explain the large latency difference.

### Explicit relations versus resource scheduling

The checked macro-operation relations agree: A/B completion gates GEMM, A starts
before B starts, GEMM recurrence has distance one, and shared-slot reuse has
distance three. No distance-one/two GEMM-completion gate was found on the next
producer load. Tensor work, TMA byte counts and tensor service time also agree.

However, the staged body introduces eight integer CUDA operations (slot/phase
and counter arithmetic) that the old tile-level body did not cost. Their impact
is not explained by their own small arithmetic time: reducing that time by a
factor of 1000 leaves most of the discrepancy. Nor does removing zero-duration
endpoints fix it.

The captured backend witness confirms all 30 phase window offsets are zero.
Its CUDA cyclic order returns from the consumer's final increment to the next
producer's slot computation with distance one. Together with the TMA and GEMM
paths, this creates a resource cycle spanning almost the entire computation.
In the actual witness its delay is:

`0.249599485 + 0.169516225 + 0.298380890 + 3 * 0.001092896 = 0.720775288 us`.

These terms are A service before B, B completion, GEMM completion, and three
integer service intervals. The sum matches the selected II. The loop-closing
edge comes from CUDA resource arbitration, not a newly inferred data/barrier
edge directly serializing producer and consumer.

For zero-offset users of one resource, a positive-delay same-round path
`a(k) -> b(k)` forces every feasible cyclic resource order to place a before b.
The return path then reaches `a(k+1)`, giving a lower bound from that whole path,
even as the control arithmetic tends to zero. Thus incomplete search is not, by
itself, an adequate explanation or remedy. The control-cost abstraction and its
resource-window representation require discussion before changing production.

The zero-cost result is only 0.0163% below the old single-residency result, but
this is evidence about the checked core constraints, not proof that the full
new binding is correct. It does not excuse the axis defect or resolve the
control-resource representation. Independent review confirmed these limits.

Raw comparisons are preserved under `ws-timing-20261102-r30/comparison` and
`ws-timing-20261102-r31/comparison` on tileops-jp; the latter also contains
`resource-witness.json`. Changes remain diagnostic pending discussion.

### Open question: cross-actor resource-window placement (2026-11-02)

Status update (2026-11-06): deferred for author discussion as TS-05 in
[TileSight backend open questions](tilesight-backend-open-questions.md).
The experiments below are historical evidence, not pending authorization to
tune production resource windows.

The explicit dependency table does not contain `op_28 -> op_38, distance=1`.
TileSight `_resource_constraints` generates it as the CUDA resource order's
last-to-first edge. The current common binder supplies empty actor sequences
and no resource orders, so all backend window offsets default to zero.
The operations use independent producer/consumer counters; this is resource
arbitration, not inferred value flow between those counters.

An isolated fixed-order test retains all phase latencies and explicit dependency
values: reducing CUDA service to 0.001 gives II 0.718591682 us (baseline
0.720775289 us); removing only the generated CUDA return edge gives
0.419115710 us. This establishes that edge's effect, not permission to remove
resource exclusion. The earlier zero-cost Sync experiment preserved explicit
dependency endpoints/distances, but removed CUDA participation and hence the
generated resource edges; it did not preserve the full scheduling constraints.

Next test: use public Program/Pipeline ResourceOrder sequences with explicit
window offsets, keeping all work, timings, explicit dependencies and resources.
Hold the captured resource order fixed, compare zero placement with producer
offsets 1 and 2 versus consumer offset 0, and call public analyze. These are
manual experimental placements for the three-slot GEMM, not an automatic rule
or a production fix. Validate the returned resource occupancy and dependency
constraints and record failure if any placement is infeasible. Do not equate
a fixed-order successful solve with globally optimal scheduling.

### Experiment result and rejected integration direction

The public Program/analyze experiment (`tools/compare_gemm_windows.py`, remote
`ws-timing-20261102-r36/window-comparison`) retained all operation costs, explicit
dependencies and resource reservations. Uniform producer offsets 1/2 reduced
II to 0.553444856 us, but did not recover the old result. An operation-level
window placing the consumer's previous increment before its current preparation,
with an explicit CUDA resource order, produced II 0.419115710 us and kernel time
1764.975032 us. The returned witness passed dependency and resource-overlap
checks. This establishes a better feasible schedule under the current model;
it does not establish global optimality or a general construction method.

The user rejected manually tuned windows as an integration strategy. Do not
promote this placement or search for kernel-specific tuned constants in the
frontend. The experiment is diagnostic only; production binding is unchanged.
Empty window inputs must not automatically be classified as missing wiring:
the frontend must provide program semantics, whereas freely selectable schedule
placement belongs to the scheduler. The remaining open question is whether
TileSight can derive/search such cross-iteration resource interleavings from
the supplied dependencies and capacities, or whether the backend currently
requires a fixed window and needs a general capability extension. No automatic
window algorithm or backend modification has been approved by this experiment.

### Accepted interim abstraction: dependency-only control arithmetic

The user accepted ignoring the execution cost/resource reservation of pure
bookkeeping arithmetic while preserving its explicit dependencies. This is
not permission to ignore all operations other than copy/GEMM. Numeric tensor
computation, including softmax, elementwise arithmetic, reduction and SFU work,
must remain costed. Actor/participant information remains available during
dependency construction. Do not remove resource edges from the solver or split
the shared CUDA capacity into independent per-actor capacities.

The checked GEMM body has eight relevant scalar events: each role computes
`gi % 3`, `gi % 6`, the resulting `// 3`, and `gi + 1`. These correspond to the
source slot, phase and loop-counter bookkeeping. The current diagnostic IDs
are producer 38/40/2/8 and consumer 17/19/20/28; IDs and kernel names must not
become production classification rules. Existing slot-selector projection
does not yet classify this entire backward slice. General classification
must follow value uses, distinguish control/address/protocol uses from numeric
data uses, and keep mixed-use or unclassified arithmetic costed. The approved
policy is implemented below; the manual window experiment remains diagnostic only.

### Implemented control-cost policy (2026-11-02)

`workload/control_costs.py` consumes the existing query index and marks pure
integer bookkeeping with `cost_policy=dependency_only_integer_bookkeeping`.
It follows definition identities, alias bindings and loop alternatives with
finite graph closure. Address, structural condition, loop-bound and known
protocol-parameter demands are separate from numeric/unknown value demands.
Mixed uses, unclassified calls, pointer/view escapes and tensor-derived
arithmetic remain costed. Structural join conditions do not become numeric
operands merely because the selected arm writes tensor data; their unknown
data origins still propagate to the joined value. Numeric Select remains a
value expression with ordinary value operands.

The workload quantities remain intact. The common Program binder alone maps
marked operations to public `Sync(Timing(0.))`, with no resource reservations.
Operation IDs, actors and explicit dependency endpoints/events/distances are
preserved. The report retains both the source cost-policy attribute and a
binding assumption. No backend resource constraint or window is patched.

Native verification: `ws-timing-20261102-r43` on tileops-jp, backend revision
`75428c41b7a1127497151a3db4316a1223d342cf`. The 78 selected tests passed,
including mixed numeric use, data-dependent predicates, definition identity,
selected condition heads, bitwise phase arithmetic and view/pointer escapes.
Independent code review passed after fixing the two mixed-use counterexamples.

Four-example results at residency 1:

- GEMM: 2990.919558 us before the policy, 1764.800168 us after; the previous
  legacy comparison was 1765.156983 us. Eight loop-body control arithmetic
  events and two pure thread-condition comparisons are now zero cost.
- GELU: unchanged at 126.703204 us; Sum: unchanged at 43.635394 us.
- GQA: unchanged pending role-window alignment; no claim of timing completion.

`control-verification.json` in that remote run records the table comparison.
All scheduling fields, accesses, quantities and explicit dependencies match
after excluding the deliberate cost-policy attribute. Unmarked public
primitives compare equal; marked primitives retain IDs/actors and use zero
timing. Report run identities, unordered inventory order and the embedded
projection ledger prevent byte-for-byte report equality and are not semantic
regressions. The shared-event workload ownership issues are still separate.

### Scope correction: WS only

The user clarified that this interim cost abstraction applies only inside WS.
The initial implementation in `24d6b5a` classified the common workload path;
unchanged GELU/Sum results alone did not establish the intended scope boundary.
The production entry now supplies only the existing WS ownership inventory
(role operations and common operations) as eligible source IDs. Without WS,
classification is not invoked. Full definition-use tracing remains available
to detect mixed numeric uses, but ordinary operations cannot receive the mark.
The common backend binder remains shared; there is no WS-specific API route.

Native run `ws-timing-20261102-r44`: 26 focused tests passed, including an
ordinary-structure counterexample with otherwise eligible control arithmetic.
Independent scope review passed. All four example statuses and timings match
r43 exactly, including GEMM 1764.800168 us and the existing GQA pending status.

### GQA continuation: general boundary-to-template alignment

Do not implement the proposed raw interval-intersection shortcut. Source role
intervals are not a proof that all boundary events can finish before/after the
other actors' recurring work. Keep source scheduling coordinates distinct from
the data-tile coordinate: GQA's body QK uses tile k while body PV uses tile k-1.
The recurring relations already express this skew and must not be zeroed or
shifted merely to equalize role loop minima.

The next implementation belongs entirely in `ws_projection`, before the common
PipelinePlan output. P3 and Program/analyze retain their single interfaces.

1. Inventory recurring event families and boundary candidates by actor, existing
   access facts, typed operation semantics, source placement and P2 relations.
   Classify prologue/epilogue only after this association, not by global DFS order.
2. Use ready/consume relations to anchor boundary tile invocations to a recurrent
   family and an actual missing coordinate. Require agreement of operand storage,
   geometry, dtype and operation flags; a repeated physical slot alone is not a
   logical round. Preserve signed relative distances in source scheduling axes.
3. Associate the surrounding boundary computations using their definition/use
   links and ordering relative to those anchors. Distinguish drained accumulation
   from subsequent output normalization even when both multiply the same buffers.
   Unknown or ambiguous associations are reported with candidates and references.
4. Construct the approved regular-body timing approximation. Preserve every
   source invocation in a workload allocation ledger; average each operation's
   actual total onto its template count. Do not silently discard first-round
   special arithmetic, multiply totals again, or average protocol thresholds.
5. Check every lifted relation and all remaining preparation/finalization edges.
   A backward cross-region relation prevents sequential placement; it must not
   be hidden by deleting the check. Report finite-boundary approximation separately
   from genuine unresolved semantics. Do not unroll the main loop.

Acceptance is event-level: QK(0), QK(1..N-1), PV(0..N-2), PV(N-1), P preparation
and read/reuse relationships, both consumer actors, initial barrier contributions,
and unmodified output normalization must be accounted for. Check quantity totals,
all mapped relation distances, table/backend input, and only then latency. GEMM,
GELU and Sum are regression controls; the current GQA diagnosis remains explicit
until these checks pass. No kernel-name dispatch or manually tuned resource window.

Plan-review refinements: keep `schedule_round` separate from `data_tile_round`;
changing the former requires distance rebasing, changing the latter does not.
RAW/definition uses identify boundary values; WAR/WAW/launch relations only
validate ordering and must not grow the boundary computation's ownership slice.
Retirement waits match by the retired operation, including the first QK wait(0)
versus regular QK wait(1). Scalar matching must include expression operands and
reaching value definitions, rather than `periodic.signature()` alone. One-time
initialization and final normalization retain their own workload. The approved
regular-body approximation must record shortened activation domains explicitly;
it must not silently disable interval validation for all WS projections.

### Boundary-coordinate association checkpoint

**Superseded 2026-11-03:** the report-only association experiment below is
retired by the contract reconciliation at the end of this document. Native
r46 artifacts and commit `23801d2` retain the experiment for inspection.

`ws_projection/boundary_alignment.py` now consumes the existing P2 relation
families and operation facts. Unequal role windows expose the association in
`periodic_conversion.boundary_alignment`; this checkpoint does not yet produce
a schedulable periodic body. `role_window_alignment_pending` remains visible.
No workload, P2 dependency, P3 interface or backend resource window is changed.

The GQA probe identifies both consumers' QK startup at source scheduling round
0 / data round 0, and PV drain at source scheduling round 64 / data round 63.
Together with the 63 recurring invocations, each tile family accounts for 64
invocations. There are 42 coordinate/value/protocol association candidates.
The first QK retirement wait(0) associates with the regular QK retirement
wait(1) through the retired operation. Final normalization stays outside this
candidate slice in the checked source. No kernel-name dispatch is used.

Independent review corrections implemented in this checkpoint:

- Recover local RAW reasons from the original P2 boundary/ordinary records;
  the normalized `boundary` label alone does not identify value flow.
- Preserve each expression path for each actor cell; do not overwrite shards.
- Compose control-path coordinate pairs with their finite domain intersection.
  Ready waits and tile operations retain their own scheduling coordinates.
- Remove conflicting shared-wait associations from the confirmed map and retain
  the alternatives in the report; do not silently replace one with another.
- Exclude statically disjoint address ranges using offsets and strides, including
  noninjective views. Symbolic region checks remain explicit `pending_checks`.
- Use the retirement relation's coordinate offset for the associated wait.

This checkpoint is **not** completion of GQA timing. Address-range overlap is
not region equivalence; matching expression shape is not a proof of identical
reaching definitions. In particular, symbolically indexed physical accesses
still need their existing slot facts connected to this mapping. The two startup
`logsum = ss` stores differ from the regular update expression and are retained
as unmatched candidates. Arrival/release and flip mappings, finite activation
domains, per-operation work allocation and all remaining cross-region edges
still need to be consumed before enabling the periodic product. The current
source-order slice protects the checked normalization example but does not
claim to solve arbitrary moved normalization or multiple loop components.

The current anchor inventory covers GEMM anchors and one adjacent peeled/drained
round. Multiple peeled rounds and other anchor families are not claimed here.
`tools/validate_ws_boundary_alignment.py` exports source/template identities,
actors, expressions, both coordinates, relation evidence and pending checks;
its assertions verify the coordinate checkpoint, not a latency result.

Validation: native `ws-timing-20261102-r46`, 28 focused tests passed. Independent
review accepted this report-only checkpoint. Four-example comparison against
r44 passed: GEMM 1764.800168 us, GELU 126.703204 us and Sum 43.635394 us remain
unchanged; GQA remains pending without execution failure. The native run retains
`boundary-verification.json` and `examples/*/report.json` for inspection.

### 2026-11-03: contract reconciliation and retirement plan

The conversion must consume solved P2 facts, not add another dependency/value
parser. The previous `boundary_alignment` experiment walked control predecessors,
rebuilt expression links, tested address overlap and grew RAW slices. These are
not a thin output adapter. Remove that experiment from the production path and
remove its implementation-specific tests/probe; retain its archived findings.
Do not replace it with another inference layer under a different name.

| Consumer needs | Existing source | Classification and action |
| --- | --- | --- |
| Operation and workload identity | `WSDependencyPlan.events` → `Endpoint.source_work_ref`; `EventWork` | Already available; direct identity binding |
| Actor / participant cell | `ThreadEvent.participants`, `partition_kind` | Already available; preserve each independent event |
| Main loop coordinate and active domain | `rounds`, `event_domains`, normalized relation domains | Already available; no loop expansion |
| Issue/completion endpoint and relative rounds | `relations`, `boundaries`, `protocol_relations`; `ProjectedRelation` | Already available; translate the given pairs, no dependency traversal |
| RAW/WAR/WAW and interpretation/evidence | `GuardedEdge.edge.reasons`, `BoundaryEdge.reasons` | Computed but lost during normalization; forward as provenance metadata |
| Barrier object, slot, threshold, generation and retirement | `flips`, `barrier_result`, `protocol_relations`, `initial_satisfactions` | Already available; refer to those records, do not rediscover them from addresses or call names |
| Per-event work and source totals | `workload_binding.original` or `bind_symbolic_work`; `EventWork` | Already available; keep the allocation ledger and its conservation checks |
| Same-source slot variants | `TemplateCandidate.families`, source identity, member domains | Already available as an inventory; compact using existing compatible-operation binding |
| Different-source peeled/drained operation → recurring template | No explicit mapping in the current `WSDependencyPlan` | Not merely a missing exported field. This remains a conversion decision; the previous 42 candidates were not a completed upstream product |
| Schedule-coordinate offset for each compact template | Source coordinate maps exist; per-template rebasing is not supplied | Convert only under an explicit template map; preserve `d' = d + target_offset - source_offset` |
| Common `PipelinePlan` and P3 ownership | `pipeline_output.assembly` already forwards `TimingProjection` | Existing common entry; no new WS/Persistent entry needed |

Implement this bounded cleanup first:

1. Preserve reason tuples on `RelationFamily` and `ProjectedRelation`, forwarding
   metadata through the normalizer/projector. Keep reason *categories*, numeric
   domains, event identities, edge counts and distances unchanged. Synthetic
   selector-elimination edges combine provenance from both source relations.
   These records retain the source relation ref, validity index and original
   reasons. A composed edge containing RAW provenance is not thereby a direct
   RAW edge; its own reason category remains `selector_control_projection`.
2. Remove the automatic unequal-window association call, its product field,
   `boundary_alignment.py`, its dedicated tests and validation probe. The
   original unresolved conversion report remains; no fake executable body.
3. Test that finite/ordinary reasons survive, protocol labels remain intact,
   and selector projection preserves metadata. Recheck the four examples
   against r46. GQA staying pending is expected; it is not timing completion.
4. Independently review the cleanup. Keep the next implementation narrowly
   focused on an explicit source-event → template/coordinate/work-allocation
   map and consumption of existing P2 relations. Do not resurrect symbolic
   address analysis, expression ancestry or barrier discovery in the adapter.

This is a correction of scope, not a claim that every remaining conversion is
already solved upstream. Final GQA acceptance still requires a schedulable
common PipelinePlan, source-work conservation, relationship checks and timing.

Cleanup validation: native `ws-timing-20261102-r47`, 25 focused tests passed.
The same two WS plans were processed by the archived r46 and current normalizer,
coordinate projector and selector projection. After removing only the new
provenance field, all 952 normalized families, 952 projected relations and 211
selector outputs were identical, including endpoints, event types, domains,
distances and counts. `relation-equivalence.json` records these comparisons.
Four examples matched r46: GEMM 1764.800168 us, GELU 126.703204 us, Sum 43.635394 us;
GQA remains pending without execution failure. Independent design and code
reviews passed. The pre-existing protocol-only candidate report in
`TemplateCandidate.projected_relations` still uses its original `reason/ref`;
the new provenance field is wired through the normalized conversion chain.

### Superseded: compact template binding implementation

Use a finite binding table: `(source_event, template_event, region,
source_coordinate_offset, once_coordinate, basis)`. It does not contain newly
inferred dependencies. The common projector substitutes endpoint identities and
uses the supplied coordinate offsets to rebase the existing paired domains.

For the supported peeled/drained pattern, each role has one active recurring
loop. Select the regular body as the template. Match tile anchors by existing
typed operation, actor, operand storage/geometry and operation flags. Use source
structure only to delimit the prefix ending at the loop and the suffix ending at
the drained tile plus its already-associated retirement/release operations.
Final numeric normalization after that suffix stays one-time. This is the
approved regular-body boundary approximation, not a claim of instruction-level
equivalence of the peeled source.

- Within those delimited regions, bind uniquely compatible existing operation
  records. Scalar comparisons may use the existing expression-identity utility
  with corresponding element-axis variables; no definition/RAW traversal.
- Bind protocol operations by the existing P2 protocol-action barrier identities
  and participant cells. Match group waits using existing retirement relations.
  Do not infer barrier identity from address expressions or neighboring calls.
- Preserve unmatched operations in a selected boundary region as distinct
  weighted boundary operations; do not discard their cost or source identity.
- Derive template count and offset from the recurring domain plus the associated
  adjacent boundary coordinate. Keep ordinary source coordinates unchanged until
  this explicit per-template rebasing step. An operation without a peeled/drained
  counterpart retains its source offset and actual per-operation total workload.
- Bind quantities as the sum of source-event totals divided by template count;
  initialization/finalization remain one-time. Do not scale protocol thresholds.
- Keep a per-relation audit including original domains, endpoint mapping, rebased
  distance, and any regular-body finite-boundary approximation. Preserve same-
  template positive-distance relations. Do not silently remove contradictory
  same-round self dependencies or backward region edges.

Retain the existing equal-window conversion for regression stability. The new
binding path handles the supported unequal-window pattern, feeding the same
PeriodicProduct/PipelinePlan/P3 chain. No kernel-name dispatch, main-loop
expansion, tuned resource window, or independent WS backend is introduced.
Review before implementation; afterwards verify source work, boundary placement,
mapped relations and the four examples before interpreting the GQA timing.

Review refinements: prefix begins at the peeled tile and its existing matched
protocol operations, never at the start of the role; earlier initialization
stays one-time. Boundary coordinates come from P2 `protocol_actions` affine
generation/occurrence pairs for the same full barrier key, action kind,
threshold and participant cell. All applicable pairs must agree. Source order
delimits a region but does not assign its round. Unmatched operations *within*
that chosen region remain separate weighted periodic nodes, with their original
activation and count recorded as an approximation. All other operations stay
one-time. Each template has its own offset; conflicting matches remain findings.

### Authoritative correction: only C is periodic (2026-11-03)

User decision: guarantee the recurring C body only. Keep A initialization and B
peeled preparation before it, and D drain and E normalization afterwards, with
sequential region composition through the existing common Program interface.
No boundary-operation equivalence matching, peeled/drained workload averaging,
or QK/PV coordinate shifts. In C, QK(k) and PV(k-1) retain the same SOURCE
iteration k; data/barrier dependencies already express the prior-tile use.

Retire the uncommitted template_binding/template_relations experiment and its
tests. Restore strict finite-domain checks. Keep the committed P2 normalization,
provenance, slot-family grouping, source work ownership and common P3 interface.

For different role loop bounds, partition existing solved occurrence domains
without enumerating the main loop. The joint recurring interval is their
intersection. In the current GQA, producer k=[0,64), consumer k=[1,64): C is
[1,64), 63 rounds; producer k=0 stays in the preparation region alongside B.
Each source event can have a preparation/body/drain slice. A slice keeps its
actor, source identity, original coordinate and work ownership. This is region
partitioning, not re-identification of barrier protocols or operation variants.
Initially support one occurrence per boundary slice; larger peeled regions
remain explicit pending findings instead of expansion or collapsed work.

Partition existing paired relations at the SAME pair index when either endpoint
crosses a region boundary; preserve provenance and signed distance in C.
One-time source events remain one-time using their existing placement. Flips
use their existing projected coordinates, not newly inferred generations.
Relations crossing regions are recorded as boundary state transfers, not added
as scheduling constraints or refusal checks: the user explicitly requires
Sequence completion between regions. Incorrect source placement is corrected
at the placement layer rather than diagnosed as a serial scheduling conflict.
Within each region preserve actor and synchronization relations; "sequential"
does not mean serializing whole WS roles or deleting their handshake.

Bind per-slice work by the original invocation quantities and resolved domain
measure. C totals/count yield the original per-invocation work for uniform
families; no B/D contribution is merged into C. Check conservation against all
original event work and verify full finite-domain coverage for C relations and
flips. Report cuts, slice ownership, original/partitioned relations and region
placement so the change can be inspected without interpreting a latency.

Acceptance: independent plan review first; then implement and test source-domain
partitioning (including huge counts without enumeration, cross-boundary pairs,
work conservation, and unequal role bounds). Native GQA must show 63 C rounds,
two QK and two PV recurring operations, separate initial/peeled/drain/final work,
no template-coordinate rebasing. Verify concrete barrier/data relations, then
run four examples and independent code review. If backend scheduling fails,
capture the exact region and constraint before changing anything further.

Entry-state clarification: skipping source round 0 does not reset buffers or
barriers. The cut retains all pre -> C paired relations as entry records, all
initial satisfactions already solved by P2, and C -> post exit records. In GQA,
P(0), V(0), logsum/sm/alpha state and the completed initial protocol generations
are supplied by pre. C still uses source k=1..63, so its logical index t obeys
k=t+1. Relative distances are translation invariant; slot/parity relations are
already resolved in P2 at source k and must not be recomputed starting at zero.
Per-slot flips are grouped by their recurring peers; a boundary drain consumer
does not create a different recurring protocol identity.

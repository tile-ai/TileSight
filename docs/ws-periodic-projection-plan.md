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

## GQA boundary conversion: remaining contract decision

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
cannot all be declared operation-equivalent. A uniform-body approximation with
explicit per-operation workload accounting is awaiting a contract decision.
Until that decision and its implementation, GQA remains a pending conversion,
with no reported complete latency.

Matching must be bounded by the corresponding QK/PV anchors and existing
definitions. In particular, the multiplication before drained PV must not be
confused with final normalization after `alpha=1/logsum`. They have similar
operation and buffer signatures but different definitions and placement.

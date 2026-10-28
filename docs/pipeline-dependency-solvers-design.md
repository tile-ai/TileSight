# Separate loop and straight-line dependency solvers

The current P3 checkpoints are specified in the
[two-part P3 plan](region-composition-plan.md): independently reportable region
partitioning first, then segment analysis and recursive composition. P2 decisions
and validation history below remain unchanged.

Status: independently reviewed and approved on 2026-10-27. P2 Serial selection
is implemented; P3 remains a separate milestone. The subsequent operation and
protocol extensions, validation and residual findings are recorded in
[P2 Serial operation semantics](p2-serial-semantics-plan.md).
The shared-solver draft is retired by user decision: P2 and P3 have independent
semantic inference flows. No optional-axis solver, mode-switching base class or
shared forward dependency engine is introduced.

## Processing flow

```text
P1 normalized structure and operation facts
  -> P2 selects and analyzes basic loops
       explicit Pipelined first
       innermost temporal Serial outside explicit Pipelined second
  -> P3 recursively composes the remaining tree
       analyzed child loops remain atomic items
       maximal loop-free segments use P3's own straight-line solver
  -> bind work/events -> Program -> analyze
```

P3 does not call P2 or create synthetic P1 results. P2 does not require P3 output.
Both consume existing facts, with distinct input and result contracts. Their
results can project to the same backend event/dependency schema without sharing
how those relations are inferred.

## P2: real-loop dependency analysis

P2 retains its existing loop-local approach: bind operation facts, derive
same-round memory/scalar/issuer/synchronization relations, then close relative-
round relations. A real loop domain and axis identity are required. Even when
trip count is zero or one, it remains a real-loop input; in those cases no
executed cross-round edge is generated. Unknown counts do not mean one trip.

Candidate selection prioritizes explicit Pipelined regions and retains their
P1 segments, effective domains and authorized full/cap16 expansion. Their inner
Serial loops are not separate candidates. A deferred explicit region or WS
region prevents fallback selection of its descendants.

Outside explicit regions, select innermost temporal Serial loops. Their bodies
contain no child temporal loops, including already analyzed Pipeline loops.
Element/participant domains are not temporal candidates. Promotion to an
analysis Pipeline does not imply compiler software pipelining, new buffer
versions, extra stages or implicit waits.

Do not extract or rewrite P2 solely to make it reusable by P3. Keep the reviewed
same-round/closure implementation where suitable and change candidate ownership
and input binding only as needed for the new selection scope.

## P3: straight-line dependency analysis and outer composition

P3 recursively processes child structures and treats analyzed loops as atomic
items. Each enclosing sequence is split into child-loop items and maximal
eligible loop-free operation segments. Deferred structures and unsupported
composition boundaries end a segment. Preserve the repetition tree rather than
flattening nested loops into a single execution.

P3's segment solver has its own forward traversal, access state, issuer state,
explicit synchronization interpretation and edge generation. It analyzes the
whole segment, including nonadjacent dependencies. It never closes cross-round
relations or creates a synthetic iteration variable. For example, an outer
coordinate j may parameterize a segment's addresses; j does not become that
segment's pipeline axis.

Retain statement/expression groups and their real value relations; do not impose
left-to-right issue order on unordered operands. Preserve parallel participant
or unresolved guarded alternatives when present, rather than sequencing them
by visitation order. Local semantic gaps remain reportable partial results.

At emission only, a successfully represented straight-line segment may become
`Loop(trip_count=1, body=Pipeline(...))`. Validate native single-trip behavior
before adopting this representation; the segment solver itself has no Loop.

P3 also owns recursive boundary summaries and inter-item relations. These are
separate from its segment-local inference. Source launch/completion constraints
remain distinct from stronger outer Sequence serialization. P3 does not reopen
P2's internals to resolve a boundary requirement.

## Contracts

Illustrative signatures, not new upstream APIs:

```python
# P2-owned, real loop required; existing implementation may keep its public name.
analyze_loop_dependencies(problem: LoopInput) -> LoopDependencyResult

# P3-owned, no iteration argument or cross-round mode.
analyze_segment_dependencies(problem: SegmentInput) -> SegmentDependencyResult
```

| Contract | Required content |
| --- | --- |
| LoopInput | Input/scope identity; explicit_pipelined or innermost_serial origin; loop domain/axis; single-round body; instance, access, scalar, issuer and synchronization facts |
| SegmentInput | Input/segment identity; loop-free body; original instance and context facts; relevant outer parameters; external value/protocol requirements |
| LoopDependencyResult | Same-round and relative-round event relations, domain-qualified effects, incoming requirements, pending async state, treatments and diagnostics |
| SegmentDependencyResult | Segment-local event relations (distance zero when emitted), boundary effects, incoming requirements, pending async state, treatments and diagnostics |

Keep one analysis ownership map shared as a product between passes. It separates
loop body instances, header/local instances with execution placement, outer
instances, deferred and inactive membership. New Serial selection must not
filter solely on P1 `instance.pipeline_id`. P3 uses the resulting map to ensure
body, header and segment instances each have one execution owner. Parent effect
summaries are references to that execution, not duplicate execution owners.

Header/once-only operations are not every-round body work. A zero-trip body does
not delete header or other once-only evaluations. If placement is missing from
the producer's facts, record that gap rather than guessing from tuple order.

Both inputs explicitly retain a coordinate environment: original symbol roles,
effective domains, exact bindings, protected axes and established equivalences.
Use existing structured-expression query facts/services without re-extracting
source structure. Thread coordinates cannot be canceled as though all issuers
were identical. Source/occurrence/instance IDs are not replaced by printed names.

## Reuse boundary

| May be shared | Must remain independently implemented |
| --- | --- |
| Immutable operation/access/issuer facts and provenance records | Region traversal that derives dependency semantics |
| Typed expression queries and simplification | Dependency frontier updates and write/read state transitions |
| Pure region overlap/containment/subtraction queries | Selection of dependency sources and event kinds |
| Event/diagnostic record schemas and mechanical deduplication | Queue/barrier interpretation and completion-state transitions |
| Report rendering and backend constructors | Loop closure versus straight-line inference |

A pure geometry helper answers a region question; it must not choose a producer
or add an edge. Sharing generic containers does not justify sharing semantic
state-update methods. The source-level async mechanism inventory is a common
specification/probe checklist, not a mandatory shared protocol interpreter.

## Conservative handling and asynchronous state

Each solver owns the decisions appropriate to its domain. P2 retains reviewed
relative-round assumptions. P3 handles known direction with uncertain overlap,
possible boundary effects and partial issuer knowledge without inventing
iteration distances. Both retain assumption reasons/output references and keep
handled assumptions separate from pending diagnostics. No global admission gate.

Boundary effects distinguish may-read, may-write and must-overwrite. A region
union cannot erase incoming reads merely because a later write touches the same
addresses. Retain first-round initialization needs and pending source effects.

Unknown queue state is not an empty queue. P2 runs before P3, so a supported
protocol may export typed entry requirements and a relative transfer product;
P3 binds/composes that product without re-parsing or re-solving the loop. Until
such a transfer is implemented and probed, retain the local pending requirement.
P3's segment solver independently interprets its own internal protocol events.
A data completion edge, loop exit or backend Sequence is not an observed source
wait and cannot discharge pending asynchronous state.

## Package boundaries

```text
semantics/scheduling_plan/
    pipeline_selection.py      # P2 candidate selection over the P1 tree
    pipeline_analysis.py       # P2 ownership/orchestration
    pipeline_relations.py      # P2 same-round inference
    pipeline_closure.py         # P2 relative-round orchestration
    pipeline_recurrence.py      # P2 recurrence rules
    composition/
        contracts.py           # P3 segment and composition products
        compose.py             # P3 recursion and segmentation
        segment_analysis.py    # independent segment dependency solver
        segment_state.py       # P3-local inference state
        boundaries.py          # child-region boundary summaries
        policy.py              # P3-local conservative treatment
        reporting.py           # P3 stage report
```

Do not add a `pipeline_solver/` shared inference package. Keep existing P2
modules unless a concrete maintenance need justifies moving them. Introduce
further P3 files only as implementation size warrants, not one file per rule.

## Implementation and validation checkpoints

1. Independently review this replacement plan. The shared-solver extraction
   approval no longer authorizes that superseded implementation.
2. Extend P2 selection/ownership for innermost temporal Serial loops. Preserve
   the original 34 scopes' event identities, kinds/distances, effects and
   treatment records; separately report newly eligible scopes. Test explicit
   priority, deferred ownership, sibling/nested loops, element domains and
   zero/one-trip real loops. Do not expand protocol support implicitly.
3. Review and implement P3 segmentation and its independent single-execution
   solver. Test nonadjacent RAW, WAR/WAW, partial writes, issuer overlap,
   expression ordering, conditional/parallel alternatives and pending async.
   Verify no call to P2 inference and no synthetic loop axis or cross-round edge.
4. Integrate recursive boundary composition and reporting. Preserve original
   tree ownership, ordinary loop counts and separate source/model completion.
5. Review each checkpoint's code, run the four primary examples first, then
   elementwise smoke and the fixed catalog. WS remains explicitly deferred where
   unsupported; stage reports do not claim full latency. After scanning summarize
   gaps and assumptions without hotfixes, discuss revisions, and commit reviewed
   checkpoints as appropriate.
6. Review native single-trip Program behavior and operation/work/event binding
   separately, then connect analyze and model/joint reports. Occupancy refinement,
   broad async/WS expansion and TopK optimization remain separate work.

## P2 Serial selection contract

P2 selects an explicit `pipeline_loop` before inspecting its descendants. Outside
that ownership, it selects a leaf temporal `serial_loop` only when its original
For kind is `SERIAL`. An enclosing loop with a temporal-loop or deferred-region
descendant is not a leaf candidate. Excluded subtrees do not contribute executed
loops. Deferred and WS subtrees remain opaque to selection; independent siblings
remain eligible.

Selection consumes P1 classification. It does not invoke the legacy element-loop
classifier: current structure capture classifies ordinary `SERIAL` as temporal,
including pointwise Serial bodies. `PARALLEL`, `VECTORIZED`, explicitly classified
element domains and `UNROLLED` are not newly promoted by this change.

Each selected scope records `origin` (`explicit_pipelined` or
`innermost_serial`) and a `ScopeBinding`. Body instance IDs and outside instance
IDs form a disjoint, exhaustive partition. Any instance registered at the loop
header belongs to the surrounding structure and is also referenced as a header
instance, rather than being executed once per body iteration. P1 instances and
their original annotation-based `pipeline_id` fields are immutable.

The current upstream operation inventory does not register For-bound expressions
as tile operations. Header ownership tests therefore include an explicit product
fixture; they do not establish upstream header-operation extraction. Symbolic
Serial bounds use the existing P2 domain diagnostics. This extension introduces
neither a second coordinate parser nor new asynchronous protocol rules.

## Serial selection validation

The independently reviewed implementation was validated on the frozen
`p2-serial-20261027-r1` snapshot under
`/data/home/ang.gao/development/`. TileOps is pinned to
`ec7637d9bc886aceb861a4c99782ac9b42c614cf` and TileSight to
`75428c41b7a1127497151a3db4316a1223d342cf`.

- Native targeted regression: **279 passed** (8.02 seconds).
- GEMM, GQA, GELU, Sum and the explicit-pipelined GEMM variant: existing model
  estimates and source coverage unchanged; P2 stage bundles generated.
- Elementwise smoke: `abs-regcopy-bf16-67108864` completed the P2/report path.
- Frozen catalog: **273 cases**, 841.22 seconds of scan time (850.45 seconds
  including final worker bookkeeping); 252 P2 executions, 15 capture failures,
  6 build failures and zero report failures. Failure case identities and stages
  are unchanged from the prior frozen scan.
- **222 scopes**: the previous 34 explicit scopes plus **188 Serial scopes in
  87 cases**. Some of these cases already contained an explicit scope. Cases
  with at least one analyzed scope increased from 29 to 113.
- Case outcomes: 18 without reported P2 diagnostics or assumptions, 80 with
  adopted assumptions, 10 with unresolved P2 diagnostics, and 5 containing both
  analyzed and deferred regions. Another 31 have only deferred WS regions and
  108 have no applicable loop scope.

Read-only acceptance verifies frozen source hashes, catalog identities,
JSON/Markdown/HTML/CSV consistency, exhaustive/disjoint operation ownership,
scope bindings, edge identity uniqueness and endpoint references. The original
34 scope reports match after normalizing unordered collections and unstable
object addresses. Existing opaque `EqualOp` representations expose only object
addresses: their internal expressions cannot be compared from these reports.
The audit records this limitation rather than claiming full semantic equality.
No P1 report changes were observed under the same normalization.

The stage scan does not run P3, emit a new Program, or establish new-path kernel
latency. Existing example model regression and new P2 stage validation are
separate checks. Reports and read-only audit scripts remain in the frozen
snapshot (`scan/`, `acceptance-audit.json`, `serial-delta.json`,
`validation-state.json`).

### Remaining diagnostics from newly covered Serial scopes

These are recorded for subsequent design discussion; no post-scan product
hotfix was applied.

| Cases | Unresolved P2 semantics |
|---|---|
| `argmax-cta-f16-8192x8192`, `argmin-cta-f16-8192x8192`, `fused-add-rmsnorm-f16-8192x8192`, `prod-row-f16-8192x8192`, `moe-fused-topk` | Completion semantics of `tl.shfl_xor_sync` |
| `cumprod-row-f16-8192x8192`, `cumsum-row-f16-8192x8192` | Completion semantics of `tl.shfl_up_sync` |
| `moe-align-count` | Completion semantics of `tirx.tvm_warp_shuffle_up` |
| `gdn-prefill-recompute-w-u-from-A-bthd-tl-s8192` | `tirx.ptx_wait_group` mechanism/participant interpretation |
| `topk-selector` | `tirx.tvm_storage_sync` interpretation, unresolved iteration domains, and operand evaluation order for `tl.atomic_add_ret_elem_op` |

WS conversion remains explicitly deferred. It is distinct from these ten local
diagnostic cases and is not silently analyzed through a Serial fallback.

# Common Region and assembly boundary

The objective is a reusable S1-S7-to-Program path. Examples are its first
acceptance cases, not dispatch keys or alternative binding implementations.
The accepted predecessor is `1796007`; its WS occurrence graph is still an
internal S6 product, not a public assembly input.

## Information ownership

| Consumer | Input fields | Output / responsibility |
| --- | --- | --- |
| S6 WS output adapter | `WSInputs.graph_analysis.domains/relations`, `projection_analysis.domains/relations/main_loop_refs/serial_sections`, solved protocol entry/exit evidence, source `Event` records | Common `Region`, `Event`, `Constraint` and sequence/loop placements. Preserve a source-domain projection ledger. No new protocol, address or condition inference. |
| S7 structure adapter | `DependencyPlan.structure`, referenced `Region.kind/axis/events/constraints/boundary` | Detached sequence, outer Loop, and Pipeline records. A main Region is opaque to its parent. No access to `DependencyPlan.preparations`. |
| S7 operation adapter | `Event.operation_ref/source_operation_ref`, frozen `Operation.semantics/operands/result_specs`; operand addresses and resolved values from S3/S4 | Backend-neutral operation kind, dtype, operand and transfer metadata. No original IR walk or Query. |
| S7 work adapter | `Event.work_profile_refs/work_allocation/inner_iterations`, S5 profile quantity, integrand, domains and supported restrictions | Numeric per-emitted-operation quantities. Evaluate the frozen formula only. Preserve source attribution and approximation records. Never reconstruct guards, participant domains or work rules. |
| S7 launch adapter | S3/S4 selected coordinate and launch facts; S1 storage allocation metadata | Detached launch grid, thread extent and static storage facts. No CTA selection or runtime dispatch. |
| Common operation normalization | Detached operation and dependency table | Existing transfer/cast decomposition and edge rewrites. Preserve identities, launch/done semantics and work ownership. |
| Program binding | Closed `AnalyzableProgramTable` | Existing primitive constructors, Pipeline/Loop/Sequence/Launch/Program and public `analyze`. No frontend Module, WS detection, semantic query or case-name handling. |

S7 may read frozen S1-S5 facts through explicit references. It must not call
their parsers or run S3/S4 again. A missing numeric quantity blocks only the
primitive that needs it; an address/control endpoint does not acquire a
workload requirement merely because it has no numeric profile.

## Typed collective and warp-MMA cost consumption

S5 and S6 contracts are unchanged. S7 applies the existing S6 allocation to
each referenced S5 profile, then detaches its quantity and cost metadata.
Neither the call's `handle` result type nor a packed fragment pointer's dtype
describes the arithmetic precision.

| Frozen quantity | S7 consumption | Deliberately not recomputed |
| --- | --- | --- |
| Collective `warp_reduction_count`, `dtype`, `reduction_operator`, `component_index` | One typed scalar cost per reducer component, using the approved hardware-reduction approximation | Participant count, reduction stages, repetitions |
| Collective shared `read_bytes`/`write_bytes`, `transfer_role` | Explicit register/shared transfer costs | Buffer shape, internal synchronization, shuffle instructions |
| Collective local result writes; warp-MMA local fragment reads/writes | Preserve in the work-consumption ledger, with no separate register bandwidth cost | Source loads already represented as other operations |
| Warp-MMA `flops`/`integer_ops`, `mma_shape`, `mma_precisions` | Tensor `GemmComputeSpec` with the allocated work in `assigned_flops`; instruction precision supplies the cost dtype | FLOPs from allocation shape, thread multiplication, actor shares |

The detached draft uses `collective_work` and `matrix_work` families; the
closed output still uses the existing scalar, transfer, and GEMM primitives.
Warpgroup matrix assembly retains its existing path. Each consumed quantity
retains its profile reference, amount, component and disposition in the source
ledger. Only a missing descriptor required for that particular cost produces
a requirement; there is no generic access-exactness check.

Collective arithmetic and shared traffic are serialized as cost components,
without reconstructing a hardware shuffle/barrier graph. This approximation
is recorded as `hardware_collective_serial_cost_components_no_internal_sync`.
The common decomposition adapter maps every original start endpoint to the
first component, retains the original ID as the completion endpoint, and keeps
external dependency event kinds and iteration distances unchanged. Allocation
is applied before decomposition and is never applied again to these components.

## Exact read sets and recursion boundaries

The predecessor's functionality is the migration baseline. The work is to
replace its source-product adapters, not to design another scheduler or another
WS backend. The following is the allowed read set of each new adapter.

| Adapter | Authoritative fields | Traversal limit | Fields produced |
| --- | --- | --- | --- |
| Structure | S6 `DependencyPlan.structure.kind/items/region_ref/axis`; referenced `Region.kind/axis/events/constraints` | Recurse through the S6 placement tree. Stop structural recursion at a `region` reference; enumerate its already solved events and constraints without visiting source children. | Detached `Region.kind/children/pipeline/trip_count/coordinate_ref`, `Pipeline.operations/dependencies` |
| Event identity and actor | S6 `Event.event_id/operation_ref/source_operation_ref/participants` | One lookup per emitted event; no search for a source operation by occurrence string, name, or file. | Detached `Operation.instance_id/source_id/actor`, source-to-emitted ID ledger |
| Primitive metadata | Referenced S1 operation `semantics/result_specs`, S3/S4 operand `resolved_value/address/attribution`, referenced storage/view metadata | Read referenced records only. No operand expression traversal into definitions, no memory-value tracing, no condition simplification. | Detached `Operation.family/name/dtype/attributes/accesses` |
| Work binding | S6 `Event.work_profile_refs/work_allocation/inner_iterations`; referenced S5 `quantity/per_round_exprs/axis_views/domains/integrand` | Evaluate an explicitly requested, already prepared quantity view and allocation. Do not traverse the source tree or reconstruct the profile's predicate. | Detached `Quantity.metric/unit/value/basis`, work ownership and approximation ledger |
| Launch | Frozen launch/coordinate facts from S3/S4, S1 declared allocations | Read launch axes and allocations once. Do not select another CTA or use an operation's participant set as the CTA launch size. | `Launch.grid/threads/shared_bytes` |
| Normalization and backend | Detached `ProgramTable`, then closed `AnalyzableProgramTable` | Recurse only through detached regions; use primitive-specific metadata. | Primitive graph, public `Program`, `analyze` result |

`Region.origin` and `DependencyPlan.preparations` are diagnostic provenance,
not dispatch keys. In particular, the assembly read set excludes WS actor
streams, barrier ledgers, slot families, generation observations and protocol
coordinate solvers. Those records must already have been consumed by S6 when
it publishes events, constraints and boundary facts.

An S6 placement tree with a still-ambiguous multi-child branch is not silently
converted to Sequence. S6 owns thread-group topology and the solved placement;
S7 copies that result. Empty regions and zero-trip loops can be omitted as
empty execution, with their source placement retained in the ledger. An
unknown trip count is different: its numeric value is required by Loop and
must remain a specific assembly requirement.

### Launch-wide cache geometry

Before S4 binds a representative CTA, each global operand retains S3's address
fact and coordinate domains in `Operand.launch_access`. This is an immutable
cache-only view. `Operand.address` continues to describe the selected execution
scenario for dependency and work consumers; it must not be used to infer reuse
between all launch CTAs after those coordinates have become constants.

S7 consumes this frozen geometry with S6 event bindings and enclosing axes.
The shared `semantics.cache_geometry` proof checks affine, disjoint tile maps,
bounds and injective layouts. It performs no definition query. Exact inner
instances may substitute their coordinates; cap16 aggregates and varying slot
bindings must not use the first instance as the cache identity. Unchanged source
domains may map to the common periodic axis; averaged or shifted domains retain
the byte-only fallback until an exact coordinate map is available.

The detached `Access.projection/cache_identity` feeds the existing
`CacheAccessSpec` and `TileAccess` translation. Tile volume must equal allocated
transfer work before using the descriptor. Failure of a cache proof records a
local reason and uses `assume_miss`; it does not block dependencies or workload.
This also retains the existing limitations on cross-view/cross-loop reuse and
cache-line alignment. Cache policy, residency and scheduling remain unchanged.

### Work quantity view, not a second workload analysis

The binding request must identify both its source profile and the domain it
represents. These are different quantities:

* A segment event consumes its once-per-segment quantity.
* An event in a recurring Region consumes a per-Region-round quantity. S5's
  `axis_views[axis_id].mean` is already normalized over that source axis; it
  must not be divided again or multiplied by the Region's trip count.
* An inner full/cap16 instance additionally consumes S6's exact-coordinate
  restriction or aggregate share. The share applies once to that allocated
  quantity, not again to the original tile shape or participant count.
* A finite prefix/suffix or folded slot family needs an explicit source-domain
  allocation from S6. If this requires evaluating a restricted frozen S5
  formula, use the S5 profile evaluator. Do not rerun `ProfileBuilder.prepare`,
  `Query`, participant analysis, or representative selection in assembly.

Outer serial-loop repetition belongs to the enclosing detached Loop. Its
extent must not also be absorbed into each inner event's cost. A source total
is therefore not an interchangeable fallback for a missing per-round view.
The source axis-to-Region mapping and any required normalization denominator
belong in the allocation supplied by S6, rather than being guessed from WS
roles or operation names in S7.

### Dependency and boundary consumption

Copy `Constraint.source/source_event/target/target_event/distance` verbatim,
apart from the explicit event ID translation. Preserve reasons and assumptions
in the audit ledger. Do not add issue-order edges from dictionary order or
reconstruct read/write dependencies from detached accesses. The existing
backend emitter already uses `Actor(sequence=())` and explicit dependencies.

S6 must account for solved cross-region async links before exporting the
assembly contract: links either remain within an exported Region, or are
covered by an explicit sequential completion boundary. The assembly adapter
must not drop `async_protocol.links` merely because they are stored separately,
nor re-solve copy/commit/wait matching. Entry barrier/buffer state and skipped
round zero likewise remain S6 responsibilities; S7 only places the resulting
finite and recurring regions.

`dependency.assembly_boundary` publishes one `assembly_coverage` disposition
per async link. It compares shared enclosing serial-loop coordinates before
lexical placement; an independent pair of overlapping ranges is not a zipped
pair of equal iterations. Within a Pipeline, coverage requires matching
endpoints, event phases **and distance**. S7 only checks that these references
and dispositions exist; it does not re-prove protocol order.

Checks at this boundary concern reference integrity and fields actually needed
by the selected primitive. They are not another semantic admission pass. A
symbolic address does not block an arithmetic primitive that only needs its
numeric work; a dependency-only endpoint does not require byte counts or MNK.

## Common S6 output

Both ordinary and WS solvers export the same Region contract. A Region owns
its event IDs and constraints. Source operation identity, actor membership,
context, work references and execution allocation remain separate fields.
Every constraint names start/done endpoints and a signed distance in the
Region's explicit axis. Assembly does not calculate that distance again.

The WS adapter must complete these transformations before publishing a Region:

1. Consume the already established prefix/core/suffix domain partition. Outer
   sequential boundaries complete their retained operations; only the core is
   projected to a recurring Pipeline. Auxiliary loops remain structural loops.
2. Group only proved equivalent source-operation variants. Disjoint slot
   variants may share a template after domain coverage is proved. Concurrent
   or repeated inner operations must not be folded as mutually exclusive
   variants. Preserve full/cap16 allocation records.
3. Map paired source coordinates to common Region coordinates. Keep finite
   entry/drain evidence outside recurring constraints. In particular, a
   skipped round zero must consume the established barrier/buffer entry state.
4. Preserve the named-barrier arrival/release distinction. Internal protocol
   endpoints own no additional work. Any selector/control contraction must
   compose at the same intermediate occurrence and retain its audit trail;
   sparse domains or operation names alone are not zero-cost evidence.
5. Export work ownership once. Thread views of independent scalar work may
   partition its already established domain; a collective/GEMM is not divided
   merely because another analysis has two actors. Average workload never
   supplies barrier credits, slot identity or dependency distances.

Requirements remain specific to the missing output fact. The preparation
record is retained for reports and debugging, but there is no S7 fallback that
reinterprets it. No main-loop finite expansion or hand-tuned actor window is
introduced to obtain timing.

### Projection evidence and control costs

Event coverage and dependency coverage are separate proofs. Dense operation
families do not authorize promoting alternating dependency directions to every
round. Relations with the same endpoints and distance may use a conservative
start/done envelope; the combined occurrence cover is checked separately.
A sparse direct same-round relation need not become a new periodic edge if an
already closed same-round path implies it. Such coverage is recorded in the
projection ledger. Dense-interior extrapolation and event envelopes are rejected
if their projected graph contains a nonpositive-distance cycle. This last check
is intentionally conservative and is not a resource scheduler.

S5 owns the explicit WS integer-bookkeeping cost policy. It uses frozen
expression references, versioned definitions and operand read effects to form
control and numerical demand slices. Address demand is distinct from the value
read through that address. Numerical/unknown demand vetoes omission, including
a private counter copied to an output buffer. The policy preserves the original
quantity formulas as provenance and publishes `dependency_only`; S6/S7 cannot
independently discard a quantified instruction. Ordinary operations retain
their existing cost policy.

## Reuse from the previous implementation

The existing `semantics/model_facts.py` and detached program-table contracts
remain suitable interchange records. Existing operation graph normalization,
tile-work closing, `program_binding/operations.py`, `program_binding/regions.py`
and `program_binding/analysis.py` are the preferred downstream implementation.

The old `finalize_structure` and `build_program_draft` consume old P3 products;
their traversal/assembly rules are references, not callable parsers for the new
Module. New adapters translate common Regions and frozen operation facts into
the detached table. WS template/coordinate and selector-contraction algorithms
are also references; their old P1/P2 object dependencies must not cross into S7.

The source review gives the following concrete reuse split:

| Existing implementation | Treatment |
| --- | --- |
| `semantics/model_facts.py` and `composition/program_table/contracts.py` | Reuse detached records and serialization. No parallel WS table type. |
| `composition/program_table/structure.py:finalize_structure` | Port Sequence/Loop/Pipeline placement rules to the S6 placement tree. Do not retain reads of old `layout.pipeline_output.execution`, P1/P2 plans, or the `external_work_owner_not_preceding` search. Source ownership is resolved by S6. |
| `composition/program_table/finalize.py:build_program_draft` | Replace old-product joins with the explicit event/source/profile references above. Do not call the old parser to fill absent new facts. |
| `composition/program_table/normalize.py:normalize_program` | Reuse operation decomposition, dependency endpoint rewrites, tile-work binding and table closure over detached inputs. Supply already-closed quantities when S5/S6 has closed them; do not enable a second thread-count calculation as a fallback. |
| `semantics/program_binding/operations.py` and `regions.py` | Reuse primitive emission and public Pipeline/Loop/Sequence construction. Preserve empty automatic read/write flow and explicit actor constraints. |
| `semantics/program_binding/analysis.py:analyze_table` | Reuse the public Program/analyze entry, options and reporting IDs. |
| `analysis.py:reanalyze_bound` | Reuse the identical bound Program for runtime/joint contexts after the new table has completed baseline analysis. Do not introduce another frontend route for joint analysis. |

Reuse is checked at the detached-table boundary: equal normalized operations,
constraints, loop counts and launch facts must reach the same existing emitter.
An old/new latency difference is investigated in these inputs before changing
backend settings. Reusing the old implementation does not authorize carrying
old source-IR queries or downstream WS-specific inference into the new adapter.

## Implementation and acceptance order

1. Complete common Region export and verify source occurrence, work ownership,
   constraint distance, and finite boundary accounting independently of timing.
2. Add one ordinary/WS-neutral S7 structure and operation/work adapter.
3. Reuse detached operation normalization and Program/analyze binding.
4. Run GELU, Sum, GEMM, GQA (and the additional pipelined GEMM example) through
   the same public entry. Check quantities and dependencies against established
   witnesses before comparing latency with the old path.
5. Run broader directed cases for contract coverage. Retain unrelated S5/S6
   gaps for subsequent work; do not hide them or create example-only routes.

Acceptance requires a detached-table round trip, valid event endpoints and
signed distances, no downstream WS parser access, finite workload conservation,
and an actual Program/analyze result. Merely generating a report or invoking
the backend is not completion.

## Current verification and remaining limits

The implementation is available through `frontend.assembly.assemble(module)`
after S6, and `frontend.assembly.analyze(module, ts, arch)` uses the existing
public backend entry. `tools/frontend_s3_scan.py --stop-after S7` exercises the
same path for either pinned catalog and examples. The compiler target and
backend architecture are separate arguments. Frontend and detached-table
reports are saved before backend execution, so an analyze failure does not
erase successful stage evidence.

All five example tables now close and return latency through the same
Program/analyze path. GQA returns 595.593 microseconds on H200_SXM. Its earlier
resource-ordering failure was an assembly error: finite prefix/suffix regions
were emitted as one-round Pipelines even though S6 had serialized their events.
Changing only these two regions to Sequence, with every operation, cost and
core dependency retained, made the same backend invocation succeed. No search
settings, actor windows or zero-cost-node removal were used.

S6 now exports an explicit `execution_mode`: `dependency_graph` for a scheduled
operation graph and `sequence` for deliberately serialized finite regions.
S7 translates that field mechanically; it does not infer the mode from WS
provenance, case names or a trip count of one. Finite Sequence regions may retain
a Loop(1) wrapper, which has no periodic body.

The legal structural nesting is an ordinary serial Loop around a Sequence of
finite regions and Loop(N, Pipeline(operations)) nodes. A Pipeline contains only
operation actors and dependency edges, never another Loop or Pipeline. Both
detached-table validators reject children on operation-region leaves, and S7
rejects child placements attached to a common Region reference. Previously such
children could be silently ignored by the emitter. These are structural handoff
checks, not new semantic admission gates.

The updated CPU-only frontend and assembly regression has 624 passing tests.
Independent review passed, and all five saved example tables pass the stricter
structural validation. The boundary correction has direct WS-export coverage, malformed-placement and
nested-leaf rejection tests, and an emitter test preserving a legal serial outer
loop around a periodic core. Frozen-input assembly, source-work conservation,
cap16 allocation and actor partitioning remain part of the regression suite.

The matched old/new GQA core audit found identical minimum iteration distances
for 3,600 start/done endpoint pairs. All 436 new core constraints have distances
0/1/2 and an acyclic zero-distance graph. This supports the assembly diagnosis;
it does not establish complete source-semantic equivalence or numerical parity
with the previous model, particularly for arithmetic decomposition and caching.

Auxiliary WS serial sections still carry a specific S6 output requirement.
The new transfer adapter currently supplies byte traffic without tagged cache
projection, using the established explicit missing-traffic policy; parity with
the predecessor's cache-aware latency is not claimed. These limitations must
remain visible when expanding directed coverage beyond the examples.

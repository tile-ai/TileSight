# Common Region and assembly boundary

## Declared-resource residency contract (2026-11-25)

Residency is a launch resource model, not another dependency or workload pass.
Its first implementation estimates occupancy from declared allocations. It does
not predict NVCC register allocation, spills, dynamic shared-memory carveout,
or measured active warps. In particular, an incomplete resource declaration
must never be interpreted as zero resource consumption.

### Authoritative producers

* S1 records allocation declarations, their storage identities, scope, shape,
  dtype, allocation context and ownership basis. Allocation declarations, not
  whichever access/view was encountered first, establish size. Views sharing
  one storage do not add another allocation; distinct allocations are not
  aliased without explicit evidence.
* S3 resolves declared sizes and ownership through its existing query tools.
  S4 may specialize those expressions with the selected scenario. Neither pass
  computes residency or reads target capacity. The source declaration remains
  provenance. A retained-loop-dependent size stays unresolved for this model;
  averaging execution counts is not averaging simultaneous allocation.
* S5 remains responsible only for work. S6 remains responsible for events and
  dependencies. Neither multiplies or partitions launch storage when creating
  scheduling replicas, slot variants, actor fragments or cap16 events.
* S7 reads resolved allocation facts and physical launch facts, producing a
  detached resource inventory once per launch. It does not invoke Query or
  reconstruct allocation ownership from operation work quantities.
* Capture's final dynamic-shared launch amount is retained separately as a
  lowered fact. It is not added to the planned shared allocation total: those
  quantities commonly describe the same storage at different compilation
  stages. This first model prices planned declarations consistently; final
  dynamic bytes are reported for comparison, not mixed with planned static
  bytes or treated as a complete compiler resource report.

### Detached interface

Extend `Launch` with an optional typed `resources` record, serialized in both
draft and closed Program tables and included in their digest. Existing
`shared_bytes` remains a compatibility/reporting field, not a second summand.
Old payloads with no resource inventory mean unavailable, never empty/exact.

```text
LaunchResources
  allocations[]
    allocation_id, storage_ref
    storage_kind                 smem / tmem / register
    ownership_basis              cta_tile / private_thread / cluster
    elements, element_bytes, owners
    bytes_per_cta                numeric or unavailable
    status, reason, origin
  declared_shared_bytes
  declared_tmem_bytes
  declared_register_bytes_proxy
  lowered_dynamic_shared_bytes  optional comparison fact
  threads_per_cta, cluster_dims
  completeness_by_resource
  assumptions[]

ResidencyDecision
  resident_ctas_per_sm
  mode                         declared_resources / explicit / fallback / measured
  per_resource_limits
  binding_resources
  unchecked_limits
  resource_basis, architecture_basis, assumptions
```

Register fragments use their already collective tile size once. Proven private
arrays multiply their local declared size by their allocation owner count,
not by the operation execution count. Without a closed private owner domain,
the full CTA is an explicit ownership overestimate when that bound is valid.
The declared register byte proxy sums distinct allocations as simultaneously
live; it does not infer lifetime reuse, packing, instruction temporaries or
spills. It is not a physical register count or a guaranteed hardware bound.
`set_max_nreg` is retained as a control/limit observation, not silently converted
to actual usage or averaged across WS actors in this first implementation.

### Common estimator and backend boundary

Place one estimator at the detached Program binding boundary. It consumes only
`LaunchResources`, resolved architecture limits and an optional positive integer
override. No operation graph traversal or schedule search is permitted. Both
native TileSight search and event-timeline scheduling use its one decision.

For each modeled resource use the floor of capacity divided by its per-CTA
allocation; the result is the minimum of block, thread/warp, declared SMEM,
TMEM and register-proxy limits. Zero known allocation adds no limit. Unknown
required declaration or unsupported cluster accounting uses residency 1 with
an explicit fallback reason, without blocking dependency or workload output.
Compiler-created registers, allocation granularity, dynamic register
redistribution and runtime carveout remain reported model limitations. A known
over-capacity allocation must be reported as such, not claimed to fit at 1.

Scheduling capacities belong to one target-resource profile, separate from
microbenchmark throughput values. Resolve it consistently for the estimator
and backend; do not change a third-party checkout. For SM90, the documented
32 blocks and 64 warps per SM supersede the currently observed backend default
of 24 blocks. Source: NVIDIA's
[Hopper occupancy guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#occupancy).
Do not extrapolate this profile to other compute capabilities or learn it from
the NCU observation of a particular case.

The estimator uses the neutral resource table directly. Calling legacy
`residency.solve` on the current Program with empty allocations incorrectly
returns its architectural block ceiling. Recreating buffer use/liveness graphs
solely to invoke that function is outside this change. Its existing legacy
callers remain unchanged; shared scalar capacity arithmetic can be factored out
where the input meanings are identical.

The public option is `residency=None` for automatic declared-resource estimation
or a positive integer for explicit modeling. Apply the resolved integer to
`Launch.residency` before cache analysis and scheduling. Explicit values retain
their provenance and reported resource conflicts. The Program and table are
then frozen for subsequent joint analysis.

### Joint analysis and reporting

Joint evaluation starts from `baseline.residency`, including clock-only and
traffic-only steps. A complete NCU occupancy ceiling may replace that value
through the existing Context override; an incomplete observation preserves the
baseline. Neither path reparses the kernel or rebuilds Program. Replace all
hard-coded baseline residency values in joint records and profile serialization.
Report static modeled limits separately from NCU limits and achieved occupancy.
Do not use measured kernel duration to select residency.

### Implementation and acceptance order

1. Add resource/decision records, payload round-trip and provenance tests.
2. Publish allocation sizes and ownership; bind the S7 resource inventory.
3. Resolve target resource limits, implement numeric estimation and wire both
   backends. Keep unavailable-resource cases explicitly reportable.
4. Fix joint/profile consumers and add automatic/explicit/fallback tests.
5. Test allocation/view deduplication, per-thread versus collective counts,
   loop/cap16/actor replication invariance, missing versus zero fields and
   independent resource ceilings. Assert no dependency or work changes.
6. Run all five examples on the event path, representative native-backend cases,
   and joint evaluation with the saved observations. Static counts need not
   equal NCU counts: e.g. GEMM can be limited to 2 by declared shared memory while
   physical register/carveout effects limit the measured launch to 1.
7. Run the fixed new-library catalog after targeted checks pass, honoring
   existing timeout/fallback/exclusion policies. Compare requirements, latency
   availability and resource explanations; changed latency alone is not a
   regression criterion for this deliberate model change.

### First implementation acceptance

The launch resource inventory is produced by S1/S3/S4 and detached in S7.
`semantics/program_binding/residency.py` owns the numeric estimate; neither S5
nor S6 has a residency rule. The frontend API and CLI support automatic and
explicit counts. Reports expose unresolved capacities, over-capacity cases,
resource ceilings and approximation provenance. Legacy tables with no inventory
retain their residency-one fallback and original backend resource profile.

Targeted verification on H200: 89 allocation/assembly/cache tests, 106
S3/S4/CLI/input-layout tests, 10 joint-interface tests and 2 runtime-scan tests.
All five example work tables and dependency edge sets match the previous
cache-reuse implementation. Native-backend Sum/GELU/GEMM and event-timeline
examples consume identical residency decisions. Existing real NCU observations
associate successfully with all five example Programs; joint analysis reuses
those Programs without parsing or emitting them again.

| Example | Declared CTA/SM | Model microseconds | NCU-limit CTA/SM | Joint microseconds |
| --- | ---: | ---: | ---: | ---: |
| GEMM | 2 | 1436.779 | 1 | 2142.032 |
| Pipelined GEMM | 2 | 1535.917 | 1 | 2282.943 |
| GELU | 16 | 688.720 | 12 | 673.789 |
| Sum | 3 | 45.071 | 6 | 56.899 |
| GQA | 1 | 556.059 | 1 | 503.045 |

These numbers validate wiring and declared-resource behavior, not prediction
accuracy. The full fixed-catalog model/NCU/joint scan is recorded separately
outside the source tree.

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

S5 owns `ws_protocol_bookkeeping_cost_omitted/v2` and
`condition_cost_omitted/v2`. Condition-only omission applies equally to ordinary
and WS operations; protocol bookkeeping omission remains restricted to WS.
It consumes frozen expression references,
versioned definitions and operand roles; it does not query S6 protocol closure
or evaluate loop states to decide whether a condition has a performance cost.

| Terminal use | S5 cost treatment |
| --- | --- |
| Synchronization operands, barrier slot/phase, compiler pipeline phase annotation | Eligible integer bookkeeping with established provenance |
| Branch or while predicate, including actor selection and slot selection | Pure integer/Boolean condition chain has no performance cost, even when its value is unknown |
| Predicate of a retained lazy data selection | Control input only; distinct from the selection's numerical payloads |
| Shared tile leading index explicitly bound to the same barrier index by a tile copy, with singleton leading region extent | Eligible slot bookkeeping, restricted to immutable coordinate expressions and that storage |
| Other data addresses, gather/scatter indexing, loop geometry and numerical payloads | Retain normal quantities |
| Mixed condition/protocol and data use, or an unknown consumer | Retain normal quantities; classification adds no requirement |

The condition policy only omits registered pure scalar integer/Boolean
arithmetic. Memory reads, floating point computation, effectful operations and
unknown calls retain their own costs, even when their results feed a predicate.
A numerical use of a predicate result (for example, writing a mask) also vetoes
omission. No condition, execution domain or dependency is removed. Loop bounds
remain work-domain inputs; this policy does not change iteration counting.

S5 also owns the explicit `tile_invariant_integer_per_thread/v1` work
approximation. It admits resolved pure scalar integer expressions whose operands
depend only on known execution coordinates outside the Parallel logical domain.
It does not merge source operations. For each temporal instance, priced work is
capped at the known participant count before temporal averaging. A scale on the
original integrand preserves inactive logical coordinates and inactive rounds.
The literal source integrand and policy evidence remain available for audit.
S6 can reapply this frozen arithmetic policy after changing a model formula;
it must not reuse the earlier scenario's priced count. Symbolic or unsupported
domains retain literal work with an explicit disposition. S7 forwards the
resulting quantities and policy metadata without classifying operands again.

The bookkeeping policy additionally requires proven provenance. Address demand
is distinct from the contents read through that address; a private counter
copied to an output remains priced. Matching a slot uses symbol identities and
expression structure, never buffer names or textual equality of mutable loads.

Both policies preserve original local quantity formulas in `policy_dispositions`
and publish `dependency_only`. The default frontend summary exposes
`work_cost_policies`, counting active operations per policy even when the
detailed module is omitted. S6 retains identities and dependencies; S7
consumes the disposition without reclassifying costs. Operations that require
work but lack a rule remain unresolved: missing support is not a cost policy.
Ordinary-path operations retain their existing policy. These are explicit
performance approximations, not emulation of NVCC elimination, fusion or code
motion.

Validation includes protocol counters with versioned definitions, numerical
escapes, coordinate-only data bounds, slot/phase and shared slot bindings,
GroupConv3D element address generation, and both pinned TileOps catalogs.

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

### Optional implementation cost facts

The capture of a kernel may provide native-identity compiler facts from the
same lowering: shared-read thread/index maps at LayoutInference and proven
cp.async source storage at LowerTileOp. These are optional inputs to S5, passed
through the same S3 module contract by ordinary profiling and catalog scans.
They do not create execution events or authorize another lowering for joint
analysis. Native expressions and identities travel together through S4.

S5 owns eligibility, semantic work and explicit work approximations. A shared
read may additionally carry bank-service demand, separate from payload bytes;
a global read may carry its proved completion class. S6 may reprice an abstracted
model using the frozen S5 policy, but must invalidate scenario-specific layout,
range or averaging proofs when their premises change. S7 forwards these facts
into detached primitive fields without consulting compiler IR or recomputing
work. Missing optional evidence retains the existing cost model.

Program binding applies architecture costs through public TileSight contracts:
integer issue units, transfer `latency_extra_s`, and service-equivalent shared
traffic in `Context.traffic_assumptions`. Payload, global-memory traffic,
resource service and completion latency remain distinct quantities. The same
bound Program and cost rules serve original TileSight search and event timeline
analysis, including joint reanalysis with measured clocks and residency.
Versioned assumptions are included in reports; no kernel-name coefficients or
backend patches are used. See `calibration.md` for policy evidence and limits.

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

# Post-P3 tile-work binding

Status: implemented and independently code-reviewed, 2026-11-04. Targeted
regression and four milestone examples pass; full-catalog reconciliation is
running separately.

## Objective

Add one source-independent primitive-binding pass after P3 and before the
closed ProgramTable boundary:

```text
workload/P1 closed instance work -------------+
P2 closed/averaged operation work ------------+--> P3/post-P3 structure normalization
P3 operation identities and actors -----------+                     |
final access projection ----------------------+                     v
                                                   tile-work binding
                                                          |
                                                          v
                                               PrimitiveOperation side table
                                                          |
P3 root, pipelines and launch ----------------------------+
                                                          v
                                               AnalyzableProgramTable
                                                          |
                                               mechanical TileSight binding
```

The pass closes the primitive representation attached to each retained P3
operation. All numeric quantities entering this pass already describe one P3
operation instance and include their applicable logical/physical counting
domain and instance weight. Tile-work binding never multiplies them by P3
participants, P3 execution domains or structural Loop trip counts.

The pass does not change the P3 region tree, Pipeline membership, operation
identity, actor, dependency, loop distance, launch, protocol or access meaning.
Ordinary, WS and persistent-WS operations use the same contract. There is no
post-P3 `is_ws` dispatch. WS averaging is an upstream producer of closed work,
not an alternate parser or backend route.

## Placement and ownership

The stable pass order is:

```text
structure -> workload -> P1 -> P2 -> P3
          -> post-P3 structure normalization
          -> tile-work binding -> ProgramTable closure
          -> thin program binding -> analyze
```

The workload pass identifies the operation and its local quantities. Existing
source-work and P1 instance projection remain the owners of logical-element or
physical-participant counts and instance weight. Their projected quantity is
final for one operation instance. Structural Loop repetitions remain in P3 and
are applied by TileSight, not by the primitive count.

P2 owns periodic dependencies and WS operation-count averaging. P3 owns final
structural placement and actor selection. Tile-work binding joins the already
projected numeric work with that final identity; it does not reopen the
counting-domain decision.

Before tile-work binding, an explicit post-P3 structure-normalization step owns
all transformations that change identities or dependencies:

- converting-copy decomposition and its edge rewrite;
- completion-event normalization;
- workload reuse completion edges.

Tile-work binding consumes the resulting final node set. These transformations
cannot run after primitive binding and cannot be repeated by ProgramTable
closure.

ProgramTable closure validates and packages the result. It must not infer
workload, count threads, rediscover WS ownership or select a primitive from raw
compiler semantics. The TileSight emitter remains a mechanical translation of
closed primitive specifications.

## Public output contract

Reuse the existing backend-neutral primitive contracts in
`composition/program_table/contracts.py`. Do not introduce another operation
or primitive hierarchy.

```python
@dataclass(frozen=True)
class TileWorkRequirement:
    instance_id: str
    code: str
    missing_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class TileWorkLedgerEntry:
    instance_id: str
    workload_ref: str
    rule: str
    scale: float
    assumptions: tuple = ()


@dataclass(frozen=True)
class TileWorkBindingResult:
    input_digest: str
    operations: tuple[PrimitiveOperation, ...]
    requirements: tuple[TileWorkRequirement, ...] = ()
    ledger: tuple[TileWorkLedgerEntry, ...] = ()
    assumptions: tuple = ()
```

Each `PrimitiveOperation` contains only:

```text
instance_id, source_id, actor, PrimitiveSpec
```

where `PrimitiveSpec` is the existing `ScalarComputeSpec`, `GemmComputeSpec`,
`ReductionComputeSpec`, `TransferSpec` or `SyncSpec`. The result deliberately
does not copy the P3 root or Pipeline graph. Program closure receives the P3
structure and this side table separately and combines them by `instance_id`.

The ledger is report evidence, not a second source of numeric truth. The
primitive specification is the only downstream cost source. Requirements are
typed missing-output records; ordinary diagnostics and conservative
assumptions do not become requirements when a complete primitive exists.

## Input contract

The pass consumes detached products only. Its semantic input row is the
existing `model_facts.Operation`:

```text
instance_id, source_id, actor, family, name, dtype,
quantities, accesses, multiplicity(provenance only),
attributes, disposition, issues
```

The complete inputs are:

1. the post-P3 normalized retained operation inventory;
2. final per-instance workload quantities, whose `basis` is provenance only;
3. P2-produced closed work, including WS averaged counts, already mapped to
   stable operation provenance;
4. final operand/access projection needed by transfer and dtype-bearing
   primitives;
5. the detached P3 region/Pipeline table, used only to map access coordinate
   tokens to `LoopCoordinate` or `LaunchCoordinate`.

The pass must not read middle IR, traverse the source structure tree, invoke a
P1/P2 parser or recover values from compiler expressions. A missing detached
input becomes a specific requirement.

## P3 participant-count handoff extension

The initial implementation loses one detached fact at the ProgramDraft
boundary: P3-B has the participant domain used by dependency analysis, but the
corresponding `model_facts.Operation` retains only actor, quantities and
accesses. Tile-work binding must not recover that domain by reading P3 or the
source structure again. The handoff is therefore extended with one normalized
counting record per retained operation.

The data flow is:

```text
P1 participant specialization
          |
          v
P3-B ProjectedOperation.domain
          |
          | normalize once; no condition parsing
          v
ParticipantCountFact ------------------------------+
                                                    |
workload local quantity + counting intent ---------+--> ProgramDraft.Operation
                                                          |
operation-graph normalization (identity preserving)      |
                                                          v
                                                   tile-work binding
```

P3-B is the authority for every operation it projects because this is the
participant domain actually used by ordinary dependency analysis. P3-C also
exports the complete frozen P1 instance inventory: a retained value/expression
operation need not occur in a dependency edge, so restricting the handoff to
P3-B endpoints would lose valid operations. For such an identity P3-C carries
the already-specialized P1 participant fact as an explicit
`p1_frozen_fallback`; it does not rerun participant analysis. P3-B facts always
win when both exist. `build_program_draft` mechanically joins this complete
P3-C table to retained identities. Conflicting or missing facts are errors.

The detached participant contract is deliberately smaller than
`ParticipantDomain`:

```python
@dataclass(frozen=True)
class ParticipantCountFact:
    status: str          # all_threads | exact_subset | unresolved | not_applicable
    count: int | None
    frame: tuple = ()
    bounds: tuple = ()
    reasons: tuple = ()
    source: str = 'p3'
```

Normalization is mechanical:

- exact membership plus `all_threads` -> `all_threads`, with the box volume;
- exact membership plus a non-full box -> `exact_subset`, with the box volume;
- inexact or unavailable membership -> `unresolved`, `count=None`, preserving
  reasons but not compiler expressions;
- an upstream-closed collective, dependency-only endpoint or synthetic
  completion marker -> `not_applicable`.

The normalizer verifies that an `all_threads` box agrees with the launch thread
count when both are available. A disagreement becomes an explicit requirement;
neither value silently wins. Tile-work consumes `count`, `status` and reasons;
it never inspects the box to rederive a different answer.

Participant count alone is insufficient to close an unresolved quantity. The
workload projection must also preserve, per metric, the already-specialized
single-invocation value and its counting intent:

```text
local quantity value
counting kind: physical_threads | logical_elements | collective | already_closed
logical element count, when owned by workload
instance weight
```

These are detached numeric facts, not raw formulas. The existing final
`Quantity.value` remains valid when it is already closed. Tile-work may fill a
missing final value only under one of these complete contracts:

```text
physical_threads = local value * P3 participant count * instance weight
logical_elements = local value * workload logical count * instance weight
collective       = local value * instance weight
already_closed   = existing final value
```

It must not multiply a logical-element count by the physical participant count.
Consequently an AvgPool boundary predicate remains workload-owned logical-domain
counting, while a TopK `tx` predicate becomes a P3 participant subset. A mixed
or data-dependent predicate remains unresolved with its upstream reason.

The operation-graph normalization step carries this record through identity
changes:

- converting-copy cast and transfer rows inherit the source participant fact;
- completion markers receive `not_applicable`;
- dependency rewrites never change the participant fact;
- no transformation may create two conflicting facts for one final identity.

P2-closed periodic operations already contain closed quantities. They receive
`already_closed`/`not_applicable` counting records at the common P2/P3 boundary;
there is no WS dispatch in tile-work. This keeps ordinary, WS and persistent-WS
operations on the same ProgramDraft and tile-work interfaces.

Implementation is split into four reviewable slices:

1. add detached participant/counting contracts and lossless payload round-trip;
2. export one participant fact per retained P3 operation and validate coverage;
3. preserve local numeric work/counting intent from workload projection;
4. teach tile-work to close only complete contracts, then retire the old
   participant-related final-quantity requirements that the new facts resolve.

Each slice reports its own coverage. In particular, the ProgramDraft report
must distinguish `all_threads`, `exact_subset`, `unresolved` and
`not_applicable`; tile-work reports whether it consumed a closed upstream value
or performed one authorized aggregation.

## Accounting contract

Dispatch is based on the closure of each quantity and the explicit semantic
family, never on WS membership or actor naming. `basis` is quantity-level
provenance; the pass does not use it as permission to scale again:

| Input state | Binding action |
| --- | --- |
| closed numeric quantity | Lower directly. This includes ordinary projected quantities and P2/WS averages. |
| mixed-basis operation | Use a registered primitive rule that consumes each required metric independently. |
| zero-cost endpoint | Emit `SyncSpec(0)` and retain identity, actor and dependencies. |
| inactive endpoint | P3 decides whether it remains. If retained for topology, emit `SyncSpec(0)`. |
| unresolved input | Emit one typed requirement and no primitive row. |

New code must not infer closure from `role_ref`, `is_ws`, actor naming, thread
count or the presence of a Pipeline loop. WS averaged quantities need no new
operation-level accounting state because no incoming quantity is rescaled.
Operations such as allreduce that mix `collective_group` and
`scalar_invocation` metrics require a dedicated rule; they cannot use a generic
operation-level multiplier.

## Front-door binding rules

The front door is deliberately small and registry-driven. It performs
primitive lowering and tile-level metric selection, not execution-domain
scaling.

### Closed operations

GEMM, tile copy, tile reduction, projected scalar work and P2 averaged WS work
already describe one representative operation. Convert their detached numeric
fields directly. Do not apply participants, instance weight or loop trip count
again.

### Operations without a primitive

The initial registered categories are:

- scalar/elementwise compute -> `ScalarComputeSpec`;
- scalar memory/copy -> `TransferSpec`;
- fill -> transfer or scalar primitive according to its existing semantic row;
- dependency-only control, slot, phase and bookkeeping -> `SyncSpec(0)`.

Atomic, allreduce, RNG and scan require explicit rules. Until registered, they
produce `primitive_rule_unavailable:<family>` rather than entering a generic
scalar or zero-cost fallback.

### Access and transfer binding

Work and access geometry remain separate. Numeric metrics determine bytes or
operation count; access projection determines buffer, storage, coordinates and
cache geometry. Tile-work binding owns construction of `CacheAccessSpec`,
including stable loop/launch coordinate tags. ProgramTable closure only
validates those tags.

A transfer may use a complete cache access or a closed bytes-only specification
under the existing policy. Workload multiplicity never enlarges an access
region.

### Zero-cost endpoints

Value aliases, fused/reused expression endpoints, protocol markers and control
operations may remain dependency targets. They therefore stay explicit
zero-cost `PrimitiveOperation` rows unless P3 has removed them. Tile-work
binding never fuses, splits or deletes its input nodes.

## Closure invariants

Let `R` be the final operation-ID set after post-P3 structure normalization. A
valid result proves:

```text
R = bound_operation_ids disjoint-union requirement_instance_ids
```

and additionally:

- every ID occurs exactly once;
- there are no rows for operations outside `R`;
- `source_id` and actor equal the semantic input values;
- `input_digest` equals the exact normalized semantic draft digest;
- every primitive numeric field is closed and finite;
- this boundary records `scale=1`; upstream scaling provenance is referenced,
  not applied again;
- no operation changes Pipeline ownership or dependency endpoints;
- no ordinary/WS distinction exists in the output contract.

ProgramTable closure validates these invariants and existing structural
invariants. It does not retry binding or substitute fallback values.

## ProgramTable handoff

The successful handoff is mechanical:

```python
AnalyzableProgramTable(
    input_identity=...,
    root=p3_root,
    pipelines=p3_pipelines,
    operations=tile_work.operations,
    launch=launch,
    assumptions=upstream_assumptions + tile_work.assumptions,
    ledger=upstream_ledger + tile_work.ledger,
    requirements=(),
)
```

If `tile_work.requirements` is non-empty, finalization returns the complete
reportable v1 draft with every semantic `Operation` row intact, augmented by
tile-work requirements and ledger. Partial primitive rows exist only in the
separate tile-work report. The incomplete draft does not enter `analyze_table`.

## Retirement plan

The following behavior is retired when the new pass is connected:

1. semantic primitive lowering inside `program_table/normalize.py`;
2. separate WS-bound-operation and ordinary projected-work primitive lowering
   after P3;
3. any post-P3 `role_ref`/`is_ws` test used to choose a workload formula;
4. generic zero-cost fallback for an unknown computational operation;
5. primitive admission checks that revisit raw operation fields after a closed
   primitive exists.

The following behavior remains:

- workload/P1 participant and instance-weight scaling;
- P2 WS task averaging;
- P3 structure and dependency construction;
- explicit pre-binding normalization for converting copies, event projection
  and reuse edges;
- final structural/reference, launch and cache-coordinate validation;
- thin `PrimitiveSpec -> TileSight operation` emission.

Migration must leave one production implementation. `normalize_program` may
remain as a direct-test orchestration entry, but it must call the same
preparation, tile-work binding and closure functions as staged execution. It
cannot retain a second semantic lowering implementation.

## Implementation sequence

1. Add tile-work result, requirement and ledger contracts plus reporting.
2. Extract post-P3 structure normalization so converting copies, completion
   events and reuse edges finish before tile-work binding.
3. Build a stable final-operation index and exact-partition validator.
4. Move existing primitive rules into tile-work binding. They consume already
   projected quantities without rescaling.
5. Add the small ordinary registry and explicit zero-cost rules.
6. Change ProgramTable finalization to consume `TileWorkBindingResult`; retain
   the full v1 semantic inventory on requirements.
7. Reduce `normalize_program` to orchestration over the same production pass.
8. Remove retired branches and update staged/catalog reporting.

## Verification

Unit tests must cover:

- exact partition of final operation IDs into bindings or requirements;
- quantities already containing logical/physical counts are not multiplied by
  participants again;
- an operation inside a structural Loop of trip count 16 keeps the same
  primitive count;
- WS averaged scalar quantities are not rescaled because their basis remains
  `scalar_invocation`;
- zero-cost endpoints retain dependency identity;
- unregistered atomic/RNG/scan/allreduce rules remain specific requirements;
- access geometry is not enlarged by workload scaling;
- converting-copy and reuse dependency identities are final before tile-work
  binding starts;
- finalization performs no semantic rebinding;
- closed v2 payload round-trip and mechanical `analyze_table` binding;
- catalog runner handles both reportable v1 and analyzable v2 tables.

Regression order:

1. native workload, P2/P3, ProgramTable and program-binding tests;
2. four milestone examples;
3. representative ordinary scalar, transfer, reduction and WS cases;
4. full catalog scan, with persistent timeouts reported separately from
   semantic requirements.

## Current verification

The full-catalog latency scan follows the persistent-WS deferral recorded in
`ws-pipelineplan-conversion-design.md`: the four named persistent audit cases
are outside this milestone's completion and latency-coverage denominators.
They will be evaluated separately after non-WS latency coverage is complete.
Their intentional omission must not be reported as a tile-work binding failure.

The participant/workload/P3/ProgramDraft/tile-work focused suite passed 175
remote tests in the configured TileLang/TileSight environment. Two unrelated
public-entry tests still fail before P3 and reproduce identically in the frozen
pre-change snapshot; they are not counted as regressions here. The final
four-example run used
the new explicit stages (`program-draft`, `operation-graph-normalization`,
`tile-work-binding`, `program-table`) and produced no requirements:

| Example | Kernel body latency |
| --- | ---: |
| GELU | 126.703204 us |
| Sum | 42.953591 us |
| GEMM WS | 1766.870153 us |
| GQA WS | 1095.239360 us |

Each value exactly matches the frozen pre-change snapshot under the same
current TileSight checkout. The historical numbers recorded by earlier runs
used a different backend state and are not used for this comparison. The
catalog runner smoke case `abs-regcopy-bf16-67108864` also completed with
66.832550 us latency. AvgPool now reaches complete analysis with 6.035917 us;
TopK crosses ProgramDraft/tile-work and remains limited only by its pre-existing
atomic and data-dependent-work requirements.

The terminal non-persistent catalog scan covered 269 cases in 2221.83 seconds:

- 198 complete, 34 partial and 37 failed;
- 196 complete-semantic latency results plus 2 latency results with known
  source gaps;
- 34 cases retained explicit requirements;
- 15 capture failures were predominantly multi-kernel inputs, 13 failures were
  backend analyze/modeling limits, 6 were fixture/build environment failures,
  and one MLA case reached the configured 900-second timeout;
- two MoE gather cases retain a separate transfer-direction closure mismatch
  (`invalid transfer constructor or direction`); the frozen pre-change snapshot
  reproduces both failures exactly, so they are follow-up rather than a
  regression of this handoff.

The preceding comparable scan recorded 186 complete-semantic latency results
and 85 cases without latency. This scan records 196 and 71 respectively while
excluding the four documented persistent cases, so the structural handoff did
not regress catalog coverage. No failure reported a missing P3 participant
product, conflicting participant fact, or duplicate physical/logical count.

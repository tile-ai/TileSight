# Unified Program-to-Analyze thin binding

Status: independently reviewed and implemented, 2026-11-04.

## Objective

Make the boundary after P3 a single, source-independent translation path:

```text
P3-C structure + unified operation inventory + launch
    -> program normalization
    -> AnalyzableProgramTable
    -> thin TileSight emitter
    -> tilesight.analyze
```

The emitter must not rediscover compiler semantics, workload, dependency,
WS ownership or synchronization protocols.  Ordinary, WS and persistent WS
operations use the same normalized contracts.

## What TileSight actually consumes

The public call needs only:

1. a launch: work axes, threads and the currently explicit residency policy;
2. a region tree made from Sequence, Loop and Pipeline;
3. fully specified primitives: Compute, Load, Store or zero/timed Sync;
4. actor membership for every Pipeline operation;
5. explicit start/done dependencies and loop distance;
6. optional cache-access geometry already expressed in region coordinates.

It does not consume source IR, structure predicates, participant domains, WS
roles, barrier generations, P1/P2/P3 diagnostics, raw workload formulas or
implicit read/write flow.  Source identity remains metadata for reports only.

## Current duplication

The current ProgramTable still stores semantic operation rows
(`family/name/quantities/accesses/attributes/issues`).  `bind_operations` then
reinterprets them near `analyze`: it selects primitive kinds and engines,
checks geometry, chooses conversion policy, computes issue units and may create
new backend requirements.  This is semantic lowering, not thin binding.

The current path also:

- traverses regions once to resolve operation loop coordinates and again to
  build public regions;
- validates ProgramTable in finalization, `analyze_table`, and `bind_regions`;
- deduplicates dependencies both while constructing ProgramTable and while
  emitting public Pipeline objects;
- reopens P2-specific prologue/epilogue/external-owner information during
  final structure construction;
- joins WS-bound operations and ordinary projected work through two cost-owner
  paths immediately before ProgramTable closes.

Structural integrity checks at pass boundaries are retained.  Reinterpreting
semantic meaning after the closed table is produced is retired.

## Closed contracts

### Draft and closed tables

The boundary has two explicit states rather than one table with an implicit
"sometimes analyzable" convention:

```text
ProgramDraftTable (schema v1)
    semantic operations + report diagnostics + requirements
    -> normalize_program
AnalyzableProgramTable (schema v2)
    PrimitiveOperation rows + closed structure + typed policy
```

An incomplete draft remains serializable and reportable.  Normalization may
return specific requirements without producing a closed table.  Only a v2
`AnalyzableProgramTable` may enter `analyze_table`; that public entry never
upgrades or normalizes v1 implicitly.

The existing `ProgramTable` is retained as the v1 draft contract during the
migration (with `ProgramDraftTable` as its explicit alias).  The two schemas
have separate payload readers and validators.

### Backend-neutral primitive specifications

Add a tagged primitive specification to every final operation.  Variants are
detached dataclasses and contain only numeric/backend-neutral fields:

```text
ScalarComputeSpec
    op_class, engine, input_dtype, compute_dtype, result_dtype,
    count, semantic_flops_per_op, issue_units

GemmComputeSpec
    m, n, k, batch, a_dtype, b_dtype, result_dtype,
    compute_dtype, accumulation_dtype, engine

ReductionComputeSpec
    reducer, axis, input_shape, output_shape,
    input_dtype, output_dtype, compute_dtype, accumulation_dtype,
    combine_class, combine_count, engine, semantic_flops_per_op,
    issue_units, tile_step

TransferSpec
    constructor, src_storage, dst_storage, engine, bytes,
    optional CacheAccessSpec

SyncSpec
    kind, timing_seconds
```

For a transfer, cache geometry and a bytes-only transfer are mutually
exclusive alternatives. `CacheAccessSpec` contains final tensor identity,
extents, element bytes, tensor shape and tagged coordinates:

```text
LaunchCoordinate(axis)
LoopCoordinate(region_id)
```

Normalization resolves source loop expressions to the stable enclosing region
ID.  Closed validation proves that every `LoopCoordinate` is an ancestor of
the operation.  The emitter may rename the stable ID to a TileSight object
name, but may not derive cache geometry.

Analysis policy is typed table data, not an assumption string.  In particular,
`missing_traffic_policy` is a field of `AnalysisPolicy`; the emitter never
parses diagnostics or assumptions to choose it.

The final-only `PrimitiveOperation` retains instance/source identity, actor and
exactly one primitive specification.  It is deliberately not an optional
field on the semantic v1 `Operation`: doing that would create two competing
sources of truth.  Raw quantities/accesses remain only in the v1 diagnostic
ledger; the emitter cannot read them.

### AnalyzableProgramTable

A table is analyzable when:

- every region and Pipeline reference is owned exactly once;
- every Pipeline member has one primitive specification;
- every dependency endpoint belongs to that Pipeline;
- every loop has a numeric trip count;
- launch facts required by the public API are numeric;
- all cache coordinate references name enclosing loop regions;
- `requirements` is empty.

Requirements and report diagnostics are distinct.  An operation diagnostic
does not block emission if its primitive specification is complete.  A missing
required primitive field is recorded by program normalization with a specific
reason; the thin emitter never invents a new semantic requirement.

## Program normalization

Create a common normalization pass after P3 structure and operation inventory
join, before serialization/detachment.  It owns all current semantic logic in
`bind_operations`:

- disposition and dependency-only control normalization;
- scalar/SFU/integer issue-unit classification;
- GEMM and reduction primitive geometry;
- transfer engine and byte/access selection;
- converting-copy decomposition and endpoint rewriting;
- completion-marker primitive creation;
- cache-access eligibility and explicit missing-traffic policy;
- specific requirements for genuinely missing fields.

It must use one operation inventory for ordinary and WS products.  The current
WS `bound_operations` versus ordinary `work + operands` split is normalized to
the same final Operation row before primitive lowering.

The blanket rule `if row.issues: reject` is retired.  Each primitive variant
checks only the fields it consumes.

## Thin emitter

Replace semantic `bind_operations` with a mechanical primitive emitter:

```text
emit_primitive(spec) -> TileSight operation
```

It performs no family/name dispatch and produces no semantic requirements.
Unknown primitive tags or missing fields are contract errors because program
normalization and table validation own those cases.

Build one immutable binding index from the final table containing stable
region names and operation-to-enclosing-loop coordinates.  Operation and
region emission share this index.  Region emission only:

- groups already normalized operations by actor;
- translates explicit Dependency records;
- constructs Sequence, Loop and Pipeline objects.

It does not deduplicate or reinterpret edges.  Validation guarantees their
shape.  Public operation `reads/writes` remain empty so TileSight cannot infer
an alternative data-flow graph.

`analyze_table` then performs:

1. one public-boundary validation;
2. binding-index construction;
3. primitive emission;
4. region emission;
5. Launch/Program construction;
6. `tilesight.analyze`.

No nested validation call remains in the emitters.

## P3/finalization boundary

P3-C remains the owner of structural placement and cross-region disposition.
Program finalization may join P3 structure with the unified operation inventory
and launch, but it must not rediscover P2 semantics.

This refactor does not migrate P3-C placement ownership.  Existing
`external_instances` and prologue/body/epilogue checks remain in the
production-side finalizer for now; moving them is a separate change with its
own contract and regression scope.  The thin analyze boundary consumes only
the resulting region tree and never interprets those P2 fields.

Likewise, current ordinary and WS producers keep their existing inventory
forms.  They already merge in finalization.  Normalization runs once after
that merge; this change does not rewrite every upstream producer.

## Implementation sequence

1. Add separate v2 primitive/table contracts, tagged coordinates, typed
   analysis policy and detached payload round trips.
2. Add draft and closed validators.  Retain validation both at the producer
   boundary and the public analyze boundary; remove only nested emitter
   validation once the closed validator covers the same invariants.
3. Move converting-copy decomposition to one common production normalization
   step.  In the same atomic change, disable both existing WS conversion
   entry points so a copy cannot split twice.  Rewrite dependencies first,
   then project completion events, lower final operations to primitives and
   finally validate closure.
4. Extract current semantic operation lowering into pure
   `normalize_program(draft)`.  It returns either a closed table or a
   reportable draft plus requirements; it never hides missing information.
5. Normalize once after the ordinary/WS inventory merge in finalization.
6. Replace `bind_operations` with primitive-only emission and update direct
   tests to explicitly normalize fixtures before calling `analyze_table`.
7. Add the shared binding index and remove nested validation/deduplication from
   region emission.  Before emitter deduplication is removed, closed
   validation must reject duplicate dependencies.
8. Remove the old semantic binding entry and stale WS-only conversion wiring.

Each step must leave one production path; compatibility wrappers that silently
normalize an old table inside `analyze_table` are not allowed.

## Verification

Unit tests must establish:

- every primitive variant round-trips through JSON detached payloads;
- normalization owns requirements and assumptions;
- incomplete normalization remains a reportable v1 draft and cannot enter
  `analyze_table`;
- a fully normalized table emits no new requirements;
- diagnostics unrelated to a primitive's required fields do not block it;
- converting copies rewrite dependency endpoints once;
- cache coordinate binding uses stable enclosing region references;
- region/dependency emission is a one-to-one translation;
- malformed closed tables fail validation before emission;
- duplicate dependencies fail closed validation rather than disappearing in
  the emitter;
- loop cache coordinates are tagged stable region IDs and must name an
  enclosing loop;
- analysis policy is typed and never inferred from diagnostic text;
- public operations request no automatic read/write flow.

Regression validation:

- ProgramTable, access/launch and WS timing/native suites;
- four milestone examples with unchanged latency;
- targeted non-WS pre-analyze cases, comparing requirement ownership before
  and after;
- targeted WS examples, confirming the same emitter path and no separate
  operation binding entry;
- full staged catalog after targeted validation passes.

## Acceptance

The refactor is complete when `analyze_table` and its emitters contain no
semantic family/name/workload/access-policy inference, every emitted operation
comes from one backend-neutral primitive specification, ordinary and WS tables
use the same path, and any failure before public `analyze` is attributed to
program normalization or closed-table validation rather than late binding.

## Implementation record

The production route now closes the merged ordinary/WS inventory as v2 before
loading TileSight.  `analyze_table` rejects v1, validates v2 once, builds one
binding index, and mechanically emits primitives and regions.  Copy conversion
and completion projection run once, in that order, in common normalization.

The retained `bind_regions` v1 wrapper is diagnostic compatibility only; the
production route calls `emit_regions` directly and cannot use it to bypass v2.

Post-implementation review found and closed two contract bugs: signed periodic
distance is legal for non-serial pipelines, and malformed transfer constructors
must fail validation rather than default to Store.  Closed validation also now
rejects deferred/empty programs, unsupported batched GEMM, invalid typed policy,
invalid storage/engine combinations and non-enclosing cache coordinates.

Verification on the reviewed implementation:

- 104 focused program-boundary, WS, access and workload tests pass remotely;
- GELU, Sum, GEMM and GQA all complete through schema v2 and the common emitter;
- their latency estimates are unchanged at 126.703 us, 43.635 us,
  1764.800 us and 561.446 us respectively.

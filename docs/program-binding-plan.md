# Binding composed regions to Program

Status: region projection implemented and independently reviewed; source
workload binding and default model entry migration remain pending.

## Separation of responsibilities

The target binding layer belongs in `semantics/program_binding/`. It consumes
the selected structure's workload product, P1 instances and the completed
P2/A/B/C products. It must not call `translate`, `KernelBuilder`, legacy protocol
supplementation or legacy ordinary projection. No parser is reopened by C.

There are two independently testable steps:

1. `regions.py` projects C regions and P2 scopes to official regions using
   already-bound operations. It creates official actors with empty sequence,
   injects exactly the produced event constraints, wraps straight segments in
   one-trip Loops, and reconstructs outer serial Loops and Sequences.
2. `operations.py` binds source workload facts to official Load/Store/Compute/
   Sync operations. This is the only place that converts operation counts,
   bytes, arithmetic types and engine evidence into official primitive inputs.

The first step is not a claim that source workload or complete kernel timing is
available. Public default latency moves only after both steps and examples are
validated. WS is handled after the new non-WS route is complete.

## Region projection contract

Input includes the exact CompositionPlan, instance-to-official-operation map,
numeric trip counts for outer loops, and optional declarations per Pipeline.
P2 loop counts come from its closed domain. Bound operation IDs must be unique;
every consumed instance must have a binding. One instance has one operation in
this initial contract. Unused or missing bindings are reported explicitly.

Official operations must not use reads/writes for automatic dependency
generation. Access identity remains in metadata and TileAccess; dependency
edges come from P2/B. `Actor.sequence=()` suppresses implicit actor-order edges.
Full actor identity remains on each operation, without inventing a serial order
from inventory position. Primitive-specific conversion may expand later only
with an explicit entry/exit mapping and internal relations.

All same-round and cross-round P2 edges are preserved, deduplicated by event
endpoints and distance. B segment edges retain start/done and distance zero.
Sequence-covered edges remain in the C evidence ledger. Cross-region constraints
and compound groups require an explicit future projection; they are never
dropped to obtain a Program. Deferred WS remains deferred. Prologue/epilogue are
unset; zero-trip loops retain their declarations while an entirely empty region
has no target operation and is recorded as empty, not replaced by a fake barrier.

## Workload binding rules

- Join `OperationFact` to P1 by source, occurrence and expression path, then to
  the concrete instance ID. Names alone are insufficient.
- Workload extraction runs on the same selected structure before P1. P1/B
  workload references are identities, not evaluated work.
- Scalar work is multiplied by the logical element domain or physical thread
  domain as appropriate, never by both. Tile collective work is already whole
  region work. B's private-owner address dimensions are not workload dimensions.
- Apply instance expansion weight once. Do not multiply by aggregation mean a
  second time. Symbolic work varying across represented iterations requires
  work-valued summation; averaging counts alone is insufficient. Outer backend
  Loop counts are not included in local work.
- Arithmetic issue counts use ScalarWorkSpec; effective_fraction is not a cost
  multiplier. Register reads need endpoint attribution, not fictitious global
  traffic. Control/address values and no-op calls need explicit dispositions.
- Global copies use TileAccess when identity is available. Bytes-only primitives
  do not enter the official cache model; any explicit miss assumption must be
  reported rather than silently replacing existing cache modeling.
- Capacity and cache shapes remain physical. Enlarged timing work does not
  enlarge allocated buffers or cache footprints.

## Verification

For region projection, native official-contract tests cover nested Loops,
single-invocation segments, start/done constraints, cyclic distance, empty
regions, zero trips, duplicate IDs and missing bindings. An analyze smoke test
uses explicitly supplied synthetic costs and is labeled as such.

Source binding must then verify GELU (2048 scalar elements; two 4096-byte tile
copies) and Sum (32768-byte input tile; per-round conversion of 8192 elements;
whole-tile reduction). Compare emitted operation totals and event constraints
before considering latency. Run four examples first, retain WS limitations,
then run Abs and the fixed catalog. Keep source, binding and analysis outcomes
separate in reports. Review each implementation before its frozen validation.

## Region-projection validation, 2026-10-28

The independent native validation passed 54 tests in 1.37 seconds, including
10 target-binding tests and 44 A/B/C integration tests. The frozen source and
results are retained under the internal `program-region-binding-20261028-r1`
run. The target module and tests match its source provenance hashes.

Tests inspect the official lowering result, not only adapter dataclasses:
empty actor sequence and empty automatic read/write fields add no dependencies,
token buffers or fixed resource order. Produced event dependencies retain their
distance and event types. With explicitly synthetic 7 ns and 3 ns endpoint
costs, the real analyze API yields 7 ns with a launch dependency and 10 ns with
a completion dependency. Nested outer Loop(11) and P2 Loop(3), zero trips,
empty regions, missing/unowned bindings, deferred groups and exact edge
deduplication are covered. These results validate region binding, not the source
cost model or real-example latency.

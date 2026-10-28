# Composition of reduced chains

Status: plan and code independently reviewed; frozen validation completed,
2026-10-28. Final independent artifact reconciliation is recorded below.

## Purpose and input boundary

P3-C consumes the exact `ReductionPlan` and its `ChainAnalysis`. It replaces the
legacy region-composition entry. It never invokes structure, workload, P1, P2 or
B parsers and never reconstructs accesses from compiler IR. Workload remains an
independent upstream product; operation identity joins it to the eventual target
emitter. Successful composition is not a latency result.

## Products and file layout

`composition/assembly/` contains `contracts.py`, `assemble.py` and `reporting.py`.
They provide a detached composition product and the public C report. Target
construction consumes that product in the separate `semantics/program_binding/`
package, alongside the future source-workload binding.

The product contains a region tree, segment table, operation ownership and a
relation-disposition table. Region kinds are sequence, segment, analyzed_loop,
outer_loop, group, deferred and inactive. A segment holds ordered source item
references, operation instance IDs, and B event constraints; inventory order
does not introduce actor order. Loop records retain A's domain, contexts,
header identity, body-chain identity and P2 reference.

## Assembly

1. Check that B belongs to this exact A product. Check reconstruction references.
2. Within each chain, collect contiguous operation items into a segment. A loop
   boundary ends the segment; reconstruct its outer body chain recursively or
   retain its P2 body reference. Headers stay at their original parent position,
   including zero-trip loops. Deferred and inactive records retain ownership.
   Inactive items are side records and do not split a segment. Deferred items
   retain an explicit position but establish no completion ordering; their
   containing chain remains a source chain, pending target projection.
3. A group boundary retains its variant chains, roles and context references.
   It is not a completion barrier. A chain containing such groups is an ordered
   source chain, not an executable backend Sequence: C must not force the entire
   prefix to complete before the group or the entire group before the suffix.
   Loop-free participant groups already inside an operation item remain in the
   same B-analyzed segment.
4. Every B edge receives exactly one disposition: internal segment constraint;
   covered by an ordered Sequence/loop boundary; or retained cross-region
   constraint. Coverage requires an intervening hard loop boundary in the same
   chain, or an endpoint on that boundary. Group cuts alone establish no such
   coverage. Every original edge stays in the disposition table, including
   covered edges. Different group arms have no ordering merely because they
   appear in a tuple. No edge is silently dropped.
   The coverage witness records chain, source item, target item and intervening
   hard boundaries. There is no LCA-based promotion across invocation domains.
5. P2 constraints and findings remain owned by P2. C records references and
   inherited requirements, without changing loop distances or protocol state.
   Full upstream P2 and B reports remain linked from the public bundle, including
   source findings, treatments, collectives, protocols and scalar references.
   A compact inherited requirement count is not a replacement for those records.
6. C retains the existing P3 loop-completion assumption. It does not change P2.

## Backend binding

The target structure is `Loop(body=Pipeline)` for P2 loops and single-invocation
operation segments, `Loop(body=Sequence)` for outer serial loops, and `Sequence`
for ordered siblings. Prologue and epilogue remain unset. Operations, actors,
start/done constraints and distance are supplied by produced facts, not by the
legacy `translate` parser. A target operation adapter must account for every
instance, including control/address expressions, and report unsupported facts;
it must not invent work or silently use the old parser to obtain a latency.

The pinned Program API has no general parallel region containing nested Loops.
Such retained groups require a separate explicit projection before emission;
they cannot be treated as Sequence. Deferred WS is also retained and prevents a
complete target-program claim, without preventing C reporting. These limitations
are separate from successful A/B/C structural processing.

## Retirement and rollout

The public `region-composition` entry switches to reduce_regions -> analyze_chains
-> new assembly. It must produce the same A/B products as their individual stop
points. The old partition/segment/assembly route becomes historical test-only
code until its public helpers and fixture consumers can be removed together;
there is no automatic fallback to it. Default latency entry migration follows
operation binding and native Program validation, not merely C report success.

## Validation

Tests cover nested/sequential loops, headers and zero trips, participant groups,
deferred ownership, exact edge accounting, and wrong-product rejection. Native
tests forbid reopening upstream solvers inside C. Run GEMM, GQA, GELU and Sum
first, then Abs and the fixed 273-case scan. Preserve original entry failures and
WS dispositions. Audit A/B equality against frozen 38a613b products and require
all B edges and consumed instances to be accounted for. Independently review
implementation before freezing the scan; scan findings are reported, not fixed
in the frozen source tree. Program/latency validation is a distinct next gate.

## Frozen validation

The `p3-chain-composition-20261028-r1` run uses local base `38a613b` plus its
recorded source overlay. The fixed TileOPs revision is
`ec7637d9bc886aceb861a4c99782ac9b42c614cf`; TileSight is
`75428c41b7a1127497151a3db4316a1223d342cf`.

- Four main examples produced C reports before Abs and the repository scan.
  GELU has one segment; Sum has two segments surrounding one P2 loop.
  GEMM/GQA retain their deferred WS inventory.
- Native regression: 746 passed in 87.12 seconds.
- Fixed catalog: 273 cases, 252 C reports; the original 15 capture and 6 build
  failures are unchanged. No new stage failure or report-writing failure.
- C contains 408 segments and references 268 loops. All 4,927 B operation
  instances and 13,017 B relations are accounted for. No C assembly diagnostic.
- The remaining B diagnostic is the explicitly deferred WS named-barrier count
  mismatch. Compound-group projection remains pending for `moe-fused-topk`;
  its 113 cross-region relations are retained, not serialized or discarded.
- Scan wall time: 920.48 seconds; examples, tests, scan and automatic audit:
  1,078.31 seconds. The acceptance runner verified frozen source hashes and
  equality of P1/P2/A/B products against the preceding frozen run.
- Independent final artifact audit passed for all 252 catalog reports and four
  examples, including all relations, ownership and 674 source-file hashes.
  Its result is retained as `independent-c-audit.json` in the frozen run.

These are composition results. They do not claim real-example Program emission
or latency. The independent region-to-Program projection and remaining source
workload binding are described in [program-binding-plan.md](program-binding-plan.md).

# Recursive Dependency Interpretation: Temporal Coordinates

Date: 2026-10-19. Status: revised 3A plan and bounded implementation passed
independent review. 3B remains a separate review obligation.
Prerequisite: sequence-state slice at `18c9043`.

## 1. Separate address matching from version selection

A loop relationship is not obtained by evaluating a few numerical iterations.
For writer coordinate `i` and reader coordinate `j`, retain the region maps and
derive a relative-coordinate equation. Only the recursive scope interpreter may
then use execution order and current definitions to select a producer.

Examples:

| Write / read | Coordinate relation | Additional temporal decision |
| --- | --- | --- |
| `S[i]` / `S[j-2]` | `i = j-2` | Earlier round, subject to both trip domains |
| `S[i]` / `S[j]` | `i = j` | Writer must precede reader within the body |
| `S[i]` / `S[j+1]` | `i = j+1` | A future writer is not the producer in a serial loop |
| `S[0:8]` / `S[0:8]` | Same invariant region | Address equality cannot choose a round |
| `S[i % 2]` / `S[j % 2]` | Slot congruence | Requires generation/state handling, not `distance=0` |

Use distinct scoped axis identities even when variable names match. Loop starts
are not assumed zero. Target iteration distance and source variable difference
coincide only for a matched unit-step axis; cross-role axis alignment is not part
of this slice. Do not conflate an affine match with a WS handoff.

## 2. Staged implementation boundary

### 3A: bounded affine coordinate maps (reviewed first)

Add a pure region-map service under `semantics/dependencies`. It consumes
`TileRegion`, `ExecutionAxis` and their already established expression contexts.
It neither traverses TIR/RecursiveNode nor scans writers, creates SSA versions,
inserts dependency edges, or changes the production entry. Its central result
contract records match kind, constant relative distance when unique, valid
source/target coordinate intervals, and a local unsupported reason.

Effective coordinate ranges come from the supplied context, not the axis's
original declaration extent. The result retains both scoped axis identities and
the coordinate delta; it is not itself an iteration-distance dependency. Only a
caller with an established common loop-axis alignment may convert that delta
to a backend iteration distance. A missing/unbound or incompatible coordinate
domain is a local unsupported result, not a reason to rebind original ranges.

Keep two numeric relations distinct: `coordinate_delta = j-i`, and
`ordinal_delta = coordinate_delta + source_axis.start - target_axis.start`.
The latter uses the original loop origins, not narrowed effective range minima:
restricting a branch does not restart the loop counter. Neither field grants
cross-scope ordering. Only a separately established common execution-axis map
permits projection. The 3A consumer fixture uses the same source loop identity
and origin; different starts/identities are algebra-only counterexamples.

Supported maps: exact Cartesian boxes whose bounds are integer-affine in one
unit-step temporal coordinate, with equal translation vectors and extents in
the two maps. At least one varying dimension must separate successive boxes
(`abs(step) >= extent`) before claiming that the equal-region match identifies
one possible producer round. Other dimensions must agree at the same distance.
Fixed dimensions must match. Starts/extents are bound integers in this slice.
Input expressions retain finite-width safety checks before mathematical affine
extraction; no string parsing or numerical sampling is used.

For `W(i) = a*i+bw` and `R(j) = a*j+br`, solve
`d = (bw-br)/a`, requiring integer divisibility and agreement of all varying
dimensions. Retain `i=j-d` and intersect `j` with both source and target domains:
`j in [max(Rstart, Wstart+d), min(Rend, Wend+d))`. Empty intersection is explicit.
An invariant exact region is reported as invariant, never arbitrarily assigned
distance one. Partial/overlapping sweeps, unequal shapes/strides, modular slots,
unknown parameters and unsupported aliases remain local map results.

The service must distinguish "no exact translated match established" from
"disjoint": a read spanning two written chunks, or overlapping wider tiles,
cannot be reported disjoint merely because this exact-image algorithm cannot
represent their relationship. Different allocations and proven empty images are
the simple disjoint cases. Finite-width overflow is a retained interpretation
gap, not silently changed mathematical arithmetic.

A fixed dimension with provably separate constant intervals also establishes
disjointness. In particular, preceding exact-domain normalization can specialize
a singleton coordinate. Match the resulting constant images; do not reconstruct
a slope from one point or claim a unique relative distance for an invariant map.

Validation includes distance 0/1/2/negative, nonzero starts, negative translation,
multidimensional agreement/disagreement, invariant and empty cases, finite-width
counterexamples, distinct variable identities, and very large trip counts.
Small enumerated coordinate oracles check exact matches only in tests.
Include nonzero equal starts, different original starts, and narrowed effective
domains with unchanged original origins, checking both deltas separately.

A bounded real-consumer fixture has a unique writer, known logical tile body
order and no competing writes, masks, aliases, asynchronous operations or WS.
Only for that fixture does the test combine the map result with known order to
create public Pipeline.dependencies. It must check effective backend distance,
first-entry rounds and actual analyze output using official costs. A same-round
read-before-write negative control must not acquire a distance-one RAW edge.
Initial reads are external entry values, not fabricated work or invalid indices;
use a source coordinate starting at two for the distance-two fixture.

Passing 3A is not passing recursive temporal transfer or RI06 in full. There is
no general new production emitter or alternate dependency authority.

### 3B: recursive loop summaries (separate concrete implementation review)

The next implementation must compose a loop body once as a scoped transfer,
using the same allocation-region frontiers and operation transaction rules.
The necessary contract extends sequence state with:

- first-entry read and overwrite requirements, partitioned by region;
- body-local dependencies and updates;
- source/target coordinate relations and their validity domains;
- exit definitions and outstanding-reader families, not just the last statement;
- local unresolved updates and the source/product/boundary projection map.

Invariant overwrites, injective affine sweeps and ring reuse have different
transfer rules. They will not share a guessed "last writer at N-1" shortcut.
Read-only regions retain reader families until a later write or scope completion;
replacing all readers with an arbitrary final read would lose WAR constraints.
Partial writes preserve previous fragments. Zero-trip transfers are identity;
one-trip transfers reduce to body semantics without invented recurrence.

Nested scopes return summaries to their parent. Distinct inner/outer coordinates
are retained; loop composition must not reparse all internal operations or
enumerate their iteration product. The outside read `S[q]` after a loop writing
`S[k]` selects `k=q` when in-domain, not `N-1`. Loop-dependent branch partitions
must remain attached to updates; they require the reviewed choice-transfer rule
before being claimed complete.

Actual target projection must respect the pinned Program boundary: serial outer
Loop / inner Pipeline is representable, but a periodic body containing another
unexpanded Loop is not. Same-scope recurrence maps to Pipeline dependencies;
cross-scope completion maps to the corresponding structural boundary, not an
illegal cross-Pipeline endpoint. The projection must retain iteration ranges,
physical allocation/lifetimes, operation work and source attribution.

## 3. Integration and retirement

3A feeds future scope transfer; it is not called alongside the legacy global
candidate/shadow resolver. No old resolver is extended. Remove the old independent
loop/version selection at the previously agreed production migration gate, once
the scope-summary and actual four-example consumers have passed review.

Plan review precedes implementation; code review follows oracle/real-consumer
validation. Record timings and limitations. Do not claim production coverage
improvement merely because coordinate algebra passes its fixtures.

## 4. 3A validation record

Pinned CPU environment: TileLang 0.1.12 and TileSight
`75428c41b7a1127497151a3db4316a1223d342cf`; no new GPU/NCU collection.

- R1 `/tmp/recursive-slice3a-r1.X2BkYO`: 84 passed, 1 failed in 25.73 s.
  The failing singleton expectation did not account for prior exact-domain
  normalization specializing a coordinate. The revised test distinguishes
  constant-image disjointness/invariance from a nonempty affine map whose trip
  intersection is empty. No slope is reconstructed from numerical samples.
- R2 `/tmp/recursive-slice3a-r2.fMfObY`: 147 passed in 23.31 s across temporal
  maps, sequence state, domains, regions, access facts, source events and
  provenance. Three temporal fixtures exercise public Program/analyze and the
  effective DAG using official bound costs: distance two, same-round RAW and
  read-before-write WAR without fabricated previous-round RAW.
- Clean overlay `/tmp/recursive-slice3a-clean.Ax88fT`: 85 passed in 22.56 s.
  This is `git archive 18c9043` plus only TemporalRegionMatch, temporal.py and
  test_temporal_regions.py. It has none of the unrelated dirty experimental
  modules. Four recursive/region/sequence/temporal suites were run.

These are fixture/component results, not new-path four-example migration or
production coverage measurements.

Independent R2 code review: PASS for the pure affine map service and bounded
consumer fixtures. The reviewer ran four suites on R2 (85 passed in 23.80 s)
and the temporal suite on the clean overlay (17 passed in 0.94 s). Additional
read-only, fixed-seed review instrumentation checked 180 two-dimensional cases
with positive/negative strides, different starts and partially overlapping
regions. For exact results, all overlaps agreed with the unique equal-image
map; empty/disjoint results omitted no overlapping pair.

The review checked finite-width intermediates, singleton specialization, axis
origins versus effective domains, and unresolved partial matches. No blocking
finding remains for 3A. This is not approval of 3B, generic reaching-version
selection, WS projection, production cutover or complete RI06 acceptance.

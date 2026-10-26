# P1-owned Pipeline access regions

## Previous implementation and replacement boundary

The previous ordinary dependency visitor built contextual affine envelopes in
`dependency_pass/ranges.py`, attached them to regional events, and allowed an
exact full region to satisfy an enclosed symbolic read. An envelope could prove
disjointness or containment but never acted as a must-write region. Loop export
then erased exact boxes into whole-loop may-access summaries. That orchestration
consumed the older selected structure and is not appropriate for P2.

P2 instead consumes one P1 Pipeline, its normalized target tree, OperationInstance
bindings and retained element domains. Its state and closure kernels must keep
relative Pipeline coordinates. Do not import the old ranges/regional/ordinary
implementation. Shared integer geometry and the existing expression-query and
checked coordinate-normalization services remain infrastructure; no source
parser, workload solver or alternate dependency visitor is introduced.

## Files and ownership

Create `semantics/scheduling_plan/access_regions/`:

- `projection.py`: move the current native Pipeline access adapter here; bind
  P1 instance/domain facts and retain query results.
- `domains.py`: collect only P1 retained element-domain ancestry, exact instance
  bindings and physical participation bounds, keyed by stable query symbol IDs.
- `footprints.py`: immutable coordinate domains and pure affine image rules.
  Produce exact dense element footprints separately from may-touch bounds.
- `geometry.py`: move the existing P2 same-round region algebra here; add bounded
  containment/disjointness and relative-overlap qualification.

Remove `pipeline_projection.py` and `pipeline_regions.py` and update their callers
and tests. Do not leave compatibility wrappers or duplicate implementations. Old
`dependency_pass` files remain for their still-active old consumer; P2 has no new
imports of its range/frontier/visitor logic. Their retirement belongs to the
public-path switch, not this access-region checkpoint.

## Coordinate roles

| P1 fact | Access interpretation |
| --- | --- |
| Pipeline axis / outer temporal coordinates | Remain symbolic; never eliminated by a whole-domain envelope |
| Exact inner instance binding | Substitute only its actual value, as currently done |
| cap16 representative | Not an actual address; preserve the existing unresolved geometry marker |
| Retained element/vectorized domain | May summarize the operation's iteration image; not an extra Pipeline round |
| Physical thread domain | May bound addresses; does not equate two shared accesses or eliminate private-owner correlation |

Derive retained element domains from target `element_domain` ancestors, not the
original loop kind alone (a vectorized loop may still have temporal metadata).
Apply only exact instance bindings to those domain headers. Preserve domain source
identity and bounds in the report. Unknown domain bounds remain explicit and
never acquire a guessed extent. Do not enumerate Pipeline rounds or threads.

## Exact footprint versus may-touch bound

The access region retains original queried dimensions and its coordinate-domain
facts. For an element axis appearing in only one address dimension, eliminate it
into an exact contiguous interval only when its entire domain fills that interval.
For affine independent axes, sort strides by magnitude and require each step to
be no greater than the already covered contiguous span. Handle negative strides,
singleton and empty domains. Diagonal/correlated dimensions and sparse strides
stay symbolic. Thread axes are not promoted into exact full writes in this step.

Separately compute an affine outer bound over known element/thread domains while
leaving Pipeline/outer axes symbolic. Bounds can establish disjointness. An exact
region containing another access's entire bound establishes full coverage of that
access; a sparse write's bound never eliminates an earlier version. If only a
partial intersection with a symbolic/sparse set is known, retain its state.

The region algebra exposes exact intersection, full containment, empty, or unknown.
For containment it records which original side is fully covered, not a fabricated
rectangular intersection. State subtraction removes only a wholly covered side
or an exactly represented partial intersection. Partial slicing preserves source
attribution; may-bound information is recomputed from the resulting dimensions.

Relative closure first tries exact symbolic geometry. When only bounded geometry
is available, its distance family is a candidate, not a dependency. Validate the
shifted pair with the same exact/containment rules before emitting an edge. Unknown
partial symbolic coverage remains local diagnostic, and may families are not
claimed complete. Never replace an unknown relative distance with one. Cost
weights cannot scale domains, footprints or distances.

## Validation and completion criteria

Independent design review precedes implementation; independent code review follows.
Test dense/sparse/negative element strides, multidimensional diagonal correlation,
thread-private owner correlation, symbolic Pipeline axes, exact versus cap16,
full-tile containment, partial updates, and bounded relative closure. Native tests
must exercise P1 vectorized domains and shared thread-indexed reads rather than
building artificial footprints alone. Preserve P1/source and workload results.

Run the relevant native regression suite and the existing real GEMV probe. Review
how the 17 a_local and 16 b_shared diagnostics change; do not add rules merely to
force their count to zero. No full catalog scan-driven repairs, default latency
switch, WS migration or workload changes in this checkpoint.

## Implemented checkpoint and validation

The independent design review and subsequent code review passed. Code review
identified mixed affine/modular dimension correlation (`(j, j % 2)`); the final
implementation counts symbols in both forms and does not promote a dimension
when another coordinate form cannot be inspected.

Validation on 2026-10-26:

- Local pure geometry/state/recurrence regression: 55 passed.
- Native TileLang regression, including P1 selection, expansion, Pipeline state
  and closure: 199 passed (5.54 seconds).
- TileOps `gemv-smallbatch-m1-n2048-k8192`: 67 endpoints preserved; same-round
  coordinate diagnostics decreased from 16 to 0 and cross-round memory findings
  from 33 to 0. Cross-round memory edges changed from 3 to 20 (1 RAW, 3 WAW,
  16 WAR); aggregate event edges changed from 124 to 141. These include the
  next-iteration reuse constraints, not 33 blindly generated replacement edges.
- Memory recurrence remainders decreased from 37 to 4. Remainders are retained
  access demands, not a claim that whole-loop entry/exit analysis is complete.

Native evidence is retained in
`/data/home/ang.gao/development/p2-access-20261026-r1/`:
`native-tests-final.log`, `ordinary-probe.log`, and `ordinary-smoke.json`.
The preceding comparison is `p2-closure-20261026-r1/ordinary-smoke.json`.
TileSight revision: `75428c41b7a1127497151a3db4316a1223d342cf`;
TileOps revision: `ec7637d9bc886aceb861a4c99782ac9b42c614cf`.

This validates the access-region checkpoint only. The P2 report still states
partial relation analysis, whole-loop boundaries not run, and Program emission
not run. No default latency-path switch or whole-catalog acceptance is implied.

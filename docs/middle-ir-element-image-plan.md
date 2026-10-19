# Exact Contiguous Images of Logical Element Scopes

Date: 2026-10-19. Base: `aed170b`. Status: checkpoint B1 plan and bounded code
independently approved.
Parent plan: `middle-ir-participant-state-plan.md`, checkpoint B.

## Objective and boundary

The frozen GELU source has nested parallel logical axes with extents 128 and 16
and addresses `i * 16 + j`. The current region normalizer accepts only one
unit-stride lane per dimension, leaving this contiguous tile image unresolved.
Extend that same normalizer. Do not add a parser, dependency resolver, physical
register-layout analysis, or operation-order transformation.

This step establishes exact access geometry, not element-scope state closure.
Serial loops retain their original issue order. It does not decide that all
instances of one operation can be moved before another operation. Scalar state,
stage-selector control, and WS synchronization remain subsequent reviewed work.

## Algorithm

1. Use the existing effective domain, guard checks, original-expression finite
   width checks and opaque lane identities. Never restore declaration extents.
   Duplicate lane identities are an explicit local interpretation gap.
2. For a dimension with extent one, preserve the existing exact single-lane
   unit-stride capability inside the same helper: substitute the effective lower
   coordinate, then check `index == lower + (lane - begin)` with safe int64
   intermediates. This covers lossless widening and narrowing known safe on the
   effective domain. Never strip Cast nodes or infer linearity from dtype alone.
   For the remaining cases with participating logical lanes,
   ask the pinned TVM `arith.detect_linear_equation` for coefficients. Its public
   contract is `index = sum(lane_i * coefficient_i) + base`, invariant of the
   selected lanes. Reuse this algebra helper rather than parsing printed text.
   A failed decomposition or a coefficient/base still depending on a selected
   lane retains a local gap; no alternative guessed decomposition is used.
3. Require each varying contribution's coefficient to simplify to a nonnegative
   integer constant. Zero coefficients are broadcasts and do not expand the
   footprint. Single-coordinate axes contribute to the origin, not cardinality.
   Reject negative/nonconstant coefficients in this bounded extension.
4. Sort the positive coefficients of axes whose effective extent exceeds one.
   Starting with width one, require each coefficient to equal the accumulated
   width, then multiply by that axis's effective extent. This is an exact dense
   mixed-radix image, not a bounding-box approximation. For example, full
   `i*16+j` is dense; narrowing j to [2,6) with multiple i values leaves holes and
   must remain unresolved. No strided union is invented.
5. Obtain the lower coordinate by substituting each lane's effective beginning
   into the original already-checked expression. Preserve independent CTA or
   temporal symbols in that expression. Use the existing mathematical int64
   endpoint checks for the resulting half-open interval.
6. Track the contributing lane identities across output dimensions. Reusing a
   varying lane in two dimensions remains a correlated image, not a Cartesian
   box. Unused/broadcast axes do not manufacture an address dimension. A unit
   source extent is required for this flattening; overlapping per-lane regions
   of larger extent retain the existing gap.

WorkMeasure and AccessFact remain unchanged. In particular, broadcast access
footprint may be smaller than executed work, and a physical-thread axis must
not multiply the image or the logical operation count. Existing same-frame and
on-demand byte-alias comparisons continue to consume TileRegion as before.

## Acceptance

- Two and three logical dimensions, permuted lane order and nonzero origins.
- Singleton dimensions and broadcasts, including a symbolically cancelled lane.
- Effective narrowing that remains dense versus narrowing that creates holes.
- Diagonal/correlated output coordinates, repeated opaque lane declarations,
  same-spelled distinct Vars, nonconstant/negative coefficients and nonlinear
  maps remain explicit local gaps when not exactly represented.
- Original finite-width overflow is still detected before simplification;
  endpoint bounds are not allowed to wrap. Large extents use symbolic arithmetic,
  not coordinate enumeration in the implementation.
- Existing unit-stride widening and effective-domain-safe narrowing remain
  supported, including nonzero origins. Out-of-range narrowing stays a gap.
  Multi-lane casts not handled by the affine helper remain outside this slice;
  no general cast-rewriting pass is introduced.
- A small independent coordinate-set oracle checks exact successful images and
  absence of fabricated points for holey cases. Enumeration is test-only.
- Recapture frozen GELU through the new recursive entry. Construct access facts
  directly from its actual scalar store/load operands and effective logical
  axes in a test vocabulary callback; do not invoke the old resolver. Its
  `i*16+j` image must be [0,2048), its logical count 2048, and physical threads
  128 without a duplicate multiplier.
- A focused fixture passes the normalized logical tile and unchanged measured
  work through the real official Program/analyze interface, with no fake Timing.
  This validates interface consumption, not the full GELU production pipeline.
- All prior 271 tests pass in a clean candidate, with elapsed time recorded;
  independent code review follows before acceptance of this slice.

## Scope and retirement

The single-unit-lane case becomes a special case of the same image helper, not
a parallel implementation. Do not retain two authorities for the same geometry.
No production selector or old-resolver fallback is introduced. The parent plan
still owns full production cutover and retirement after four-example acceptance.

## Validation record

The independent plan review approved the dense affine image as a sufficient
condition, not a general polyhedral image solver. The candidate is `aed170b`
plus only the region helper and its focused tests. TileLang is 0.1.12 and
TileSight is `75428c41b7a1127497151a3db4316a1223d342cf`.

- R1: **294 passed in 26.87 seconds**, no skips. Inspection of the upstream
  linear detector then identified a compatibility gap not covered by that test
  set: a Cast containing a lane is not decomposed. A direct comparison against
  checkpoint A confirmed that both int64 widening and in-range int8 narrowing
  unit-stride accesses had regressed to unresolved images.
- The independent reviewer approved retaining the exact unit-stride identity
  inside the same helper. Added widening, safe narrowing, nonzero-origin and
  overflowing-narrowing tests; no Cast is unconditionally removed.
- R2: **299 passed in 34.99 seconds**, no skips, including all previous 271
  tests. The real frozen GELU scalar read/write operands normalize to [0,2048),
  with 2,048 logical elements and 128 physical threads kept separate. The focused
  official Program/analyze fixture consumes the image and unchanged work without
  invoking the legacy dependency resolver or supplying synthetic Timing.
- Independent final code review: **PASS**, no remaining blocker. The reviewer
  reran four suites (**109 passed in 18.65 seconds**), checked 300 random affine
  maps against independent coordinate sets (all 19 admitted images were exact),
  and checked 20 signed/unsigned widening/narrowing boundary cases.

These results do not establish copy semantics, element state closure, complete
GELU latency, or four-example report acceptance. Scalar state and stage selection
remain the next reviewed design task.

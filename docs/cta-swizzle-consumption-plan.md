# CTA Dispatch Mapping Consumption

Status: checkpoints A and B implemented, independently code-reviewed and
natively verified; original compiler-plan protocol failures remain a separate
downstream slice.
Parent: `legacy-refusal-inventory.md`. Candidate base: `820d8d2`.

## Observed failure, not an ignored annotation

Two unchanged catalog tests were rerun against the current recursive entry on
TileLang 0.1.12 and TileSight `75428c41b7a1127497151a3db4316a1223d342cf`:

| Case | Planned physical grid | Actual attribute | Current result |
| --- | --- | --- | --- |
| `bmm-f16-b2-8192` | `(64, 64, 2)` | `tvm_tuple("rasterization2DRow", 10)` | partial: unconsumed attribute |
| `unmapped-gemm-basic-f16-8192` | `(128, 128, 1)` | same | partial: unconsumed attribute |

The original two `test_real_compiler_pipeline_wait_uses_physical_epoch` cases
failed in 16.13 seconds; neither reached its dependency assertions. Native logs:
`/tmp/visitor-domain-migration-r1.ukRpZS/swizzle-baseline.log` and
`swizzle-scope.log`. The latter includes the planned TIR and final device facts.
Both attributes wrap initialization, the pipeline loop, and output operations.
These results do not establish that downstream protocol tests will pass once
the attribute is consumed.

The old visitor silently traversed this attribute. Restoring that behavior by
ignoring it would omit a cache-relevant coordinate transformation. This is a
semantic consumer gap, not merely an unnecessary exception.

## Primary-source contract

TileLang 0.1.12 migrated-source locations (this source snapshot has no Git
metadata; identity is recorded by SHA-256 rather than an invented commit):

- `tilelang/language/annotations.py`, `use_swizzle`: constructs the attribute;
  disabled swizzle emits none.
- `src/cuda/codegen/codegen_cuda.cc`, the
  `threadblock_swizzle_pattern` case: decodes `tvm_tuple(function, panel_size)`
  and introduces a lexical `blockIdx` replacement before visiting the body.
- `src/tl_templates/cuda/threadblock_swizzle.h`: exact row/column permutations,
  odd-panel reversal, final partial-panel stride, and unchanged batch Z.
- `ClusterInfoExtractor` and the same codegen case: cluster X changes the
  permutation; Y/Z must be one, and the panel argument is divided by cluster X.

Source SHA-256 values:

| File suffix | SHA-256 |
| --- | --- |
| `language/annotations.py` | `5c575c86c82a0cfd002c4524d81dec30e8758ed955a9ace2c85928f37920e700` |
| `codegen/codegen_cuda.cc` | `6ab01b478bf8d10fa6e30f0745d76a000c07998a2b33f7174cd257a1b1ad3f4e` |
| `cuda/threadblock_swizzle.h` | `37b8b17dda33204c494586eeabebc6d8d08cec808c67bac46e8d847fd1f9517a` |

Pinned TileSight source locations:

- `modeling/program/builder.py`, `KernelBuilder.__init__`: accepts
  `dispatch_order`; `work_axes` reverses the input grid into last-axis-fastest
  contract order. The adapter's existing X-first grid is therefore intentional.
- `modeling/program/contract.py`, `ExplicitOrder`: serializable exact grid
  permutation. `PanelSwizzle` is not an equivalent replacement for TileLang's
  serpentine row/column functions.
- `modeling/program/cache_binding.py`: non-panel mappers feed
  `launch.instance_coordinates()` into `ExplicitTraversal`; wave ordering and
  cache estimation remain official TileSight behavior.

The mapper describes the modeled dispatch order, not a claim that concurrent
SM memory requests occur in an exactly observed order.

## Single semantic route

1. Decode this known attribute once using a shared semantic helper. Retain its
   source occurrence, function kind, panel width and lexical scope. Do not add
   another structural visitor or a kernel-name rule.
2. The recursive interpreter visits the body and preserves its regular logical
   CTA coordinates, temporal axes, products, effects and dependencies. Local
   decoding failures remain named gaps; unrelated siblings are still visited.
   Recognition is not equivalent to successful launch-level consumption.
3. The existing recursive-to-neutral projection determines whether the scoped
   coordinate interpretation can be represented by one launch mapper. Preserve
   the accepted mapping in a typed neutral-program field, not only a note.
4. Generate the exact physical-X-fastest to logical-coordinate permutation.
   Convert logical coordinates through the normalizer's grid-axis split map,
   then reorder tuples into the official builder's reversed work-axis order.
   Use one coordinate sequence for both the mapper and any CTA-dependent work
   grouping. Never retain linear work-unit runs alongside a swizzled mapper.
5. Emit the official `ExplicitOrder` via `KernelBuilder(dispatch_order=...)`.
   Operations and pipeline dependencies are unchanged. TileSight consumes the
   mapper for cache traversal and launch-level analysis.
6. Include a compact dispatch summary in the public program payload and notes:
   mechanism, width, source, physical/logical axis correspondence, mapper type,
   count and scope. Keep the full permutation in the official Program; do not
   flood HTML with thousands of coordinate rows. Model and joint emission must
   use the same field and helper.

## Scope and coordinate integrity

A launch mapper applies to all work in that launch. A lexical CUDA attribute
does not automatically have that scope. The projection must inspect the
existing structured source and interpreted occurrence metadata:

- One active, launch-wide mapping covering all CTA-dependent evaluation and
  work can be consumed. CTA-independent initialization outside the attribute
  does not change that conclusion.
- Do not globalize an attribute nested in a temporal loop, a thread partition,
  or a nonconstant conditional, nor assume repeated/nested attributes are one
  invocation. Keep a precise scoped-mapping gap until such composition has a
  real consumer. Syntactically inactive attributes do not affect the launch.
- A CTA-dependent scalar evaluated outside the remapped scope retains its
  original coordinates. It must not silently become a logical-coordinate
  scalar merely because a later use is inside the scope. Such mixed-coordinate
  programs need an explicit representation; this slice must identify the gap.
- Bind axes by actual physical block/CTA tags and variable identities, never by
  variable spelling. Missing unit Y/Z axes are implicit ones; retain batch Z.
- The CUDA template uses final `gridDim`, not a source work-count total. Resolve
  and compare final device X/Y/Z extents against the original planned physical
  grid before applying splits. Equal products with different shapes are not
  equivalent. An unresolved or mismatched shape is a local mapping gap.
- Panel width must be a positive, signed-32-bit-representable integer. The template's unsigned 32-bit
  intermediate arithmetic must not overflow for an accepted grid/panel, unless
  the implementation explicitly models that arithmetic. Do not assume Python
  unbounded-integer results describe wrapped CUDA arithmetic.
- Preserve split-axis identity: if X becomes `(lo, hi)`, apply
  `lo=x % factor`, `hi=x // factor` after swizzling the original X. Validate the
  exact normalized coordinate set, not only the number of generated entries.
- Do not assume cluster size one from missing fields in the current
  `DeviceFacts`. Check the relevant planned/final compilation facts. Cluster
  information and official launch context must agree before emitting a
  cluster-aware mapping. A cluster path without that consumer stays explicitly
  incomplete; it is not approximated by a noncluster permutation.
  Preserve the presence of `cluster_dims` separately from its tuple value:
  explicit `(1, 1, 1)` still selects the WithCluster CUDA template, whose signed
  intermediate arithmetic differs from the noncluster template. This slice
  consumes only an explicitly captured noncluster launch.

This slice implements the two noncluster row/column mechanisms and the complete
normalization/emission path for them. Cluster-aware launch integration is a
separate execution-environment change if not already available. This does not
remove it from the overall goal or reclassify affected cases as complete.

## Exact noncluster transformation

For original coordinates `(x, y, z)`, let `b=x+y*X`, `N=X*Y`, width `w`.
Row mode uses panel size `w*X`; column mode uses `w*Y`. Let `p=b//size`,
`o=b%size`, and `stride=w` except in the last panel, where it is
`(N-p*size)//X` for row or `//Y` for column.

- Row: `x'=o//stride`, reversed to `X-1-x'` for odd panels;
  `y'=o%stride+p*w`.
- Column: `y'=o//stride`, reversed to `Y-1-y'` for odd panels;
  `x'=o%stride+p*w`.
- `z'=z` in both modes.

Enumerate original X fastest, then Y, then Z. This is a finite permutation, not
per-CTA pipeline construction. Avoid generating the same sequence repeatedly.

## Verification and retirement gates

Before implementation: independent review of the decoder, lexical-scope rule,
axis conversion, work-group order and official cache consumer.

After implementation:

1. Pure permutation tests use independent expected coordinate lists for both
   modes, odd panels, partial last panels, width greater than an extent,
   singleton axes and multiple Z batches. Test bijection and bounds.
2. Native TIR tests cover the actual tuple attribute, preserved recursive body,
   disabled/dead attributes, unknown mechanisms, malformed tuples, conditional
   and repeated scopes, and CTA-dependent values crossing the scope boundary.
   Incomplete scope consumption must not erase the interpreted body.
3. Emission tests inspect official work-axis names and exact coordinates,
   normalized split axes, CTA-varying work-unit membership/order, and actual
   cache traversal input. Checking only an attached note is insufficient.
   For a mapped launch, joint observation association must match original
   physical X/Y/Z, not just the grid product: reject adoption of an observation
   with equal CTA count but different shape. Test model and joint report
   preservation of the same dispatch metadata and official mapper.
   Include equal-product/different-XYZ device grids and joint observations,
   zero/negative/oversized panels, and unsigned intermediate overflow cases.
4. Rerun all 17 affected original compiler-plan tests without weakening their
   physical-epoch, completion, mutation or short-domain assertions. Classify
   downstream failures separately rather than folding fixes into this change.
5. Rerun GEMM/GQA/GELU/Sum work/protocol/timing and public report bundles. No
   swizzle attribute means no mapper or timing change. Any changed result must
   be traced to an actual mapper difference, not accepted as incidental drift.
6. Independent code review, commit, then retain the result for the unchanged
   final full-suite and 273-case comparison. Do not claim restored catalog
   coverage from the two test cases alone.

Retire only the blanket unknown-attribute classification for this decoded
semantic family and any obsolete test expectation that it is ignored. Do not
remove general unknown-attribute diagnostics, reuse the old structural visitor,
drop protocol checks, alter catalog kernels, or add replacement catalog cases.

Implementation checkpoints, each independently reviewed: (A) typed mapping
contract and exact pure coordinate transformation with oracle tests; (B) source
scope consumption, normalized-axis/work-group mapping, official emission and
joint/report integration; (C) unchanged native protocol and four-example
regression. Checkpoint A alone restores no catalog case and must not be reported
as completed public integration.

## Checkpoint A evidence

Added the source-bearing `CtaSwizzle` fact and one pure noncluster coordinate
implementation. No public visitor classification, mapper, work grouping,
latency or report behavior has been changed yet. Geometry helpers do not imply
scope, device-grid or cluster acceptance.

- Local Python 3.14: geometry and shared contract tests, 68 passed in 0.50 s.
- Native Python 3.12 / TileLang environment: geometry, contracts, recursive
  kernel context and recursive materialization retirement, 135 passed in
  11.17 s, no failures or skips. Candidate:
  `/tmp/cta-swizzle-a-r1.vWWz3F`; `cta-swizzle-a.log` and `cta-swizzle-a.xml`.
- The tests include independent expected row/column coordinate lists,
  permutations over singleton and batched grids, odd/tail panels, oversized
  panels, unsigned intermediate bounds, and lazy generation on a large grid.
- These results do not rerun or change the two original partial catalog cases.
  Checkpoints B and C, and final full-catalog acceptance, remain required.
- Independent code review: PASS. The reviewer checked the actual TileLang
  header and its hash, independently ran all 65 geometry tests (0.39 s), and
  inspected the native 135-test XML with no skips or failures. Caller search
  confirmed the helper has not yet changed any public admission or emission.

## Checkpoint B evidence

The recursive interpreter now retains the scoped CTA mapping fact. One shared
projection validates its launch scope and final physical XYZ, normalizes split
axes, and supplies the same logical-coordinate sequence to work grouping and
the official `ExplicitOrder` mapper. Model and joint paths preserve this field;
JSON, HTML, CSV and Perfetto carry a compact dispatch summary. No new pipeline
events are fabricated for report presentation.

The actual native swizzled-copy integration test inspects the official cache
consumer's `CacheProblem` traversal, not only adapter metadata. It also runs
joint frequency feedback and emits both report bundles. Unit fixtures are not
replacement catalog cases and do not increase the catalog coverage count.

- Native R3: 125 passed in 10.87 s, no failures or skips; geometry, source
  projection, recursive context and shared contracts.
- Native R4: 195 passed in 226.40 s, no failures or skips, including all four
  primary examples, their work/protocol digests, fixed-residency timing and
  public report output. Candidate `/tmp/cta-swizzle-b-r4.cYSfHx`,
  `swizzle-wiring-regression.xml` and `.log`.
- Independent code review identified a missing distinction between absent
  cluster metadata and explicit unit clusters. `DeviceFacts.cluster_launch`
  now preserves that source fact. The reviewer rechecked the fix and returned
  PASS. Final native R5 revalidation: 199 passed in 227.89 s, no failures or
  skips, including the four additional capture/projection cases and the same
  four-example work, protocol, timing and report assertions. Candidate:
  `/tmp/cta-swizzle-b-r5.Rd8Lm7`, `swizzle-wiring-regression-r5.xml` and `.log`.
- Final local geometry/contracts/report tests: 74 passed in 0.57 s. This
  supplements, rather than substitutes for, the native compiler/backend run.
- Original 17 compiler-plan tests: 8 passed, 9 failed in 21.33 s. The swizzle
  attribute no longer causes their refusal. The remaining mismatch is between
  three plan statements and four retained events (the fourth is the body
  sequence container). See `compiler-plan-occurrence-binding-plan.md` for the
  separate reviewed-before-implementation repair. The negative tests must be
  rerun after binding is fixed; their present pass can mask intended checks.

Neither two restored catalog results nor a new full-catalog success count is
claimed here. Final unchanged 273-case and full-suite acceptance remain open.

# R1: Tile Regions and Transformation Attribution

Date: 2026-10-19. Status: R1a implementation plan independently approved;
R1b requires its separate detailed plan review. R1a code review is still pending.

2026-10-19 checkpoint: R1a code review found context-domain ownership and
zero-dimensional empty-image defects. The unified recursive contract in
`middle-ir-recursive-interpreter-design.md` has now passed architectural review.
Further fixes belong to its first consumer-connected slice, not an independent
range-merging algorithm in this service. Region normalization must consume the
effective domain supplied by structural interpretation, not rebind original
lane ranges. The revised region component and bounded recursive slice subsequently
passed independent review; see `middle-ir-recursive-slice1-plan.md` for exact
scope and test results. R1b/general transformation mapping remains unapproved,
and the whole R1 milestone is not complete.

Parent roadmap: `middle-ir-dependency-rebuild-plan.md`.
Official interface evidence: `middle-ir-dependency-r0-contracts.md`.

## Purpose and non-goals

Prepare the two inputs that the new scoped interpreter needs: region relations
and explicit operation transformations. Do not add another version resolver.
R1 does not select reaching writers, schedule operations, decide barrier
completion, or remove old production dependencies before their replacements
exist. R2a performs the production authority cutover.

The implementation is split into two reviewable changes. R1a is region algebra
and its fact adapter. R1b is transformation attribution. Both must finish before
R1 is complete. Neither may be advertised as coverage expansion on its own.

## R1a: Region algebra

### Reused facts and minimal records

Reuse `AccessFact`, `SourceBuffer`, `ParticipationDomain`, `ScopedAccess` and
`ExpressionContext`. Add only two records in `semantics/contracts.py`:

- `TileRegion`: original access fact; coordinate space (`logical` or physical
  allocation coordinates); a tuple of half-open axis ranges where representable;
  otherwise the original indexed image; local interpretation reasons. The
  original opaque indices, lane domains, guards and storage view remain in the
  access fact, not a second expression language.
- `RegionRelation`: `equal`, `disjoint`, `contains`, `within`, `overlap` or
  `unresolved`; optional exact intersection; interpretation reason and whether
  an on-demand byte conversion was used. No source/target execution order.

These are internal records. They must not silently treat unresolved as empty,
and must not enlarge an access merely because `coverage == "full"`.

Implementation belongs in a small `semantics/dependencies/regions.py` module.
Keep facts immutable. The module must not import `reaching_versions`,
`version_queries`, `value_versions`, or build the old quantified ledger.

### Initial support and exact rules

1. Resolve allocation identity using existing storage identity and opaque
   allocation handles. Display names, equal shapes and equal element counts
   do not establish aliases. Distinguish logical fragment coordinates from
   physical shared/global coordinates; do not infer register placement.
   Allocation identity is not logical-view identity: two logical images sharing
   opaque data are comparable only in the same explicitly declared logical
   coordinate frame. Preserve existing logical lane mappings. In particular,
   `private_lane_value` with shape one and index zero can mean a distinct scalar
   for each parallel lane, not one shared scalar. Without an exact common lane
   frame, retain the indexed image and a local unresolved reason; do not collapse
   it to a scalar box or demand physical register layout.
2. For explicit tile regions, preserve the original normalized origin and
   extent. Concrete regions are Cartesian half-open boxes. Empty extents are
   empty regions, not whole allocations. A selected scalar has extent one at
   its actual selected coordinate.
3. For element images, initially recognize identity/permutation and independent
   unit-stride affine lane maps over known lane ranges. Repeated reads may have
   the same image but retain their original executed work. Correlated digit,
   strided and nonrectangular images remain indexed images until a supported
   exact map is available; their bounding boxes do not prove coverage.
4. Compare boxes in a common coordinate frame. Equality requires matching
   ranges; containment requires containment in every axis; one separated axis
   proves disjointness. Partial overlap needs nonempty intersection in every
   axis. Symbolic endpoints use the existing expression analyzer and original
   variable identities/ranges. Distinct variables with the same printed name
   are not equal. If an ordering cannot be resolved, return `unresolved`.
5. Region geometry does not determine whether guarded writes execute or
   participants synchronize. Preserve these facts; state replacement in R2
   requires its separate order/guard/participant rules. Do not turn an arbitrary
   conditional image into an unconditional full box.
   An exact box certifies the complete Cartesian image in the supplied context.
   All access/lane predicates must simplify to true in that context before
   emitting an unconditional box. Any unresolved predicate, including a
   uniform parameter guard, remains an indexed image in R1a. Lane-dependent
   guards and coupled/ragged lane extents cannot acquire an exact-box label from
   their enclosing bounds. R1a has no conditional-box mode; guarded transfer is
   handled later without treating such an image as an unconditional cover.
6. Differing views/dtypes may request a byte comparison only when their common
   physical allocation and exact layout are available. Initial byte support is
   a known contiguous image with explicit element width, offset and strides.
   Keep gaps/strides for noncontiguous images; never compare their enclosing
   interval as if it were their exact image. Unknown layout is a local relation
   gap. No byte-lane variable is created for ordinary equal-layout tile accesses.
   Symbolic physical offsets and strides require actual opaque expressions;
   printed symbolic strings are not parsed as a substitute. Integer declaration
   literals may be read as constants, never as symbolic identity evidence.
7. Do not widen finite-width index arithmetic into unbounded integer laws.
   Algebraic rewrites requiring no wrap use existing ranges to establish it;
   otherwise retain the expression and return an unresolved comparison if
   needed. Literal host integers are not evidence that all source arithmetic
   was unbounded.
   The no-wrap check covers each intermediate arithmetic operation and narrowing
   cast, not only the final expression bounds.

The comparison API receives the relevant common coordinate context. R1 does
not solve producer iteration `i` versus consumer iteration `j`; R2b supplies
that mapping. Whole-program or per-element pair enumeration is out of scope.

### Splitting support for R2a

Provide an exact concrete-box intersection and subtraction utility. Subtraction
emits disjoint residual boxes and never enumerates elements: intersect first,
then peel lower/upper slabs along each axis. Equal subtraction returns empty;
disjoint subtraction returns the original box. Symbolic splitting is accepted
only when the analyzer determines endpoint ordering; otherwise it remains
unresolved. This utility does not decide whether a write may replace state.

### Tests and acceptance

- Equal/contained/adjacent/disjoint/partially overlapping 1-D and 2-D tiles;
  empty domains and selected scalars.
- Partial subtraction: residuals are pairwise disjoint, preserve exactly the
  uncovered set and do not grow with the number of elements. Finite small sets
  are a test oracle only.
- Two symbolic coordinates with the same name; nonzero loop starts;
  range-dependent comparison and narrowing/wrap counterexamples.
- Element permutation, duplicate reads, strided maps and correlated digit maps
  that must not be promoted to a false Cartesian image.
- Private lane scalars with shape one/index zero, different logical lane frames
  over one allocation, and equal total counts with different lane shapes.
- Lane-dependent predicates, unresolved uniform guards and coupled lane extents
  remain indexed/unresolved; they cannot produce unconditional containment or
  be used for exact subtraction. Bound true guards retain the exact-box path.
- Alias views with equal bytes and different dtypes; offset views; strided
  noncontiguous views; unrelated allocations of the same shape.
- Real captured GEMM/GQA/GELU/Sum AccessFacts as a fact-adapter smoke test.
  Record represented and unresolved image kinds without changing workload.

R1a passes only with independent review of implementation and tests in the
remote TileLang environment. Local skips do not count as passing this stage.

## R1b: Explicit transformation attribution

`EventCollector` already records source event/product identities and actual
neutral products. Reuse these identities. `SourceProductBinding` currently
describes retained object identity only; `VersionCapture` independently runs
global analysis and later tries to rediscover mappings. The replacement must
separate mapping from dependency solving.

Before changing code, enumerate actual transformations in `program.py` and the
emitter, and submit the exact contract delta for review. Each transformation
must return or register its mapping at the transformation site:

- retained operation: source product and target occurrence, operand ordinals;
- split operation: one source to multiple actual products, with operand roles;
- folded/removed operation: the corresponding retained product and coordinate
  map when defined, or an explicit unprojected/removed interpretation;
- iteration rewrite: original loop identity plus symbolic source-to-target
  coordinate substitution, not equality of printed loop names;
- final emission: the actual Builder return values already recorded by emit.

Object identity may be used during one translation but must not appear as a
serialized persistent identifier. SourceRef unions alone cannot tell which
operation or operand represents a folded operation. In particular, GQA peeled
and drained operations must not disappear from accounting merely because a
uniform loop was successfully emitted.

R1b must have a separate detailed review: this section specifies the required
interface and integration sites, not approval of an unproven reroll mapping.
Tests cover one-to-many products, repeated source spans, renamed values,
removed markers, nonidentity loop offsets and actual emitter attribution.

## Cutover and retirement boundaries

- R1a adds a region service, not a parallel version interpretation. It leaves
  production selection unchanged until R2a can consume the new result.
- R1b decouples transformation recording from global version queries. The old
  diagnostic attachment is replaced, not duplicated; obsolete transport
  contracts and its tests are removed or migrated when their callers switch.
- R2a replaces `_incoming_accesses`, `_mark_carried` and semantic decisions in
  `_ssa` with the authoritative interpreter result. Naming remains mechanical.
- By R2c, remove the old candidate/shadow engines and unused byte/query contracts
  from source and tests. Do not keep a `legacy` switch or runtime fallback.

No throughput, cache, residency, runtime collection, report formatting or
official TileSight code changes belong to R1. Any discovered issue outside
this boundary is recorded rather than silently bundled into the change.

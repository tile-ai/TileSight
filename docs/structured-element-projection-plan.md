# Structured Element Projection on the Single Recursive Path

Status: B2.1 is implemented and natively verified. B2.2 capture-time values and
use links are implemented through `048946b`; the separately approved retirement
slice in `recursive-data-binding-plan.md` removes the old group engine.
B2.2 selected on-chip reads and B2.3 remain separate incomplete work items.
Parent: `obsolete-visitor-retirement-plan.md` and B2 in
`recursive-element-body-plan.md`.

## Observed regression and scope

The identical-catalog development run at `97b34c4` reports
`groupnorm-affine-f16-m8192-d256` as partial whereas the frozen `113b992`
baseline reports it complete. Inspection of the actual planned IR identifies
three separate boundaries:

1. An element loop contains a sequence of stores rather than one terminal store.
2. A floating lexical value is loaded/computed once and used by two stores.
3. A read uses `weight[bx % 8 * 4 + j // 64]`, where `j` spans 256 elements.
   This is a dense four-element footprint with repeated accesses, not a
   256-element footprint and not an affine unit-stride image.

These are general projection/materialization issues, not GroupNorm rules.
Preserve the frozen catalog, source kernels, temporal coordinates, source
identities, WS restrictions and current partial-result discipline. The public
entry is already recursive; historical B2-before-cutover sequencing is superseded
by `recursive-public-entry-plan.md`, not by a second parser or a fallback.

## One semantic authority, distinct outputs

The interpreted tree remains the authority for sequence, branch selection,
loop kind, effective domain and binding identity. Projection may recurse over
this tree, but must not traverse TIR to re-decide control flow.

Keep three quantities separate:

- Executed element work: the number of operations and memory accesses.
- Address image: the set of locations touched, potentially with broadcasts.
- Order: source-local value and memory relations, not an invented CTA barrier.

An aggregation record accounts for a real product key and the exact eliminated
element axes. It does not itself justify a whole-tile completion edge. Existing
dependency analysis remains responsible for RAW/WAR/WAW; new source sequences
must not be flattened into artificial cross-lane completion dependencies.

## B2.1: structured element-domain consumption

Replace the perfect-nest-only walk in `ordinary_input._aggregate_source` with a
recursive projection of interpreted element bodies. Accumulate eliminated
element axes, recurse through sequence and lexical/declaration wrappers, and
lift each actual leaf product with its original event/product identity.
Retain temporal loops and thread-role boundaries; do not count them as lanes.

Per invocation, return projected structure, aggregate records and local gaps.
Commit a region's product accounting only after all its children have been
visited. A child gap must retain the other children and their diagnostics, not
turn a partially consumed region into a complete result. Preserve wrapper
effects, definitions and source locations even when removing an element axis.

Branches use existing selected domains. Their work is counted on those domains,
never once for the full parent for each child. Nonrectangular images remain
explicit local gaps until their exact representation is available. This slice
does not introduce new branch selection or silently drop an unselected-looking
source occurrence.

The operation/work stream and dependency transfer stream have separate
consumption roles. Multi-store element bodies must retain lane-local order;
where a whole-tile transfer is not justified, do not advertise
`synchronous_tile` merely because the product is a synchronous scalar store.
Test both lane-local RAW and cross-lane access patterns at the actual dependency
consumer, not just aggregation record counts.

### Concrete first-slice target contract

B2.1 first implements sequences of synchronous stores and transparent lexical/
declaration wrappers within an element nest. The target remains the existing
neutral operations and official Sequence, not a newly invented parallel region.
Lifting is a loop-interchange abstraction: each lane executes the source
statements in order, and independent lanes may be grouped by statement. This
does not claim a source CTA barrier or an exact hardware issue order.

Use the existing access relations to establish that conflicting accesses in
this region are lane-local: different allocations are disjoint; identical
injective lane maps on the same storage identify the same lane. Broadcast
read-only operands do not constrain interchange. A cross-lane conflict, an
unresolved alias map or an effect prevents this interchange and remains a
specific local projection gap with the original body intact. Do not erase the
lane axes first and then use overlapping whole-tile boxes to prove interchange.
This is a local region relation check, not a global writer search.

For an admitted interchange, keep the existing Sequence completion abstraction
and document it as the tile-level target policy. Feed actual lane-local data
relations to dependency projection; do not manufacture a synchronization event
or claim that source order independently proved a whole-tile barrier.

An element loop containing a temporal loop is not covered by this interchange;
preserve its original nesting and a specific target-projection gap. Temporal
loops enclosing the admitted element region continue to work. Branches must
still pass the existing actual activation consumer (`_consumable_branch`);
rectangular access images alone do not admit a general CTA/temporal branch.
The broader structured cases remain work in the parent goal, not silently
accepted by this slice.

## B2.2: single-evaluation lexical data values

Before vocabulary hydration, derive a definition-use plan from recursive
`BindingOutput` witnesses and invocation domains. Reuse `DefinitionInventory`
for source uses and `DefinitionProjection` for operand references; neither
component may select branches or rebind a definition. Key each definition by
its actual invocation/witness, not only its source variable name.

For data expressions, create the producer at the definition's execution point.
Consumers refer to its typed logical value, so a load or arithmetic expression
is not re-expanded at every store or moved across an intervening write/effect.
Aliases reuse the same produced value. Captured memory values survive later
writes to their original storage; physical-storage WAR/WAW remain independent
relations and must not disappear through SSA naming.

Extend hydration deliberately: a binding invocation may own its planned value
products and finalize its event once. Existing declaration-only scope hooks
remain product-free. Never publish products twice into a finalized event.
A consumer's value-operand context differs from its address
context; actual addresses continue to use the original captured context.

Reuse/refactor the expression counting and load/operand construction in
`materialization.py`, removing the old shared-destination/full-global-map-only
coupling where replaced. Do not maintain a second materializer for recursive
inputs. Registered pure expressions are handled by the common vocabulary;
unknown/effectful calls retain their local diagnostics. Unused bindings cannot
be discarded unless existing purity/evaluation semantics justify it.

Consumption records must name the actual producer and actual terminal uses.
`recursive_bindings.consume_bindings` keeps its control/address/effect role;
data-value consumption is established by emitted products and operand links,
not by marking float bindings as consumed without work.

### Identity and lifecycle changes

- Reserve a binding event once at its interpreted invocation. Validate its
  expression, record its effects and emit planned products before descending
  into its body or later sequence items; finish once and attach the products
  and keys to that binding node. Do not also register it through the old
  zero-product binding scope hook.
- Use an invocation key plus the immutable definition witness as the materialized
  value identity. Replace Var-only operand maps and SourceRef-only temporary
  maps in the shared materializer; source syntax is provenance, not invocation
  identity. Order comes from the actual recursive occurrence order.
- Resolve a use through its captured definition reference, then verify matching
  effective element coordinates and activation. Different invocations of one
  Var must not overwrite or accidentally share values. Cross-domain broadcast
  or activation that lacks an existing target consumer remains a local gap.
- The old whole-function group proof is retired, not an admission gate for
  recursive captures. Its conditional/repeated-execution restrictions are
  replaced by actual invocation domains; its intervening-write rejection by a
  producer at the original capture point. Keep real address/effect diagnostics
  and use identity. Retire superseded branches and their old traversal callers
  rather than preserving both materialization routes.

## B2.3: exact quotient access images

Extend the shared region normalizer, not a kernel-specific index matcher. For
an exact integer lane interval and a positive constant divisor, a floor quotient
has a contiguous image between its endpoint quotients. Preserve the symbolic
base containing CTA/temporal coordinates. Check original integer intermediate
semantics before simplification, as the existing normalizer does.

Start with one varying quotient coordinate plus an invariant base; use existing
affine handling for other independent coordinates. Do not infer a Cartesian
rectangle when two coordinates depend on the same lane (for example paired
quotient/remainder coordinates). Such correlations require a separate exact
image representation; an enclosing hull is not an exact dependency footprint.

The first exact quotient form is `(lane + constant) // positive_constant`
plus an invariant outer base, with a contiguous unit-step lane interval.
`(128 * lane) // 64` is not admitted by an endpoint hull, and a symbolic
CTA/temporal offset inside the quotient is not treated as an invariant-width
four-element tile. Preserve existing contributing-lane correlation checks.

Executed accesses and unique footprint remain separate. In the observed example,
256 scalar lane reads touch four weight elements. Cache reuse and workload
conversion must consume the appropriate quantity without erasing repeated work
or multiplying the footprint by the lane count a second time.

Before B2.3 implementation, run a read-only target probe through the real
`_element_operand`/`_pointwise_slice` and official Program/analyze. Record the
scalar read count, unique footprint, load and buffer shapes, consumer broadcast
map, official executed bytes, traffic and compute work. If the existing target
models a four-element load plus broadcast, retain and disclose that policy; do
not claim it performs 256 separate hardware loads. AccessFact fields alone are
not evidence that the official cost path consumes their values. Any required
target mapping change needs a reviewed amendment before implementation.

## Verification and retirement gates

Each slice requires plan approval, native tests, independent code review and a
commit before the next slice. Required tests include:

- Two independent stores; same-lane producer/consumer; overlapping or cross-lane
  reads; nested element loops containing sequences; temporal loops inside and
  outside an element scope; retained effect-only and unknown child nodes.
- Already-resolved branch domains, distinct thread roles and repeated source
  occurrences, with exact product/event inventory and no duplicate work.
- One data definition used twice, alias chains, a captured load used after a
  memory write, nonzero lane origins and distinct invocation domains. Verify
  the actual Program operands/work, not only intermediate witness identity.
- Quotient images with broadcasts, nonzero/negative starts, singleton domains,
  invalid divisors/overflow, symbolic outer coordinates and correlated axes.
  Never substitute a finite enumeration for the retained temporal relation.
- The frozen GroupNorm case end to end after all three slices, with explicit
  load/compute/store counts, dependency inspection and complete report output.
- Four primary examples against frozen work/protocol/timing references. Local
  tests skipped for missing TileLang are not native acceptance.

Retire replaced perfect-nest admission and obsolete materialization traversal
only when their consumers use these shared contracts. Do not change unrelated
full-suite assertions before their failures are classified. Final acceptance
still requires the unchanged 273-case scan and full suite; this development
regression repair is not a substitute for the parent goal.

## Independent review decisions

The first review required explicit target-order, binding-lifecycle and official
measurement contracts. The second review approved B2.1 only, with these
additional mandatory checks before eliminating lane coordinates:

- Include RAW, WAR, WAW and a write's own cross-lane conflicts.
- Use real allocation/view identities, not buffer names. An injective map must
  cover every eliminated effective lane coordinate.
- A broadcast read is independent only if no write in the region can cover it.
- Preserve unconsumed float-binding diagnostics until B2.2 is implemented.
- Add counterexamples for repeated non-injective writes, permuted WAR/WAW,
  aliased views and a broadcast read subsequently overwritten in the region.

B2.2/B2.3 require their own concrete interface/measurement review. This bounded
approval does not establish recovery of GroupNorm or of the 40 lost complete
catalog results.

## B2.1 implementation and native verification

`ordinary_input` now projects interpreted element bodies recursively instead
of requiring one terminal store. It retains source event/product identity,
scope diagnostics and inactive branches. `element_interchange` checks source
access relations before eliminating lanes; vocabulary-generated synthetic
value temporaries remain in work/operand validation but are not treated as
source-memory declarations. Source views retain the hydration contract of
contiguous declared storage. RAW/WAR/WAW and noninjective writes are covered.
The unchanged neutral/official Sequence is a tile-grouping abstraction, not an
inferred hardware barrier. Failed region projection retains the original tree.

Native evidence in `/tmp/structured-element-b21-r3.W0isPE`:

- `b21-r3.xml`: 102 passed, no skips, 211.30 seconds. This includes structured
  element tests, role/ordinary projection and four public examples with exact
  work/protocol/timing references and JSON/HTML/CSV/Perfetto output.
- `b21-final.xml`: 25 passed, no skips, 2.33 seconds, after strengthening the
  public dependent-store test to require the actual cross-source `B` RAW in
  emitted ordinary consumption, rather than any internal RAW edge.
- Local dependency-limited suite: 240 passed, 730 skipped, 2.68 seconds.
  These skips are not native verification.

Independent code review identified inactive-branch handling and requested exact
overlap-conflict and public dependency-consumer assertions. The final version
includes these corrections, nonzero origins, nested element axes, aliased and
overlapping views, effects, retained binding gaps and duplicate-invocation
counterexamples.

Four unchanged catalog cases were rerun under `b21-cases`:

| Case | Result | Evidence / remaining boundary |
| --- | --- | --- |
| `gdn-prefill-output-o-bthd-tl-s8192` | Complete | 49.49723428571428 us, identical to `113b992`; all 18 ordered official operation records match in kind/count/FLOPs/executed bytes/traffic. |
| `groupnorm-no-affine-f16-8192x256` | Partial | Multi-store projection is consumed; the floating binding remains unconsumed, assigned to B2.2. |
| `adaptive_avg_pool2d_kernel-explicit-f16` | Partial | Private lane coordinates and a temporal loop inside an element region remain explicit gaps. |
| `gdn-reduce-dh-recurrence-partials-tl-s8192` | Partial | Private lane coordinates and nested temporal loops remain explicit gaps. |

This verifies one recovered frozen case, not a new whole-catalog success total.
Do not revise the `97b34c4` development scan results or treat the remaining
three partial cases as accepted coverage. B2.2/B2.3 and the parent goal remain
unfinished.

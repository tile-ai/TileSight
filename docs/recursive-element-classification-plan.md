# Recursive Element Classification and Structured Consumption

Status: B2-A implemented and independently reviewed; later slices remain planned.
Parent: `recursive-element-body-plan.md`.

## Final responsibility split

The structure tree is the only statement representation. Recursive
interpretation owns expression state, conditions, axis ranges and definitions.
Classification identifies an axis's execution role; vocabulary extracts work
under that role; projection determines whether already-counted element axes
can be removed without changing order or dependencies.

A serial element axis is not a declaration that all iterations execute
concurrently. Neither classification nor a successful work count authorizes
whole-tile reordering. RAW/WAR/WAW and partial-sum observations remain the
responsibility of structured dependency interpretation and target projection.

The final public cutover must remove the old `_parallel`/`_flatten` traversal,
old statement-state replay and the duplicate element classifier. No old
collector may be invoked to supply production classification decisions.

## B2-A: read-only classification at recursive axis entry

Extend the existing classification seam to receive the current effective-domain
snapshot. Convert its internal callers and tests together instead of keeping
two callback conventions. The callback must be deterministic and must not
change its snapshot, bind definitions, assign scalar buffers, emit products,
or evaluate branches again. `scope_gaps` and effect inventory can query it more
than once.

The first migration slice recognizes a perfect element nest ending in one data
store. A shared, read-only query over `StatementNode` records:

- the original loop identities and kinds;
- pipeline annotations and effects that prevent element aggregation;
- the terminal store and its read/write expression identities;
- whether the store updates a control scalar;
- same-buffer accesses that can observe a different iteration.

Loop bounds remain the recursive interpreter's responsibility. The classifier
must not run a second loop-header or binding interpreter. It may consult the
incoming context for outer aliases, but bindings inside the candidate nest
remain a later structured-body obligation.

Explicit Parallel axes always retain their parallel role, including bodies
with multiple stores or effects. Failure to aggregate such a body is a
downstream gap, not permission to reclassify a parallel primitive as temporal.
For a pure single-store nest, serial, unrolled and vectorized element axes can
enter the element counting domain only when the store does not observe a
distinct destination element as a recurrence. Initial B2-A does not infer
implicit accumulations; they remain temporal until a separate reduction
contract defines their work and target consumption. Reuse the
central pure-operation and expression interpretation rules; do not maintain
another call-name vocabulary.

Check destination reads by original storage/data identity and compatible view
coordinates, not buffer object identity or display names. A shifted read through
a second Buffer object sharing the same data is still a possible recurrence.
Unknown or incompatible alias/view relationships do not establish independence.
Do not transplant the old object-only `_carried`/`_reads_other` logic as proof.

This classification is not sufficient to certify injective writes, complete
address coverage, reduction semantics or safe tile reordering. Existing
operation/access interpretation and projection must still consume these facts.
Do not weaken those consumers to make classification pass.

Inferred serial axes containing pipeline annotations, explicit effects, selected-slot
protocols, control updates, scans, internal bindings or multiple stores remain
temporal in this slice. This preserves their recursive structure rather than
raising a new global refusal. The remaining structured cases below are required
before final retirement; this slice is not the final supported-language limit.

### Acceptance

- Real Sum intake obtains the element axes from this shared query, not an old
  collector, and matches its actual tile workload and accesses.
- Independent loops with nonzero origins and singleton ranges retain source
  identities and normalized address coordinates.
- A scan, a store consuming a partial sum, a control-state loop and a pipeline
  loop are not silently turned into independent tile work.
- Shared-data aliases with shifted reads, incompatible views and unresolved
  alias relationships do not bypass the recurrence boundary.
- Explicit Parallel with multiple stores or effects remains Parallel even
  when its aggregation is not yet consumed.
- The classifier leaves the input context and definitions unchanged.
- Branch-in-loop and loop-in-branch remain recursively represented when not
  classified as element nests; no implicit fallback traversal is introduced.
- Existing lane/work accounting, recursive domains, recurrence and example
  regressions pass. Independent code review precedes commit.

## B2-B: structured element-body consumption

Extend aggregation using the interpreted tree, preserving sequence, choice,
binding and scope nodes rather than flattening descendant products.

Each projection declares exactly which axes its products already count.
Removing wrappers must retain diagnostics, effects, conditional domains and
source invocation identities. A per-lane sequence `S1(i); S2(i)` is not
automatically replaced with whole-tile `S1; S2`: demonstrate the legal ordering
using the unified access/frontier relations. Cross-lane RAW/WAR/WAW, shifted
reads, reductions and partial writes require targeted examples.

CTA/temporal choices select execution cases; element/thread predicates select
participants. They must not duplicate a full workload into every narrowed
case. Reuse existing choice partitioning and sequence composition rather than
re-evaluating TIR predicates.

## B2-C: definition work and event lifecycle

Use the actual recursive `BindingOutput` witnesses and parent identities.
Convert definition ownership inventories from source-only joins to invocation
identity where needed. Select materialization before consumer expressions
are expanded and priced; repeated consumers must not each charge the definition.

Definition work needs an explicit product/event entry with original source
attribution. Do not put work inside the existing effects-only scope hook or
finish an event twice. A definition with a lexical body must execute its
definition product and then its body; attaching products to a wrapper must not
cause the dependency visitor to skip children.

Repeated definitions, intervening writes and conditional/loop scopes require
version-aware use records. Capture alone is not proof of correct materialization.
These changes require a concrete contract and separate review before implementation.

## B3 and final retirement

After all structured cases have target consumers, switch the public entry once:
recursive interpretation → vocabulary/work → structured dependency projection →
official Program/analyze → reports. Delete replaced traversal, replay and
duplicate classification, retaining shared operation vocabulary and evidence
contracts.

Acceptance remains the four primary examples, baseline-success comparison,
full tests and the identical fixed catalog. Intermediate intake or classifier
success does not establish complete latency or full language coverage.

## Review boundary

The independent plan review approved B2-A after explicitly preserving Parallel,
excluding implicit accumulation from the first classification slice, and
requiring storage-identity-aware recurrence checks. B2-B/C and the public
cutover still require their own concrete plans and reviews.

## B2-A verification

The read-only classifier is shared by recursive vocabulary intake. It checks
original as well as substituted reads so known buffer contents cannot erase a
recurrence candidate. Symbolic index simplification prevents cancelled axes
from being mistaken for varying writes. Unresolved pointer views remain
temporal, not a new global refusal.

Native TileLang validation:

- Final focused classification and integration bundle: 100 passed, 4.54 s.
- Expanded bundle: 614 passed and one obsolete fixture failed, 477.30 s.
  The fixture tested temporal-coordinate preservation but implicitly relied on
  the former default classification. Independent review approved making its
  temporal premise explicit while retaining every original assertion.
- Final corrected projection and classifier files: 43 passed, 3.31 s,
  no skips. Production code did not change between the expanded run and this
  verification. This is combined evidence, not a claim of one all-green
  expanded run.
- Local environment: 220 passed and 612 skipped, 2.68 s. Dependency-related
  skips do not count as native validation.

Real internal intake collected GEMM 6 products/53 events, GQA 65/167,
GELU 3/14 and Sum 5/17. GEMM/GQA still retain registration diagnostics for
layout and barrier initialization. Ordinary aggregation of GELU and Sum
projected all products without local transfer gaps; physical obligations
still prevent a complete-summary claim.

The public entry has not switched. These results do not establish increased
catalog coverage or retirement of the old traversal. The next bounded plan is
`recursive-ordinary-consumption-plan.md`.

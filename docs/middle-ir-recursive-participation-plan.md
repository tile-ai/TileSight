# Participation Domains and Work Accounting

Date: 2026-10-19. Base: `a7eaa7b`. Status: plan and bounded code independently approved.
This is the first concrete 3C.3 slice. Ordinary conditional transfers (3C.2)
already have an approved implementation. This slice does not turn participant
choices into ordinary alternative executions or claim WS dependency completion.

## 1. Purpose and ownership

The recursive interpreter already carries opaque axis identities, effective
ranges and predicates. Element and physical-thread axes must now produce usable
work-accounting facts, without being mistaken for temporal repetitions. Reuse
that EffectiveDomain directly. Do not parse predicate strings, rebuild a tree,
enumerate threads, or infer a role from an operation name.

The immediate deliverable is a single domain-measure helper integrated into
RecursiveNode leaves, plus explicit work-basis scaling consumed by a real target
test. Source region normalization and subsequent participant dependency closure
consume the same domain; no range is rebound from its declaration.

## 2. Central contracts

Add DomainMeasure in `semantics/contracts.py`:

```text
domain: EffectiveDomain
logical_elements: int | None
physical_threads: int | None
gaps: tuple[str, ...]
```

Attach an optional `measure` to RecursiveNode, after existing fields. Nodes
created by older fixtures remain valid, but absent measures are not silently
invented by numerical consumers. Each executable leaf receives a measure of the
same snapshot supplied to its vocabulary callback. Empty leaves receive no work.
Any later node refinement uses one `refine_node(node, domain)` helper to update
the domain and its measure together. A measured node maintains
`node.measure.domain is node.domain`; old snapshots remain unchanged. This
helper reuses the same measure_domain function, not a second counter. Work
consumers take the current node's measure rather than an earlier cached result.

`logical_elements` is the product of effective serial_element/parallel_element
axis extents, not the declared extents. With no element axes it is one scalar
coordinate. `physical_threads` is the product of classified thread-axis extents;
with no explicit thread domain it is None, not an assumed CTA size. A physically
bound singleton thread yields one. An empty domain yields zero execution.

Temporal and coherent_parameter axes remain in the domain but never multiply
either count. Their roles are repetition and case selection respectively. Unknown
axis classes, missing/nonconstant ranges, non-exact residual predicates, duplicate
axis identities/variables and extra unclassified ranged coordinates retain local
measurement gaps. No numeric total is asserted from such a partial measure.

Multiple thread axes count a Cartesian participant set; mixed thread/element
boxes remain distinct dimensions, not evidence for a thread-to-element layout.
Non-box predicates retain their existing domain gap. Strided modulo predicates
are not broadened to intervals or enumerated in this slice.

Add an optional physical_tag to ExecutionAxis. Interpret actual source bindings
in the existing recursive visitor, limited to `thread_extent` AttrStmt whose
IterVar tag is exactly threadIdx.x/y/z, and For.thread_binding with those tags.
Preserve opaque variables and the tag; two different variables bound to the same
physical tag are not independent axes. Unresolved origin/extent, duplicated tags
and disagreement between For.loop_var and binding.var remain local gaps. Do not
guess an alias by spelling. A thread For cannot become a temporal loop even when
a generic loop-classification callback is supplied. For an absent IterVar domain,
thread_extent defines a zero origin. Explicit physical origins must also be zero
in this slice; nonzero physical origins retain an interpretation gap rather than
being shifted like ordinary serial loop coordinates.

Physical-axis scopes restore their parent domain on exit. Other attributes and
blockIdx bindings retain their current unimplemented structural result; this
change does not make arbitrary wrappers transparent or infer role/sync semantics.

## 3. Explicit units, not implicit multiplication

Provide `scale_work(measure, units, basis, *, unit_domain=None)` returning a small central WorkMeasure
record containing the domain measure, basis, units, optional value and gaps. This
is arithmetic work accounting, not a cost model or a register allocation model.
`units` must be a finite nonnegative numerical per-basis quantity. Unsupported
quantities/bases retain a local gap instead of guessing their numeric value.

| Basis | Scale | Intended interpretation |
| --- | --- | --- |
| `per_tile` | 1 | A collective tile quantity already includes its logical elements |
| `per_element` | logical_elements | One scalar expression per logical coordinate |
| `per_thread` | physical_threads | One scalar instruction per participating physical thread |
| `per_thread_element` | physical_threads * logical_elements | Explicit independent per-thread local element work |

All bases yield zero on an empty domain. `per_thread` and
`per_thread_element` require a known physical domain. The mixed basis requires an
explicit caller choice; it is never inferred merely because both axis types are
present. One logical tile expression does not multiply the CTA thread count.
Work per temporal iteration remains per iteration; the existing Loop projection
owns the trip multiplier. A coherent parameter range is not work to execute.

The vocabulary/projection supplies the basis based on operation semantics. This
slice does not reinterpret all existing Op.ops/AccessFact counts or multiply them
again. Existing cost binding and cache models remain unchanged.

For scalar bases, units are explicitly unscaled per-basis quantities, never an
already aggregated Op.ops/AccessFact quantity. For `per_tile`, unit_domain is
required and identifies the exact effective domain that owns the aggregate.
It must match the measured box and classified axis identities; otherwise retain
an aggregate-domain work gap. A full-tile aggregate cannot be copied into each
box of `i != 2` and counted twice. It must either remain one whole-domain quantity
or be independently derived for each subdomain. The scaler cannot infer that
derivation from the numeric value or divide it by a guessed active fraction.
Retain unit_domain in WorkMeasure so the caller's ownership is inspectable.

## 4. Conditional domains and access footprint

The existing branch partition produces disjoint exact boxes. A leaf in each box
gets its own measurement and unchanged source identity. No generic sum over all
leaves is added: boxes differing in coherent parameters are alternatives, whereas
boxes differing only in element/thread coordinates can represent executed subsets.
A common operation after participant branches is measured once on its own domain,
not copied into each role. Later participant-state closure owns role composition.

Executed work and unique memory footprint remain separate. A scalar broadcast
read may execute for N elements while touching one element; do not use the image
size as the operation count. Keep AccessFact and normalized TileRegion untouched.
Tests check both values from the shared domain rather than storing a second
address mapping or recasting logical lanes as physical register addresses.

For target tests, use an explicitly selected coherent context and combine only
disjoint element subsets. Preserve source/domain-to-target mappings and pass the
resulting numerical quantities to official Program/analyze. Do not create fake
Timing or assert that a serialized independent-work fixture establishes WS order.

## 5. Integration and deferred boundaries

One new pure domain-accounting module lives beside the recursive domain helpers.
`interpret` calls it when creating executable semantic leaves; ordinary choice
transfer continues to exclude thread/element cases until their state-composition
rules are implemented. This is deliberate separation between known work and
not-yet-interpreted execution relationships, not a kernel-correctness rejection.

The next reviewed 3C.3 slice must close element/participant scopes, retaining
per-participant order and cross-role read/write requests. The following WS step
resolves those requests using addressed barrier tables, versions and generations.
This slice neither implements that resolver nor bypasses it to output a complete
latency for participant-dependent programs. Production cutover and retirement
remain gated on the four frozen examples.

## 6. Acceptance

- Serial and parallel logical elements count identically but retain different
  source order. Nested element dimensions use the product of effective extents.
- Thread leader, interval complement and multiple disjoint thread intervals;
  no automatic WS role and no source-order edge between disjoint participants.
- Actual thread_extent and For.thread_binding TIR, two-dimensional x/y domains,
  duplicate tags on distinct Vars, incompatible binding Var and unsupported
  attributes; verify no parent range/tag leaks after scope exit.
- Mixed thread/element/temporal/configuration axes: no implicit double count.
- Zero execution, rank-zero scalar, unknown participation and invalid residual
  predicates are distinguishable; snapshots do not mutate parent contexts.
- Broadcast read: executed elements differ from unique footprint.
- Same source in multiple boxes and common suffix: each execution counted once
  within a selected coherent scenario, with explicit domain/source mapping.
- A full-domain aggregated quantity presented to each disjoint subset box stays
  a work gap; per-element scalar units count the two boxes without duplication.
  The real consumer fixture obtains scalar units directly from its one-add source
  expression, not from already-aggregated Op.ops or AccessFact totals.
- Unknown axis classification and unresolved predicates retain explanations;
  an unknown vocabulary operation cannot become semantically complete merely
  because its domain cardinality is known.
- Counts for very large boxes remain symbolic arithmetic; no iteration/thread
  enumeration and no thread-cost graph.
- Official Program/analyze consumes measured element counts with real cost
  binding; inspect executed work and the preserved mapping. Loop repetition is
  counted exactly once. No new GPU collection is required.
- Clean `a7eaa7b` plus bounded changes, prior 211 tests and new domain-accounting
  tests, then independent code review. No production-path claim at this stage.

## 7. Validation record

The clean candidate is the committed base plus only this participation slice.
The remote environment remains TileLang 0.1.12 and TileSight
`75428c41b7a1127497151a3db4316a1223d342cf`; no GPU measurement is required here.

- R1: 234 passed and one test-construction failure in 30.69 seconds. The helper
  used Python `or` on a TVM Var when constructing the mismatched-binding case;
  replacing it with an explicit None check fixes the test, not parser behavior.
- R2: 238 passed in 30.79 seconds, no skips. This includes exact integer work
  with a very large domain and explicit float overflow diagnostics, real physical
  binding forms, scope exit, aggregate ownership and real Program/analyze.
- Before final review, all existing recursive-node domain replacement sites were
  routed through refine_node; a dedicated test verifies the old snapshot stays
  unchanged while the refined node receives its exact new count.
- R3: all twelve suites passed, **239 passed in 30.68 seconds, no skips**.
  The independent reviewer reran five suites (**96 passed in 5.23 seconds**) and
  checked 120 random mixed physical-thread/logical-element predicate domains
  against an independent point oracle. Final code review: **PASS**, no remaining
  blocker in the declared domain/work-accounting slice.

These are bounded parser/work-accounting results, not production cutover or
four-example end-to-end acceptance. Participant-state and WS closure remain the
next implementation obligations.

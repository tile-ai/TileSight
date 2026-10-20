# Ordinary Dependency Consumption Through Structured Execution

Status: implementation and independent static review complete (2026-10-20);
final integration results recorded below.
Parent: `legacy-refusal-retirement-plan.md`, inventory P3.

## Purpose and ordering

The recursive interpreter already produces ordinary dependencies with source
occurrences, selected iteration intervals and axis equations. The current
consumer acknowledges only two operations in the same official Sequence,
without iteration information. It consequently leaves supported execution
order unaccounted for.

This slice connects those existing relations to the official execution
structure. It precedes conditional-entry retirement: exposing a branch and
wrapping it in a target region is insufficient if the dependencies crossing
that region cannot be accounted for.

It does not change the dependency resolver, add work, create a Pipeline, or
remove dependency edges. It does not enlarge the WS boundary. Subsequent
entry and conditional-execution work remains part of the parent goal.

## Verified backend contract

For TileSight `75428c41b7a1127497151a3db4316a1223d342cf`:

- `modeling/native_executor.py::_evaluate_sequence` offsets each child by the
  sum of preceding child completion times.
- `_evaluate_serial_loop` executes prologue, body iterations in ordinal
  order, then epilogue. Inline and repeated-macro forms preserve this order.
- Zero trips skip the body, but still execute prologue and epilogue.
- `modeling/program/builder.py::_loop_region` uses a serial body when
  `stages=None`; the pipelined-body contract is different.

Only these actual completion guarantees are consumers here. Sharing an actor
or having nearby names is not a completion guarantee.

## Data flow

1. Keep the existing source-event/product-to-Builder-returned-op identity
   bridge. Do not join operations by generated-name patterns.
2. At source loop construction retain an explicit coordinate binding:
   source occurrence, variable identity, start and extent. Record this
   separately from the broad provenance unions in `LoopN.sources`.
3. During emission record the neutral loop occurrence, the identifier passed
   to the public builder, and its parent section. After constructing Program,
   validate it against the actual public Loop inventory, including ancestor
   path, trip count, body kind and contained operation identities.
4. Build a read-only hierarchical execution index over the actual Program.
   Paths distinguish Sequence child positions, Loop sections, serial
   iterations and Pipeline interiors. This is an index of the consumer,
   not another source parser.
5. Compare each existing dependency's endpoint families against that index.
   Record the concrete structural rule and coordinate mapping that consumes
   the relation, or retain its explicit consumption gap.

For an unchanged ordinary source loop the mapping is
`target ordinal = source coordinate - source start`. Rerolling, WS merging,
window shifting and broad transformation provenance do not establish that
mapping. Retained neutral occurrence identity must connect construction to
emission; equal starts/extents alone do not establish an unchanged occurrence.
A missing or non-unique mapping remains a diagnostic; do not invent
one. Element axes explicitly present in `AggregateProduct.consumed_axes` have
already been aggregated and must not be mistaken for missing temporal loops.

The implementation should keep this binding/ordering logic with ordinary
projection. It should not introduce a second scheduler or a new source-state
interpreter.

## Order comparison

Compare the actual common execution ancestry from the outside inward.

1. At a shared serial body loop, determine the possible source/target ordinal
   relation using the original `IterationSelection`, `AxisRelation` and case
   domain. The same source axis name or the same interval does **not** mean
   the same iteration: endpoint families are independent without an equation.
2. A strictly positive target-minus-source ordinal establishes completion
   order for that case. If equality is possible, check the inner structure for
   the equal-ordinal cases. If any admissible pair reverses the outer order,
   inner forward order cannot repair it.
3. Within the same invocation, prologue precedes every existing body
   occurrence; body occurrences precede epilogue. Prologue precedes epilogue
   even for zero trips.
4. At a common Sequence, every operation inside an earlier child finishes
   before any operation in a later child starts. The two immediate children
   need not themselves be operations or the same kind of region.
5. A Pipeline interior is not a serial Sequence. Do not infer its internal
   ordering here. A completed outer region can still establish an external
   order, provided the actual region contract proves it.

Use finite interval arithmetic and the already supplied axis equations, not
a new quantified all-writers search. Intersect endpoint intervals with axis
equations and their target intervals before comparing. Preserve the relation's
original domain in the consumption record.

Before taking intersections, validate the coordinate bindings and all original
selections/target intervals against the declared source and target domains.
Do not clip away an out-of-domain or unmapped part of a relation and then
report the remainder as fully consumed or empty.

The two endpoints must belong to the same work instance. A shared launch,
equal CTA ranges or equal participant boxes alone do not prove this: preserve
and check the existing coherent-parameter (`blockIdx`) identities and bindings.
The consumer does not establish ordering between different CTAs.

Consumption of a conditional case proves order only within that case. It does
not establish that the target executes the right branch. Retain case identity
and domain in each witness and its deduplication key; this slice must not
claim E1 branch support merely because its conditional dependencies have a
structural order.

An empty endpoint family is not a successful consumed relation. Report it
separately from a missing projection, and do not count it as recovered
coverage. Unknown correlations, missing bindings, different launches or
incompatible participant contexts remain explicit gaps.

## Records and reporting

Extend consumption evidence beyond the old pair of same-Sequence positions:

- original source/target product identities and operation sites;
- source selections and axis equations;
- actual common execution scope and sections;
- validated source-to-target coordinate mappings;
- ordering basis, such as sequence completion, serial section completion,
  or serial iteration completion.

Keep JSON, HTML, CSV and Perfetto metadata consistent. Existing simple
Sequence evidence remains readable, but do not label a serial-loop witness
as two positions in the same Sequence. Added dependency count remains zero:
this slice recognizes consumption by already emitted structure.

No new global admission guard is introduced. An unconsumed relation stays
visible as a specific gap; complete versus incomplete analysis is handled
by the established public result contract, not by pretending all gaps are
equivalent.

## Implementation and retirement

1. Introduce explicit loop-coordinate provenance and validated emission
   bindings without changing Program/analyze input or estimates.
2. Replace the flat same-Sequence index with the hierarchical execution
   index and the single structured-order comparator.
3. Replace the blanket rejection of iteration-bearing ordinary relations
   with that comparator. Keep real unresolved cases and Pipeline handling
   distinct.
4. Replace tests that require a nested Sequence to be an error with positive
   structural-consumption tests. Retain reversed ordering, missing identities
   and ambiguous mappings as counterexamples.
5. Extend report evidence and run unchanged-work/latency comparisons.

## Required validation

- Nested/sibling Sequences and independent sibling loops.
- Nested serial loops, same-round forward and reverse relations, loop-carried
  self RAW/WAR/WAW, and nonzero source starts.
- Conflicting inner/outer distances: outer order wins.
- Independent overlapping endpoint intervals without an axis equation.
- Partial selected intervals, empty intervals, singleton and zero-trip loops.
- Prologue/body/epilogue order, including zero-trip prologue-to-epilogue.
- Explicitly aggregated element axes versus genuinely missing temporal axes.
- Same launch but different CTA instances; equal endpoints in distinct
  conditional cases; original selections partially outside the target
  mapping; and valid empty domains versus missing coordinate mappings.
- Missing/duplicate mappings, transformed multiple-source loops and Pipeline
  interiors do not obtain fabricated serial consumption.
- Actual official Program/analyze order, not just evidence record counts.
- Identical work, memory traffic and latency for unchanged successful kernels.
- Four primary examples and all report formats; full same-catalog comparison
  remains mandatory at final acceptance.

The plan and completed code each require independent review before commit.

## Implementation checkpoint

The isolated execution-index/order-comparison core has 20 local tests and
23 remote tests passing, including three official Program/analyze checks at
zero, one and three loop iterations. Those checks compare execution counts
and serial completion costs, not just evidence-record counts.

Independent code review passed after a counterexample was added for
inconsistent shared-loop definitions with an empty endpoint selection.
Definition validation now precedes empty-domain classification, so an empty
selection cannot hide a broken mapping.

Source-loop construction and public Builder submission now retain explicit
identity records. Their coordinate correspondence and original symbolic
selection-to-ordinal conversion have separately passed independent code review.
The comparison remains over intervals/equations, not enumerated iterations.

The public ordinary-dependency projection now uses this single structured
consumer in place of the flat Sequence-position check. It retains source
selections, ordinal mappings, case identity/domain, coherent CTA identity and
the actual completion rule. Empty endpoint domains are recorded separately.
The loop-correspondence diagnostic does not reject the whole kernel.

The updated order, coordinate and public wiring tests pass 99 remote tests.
They include unchanged actual Program/analyze results for nested Sequence
regions, supplied same-round/carried relations inside serial loops with nonzero
source starts, different CTA bindings, and distinct cases with equal endpoints.
The serial-loop wiring fixture validates projection of supplied relations; it
does not replace the separate recursive loop-closure tests.

The construction-record checkpoint also passed 94 combined remote tests,
including the primary examples and report generation. The public-projection
replacement passed 45 example/report/joint-entry tests, with two recorded
observations skipped for a TileLang version mismatch rather than counted as
successful feedback adoption.

Final independent static review identified and verified a relation-identity
fix: different operands or intersection regions within the same case must not
be collapsed merely because their scheduling endpoints coincide. Consumption
records now retain `(cell, case, relation_id)` and expose the operands and
intersection. The 99-test run includes this fix. The final metadata revision
also passed the example/report/joint-entry bundle: 45 passed, two skipped in
171.43 seconds. The two skips retain the recorded-observation version mismatch;
they are not successful measured-feedback adoption checks. Local full tests
report 205 passed and 453 skipped because native dependencies are unavailable.
None of these checks is counted as additional full-catalog latency coverage;
final same-catalog acceptance remains part of the parent goal.

# Recursive Choice Transfers and Piecewise Invariant Loops

Date: 2026-10-19. Status: plan and bounded implementation independently approved.
Base: `1ce83d8`; conditions and invariant-loop summaries are already reviewed.
This specifies the next bounded 3C.2 slice. It does not authorize participant/WS
composition or production cutover.

## 1. One recursive interpreter, conditional payloads

The source remains StatementNode; RecursiveNode remains the structured semantic
tree. Add two central result records, not a fourth tree:

```text
TransferCase(domain: EffectiveDomain, transfer: SequenceTransfer)
ConditionalTransfer(domain: EffectiveDomain, cases: tuple[TransferCase, ...], gaps)
    complete = domain coverage is represented and all case payloads are complete
```

Cases are exhaustive and disjoint within the incoming execution domain. Each
payload uses the existing entry reads, first writes, exit frontiers, dependencies
and child summaries. Unknown effects remain partial payloads with their original
source/gap records; this is not a general opaque-effect recovery engine.

Replace the recursive control in `sequence.summarize` with one case-aware
recursion. `summarize_cases` is that internal authority. Keep `summarize` and
`transfer` only as fixed-return-type scalar-summary compatibility seams: one fully
covered case can return its SequenceTransfer. Otherwise return a SequenceTransfer
with an explicit target-representation selection gap, never a complete conditional
object accepted by the old numerical consumer. An empty input domain returns
identity. Multiple complete root cases remain available through `summarize_cases`;
their semantic completeness does not mean one numerical execution was selected.
The explicit case API exposes all alternatives for later target selection.
Do not retain the former recursive traversal as a second resolver.

## 2. Supported domain and ownership

The existing operation domain remains synchronous logical-tile elementwise /
reduction operations with known accesses and no physical participant mapping.
This slice adds ordinary coherent conditions over finite bound integer ranges;
the domains must be exactly partitionable by 3C.1. No element/physical-thread
branch becomes an ordinary mutually exclusive scenario.

Ordinary coherence must be explicit: allowed predicate variables belong to a
known temporal axis or an ExecutionAxis marked `coherent_parameter` by its caller
(for example, a CTA-uniform external configuration domain). This parameter axis
describes alternatives, not repetitions or a physical thread group. A range alone
does not establish coherence. Element/thread axes and ranged variables with no
classified participation origin remain outside ordinary choice composition.

Immutable configuration/input substitution still happens in the domain owner.
An unresolved data condition is retained; both arms are not summed. Lexical
bindings remain source-scoped. A narrowed condition range is not the loop's
declared extent. Keep source axis identity and original coordinates in every
occurrence selection.

For actual recursive interpretation, use each exact partition box when visiting
an arm. Repeated source products in disjoint boxes retain the same source
identity and separate domains. Never relabel them as unrelated source operations.
Inactive source arms remain in the tree with empty domains and no executable
products. A missing else supplies identity on its exact complementary domain.
An unrepresentable partition retains the full original predicate and a partial
result, as agreed in 3C.1.

The semantic summary consumes already extracted operation/access facts. It may
normalize those facts under a narrower case context, but does not rerun the leaf
vocabulary or reparse TIR. This slice's logical-tile workload is invariant within
a case; participant-dependent/element-count-dependent products require 3C.3.

## 3. Domain-qualified scope rules

Provide exact box intersection in the domain owner, by opaque variable identity,
with fresh range snapshots. Preserve the child's lexical substitution context;
incoming case constraints narrow its ranges, not its bindings or declared axes.
Do not recover domains from variable strings or rendered predicates.

- Operation: normalize its accesses in the effective case domain and use the
  existing atomic operation summary.
- Identity: one unchanged-domain empty summary.
- Choice: union the mutually exclusive arm cases. Do not compose their writers
  with one another and do not invent a completion edge between the arms.
- Sequence: for each incoming case, recursively summarize the next child under
  that context. Compose compatible payloads with the existing `compose`; this
  preserves conditional incoming definitions and partial overwrites. Refine the
  accumulated case domain to the child's result domain. No global writer search.
- Binding: identical scoped composition, with the expression context already
  attached to each source child by the structural interpreter.

The sequence has conditional state until its enclosing case/loop boundary can
close it. For example, `W(S); if p: W(S[2:5]); R(S)` retains W(S) on the untouched
region in the p case and on all of S in the !p case. It does not put both writers
in a global unqualified frontier. `if p: loop(...); R(S)` retains the inner loop's
last writer only in the p case.

## 4. Temporal loop closure and initial delivery boundary

Close cases on a temporal axis only when the body cases differ on that axis
alone: after projecting out the current loop coordinate, their external domains
are identical. The body's case intervals must form a disjoint complete cover of
the declared loop range. External-context-dependent loop alternatives are
retained as conditional source results; a multidimensional cell-overlay algorithm
is not included in this slice.

External-domain equality compares exact execution boxes and external parameter
constraints, not lexical alias dictionaries. Projection out of the current axis
is permitted only for exact boxes whose predicates have been accounted for; do
not drop a residual predicate that also constrains an external variable.

Sort the case intervals by the source coordinate, not by branch traversal order.
Extend invariant-loop closure with a separate optional active interval. The
ExecutionAxis always retains its original declared start and extent; never make
a different axis definition for each segment. IterationSelection/AxisRelation
retain this original axis and their source-coordinate intervals. Close each
active interval and compose those summaries in execution order.
This visits each structural case once, not each numerical iteration. Region maps
must remain invariant within the interval; affine sweeps and ring reuse still
require their separately specified version rules.

Crucially, a common source operation can occur in more than one interval. Its
static operation key remains unchanged. Suppress a same-operation edge only
when both endpoints denote the same dynamic occurrence. For distinct disjoint
coordinate selections of the same source operation, a boundary RAW/WAR/WAW edge
is real and must survive. This is an extension of the existing occurrence rule,
not an exception based on an operator name.

An outer loop can consume the resulting inner boundary summaries under the
existing invariant closure rule. Outer carry equations must not accidentally
equate an inner last coordinate with an inner first coordinate. Closed local
axis constraints do not leak into the parent's external case domain.

## 5. Projection and workload boundary

Source completeness and target representation remain separate. A conditional
root requires an explicit input/context selection for one numerical execution;
do not aggregate alternative case latencies or infer an average probability.

For bounded ordinary serial-loop fixtures, represent consecutive interval scopes
as an official Sequence of finite Loops/Pipelines. Each target segment receives
its own target identity, exact iteration count and mapping back to the original
source/coordinate interval. Work equals the sum of the active source occurrences
over those intervals; it is not multiplied by the original full count again.
The serial scope boundary carries cross-segment completion constraints.

Extend the bounded periodic-distance projector with an explicit active-interval
argument. Without it the projector still expects the full declared source axis.
With it, check that the interval lies within the unchanged source axis, and
validate endpoint ranges and relation applicability against that interval. The
consumer records `(target_loop_id, source_axis, active_interval)` and uses the
interval length for target trip count. Restricted relations cannot silently pass
the full-axis projector. This is a coordinate map, not a second resolver.

This does not establish that an originally asynchronous/pipelined loop may be
serialized at a conditional boundary. Preserve its conditional source summary;
cross-segment overlap/reroll needs a separately reviewed target projection. No
arbitrary nested periodic graph is flattened to obtain latency.

## 6. Tests and retirement gates

- Ordinary branches with both arms, absent else, nested choices, overlapping
  disjunctions and partial overwrite. Point oracle checks entry requirements,
  first writes, last writers, outstanding readers and all effective edges.
- Branch-in-loop, loop-in-branch, sibling loops, nonzero origins and zero/one
  counts. Case intervals cover exactly the original range.
- The same common source operation in adjacent/non-adjacent intervals retains
  boundary self-dependencies. Inner and outer coordinate identities stay distinct.
- Unknown predicates remain visible and never produce a complete selected result.
  The same predicate with physical/element/unclassified axes stays outside
  ordinary choice-state composition; spelling a variable `tid` is not a rule.
- Large trip counts do not grow visits or summary size when the predicate
  partition is unchanged. Count leaf extraction and case closure separately.
- Actual official Program/analyze for explicitly selected root scenarios and
  serial segmented-loop fixtures; inspect effective DAG, work and provenance.
  Do not fabricate Timing or silently serialize a pipelined source.
- Clean baseline plus isolated slice, all existing 185 tests, elapsed time and
  independent code review before advancing.

Retire `sequence.summarize`'s old recursion as the case-aware recursion becomes
authoritative. Keep one operation/sequence/loop algebra. Do not cut over or delete
the existing production path before the four-example acceptance requirements.

## 7. Validation record

The first clean candidate is `1ce83d8` plus this bounded slice, excluding unrelated
worktree experiments. On the pinned remote TileLang 0.1.12 / TileSight
`75428c41b7a1127497151a3db4316a1223d342cf` environment, the eleven focused suites
passed: **204 passed, 22.16 seconds, no skips**. This includes real official
Program/analyze work and DAG checks, not fabricated Timing values.

An additional pair of independent source-trace checks covers adjacent/nested
choices and sibling conditional loops. The resulting choice suite passed
**21 tests in 2.08 seconds**. Whole-suite rerun and independent code review remain
required before this slice is accepted. Neither result is a production four-example
end-to-end acceptance claim.

### Review amendment: restricting an existing summary

Independent code review found that a sequence prefix can still contain symbolic
bounds after a later choice selects a singleton iteration. Closing that singleton
without updating the stored bounds lets a closed loop variable escape into the
outer composition and can invent a WAW between distinct addresses. The first
candidate is therefore not accepted despite the initial test passes.

The reviewer approved this correction before implementation: specialize an accumulated
summary to the narrower case before composing it with the next child. Simplify
the existing mathematical region bounds, including cut frontier fragments and
dependency intersections; do not normalize the original operand again, which
would restore already-overwritten regions. Preserve source identities, iteration
selections and all existing gaps. Empty specialized fragments contribute no work
or dependency. Loop closure performs the same specialization before checking that
the closing axis no longer occurs in its exported bounds, including singleton
intervals. This does not add general affine sweep closure or re-extract leaves.

Diagnostic source bodies must remain distinguishable from specialized boundary
payloads. The regression includes a prefix `W(S[k])` followed by a condition that
splits two iterations: it must retain both `S[0]` and `S[1]`, without a spurious
cross-iteration S-WAW.

The implementation applies this specialization at the common `compose` entry,
so `apply` uses it as well. Loop closure constructs its own narrowed context from
the active interval and stores the selected body snapshot as its diagnostic
child. Existing nested child snapshots remain unchanged. Original unresolved
condition reasons and source identities now survive conditional cover failures.

The corrected clean candidate passed all eleven suites: **210 passed in 22.53
seconds, no skips**. This includes the independent review counterexample,
partially overwritten prefix regions, direct singleton closure with an initially
wide caller context, and a still-varying non-singleton boundary. Independent final
code review is pending; this test result alone is not approval.

The reviewer independently reran eight recursive suites (**148 passed, 20.47
seconds**) and 120 fixed-seed small source-trace comparisons, including symbolic
prefixes, partial overwrites, RMW and singleton segments. The remaining finding
was loss of child address diagnostics when an external loop case cannot close;
all post-body closure failures now retain those diagnostics and their SourceRef.
The final clean full slice rerun passed **211 tests in 29.94 seconds, no skips**.
The reviewer independently reran all 26 choice tests (**26 passed, 2.20 seconds**)
and confirmed the correction. Final independent code review: **PASS**, with no
remaining blocker in the declared 3C.2 scope. This approval does not cover 3C.3,
production cutover or the four-example acceptance set.

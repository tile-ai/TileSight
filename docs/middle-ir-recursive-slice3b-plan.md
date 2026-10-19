# Recursive Dependency Interpretation: Scope Summary Composition

Date: 2026-10-19. Status: bounded 3B.1 and 3B.2 implementations accepted after
clean real validation and independent code review. No production cutover is
claimed. Commit `b0e52cc` records 3A and 3B.1; 3B.2 remains a subsequent change.
Prerequisites: sequence-state slice `18c9043` and reviewed temporal-map slice 3A.

## Delivery slices

- **3B.1:** extend `SequenceTransfer` with `first_writes`; implement operation
  summaries, `compose`, `apply`, and `summarize` in `dependencies/sequence.py`.
  Replace its old direct per-operation transaction resolver. Keep `transfer`
  as the caller compatibility seam, not another decision implementation.
  No temporal closure, new coordinate fields, or production-path change.
- **3B.2:** scoped occurrence coordinates and invariant recursive loop closure,
  only after separate approval of the concrete coordinate contract below.

Independent plan review approved 3B.1. The requested gates are original
regressions, multi-operand partial-region oracles, composition associativity,
caller application and an isolated clean overlay. Allocation-local rollback
must discard tentative dependencies, entry requirements and first writes
together. It does not erase valid relationships wholly internal to the right
scope, independent of that scope's incoming value.

The initial 3B.2 review did not approve implementation: endpoint coordinate
families and the retirement of the unscoped distance needed precise contracts.
The following coordinate revision passed the second plan review. The original
3B.1 partial-state issue is scoped explicitly by the user decision below.

### 3B.1 unknown-operation boundary (user decision)

The initial static review found different retained subfragment edges for
`U; (W; R)` and `(U; W); R` when U has unknown effects. The user explicitly
chose to treat unknown operations as known interpretation gaps and resolve them
by implementing their operation semantics, not by building a general opaque
side-effect recovery engine.

Accordingly, composition/association equivalence is guaranteed for the fully
interpreted domain only. Partial summaries retain source records, gaps,
unresolved accesses and interpreted subfragment facts together. Their edge and
frontier fields are not a definite whole-scope version graph. They must not be
projected as a complete Program or used to claim complete latency/timeline.
Different retained partial subfragment edges are a documented limitation, not
a successful recovery or a complete dependency result.

No default-top recovery, unknown may-read/may-write reconstruction, definite
overwrite recovery or opaque-async completion mechanism is implemented in this
slice. The following distinctions guide later vocabulary extensions:

- Known read/write direction and geometry: preserve the known access semantics;
  missing computational cost is a separate gap.
- Known direction with unresolved geometry: preserve that fact and the affected
  allocation's local gap.
- Unknown operand directions/effects: retain the source operation as opaque.
  Do not infer read/write directions from operand position or silently skip it.

The recursive composition still visits the original structure. No kernel-name
exception, fabricated dependency or fake cost makes an opaque scope complete.
Existing complete-domain allocation transactions and region algebra are
unchanged by this scope decision.

Independent plan review approved this narrowing with two isolation gates:
(1) partial fields always travel with completeness/source/gap records;
(2) the real fixture consumer stops complete projection before Program/analyze,
verified by a call spy. These are result-validity checks, not kernel correctness
verdicts or evidence-admission rules.

`apply` accepts a full `SequenceTransfer` to preserve historical diagnostics
and sources. The existing bare `SequenceState` form carries definitions only;
it cannot reconstruct diagnostics discarded by its caller. Partial-summary
tests and future production integration must pass the full summary.
With a full caller summary, the return value describes caller plus subtree,
including the caller's first writes and entry demands. With a bare state, the
return value describes the subtree applied to those incoming definitions;
first writes exclude the caller's prior definitions.

Required negative tests retain U/W/R flat/nested/apply cases, unknown aliases,
and W/U/R (no stale definite producer). They assert gaps and original sources,
no false external-read classification, and no complete analysis invocation.
They do not assert arbitrary suffix recovery. The original opaque-recovery
expectations remain recorded in the R1 results below; they are superseded by
this explicit user-approved scope, not silently skipped to claim full support.

### Validation record

The network was unavailable initially; local syntax/whitespace checks passed.
After connectivity recovered, the clean R1 candidate at
`/tmp/recursive-slice3b1-r1.0GxqpY` ran five suites: **92 passed, 2 failed in
19.48 s**. Both failures were the original opaque suffix-recovery expectations;
all other complete-domain and existing fixture tests passed. Those expectations
are replaced by the diagnostic/consumer-isolation tests required above.

Candidates use `git archive 18c9043` plus reviewed 3A and the bounded 3B.1
changes only, excluding unrelated dirty experiments. The small existing
`completeness_payload` serializer is included for diagnostic tests.

Updated clean R2 at `/tmp/recursive-slice3b1-r2.STpfcq`: **156 passed in
18.85 s**, with no skips. Suites cover regions, recursive domains, sequence
transfers, temporal maps, scope composition, access facts, source events and
provenance. This includes the existing real Program/analyze cost and dependency
fixtures, complete-domain point oracles/association, and partial diagnostic
serialization with the complete consumer blocked before analysis. Independent
code review passed for the bounded 3B.1 implementation: the reviewer independently
ran five recursive suites on R2, **94 passed in 17.00 s**, with no skips. The
review requested clarification of full-summary versus bare-state application;
the contract/docstring now states the return scope explicitly and the caller
test includes both first-write assertions. These are component/fixture results, not production
four-example migration or new whole-repository coverage.

Final clean R3 `/tmp/recursive-slice3b1-r3.X6XH63`, after the application-scope
clarification and assertion: **156 passed in 25.31 s**, with no skips across the
same eight suites. No production caller or numerical cost model was changed.

### 3B.2 validation record

Clean candidates start from `git archive b0e52cc`, with only the scoped
coordinate contract, invariant-loop closure, bounded projector and associated
tests overlaid. Unrelated working-tree experiments are excluded.

- R1 `/tmp/recursive-slice3b2-r1.eL63ei`: **168 passed in 25.49 s**.
- R2 `/tmp/recursive-slice3b2-r2.ITe6AF`: **169 passed in 24.97 s**, no skips,
  across regions, recursive domains, sequence transfers, temporal maps, scope
  composition, loop summaries, access facts, source events and provenance.
- Independent code review: **PASS** for the bounded implementation. The reviewer
  reran six recursive suites on R2: **107 passed in 16.68 s**. An additional
  140 randomly generated trees (seed 137, nesting depth up to four) agreed with
  an explicit point-execution oracle for dependencies and boundary frontiers.

Validation includes zero/one/multiple iterations, nonzero loop origins,
read-only iteration families, partial writes, cross-round self-dependencies,
independent inner-last/inner-first endpoints, and a large trip count without
repeated body interpretation. Actual official Program/analyze fixtures cover
a flat periodic loop and a serial outer loop containing an inner Pipeline,
followed by an exit operation. Their workload checks count original operations
once with the proper repetition factors; they do not supply fabricated Timing.

The review confirmed an explicit limitation: when an inner body summary is
already partial, the enclosing loop is retained as uninterpreted rather than
closed allocation by allocation. Allocation-local handling within a complete
body does not imply arbitrary partial-body recovery through nested loops.
Affine/ring closure, participant/WS composition and production migration remain
outside this result. These tests do not establish four-example end-to-end
success on the replacement interpreter.

## 1. Implementation objective and bounded domain

Replace the sequence-only traversal's direct child-by-child state mutation with
one compositional transfer algebra. Operations, sequences and supported loops
return the same boundary requirements and exit frontiers. Parent scopes compose
those summaries; they do not search the child's internal writes again.

The first loop closure supports bound nonnegative integer counts and region
images invariant with respect to the loop being closed. It supports arbitrary
nesting depth within that domain, not a special two-loop pattern. It retains the
logical tile operation restrictions of slice 2. Constant/resolved branches
forward their selected arm; unresolved joins and participant changes remain
local interpretation results. No asynchronous completion, WS protocol or
physical register layout is added.

Affine sweeps from 3A are intentionally not closed by the invariant-loop rule.
They require indexed exit definitions (e.g. an outside read S[q] selects writer
round q) and initial-round partitions. Ring maps additionally require generation
selection. Their rules will be reviewed separately, rather than calling all
loops invariant or enumerating enough iterations to appear stable.

## 2. One common summary

Extend the central records; do not introduce another source tree or parser:

```text
ScopeTransfer
  entry_reads       # values required before an internal covering write
  first_writes      # first internal overwrite of each affected region
  exit_state        # current writers, outstanding readers, unresolved effects
  dependencies      # operation relationships with scoped coordinate equations
  child_summaries   # records keyed by source occurrence; not a flattened trace
  gaps
```

Reuse SequenceTransfer/SequenceState/RegionFrontier where possible. A scope
summary is evaluated from an empty symbolic entry state: missing definitions
mean entry requirements, not uninitialized-value errors. Applying it to a
parent's state is composition, not re-executing the source subtree.

Add an iteration selection to an AccessOccurrence: loop-axis identity plus a
half-open coordinate interval. A singleton denotes a boundary occurrence; an
interval denotes a family, not an enumerated list. Add explicit per-axis
relations to dependencies: source/target axis identity, relative distance and
valid target interval. Endpoint intervals alone must not silently equate their
coordinates. A within-body dependency lifted into a loop receives equality on
that loop axis; a backedge receives distance one. Existing inner-axis relations
remain intact when an outer axis is added.

Keep static operation identity separate from dynamic coordinate selection.
The same static operation can have a legal cross-round self-dependency; the
sequence rule suppressing same-operation RMW edges must not delete that carry.
### Concrete coordinate contract for 3B.2

```text
IterationSelection(axis: ExecutionAxis, interval: [begin,end))
AccessOccurrence.iterations: tuple[IterationSelection, ...]
AxisRelation(source_axis, target_axis, coordinate_delta, target_interval)
DataDependency.axis_relations: tuple[AxisRelation, ...]
```

Axis identity is its existing scoped source occurrence, not a variable name.
All endpoint selections are independent source/target variables. With no
`AxisRelation`, their meaning is the Cartesian product of their coordinate
domains, even if both endpoints mention the same axis identity. An explicit
relation intersects that product with `target_coordinate - source_coordinate =
coordinate_delta` and its target validity interval. Unmentioned axes remain
independent. The no-axis endpoint is a single ordinary occurrence, not an empty
set. This represents an external writer to every read-only iteration and every
read-only iteration to an external overwrite without inventing a peer axis.

Inside a body, lifting an edge adds equality only on the loop being lifted.
Closing that loop adds distance one only on that loop's source/target axes.
Previously closed inner-loop exit and entry selections remain independent:
an outer carry from inner-last to inner-first must NOT acquire inner equality.
Nested loop source identities stay distinct even when printed variable names
are equal. No implicit positional zip of endpoint axes is permitted.

In 3B.2, remove the writable `DataDependency.distance` field. The new record's
only temporal authority is `axis_relations`. Update test consumers at that
change: sequence-only tests use the backend projection's zero distance, while
scoped consumers request projection for an explicit periodic axis. There is no
constructor accepting both a scalar distance and axis equations. The pure 3A
`TemporalRegionMatch` remains an address-map result, not a dependency.

A same-scope projector obtains the backend distance from the selected axis's
relation after checking endpoint scope and range applicability. A relation
restricted to a proper subset of the target's rounds must not be expanded to
all rounds silently. Cross-scope/family relationships are handled by structural
completion boundaries, or reported as target-unrepresented when that boundary
is unavailable. This is not a new producer resolver.

## 3. Operation summaries

An operation is one read-before-write transaction, independent of operand-list
order. Its reads become entry requirements. Its writes become first writes and
exit definitions. Reads not overwritten by the operation remain outstanding;
overwritten reads are subsumed by that operation's completion. No self WAR edge
is added within the operation.

The existing allocation-local rollback rule is retained: unresolved geometry
cannot commit a tentative exact dependency or external-entry classification.
Aliases use the same opaque-data-first allocation identity as region algebra.
An unresolved operation must not be treated as an empty transfer.

## 4. Sequence composition A followed by B

Compose using boundary fragments, not a flattened list of operations:

1. Match A.exit_writers to B.entry_reads: RAW.
2. Match A.exit_writers to B.first_writes: WAW.
3. Match A.exit_readers to B.first_writes: WAR.
4. Entry reads are A.entry_reads plus the portions of B.entry_reads not supplied
   by A.exit_writers. First writes are A.first_writes plus portions of
   B.first_writes not already written by A.
5. Replace A's writer/reader fragments only on B's written region union, then
   add B.exit_writers/B.exit_readers. Preserve every surviving fragment's source
   and iteration selection.
6. Combine already-resolved internal dependencies and child summaries once.

The allocation-local transaction must cover this whole composition. If an alias
comparison or partition fails, do not retain only the successful tentative half
of its cross-boundary classification. Other allocations remain interpretable.
Inherited unknown-effect scopes keep the suffix unresolved; no blanket kernel
refusal or new evidence guard is introduced.

This composition replaces, rather than duplicates, the old sequence transfer
decision logic. Keep one implementation of region overlap/subtraction and one
allocation-local transaction. Preserve the existing transfer(node, state) seam
through an explicit application of the new summary to that state, including its
entry-requirement semantics. Existing slice-2 tests remain regression tests.

## 5. Invariant loop closure

For loop origin s, count N and body summary B:

- N=0: identity state/work; preserve source structure without interpreting its
  inactive operations as effects.
- N=1: qualify body occurrences at coordinate s; no recurrence is invented.
- N>1: lift B's internal relationships across the loop coordinate, preserving
  same-round equality. Close the body boundary using the same three matches:
  exit writers to entry reads (RAW), exit writers to first writes (WAW), and
  outstanding exit readers to first writes (WAR). These edges link source
  coordinate k-1 to target k for k in [s+1,s+N).

The fixed-region invariant must be derived from the normalized region map,
not sampled at two round numbers. A region may depend on an enclosing coordinate
while being invariant in the current inner coordinate; the outer closure must
check its own axis independently. Unresolved or varying updates are not assigned
an invariant exit.

Boundary outputs:

| Boundary information | Coordinate selection |
| --- | --- |
| Entry read region also written in the body | First outer iteration only; later iterations use the carry |
| Entry read region never written in the body | All outer iterations remain entry demands |
| First writes | First outer iteration |
| Exit writers | Last outer iteration, retaining partial regions and inner selections |
| Exit readers on regions written in the body | Last outer iteration |
| Exit readers on regions never written in the body | All outer iterations |

Split partial regions before choosing these selections. A body that writes only
S[2:5] cannot replace the incoming definition or reader family of S[0:2]. Reader
families cannot be reduced to one arbitrary final reader merely because they
have the same address: a later write must wait for all relevant reads, or for
the enclosing scope's completion boundary that covers them.

Nested loops close inside-out. Their child summaries remain attached to their
source scopes; outer closure adds its own coordinate equations. It does not
flatten (outer,inner) into one integer, rescan the original TIR, or run a fixed
point over numerical iterations. Work is counted once per original operation
and multiplied by its enclosing trip counts only at the normal workload layer.

## 6. Target projection boundary

Use existing real emitter source/product maps and the explicit public Pipeline
carrier validated in R0/3A. A scope-local edge is projected using the selected
periodic axis, not a generic integer distance stripped of axis identity.
Internal-loop dependencies stay with that loop. A dependency crossing child
scope boundaries is satisfied by the appropriate structural completion boundary;
it must not reference an operation outside the target Pipeline.

The initial real-consumer set must include a flat invariant loop with a genuine
self-carry, and serial outer Loop / inner Pipeline / exit read. The latter
preserves scope completion and all work but does not claim cross-Region overlap.
A periodic loop with another unexpanded loop in its body remains an explicit
target limitation, even if its semantic summary is available. No inner loop is
flattened merely to get a latency number.

Source facts, interpreted semantic completeness and target representability
remain separate results. Unsupported temporal maps must not contaminate an
unrelated allocation where the summary still identifies all effects; a subtree
with genuinely unknown effects cannot leave a falsely complete suffix.

## 7. Verification and retirement gates

Before implementation, independent review must approve the boundary contract,
composition and closure equations. Implementation review follows:

- Existing sequence and 3A tests, unchanged semantic assertions.
- Point-trace oracle for zero/one/multiple repetitions, full and partial writes,
  multiple readers/writers, RMW, read-only allocations and post-loop overwrites.
- Associativity of supported sequence summaries: different parenthesizations
  have equivalent region provenance/requirements and effective relations, without
  requiring identical redundant-edge spelling.
- Nested depth >=3 and siblings, preserving distinct axis identities; zero inner
  count is identity. Large N must not increase summary size or body visit count.
- A source operation that carries to itself is retained; same-round self RMW is
  not added. Read-only families survive until a structural join/overwrite.
- Per-allocation alias/unknown rollback, and non-invariant negative cases.
- Actual public Program/analyze and lowered DAG/scope structure, no fixed Timing;
  exact work/resource accounting and source attribution.
- CPU runtime measurements and clean-overlay verification independent of old
  uncommitted experimental modules.

The old sequence decision implementation is retired within the new seam as it is
replaced by composition. Production legacy engines are still untouched until
the reviewed four-example migration gate; there will be no parallel legacy
selector when that cutover occurs. This slice does not claim arbitrary affine
loop summaries, nonconstant choice joins, WS or new full-repository coverage.

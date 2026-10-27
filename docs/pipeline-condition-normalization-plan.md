# P1 conditional values and P2 conservative recurrence

## Objective

Normalize conditional value alternatives in P1, then consume those facts in P2.
Validate the fixed 273-case catalog and proceed to P3 without an unplanned parser
repair cycle. The reference scan is `p2-scan-20261027-r1`: 29 analyzed cases,
34 scopes, 13 cases with local diagnostics; 36 deferred WS cases are out of scope.

## Agreed policies

1. Simplification precedes classification. Constant boolean bitwise expressions
   must simplify; a symbolic coordinate expression is not a failed resolution.
2. A conditional expression selects values, not a new issuer. In
   `B[i] = if_then_else(p, A[j], C[k])`, the destination write is unconditional;
   source reads and the condition's own reads remain separately attributable.
3. Proven false alternatives are inactive. Unresolved read alternatives form a
   conservative union. A write explicitly modeled as occurring updates state
   and truncates previous versions on its covered region. Source conditionality
   and adopted model policy are both reported.
4. Precise ordinal distances remain precise. An already-established cross-round
   candidate whose positive distance cannot be closed uses distance 1, with
   conservative provenance. Proven disjoint accesses get no edge. Same-round
   relations, source/target direction and start/done event types remain distinct.
   No whole-kernel latency-bound claim follows from this local policy.
5. Unknown addresses retain storage identity and are conservatively related;
   missing input content remains a reported limitation. No runtime execution is
   introduced to obtain tensor values.

## Products and files

Extend the immutable P1 ExecutionStructure with per-instance conditional-value
facts in a small `scheduling_plan/conditions/` package:

- `simplify.py`: shared boolean/arithmetic normalization, using captured context
  and exact instance bindings; compressed representative indexes are never
  substituted for original coordinates.
- `contracts.py`: condition decisions and operation-alternative facts, keyed by
  stable instance ID, preserving query references, source polarity, simplified
  expression, active status and `exact` / `conservative_union` provenance.
- `normalize.py`: build these facts once from P1-owned source sites and instances.

P1 reports expose the decisions and assumptions. Original source and definition
inventories remain unchanged. P2 reads the P1 product; it does not independently
select conditional-expression arms or infer issuer membership from value masks.
Existing structural participant groups and explicit synchronization retain their
own interpretation. Constant-false alternative endpoints are inactive in P2;
their source identity remains in P1/report inventories.

Review requirements: only pure value guards use union normalization. Conditional
side-effect calls and synchronization retain explicit pending semantics. Union
alternatives retain fork/join evaluation; their inventory order never introduces
launch or WAW edges between alternatives. `source_definite` and
`modeled_occurrence` are independent: only modeled occurrence plus geometric
coverage can replace old state, while edge precision still records source facts.
Distance-1 substitutions require established direction and a positive-round
candidate; empty domains, proven disjointness and zero/one-trip loops are excluded.
Substitution edges never prove coverage or kill state. Reports retain `partial`
and count assumptions independently of diagnostics.

Native modeled writes are limited to unresolved BufferStore access predicates:
P1 explicitly adopts the write, records `conservative_write`, and P2 replaces only
its geometrically covered region. This does not adopt arbitrary conditional
side-effect calls, barriers, or structural participant branches as unconditional.

The existing P1 structural segment planner remains responsible for contiguous
loop segments. This change does not require segmenting every expression-level
mask: symbolic value alternatives can be represented by the agreed union policy.
Later P3/cost projection must consume active/alternative facts rather than count
every alternative as an unconditional physical operation.

## Implementation checkpoints

### A. P1 conditional-value normalization and P2 consumption

Normalize boolean bitwise calls, preserve protected Pipeline variables, and
resolve conditions under captured ranges and exact bindings. Retain query
failures as facts; choose the conservative union for undecided value alternatives.
Do not introduce a new source parser or modify the default model route.

Remove P2's duplicate expression-guard resolution and guard-driven issuer
invariance checks. Keep checks for actual structural thread membership, barriers,
and unknown completion semantics. Trace adopted assumptions into edge provenance;
modeled certainty must not be labeled source precision.

### B. Access and recurrence policy

Reuse the existing address resolver and geometry. Add narrowly defined arithmetic
normalization where useful (integer right shifts and boolean wrappers), maintaining
dtype/range requirements. Local unresolved input/state facts remain diagnostics.

For positive-round candidate families, retain exact closure where possible and
emit a distance-1 conservative edge for otherwise unclosed/unknown positive
distances. Keep a compact assumption record rather than one unresolved finding
for every repeated candidate. Stop at finite endpoint/access-frontier processing;
no recursive dependency-graph traversal and no round enumeration.

Separate modeled write occurrence from source certainty so modeled writes can
truncate covered versions without incorrectly labeling resulting edges precise.
Only the covered region is replaced. Unknown partial overlap does not erase
unrelated buffer regions.

### C. Review, regression and catalog scan

Independent review before implementation and after the code changes. Meaningful
tests cover: true/false nested alternatives; both-arm reads and condition reads;
unconditional destination writes; protected k; exact versus compressed bindings;
same issuer under varying value masks; partial overwrite; exact distance 2;
distance-1 fallback; disjoint and zero/one-trip cases; assumption provenance.

Run existing native P1/P2 regressions and four primary examples at the P2 stage
(WS remains deferred), then Abs/GEMV public smoke tests. Compare the default four
example model results with the pre-change snapshot if the existing environment
supports that path. Record infrastructure blockers rather than silently skipping.

Freeze source hashes, then run all 273 cases with cap16, four workers, 900-second
timeouts and GPUs hidden. Compare applicability, failures, diagnostics, relation
counts and assumptions against the reference scan. Audit report consistency.
The scan is acceptance only: record findings, do not hotfix them. Remaining local
gaps do not require another all-green loop before P3.

## P3 handoff

After acceptance, P3 consumes P1 structure/conditional-value policy and P2 local
relations. External operations and serial loops compose through Sequence/Loop;
Pipeline prologue/epilogue remain unset. No whole-loop boundary dependency solver
is reintroduced. WS normalization and genuinely missing runtime inputs remain
explicit scope limitations.

## Implementation checkpoint (2026-10-27)

Independent design and code reviews passed. Conditional decisions are P1-owned;
P2 consumes them without selecting value arms again. Source certainty is retained
separately on memory and issuer facts. Predicated BufferStore adoption is covered
by a native end-to-end P1/P2 test. Conditional synchronization remains pending.
Distance substitutions cannot remove state. The native regression passed 226
tests. The frozen catalog scan and remaining findings are recorded in
`pipeline-analysis-validation.md`; no scan-driven parser fixes were applied.

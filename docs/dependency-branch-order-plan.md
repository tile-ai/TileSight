# Ordinary branch compatibility and cross-scope write ordering

Superseded before implementation by the 2026-10-26
[consumer-aligned three-pass redesign](dependency-consumer-pass-design.md).
Retained below as investigation context, not an active implementation plan.

## Baseline and scope

Baseline: `d983938`. The frozen 273-case scan has 121 dependency-complete,
95 dependency-limited, 36 WS-skipped and 21 entry/capture failures. Two findings
are addressed here: 110 cross-arm candidates in 10 cases, and 130 deferred
cross-scope non-private WAW candidates in 32 cases. These are candidate counts,
not failed kernel counts or latency coverage.

Only the ordinary dependency pass changes. Selected structure, workload, WS
routing, synchronization interpretation and relative-event projection remain
separate contracts. Unknown operations and unresolved thread predicates remain
visible. No kernel-name cases or backend scheduling changes are introduced.

## 1. Classify branch compatibility at the correct invocation

The previous implementation treated every retained ordinary choice as potentially
thread-divergent. This incorrectly diagnoses CTA-coordinate predicates such as
`0 < bx < 3`. It also conflates temporal loop coordinates with element indices.

Use the existing identity-keyed condition attribution, query results and loop
context. Introduce a dependency-local classifier with an explicit result and
reason, rather than re-evaluating branch truth:

- Complete attribution to CTA coordinates: opposite arms cannot execute in the
  same CTA. Preserve outward may-effects; do not invent a cross-arm edge.
- Complete attribution to temporal coordinates: opposite arms are exclusive only
  for the same loop-coordinate tuple. Check that their loop headers recursively
  depend on constants, CTA coordinates or already accepted temporal coordinates.
  A temporal label alone is insufficient. Cross-iteration candidates remain the
  responsibility of loop closure and must remain present in reports.
- Parallel/serial element coordinates, thread coordinates, incomplete attribution
  or unavailable loop-header attribution: keep the existing cross-participant
  comparison. Do not assume element iterations are CTA-wide invocations.

Report classification, coordinate identities and invocation scope on branch exit
records. Optional writers must still preserve incoming versions. Do not introduce
a global boolean choice identity that would exclude opposite arms across rounds.

## 2. Separate required write order from synchronization observation

The earlier WAW policy intentionally deferred shared writes after a compiler
probe did not establish a barrier. The renewed task re-examines this policy;
removing a diagnostic alone is not a solution.

Proposed contract: an overlapping WAW with an established structural order can
use the same conservative required-data-order contract already used by RAW/WAR.
It does not assert an observed barrier or validate race freedom. Keep exact
participant qualification, endpoint activation and all-executed-instance scope
selectors. Source event means completion, target event means start. Unknown
endpoint completion semantics remain a local gap. Address disjointness produces
no data edge, and unordered cross-arm writes acquire no direction.

Expose `constraint_basis=required_data_order`,
`synchronization_validation=not_assessed`, `observed_compiler_sync=false` and
`source_completion_scope=whole_operation` consistently, including store/store
relations. Cross-scope relations remain conservative. Do not reinterpret them as
precise cross-thread rendezvous, nearest producers, or final-value replacements.
The previous compiler-behavior open question remains unresolved.

Plan review must specifically check this change against the earlier intentional
deferral and the difference between common-participant issue order and collective
completion. If it requires a stronger semantic assumption than the current
required-data-order contract, retain the diagnostic and discuss that assumption
instead of silently promoting the relation.

## Validation and review

1. Independent plan review before implementation.
2. Native tests: CTA alternatives; temporal alternatives and cross-round carries;
   thread-dependent loop headers; element-coordinate predicates; mixed/runtime
   predicates; optional overwrite preservation; nested branch occurrences.
3. Native WAW tests: loop-to-statement, statement-to-loop, loop-to-loop, shared and
   global storage, disjoint ranges, async copy completion, unsupported calls,
   zero-trip loops, partial writes and missing direction. Reports must distinguish
   conservative modeling from synchronization evidence.
4. Independent implementation review; targeted regressions and four primary
   examples (plus existing pipelined GEMM), comparing workload and model outputs.
5. Elementwise smoke and the full fixed dependency scan. Compare each candidate
   disposition with the baseline, including retained relative candidates and WS
   skips. Summarize remaining gaps; do not apply unreviewed post-scan fixes.

## Evidence

Baseline remote scan:
`/data/home/ang.gao/development/branch-exits-20261026-r3/full-dependency/`.
The WAW category historically called "shared" includes global storage because
its implementation tests non-private storage; report this scope accurately.

## Plan review and discussion status (2026-10-26)

Independent review approved the branch-classification slice with the invocation
and header-attribution restrictions above. WAW completion-edge expansion was
not approved: common-participant issue order does not establish whole-operation
completion across participants. The user requested concrete cases for discussion
before deciding the revised WAW policy. No WAW implementation has changed.

Read-only examples from the frozen scan:

- AvgPool1D: initialize `tile[i*8+v]` to zero in one element loop, then
  conditionally replace the same addresses from input in another element loop.
  A genuine logical overwrite, currently recorded as possible overlap and common
  participant program order. The report does not establish physical thread
  ownership equality between the two loops.
- DeltaNet forward state: copy the initial state into `h_c`, then overwrite
  `h_c` from `h_fp32` in the recurrent loop. The writes cover the same tile;
  intervening reads and their RAW/WAR ordering must be considered before adding
  a blanket whole-loop completion constraint.
- NSA TopK: alternating compare/exchange element loops are separated by explicit
  `tvm_storage_sync("shared")`. Candidate addresses include `2*i` versus
  `2*j+1` (disjoint by parity), and `2*i` versus `2*j+2` (potentially overlapping).
  Thus address precision and projection of an existing cross-scope rendezvous
  are distinct issues; not all reported WAW candidates require a new data edge.

The saved `kernel.tir.txt` supplies source illustrations; the selected dependency
reports supply the actual candidate endpoints and qualified ordering facts.

# Compiler Plan Occurrence Binding

Status: implemented; independent plan and static code reviews PASS. Targeted
native tests pass. Related regression is terminal with 15 pre-existing failures
reproduced unchanged on the parent. Independent final bounded review PASS.
Parent: `legacy-refusal-inventory.md` and `cta-swizzle-consumption-plan.md`.

## Observed mismatch

After consuming the CTA dispatch attribute, the unchanged 17 compiler-plan
tests reach a second obstruction: 8 pass and 9 fail at statement/event binding.
Native candidate `/tmp/cta-swizzle-b-r1.13l2d6`, `swizzle-protocol.log` and XML,
completed in 21.33 s. Passing negative tests are not yet evidence that each
intended annotation mutation is diagnosed: the premature binding failure can
mask their intended assertions.

The actual BMM plan has three direct statements: copy A, copy B and GEMM.
Its recursive event stream also retains the enclosing loop-body `sequence`
occurrence. That container has no call, products or effects. The current
`verify_compiler_schedule` compares the entire event count with the number of
plan statements, so four retained occurrences cannot bind to three statements.
This is an occurrence-consumer mismatch, not a missing pipeline stage or a
reason to change the completion-distance formula.

## Scope and implementation

1. Keep the full recursive tree and source-event stream. Do not change event
   generation, erase structural occurrences or filter the general queue stream.
2. At the compiler-plan consumer, bind each `plan.statements` SourceRef to
   exactly one source event. Require unique plan statement identities. Preserve
   existing owner, participating-domain and product-identity checks.
3. Account for every remaining event. Only the actual, interpreted loop-body
   sequence container may be excluded from the *statement binding list*.
   Identify it through the existing recursive tree retained by
   `queue_interpretation.requirements.completions.streams.inventory.root`:
   match a unique owning loop occurrence, its unique body sequence and that
   node's actual event IDs. Require no interpretation gaps, call, products or
   effects on the container. Check empty products on both the recursive node
   and SourceEvent, and require no `index.by_event` target bindings. The ordered
   tuple of direct children's sources must equal the plan statement list; do
   not infer a container from a source-path prefix or compare only source sets.
4. An extra executable leaf, binding, explicit effect, unexplained occurrence,
   duplicated statement, or conditional/nested statement is not such a
   container. Retain the existing precise incomplete-consumption diagnostic.
   Zero products alone never authorize excluding an occurrence.
5. Do not change stage/order/group validation, copy/GEMM classification,
   participating-thread checks, source-to-target mapping, completion frontiers,
   RAW direction, physical-to-logical epoch conversion, finite-domain clipping,
   or done-to-start relations. This slice fixes binding, not scheduling.

Use a small identity-binding helper at the existing protocol boundary. It
consumes already interpreted facts; it is not a new control-flow parser or a
replacement compiler-plan interpretation engine. Missing recursive metadata
must remain an explicit consumer gap rather than triggering an old visitor.

## Verification

- Positive binding with the actual loop-body sequence and exactly three actual
  plan statements; input iteration order must not replace statement identity.
- Negative mutations: duplicate/missing planned event; unmatched executable or
  effect-bearing event; forged empty leaf/container; missing or ambiguous tree
  ownership; container gaps; altered direct children; repeated occurrence.
- Run all 17 original compiler-plan tests unchanged. Inspect the eight mutation
  outcomes to ensure they reach the intended plan checks rather than the old
  cardinality failure. Positive stage/order and short-domain assertions must
  retain their original distances and finite bounds.
- Rerun recursive queue/protocol tests and four primary public examples and
  report checks. No kernel, catalog, workload or timing-tolerance edits.
- Independent code review before commit. Report the two catalog outcomes only
  after actual public analysis returns complete. Final unchanged full-suite
  and 273-case acceptance remain separate required work.

## Retirement

Replace the obsolete equality between total retained events and direct plan
statements. Do not delete structural events or relax completeness of the
statement binding. Do not retire valid compiler-plan semantic checks.

## Implementation and targeted evidence

`compiler_plan_events` now binds actual statements by SourceRef and preserves
the full source-event inventory. Its only additional accepted occurrence is
the unique retained body sequence, with the reviewed recursive/event/target
identity checks. The rest of `verify_compiler_schedule`, including the physical
epoch and finite-domain formulas, is unchanged.

- Original 17 tests unchanged: 17 passed in 35.84 s, no skips, candidate
  `/tmp/compiler-plan-binding-r1.duRcEX`, `compiler-plan-original.xml`.
- The original tests and 30 added binding/diagnostic tests: 47 passed in
  32.42 s, no skips, candidate `/tmp/compiler-plan-binding-r2.QtUROp`,
  `compiler-plan-binding.xml`. Thirty other protocol tests were deselected,
  not passed or skipped. One initial shell invocation lost its quoted test
  selection and collected no tests; it is not included in this evidence.
- Both original BMM/basic-GEMM positive cases now return `complete` through
  the real public catalog profile. Their existing completion distances, work
  domain bounds and official-inference assertions pass. This establishes
  those two results only, not a current full-catalog total.
- New negative tests preserve unmatched work, explicit effects, duplicate or
  missing statement/event identities, missing/ambiguous recursive ownership,
  altered body children, gaps and target bindings. An empty event is never
  sufficient by itself to authorize exclusion.
- All eight original annotation mutations are reused unchanged, with added
  assertions for their actual error detail. Missing stage, array length,
  invalid order, inconsistent stage, producer membership/group and conditional
  statement cases reach their intended semantic checks rather than the old
  cardinality error.
- Related protocol/queue/public-entry regression: 187 passed, 15 failed, no
  skips, 2,566.24 s in `/tmp/compiler-plan-binding-r2.QtUROp`,
  `compiler-plan-regression.xml`. All four
  `test_public_four_examples_without_old_visitor` cases passed, preserving
  work/protocol digests, timing assertions and JSON/HTML/CSV/Perfetto output.
- The unchanged parent was independently rerun on the 19 selected comparison
  tests: four passed and 15 failed, no skips, 1,589.34 s in
  `/tmp/compiler-plan-parent-check.e5YygL`, `parent-observation.xml`.
  A read-only comparison of terminal JUnit records matched all 15 candidate
  failures by class/name and exact failure message. No unmatched new failure
  was observed in this regression group. This is not a passing full suite.
- Eight failures need the reviewed incomplete-protocol observation migration;
  five use historical hardcoded event IDs; one partial-warpgroup fixture calls
  the old copy-channel interpreter before reaching its intended counterexample;
  one is the real GLA selected-region gap. These remain explicit follow-up work,
  not removed tests or accepted regressions in the full goal.
- Independent code review: final bounded PASS after directly inspecting both
  terminal XML files and all four public-example outcomes. Final unchanged
  catalog/full-suite gates remain outstanding.

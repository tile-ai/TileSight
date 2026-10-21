# Reporting Interpretation Gaps

Date: 2026-10-21.

## Scope decision

Uninterpreted operations or attributes remain known capability gaps. This slice
only makes existing diagnostics visible in reports. It does not implement
unknown-effect recovery, publication transactions, rollback, another parser or
new admission rules. Those mechanisms are not prerequisites for reporting.
This supersedes the proposed B2 atomic-publication prerequisite in the recursive
capability plan; broader parser and target work remains separate.

## Contract

Project existing interruption and interpretation gap records into
`analysis_progress.issues`, retaining the evidence path, analysis stage, source
IR occurrence, repeated-visit identity, reason and any recorded affected outputs.
Include target-only protocol, operand-binding and ordinary-projection gaps from
the existing target attribution snapshot, as well as source/queue/ordinary and
neutral-projection records. Preserve nested and partition gaps.
Missing source locations or impact information must be explicitly unspecified;
do not invent Python line numbers or infer additional failures.

Keep the original checkpoints unchanged. A recorded gap can also describe
deferred processing; its presence is not a kernel-validity verdict or a new gate.
Only observed records are reported: after an interrupted traversal, unvisited
syntax is not claimed to have been checked.

Render the same issue list in JSON, an HTML diagnostics table, `analysis_gaps.csv`
and Perfetto diagnostic markers. Markers are not execution events. Existing
scheduled events and numerical results remain untouched. Without a schedule,
produce a diagnostic-only trace, never an invented timeline.

## Verification

- An interruption retains its reason and source occurrence.
- Local gaps remain visible even without a global interruption.
- Repeated source visits retain distinct occurrence/evidence paths.
- Structured gaps preserve their explicit affected-output lists; missing impact
  stays unspecified. Nested summary gaps are not silently dropped.
- HTML escapes source text; JSON, CSV and Perfetto retain the same records.
- Existing timeline events are unchanged; an empty issue list adds no warning.
- Existing report and analysis-progress tests remain valid.

Independent plan review precedes implementation; code review follows tests.

## Implementation and review

- Independent plan review: PASS (`barrier_handoff_plan_review`).
- Independent code review: PASS after adding target-only diagnostics coverage
  (`barrier_handoff_code_review`). No parser, execution or admission changes.
- Implemented the shared diagnostic index, HTML table, extended existing CSV,
  and a separate Perfetto diagnostic process. Existing execution events remain
  unchanged. An unavailable source or impact is explicitly unspecified.
- Local report/progress tests: 28 passed, 10 native-dependency skips; compileall
  and whitespace checks passed. Skips do not count as native verification.
- First native report/progress run: 37 passed in 186.38 seconds, including the
  four primary example report tests. The revised run also covering target-only
  diagnostics passed **38 tests in 193.97 seconds**, with no skips, at
  `/tmp/report-issues-r2.iNSVKE` (exit code 0).
- Revised archive SHA-256:
  `a0515967eed58ac4240bcd31178f4ebee4211a1cddb80e5b08fc4a2021800fb8`.

This slice does not claim broader gate retirement, recovery of unknown semantics
or full-catalog acceptance. No commit/push is implied by these test results.

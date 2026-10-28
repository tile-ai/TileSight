# Pipeline analysis and serial region composition

Historical design and backend observations. Current P3 uses
[A](p3-reduction-chain-design.md), [B](p3-chain-analysis-design.md), and
[C](p3-chain-composition-design.md). See the [Program binding plan](program-binding-plan.md)
for the remaining emission work; older plans linked below are retained as history.

The [2026-10-28 two-part P3 plan](region-composition-plan.md) supersedes historical
statements below that omit new loop-free Pipelines or combine partitioning and
dependency analysis. P3-A partitions; P3-B independently solves and composes.

The current implementation plan is [P3 region composition and Program emission](region-composition-plan.md).
The retirement steps and validation checkpoint below describe completed P2
scope cleanup; they are not instructions to repeat that cleanup before P3.

## Current scope amendment

The revised [P3 plan](region-composition-plan.md) adds recursive child-boundary
summaries and forward relations across the enclosing chain. The earlier choice
to omit all inter-region relation analysis is superseded. P2 internal inference
remains unchanged. Serial backend composition, external setup/cleanup and the
completed retirement history below remain valid. Source launch/completion facts
are distinguished from stronger serial projection assumptions; asynchronous
outstanding state needs explicit handling.

## Historical decision and backend contract

P2 analyzes operations and dependencies within each P1 Pipeline scope. P3
preserves the surrounding sequence and ordinary-loop structure and eventually
emits TileSight `Sequence` and `Loop(body=Pipeline(...))`. It does not construct
an additional graph between serial regions. P2/P3 never classify setup or cleanup
by operation name, or collect surrounding operations by dependency reachability.

The checked TileSight revision is `75428c41b7a1127497151a3db4316a1223d342cf`.
`program/contract.py` defines Sequence as serial child regions, restricts Pipeline
dependencies to its own operations, and permits optional Loop prologue/epilogue
regions. `program/lowering.py` preserves those region boundaries;
`native_executor.py` evaluates setup, Pipeline, and cleanup serially. Pipeline
fill/drain remains part of the backend's selected finite/steady timing policy.

At the same execution scope, external Sequence children and equivalent Loop
prologue/epilogue regions produce the same serial composition; reporting
ownership differs. This adapter selects one representation: external Sequence
children, with `prologue=None` and `epilogue=None` on emitted P2 Pipeline loops.
This does not move statements, change counts, infer missing barriers, or assert
that every asynchronous source program is physically serial. It is the chosen
backend region composition model; pending source semantics remain diagnostics.

## Pass ownership

| Stage | Owns | Does not own |
| --- | --- | --- |
| P1 | Pipeline selection, instance normalization and source structure | Setup/cleanup inference |
| P2 | Same-round and relative-round data, issuer and synchronization relations; local diagnostics | Whole-loop boundary dependency solving or cross-region edges |
| P3 | Recursive ordered composition of ordinary operations, loops and P2 scope references; cost/resource binding at emission | Reopening Pipeline bodies or rediscovering their internal dependencies |

The single-round memory/issuer/rendezvous frontiers remain necessary internal
inputs to recurrence closure. They are not public whole-loop entry/exit transfer
objects. In particular, preserve incoming reads, first writes, outstanding reads
and outgoing writes used to derive RAW/WAR/WAW inside the Pipeline. Do not remove
recurrences merely because their leading rounds require initialization.

Unknown scalar recurrence, async queue semantics, WS conversion, and unresolved
access coordinates are not solved by external Sequence order. Keep their local
findings and the current partial-relation status. Source operation, view, buffer,
axis and query provenance remain available for reporting and later emission.

## Implementation and retirement

1. Review this scope change before editing implementation.
2. Restore the seven boundary-experiment edits to reviewed baseline `8d9a004`:
   pipeline analysis/closure/contracts/recurrence/reporting and closure/native
   tests. Then apply the new reporting policy separately. Preserve all existing
   P1-owned access-region and recurrence improvements.
3. Delete the uncommitted `pipeline_boundary/` package and its boundary-only test
   file. Retire the uncommitted boundary design draft. Remove the boundary-only
   coverage witnesses, future-WAW query and ordinal-window products; do not retain
   wrappers or dormant alternative modes.
4. Remove the unused PipelinePlan boundary-status placeholder. Reports explicitly
   state that whole-loop dependency analysis is `not_applicable` under
   `serial_regions`, rather than `not_run` or `completed`. Do not claim P3 or
   Program emission has run. Keep inventory-only and diagnostic paths accurate.
5. Update the active P2 implementation plan to reflect the new scope. Historical
   validation records remain historical; do not rewrite past test outcomes.
6. Validate pure/native regression and compare the real GEMV report with the
   reviewed checkpoint: scope identity, operation ownership, event relations and
   recurrence findings must be unchanged apart from the explicit policy report.
   Add a focused upstream contract test comparing Sequence versus prologue/
   epilogue for zero, one and multiple iterations, including an enclosing loop.
7. Independently review the final diff and commit this scope-cleanup checkpoint.

No user files or other untracked plans/archives are removed. Native experiment
outputs already stored on the server are not delivery evidence for the retired
boundary feature. This checkpoint does not switch the default analysis route,
implement P3, expand WS coverage, or claim full-catalog acceptance.

## Following checkpoints

Complete remaining required Pipeline-local semantics and public P2 stage/report
wiring, validating its own output before P3. P3 then maps the normalized external
structure into Program regions, using the shared operation/cost inputs and P2
relations. Multiple Pipelines remain distinct ordered Loop nodes. Unknown loop
counts still require context binding or a diagnostic; serial composition does
not make a symbolic trip count acceptable to a concrete backend API.

## Validation checkpoint (2026-10-27)

Independent plan review and final code/document review passed. The uncommitted
boundary implementation was removed; `pipeline_analysis.py` and
`pipeline_recurrence.py` remain identical to baseline `8d9a004`.

- Local regression: 58 passed, 52 native tests skipped (no local TileLang).
- Native regression: 205 passed in 6.25 seconds. This includes six real
  `Program -> analyze()` comparisons: Pipeline trip counts 0/1/7, each at the
  root or inside an ordinary loop repeated three times. Both representations
  have equal kernel body time and identical operation execution counts.
- Real TileOps GEMV: 67 endpoint identities/ownership records and 141 aggregate
  event relations preserved. Cross-round memory, issuer and synchronization
  products compare equal; memory findings remain zero. The capture UUID is
  intentionally per-run; comparison sorts only the unordered
  `protected_variables` display lists in endpoint context metadata.

Evidence is retained under
`/data/home/ang.gao/development/p2-composition-20261027-r1/` in
`native-tests.log`, `ordinary-probe.log`, and `ordinary-smoke.json`.
The prior comparison is `p2-access-20261026-r1/ordinary-smoke.json`.
This is a scope-cleanup/reporting checkpoint, not P3 implementation or new
end-to-end latency acceptance.

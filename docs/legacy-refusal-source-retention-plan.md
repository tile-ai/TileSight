# Source Result Retention Before Admission Retirement

Status: independently reviewed and committed; integration comparison complete
(2026-10-20). The historical baseline failure is recorded below.
Parent: `legacy-refusal-retirement-plan.md`, inventory R1/R3.

## Why this prerequisite is needed

The current public result only receives a neutral Program when translation
returns. A failure during collection or preparation loses the source tree and
any already collected events. A failure during official protocol supplementation
similarly loses the constructed target and its partial attribution.

This slice makes those existing results observable. It does not count a changed
status as a recovered latency and does not claim that later source siblings
were interpreted after an interrupted collection.

## Contract and implementation

1. Add a single stage-progress record carried by the public Profile. It records
   the current stage, the source structure, visited source occurrences,
   already collected operation/access/call facts and available recursive
   interpretation diagnostics. The raw source tree and interpreted facts are
   explicitly distinguished.
   Record reserved versus finalized events explicitly, including finalized
   empty-product events. Initialization failures after tree extraction and
   collection failures before event finalization are covered.
2. Publish checkpoints in the existing translation/emission path, without a
   second parser or a fallback analysis. Capture them before target admission
   and before protocol supplementation. Snapshots must not alias mutable
   products subsequently changed by normalization.
   Project immutable facts/diagnostics into detached data rather than freezing
   a whole interpreter containing mutable ExpressionContext objects.
3. Preserve the exact failing stage, source location when known and original
   diagnostic. Distinguish unvisited source nodes, visited-but-unresolved
   occurrences and completed facts. Never convert interrupted extraction into
   an effect-free subtree.
4. Keep complete successful estimates unchanged. A semantic interruption with
   retained source results is reported as incomplete analysis with no complete
   latency. Entry/compiler/environment failures remain separate. Unexpected
   implementation exceptions still propagate rather than being disguised as
   unsupported semantics.
   The pre-supplementation official target is diagnostic-only and must never
   be assigned to executable Profile.emitted. Builder and joint entry points
   reject interrupted stage state, without rejecting normal in-progress
   construction merely because its public status is not complete yet.
5. Surface progress and localized diagnostics consistently in JSON, HTML, CSV
   and Perfetto. An incomplete result has no invented schedule; its trace is a
   diagnostic-only report. Preserve current complete-result rendering.

Do not change kernels, catalog, timings, dependency inference or WS boundaries
in this slice. Do not blanket-catch every exception inside an operation and
continue with partially mutated state. Continuing extraction after a local
semantic gap belongs to the subsequent reviewed entry-retirement slices.

## Tests and retirement

- Inject a collection-stage Refusal after one known operation; retain the
  complete raw tree, only actually collected facts and the interrupted stage.
- Inject preparation failure after recursive interpretation; retain those
  interpretation results and no fabricated target Program.
- Inject protocol supplementation failure after official construction; retain
  target attribution but no successful consumption/latency claim.
- Check snapshot isolation from later normalization mutations.
- Cover reserve-before-finish failure and a valid finalized empty event.
- Cover source initialization failure and known backend exceptions; unexpected
  implementation exceptions must still propagate.
- Attempt builder/joint reuse of interrupted state and verify no backend call.
- Verify unknown effect operands are not reported as known read/write effects.
- Exercise partial reports in all four formats and full existing successful
  model reports. Ensure joint analysis does not consume an incomplete model.
- Retire assumptions in reporting/tests that every non-complete result is
  necessarily an entry-level refusal. Do not retire semantic examples.

This is a prerequisite checkpoint, not completion of the parent goal: E1-E5,
P1-P5 and remaining protocol/report consumption still require their own reviewed
changes and fixed-catalog comparisons.

## Validation record

- Local product suite before the four native report integration cases:
  155 passed, 443 skipped. Native integration is not counted as passed locally.
- Remote TileLang/TileSight targeted run after snapshot fixes: 31 passed.
- Native snapshot testing exposed FFI string subclasses escaping through
  expression printers. All primitive values, mapping keys and expression
  printer results now become exact built-in JSON values before copying.
  The reproducing initialization-failure probe exits normally after the fix.
- Report-directory reuse removes only known generated filenames when the
  previous JSON identifies an adapter bundle. Unrecognized JSON and unrelated
  user files are not treated as owned output.
- CLI and catalog single-case entry points report `partial` with incomplete
  exit code 3, not implementation-failure code 2 or successful code 0.
- Final targeted integration run: 51 passed, two skipped in 183.85 seconds.
  GEMM, GQA, GELU and Sum retain their frozen prediction regression values
  and generate JSON, HTML, CSV and Perfetto reports. Two measured-feedback
  adoption tests skip because the recorded observation was compiled by a
  different TileLang version; they are not counted as successful joint
  validation. The unmatched-observation and interrupted-model checks pass.
- Both remote full product suites completed. The frozen baseline reports
  1,457 passed, two skipped and one failed in 3,930.47 seconds; this candidate
  reports 1,482 passed, two skipped and one failed in 3,942.33 seconds.
  Both failures are the same obsolete `not_selected` expectation in
  `test_real_gqa_producer_full_loop_survives_role_window_shift`; the actual
  status is `recursive_consumed`, and all preceding coordinate assertions
  pass. The test is not changed in this slice. This is not a zero-failure
  suite claim and does not establish additional complete-latency coverage.
- Final independent code review passed after the full-suite comparison.
  A separate, independently reviewed test-only correction passed 28 related
  tests in 901.33 seconds on an isolated frozen checkout.
- A separate fixed-ID regression reran all 130 baseline-complete catalog
  cases: all remain complete and their numerical `estimate_us` values are
  exactly unchanged. Comparison results are retained in
  `/tmp/legacy-retention-r5.1frY3R/complete-regression/comparison.json`.

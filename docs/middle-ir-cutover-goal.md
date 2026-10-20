# Recursive Middle-IR Cutover Goal

Baseline commit: `59f528d`. Status: active. The approved B1, B2a and B2b1
implementation has been committed; its final focused suite passed 412 tests in
49.02 seconds. Unrelated worktree experiments are not part of this baseline.

## Current acceptance priority (2026-10-20)

The user explicitly separated CTA-internal pipeline correctness from CTA
execution-environment estimation. The current milestone is accepted only after
all four frozen examples pass their applicable pipeline checks; individual
queue/projector checkpoints are progress, not separate completion milestones.

Validate operation/work accounting, source-to-Program identities, same-iteration
and loop-carried dependencies, synchronization handoff/reuse, permitted overlap,
and prologue/drain handling. Inspect the actual Program/analyze results and
lowered schedule; report-only annotations do not count as consumed relationships.
For serial examples, verify the applicable sequence/dependency structure rather
than inventing a periodic pipeline.

Keep residency and other CTA execution-environment assumptions unchanged during
this milestone. Record them and whole-kernel latency, but do not tune them or use
agreement with measured whole-kernel latency as this milestone's acceptance
criterion. Occupancy accuracy and cross-CTA composition belong to a subsequent
validation layer. This clarification takes precedence over the broad numerical
gate below for the current pipeline milestone.

## Ordered milestones

1. Normalize finite slot-selection loops into dependent slot coordinates.
   Completed and independently reviewed: 449 regression tests passed; see
   `middle-ir-slot-selector-plan.md`. This is not end-to-end acceptance.
2. Close participant-qualified data transfers and addressed barrier/generation
   relations, including handoff and physical-slot reuse.
   Participant-local transfers committed as `9148b04`, with 484 regression
   tests and independent code review passed. Addressed synchronization follows
   the reviewed staged plan in `middle-ir-addressed-synchronization-plan.md`;
   D1 synchronization facts passed 516 regression tests and independent review;
   D2a issuer/slot arithmetic passed 552 tests and independent review (see
   `middle-ir-barrier-cohort-plan.md`);
   D2b recursive event streams passed 582 tests and independent review (see
   `middle-ir-sync-stream-plan.md`);
   D2c.1 initialization epochs and count-qualified cohort candidates passed 604
   tests and independent review (see `middle-ir-cohort-matching-plan.md`);
   D2c.2a cross-channel control cursors passed 619 parser regression tests and
   independent review (see `middle-ir-generation-progress-plan.md`);
   D2c.2b source-occurrence ordinal inverses passed 640 parser regression tests
   and independent review (section 5.1 of that plan);
   D2c.2c memory-generation correspondence passed 681 parser regression tests
   and independent review (section 5.2 of that plan). Shared
   arrival/release occurrence lookup passed 686 tests and independent review
   (see `middle-ir-named-progression-plan.md`); this does not establish named
   progression by itself. Named release/arrival source-precondition extraction
   passed 706 parser regression tests and independent review (section 8 of
   that plan). No-overtake, initial progress and closed named certificates
   subsequently passed 734 parser regression tests and independent review
   (section 9). The D3a asynchronous-completion plan has passed independent
   review; shared occurrence count/inverse extraction passed 749 parser tests
   and independent code review (see `middle-ir-async-handoff-plan.md`).
   The shared recursive prefix fold and WGMMA commit/wait occurrence streams
   subsequently passed 768 parser tests and independent code review.
   Source-qualified per-cell completion cuts and group relations subsequently
   passed 802 parser tests and independent code review, including target-domain
   retention and exact finite image partitions (section 10 of that plan).
   Factored collective-owner completion requirements subsequently passed
   822 parser tests in 341.86 seconds and independent code review (see
   `middle-ir-owner-completion-plan.md`). Original TMA transaction identity
   and payload facts subsequently passed 851 parser tests in 313.80 seconds
   and independent code review (Slice A of
   `middle-ir-transaction-handoff-plan.md`). Source-bounded, per-reference
   transaction-generation association subsequently passed 874 parser tests
   in 339.20 seconds and independent code review (see
   `middle-ir-transaction-generation-plan.md`). Whole-source association
   and relational byte-obligation collection subsequently passed 901 parser
   tests in 410.44 seconds and independent code review (see
   `middle-ir-transaction-obligations-plan.md`). Completion observation,
   transaction closure and handoff/reuse in D3 remain to be implemented
   and reviewed.
   Neither local transfers nor the fact inventory complete this milestone.
3. Wire the single recursive interpretation into official Program/analyze,
   model and compatible reused-runtime joint reports; retire replaced production
   mechanisms; complete end-to-end acceptance.
   Following the user's production-first direction, the first bounded queue
   consumer has been implemented and independently reviewed: frozen GEMM uses
   recursive WGMMA completion relationships in its actual Program and lowered
   DAG, without invoking the replaced queue interpreter for that epoch.
   The combined parser/production/wiring regression passed 979 tests in
   541.46 seconds; all four model examples retained their baseline estimates.
   See `middle-ir-production-wiring-plan.md` for scope and validation.
   GQA's transformed boundary mappings, ordinary data-transfer cutover and
   reused-runtime joint acceptance remain pending; this is not completion of
   this milestone or of the mandatory four-example gate.

Each milestone (and any necessary bounded substage) requires an independent plan
audit before implementation, validation and independent code audit afterward,
then a commit before proceeding. Do not push without a separate request. The
final acceptance stage measures and compares; a discovered implementation issue
returns to an audited fix stage rather than being patched during acceptance.

## Mandatory completion gate

The four exact frozen primary examples **GEMM, GQA, GELU and Sum must all run
end to end and produce reasonable results**. An exit code or a generated file
alone is not acceptance. Keep the source hashes, requests, compiler/backend
versions and observation identities specified by
`middle-ir-recursive-acceptance-manifest.md`.

For each example, verify:

- Expected operation/work totals and units; no double multiplication by physical
  threads, logical elements, selector slots or temporal iteration counts.
- Memory ranges and hierarchy traffic; no lost accesses or unexplained inflation.
- Participant, data-version and synchronization dependencies; intended overlap,
  cross-iteration reuse and loop boundaries are retained.
- Finite positive model latency with a defensible magnitude and bottleneck;
  compare with matching historical predictions and available CUPTI/NCU evidence.
  Explain intentional changes, and investigate materially anomalous differences.
  Do not introduce fitting factors or silently change example configurations.
- Model and compatible reused-observation joint paths produce consistent JSON,
  HTML, CSV and Perfetto artifacts, with source attribution and observation
  adoption visible. Missing or incompatible observations remain a validation
  gap rather than fabricated evidence.
- A kernel with no analyzable periodic pipeline says so explicitly; its absence
  does not excuse missing kernel latency or diagnosis/report outputs.
- Record analysis elapsed time and check for accidental iteration/grid expansion.

No universal percentage error threshold is invented here. Any unexplained
material numerical anomaly prevents claiming the goal complete. If an upstream
model boundary makes a required result unobtainable, report it explicitly and
seek direction instead of redefining success as mere report generation.

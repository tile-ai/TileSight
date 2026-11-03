# P2 loop-boundary contract

## Decision

`PipelinePlan` is the single P2 output for ordinary and warp-specialized
pipelines.  P3 must not infer loop entry/exit semantics from `origin`, from WS
solver records, or from source operation names.

Every executable plan therefore exports one source-independent boundary:

- same-round entry events of the periodic body;
- same-round exit events of the periodic body;
- unresolved protocol state required at loop entry;
- unresolved protocol state left at loop exit.

Entry/exit events are derived from the final `Pipeline`, after ordinary or WS
adaptation.  Distance-zero edges define the body DAG.  Every operation without
a distance-zero predecessor is an entry `start`; every operation without a
distance-zero successor is an exit `done`.  Cross-round edges remain inside the
pipeline and do not turn source prologue/epilogue work into periodic events.

## Ownership

- P1 retains source structure and classifies protocol calls before a WS scope.
- A self-contained synchronization before the loop remains an ordinary P3
  sequence item.  In particular, `tvm_storage_sync`, including its named form,
  does not seed a later WS barrier generation.
- Open submissions/arrivals which survive across the boundary remain P2 entry
  protocol inputs.
- P2 solves the periodic body and exports `PipelinePlan.boundary`.
- P3 carries that boundary through loop compression and consumes it when it
  creates the hard loop separator.  P3 does not reopen a P2 ledger.

## Migration and checks

1. Add immutable boundary/event contracts and derive them for every executable
   `PipelinePlan`.
2. Preserve ordinary P2 protocol entry/exit requirements in the common
   boundary; WS ready plans have closed protocol requirements.
3. Carry the boundary through P3-A/P3-B and include it in the detached report.
4. Restrict WS incoming protocol collection so self-contained sync remains in
   the surrounding source sequence.
5. Validate ordinary and WS contract tests, the four milestone examples, then
   run the repository scan.  A WS-specific success is not sufficient.

## Validation (2026-11-03)

- Contract, ordinary composition and WS focused suites: 472 passed.
- Staged examples: GEMM 1764.800168 us, pipelined GEMM 1764.587723 us,
  GQA 561.446354 us, GELU 126.703204 us and Sum 43.635394 us; all completed
  with zero target requirements.
- Full TileOps staged scan: 273/273 cases processed.  No failure or diagnostic
  refers to `PipelineBoundary`, P2 boundary conversion or P3 boundary
  consumption.  Six build failures are environment/compiler failures before
  semantic analysis (SM50 cp.async selection, NVCC `__hfma`, or unavailable
  CUDA device); existing semantic gaps remain reported under their original
  categories.
- The repository-wide pytest command was also sampled.  Five public-entry
  tests fail identically on the unmodified baseline because they still forbid
  workload binding before P2.  The complete suite contains a long-running
  exhaustive test and was stopped after confirming this baseline equivalence;
  it is not claimed as a full pass.

# Legacy Refusal Retirement

> Superseded policy (2026-10-21): see
> [Recursive Capability and Output Contracts](recursive-capability-and-output-contract-plan.md).
> Retire the old admission mechanism as a whole; this historical refusal-by-refusal
> migration plan is no longer the current implementation specification.

Status: independently reviewed plan (2026-10-20); implementation slices require
their own review.

## Scope and baseline

Freeze implementation baseline at `113b9927c2df5505b985d197e015bcea5f013188`.
Use the unchanged TileOps catalog and source snapshot at
`ec7637d9bc886aceb861a4c99782ac9b42c614cf`. The catalog currently documents
273 cases. Verify the actual count and record file hashes before scanning.
Existing coverage tables describe earlier implementations, not this baseline.

This work retires obsolete admission restrictions and completes consumption of
already interpreted semantics. It does not redesign dependency interpretation,
change kernels, add replacement cases, or remove dependencies to obtain latency.
Keep the agreed WS joint-pipeline boundary: at most one loop per role with
matching iteration counts.

## Intended behavior

Ordinary sequence, loop nesting and branch nesting are recursive structure,
not sufficient reasons to reject the whole input. Supported access relations
must reach the official Program/analyze path with their scope and iteration
coordinates intact. Unknown operation effects or unresolved conditions remain
explicit localized gaps; they must not be interpreted as zero work, no effects,
or unconditional execution.

Continuing analysis is distinct from claiming a complete latency. If a gap
prevents a trustworthy downstream projection, preserve the available source
facts and report that limitation rather than manufacturing a complete result.
Compiler, environment and backend failures are classified separately.

## Stages

1. Inventory and baseline:
   - Enumerate refusal sites and their callers, early returns, boolean
     structural gates, silent skips/fallbacks and generated-but-unconsumed
     relations. For each, record source facts, the existing interpreter,
     Program/analyze consumer and any remaining localized gap.
   - Identify blockers before recursive interpretation, omissions after it,
     genuine semantic gaps, agreed WS boundaries and external failures.
   - Run the frozen full catalog through the public model entry.
   - Record environment, hashes, timeout policy, elapsed time and diagnostics.
2. Entry cleanup:
   - For each blocker, identify the existing replacement interpreter and
     required operation/access facts before changing admission.
   - Where necessary, separate fact extraction from obsolete admission checks.
   - Do not merely catch an exception and drop the affected operation.
3. Downstream completion:
   - Trace resolved relations through normalization, Program emission,
     official analyze consumption and report serialization.
   - Preserve RAW/WAR/WAW, iteration distance, conditional domains, barrier
     identities and diagnostics. Avoid parallel legacy and new decision logic.
4. Final acceptance:
   - Repeat the identical catalog and environment.
   - Compare each case, including newly complete, newly partial, remaining
     boundary, environment failure, timeout and regression outcomes.
   - Match results one-to-one against a frozen case-ID manifest. Unattempted
     cases, timeouts and build failures remain in the denominator.
   - Run the existing full test suite and account for skips and expected
     failures. Explain every baseline-complete regression and every changed
     workload, dependency or numerical result.
   - Final acceptance only measures and reports. A newly discovered fix
     requires a separate reviewed implementation stage.

Each implementation slice requires an independently reviewed plan, targeted
tests, an independent code review and a commit. Retire the replaced mechanism
and tests that solely assert its obsolete rejection; retain their semantic
examples with positive or explicit-gap assertions.

## Validation

Full-catalog scanning is necessary but not a semantic proof. Pair each retired
restriction with focused tests of the relation it previously blocked, including
loop-in-branch, branch-in-loop, sibling scopes, partial writes and iteration
distances where relevant.

Keep GEMM, GQA, GELU and Sum as mandatory end-to-end checkpoints. Compare work,
dependencies, feasible pipeline schedules, latency and source attribution;
explain intentional corrections rather than freezing known-wrong numbers.
Verify JSON, HTML, CSV and Perfetto diagnostics remain consistent. Joint-path
checks may reuse matching observations; no fresh NCU collection is required.

Acceptance must distinguish successful traversal, complete dependency
projection, complete latency and successful report generation. A lower refusal
count alone is not sufficient. Do not claim all valid kernels are supported
from a finite catalog scan.

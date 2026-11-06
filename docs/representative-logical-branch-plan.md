# Ordinary representative logical-coordinate branch selection

Status: independent plan and implementation reviews approved; implemented.
Target, example and full-scan checks complete; one latency regression remains. See
[validation](representative-logical-branch-validation.md).

## Decision and scope

The user selected a representative path, not exact per-element branch counting.
Extend the existing ordinary first-iteration selection to logical-element loop
coordinates. For each condition, substitute the known legal minimum of its
enclosing temporal and parallel-element axes and select the resulting branch.
This is an approximation: it need not be a worst case or the most active path.
For example, `ss <= ll` selects then at `ss=ll=0`; a padding guard may select
else at the minimum. Do not search for a nonempty or more expensive alternative.

## Contract and implementation boundary

| Stage | Responsibility |
| --- | --- |
| Structure / expression queries | Preserve original axes, resolved aliases and value provenance. |
| Branch selection, including P1 reselection | Extend `representative_condition` to parallel-element axes; specialize the predicate only and record bindings. |
| Workload / instance projection | Consume the selected operation and existing source-work lineage; keep strict unresolved-count reporting. |
| P2 / P3 / tile binding / analyze | Consume the selected structure through their existing contracts; no new parsing or backend options. |

Only indexed loop symbols with complete value attribution and a known numeric
minimum qualify. Keep the existing eligibility rules for extent (zero-trip axes
are not representative samples); unknown minima are not guessed. Resolving
symbolic dependent minima is deferred rather than adding a new evaluator here.
Physical thread axes and CTA axes are not sampled by this function. In a mixed
logical/thread condition, specialize only the logical coordinates, leaving the
thread predicate for the existing participation analysis. WS scopes and
conditions guarding WS regions retain their current exclusion.

Never write representative values into the expression context, loop bounds,
address expressions, workload formula or dependency coordinates. Selected arms
use the existing traversal and lineage machinery, including repeated P1
selection. Expression-level `if_then_else` and runtime tensor values keep their
existing semantics. The branch report records the chosen arm, original
condition, representative symbol/minimum bindings and residual condition; its
notice must explicitly name logical-coordinate representative approximation.

## Review and validation sequence

1. Independent plan review before editing implementation.
2. Extend branch selection and its report notice. Add tests for nonzero minima,
   multiple logical axes, aliases, false representatives, preserved symbolic
   addresses/ranges, mixed physical threads, unknown/empty axes and WS exclusion.
   Verify repeated selection preserves workload identity.
3. Run branch/coordinate/lineage/WS focused tests. Compare the four newly exposed
   cases (AvgPool2D, AvgPool3D, MaxPool2D with indices, Mamba CB) to the frozen
   logical-boundary-r1 results. Inspect selected paths and workload, not only
   latency presence. Run all four staged examples for regression.
4. Independent implementation review. Resolve findings within this contract.
5. Run the full staged scan with existing persistent/MLA exclusions. Compare to
   logical-boundary-r1 (221 latency / 8 requirements / 39 failures), record every
   changed outcome and approximation. New failures are findings for discussion,
   not permission for unrelated scan-driven fixes.

## Superseded proposal

Bounded exact logical-element enumeration is out of scope for this round. The
previous full-domain fallback remains removed. Backend scheduling experiments
and production analyze options are unchanged.

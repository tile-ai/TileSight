# Requirements strengthening, 2026-11-05

## Scope and invariants

Baseline: `fe8f1c6`; full scan `latency-coverage-r2-full-scan` (268 cases,
213 latency results). This round implements the nine discussed fixes below.
Existing abs-reduction edits are provisional and included in this review.
No TileSight backend edits, monkey patches, case-name dispatch, frozen kernel
edits, default-deferred-case changes, or pipeline main-loop expansion.
WS and ordinary products still converge before P3. Do not reopen IR semantics
in final tile aggregation or backend emission.

## Changes, by owning stage

1. **Ordinary branch selection**: specialize known temporal coordinates at
   their minimum even when data leaves remain unknown. Consume the resolver's
   partial expression and value attribution rather than guessing aliases from
   source spelling. Apply existing residual first-arm policy only when value
   attribution is complete and no live thread/loop/CTA coordinate remains.
   Partial residuals retain unresolved status/diagnostics and are never promoted
   to proven constants by simplifying opaque leaves or unchecked arithmetic.
   WS scopes and ancestors containing WS remain excluded. Canonical addresses
   and dependency coordinates remain symbolic. Record representative bindings.

2. **Physical-count fallback**: a retained equality selecting an unknown lane
   may contribute one legal matching lane per active warp for workload only.
   Explicitly assume the unknown selector is uniform within the respective
   matching domain and has one legal value. This is not a general upper bound
   for arbitrary thread-private RHS values. Generalize by expression form (thread coordinate or injective affine
   coordinate, optionally periodic lane coordinate), never by kernel name.
   Known zero domains and exact proofs win. Restrict to a single recognized
   equality with no additional unresolved masks; arbitrary predicates stay
   unresolved. Carry an explicit estimated count/assumption separately from
   actor membership through existing P1/P3 participant facts. Do not mark the
   actor exact or introduce fake thread identities for dependency analysis.
   Final aggregation consumes the count and does not parse expressions.

3. **Post-P3 operation normalization**: extend converting copies to
   global -> register load -> cast -> shared store, using already bound
   read/write bytes with equal element cardinality. Preserve source identity,
   actor, external start/done mappings, recurrence distances, and idempotence.

4. **Final tile-work binding**: bind shared fill to declared shared-write
   bytes; retain register fill behavior. Record omitted constant-generation
   cost. No rescaling or dependency changes.

5. **Post-P3 operation normalization**: absmax/abssum -> abs -> max/sum,
   consuming abs_count/combine_count including existing clear/accumulate and
   instance scaling. Preserve source/destination dtype, provenance, actor and
   completion endpoint. Register accesses are not global/shared traffic.

6. **P1 normalized structure**: prune proven zero-trip execution and its
   instances before P2/P3 consume it; prune before claiming instances (or update
   inventory consistently), and record source and zero extent. Preserve
   surrounding operations and representative CTA. Unknown bounds remain
   requirements. Do not change CTA selection merely to obtain positive work.

7. **Expression safety used by P1**: support scalar integer shift_right with
   validated nonnegative shift amount smaller than operand width, safe
   operands, and bounded results. Preserve checks for invalid shifts/overflow;
   no unrestricted Call acceptance. Verify representative CTA selects a point
   for both Paged Prefill variants and closes their loop count.

8. **Position-aware expression query**: propagate established branch facts
   when checking supplied-input load bounds and evaluating contents. Retain
   symbolic parallel/temporal coordinates; do not simulate runtime tensor
   computation or default known-data comparisons to true. RoPE supplied IDs
   0..127 plus token<128 must prove the error atomic inactive. Prove original
   access legality before value simplification; avoid sibling/else fact leaks.

9. **Explicit partitioned GEMM cost**: permit mismatched 2MNK/FLOPs only with
   a validated source partition marker (source/group/assigned fraction and
   original/assigned work), issued only from template_work's existing proven
   coordinate-by-participant conservative allocation. Keep ordinary consistent GEMM binding unchanged.
   Emit assigned tensor MMA work through existing public ScalarWorkSpec inside
   ElementwiseOpSpec and the same Compute/program/analyze. Preserve original
   shape as metadata, not a fabricated submatrix. Keep dtype, accumulation,
   actor and dependency identity. Do not silently accept unmarked mismatches
   or scale a partition twice. Audit source-share conservation separately from
   old geometric equality; unresolved unrelated issues remain reported.

## Review and validation

Independent plan review first; resolve findings before further implementation.
Independent implementation review after focused tests. Tests cover positive
and negative boundaries (unknown masks, unsatisfiable equality, invalid shift,
out-of-bounds lookup, branch-fact leakage, unmarked GEMM mismatch), source work
conservation, event endpoint/distance preservation, and idempotence.

Use native TileLang environment for expression/structure tests, plus detached
local graph/binding tests. Run four primary examples before catalog smoke:
GEMM/GQA/GELU/Sum. Compare numerical workload and latency to baseline.
Focused catalog: moe-align-count/small, moe-fused-topk, both DeltaNet copies,
both GDN shared fills, fp8-quant, NSA Compress, both Paged Prefill variants,
rope-position-ids, both Attention backward variants. Inspect underlying facts
and explicit assumptions, not only diagnostic disappearance.

Freeze a new remote checkout and run full staged catalog, jobs=4, timeout=600,
same five default exclusions (persistent and MLA). Compare case-by-case with
baseline: coverage gains/losses, exceptions, timeouts, requirements, and changed
estimates. Investigate new failures before accepting; do not fix newly exposed
unrelated gaps during the scan. Publish evidence and remaining limitations.

## Status

Independent plan and implementation review `requirements_strengthening_review`
approved this round. The partial-expression, count-assumption, zero-instance
and partition-proof clarifications are implemented. The implementation review
found one blocking boundary: a safely provable impossible partial equality must
not use the matching-lane fallback. Fixed and independently retested with
`tx % 32 == -1`, `== 40`, and an unknown selector.

All nine changes are implemented. A targeted integration run found a shared-fill
constructor mismatch: TileSight's Store is for global destinations. Shared writes
now use the same Load(register, smem, ldst) representation as existing scalar
shared writes, with closed-table validation and both GDN cases passing.

The partition certificate is local to proven source/operation allocations;
unrelated source requirements do not suppress a valid certificate. An incomplete
average replacement still blocks certification. Neither marker issuance nor final
binding can silently repair an unproven FLOPs/shape mismatch.

See [validation](requirements-strengthening-validation.md). The final frozen
full-catalog scan completed: 268 cases, 223 latency outputs (previously 213),
zero lost latency outputs; six cases still have requirements. Four existing
estimates differ (one only by rounding); see the validation audit.

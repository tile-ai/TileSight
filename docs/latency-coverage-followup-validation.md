# Latency coverage follow-up validation

Date: 2026-11-05. Baseline: `a5074d8` (preceding implementation `74cc9f3`).
Plan: [latency-coverage-followup-plan.md](latency-coverage-followup-plan.md).

## Implementation and review

Common post-P3 graph normalization now describes global/global copies, atomic
RMW approximation and scan read/compute/write. Workload provides scan addition
counts and allreduce group geometry; final binding handles these and zero-cost
RNG. P2/P3 dependency solvers and the backend are unchanged.

Structure owns the non-WS invariant-thread-guard/fixed-loop containment rewrite.
Its raw source/query inventory remains stable; branch selection replays the
normalized traversal. The original condition owns its cost once; the moved
condition is only a participation mask. Ordinary loop predicates use recorded
first-iteration bindings, while loop domains and addresses remain symbolic.
WS regions and ancestors containing WS are excluded from these rewrites.

Independent plan review and implementation review both approved. Implementation
review found and verified fixes for mixed-dtype allreduce and empty scan costs.
Unsupported heterogeneous reductions retain a requirement, and empty scans
preserve event identity and dependencies without memory resource occupancy.

## Tests

- Local cost/graph binding tests: 25 passed.
- Native targeted selection, structure, lineage and binding run: 72 passed.
- Broader native validation: 288 passed, one pre-existing failure in
  `test_tile_operation_work.py::test_tile_work_retains_inactive_and_unknown_issuer_contexts`.
  The same test fails on `/tmp/workload-lineage-r3-checkout`: its expectation of
  a retained inactive GEMM FLOP quantity disagrees with the existing empty-work
  result. This unrelated test was not changed.
- Independent reviewer: 43 native tests and a two-level guard/loop example
  selected three times; no lineage loss or duplicated condition cost.

Four examples ran before the targeted catalog. All completed, with exact
latency and source-work comparisons against `workload-lineage-r4-examples`:

| Example | Kernel body, microseconds |
| --- | ---: |
| GEMM | 1764.8001684481603 |
| GQA | 561.4463536699903 |
| GELU | 126.7032036458077 |
| Sum | 43.63539435386268 |

## Targeted catalog

Frozen run: `/data/home/ang.gao/tmp/latency-coverage-r1-targeted`.
Machine-readable comparison:
[latency-coverage-followup-targeted.json](validation/latency-coverage-followup-targeted.json).
Seven previously blocked cases now have latency, with no lost latency among
the ten targeted cases:

| Case | Microseconds |
| --- | ---: |
| dropout-bf16-67108864 | 70.10111166934622 |
| gemv-smallbatch-m1-n2048-k8192 | 12.787770489028155 |
| gemv-smallbatch-m2-n2048-k8192 | 17.31494468435736 |
| mamba-da-cumsum | 0.164721897271895 |
| moe-align-scatter | 0.03776499509676989 |
| moe-contiguous-gather-aligned | 1.3034057142857143 |
| moe-contiguous-gather-tight | 1.1585828571428571 |

Numerical spot checks: Mamba scan binds 5024 additions and 4096 bytes in each
memory direction. Scatter atomic binds 256 integer additions and 1024 bytes
in each RMW direction, with the no-contention assumption. Global/global copy
has separate memory legs. Unit tests verify old-result completion dependencies,
distance preservation, partial/reverse scans and independent allreduce groups.

Fused TopK P3 audit: participant groups 1 -> 0, loops 24 -> 9, chains 34 -> 2.
The 16 lane-zero tail loops become one common loop. All 114 prior C projection
requirements disappear. Its remaining scalar multiplication still has unknown
physical participation (one `scalar_operation_count_unresolved`). This is not
the fixed-loop topology problem.

Other remaining targeted requirements:

| Case | Requirements |
| --- | --- |
| moe-align-count | 1 global_transfer_bytes_unresolved |
| topk-selector | 38 scalar_operation_count_unresolved, 10 scalar_memory_bytes_unresolved, 4 global_transfer_bytes_unresolved |

These remaining quantities lack closed participation/count information. The
new binding rules preserve them as requirements; no post-test gate relaxation.

## Full catalog

Frozen checkout: `/tmp/latency-coverage-r2-checkout`.
Background run: `/data/home/ang.gao/tmp/latency-coverage-r2-full-scan`.
Command: `python3 -m tools.tileops_cases.background start --model-route staged
--jobs 4 --timeout 600 --output <run> --tilesight-source-root <backend>`.
The run manifest fingerprints source files and backend revision.
The local selection report notice was subsequently clarified to describe the
recorded first-iteration policy; this is text only and changes no scan result.

Expected 268 cases, excluding the default five deferred cases:
`attention-dense-fp8-s8192`, `attention-mla-decode-split1-k8192`,
`moe-grouped-gemm-tight`, `unmapped-gqa-ws-persistent-causal-8192`, and
`unmapped-gqa-ws-persistent-noncausal-8192`. The include-deferred flag is false.

Comparison baseline: `/data/home/ang.gao/tmp/workload-lineage-r4-final-scan`.
That run included MLA and used a 900-second limit; this run uses 600 seconds.
Any new timeout must therefore be checked with the old limit before calling it
a semantic regression. MLA is excluded from the comparison denominator.

The scan finished successfully in 1767.85 seconds (29.5 minutes), with all 268
cases recorded. Outcomes: 211 latency results with complete semantics, two
latency results with gaps, and 55 without latency. Statuses: 213 complete,
21 partial, 34 failed. There were no timeouts.

On the same case set, latency coverage increased from 203 to 213: ten gains,
zero losses. Existing latency values changed in six cases; these changes still
need numerical/semantic inspection and are not an accuracy validation. The
four primary examples retain exactly their prior workload and latency.

The remaining 55 cases comprise 21 stopped by requirements, 15 capture failures,
six build failures, and 13 analyze failures. No unrelated fixes were made after
this scan. Detailed case-by-case evidence is in
[latency-coverage-followup-full.json](validation/latency-coverage-followup-full.json).

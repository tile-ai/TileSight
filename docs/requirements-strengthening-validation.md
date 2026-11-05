# Requirements strengthening validation

Date: 2026-11-05. Baseline: `fe8f1c6` and frozen
`/data/home/ang.gao/tmp/latency-coverage-r2-full-scan`.
Plan: [requirements-strengthening-plan.md](requirements-strengthening-plan.md).

## Review and tests

Independent plan and implementation review approved. The reviewer independently
verified that known impossible partial equalities do not use workload-count
estimates. Unknown equality counts remain assumptions, not exact actor facts.

- Final native focused suite: **198 passed, 1 expected failure**. Includes branch
  queries, supplied-input bounds, work binding, WS budget conservation and
  local partition certificates, reduction/copy decomposition and closure.
- Broader participant/selection suite: **141 passed, 6 failed**. All six failures
  reproduce on the pre-change frozen checkout `/tmp/latency-coverage-r2-checkout`.
  Their expectations predate the first-iteration branch-selection policy;
  they are not counted as passing or as new regressions. No unrelated test or
  production changes were made to eliminate these failures.
- Six existing failing assertions: `test_representative_cta.py` mixed-loop guard
  and nested symbolic-alternatives cases; `test_participant_facts.py` full,
  cap16 and multibox specialization cases; `test_participant_domain_pipeline.py`
  unresolved-membership `[loop]` case.
- Tests cover unsafe shifts, input-bound fact leakage, partial impossible masks,
  preserving unresolved query status, zero-loop instance inventory, copy and
  reduction endpoint/distance preservation, idempotence, shared-fill closure,
  ordinary GEMM guards and source-partition conservation.

## Four examples

`/data/home/ang.gao/tmp/requirements-strengthening-r2-examples`, compared with
`latency-coverage-r1-examples`: exact source-work and latency equality, all complete.

| Example | Kernel body, microseconds |
| --- | ---: |
| GEMM | 1764.8001684481603 |
| GQA | 561.4463536699903 |
| GELU | 126.7032036458077 |
| Sum | 43.63539435386268 |

## Targeted catalog

Initial run: `/data/home/ang.gao/tmp/requirements-strengthening-r1-targeted`.
Final shared-fill correction: `requirements-strengthening-r2-targeted`.
[Targeted comparison](validation/requirements-strengthening-targeted.json) retains
cost facts, assumptions and before/after outcomes.
All 14 targeted cases now clear the previously discussed requirements.
Nine obtain latency; five expose analyze-stage failures. This does not establish
accuracy of the resulting estimates or eliminate their recorded assumptions.

| Case | Result / microseconds |
| --- | --- |
| deltanet-fwd-output-s8192 | 73.195586200098 |
| deltanet-bwd-parallel-s8192 | 203.78411786348778 |
| gdn-prefill-prepare-w-u-bhtd-tl-s8192 | 75.15456365120129 |
| gdn-prefill-prepare-w-u-bthd-tl-s8192 | 82.25672763108254 |
| moe-align-small | 0.503622731700217 |
| moe-fused-topk | 0.7040309441464737 |
| rope-position-ids | 0.21259493181782854 |
| attention-nsa-compress-s8192-h16-d128 | 17.297279999999983 |
| attention-paged-prefill-plain-q8192-cache8192 | 4258.403596157762 |
| fp8-quant; attention-paged-prefill-fp8-q8192-cache8192 | Analyze rejects float8_e4m3fn |
| moe-align-count; both attention-bwd-f16-s8192 variants | Analyze finds no feasible periodic resource ordering |

Verified underlying facts: converting copy preserves 65,536 read bytes,
32,768 write bytes and 16,384 conversions; shared fill binds 8,192 bytes;
FP8 quant absmax splits 512 abs operations and 508 max combinations with original
dtypes. Fused TopK records estimated equality participation separately from
actor exactness. Partitioned backward GEMMs retain original shapes and bind
1,048,576 FLOPs per event, not the original 2,097,152 FLOPs twice.

The two GDN failures in the first run were a constructor-wiring defect found by
integration, fixed and rerun. The FP8 dtype and periodic ordering failures are
newly reachable downstream gaps, left for follow-up rather than weakening guards
or changing backend scheduling during this round.

## Full catalog

Frozen checkout: `/tmp/requirements-strengthening-r2-checkout`.
Run: `/data/home/ang.gao/tmp/requirements-strengthening-r2-full-scan`.
Command: background start, staged route, jobs=4, timeout=600 seconds.
Source/backend fingerprints are retained in
[the manifest](validation/requirements-strengthening-manifest.json); all analyzed source content
matches the local checkout after allowing CRLF/LF differences from git archive.
Modified sources match the transferred bytes.

268 cases; unchanged five default deferred cases:
`attention-dense-fp8-s8192`, `attention-mla-decode-split1-k8192`,
`moe-grouped-gemm-tight`, `unmapped-gqa-ws-persistent-causal-8192`,
`unmapped-gqa-ws-persistent-noncausal-8192`.

Finished successfully in **1664.09 seconds (27.7 minutes)**. All 268 cases are
recorded, with no timeouts and the same catalog/exclusion set as the baseline.
[Case-by-case comparison](validation/requirements-strengthening-full.json).

| Outcome | Before | After |
| --- | ---: | ---: |
| Latency output | 213 | 223 |
| Latency, complete semantics | 211 | 219 |
| Latency, retained gaps | 2 | 4 |
| Blocked by requirements | 21 | 6 |
| Capture failure | 15 | 15 |
| Build failure | 6 | 6 |
| Analyze failure | 13 | 18 |

Ten gains, **zero lost latency outputs**. The nine targeted successes above are
joined by `attention-decode-nosplit-rope-f16-k8192` (147.5612193339463 us).
Its `position = k*128+i < seqlen_kv` guard is true throughout the supplied
loop domain; the safe Boolean proof closes the previously unresolved work
count (64 invocations, 16,384 logical elements per invocation). This uses an
exact domain proof, not first-iteration selection in WS.

The five additional analyze failures are the previously blocked cases listed
above. Capture/build failure identities are unchanged. No unrelated fixes were
made during the full scan.

### Existing estimates that changed

The four primary examples remain exactly unchanged. Four catalog values differ
bit-for-bit, three materially and one by floating-point rounding only:

| Case | Before us | After us | Inspection |
| --- | ---: | ---: | --- |
| attention-mha-paged-decode-nosplit-k8192 | 151.8009344766816 | 151.0654639746462 | Known-true mask removes the unused `infinity * -1` arm; 1,048,576 fewer float multiplies over the loop. Source workload facts are unchanged. |
| attention-paged-prefill-rope_append-q8192-cache8192 | 54.19303200373527 | 16.227518951278284 | Right-shift predicate now permits CTA (0,0,0), choosing the valid aligned-page arm. Operations 99 -> 43; global writes 98,304 -> 32,768 bytes per CTA, removing the two alternative paths. |
| attention-paged-prefill-rope_fwd-q8192-cache8192 | 4260.188594862187 | 4259.069469179125 | Operations 113 -> 112 after branch simplification; aggregate arithmetic/memory quantities unchanged, graph placement differs. |
| unmapped-mha-decode-nosplit-8192 | 150.96561622028807 | 150.96561622028801 | Same known mask simplification as paged no-split; numerical timing difference is rounding only. |

RoPE append was independently rerun with P1 capture: representative linear CTA
0, coordinates (0,0,0), recorded condition
`shift_right(bx*64+8192,7) == shift_right(bx*64+8255,7)`, then arm.
All launch grids and thread counts in these comparisons are unchanged. These
are semantic/output inspections, not GPU accuracy measurements.

### Remaining pre-analyze requirements

Six cases, 67 records remain; they were not hidden by this round:

| Case | Remaining requirement |
| --- | --- |
| attention-nsa-topk-s8192-h16-d128 | 1 global-transfer byte quantity; main-axis varying workload remains deferred |
| attention-sliding-varlen-s8192 | WS periodic conversion + deferred region |
| group_conv3d_kernel-explicit-f16 | WS periodic conversion + deferred/empty region |
| grouped-gemm-nt-m8192-g8 | Scalar operation count + global-transfer bytes |
| moe-contiguous-aligned-scan | 6 scalar counts + 1 scalar memory byte quantity |
| topk-selector | 38 scalar counts + 10 scalar memory + 4 global-transfer byte quantities |

The other 39 cases without latency are the 15 capture, six build and 18 analyze
failures in the table. Existing persistent/MLA scalability exclusions remain
unchanged. Further work should discuss these categories separately, without
turning retained approximation records into new global rejection gates.


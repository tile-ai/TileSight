# Temporary omission of audited FP8 CUDA costs

Following the dtype translation fix, four cases reach throughput resolution but
lack mappings for FP32-to-FP8 E4M3 conversion or FP8 E4M3 conditional selection.
The user elected to omit these costs for the current stage.

The policy is applied in `tile_work_binding/binding.py`, where detached source
work is assigned a model primitive. Only the audited CUDA `convert` (FP32 input,
FP8 E4M3 compute/result) and `conditional` (FP8 E4M3 input/compute/result) forms
become zero-duration `SyncSpec` events. Their source identity, actor and graph
edges are preserved. Source work quantities remain available in the draft and
workload reports; the binding report and Program assumptions explicitly name
each omitted cost. These events do not add synchronization edges.

Transfers, tensor GEMM, other scalar arithmetic, reverse conversions and other
FP8 formats are unaffected. No backend source, capacity or scheduling settings
are changed. The public Program emitter remains a mechanical translator.

This is a cost approximation, not a claim that the corresponding instructions
are free on GPU. A calibrated backend cost model remains deferred.
It is tracked as TS-04 in [TileSight backend open questions](tilesight-backend-open-questions.md).

## Validation

55 native tests passed (tile work binding, dtype translation, Program
normalization and native table tests). Four staged examples retain identical
source workload and latency against the previous round.

The six FP8 cases all complete with latency in
`/data/home/ang.gao/tmp/fp8-cost-omission-r1-targets` (67.2 seconds, exit code 0).
All six retain identical source workload, operation identities/actors, Program
structure and dependencies. Only seven primitive costs change across the four
previously failing cases, with exactly seven corresponding assumptions.

| Case | Latency (us) | Omitted operations |
| --- | ---: | ---: |
| attention-paged-prefill-fp8-q8192-cache8192 | 3735.089821408543 | 2 |
| fp8-quant | 0.028267201998420855 | 1 |
| gemm-fp8-blockscaled-8192 | 3687.0218331375054 | 2 |
| gemm-fp8-epilogue-8192 | 2616.99786354143 | 2 |
| bmm-fp8-b1-8192 | 965.9857214490446 | 0 |
| fp8-lightning-indexer | 3.801007744254863 | 0 |

[Comparison evidence](validation/fp8-cost-omission.json). This was a targeted
validation. The subsequent [full-corpus checkpoint](release-readiness-scan.md)
confirms all six recoveries and unchanged latency for the 225 prior successes.

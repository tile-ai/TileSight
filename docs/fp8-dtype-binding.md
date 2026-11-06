# FP8 dtype translation at the Program API boundary

The six FP8 cases in logical-priority-r2 reached analyze but failed because
TileSight's public dtype schema does not accept `float8_e4m3fn`. The source
operation vocabulary has an older alias table; the new mechanical Program
emitter did not translate these names.

`semantics/program_binding/dtypes.py` translates `float8_e4m3fn` and
`float8_e4m3` to `fp8_e4m3`, and `float8_e5m2` to `fp8_e5m2`. The emitter
uses a detached primitive with translated input, result, compute and
accumulation fields for scalar, GEMM and reduction operations. This includes
GEMM expressed as explicitly assigned FLOPs. Each field retains its independent
type; FP8 input does not change FP32 accumulation. Unknown names remain subject
to backend validation, including distinct formats such as `float8_e4m3fnuz`.

No workload, dependency, Program table, backend source or scheduling options
change. Transfer byte counts and cache access descriptions are unchanged.

## Validation

Native tests: 37 passed, covering the new dtype integration tests, Program
normalization and native Program table tests. `git diff --check` passes.

Six-case run: `/data/home/ang.gao/tmp/fp8-dtype-r1-targets`, exit code 0,
56.29 seconds. All six clear the dtype rejection. Their source Program tables
(excluding run identity) and requirements exactly match the previous full scan.

| Case | Result |
| --- | --- |
| bmm-fp8-b1-8192 | Latency 965.9857214490446 us |
| fp8-lightning-indexer | Latency 3.801007744254863 us |
| attention-paged-prefill-fp8-q8192-cache8192 | FP32-to-FP8 convert: CUDA throughput mapping missing |
| fp8-quant | FP32-to-FP8 convert: CUDA throughput mapping missing |
| gemm-fp8-blockscaled-8192 | FP8 conditional operation: CUDA throughput mapping missing |
| gemm-fp8-epilogue-8192 | FP8 conditional operation: CUDA throughput mapping missing |

Four staged examples completed with identical source workload and latency,
using `/data/home/ang.gao/tmp/logical-priority-r2-examples` as the baseline.
The remaining throughput failures are recorded for separate design; no fallback
cost or backend option was introduced. No new full scan was run for this change.

[Machine-readable evidence](validation/fp8-dtype-binding.json).

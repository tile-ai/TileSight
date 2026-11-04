# Non-WS staged latency gap ledger

Status: classified after throughput mapping, 2026-11-04.

Source scans:

- complete staged baseline:
  `/data/home/ang.gao/development/nonws-staged-full-20261103-r4`;
- throughput rerun:
  `/data/home/ang.gao/development/nonws-throughput-mapping-20261104-r1`.

Of the 216 cases classified as non-WS, all complete P2.  After adding the
width-derived CUDA integer throughput mapping, 151 produce complete latency.
The remaining cases split at the public `analyze` boundary as follows.

## Before analyze: 56 cases

These cases contain explicit ProgramTable or primitive-binding requirements.
No backend operation is fabricated, so `analyze` is intentionally not called.
Requirement families overlap by case.

| Requirement | Cases | Records | Owning layer |
| --- | ---: | ---: | --- |
| `operation_fields_unresolved` | 28 | 1715 | workload/instance-work binding |
| `copy_conversion_needs_explicit_endpoint_mapping` | 24 | 44 | access/primitive binding |
| `cross_region_target_constraint_pending` | 1 | 113 | P3 target projection |
| `primitive_rule_unavailable:atomic_scalar` | 6 | 8 | primitive binding |
| `numeric_trip_count_missing` | 4 | 5 | structure/workload aggregation |
| `fill_storage_mapping_pending` | 3 | 4 | primitive binding |
| RNG init/sample rules | 1 | 2 | primitive binding |
| scan rule | 1 | 1 | primitive binding |
| compound-group target projection | 1 | 1 | P3 target projection |

The largest family is not a dependency failure.  Its underlying findings are
unresolved operation count, read/write bytes, FLOPs, physical participant
count, partial-participant logical elements and one unresolved instance weight.
Representative groups are pooling and ArgMax/ArgMin; NSA/Paged/Varlen
attention; GEMV/grouped GEMM; Mamba/GDN/GLA; FFT; and MoE alignment.

The copy-conversion family likewise already has source and destination access
records, but lacks a declared conversion endpoint contract.  It covers BMM,
DeltaNet/GDN recurrence copies, DSA/NSA attention and two unmapped examples.

## After analyze: 9 cases

These cases have a fully bound Program and enter TileSight `analyze`.

| Failure | Cases | Interpretation |
| --- | ---: | --- |
| no feasible periodic resource ordering | 3 | backend scheduling/model topology |
| unsupported `float8_e4m3fn` dtype | 3 | TileSight dtype canonicalization |
| unsupported `uint16` dtype | 1 | TileSight dtype canonicalization |
| global-to-global operation bound as `Load` | 2 | primitive binding contract bug |

The resource-ordering cases are BatchNorm train and raw DeltaNet/gated-DeltaNet
decode.  The dtype cases are FP8 quantization, two FP8 GEMM variants and TopK
selector.  The contract failures are the aligned and tight MoE contiguous
gather kernels.

## Priorities

1. Fix the two global-to-global gather bindings; they are a narrow adapter bug.
2. Add public dtype canonicalization for `float8_e4m3fn` and decide the CUDA
   issue contract for `uint16`.
3. Work through pre-analyze operation fields by owning pass, beginning with
   copy conversion and the shared participant/workload representation.
4. Inspect periodic resource-ordering witnesses separately; do not weaken
   dependencies to obtain a schedule.

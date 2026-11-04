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

### Engineering-size audit

The requirement counts above are instance counts.  They must not be used as
implementation-size estimates: loops and representative-instance projection
can duplicate one source operation many times.

`operation_fields_unresolved` contains 1,715 instance requirements but only
875 unique `(case, source operation)` pairs.  Those pairs reduce to a small
number of owning contracts:

| Root contract | Cases | Unique source operations | Notes |
| --- | ---: | ---: | --- |
| logical/physical participant domain | 21 | 751 | one domain-to-count rule; unresolved byte/FLOP/count quantities are consequences |
| P1 instance weight | 1 | 56 | NSA TopK only; 896 projected instances amplify these 56 sources |
| source-work identity join | 5 | 62 | `workload_fact_missing`; sampled rows are normalized-source identity mismatches, not 62 unknown operation rules |
| symbolic copy extent | 2 | 4 | NSA Compress and TopK |
| reduction combine geometry | 2 | 2 | two small-batch GEMV cases |
| atomic update geometry | 1 | 1 | overlaps the participant-domain group |

The dominant operation names (`mul`, `load`, `store`, `add`, `convert`, and
comparisons) confirm that this is chiefly a shared counting-domain problem,
not a missing primitive vocabulary.  The largest affected cases are AvgPool3D,
Paged Attention variants, FFT, MoE scan, MaxPool2D and grouped GEMM.

The first concrete cause was repaired by moving logical counting-domain checks
out of the WS helper and removing role ownership from numeric authorization.
The 573 catalog records now all report the next specific cause:
`logical_participant_membership_unresolved`.  Their physical thread boxes are
generally available; ordinary participant construction marks membership
inexact when any execution predicate is unresolved, including CTA-, logical-
or data-dependent predicates that do not alter thread membership.  Structure
must separate execution certainty from thread-membership certainty before the
workload formula can remain numeric.  Physical-thread-only work is similarly
held when the participant domain is not represented as one reliable exact box.
The later primitive binder still rejects the whole row when it sees either an
issue or a `None` quantity; that admission change remains separate.

`copy_conversion_needs_explicit_endpoint_mapping` contains 44 requirements and
44 unique source copies across 24 cases; it is not inflated by instance
projection.  All are numeric converting copies from `float32` to `float16` or
`bfloat16`:

| Endpoint form | Source copies | Existing implementation coverage |
| --- | ---: | --- |
| register to shared memory | 34 | the WS `cast -> transfer` decomposition already expresses this form |
| register to global memory | 8 | the same decomposition already expresses this form |
| global to shared memory | 2 | needs an explicit load/conversion/store endpoint contract |

The existing conversion helper is currently wired only into WS projection.
The 42 register-origin copies should therefore be handled by moving/generalizing
that cost lowering at the common ProgramTable boundary, with dependency
endpoints rewritten once.  The two global-to-shared copies need a separately
reviewed lowering because a TMA transfer cannot be assumed to perform the
dtype conversion.  Tensor rank, tile shape and CTA projection vary, but those
are data carried by the access records rather than separate conversion rules.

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
3. Close the shared participant/workload representation first, then repair the
   P1 weight and source-identity joins.  Treat missing numeric quantities as
   consequences rather than adding per-operation fallbacks.
4. Generalize the existing converting-copy decomposition at the common table
   boundary for the 42 register-origin copies; design the two global-to-shared
   conversions separately.
5. Inspect periodic resource-ordering witnesses separately; do not weaken
   dependencies to obtain a schedule.

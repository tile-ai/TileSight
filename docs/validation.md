# Validation

## Staged full-corpus checkpoint (2026-11-06)

The current staged route produces latency for 231 of 268 selected cases, with
five explicitly deferred cases. All 225 previous latency outputs are unchanged;
six FP8 cases recover. The remaining 4 requirement, 21 build/capture and 12
analyze cases are unchanged. See the [frozen scan and comparison](release-readiness-scan.md).
The older sections below are historical validation of earlier routes.

## Guarded global read recovery, R1a (2026-10-15)

This bounded stage recovers lazy, zero-origin prefix reads from global memory.
It does not admit arbitrary guarded accesses, selected on-chip reads or shared
definitions with multiple consumers. The design and corrective ownership gate
passed independent plan/code review before the second frozen run below.
Independent result review approved the scoped stage with no remaining blocking
semantic or numerical regression finding. This is not byte-identical generated
code or fresh runtime-accuracy acceptance.

| Check | Result |
|---|---|
| Full test suite | 396 passed, two historical observation-version skips; 114.64 seconds |
| Focused guarded-read suite | 47 passed, including all three unchanged catalog targets |
| Representative examples | Five complete JSON, HTML, CSV and Perfetto bundles; model payloads unchanged except relocated request paths |
| Full fixed catalog | 130 complete, 137 refused, six construction failures; 443.81 seconds |
| Existing successes | All 127 remain complete with exactly unchanged latency |
| Strict successful report comparison | 126 identical; one differs only in generated CUDA source hash |
| Catalog identity | All 273 case identities unchanged |
| Frozen source | All 406 files unchanged throughout tests, examples, catalog scan and comparison |

The recovered cases are `all-edge-f16-2x8192x64`,
`any-edge-f16-2x8192x64`, and `count_nonzero-edge-f16-2x8192x64`.
They retain 128 source reads/conversions per CTA, full comparison/selection
work, and the 256-wide final reduction. Whole-grid global input reads are
2,097,152 bytes. No case parameters or upstream kernels were changed.

The byte-exact comparison command returned failure for AdaLayerNorm's generated
CUDA digest. Independent forensic reproduction matched both exact digests by
swapping only use-site names of two scratch pointers with identical addresses
(`buf_dyn_shmem + 2048`); declarations and all other bytes were unchanged.
The mismatch is retained, not normalized away. Six already-refused reports also
have generated-source digest differences; this investigation does not establish
their equivalence. Runtime observation matching remains strict.

The first frozen R1a run remains unaccepted: result review found duplicated work
when a guarded definition had multiple consumers. The corrective implementation
refuses that unsupported ownership pattern rather than duplicating operations.
The second frozen source digest is
`57471dfa295bfa23300f733dd9336e53a7f9ab2415054992f5afce9fce52307d`.
TileLang, TileSight and TileOps revisions are unchanged from the baseline below.
This run includes synthetic joint-interface tests but no new GPU measurements
or matched real-observation joint acceptance. Changed refusal diagnostics are
not counted as recovered cases.

## Structured-semantics final read-only validation (2026-10-14)

Development gates through Step 4b2 r6, mechanical module extraction and report
presentation closure passed independent review before this run. The frozen
implementation uses TileLang 0.1.12, TileSight
`75428c41b7a1127497151a3db4316a1223d342cf`, and the 273-case TileOps catalog at
`ec7637d9bc886aceb861a4c99782ac9b42c614cf`. No implementation, test expectation or
case configuration was changed during final validation.

| Check | Result |
|---|---|
| Full test suite | 349 passed; two historical observation-version skips; 90.53 seconds |
| Representative examples | Five complete JSON, HTML, CSV and Perfetto bundles |
| Catalog integrity | 273 unique cases; exact catalog identity and case set preserved |
| Full catalog | 127 complete, 140 refused, six existing construction failures; 453.13 seconds |
| Successful latency comparison against accepted r6 | All 127 exactly unchanged |
| Paired report comparison | 267 reports: 259 identical; eight differ only in generated CUDA source hash |
| Existing CSV comparison | All 524 files unchanged; two compiler-plan evidence tables added |
| Frozen source | All 402 files unchanged throughout tests, examples, scan and parser timing |

The final independent review found no new blocking semantic or regression
finding. This accepts the scoped refactor and its declared boundaries; it is
not full-catalog coverage or fresh measured-accuracy acceptance.

### Coverage and remaining findings

The original baseline had 148 successful cases. This baseline's 127 are **case
counts, not operator counts**, and do not represent a coverage increase. The
21 additional refusals expose 17 unsupported access/predicate projections and
four implicit-accumulator state-version projections. These are adapter
limitations, not evidence that those kernels are invalid. The per-case reasons
are retained in [the coverage table](../tools/tileops_cases/coverage.csv).

The six construction failures are the same cases and failure categories as r6.
Four diagnostic texts differ only in temporary/checkout paths and bounded
traceback truncation. All 267 `kernel.tir.txt` files and report planned-IR
digests match. Eight generated-CUDA hashes vary on already refused cases; their
original values remain in the receipts. This run does not prove every such
variation benign or weaken the joint path's source-identity checks.

Five synthetic joint-interface tests verify reuse of the emitted Program,
feedback and report generation; they are not GPU measurements. Two real
historical Sum-observation tests retain their TileLang 0.1.14 versus 0.1.12
identity mismatch and skip. Consequently, matched real-observation joint
revalidation remains outstanding. No new NCU or CUPTI collection was performed.

Relative to Step 4b1, accepted r6 adds necessary protocol constraints. Catalog
GQA changes from 643.2124976974134 to 643.3078033733558 microseconds (+0.014817%)
with selected II unchanged; the change is in loop-boundary composition. Basic
GEMM's recurrence bound changes without changing selected II or final latency.
BMM's final latency remains 3492.6980375383196 microseconds. Mechanical extraction
and presentation closure add no further numerical change.

### Example regression values (also unchanged in R1a)

| Example | Model latency (microseconds) |
|---|---:|
| `gemm` | 1399.525955 |
| `gemm_pipelined` | 1399.525955 |
| `gqa` | 448.343187 |
| `gelu` | 67.970194 |
| `sum` | 36.049200 |

These are model regression values, not new measured-accuracy results. JSON,
HTML and CSV values and source attribution were independently checked; all five
Perfetto traces parse and retain finite, nonnegative duration events. Compiler
plan witnesses are rendered from the same JSON values in HTML and CSV, including
their limited physical-schedule and boundary-cost claims.

### Parser performance observation

Separate processes on the same environment ran one warmup and three timed
`translate` calls on each captured input. The table records median milliseconds;
it excludes lowering, Program emission, protocol proof and TileSight analysis.

| Input | Accepted r6 | Final frozen tree | Normalized operations / loops |
|---|---:|---:|---:|
| GEMM, K=8192 | 26.234 | 25.566 | 6 / 1 |
| GQA | 214.523 | 201.181 | 42 / 1 |
| GELU | 12.287 | 11.519 | 3 / 0 |
| Sum | 9.853 | 9.324 | 5 / 0 |
| GEMM, K=16384 | 26.613 | 25.428 | 6 / 1 |
| GEMM, K=32768 | 26.798 | 25.500 | 6 / 1 |

Input planned-IR digests and normalized structure match between both versions.
GEMM retains six operations and one loop at 128, 256 and 512 iterations. This
checks normalized output size, not every temporary internal data structure.
Three samples are a lightweight observation, not a statistically established
speedup or a general parser complexity guarantee.

### Reproducibility receipt

The tested adapter has base commit `b0c72edd2af36a8ef881f484bfb294fba3ed4b04`
plus the reviewed, uncommitted development snapshot. The base commit alone is
not its identity. Detailed artifacts are retained outside the repository under
`tilesight-final-acceptance-W3Hl2C9D` on the validation host:

- Full source archive SHA-256:
  `b91f5095a0b20b359c99998607eac6be901224b5ba9ad9d9385685b0b734af3d`.
- Frozen 402-file manifest digest:
  `ec4713009aaa39690c7f317ce0a4383bf0f057ef346178fc2188debbdfbfeef6`.
- Full tracked patch, 51-file source/test digest manifest, acceptance commands,
  logs, all-field comparison, per-case reports and separate parser timing logs.

The working-tree validation summary and coverage table are updated from those
read-only results after the run; the frozen source archive is not rewritten.
See the [review plan](structured-semantics-plan.md) for the development gates.

The measurements and historical comparisons below predate this refactor.
They are retained for reference, not presented as new measurements or validation
of a subsequently changed model. No NCU collection is part of this refactor.

## Historical examples against NCU

Measurements: one NVIDIA H200 NVL (132 SMs, driver 610.43.02), Nsight Compute
2025.3, application replay, five warm-up launches, no clock or cache control,
zero-filled inputs, TileLang 0.1.14. The capture driver and the model compile
the same CUDA source (the joint analysis checks its hash).

Model: TileSight `75428c4`, `H200_SXM` with `set_to_microbench` (SM clock
1.73 GHz, DRAM 4.2 TB/s). "Joint" adds the measured SM clock, then the measured
L2 and DRAM traffic, then NCU's resident CTAs per SM where they differ from
TileSight's.

| Example | Resident CTAs per SM (TileSight / NCU) | Compile facts only | + SM clock | + traffic | + NCU residency | NCU | Error after joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gemm` (hand-written WS) | 2 / 1 | 1399.53 µs | 1399.53 µs (1.608 GHz) | 1674.11 µs | 2188.46 µs | 2272.77 µs | −3.7% |
| `gemm_pipelined` (compiler WS) | 2 / 1 | 1399.53 µs | 1399.53 µs (1.604 GHz) | 1685.20 µs | 2198.27 µs | 2100.00 µs | +4.7% |
| `gqa` | 1 / 1 | 447.05 µs | 481.18 µs (1.605 GHz) | 483.36 µs | | 690.08 µs | −30.0% |
| `gelu` | 24 / 12 | 67.97 µs | 67.97 µs (1.714 GHz) | 67.91 µs | 64.82 µs | 76.35 µs | −15.1% |
| `sum` | 7 / 6 | 36.05 µs | 36.05 µs (1.769 GHz) | 36.85 µs | 37.90 µs | 37.89 µs | +0.0% |

The residency is TileSight's, from the storage it counts; model profiling runs
TileLang lowering but no device compiler or register allocator. In this
historical measurement it is above the hardware's for four of the five kernels:

- the GEMMs declare 96 KiB of fragments and 96 KiB of shared memory per CTA,
  which fit twice; the compiled kernels use 240 and 168 registers per thread
  (240 and 252 KiB of the 256 KiB register file), so the hardware holds one;
- GELU and Sum keep their register buffers outside a pipeline, where TileSight's
  liveness analysis does not look, and TileSight's architecture has no per-SM
  thread limit, so GELU reaches `max_blocks_per_sm` (24); its 40 registers per
  thread allow 12;
- Sum's 32 KiB of shared memory fit seven times into TileSight's 228 KiB; the
  hardware holds six (its 76 registers per thread, and the 1 KiB of shared
  memory it reserves per CTA, each allow six).

The joint analysis adopts NCU's residency last, so its results do not depend on
this. What remains:

- **GEMM.** Two resident CTAs make the compile-facts estimate 38% and 33% low;
  with one CTA per SM it is 1765 µs (−22% and −16%). The cache model's DRAM
  traffic is exact (4.364 GB read; B is re-read 31 times because the L2 does not
  hold it across a wave of CTAs in launch order). L2 reads are 1.82× the
  model's: TileSight assumes that neighbouring CTAs share A tiles through an
  "L1.5" level, which the hardware does not provide for these TMA loads. With
  measured traffic and residency the estimate is within 5% for both GEMMs. The
  `cache_utilization` diagnosis reports the 31-fold re-read; a block swizzle
  would remove most of the DRAM traffic.
- **GQA.** Compute bound: traffic does not matter. NCU shows the tensor pipe
  busy 45.9% of the time against the model's 66%, with warps stalled on fixed
  latencies (`wait` 24.8%) and long scoreboard (15.1%) at 14% achieved
  occupancy. TileSight prices operation service and completion latency, not the
  instruction-level latency a single resident CTA per SM leaves exposed; the
  `latency_exposure` diagnosis flags this kernel.
- **GELU.** DRAM traffic and the instruction count are right (the model counts
  23 FP32 operations per element; NCU executes 24 instructions per element,
  loads and stores included). The model puts both DRAM (98.5%) and the CUDA
  cores (96%) near saturation and, composing resident CTAs by the per-SM
  resource bound, overlaps them perfectly, so the math costs nothing. Variants
  of the same kernel on the same GPU (NCU durations; the model at the residency
  NCU reports) split the 12.2 µs gap:

  | Variant | Model | NCU |
  |---|---:|---:|
  | GELU's loads and stores only, 16 CTAs/SM | 65.91 µs | 68.80 µs |
  | the same, pinned to GELU's 12 CTAs/SM | | 70.91 µs |
  | plus half of GELU's math (13 instructions per element) | | 68.48 µs (16 CTAs/SM) |
  | GELU (24 instructions per element, 12 CTAs/SM) | 64.88 µs | 77.12 µs |

  The memory stream alone is modeled within 4%. Half of the math is hidden
  completely; the full math is not: at 12 resident CTAs the kernel issues at
  2.96 of 4 instructions per cycle while DRAM runs at 73% of peak, so neither
  resource is saturated and the two do not overlap fully. About half of the gap
  is this co-limitation, a sixth is the lower residency (40 registers per
  thread), a quarter is the streaming efficiency of the loads and stores.
- **Sum.** Within 0.1% after the joint analysis. The compile-facts estimate is
  4.9% low, 2.7 points of it from the seventh resident CTA.

Version 0.4.0 of this adapter reported 2671.96, 516.90, 71.23 and 36.62 µs for
`gemm`, `gqa`, `gelu` and `sum` (its validation records), that is +17.6%,
−25.1%, −6.7% and −3.4% against these measurements. Its GEMM estimate is 2.25×
the tensor-core floor while the tensor pipe is busy 56% of the measured time;
its own joint run, which replaced L2 traffic with the measured value, moved the
GEMM error to +29.8%. The present model's compile-facts estimates are lower
because of the residency, L2 and latency terms above, which are missing rather
than added elsewhere; with measured traffic and residency the GEMM error falls
to 4%.

## Historical TileOps baseline

The original frozen baseline scan over the 273 cases recorded 148 complete,
119 refused and six construction failures. These are historical results,
not the contents of the current `coverage.csv`; the current table and suite
README describe the current recovery-stage result reported above.

The middle-IR path of version 0.4.0 completes 195 of the same cases (its code at
`2b5435c` with TileLang 0.1.12; its pinned TileSight revision `7dd2179` is not
public, so a compatible revision was used with the revision check bypassed). 141 are
complete in both; on those, the two estimates agree within 10% for 112 cases.
Seven cases are complete only in this version (among them the warp-specialized
GQA kernel, which 0.4.0 does not project). The 54 complete only in 0.4.0 are
windowed pooling and convolution reads (14), atomics, random numbers and other
operations without a TileSight counterpart (9), branches on the CTA index or on
data (8), per-thread state inside `T.Parallel` (4), GEMMs with a transposed A
operand (4), nested splits of one grid axis (3), and 12 single constructs.
Three 0.4.0 estimates
are below the time the model's own DRAM traffic needs at the 4.8 TB/s peak
(the gated activations `geluandmul`, `gelutanhandmul`, `siluandmul`, which read
both halves of their input); this version models both halves.

## Tests

```bash
TILESIGHT_SOURCE_ROOT=/path/to/TileSight python -m pytest tests
```

`test_examples.py` checks the compiled facts and estimates of the five
examples; `test_joint.py` replays the recorded `sum` observation
(`tests/fixtures/sum-h200nvl-observation.json`, device UUID and paths removed)
and checks that a mismatched observation is not adopted; `test_ncu.py` covers
the NCU CSV import and request contract without a GPU; `test_refusals.py` and
`test_cli.py` cover refusals and the command line. With TileLang 0.1.12 the
joint test checks that the 0.1.14 recording is refused as a different
compilation, then skips.

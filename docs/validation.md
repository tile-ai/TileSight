# Validation

## Examples against NCU

Measurements: one NVIDIA H200 NVL (132 SMs, driver 610.43.02), Nsight Compute
2025.3, application replay, five warm-up launches, no clock or cache control,
zero-filled inputs, TileLang 0.1.14. The capture driver and the model compile
the same CUDA source (the joint analysis checks its hash).

Model: TileSight `75428c4`, `H200_SXM` with `set_to_microbench` (SM clock
1.73 GHz, DRAM 4.2 TB/s). "Joint" adds the measured SM clock, then the measured
L2 and DRAM traffic.

| Example | Compile facts only | + measured SM clock | + measured traffic | NCU | Error after joint |
|---|---:|---:|---:|---:|---:|
| `gemm` (hand-written WS) | 1765.16 µs | 1766.31 µs (1.608 GHz) | 2188.46 µs | 2272.77 µs | −3.7% |
| `gemm_pipelined` (compiler WS) | 1765.15 µs | 1766.34 µs (1.604 GHz) | 2198.27 µs | 2100.00 µs | +4.7% |
| `gqa` | 447.05 µs | 481.18 µs (1.605 GHz) | 483.36 µs | 690.08 µs | −30.0% |
| `gelu` | 64.88 µs | 64.88 µs (1.714 GHz) | 64.82 µs | 76.35 µs | −15.1% |
| `sum` | 37.08 µs | 37.08 µs (1.769 GHz) | 37.90 µs | 37.89 µs | +0.0% |

Resident CTAs per SM and registers per thread equal NCU's for all five (1 and
240 for `gemm`, 1 and 168 for `gemm_pipelined` and `gqa`, 12 and 40 for `gelu`,
6 and 76 for `sum`). What remains:

- **GEMM.** The cache model's DRAM traffic is exact (4.364 GB read; B is
  re-read 31 times because the L2 does not hold it across a wave of CTAs in
  launch order). L2 reads are 1.82× the model's: TileSight assumes that
  neighbouring CTAs share A tiles through an "L1.5" level, which the hardware
  does not provide for these TMA loads. With measured traffic the estimate is
  within 5% for both GEMMs. The `cache_utilization` diagnosis reports the
  31-fold re-read; a block swizzle would remove most of the DRAM traffic.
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
  of the same kernel on the same GPU (NCU durations) split the 12.2 µs gap:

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
- **Sum.** Within 0.1% once measured traffic is used; the compile-facts
  estimate is 2.1% low.

Version 0.4.0 of this adapter reported 2671.96, 516.90, 71.23 and 36.62 µs for
`gemm`, `gqa`, `gelu` and `sum` (its validation records), that is +17.6%,
−25.1%, −6.7% and −3.4% against these measurements. Its GEMM estimate is 2.25×
the tensor-core floor while the tensor pipe is busy 56% of the measured time;
its own joint run, which replaced L2 traffic with the measured value, moved the
GEMM error to +29.8%. The present model's compile-facts estimates are lower
because the L2 and latency terms above are missing, not added elsewhere; with
measured traffic the GEMM error falls to 4%.

## TileOps cases

`python -m tools.tileops_cases.run coverage` over the 273 cases: 144 complete,
123 refused, 6 failed while building the kernel (see
[the suite README](../tools/tileops_cases/README.md) and `coverage.csv`).

The middle-IR path of version 0.4.0 completes 195 of the same cases (its code at
`2b5435c` with TileLang 0.1.12; its pinned TileSight revision `7dd2179` is not
public, so a compatible revision was used with the revision check bypassed). 140 are
complete in both; on those, the two estimates agree within 10% for 99 cases.
Four cases are complete only in this version (among them the warp-specialized
GQA kernel, which 0.4.0 does not project). The 55 complete only in 0.4.0 are
windowed pooling and convolution reads (14), atomics, random numbers and other
operations without a TileSight counterpart (9), branches on the CTA index or on
data (8), per-thread state inside `T.Parallel` (4), GEMMs with a transposed A
operand (4), nested splits of one grid axis (3), and 13 single constructs.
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

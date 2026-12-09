# Sampling phase calibration

This opt-in example shows how to carry resolved TopK, TopP, and fused TopKTopP
workloads into TileSight. It includes a CPU replay of a compact S5000
calibration and an H200 example that calculates launch geometry and logical
I/O. The calibrated results cover prediction accuracy. The example leaves
the default Program scheduler and all architecture profiles unchanged.

## Inputs and responsibilities

| Input | Source |
| --- | --- |
| Operator, batch `B`, vocabulary `V`, dtype | Call metadata |
| Threads, CTAs per row, cluster size, radix passes, bins, streamed elements | The selected kernel or its compiled form |
| SM count and residency | Target architecture and a matching driver occupancy limit, or a documented assumption |
| Uniform `k` and `p`, or a labeled input scenario | Call metadata or a calibration fixture |
| Active rounds, padded element visits, weighted updates, hottest bucket counts | Source-level analysis of a case or a representative input, with their provenance |
| Private load/store instruction widths along each branch | Compiled control flow for the selected kernel and dtype |

For TopK and TopKTopP, `k >= V` selects the branch that skips integer
threshold search. Fusion still runs the weighted search on the input row.
A caller without `k` can evaluate separately labeled conditional scenarios.
The shape-only results in this example assume Normal logits with `k=50`
and `p=0.9` wherever those parameters apply.

`Workload.geometry()` computes the physical CTA count, wave capacity and
tail units using the supplied residency. This is a capacity approximation.
For clusters, geometry counts clusters as work units. The example
`io_program()` accepts ordinary CTA launches. A cluster adapter needs to
bind rank-level traffic and coordination before pricing the full kernel.

## Formula changes

The archived estimates use the following decomposition:

```text
T_predicted = T_analytical + T_calibrated_residual
```

`T_analytical` is the saved native TileSight baseline for the matching
Program, with its existing load/store and synchronization costs. The native
I/O example uses the main branch `Program`, `Launch` and `analyze()`
interfaces. The residual is defined **per launch** and already includes
wave factors where applicable. The replay adds it once.

Define `d` as storage bytes per element, `q` as CTAs per row, `W` as
logical waves, `r` as configured TopP passes, `M` as histogram bins, and
`S` as the number of streamed elements in one row. The formulas correspond
to the functions in [phase_model.py](phase_model.py).

### TopK

For the single-row, single-CTA S5000 profile, replace the slot-scaled
search residual with two terms:

```text
base_extra = a0 + a1 * (2 * V * d / 262144) + private_rate[dtype] * P_base
search_extra = c0 * active_radix_rounds
             + c1 * padded_element_visits / 100000
             + c2 * sum_peak_bucket_updates / 1000
             + c3 * P_search / 1024
```

`P_base` and `P_search` sum private load/store instruction widths in
bytes per lane over the bypass and search-exclusive machine-code sites.
These are static proxies. Predicated lane masks, executed loop
multiplicity, and overlapping wait time can change the actual cost.

The base fit first uses spill-free shapes. The remaining bypass latency
is fitted against `P_base` for each dtype. The search fit uses the paired
median difference between search and bypass timings, less the analytical
synchronization increment. The skip-search path contributes only
`base_extra`. The normal-search path adds both terms.

| S5000 single-CTA parameter | Value in model units |
| --- | ---: |
| `a0`, fixed base residual | 6.869995 µs |
| `a1`, per 262,144 logical data bytes | 2.018667 µs |
| `private_rate`, FP16 / BF16 / FP32, per static byte per lane | 0.290859 / 0.286752 / 0.059467 µs |
| `c0, c1, c2, c3`, for the normalized search features above | 10.464347 / 12.014422 / 0.697678 / 39.101326 µs |

These fitted service terms apply to the documented kernel path. The
private-site coefficient describes this proxy's relationship to timing,
with units distinct from physical memory bandwidth.

### TopP

The prior traffic trend priced one read and one write. The phase model
also accounts for streamed elements read again during radix passes and
write-back, and for split-row scratch exchange. Its average **logical**
bytes per CTA are:

```text
read  = (V*d + 4)/q + S*d*(r+1)/q
write = V*d/q
if q > 1:
    read  += 4*q*(1 + M*r)
    write += 4*(1 + M*r)
```

The residual fits the normalized vector
`[1, W*r, W*weighted_updates/(q*100000), grid_barriers, r*q if q > 1 else 0]`.
The FP32 S5000 coefficients in that order are
`[0, 13.305929, 108.385645, 3.882100, 0]` in microseconds. Weighted
updates include the value-dependent work of forming and accumulating
probability weights. The fit does not identify independent exp and
atomic throughput from these whole-kernel measurements.

### Fused TopKTopP

The public tensors contribute one logits read and one mask write per row,
plus the scalar parameter traffic. Treat the regular and integer-bypass
branches independently:

- **Regular FP32 path.** Compute the residual as `W * interpolate(V, per_wave_rates)`
  for the default input scenario. The S5000 width anchors at 32,768, 65,536
  and 128,256 are 86.46872, 172.13260 and 449.21644 µs per modeled wave.
  For each dtype/width group this fits the measured latency remaining
  after the analytical part. The example bounds interpolation by its
  calibrated widths.
- **FP32 `k >= V`.** The integer search disappears and the weighted search
  can process the full row. The residual uses
  `[W*V*weighted_rounds/128256, W*weighted_updates/32768, W*weighted_hot/32768]`
  and S5000 coefficients `[15.264000, 0, 3494.349798]` in microseconds.
  Hottest-bucket counts are a contention proxy from CPU source replay.

The present stage split leaves some costs aggregated. Calibration uses
separate GPU timing arms for the branches, verifies the resulting masks,
and evaluates held-out widths after freezing predictions. One FP32
weighted-only case at `[72, 98304]` failed mask validation and is listed
as excluded from latency error.

## CPU reproduction and parameter updates

From the repository root, with TileSight installed:

```bash
python -m examples.sampling.run replay
python -m examples.sampling.run fit-topp --output topp-refit.json
python -m examples.sampling.run replay --profile topp-refit.json
python -m examples.sampling.run h200-io
python -m unittest discover -s tests -p test_sampling_phase_model.py
```

[s5000_profile.json](s5000_profile.json) contains the versioned diagnostic
rates. [s5000_topp_training.json](s5000_topp_training.json) contains 15 compact
FP32 TopP calibration observations. The refit minimizes weighted squared
error on `measured_us - analytical_us` with nonnegative coefficients and
row weights `1/max(measured_us, 50)`. It writes a new profile without
overwriting the original. [s5000_validation.json](s5000_validation.json)
keeps the held-out observations separate. The archived analytical S5000
baseline is included for reproducibility since the upstream checkout does
not ship the external S5000 architecture description. The evidence uses
kernel revision `eefa3d4` and TileLang-MUSA `0.1.12+musa.5`.

| Held-out S5000 cohort | Previous MAPE | Calibrated MAPE | Within 20% |
| --- | ---: | ---: | ---: |
| TopK, FP16 / BF16 / FP32, single CTA | 48.16% | 11.07% | 6/6 |
| TopP FP32, default scenario | 7.24% | 3.62% | 3/3 |
| Fused FP32, regular branch | 40.90% | 2.78% | 3/3 |
| Fused FP32, integer-search bypass | 8.80% | 3.75% | 2/2 |

The FP32 reference transfers previously fitted 16-bit costs to the FP32
work description. The small held-out sets cover specific kernel paths,
widths and inputs; they do not establish a general error bound.

## NVIDIA integration

The H200 command uses the configuration of the pinned official
`v010-toppmaskfwdkernel-large` case, which has four CTAs per row and four
passes. It exposes logical I/O and geometry with an explicit residency
assumption. To calibrate NVIDIA, resolve the actual CUDA launch and
compiler resources, associate NCU observations with the same binary and
launch, and refit the stage coefficients from NVIDIA timings. Keep
cross-CTA and cluster costs visible. In the pinned FP16 fused fixture,
H200 uses four 256-thread CTAs per row, while the S5000 route uses one
1024-thread CTA per row. A shared stage description can represent both
configurations; their rates and cross-CTA communication require separate
evidence. The included S5000 profile is architecture-scoped and the
H200 command does not load it.

See the [pinned H200 cases](https://github.com/tile-ai/TileSight/blob/36ac86d0d16ea4e964d2fce249499e543e5f6843/tools/tileops_cases/suites/tileops-v0.1.0/cases.yaml)
and [runtime measurement contract](https://github.com/tile-ai/TileSight/blob/36ac86d0d16ea4e964d2fce249499e543e5f6843/docs/runtime-measurement.md#match-the-measurement-to-the-model).

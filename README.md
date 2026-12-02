# TileSight for TileLang

Estimate how long a TileLang kernel runs on a GPU, and why, without running it.
The kernel is lowered once by TileLang's own pipeline; the program after
`PipelinePlanning` — tile operations, compiler roles and pipeline plans — is translated into
TileSight's public modeling API (`tilesight.modeling.program`) and analyzed
there. An optional Nsight Compute (NCU) capture feeds measured clocks and
traffic back into the same model.

The analysis unit is one kernel with fixed shapes and configuration.

## How it works

| Step | Module | Output |
|---|---|---|
| Resolve the kernel (file, factory, `get_tir` specialization, pass configs) | `entry.py` | one `PrimFunc` |
| Lower once with `tilelang.lower(..., enable_device_compile=False)`; keep the module after `PipelinePlanning` and the device launch facts | `capture.py` | planned IR, threads, dynamic shared memory, instruction families |
| Interpret the structural tree under shared contexts, then normalize a neutral tile program | `translate.py`, `semantics/analyze.py`, `semantics/program.py` | tensors, accesses, work, loops, roles and source effects |
| Emit TileSight `KernelBuilder` calls and proved finite protocol constraints | `emit.py`, `semantics/protocols.py` | one reusable TileSight `Program`, source map and proof records |
| Resident CTAs per SM: the largest number for which TileSight's own storage checks pass (declared shared memory; register fragments in its liveness analysis) | `residency.py` | resident CTAs and what bounds them |
| Analyze with the pinned TileSight; compose resident CTAs | `backend.py` | kernel time, per-op costs, loop initiation intervals, traffic |
| Diagnoses, JSON/HTML/CSV/Perfetto reports | `diagnose.py`, `report.py` | report bundle |
| NCU capture, joint analysis | `ncu.py`, `driver.py`, `joint.py` | observation, re-analysis with measured facts |

The translator reads compiled structure, never kernel names: producer and
consumer roles from thread-index branches, ring buffers from stage indexing,
named barriers between roles, element-wise statements over their lanes
(`T.Parallel`, vectorized and per-thread loops, `threadIdx.x`), accumulations,
predicates, CTA-dependent trip counts (causal and variable-length loops) and
the declared contents of small inputs that steer control flow.

**Missing semantics are not silently defaulted.** When a required fact is missing or a construct is outside what
the translator can express faithfully, the result is a refusal with a code and
the missing fact (`status: "refused"`), never a number. A kernel whose lowering
fails is refused: it does not compile, so it does not run. Approximations that
are made (for example, a uniform boundary-cost template, kernel-wide copy-family
evidence, or overlapping declarations of one tensor) are explicitly reported.

## Install

Requires Python 3.10+, TileLang (with TVM), and a clean git
checkout of [TileSight](https://github.com/tile-ai/TileSight) at revision
`75428c41b7a1127497151a3db4316a1223d342cf`. Analysis needs neither a GPU nor a
CUDA compiler: TileLang lowers the kernel and TileSight models the rest,
including how many CTAs share an SM.

The validated environment is TileLang 0.1.12. Capture also accepts 0.1.14,
but the finite compiler-protocol proofs added in this refactor are pinned to
0.1.12: affected inputs in other versions are refused, not interpreted using
another version's rules. `PipelinePlanning` can retain a software-pipeline
plan rather than a fully expanded issue sequence; supported plans are checked
explicitly before supplemental dependencies are emitted.

```bash
python -m pip install -e .
export TILESIGHT_SOURCE_ROOT=/path/to/TileSight
```

## Use

```bash
tilesight-tilelang-source examples/kernels/sum.py:build_kernel --target sm_90a \
  --factory-args '{"M": 8192, "N": 8192, "block_m": 2, "threads": 128, "dtype": "float16"}' \
  --output sum.json --report-dir sum-report
```

Exit status 0 means complete, 3 refused (the JSON names the reason), 2 failed.
Options: `--specialization` (keyword arguments of `get_tir`), `--pass-configs`
(default: the kernel's own), `--bindings` (values of shape symbols, integer
scalar parameters, or declared input contents), `--prim-func`, `--arch` and
`--arch-profile` (TileSight architecture, default `H200_SXM` /
`set_to_microbench`), `--observation` (joint analysis).

```python
from tilesight_for_tilelang import profile_source_file, dumps

profile = profile_source_file("examples/kernels/gemm.py", "build_kernel",
                              factory_args={"m": 8192, "n": 8192, "k": 8192}, target_arch="sm_90a")
print(profile.status, profile.estimate.kernel_body_s if profile.estimate else profile.refusal)
```

## Examples

`examples/cases.json` defines five fixed kernels; `examples/run.py` runs them.
Set `TILESIGHT_EVENT_SOURCE_ROOT` using the
[event backend setup](integrations/tilesight/README.md). These commands explicitly
select the current S1-S7 frontend; NVCC inference is enabled by default.
See the [example guide](examples/README.md) for modes and report locations.

```bash
python examples/run.py all --mode model --model-route frontend \
  --schedule-backend event_timeline --s4-timeout-seconds 300 --output-dir reports/model
python examples/run.py all --mode all --model-route frontend \
  --schedule-backend event_timeline --s4-timeout-seconds 300 \
  --device-uuid GPU-... --ncu /path/to/ncu --ncu-chip gh100 --timeout 300 \
  --output-dir reports/examples
python examples/run.py gemm --mode joint --model-route frontend \
  --schedule-backend event_timeline --s4-timeout-seconds 300 \
  --observation reports/examples/gemm/capture/ncu/observation.json --output-dir reports/gemm-joint
```

| Example | What it shows |
|---|---|
| `gemm` | hand-written warp-specialized GEMM (TMA producer, WGMMA consumer), 8192³ FP16 |
| `gemm_pipelined` | the same GEMM written with `T.Pipelined`/`T.copy`/`T.gemm`; the compiler adds the producer warpgroup and TMA |
| `gqa` | warp-specialized grouped-query attention, two consumers synchronized by named barriers |
| `gelu` | element-wise BF16, DRAM bound |
| `sum` | row reduction, several resident CTAs per SM |

Current validation (2026-12-02), source commit `3c73ab7`: S1-S7 frontend,
`event_timeline`, default NVCC inference enabled, H200 model profile
`H200_SXM` / `set_to_microbench`. Measured on one NVIDIA H200 (132 SMs), driver
610.57.04, CUDA 13.3, TileLang 0.1.12 and NCU 2026.2.1. Capture used five warmups,
application replay, no clock/cache control, and the fixed example inputs.

| Example | Pure model, us | NCU, us | Joint prediction, us | Joint error |
| --- | ---: | ---: | ---: | ---: |
| `gemm` | 1435.36 | 2406.37 | 2143.02 | -10.9% |
| `gemm_pipelined` | 1529.64 | 2113.34 | 2306.88 | +9.2% |
| `gqa` | 673.74 | 727.97 | 553.96 | -23.9% |
| `gelu` | 82.66 | 84.74 | 93.98 | +10.9% |
| `sum` | 41.53 | 43.81 | 44.78 | +2.2% |

All five produced complete model and matched joint results; each NCU capture
used one replay pass. Joint prediction retains the model's detached table and
adopts measured clock, traffic and occupancy-limit facts. Measured duration is
comparison-only. All five joint errors are within 30% in this run; this is not
a universal error bound. GELU and Sum retain their original example sizes and
measure below 100 us, so they are demonstrations rather than large-workload
calibration evidence.

Earlier results and their different environment remain in
[historical validation](docs/validation.md#historical-examples-against-ncu).
Do not interpret differences between those runs as isolated model improvements.

## Staged runtime and joint analysis

The multi-pass route now has a separate closed-Program joint entry. It does not
call the legacy parser or residency estimator. Runtime collection requires access
to NVIDIA GPU performance counters. Synthetic counter tests validate wiring,
not prediction accuracy. The current frontend example measurements are reported
above; the commands in this section select the older `staged` route.

```bash
python examples/run.py sum --model-route staged --mode all --device-uuid GPU-... --ncu /path/to/ncu --output-dir reports/staged-sum
python examples/run.py sum --model-route staged --mode joint --observation /path/to/observation.json --output-dir reports/staged-joint
```

Set `TILESIGHT_SOURCE_ROOT` to the pinned clean backend checkout. The Python API
exports `profile_staged_request` and `joint_staged`. The source CLI also accepts
`--model-route staged --observation ...` for an existing observation.

Staged association checks compiled source, physical XYZ dimensions, device,
target, pass configs and supplied-input digest. Its driver applies declared
flat/fill bindings, uses zeros otherwise, and restores input values after warmup.
Old observations without input provenance are retained as unassociated rather
than silently adopted. Unsupported runtime input layouts are explicit failures.

Joint re-analysis retains the identical Program, overlays SM clock, supported
traffic totals and the NCU occupancy-limit-based residency assumption through
public Context, and records each accepted/rejected step. Unknown spill counters
do not prove zero spills. Measured duration is comparison-only. JSON/HTML and
`joint-comparison.csv` keep baseline, measured and joint results separate; the
mode's exit status rejects unassociated or failed joint analysis. See the
[runtime measurement guide](docs/runtime-measurement.md).

## Frontend residency

The S1-S7 route estimates resident CTAs per SM from declared shared allocations,
register fragments/private arrays and physical thread limits. These are launch
resource facts, independent of S5 workload and S6 scheduling replicas. The
register total is a declaration proxy, not a compiler register count. Unknown
required facts or unsupported cluster accounting retain residency 1 and report
the reason. The first target profile covers SM90.

`profile_frontend_request(..., residency=None)` selects this automatic model;
a positive integer overrides it. CLI/example runners expose the same option
as `--model-route frontend --residency N`. Native and event-timeline backends
consume the same decision. Joint analysis retains the modeled value until a
complete NCU occupancy ceiling is available. Reports keep the baseline decision
and measured overrides separate.

For sequential model/NCU/joint scans of the fixed catalogs, see the
[three-path scan instructions](tools/tileops_cases/README.md#three-path-gpu-scan).

## Legacy joint analysis

`examples/run.py --mode capture` (or `ncu.capture` with a request) runs the
kernel once under NCU through `python -m tilesight_for_tilelang.driver`, which
compiles the same request with TileLang and records the SHA-256 of the compiled
CUDA source. The joint analysis adopts measured facts only when the observation
is this kernel (symbol, grid, block, dynamic shared memory, SM count, compiled
source), one step at a time so each step's effect is reported: the SM clock,
then L2/DRAM traffic (each access keeps its share of the model's traffic, scaled
to the measured totals), then NCU's resident-CTA limit when it differs and fits
TileSight's declared storage. The measured kernel time is compared, never
fitted.

## Reports

The latest [staged full-corpus checkpoint](docs/release-readiness-scan.md)
records 231 latency outputs from 268 selected cases, five explicit deferrals,
and the remaining build/capture, frontend and backend gaps.

Deferred backend capabilities and cost assumptions are collected in
[TileSight backend open questions](docs/tilesight-backend-open-questions.md).
Deferred frontend validation is tracked in
[Frontend open questions](docs/frontend-open-questions.md).

`--report-dir` writes `report.json` (the source of truth), `report.html`,
`tables/*.csv` and `trace.perfetto.json` (TileSight's timeline of one CTA per
SM; open in [Perfetto](https://ui.perfetto.dev)). Diagnoses:
`pipeline_bottleneck` (what sets each loop's initiation interval, resource
utilization), `compute_io_overlap`, `transfer_anomaly`, `cache_utilization`
(DRAM re-reads per tensor), `load_imbalance` (work groups, tail wave),
`latency_exposure` (few resident warps: latency TileSight does not price), and
`model_deviation` (with a measurement). Thresholds are in `diagnose.POLICY`.

## TileOps cases

[tools/tileops_cases](tools/tileops_cases/README.md) contains the **206-case
TileOps v0.1.0 catalog** and the older 273-case baseline. The new catalog fixes
kernel implementations, input values and tile configurations centrally in
`tools/tileops_cases/suites/tileops-v0.1.0/cases.yaml`; it does not run Op dispatch
or autotuning.

From the repository root, after installation and
[event backend setup](integrations/tilesight/README.md), run the new catalog
through the S1-S7 frontend:

```bash
# Model only; no GPU execution or NCU required.
python -m tools.frontend_s3_scan --suites tileops-v0.1.0 --stop-after S7 \
  --schedule-backend event_timeline --s4-timeout-seconds 300 \
  --timeout 7200 --jobs 2 --summary-artifacts --output reports/v010-model

# Model + NCU measurement + joint prediction; requires GPU counter access.
python -m tools.tileops_cases.runtime_scan --suites tileops-v0.1.0 \
  --device-uuid GPU-... --ncu /path/to/ncu --ncu-chip gh100 \
  --schedule-backend event_timeline --s4-timeout-seconds 300 \
  --timeout 7200 --output reports/v010-three-path
```

These commands use `TILESIGHT_EVENT_SOURCE_ROOT` and the H200 model profile.
NVCC cost inference is enabled by default; add `--no-infer-nvcc` for an off/on
comparison. The S4 deadline is 300 seconds; the separate 7200-second per-case
limit allows the larger persistent cases to finish. Use a new output directory
for each run. Both runners update `results.json`; the three-path runner also
writes `summary.json` and per-case model, NCU and joint artifacts.
Add `--case CASE_ID` for a directed run. See the
[scan guide](tools/tileops_cases/README.md#three-path-gpu-scan) for retry and resume.

## Layout and tests

`src/tilesight_for_tilelang/` is the package, `examples/` the five examples,
`tools/tileops_cases/` the TileOps suite, `docs/` the design and validation
notes, `tests/` the tests:

```bash
TILESIGHT_SOURCE_ROOT=/path/to/TileSight python -m pytest tests
```

Tests that need TileLang or TileSight skip without them.

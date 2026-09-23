# NCU runtime and joint analysis

The independent `tilesight-tilelang-runtime` package collects or imports NCU
observations, exports runtime reports, and optionally feeds eligible facts into
a selected model path. It does not interpret kernel-wide counters as measured
per-phase timelines.

## Installation

From the repository root:

```bash
python -m pip install .
python -m pip install ./runtime
```

Runtime requires the matching root package (`0.4.0`). Standalone import/report
uses pure contracts and does not require TileLang, TileSight, or a GPU. Source
preparation and joint analysis additionally need the pinned model environment
in the [project README](../README.md). Collection needs NCU, a compatible NVIDIA
GPU, compilation dependencies, and performance-counter permission.

For ready-to-run collection drivers, use [the four examples](../examples/README.md).

## Standalone collection and reporting

An NCU request describes an exact target and an executable driver:

```json
{
  "schema_version": "tilesight-ncu-request/v2",
  "target": {"symbol": "main_kernel", "name_base": "function", "launch_skip": 0},
  "device": {"uuid": "GPU-REPLACE-ME"},
  "capture": {
    "cache_control": "none", "clock_control": "none",
    "replay_mode": "application", "warmup": 5, "profile_from_start": "off"
  },
  "command": ["/absolute/python", "/absolute/driver.py"]
}
```

```bash
tilesight-tilelang-runtime capture --request request.json --output capture-001 --ncu /path/to/ncu
tilesight-tilelang-runtime report --observation capture-001/observation.json --output runtime-report
tilesight-tilelang-runtime import --csv existing.csv --request request.json --output observation.json
```

The driver performs declared warmups and brackets the target with CUDA profiler
start/stop calls when `profile_from_start=off`. Application replay requires
deterministic execution. The tool records versions, commands, raw `.ncu-rep`,
CSV, and conditions. It does not lock clocks, change permissions, or run sudo.

Existing NCU reports can be exported using the official command:

```bash
ncu --import capture.ncu-rep --page raw --csv --print-units base --kernel-name-base function
```

Preserve its original provenance when importing CSV. Missing/unsupported metrics
are not zero; invalid units, conflicting rows, or target mismatch remain errors.
Old observations without adequate identity can still support independent reports.

## Prepare and recompute a selected model

An entry JSON uses source-profile keyword arguments, including the IR path:

```json
{
  "file": "/absolute/repo/examples/kernels/gelu.py",
  "function": "build_kernel",
  "factory_args": {"N_total": 67108864, "threads": 128, "num_per_thread": 16, "dtype": "bfloat16"},
  "target": {"kind": "cuda", "arch": "sm_90a"},
  "analysis_path": "high-ir",
  "tilesight_source_root": "/path/to/TileSight"
}
```

```bash
tilesight-tilelang-runtime prepare --entry entry.json --output manifest.json
tilesight-tilelang-runtime capture --request request.json --manifest manifest.json --output capture-002 --ncu /path/to/ncu
tilesight-tilelang-runtime joint --entry entry.json --observation capture-002/observation.json --output joint.json
tilesight-tilelang-runtime report --observation capture-002/observation.json --joint joint.json --output joint-report
```

Use `middle-ir` for a separately prepared middle-path run. The high path keeps
its own workload and dependency graph; shared runtime infrastructure does not
substitute middle semantics. Preparation alone does not validate a measured
kernel. The collection driver must provide a compatible receipt based on its
actual compiled target, inputs, configuration, and device.

The example and TileOps drivers implement the receipt protocol. A custom driver
must use the same contract; copying requested hashes is not sufficient. Compatible
existing observations can be recomputed with `joint` without recollection.
Incompatible records must not be rewritten to force feedback eligibility.

## Feedback and reports

Eligible execution conditions and memory demand can refine the selected model.
Where aggregate demand is allocated to phases, the baseline-demand weighting
and scope remain visible. Total measured duration is only a comparison value,
not an input used to fit phase timings. Unattributed spill and unsupported
observations remain report-only. See [feedback design](../docs/design/runtime-feedback.md).

The report contains raw observation, diagnoses, model baseline, adopted/rejected
feedback, and joint result. HTML provides the issue overview; JSON/CSV preserve
details. `runtime.trace.json` contains runtime metrics and diagnoses, not a
measured per-phase execution trace. Joint output additionally contains the
recomputed model's schedule under `joint-model/`. The example collection driver
also writes a separate sibling `model-report/` for the baseline; the standalone
`report` command does not create that extra directory.
Tool: [Perfetto](https://ui.perfetto.dev).

A renderer can generate a report without any eligible feedback. Do not call
such output a successful joint correction; check the adoption status. New-path
acceptance is tracked in [current validation](../docs/validation/current.md).

# TileSight for TileLang

A tile-level performance profiler for TileLang kernels. It extracts operations,
workload quantities, dependencies, and execution conditions from TIR, then uses
the official TileSight cost, cache, and pipeline analysis. Optional NVIDIA
Nsight Compute (NCU) observations provide an independent runtime report and
inputs for joint model analysis.

The analysis unit is a **specific kernel with fixed inputs and configuration**,
not an entire operator invocation. The test suite contains real implementations
from the TileOps high-performance operator library. Supported operator coverage
is backed by identified kernel and case records; it does not imply support for
every implementation or configuration of an operator.

## Four representative examples

| Example | Demonstrates |
|---|---|
| Warp-specialized GEMM | Matrix multiplication, asynchronous transfers, and producer/consumer scheduling |
| Warp-specialized GQA | Attention, multiple execution roles, and loop-carried dependencies |
| GELU | Elementwise arithmetic, expression reuse, and memory demand |
| Sum | Reduction, memory demand, and finite execution |

Use [the example guide](examples/README.md) for fixed parameters, both IR paths,
NCU collection, joint analysis, and output locations. Other real TileOps cases
are centrally defined in [tools/tileops_cases](tools/tileops_cases/README.md).
See [the validation overview](docs/validation/current.md) for evidence scope and
release-verification status.

## Verified TileOps cases

TileOps is a high-performance GPU operator library built with TileLang, with
optimized kernels spanning matrix multiplication, attention, elementwise
operations, reductions, and more. Its broad operator coverage provides a
practical foundation for evaluating the profiler on real workloads.

The recorded high-IR model baseline includes **236 successful fixed-configuration
cases across 164 operators** from the TileOps high-performance operator library.
See the [operator summary](tools/tileops_cases/verified-operators.csv),
[case details](tools/tileops_cases/verified-model-cases.csv), and
[run instructions](tools/tileops_cases/README.md). These records establish model
latency output for the listed cases, not NCU/joint validation or accuracy guarantees.

## Install

The repository publishes two Python packages, currently version `0.4.0`:

```bash
python -m pip install .
python -m pip install ./runtime
```

The runtime package requires the matching root-package version. For development,
use `pip install -e .` and `pip install -e ./runtime`. Python >=3.10 is declared;
the reference analysis environment is Linux with TileLang `0.1.12` and a clean
official TileSight checkout at
`7dd2179f0e8f89039cd1296b184750cde759fa5d`. Install TileLang/TVM and TileSight
separately; this package does not install them automatically.

| Task | Additional environment |
|---|---|
| Render existing JSON reports | No GPU, TileLang, or TileSight required |
| Model analysis | TileLang/TVM and the pinned TileSight source tree |
| NCU collection | NVIDIA GPU, NCU, kernel compilation dependencies, and performance-counter permissions |
| Joint recomputation | Model and runtime packages, plus compatible observation evidence |

Model analysis does not generate CUDA/PTX or invoke nvcc. Middle-IR analysis
does execute target-dependent compiler passes. Importing TileLang/TVM may still
require CUDA libraries. Kernel builders are executable Python, not sandboxed
input: analyze trusted sources only.

## Choose an IR path

| Selection | Model input |
|---|---|
| `middle-ir` | Scheduled intermediate TIR before `LowerTileOp`, supplemented by reliably associated device-IR execution fields |
| `high-ir` | High-level TIR from the kernel builder, interpreting source computation intent |
| `auto` | Middle first; high only for registered fallback conditions |

The two explicit paths are independent choices. Both use the same official
TileSight backend and report components. Joint analysis retains the selected
path's workload, dependencies, and structure; it does not substitute middle-IR
semantics into a high-IR result. Use explicit selections for reproducible
comparison and acceptance rather than relying on fallback. The example runner
allows `auto` in model mode only; runtime/joint/all require an explicit IR path.

Run from the repository root, using a new output directory each time:

```bash
python examples/run.py all --mode model --analysis-path middle-ir --tilesight-source-root /path/to/TileSight --output-dir reports/middle-model
python examples/run.py all --mode model --analysis-path high-ir --tilesight-source-root /path/to/TileSight --output-dir reports/high-model
```

The [validation overview](docs/validation/current.md) distinguishes verified
model results from runtime/joint acceptance; command availability alone is not
a claim that every workflow has passed release verification.

## Analyze your own kernel

```bash
tilesight-tilelang-source examples/kernels/gemm.py:build_kernel \
  --target sm_90a --analysis-path middle-ir \
  --factory-args @examples/configs/gemm-h200-8192-shape.json \
  --specialization @examples/configs/gemm-h200-8192-schedule.json \
  --tilesight-source-root /path/to/TileSight \
  --output gemm-profile.json --report-dir gemm-report
```

Use one line in PowerShell; the line continuation above is Bash syntax.
The equivalent Python entry point is:

```python
from tilesight_for_tilelang.model.api import profile_source_file
from tilesight_for_tilelang.report import render_report_bundle

result = profile_source_file(
    "my_kernel.py", function="build_kernel",
    factory_args={"M": 8192, "N": 8192, "K": 8192},
    target={"kind": "cuda", "arch": "sm_90a"},
    analysis_path="middle-ir",
    tilesight_source_root="/path/to/TileSight",
)
print(result.status)
render_report_bundle(result.payload(), "my-report")
```

Builder parameters must match your function. Existing PrimFunc objects can use
`profile_source_primfunc`. When workload determination requires concrete input
values, provide `input_values` / `--input-values`; missing facts are reported
instead of being inferred from variable names.

### Source CLI options

| Options | Meaning |
|---|---|
| `--factory-args`, `--specialization`, `--input-values` | JSON object or `@FILE` input |
| `--prim-func`, `--kernel-id` | Explicit function selection and report identity |
| `--target`, `--target-host` | Device target and optional host target |
| `--pass-configs`, `--compile-flag` | Explicit compiler settings; repeat the latter for multiple flags |
| `--analysis-path` | `middle-ir`, `high-ir`, or `auto` |
| `--tilesight-source-root` | Clean pinned TileSight checkout; alternatively set `TILESIGHT_SOURCE_ROOT` |
| `--output` | Profile JSON destination |
| `--report-dir` | HTML, JSON, CSV, and Perfetto report bundle |
| `--report-html`, `--report-tables` | Individual HTML or table export |
| `--diagnostic-thresholds` | JSON object or `@FILE` with diagnostic screening thresholds |
| `--overwrite-report` | Explicit permission to replace report output |

Run `tilesight-tilelang-source --help` for the installed version. Inspect the
structured status and diagnostics; an exported report is not itself proof of a
complete model prediction.

## Runtime and joint analysis

The four examples provide collection drivers and fixed compilation settings:

```bash
python examples/run.py gemm --mode all --analysis-path middle-ir --tilesight-source-root /path/to/TileSight --device-uuid GPU-REPLACE-ME --ncu /path/to/ncu --output-dir reports/gemm-middle-all
```

Choose `high-ir` in a separate run for the high-level model and its joint result.
Collection and observation formats are shared. Source, inputs, compilation
settings, and device identity must match before observations can be adopted.
Old observations may support standalone reporting without being eligible for
joint recomputation. Do not rewrite their identity records to make them
eligible. See [runtime usage](runtime/README.md).

## Reports

Model bundles contain `report.html` for diagnostics, `model.json` for the
original result, `analysis.json` for structured diagnoses, `tables/` for CSV,
and Perfetto files for available schedules. Tool:
[Perfetto](https://ui.perfetto.dev).

The six diagnostic groups cover pipeline resource pressure, memory-transaction
amplification, cache reuse, compute/transfer overlap, launch load distribution,
and prediction/measurement differences. HTML and Perfetto share diagnosis
records. Triggered rules are prominent; unavailable evidence is not presented
as a measured problem.

Model and joint timelines are predictions, not measured per-phase GPU timelines.
When no analyzable periodic pipeline exists, the report says so and retains
phase costs and diagnostics instead of inventing a schedule. See
[report semantics](docs/design/reporting.md).

## Project organization

| Directory | Responsibility |
|---|---|
| `src/tilesight_for_tilelang/contracts/` | Shared schemas, identities, serialization, and structural validation |
| `src/tilesight_for_tilelang/model/` | IR extraction, semantics, workload/dependencies, and TileSight integration |
| `src/tilesight_for_tilelang/report/` | JSON/CSV/HTML/Perfetto presentation |
| `runtime/` | NCU collection, independent reports, and joint analysis |
| `examples/` | Four end-to-end user examples |
| `tools/tileops_cases/` | Frozen TileOps source, centralized cases, and validation runners |
| `tests/` | Contracts and regression monitoring |
| `docs/` | Current designs, manifest explanations, and necessary validation summaries |

Read [architecture](docs/design/architecture.md),
[development instructions](CONTRIBUTING.md), or [documentation index](docs/README.md).
Extended background is maintained in the
[public technical documentation repository](https://github.com/superAngGao/tilelang4tilesight-doc).

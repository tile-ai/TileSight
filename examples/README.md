# Four end-to-end examples

These examples demonstrate the profiler on four representative kernels. The
sources are self-contained; installing TileOps is not required. Install the
root package and, for runtime/joint modes, the runtime package. Model execution
requires TileLang/TVM and the pinned TileSight checkout described in the
[project README](../README.md).

| Name | Source | Fixed case |
|---|---|---|
| `gemm` | [Warp-specialized GEMM](kernels/gemm.py) | FP16, M=N=K=8192, A[M,K], B[N,K], tile 128x128x64, 3 stages, 256 threads |
| `gqa` | [GQADenseWsKernel](kernels/gqa.py) | FP16, B=1, S=8192, 16 Q heads, 4 KV heads, D=64, noncausal, softcap=0, 384 threads |
| `gelu` | [GELU](kernels/gelu.py) | 67,108,864 BF16 elements, 128 threads, 16 elements/thread, TileOps erf polynomial |
| `sum` | [Sum](kernels/sum.py) | 8192x8192 FP16 row reduction, block_m=2, 128 threads |

GEMM and GQA use explicit warp specialization. The profiler obtains operations
and dependencies from their TIR rather than a handwritten example DAG.
Shape/configuration files are in `configs/`; compilation and collection
settings are centralized in `runtime_config.json`.

## Inspect single-operation workload

The staged entry can stop after structure and local workload extraction:

```sh
python examples/run.py gemm --mode model --stop-after workload --output-dir reports/workload
```

Replace `gemm` with `gqa`, `gelu` or `sum`. This requires the pinned TileLang
environment but does not load TileSight or run a GPU kernel. JSON, Markdown and
HTML preserve the structural context and single-invocation quantities. They
separate local workload findings from inherited context limitations. Loop totals,
dependency analysis and latency are not requested; no Perfetto timeline is made.

## Model: run both paths separately

From the repository root, use a new output directory for every run:

```bash
python examples/run.py all --mode model --analysis-path middle-ir --tilesight-source-root /path/to/TileSight --output-dir reports/middle-model
python examples/run.py all --mode model --analysis-path high-ir --tilesight-source-root /path/to/TileSight --output-dir reports/high-model
```

Replace `all` with `gemm`, `gqa`, `gelu`, or `sum` for one example. Model runs do
not query or occupy a GPU. `middle-ir` interprets scheduled intermediate TIR;
`high-ir` interprets builder-produced high-level TIR. Explicit selection does not
silently fall back to the other path. `auto` is available for model mode, but
is not a substitute for explicit-path verification. Runtime, joint, and all
modes require an explicit `middle-ir` or `high-ir` selection and reject `auto`.

The Python-oriented runner accepts the same path choice:

```bash
python examples/python_api.py --help
```

## NCU and joint analysis

Collection requires an available NVIDIA H200, NCU, compilation dependencies,
and performance-counter permission. Provide the actual device UUID:

```bash
python examples/run.py gemm --mode all --analysis-path middle-ir --tilesight-source-root /path/to/TileSight --device-uuid GPU-REPLACE-ME --ncu /path/to/ncu --output-dir reports/gemm-middle-all
python examples/run.py gemm --mode all --analysis-path high-ir --tilesight-source-root /path/to/TileSight --device-uuid GPU-REPLACE-ME --ncu /path/to/ncu --output-dir reports/gemm-high-all
```

Use `all` in place of `gemm` to process the four examples sequentially. The modes
are:

| Mode | Work performed |
|---|---|
| `model` | Selected IR model and report bundle |
| `runtime` | Source identity preparation, NCU collection, standalone runtime report |
| `joint` | Collection and selected-path model recomputation with eligible feedback |
| `all` | Separately retained model, runtime, and joint reports |

Collection and report infrastructure are shared, but joint analysis never
replaces the selected path's semantics with those of the other path.
Availability of these commands is separate from their verified release status;
see [current results](../docs/validation/current.md).

Optional `--expected-sm-clock 1500 --expected-mem-clock 3201` checks expected
frequencies. The tool does not lock clocks, change permissions, or run sudo.
Without these flags, observed conditions are recorded without claiming locked
clocks. The default capture uses application replay, five warmups, and no NCU
cache or clock control. `--timeout` bounds the run.

For one case, an existing compatible observation can be reused without a GPU:

```bash
python examples/run.py gemm --mode joint --analysis-path high-ir --observation /path/to/observation.json --tilesight-source-root /path/to/TileSight --output-dir reports/gemm-high-replay
```

Observation reuse supports `runtime`, `joint`, and `all`, but not the `all` case
selector. Do not supply device UUID or expected-clock overrides for replay;
original collection conditions remain unchanged. Identity must match the
selected case and path; an observation from the other IR path cannot simply be
relabeled for reuse.

## Outputs

Start with the output root's `index.html`, which links model, NCU, and joint
reports and their traces. Inside each example's output directory:

| Location | Content |
|---|---|
| `model/` | `model.json`, `analysis.json`, `report.html`, `tables/`, and Perfetto files |
| `runtime/case-00/capture/` | Raw NCU artifacts, observation, and collection conditions |
| `runtime/case-00/runtime-report/` | Independent runtime report |
| `runtime/case-00/model-report/` | Baseline model retained by the collection/joint driver |
| `runtime/case-00/joint.json` | Joint result with baseline, feedback decisions, and recomputation |
| `runtime/case-00/joint-report/` | Combined diagnostic overview and model report subdirectories |

The recomputed model is under `joint-report/joint-model/` where available;
the baseline `model-report/` is a sibling of `joint-report/`.
`run.json` and `results.json` retain
configuration, commands, status, and errors. Inspect statuses and adoption
records; a finished process is not an accuracy guarantee.

HTML presents diagnoses. Perfetto presents available modeled pipelines and
resource intervals: [Perfetto](https://ui.perfetto.dev). Both use the same
diagnosis records. Runtime counters are not measured Phase timelines.

When Sum or GELU has no analyzable periodic pipeline, the report explicitly says
so and provides costs/diagnoses as metadata. The existence of a trace file does
not mean a periodic schedule was invented. See [report semantics](../docs/design/reporting.md).

## Scope and provenance

The example sources and fixed parameter files define the tested configuration.
Do not substitute a similarly named TileOps case: for example, the centralized
suite's GEMM stage count and GQA head dimension differ from these examples.
Model values are predictions; NCU duration and CUPTI measurements have separate
collection conditions. These examples do not claim full TileOps support or an
error bound across unlisted configurations.

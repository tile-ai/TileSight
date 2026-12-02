# TileOps kernel cases

Real kernels from the [TileOps](https://github.com/tile-ai/TileOPs.git) operator
library, frozen at revision `ec7637d9bc886aceb861a4c99782ac9b42c614cf` (MIT
License) under `sources/`. Each case in `cases.yaml` names one kernel, its
builder arguments, and the inputs that steer its control flow. Cases never run
`Op.forward` or automatic dispatch. Do not edit the frozen sources or the case
table to improve coverage.

| File | Purpose |
|---|---|
| `cases.yaml` | Case catalog: operator, kernel, builder, arguments, inputs |
| `snapshot.json`, `sources/` | Frozen upstream sources with their hashes |
| `provenance/` | Audits behind the catalog (unmapped declarations, manifest resolution) |
| `core.py`, `builders.py`, `fixture_values.py` | Catalog validation and direct kernel construction |
| `run.py` | `list`, `check`, `model` and `coverage` commands |
| `coverage.csv` | Result of `coverage` for the current translator (see below) |

## Commands

From the repository root:

```bash
python -m tools.tileops_cases.run list                 # cases, no TileLang needed (PyYAML only)
python -m tools.tileops_cases.run check                # validate the catalog against the snapshot
python -m tools.tileops_cases.run model --case gemm-ws-f16-8192 --output out/gemm
python -m tools.tileops_cases.run coverage --output out/coverage --jobs 16
```

`model` and `coverage` need TileLang and TileSight (`--tilesight-source-root` or
`TILESIGHT_SOURCE_ROOT`). Every case is built and profiled in its own process
with the GPU hidden. Integer inputs, scalar parameters and declared tensor
contents (sequence offsets, block tables) are passed as bindings; nothing else
about the inputs is assumed. A case that cannot be modeled is recorded with its
refusal code, never as a time.

## Coverage

### Background model scans

Activate the model environment and run from a frozen checkout. No GPU or NCU
collection is used. Output directories must be new; previous results are never
silently reused.

```bash
python -m tools.tileops_cases.background start --case abs-regcopy-bf16-67108864 --output /path/to/abs-smoke
python -m tools.tileops_cases.background status --output /path/to/abs-smoke
# After the smoke report is inspected:
python -m tools.tileops_cases.background start --output /path/to/full-scan --jobs 4 --timeout 900
python -m tools.tileops_cases.background status --output /path/to/full-scan
```

Full scans currently defer the five scalability cases recorded in
`docs/ws-pipelineplan-conversion-design.md`: four persistent-WS workload-audit
cases and one MLA backend-search timeout. They are listed in
`coverage.json.deferred_cases` and are not included in `total_cases` or latency
coverage. An explicit `--case CASE_ID` still runs a deferred case for a focused
audit. Use `--include-deferred-persistent` only for a deliberate full persistent
and MLA scalability audit.

To run the explicit structure/workload/P1/P2/P3/ProgramTable route through
TileSight `analyze`, select it explicitly:

```bash
python -m tools.tileops_cases.background start --output /path/to/staged-scan \
  --model-route staged --jobs 4 --timeout 900
```

The default remains `legacy` for historical comparisons.  The staged model
route is a complete timing route and cannot be combined with `--stop-after`;
use the existing stop-after scans to inspect an individual pass.

`run.json` records source/catalog hashes, base commit, TileOps/TileSight revisions,
Python executable and scan options. `launch.json` identifies the detached worker;
`scan.log` stores its output. `state.json` records the worker's last reported state
and terminal exit code (it is not an OS liveness check after an external kill).
`coverage.json` is atomically refreshed after each case. Each case retains its
`worker.log`, `result.json`, captured TIR and JSON/HTML/CSV reports. Bulk scanning
does not export Perfetto timelines. `coverage.csv` is written at completion.

A finished scan means every selected case has a recorded outcome, not that all
cases are supported. The summary separates latency with complete source coverage,
latency with gaps, latency with unassessed coverage, and no latency. Source coverage
and diagnostic counts remain available even for successful backend execution.

### Structure-only stage validation

Use the same request and catalog entry, stopping before operation/work analysis,
dependency projection, residency, or TileSight execution:

```sh
python -m tools.tileops_cases.run model --case abs-regcopy-bf16-67108864 --stop-after structure --output reports/structure-smoke
python -m tools.tileops_cases.background start --stop-after structure --output reports/structure-scan --jobs 4 --timeout 300
python -m tools.tileops_cases.background status --output reports/structure-scan
```

Each case writes JSON, Markdown and HTML containing the raw and contextual
structure trees, source identities, loop/branch/thread domains, explicit call
nodes, unresolved contexts, and stage execution records. This stage does not
claim operation semantics, workload, dependency or latency coverage. Unresolved
nodes remain visible; `completed` execution and `limited` coverage are distinct.
Downstream stages are `not_run` with reason `requested_stage_stop`.
The scan produces `coverage.md` and distinguishes entry/capture failures,
structure failures, complete/limited structure coverage, and report failures.
No timing CSV tables or Perfetto trace are generated for an individual P0 report.

### Single-operation workload validation

Use the same catalog and frozen source version, without dependency or latency
analysis. This stage does not require a TileSight checkout or an available GPU:

```sh
python -m tools.tileops_cases.run model --case abs-regcopy-bf16-67108864 --stop-after workload --output reports/workload-smoke
python -m tools.tileops_cases.background start --stop-after workload --output reports/workload-scan --jobs 4 --timeout 900
python -m tools.tileops_cases.background status --output reports/workload-scan
```

Each report contains the preserved structure and per-invocation operation facts,
quantities, formulae, units, issuer/context links and local diagnostics. Workload
coverage and inherited structure/input limitations are reported separately.
`complete` execution does not imply complete interpretation. No loop/thread
multiplicity is applied, no total kernel work is claimed, and no timeline is
generated. Declared region bytes are not effective or physical traffic.

The background scanner writes `coverage.json`, `coverage.md` and `coverage.csv`.
Entry/capture failures, structure failures, workload failures, local limitations,
timeouts, worker failures and report failures remain distinguishable. Inspect
the recorded findings before proposing parser changes; do not repair a frozen
scan candidate during acceptance.

### Historical baseline

`coverage.csv` lists the status of all 273 cases with TileLang 0.1.12, TileSight
`75428c4` and the `H200_SXM` / `set_to_microbench` architecture: 130 complete,
137 refused, six failed while building the kernel (2026-10-15, R1a).
The original baseline had 148 complete cases; structured-semantics checks reduced
that to 127 by rejecting 21 additional unsupported access/state projections.
R1a recovers the three fixed All, Any and CountNonzero edge-reduction cases
through proved lazy global-read domains, without changing any catalog inputs.
These are adapter boundaries, not declarations that those kernels are invalid.
See [validation](../../docs/validation.md) for review status and test scope.

| Refusal | Cases | Typical construct |
|---|---:|---|
| `ACCESS_REGION_UNSUPPORTED` | 23 | unproved partial, composite or broadcast access coverage |
| `INDEX_UNSUPPORTED` | 21 | unsupported index expressions and projections |
| `BRANCH_UNSUPPORTED` | 18 | unresolved conditional structure |
| `KERNEL_COUNT_UNSUPPORTED` | 14 | one source lowering to several device kernels |
| `TARGET_ACCESS_PREDICATE_UNSUPPORTED` | 13 | conditional access domains without a supported target projection |
| `EXPRESSION_DOMAIN_UNSUPPORTED` | 9 | expression guards outside the proved one-axis interval domain |
| `CALL_EFFECT_UNSUPPORTED` | 8 | reachable calls without supported effect interpretation |
| `PARALLEL_UNSUPPORTED` | 8 | unsupported parallel structure |
| `PARALLEL_STATE_UNSUPPORTED` | 6 | parallel private-state interpretation |
| `TARGET_STATE_VERSION_UNSUPPORTED` | 5 | state versions not preserved by the target operation |
| others | 12 | see the individual refusal records |

Estimates in the table are model output for regression tracking, not accuracy
claims.


### Pipeline structure planning (P1)

`execution-structure` stops before workload, dependency inference or backend
analysis. It identifies explicit Pipeline scopes and plans internal serial-loop
instances. Serial loops outside Pipeline, element/thread domains and source
buffer declarations are preserved. WS is identified and deferred.

```bash
python -m tools.tileops_cases.run model --case gemv-smallbatch-m1-n2048-k8192 --stop-after execution-structure --pipeline-inner-loop-mode full --output reports/p1-gemv
python -m tools.tileops_cases.background start --stop-after execution-structure --pipeline-inner-loop-mode cap16 --output reports/p1-scan --jobs 4 --timeout 900
```

`cap16` is the default: at most 16 representative body units per internal serial
loop, with a rational cost weight. `full` emits every iteration. Reports separate
source operations from target instances and distinguish exact coordinates from
representative IDs. No timing or storage scaling is applied at P1. Compressed
coordinates must not be used as physical addresses or barrier generations.
The option requires the `execution-structure` or `pipeline-analysis` stop; it does not alter
the model or joint-analysis path. JSON, Markdown and HTML contain the policy,
Pipeline inventory, expansion plans, source mappings and local diagnostics.


### Pipeline relation scan (P2)

`--stop-after pipeline-analysis` consumes the P1 object from the same run and
writes `report.json`, `report.md`, and `report.html`. No workload, legacy dependency,
P3, Program emission or latency analysis is invoked. `full` and `cap16` control
P1 expansion only. No-diagnostic execution still has partial relation coverage.

```sh
python -m tools.tileops_cases.run model --case gemv-smallbatch-m1-n2048-k8192 --stop-after pipeline-analysis --output reports/p2-gemv
python -m tools.tileops_cases.background start --stop-after pipeline-analysis --pipeline-inner-loop-mode cap16 --output reports/p2-scan --jobs 4 --timeout 900
python -m tools.tileops_cases.background status --output reports/p2-scan
```

`coverage.md` distinguishes analyzed scopes, deferred scopes (including WS),
no applicable Pipeline, local/inherited diagnostics, and failures at their actual
stage. Full per-case reports retain relations and diagnostics. `run.json` freezes
source hashes, catalog/dependency revisions, and scan options. The scan hides GPUs.
## Fixed release suite

`--suite tileops-v0.1.0` selects the frozen TileOps
`f7e03a75943550060729167a54f8bfe2f9f242d3` snapshot. The default `baseline`
continues to select the original 273-case catalog. Each worker loads only one
snapshot. The release catalog now contains 206 configured cases. These are fixed
kernel workloads, not end-to-end Op latency measurements. Use `inventory` below
to inspect the kernel/case associations, or read the
[suite guide](../../docs/tileops-suites.md).

Use a separate Python 3.12 environment with TileLang 0.1.12, Torch 2.13.0,
PyYAML and the pinned TileSight checkout's dependencies (NumPy and SciPy).
No GPU execution or Op dispatch/autotuning is required.

```sh
python -m tools.tileops_cases.run check --suite tileops-v0.1.0
python -m tools.tileops_cases.run list --suite tileops-v0.1.0
python -m tools.tileops_cases.run inventory --suite tileops-v0.1.0
python -m tools.frontend_s3_scan --suites tileops-v0.1.0 --stop-after S7 \
  --schedule-backend event_timeline --s4-timeout-seconds 300 \
  --timeout 7200 --jobs 2 --summary-artifacts --output reports/tileops-v010
```

The S1-S7 command uses the [event backend setup](../../integrations/tilesight/README.md)
and `TILESIGHT_EVENT_SOURCE_ROOT`. It updates `results.json` after each case.
NVCC inference is enabled by default; `--no-infer-nvcc` disables it. The commands
above run in the foreground; use your process supervisor for unattended scans.

Suite, upstream commit, catalog hashes and shared executor hashes are recorded
in the run provenance. See the [suite guide](../../docs/tileops-suites.md).

The release configuration is centralized under `suites/tileops-v0.1.0/`:
`snapshot.json` pins the sources, `environment.yaml` declares dependencies,
`kernels.yaml` owns original entry/registration definitions, and `cases.yaml`
references those kernel IDs with explicit input and tile parameters. To add a
new workload for an existing kernel, edit only the case table. Source-entry
overrides and parameter defaults in kernel definitions are rejected. All CLI
modes use the same loader; reports retain the expanded configuration and hashes.


## Three-path GPU scan

`runtime_entry.py` resolves a fixed catalog kernel and its input bindings.
`runtime_scan.py` detaches the validated factory, fixed arguments, input bindings,
and original JIT compiler options. Model and GPU driver reconstruct fresh native
PrimFuncs from the same pinned source recipe, including its source-module imports
and CUDA postprocessing registration. Application replay does not repeat catalog
discovery or dispatch. Native TileLang Layout objects are not transported through
TVM JSON, whose round trip can lose derived layout facts. The standard driver and joint identity
checks remain authoritative. Unsupported layouts or runtime dtypes are reported
as capture failures, not replaced with different inputs.

```bash
PYTHONPATH=src:. python -m tools.tileops_cases.runtime_scan \
  --suites tileops-v0.1.0 \
  --output /path/to/new-scan --device-uuid GPU-... --ncu /path/to/ncu \
  --schedule-backend event_timeline --s4-timeout-seconds 300 --timeout 7200
```

Append `baseline examples` to `--suites` to include the older catalog and examples.
NVCC inference defaults to enabled; add `--no-infer-nvcc` for a separate comparison
run. The S4 deadline and whole-case timeout are independent. The latter allows
long-running persistent models without shortening the S4 analysis budget.

Set the pinned backend environment variables as for the examples. This command
uses one GPU capture at a time; each case is isolated in a subprocess. The
existing baseline deferrals remain in the result denominator as explicit
`deferred` records. `--case` runs a specific case even when normally deferred.
Each case retains its expanded request and admission identity, NCU raw capture/observation,
model report and joint report. `results.json` and `summary.json` update after
each case. A worker timeout retains any completed NCU measurement. The model
uses declared bindings and zero defaults exactly as the driver does; no
correctness-validation or production-input-distribution claim is implied.

The default NCU profile is `joint`: launch facts plus eight hardware metrics
consumed by joint analysis and latency comparison. Use `--ncu-metric-profile full`
only for detailed diagnostics. `--ncu-chip gh100` enables a cached, chip-based
metric availability query on H200; actual collection still selects the GPU UUID.
Each NCU result records its profile, replay count and capture time.

To continue a stopped scan with updated collection code, use a new output
directory and `--resume-from /path/to/previous-scan`. The ordered catalog, GPU,
warmup and model settings must match. Terminal results retain their original
artifact directory and manifest; unfinished cases run with the new settings.
The new manifest records the prior manifest hash. Stop the previous coordinator
before resuming; do not run two GPU scans concurrently.

Use `--suites tileops-v0.1.0 --retry-from /path/to/scan --output /path/to/new-retry`
to run the previously unsuccessful cases only. Selection requires all three
paths to have succeeded, including matched joint identity; previous failures
and artifacts are retained. The retry manifest records the source result hash.

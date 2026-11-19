# Fixed TileOps test suites

The test harness selects an explicit source snapshot and case catalog. It does
not run Op dispatch or autotuning, discover new kernels automatically, or update
upstream sources during a scan.

| Suite | Fixed TileOps commit | Scope |
| --- | --- | --- |
| `baseline` (default) | `ec7637d9bc886aceb861a4c99782ac9b42c614cf` | Existing 273-case regression catalog |
| `tileops-v0.1.0` | `f7e03a75943550060729167a54f8bfe2f9f242d3` | Release inventory with explicitly configured cases and visible pending entries |

Each worker imports only one snapshot. A configured-case scan is not a claim
of coverage for every upstream Op, strategy, dtype or input shape. An Op may
have several kernel implementations or compilation phases; each tested kernel
needs an explicit entry and configuration.

## Inspect and run

```bash
python -m tools.tileops_cases.run check --suite tileops-v0.1.0
python -m tools.tileops_cases.run inventory --suite tileops-v0.1.0
python -m tools.tileops_cases.run list --suite tileops-v0.1.0
python -m tools.tileops_cases.background start --suite tileops-v0.1.0 --model-route staged --tilesight-source-root /path/to/pinned/tilesight --output reports/tileops-v010 --jobs 2 --timeout 600
python -m tools.tileops_cases.background status --output reports/tileops-v010
```

Use a separate environment matching the release's Python/package requirements
in [environment.yaml](../tools/tileops_cases/suites/tileops-v0.1.0/environment.yaml).
The harness does not install or upgrade dependencies. The old baseline can keep
its existing environment. Model scans hide the GPU and do not collect NCU data.

## Maintain the central configuration

The release suite lives under
[`tools/tileops_cases/suites/tileops-v0.1.0/`](../tools/tileops_cases/suites/tileops-v0.1.0/).

| File | Responsibility |
| --- | --- |
| `snapshot.json` and `sources/` | Upstream commit, exact source checksums and license |
| `environment.yaml` | Explicit environment requirements |
| `kernels.yaml` | Stable kernel ID, Op association, original declaration and factory references |
| `cases.yaml` | Kernel ID, explicit factory/tile parameters, target and concrete input fixtures |
| `op_scenarios.yaml` | Reviewed Op selections and ordered kernel invocation references; no kernel-parameter overrides |

For another workload on an existing implementation, add a case referencing its
`kernel_id`. For another implementation, register its original entry first,
then add the case. Kernel declarations cannot provide hidden parameter defaults;
cases cannot override source declarations. Supplied values and layouts belong
to the specific case, not just its Op name.

The shared loader expands references and validates symbols, inputs and builder
arguments. Listing, foreground workers and background scans use this same
configuration. Reports retain the expanded inputs and configuration hashes.
Unconfigured inventory entries cannot be referenced by runnable cases.

### Selecting one device kernel from a multi-kernel lowering

A case may set `device_kernel` to an exact lowered symbol. Capture matches the
final host launch order to the sequential launch regions at `PipelinePlanning`,
checks their launch extents, and retains only the selected planned region.
Device-module map order and performance-based heuristics are not selectors.
An absent selector still requires exactly one device kernel; a stale symbol or
ambiguous mapping is an explicit capture failure. No upstream source is edited.

The v0.1.0 catalog currently selects:

| Case | Selected symbol | Prediction scope |
| --- | --- | --- |
| Conv2D symmetric | `_conv2d_symmetric_main_kernel_1` | Convolution, excluding input/weight layout conversion |
| Conv3D NDHWC | `_conv3d_ndhwc_main_kernel_2` | Convolution, excluding both layout conversions |
| Split decode attention | `gqa_decode_split_kernel` | Partition attention, excluding split-result reduction |
| Engram | `main_kernel_1` | Convolution/gating output stage, excluding preprocessing |
| MHC pre | `mhc_pre_kernel` | Projection/partial reduction, excluding final mixing |

These are explicit representative kernel choices, not measurements proving that
the selected stage dominates an Op. `prediction_scope` records the selected
symbol, planned launch index and omitted symbols. Intermediate buffers retain
their source identity and are treated as inputs; capture does not execute the
omitted kernels to obtain their contents. The resulting latency is for the
selected kernel only and must not be presented as whole-Op latency.

The same selector is available on `KernelRequest`, `capture`,
`profile_primfunc`, `profile_source_file`, and `profile_staged_primfunc`.

`check` audits declarations against the frozen inheritance tree. `inventory`
reports configured entries, pending entries, shared parents/templates and
PyTorch fallbacks. These categories describe source inventory; they do not
establish successful latency analysis.

## Skips and results

An optional case-level `skip: {reason: ..., issue: ...}` makes a default scan
defer that case with an explicit reason. An explicit `--case` can still select
it for investigation. The five historical scalability exclusions belong only
to the baseline suite and do not implicitly apply to the release catalog.

Use a new output directory for each run. Build, capture, frontend requirements,
backend failures, timeouts and successful latency results remain separate.
Suite, upstream commit, catalog hashes and executor hashes identify each run.
See the [scan harness guide](../tools/tileops_cases/README.md) for report layout
and stage-specific commands.

## Explicit Op scenarios

The optional invocation layer records a reviewed mapping from an Op input
scenario to one or more independently analyzed kernel calls. It checks the
original Op registration and referenced source calls. It does **not** execute
`Op.forward`, validate dispatch choices by runtime tracing, or claim coverage
of every Op implementation. Autotuning remains disabled.

```bash
python -m tools.tileops_cases.invocations check --suite tileops-v0.1.0
python -m tools.tileops_cases.invocations list --suite tileops-v0.1.0 --output reports/op-list
python -m tools.tileops_cases.invocations plan --scenario bmm-fp8-transpose-chain --output reports/fp8-plan
python -m tools.tileops_cases.invocations run --analysis structure --output reports/op-entry-pilots --tilesight-source-root /path/to/pinned/tilesight
python -m tools.tileops_cases.invocations run --scenario bmm-large-f16 --analysis staged --output reports/op-bmm-model --tilesight-source-root /path/to/pinned/tilesight
```

The initial scenarios are ordinary BMM, GELU with its original shared factory
and registered body, and FP8 BMM with an explicit transpose followed by matmul.
They use large fixed workloads; they are mapping pilots, not a complete Op
catalog. `structure` invokes the existing stage-limited worker; `staged` invokes
the full multi-pass worker. Both are model-only and hide the GPU.

`list` inventories every Op in the frozen manifest. `op-list.csv` is the compact
review table; `op-list.json` also includes source evidence, upstream reference
workloads, complete kernel-case parameters and input fixtures, and reviewed
scenario plans. These are generated views of the central catalog, not a second
configuration source. Source imports and inherited registration tables are read
statically; historical case labels are not used to infer the public Op identity.

The table distinguishes reviewed scenarios, registered kernels with existing
cases but no reviewed Op scenario, pending kernel configurations, composite Ops
requiring invocation-chain review, and unresolved source registrations. Delegate
tables identify sub-Ops; their declaration order is not treated as execution
order. A kernel registered by multiple Ops can appear under each, but its fixture
is not automatically valid for all those Ops. None of these inventory statuses
claims successful analysis or latency coverage. A configured-case scan and a
complete Op inventory therefore have different denominators.

Each invocation names a case, a registered implementation key, an explicit
repeat count and every input's origin. An input references either a named
external tensor or an earlier invocation's named output. The output's shape,
dtype, strides and offset must equal the consumer's input contract. No implicit
cast, view or copy is inserted. Optional `outputs` metadata belongs to the
KernelCase in `cases.yaml`; workers verify all declared ports against the
original PrimFunc before capture. The existing kernel-case CLI remains usable.

External tensor values come from the referenced case fixtures. Reusing an
external input requires identical metadata and fixture values. Intermediate
contents remain unknown: standalone input recipes are not executed or used as
substitutes for an upstream result. A consumer needing those values may still
report an analysis requirement. Current scenarios reject in-place feedback,
runtime scalar invocation wiring and deferred cases; these require explicit
contract extensions. Repeated calls use the same immutable input bindings and
produce successive output versions; a later consumer refers to the last one.

Plans preserve source evidence, selected Op arguments, expanded cases and
catalog/code hashes. Runs create a new output directory, `plan.json`, per-call
worker reports, `progress.json` and `result.json`. Identical calls retain
separate occurrence records. Worker case/catalog identities are checked
against the plan. `completed` means all requested worker executions completed;
their individual source coverage, diagnostics and assumptions remain relevant.
A failure does not suppress independent analysis of later kernels, and the
overall result retains the gap. No result sums kernel timings into Op latency.

Multiple launches inside a **single** PrimFunc remain subject to the existing
single-device-kernel capture contract. This layer handles distinct original
factories; it does not extract launch bodies, rewrite IR or copy function text.

Implementation is confined to `tools/tileops_cases/invocations/`:
`contracts.py` owns configuration and port checks, `execution.py` calls the
existing isolated workers, `inventory.py` derives the complete Op list, and
`__main__.py` provides check/plan/run/list commands.
The semantic frontend passes and TileSight scheduler do not interpret Op plans.

## Registering original elementwise bodies

Some release kernels share a JIT factory and construct their scalar body from
parameters such as alpha or clamp bounds. A kernel declaration can use
`registered_source_body` with explicit original `body` and `registry` references.
Its case supplies `factory_arguments.arguments` and `body_configuration`:
the audited body-construction method, its required attributes, an optional
tuple result index, and any original storage-conversion wrappers. A static body
uses an empty configuration, or only the original wrappers.

This adapter does not run a Kernel constructor, Op dispatch or autotuning. It
registers the original callable and invokes the original factory. Dtype and
literal-record attributes resolve within the selected frozen source tree.
Changes to the new release's factory signatures, buffer names, layouts and tile
constraints must be reflected explicitly in its cases; baseline fixtures are
not a compatibility guarantee. Verify source construction and input contracts
before interpreting a staged model result. An executable configuration may
still expose capture, frontend or backend limitations.

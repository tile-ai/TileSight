# Runtime measurement and staged joint analysis

The `frontend` (S1-S7) and `staged` (P1-P3) routes compare a closed model with an independently collected NCU
observation. It reuses the same Program for joint analysis; it does not rerun
semantic parsing or change operations, actors or dependencies.

## Run an example

For the S1-S7 frontend, use `--model-route frontend`. The default schedule
backend remains `tilesight`; `--schedule-backend event_timeline` selects the
event-driven backend. Both consume the same closed Program table.

```bash
python examples/run.py sum --model-route frontend --mode all --device-uuid GPU-... --ncu /path/to/ncu --output-dir reports/sum-frontend
python examples/run.py sum --model-route frontend --schedule-backend event_timeline --mode joint --observation /path/to/observation.json --output-dir reports/sum-joint
```

The source CLI also accepts `--model-route frontend --observation ...`,
`--device-kernel SYMBOL`, and `--compile-flags JSON` (an ordered string array,
with `[]` explicitly overriding inherited flags).
Python callers use `profile_frontend_request(KernelRequest(...))` (or
`profile_frontend_primfunc(...)`) and `joint_profile(baseline, observation)`.
The returned `AnalysisProfile` retains the original Program, closed table,
capture identity, actual backend revision, and compact frontend findings.
Existing `StagedProfile` and `joint_staged` names remain compatibility exports.

An optional `--s4-timeout-seconds SECONDS` (`s4_timeout_seconds` in Python) is
available only on the frontend route. On S4 timeout, the coarse serial model
uses the event backend and its `TILESIGHT_EVENT_SOURCE_ROOT` checkout. This
selection occurs before loading TileSight. An explicit native-backend source
root is not reused as the event provider. The report and joint record preserve
the coarse policy and its assumptions; NCU calibration does not remove them.
Without a deadline, no timeout fallback is requested.

For combined invocations, retain one prepared kernel. This is optional: existing
profile calls prepare automatically and their defaults are unchanged.

```python
from tilesight_for_tilelang import (
    prepare_kernel, measurement_request, profile_frontend_request, joint_profile, ncu,
)

prepared = prepare_kernel(kernel_request)
request = measurement_request(prepared, "reports/capture", device_uuid="GPU-...")
observation = ncu.capture(request, "reports/capture/ncu", ncu="/path/to/ncu")
baseline = profile_frontend_request(kernel_request, prepared=prepared)
combined = joint_profile(baseline, observation)
```

The prepared object owns native planned IR, device facts and generated CUDA from
one lowering. The model consumes that same capture; it does not invoke the
factory or lower again. Input bindings and resolved compiler settings are copied
at preparation and checked on reuse. Passing both `prim_func` and `prepared` is
an error. Native Layout objects are not round-tripped through JSON.

NCU executes in a separate process using the fixed factory recipe and resolved
compiler options. That process compiles its own executable; it does not share
native objects with the model process. New receipts associate by execution-input
provenance recorded before lowering: source and input IR, factory arguments,
specialization, input bindings, selected device kernel, compiler identity, target,
pass configuration and ordered compiler flags. Generated CUDA is an output,
not the association key. `model-kernel.cu` and `receipt.kernel.cu` preserve both
outputs; differences produce `generated_cuda_differs` in the joint report.
This permits comparison despite compiler-output differences; it does not prove
those differences have no performance effect. Legacy receipts without this
provenance retain their previous CUDA-source association checks.

Examples and the catalog GPU scanner use this same preparation and measurement
request implementation. The scanner owns fixtures, process isolation, deadlines,
retry selection and aggregation; it does not own model or measurement semantics.

### Runtime buffer contents

`KernelRequest.runtime_inputs` maps original buffer names (or their original ABI
parameter names) to initialization recipes. Each recipe declares `shape`, `dtype`,
and `recipe`: `zeros`, `ones`, `uniform` (constant `value`), `values` (flat list),
`arange` (optional integer `start`, `step`, positive `modulo`), or `normal` (required
integer `seed`). Layouts must be contiguous with zero offset. For example:

```python
kernel_request = KernelRequest(
    "kernel.py", "factory", bindings={"tokens": 8192},
    runtime_inputs={
        "Slots": {"shape": [8192], "dtype": "int64", "recipe": "arange"},
    },
)
```

The catalog adapter passes every declared input recipe through this public field.
Catalog `name` and `role` describe buffer identity and ownership; the adapter
consumes them rather than forwarding them as generation parameters. Other unknown
recipe fields remain errors instead of being silently discarded.
For deterministic index tables, a catalog may explicitly declare an
`input_values` entry with `kind: recipe_tensor` and `shape`, paired with its
existing `input_value_sources` entry of `kind: tensor_recipe`. The adapter checks
the named input and shape, then produces the same exact binding list as an
explicit `kind: tensor` table. This avoids duplicating large index tables in
YAML. Random `normal` inputs are rejected as static facts; runtime recipes are
never automatically promoted to analysis bindings.
The driver rejects unknown buffer names and shape/dtype mismatches. Recipes and
explicit static binding contents for the same buffer must agree; neither silently
overrides the other. `bindings` still supplies analysis facts and scalar arguments.
Runtime random generation does not populate the static query resolver.

Initialization and reset run outside the profiling range. Each normal recipe uses
a private, re-seeded generator and float32 generation followed by destination-dtype
conversion, so reset and application replay reproduce the same values. Receipts
record recipes and small before-warmup value samples (not full-content hashes).
The execution-input identity includes the recipes under `runtime-recipes/v1`;
previous all-zero observations cannot be associated with a recipe-backed request.
Requests without recipes retain the legacy binding-or-zero behavior, including
zero initialization for unspecified output buffers.

Implementation boundaries:

- `runtime/preparation.py`: resolve inputs/compiler options and own one capture.
- `runtime/measurement.py`: persist admission artifacts and build the NCU request.
- `runtime/provenance.py`: record and compare execution-input provenance.
- `runtime/inputs.py`: validate and materialize runtime buffer recipes.
- `runtime/admission.py`: serialize cooperating collectors and acquire CUDA in
  the actual measurement process.
- `frontend/entry.py`: consume capture, orchestrate S1-S7, and select the backend.
- `runtime_identity.py`: physical kernel/launch/input identity, independent of
  representative CTA selection.
- `semantics/program_binding/profile.py`: common detached analysis result.
- `semantics/program_binding/joint.py`: association and Context overlays.
- `semantics/program_binding/analysis.py`: original Program reanalysis;
  no semantic passes or operation emission are repeated.

The commands below retain the older P1-P3 route for compatibility.

Use the pinned TileSight checkout through `TILESIGHT_SOURCE_ROOT`, a compatible
CUDA toolchain and an NCU installation. The selected GPU must permit performance
counter collection. An `ERR_NVGPUCTRPERM` error requires an environment-level
permission change; it is not a successful measurement.

```bash
python examples/run.py sum --model-route staged --mode model --output-dir reports/sum-model
python examples/run.py sum --model-route staged --mode all --device-uuid GPU-... --ncu /path/to/ncu --output-dir reports/sum-all
python examples/run.py sum --model-route staged --mode joint --observation /path/to/observation.json --output-dir reports/sum-joint
```

`model` runs the staged model. `capture` collects an observation. `joint` applies
an existing observation to a staged baseline. `all` performs the full sequence
and reuses its baseline. Keep the kernel configuration and input bindings the
same when collecting and applying an observation.

The source CLI accepts `--model-route staged --observation ...`. The Python API
provides `profile_staged_request` and `joint_staged`.

## Default collection contract

NCU capture defaults to `metric_profile: joint`. It requests `LaunchStats` for
identity and resource residency limits, plus exactly eight hardware metrics:
duration, SM frequency, L2 read/write sectors, DRAM read/write bytes, and local
read/write sectors. Local traffic validates whether measured traffic can be
applied to the modeled accesses; missing spill counters never mean zero.
Duration is comparison-only. Instructions, stalls, utilization, dynamic occupancy,
bank conflicts and hit-rate diagnostics are not default joint inputs.

The example runner and GPU scanner accept `--ncu-metric-profile full` to collect
the larger diagnostic registry. API requests can supply explicit `metric_keys`;
these take precedence. Requests record the effective keys, and observation
completeness refers to those keys. Older observations remain readable.

Both paths consume one observation from one capture. The standard driver uses
application replay with its declared warmup and no clock/cache changes. With
H200 NVL and NCU 2025.3, the joint profile collected GELU, GEMM and Sum in one
pass each. Pass count is recorded from NCU, not imposed by dropping metrics.
Other devices/tool versions may schedule counters differently.

`--ncu-chip gh100` queries metric availability without probing a live device;
it does not select the collection GPU, which remains the explicit UUID.
Only requested metric families are queried. Successful explicit-chip queries
are cached by NCU executable/version, chip and metric families. Hardware
measurements are never cached. Without a chip, a targeted device query is used.
The report retains query provenance, capture time and application replay count.

Standard measurement requests acquire a per-user, per-GPU collector lock. The
driver initializes CUDA, allocates and synchronizes a one-byte probe, then frees
it before input preparation, warmup and `cudaProfilerStart`. It keeps the same
CUDA context through measurement. With profiling initially off, this admission
step is outside the measured kernel range and launches no probe kernel.

Only an explicitly recorded busy/unavailable failure during this initialization
permits a fresh-process retry. Compilation errors and failures after admission
are not retried. Each attempt has a distinct token and retained logs; admission
attempt count is separate from successful NCU application replay count. The
cooperative lock cannot exclude unrelated GPU clients, so admission is verified
in the driver rather than inferred from an idle-device snapshot.

Python callers may set `gpu_wait_seconds` (default 120) and `gpu_poll_seconds`
(default 2) on `measurement_request`. The wait budget covers lock waiting and
retry admission; an already running NCU attempt has its separate capture timeout.
On POSIX, a capture timeout terminates its replay process group before releasing
the collector lock. Custom NCU requests without `gpu_admission` retain single
attempt behavior.

## Match the measurement to the model

Association requires compatible execution inputs, symbol, target, resolved
pass configuration, physical XYZ launch dimensions, dynamic shared memory,
device/SM information and input provenance. A matching launch volume alone is
insufficient. Observations without the required provenance remain unassociated;
legacy observations use the compatibility rules described above.

`KernelRequest.compile_flags` preserves the original ordered compiler arguments
(including pre-included headers and defines). When absent, resolution inherits
flags from the JIT object; an explicit empty list overrides that inheritance.
String-valued pass configuration enums are detached using their values, never
their display names. The driver and model use the resolved options; new model
identities with explicit compiler flags require matching flags in the receipt.
Older observations retain their existing association contract.

The driver supports declared flat tensor contents, fill contents and bound
integer and finite float32/float64 scalar parameters. Scalar values follow the
original kernel ABI and are never defaulted to zero. Supported buffer layouts are contiguous with zero
offset, including explicitly declared contiguous strides. Undeclared tensor
contents default to zero. Inputs are restored after warmup; unsupported
contents or layouts fail explicitly. This policy defines a reproducible input
scenario, not a guarantee that arbitrary kernels accept zero-valued inputs or
produce numerically correct outputs.

## Interpret joint results

Joint analysis may adopt three kinds of facts through the public TileSight
Context:

1. A positive measured SM clock.
2. Supported L2/DRAM totals, distributed across operations using baseline
   traffic shares. Local-memory counters must establish zero spills. Missing
   counters do not mean zero; positive traffic without modeled support is not
   silently discarded.
3. A positive CTA residency assumption derived from NCU occupancy limits. This
   is not measured dynamic occupancy and does not invoke the legacy occupancy
   estimator.

Measured duration is used only for comparison, never as a fitting target. A
failed reanalysis step preserves the last successful result and context.
Repeated calls start from the original baseline, not the previous joint result.
Each accepted, skipped or failed step remains in the report.

## Reports and limitations

JSON/HTML reports, `joint.json` and `joint-comparison.csv` separate baseline,
measurement and joint results. Perfetto corresponds to the displayed result.
The CLI/example status does not treat an unassociated or failed joint analysis
as successful merely because the baseline has latency.

Association validates compatibility, not prediction accuracy. Traffic-share
redistribution and occupancy-limit residency remain modeling assumptions.
H200 checks cover busy-device retries and successful model/NCU/joint results for
GroupNorm, GLA backward and Dropout. GroupNorm also exercises different generated
CUDA with matching execution-input provenance. These checks establish collection
and association behavior, not latency accuracy or full-suite release acceptance.

Multi-CTA launches use `representative_cta_cluster_counting/v1` in the common
Program binding. S1-S7 and the closed table still describe a representative CTA.
Both TileSight search and event-timeline scheduling price that CTA normally;
physical CTA counts continue to drive all operation and traffic totals. A final
spatial dispatch step groups CTAs into clusters and uses TileSight's list
scheduler with `floor(SM count / cluster size)` slots and residency fixed at one.
It does not multiply per-CTA latency by cluster size or divide total traffic.

The cost-binding Program deliberately retains CTA work axes and a unit backend
`Launch.cluster`: the physical cluster dimensions and counting policy are
metadata. Passing the backend cluster flag here would change cost and quantity
units together. The common wrapper updates launch/program elapsed time, cluster
counts, waves and spatial timelines, while keeping temporal region traces and
quantity summaries in their CTA units. Reports distinguish these scopes. CTA
full/tail-wave cost contexts are retained as pricing provenance; this does not
model rank imbalance or cluster-specific bandwidth allocation.

Cluster ranks are assumed to follow the representative CTA timing in parallel.
Remote shared accesses and cluster synchronization add no extra modeled cost;
existing CTA operation costs remain. Joint association checks measured cluster
size against captured physical dimensions. It may adopt clock and traffic data,
but ordinary CTA occupancy limits cannot change cluster residency. The S4
timeout coarse-serial route uses the same counting layer and retains its own
approximations. Complete cluster grids are required. General cluster cooperation
and communication pricing remain TS-07 in
[backend open questions](tilesight-backend-open-questions.md).

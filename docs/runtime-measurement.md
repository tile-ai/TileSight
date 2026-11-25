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

The source CLI also accepts `--model-route frontend --observation ...`.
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

Implementation boundaries:

- `frontend/entry.py`: capture, S1-S7 orchestration, and backend selection.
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

## Match the measurement to the model

Association requires compatible compiled CUDA source, symbol, target, resolved
pass configuration, physical XYZ launch dimensions, dynamic shared memory,
device/SM information and input provenance. A matching launch volume alone is
insufficient. Observations without the required provenance remain unassociated.

The driver supports declared flat tensor contents, fill contents and bound
integer scalar parameters. Supported buffer layouts are contiguous with zero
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
Current deterministic and synthetic-counter tests establish interface behavior;
real NCU end-to-end release acceptance is still pending.

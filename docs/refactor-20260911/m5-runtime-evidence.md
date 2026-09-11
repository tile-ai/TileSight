# M5 runtime placeholder and report adapter evidence

Starting baseline: independently reviewed M4 commit
`f033ff09586b2b01c5604d3ed73a97f374ecd86b`.
This records the runtime worker's bounded implementation. The parent task owns
tool/CUPTI/identity relocation, public report routing, runtime HTML wording,
global frozen-oracle checks and independent M5 review.

## Implemented files

- `contracts/runtime/requests.py`: `RuntimeRequest`, request schema v1,
  identity/device/config/reference checks, JSON payload roundtrip and digest.
- `contracts/runtime/results.py`: `RuntimeResult`, explicit four-state status,
  JSON roundtrip, original CUPTI statistics ownership, existing measurement
  identity checks, request/repeat/optional-device-UUID association checks.
- `contracts/runtime/__init__.py`: pure request/result exports.
- `runtime/protocol.py`: the narrow `Runtime.run(request) -> RuntimeResult` protocol.
- `runtime/placeholder.py`: `NotImplementedRuntime`, which only returns
  `not_run` / `runtime_not_implemented` with no measurement, environment or session.
- `runtime/__init__.py`: protocol and placeholder exports.
- `report/adapters/runtime.py`: existing shared view/tables for summary,
  runtime statistics, raw samples and evidence. Timeline is empty because
  duration samples have no real launch start times or phase ownership.
- `tests/test_refactor_runtime_contracts.py` and Chinese `docs/runtime.md`.

The implementation reuses the parent's single canonical
`contracts.runtime.cupti.CuptiKernelStatistics` and stable workload / measurement
identity builders and validators in `contracts.identity.workload`. It does not
duplicate their schemas, identity algorithms or statistics calculations.
No comparison formula is added; `report.comparison` remains the sole owner.

Request schema: `tilesight-for-tilelang-runtime-request/v1`.
Result schema: `tilesight-for-tilelang-runtime-result/v1`.
Both reject unknown fields/versions on payload decoding and retain only trusted
JSON values, with immutable owned collections inside contract instances.

## Behavior

The placeholder neither compiles nor queries hardware, launches processes,
executes a kernel, invokes a model, reads input artifacts or generates samples.
It preserves request identity and scope and states the absence of runtime.

Complete observations may carry existing CUPTI evidence only with kernel-body
scope, explicit capture/statistics methods, original artifact references, a
session ID, observed environment and a matching sealed measurement identity.
The original eleven CUPTI fields and duration samples are preserved. Schema
checks do not constitute external artifact authenticity verification; the future
runtime/capture producer still owns observing and auditing those artifacts.

`not_run`, `failed` and `unsupported` do not carry completed statistics. `not_run`
does not claim a session or measurement method. Missing measurement is `None`
or an empty table, never a zero-duration sample. Failed/unsupported outcomes can
retain reasons and existing log/evidence references.

## Targeted verification

```powershell
python -m pytest -q tests\test_refactor_runtime_contracts.py
```

Final result: **12 passed, 18 subtests passed**. No GPU code was executed.

The suite checks:

- Protocol conformance and truthful `not_run`, with JSON roundtrip.
- Request JSON ownership, stable identity/digest preservation, bad inputs,
  live-object rejection, unsupported payload versions and unknown fields.
- All eleven canonical CUPTI fields retained through JSON serialization.
- Non-complete reason/sample rules, complete evidence requirements, positive
  finite durations and instance/sample counts.
- Measurement symbol association, request/capture ownership, requested repeat
  count and explicitly selected device UUID.
- Exact report statistics/sample mapping and stable identity/scope display.
- Empty `not_run` statistics and sample tables, with no invented timeline.
- Cold runtime and adapter imports without model, tools, TileLang, TVM or TileSight.
- Real public HTML and CSV publication for both `not_run` and complete results
  in temporary directories. HTML says “实测证据”, does not use the full-kernel model
  timing heading, and explains that missing samples are not zero duration.
  `runtime_statistics.csv` / `runtime_samples.csv` contain only headers for
  `not_run`; complete numeric rows retain the supplied sample/statistic values.

The parent reported its combined tool/report/runtime tests and eight frozen
oracle groups passing before the final public-render test addition. This worker
then reran the complete runtime suite above after adding that test and the UUID
check. Global M5 acceptance remains the parent's responsibility.

No frozen fixture, original five-source-report output, main checkout, remote,
GELU/CTA experiment or executor was changed by this worker. All source/document
edits used `apply_patch`; test render outputs were confined to temporary
directories. No commit was created by this worker.

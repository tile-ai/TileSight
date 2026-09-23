# Reports and diagnosis

`render_report_bundle(payload, directory)` exports an existing model result.
The report layer does not construct TIR, invoke TileSight, or collect GPU data.
Runtime commands provide independent and joint reports, reusing model
presentation where applicable.

| File | Meaning |
|---|---|
| `report.html` | Configuration, latency comparison, diagnostic overview |
| `model.json` | Original model result |
| `analysis.json` | Shared diagnosis records |
| `tables/` | CSV tables and index |
| `*.trace.json` | Available schedules or explicit metadata-only output |
| `index.json` | Bundle file index |

Visualization tool: [Perfetto](https://ui.perfetto.dev).

Generated HTML and Perfetto reports use English for interface labels,
diagnostic explanations, and scope notices across model, runtime, and joint
analysis. Source identifiers and supplied evidence are preserved verbatim.
Changing presentation does not change timing, scheduling, or diagnostic rules;
existing results can be exported again without GPU collection.

## Six diagnostic groups

| Group | Question |
|---|---|
| Pipeline resource pressure | Which resource constrains the modeled pipeline? |
| Memory-transaction amplification | Does traffic exceed the relevant useful payload? |
| Cache reuse | What reuse or hit-rate evidence exists at each hierarchy? |
| Compute/transfer overlap | Does the available schedule expose overlap or serialization? |
| Launch load distribution | Do grid size, waves, or workload differences limit utilization? |
| Prediction/measurement difference | How does comparable measured duration differ from prediction? |

Rules are screening criteria, not guarantees of an implementation defect.
Triggered rules are prominent. Missing evidence, non-triggered rules,
information-only results, and inapplicable rules remain distinct. Metrics,
evidence, and assumptions are expandable in HTML. All formats use the same
diagnosis records.

## Timeline scope

Completion and resource-service intervals have different meanings and are not
added together. Dependencies and control endpoints retain identity and timing;
zero-work auxiliary nodes are grouped separately. This is a general display
rule, not a GQA-specific layout.

Each schedule has its own scope and time origin. Separate periodic regions
must not be concatenated into an invented full-kernel trace. Model and joint
traces are predictions; NCU counters and duration are not per-phase timings.

When no periodic pipeline is available, including finite Sum or GELU results
where applicable, reports state **no analyzable periodic pipeline** and retain
costs and diagnoses as metadata. A periodic entry lacking start times is a
different limitation and is labelled separately. Neither permits fabricated
timeline intervals.

## Joint reports

Joint output retains baseline, observation, adoption decisions, and recomputed
result, with the requested/selected IR path. Measured total duration is not used
to scale phase timing. Baseline-only output with rejected feedback is not a
successful feedback-corrected prediction.

## Offline export

```python
import json
from pathlib import Path
from tilesight_for_tilelang.report import render_report_bundle

payload = json.loads(Path("profile.json").read_text(encoding="utf-8"))
render_report_bundle(payload, "report-output")
```

Use a new output directory or explicitly authorize overwriting. Rendering
success verifies presentation, not semantic completeness or accuracy. Units,
assumptions, missing evidence, and source identity remain available in the data.

# Independent Perfetto model report design review

Date: 2026-09-14. Baseline: `474b45b1c8c027c8d722ebcc00cb7722a6d95fed`.
Scope: design and producer/report contracts only; no implementation changes.

Final verdict: **PASS for implementation**. The revised design resolves the
four clarification requests below. The architecture and two-function public
API are appropriate. This is design approval, not implementation, importer or
browser validation approval.

## Clarification requests resolved in revised design

1. Validate the selected timing evidence locally, in addition to calling the
   existing source envelope validator. `contracts/results/source.py` currently
   checks best starts but does not check worst starts. Reject booleans, negative
   timings, malformed pairs and non-finite values; also check generated/scaled
   timestamps and durations for finite representability. Missing values and
   nonpositive II retain explicit omission semantics. This need not change the
   shared validator or run the scheduler.
2. Preserve dependency evidence in imported slice args or the informational
   event as well as raw flow args. The official JSON parser passes V1 flows to
   `FlowTracker`, whose insertion currently retains only flow name/category,
   with a TODO for event args. Raw JSON flow args alone do not make evidence
   inspectable after import.
3. Specify event ordering and quantization-aware attachment validation. The
   importer binds `s` and enclosing `f` to the current top slice on their track.
   Slices must precede their binding events; equal-time flow origins must precede
   their ends. Include zero duration, equal starts and distinct original starts
   that quantize to the same nanosecond, including same-phase repetitions with
   subnanosecond II. Ordinary interval lane allocation in seconds alone cannot
   guarantee unambiguous attachment after timestamp conversion. Extra lanes are
   an acceptable presentation remedy without modifying model times. Any
   unsupported attachment must be omitted explicitly rather than misbound.
4. Clarify real-input expectations: independent read-only inspection confirms
   replay-r1 GQA, sum and GELU contain no periodic loops. Those artifacts exercise metadata-only
   behavior; they cannot establish GQA periodic timeline/flow coverage. A
   separate genuine GQA periodic artifact may establish that coverage if found.

The revised design now explicitly includes local timing/range checks, dependency
evidence in phase slice args, equal-time event ordering, extra lanes for
nanosecond-colliding starts and the GQA/sum/GELU metadata-only scope. No remaining
design blocker was identified. Importer tests remain a required implementation
acceptance gate for the flow feature, especially zero and subnanosecond timing.

## Independently inspected replay evidence

Directory: `C:/Users/AG/新建文件夹/tilesight-scan-101-20260911/incomplete-diagnosis/shuffle-r1-evidence/replay-r1`.
Read with PowerShell `Get-Content -Raw | ConvertFrom-Json`; no input modified.

| Artifact | Source status | Periodic loops | Native phase timings |
| --- | --- | ---: | ---: |
| `gemm.profile.json` | complete | 1 | 27 |
| `gqa.profile.json` | complete | 0 | 1812 |
| `sum.profile.json` | complete | 0 | 5 |
| `gelu.profile.json` | complete | 0 | 3 |

GEMM loop `periodic:84ff66f0e07bf0041ff7` is complete, with `iterations=128`,
18 phases, 16 dependencies, 18 best starts and 18 worst starts. This corroborates
periodic-data sufficiency for GEMM and the absence of scheduling evidence in
the other three named inputs.

## Contract checks and accepted design choices

`PeriodicLoopScheduleEvidence` serializes annotation/region identity,
`iterations`, phase latency, resource windows, dependencies, scenario-specific
II/starts/orders and search provenance. `CombinedResourceTimingEvidence`
distinguishes service duration from completion latency and carries owner and
offset. `PeriodicDependencyEvidence` supplies repetition distance directly.
The source HTML adapter deliberately selects best starts and loses dependency
details, so reading the validated payload directly is preferable to expanding
the common view model for this exporter.

One loop/scenario per file, bounded synthetic repetition, metadata-only native
latency, explicit failed/unsupported/missing statuses, model track names and
non-measured labeling preserve the evidence boundary. Loop repetition limits
must use the serialized schedule's `iterations`, not infer a trip count from
source expressions. No cost model, hardware queries, DAG construction, CLI
expansion or new runtime dependency is needed. Reusing report canonical JSON,
atomic publication and the exclusive target lock fits existing report behavior.

The proposed tests cover the core transformations and publication boundary.
Acceptance requires asserting imported `flow.slice_out` and `flow.slice_in`
identities, not only counts, and recording importer diagnostic statistics.
Importer verification and browser inspection remain separate claims. Include
flow evidence preservation and malformed worst-scenario evidence in focused
tests; run the existing report tests and isolated wheel smoke test once after
implementation.

## Official sources inspected

- [Perfetto external formats](https://perfetto.dev/docs/getting-started/other-formats)
- [Official JSON parser](https://github.com/google/perfetto/blob/main/src/trace_processor/importers/json/json_trace_parser.cc)
- [Official flow tracker](https://github.com/google/perfetto/blob/main/src/trace_processor/importers/common/flow_tracker.cc)
- [Official slice tracker](https://github.com/google/perfetto/blob/main/src/trace_processor/importers/common/slice_tracker.cc)

Source inspection supports the binding and argument limitations above; this
review has not run the trace processor or inspected the browser UI.

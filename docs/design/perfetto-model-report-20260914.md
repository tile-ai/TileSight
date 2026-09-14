# Perfetto model report design

Baseline: `474b45b1c8c027c8d722ebcc00cb7722a6d95fed`.
Worktree: `tilesight-for-tilelang-perfetto-20260914`; branch:
`feat/perfetto-model-report-20260914`. The dirty shuffle/dependency worktree is
outside this change; subsequent integration needs separate validation.

## Scope and data sufficiency

The source Python/get_tir pipeline already serializes official built-in H200
phase costs and periodic scheduling results in source profile v1. Inspected
GEMM evidence has 18 phases, 16 dependencies, best/worst starts and resource
windows. The specified GQA, sum and GELU artifacts have no periodic loops and
will yield metadata-only traces; GQA phase scheduling is not inferred from
finite native durations. The report layer need not query hardware, parse generated GPU code,
change costs, reconstruct a DAG, or run scheduling. HTML/CSV remain available.

Add `report/perfetto.py`, exported through `tilesight_for_tilelang.report`:
`build_perfetto_trace(payload, *, loop_id=None, scenario='best', iterations=4)`
returns a JSON-ready dictionary; `render_report_perfetto(payload, output, ...,
overwrite=False)` writes it with existing report atomic publication and lock.
Only source-profile dictionaries are supported. Other report schemas, live
models, and runtime reports raise ValueError. No CLI addition is needed for the
first usable release. Read the validated source payload directly: the existing
HTML timeline discards dependency and scenario evidence, so adding a parallel
fact cache to ReportViewModel would duplicate producer facts unnecessarily.

## Selection and missing evidence

One file contains one loop and one scenario. With multiple loops the caller must
provide annotation `loop_id`; unknown/ambiguous IDs are errors. With zero loops,
produce a metadata/status-only trace. `best` and `worst` select the matching II,
starts and resource orders; never fall back to another scenario. The requested
positive integer iteration count is capped at 32 and limited to the known loop
trip count when present. Indices 0..N-1 are synthetic repetitions, not actual
first iterations. Unknown/nonpositive II, missing starts or latency, unsupported
or failed results never acquire invented starts. Preserve omissions and source
status explicitly in metadata and an on-trace informational instant. Finite-only
native timings are metadata only, with no cumulative pseudo-timeline.

## Trace format and layout

Use Chrome Trace JSON with `traceEvents`, `displayTimeUnit: 'ns'` (display hint),
and versioned `tilesight` metadata. Event timestamps/durations are floating point
microseconds: multiply producer seconds by 1e6 without rounding or stretching.
Original seconds remain in event args. Perfetto stores nanosecond timestamps;
very short modeled phases can collapse to zero visually. Never inflate them.

Emit process/thread names with `M`, modeled completion intervals as `X` on phase
tracks, and resource service windows as separate `X` tracks. Phase start is
`start_s + k*II`; phase duration is `latency_s`. Resource start additionally adds
`offset_s`; duration is `service_time_s`, not phase latency. Greedy interval lane
allocation within each phase/resource group separates all overlapping intervals,
including overlap across repetitions. Tracks represent model concepts, not GPU
threads or measured utilization. Deterministic input sorting and numeric IDs,
canonical JSON, no wall-clock fields, yield repeatable output.

`args` include annotation/region/phase identity, repetition index, completion
semantics, status, resource owner and original source field path. Metadata keeps
the input digest, model architecture/revision, official scheduler callable,
selected II/orders, search completeness (`search_incomplete` if false, unknown
if absent), token-buffer constraints, assumptions and native latency summaries.
Only producer facts are attributed to source operations; phase IDs are not
presented as original Tile operations. Kernel totals have no timestamp or slice.

## Dependencies

Each serialized dependency connects source repetition k to target k+distance.
Only endpoints actually present in the finite window produce a flow; count
omitted boundary and missing-phase edges in metadata. Negative/noninteger
distance, duplicate phase/start IDs and unknown endpoints are invalid evidence
and raise ValueError. This is structural validation, not schedule validation.
Use Chrome `s`/`f` flow events with unique IDs and `bp: 'e'` target binding.
Attach the origin to the source phase slice and target to the target phase slice
at their starts; source completion time is carried explicitly in args. Perfetto
draws slice-to-slice arrows from the source slice completion. Validate attachment
against the official importer, especially same-time and zero-duration phases;
do not claim UI validation from JSON syntax checks. Keep evidence IDs and kinds
on flows and in source/target phase slice args: the current importer does not
retain flow-event args. All X slices precede their binding flow events at an
equal timestamp, and same-time s events precede f events. Lane allocation also
separates slices whose starts collapse to the same nanosecond on one track;
quantization only affects lane choice, never timestamps or durations. Test
zero-duration and sub-nanosecond repeated phases against the official importer.
Token buffers and resource order constraints are not dependency flows.

The existing source validator checks best starts but not worst starts. The
export adapter additionally validates every selected start, II, duration and
resource offset/service value as a finite nonnegative number (not bool), checks
the expanded and microsecond-converted values for finite representability, and
rejects values outside Perfetto's signed 64-bit nanosecond range. Keep these
format-specific checks local; do not broaden shared model contracts.

## Validation and handoff

Focused unit tests cover exact phase/resource times, scenario isolation,
cross-iteration flows, overlap lane separation, missing data, bounded windows,
deterministic bytes and protected output. Run existing report HTML/CSV and
boundary tests, then build/install a wheel into a temporary target and export.
Read real GEMM and warp-specialized GQA JSON from the external replay directory
without copying input artifacts into git; also cover finite-only sum/GELU.
Try the official Perfetto trace processor to check slice/flow counts, endpoint
attachment and import errors. Browser inspection is separate evidence and must
be reported honestly if unavailable. Record commands, results, limitations and
independent design/code review verdicts in docs/design and docs/validation.

References checked 2026-09-14:
- https://perfetto.dev/docs/getting-started/other-formats
- https://perfetto.dev/docs/getting-started/converting

Status: independent design review passed after four clarifications; implementation authorized.

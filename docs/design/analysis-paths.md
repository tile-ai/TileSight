# IR analysis paths

`analysis_path` selects model evidence. The CLI and example runner expose the
same choice as `--analysis-path`.

| Selection | Primary facts | Interpretation |
|---|---|---|
| `middle-ir` | Scheduled TIR before `LowerTileOp`; optional associated device-IR context | Compiler-transformed tile structure |
| `high-ir` | Builder-produced high-level TIR | Source-level computation intent |
| `auto` | One complete selected path | Middle first; high only after an eligible, recorded fallback reason |

Explicit acceptance runs do not use automatic fallback. A failure remains
visible for the selected path rather than being counted as that path's success
because another path completed.

The example runner permits `auto` only for model mode. Runtime, joint, and all
modes require an explicit path so that source preparation, measurement identity,
and recomputation cannot resolve to different paths implicitly.

## Shared preparation and separate evidence

Input identity includes source, builder parameters, specialization, target, and
supplied values. Preparation freezes the necessary inputs. The high path does
not require the middle path to supply its operations or dependencies. Common
interpretation components and TileSight integration can be shared without
changing this evidence boundary.

Middle analysis reads structured intermediate nodes. Later device-IR evidence
is supplementary: unreliable association or optional late-stage evidence must
not invalidate otherwise complete middle results. Optional device fallback
cannot manufacture missing workload or dependency semantics in the middle graph.

High analysis does not label inferred transport, capacity, or schedule behavior
as observed device lowering. Assumptions and selected path remain in the result.
Unknown data-dependent workload requires explicit input values; still unresolved
cases return a structured failure rather than a fabricated number.

## Runtime integration

Both paths participate through the same model and joint entry points. Joint
analysis retains the requested path's operations, workload, dependencies, and
execution organization. Collection and report infrastructure are shared, but
do not supply an alternative graph.

Source manifest, compile receipt, observation, and recomputation must agree on
the selected configuration. Missing or incompatible evidence can be reported,
but cannot be relabelled as adopted feedback. Actual validation status is in
the [current overview](../validation/current.md).

## Reporting and fallback

Path metadata includes request, selection, attempted paths, and reasons. The
chosen result is complete as one path; favorable fragments are not mixed across
paths. `auto` handles registered fallback conditions, not arbitrary exceptions,
malformed input, or identity failures. JSON, HTML, CSV, and Perfetto expose the
same selection; renderers do not alter graph structure or latency.

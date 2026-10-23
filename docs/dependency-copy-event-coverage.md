# Copy data-event coverage

## Scope and decision

The ordinary dependency pass consumes the selected structure and its access
descriptions, independently of workload and the legacy Program translation.
Once access overlap, participants, direction and iteration boundaries are
established, a copy contributes data events regardless of whether submission is
synchronous or asynchronous. This applies to the registered `copy`, `async_copy`
and `tma_copy` tile operations; it does not infer a mechanism from their names
beyond the central vocabulary's copy-family classification.

For RAW, the source transfer must complete before the consumer starts. For WAR,
the source read must finish before the conflicting write; whole-operation
completion is the current conservative approximation. WAW uses the existing
ordered-write rule. A target copy needs a start event, not proof that its own
submission is synchronous. Issue order remains separate and disjoint accesses
do not acquire completion edges merely because a copy is present.

These are required data-order constraints, not proof that the implementation
contains a corresponding wait or is race-free. Relations record
`constraint_basis=required_data_order`, `synchronization_validation=not_assessed`
and `observed_compiler_sync=false`. Source completion is explicitly whole-operation
completion, never return from an asynchronous submission instruction.

## Unchanged boundaries

- WS routing and barrier-driven role handoff are unchanged.
- Explicit synchronization interpretation and `opaque` handling are unchanged.
- Unresolved ordering, activation or iteration relationships remain reported.
- The agreed cross-loop shared WAW deferral remains in place.
- Other call families are not admitted by this copy-specific change.
- The default Program/latency path is not changed by this report-stage update.

## Validation

Native tests cover copy at source and target boundaries, serial and element
loops, RAW/WAR/WAW, all three registered copy forms, disjoint accesses,
copy-to-copy, pipeline metadata and preservation of explicit-sync diagnostics.
These are semantic-pass tests, not GPU synchronization correctness tests.

The previous full dependency scan recorded 98 cases and 293 candidates with
`scope_async_completion_unresolved`; every triggering call was `tl.tileop.copy`.
### Results (2026-10-23)

- Final native dependency suite: **155 passed**, 185.23 seconds. The final
  projection-specific subset has 32 tests (included in the 155, not additional).
- Abs smoke: two formerly pending copy candidates emitted; dependency coverage
  complete, with JSON/Markdown/HTML stage reports generated.
- Targeted scan: **98/98 completed**, 293.80 seconds, no execution failures.
  All **293** former `scope_async_completion_unresolved` candidates emitted.
  **65** cases changed from limited to complete; **33** retained other findings.
  The number and contents of all other candidates were unchanged.
- Structure and selection payloads match the prior scan after normalizing only
  unordered definition-table and protected-variable-list serialization. This
  ordering variability is recorded, not modified in this change.
- GEMM, GQA, GELU and Sum, plus the additional pipelined GEMM example, generated
  model JSON, HTML, CSV tables and valid Perfetto JSON. Entire `estimate` and
  `source_coverage` objects match a fresh same-environment run of the prior code.

| Main example | Before and after kernel estimate (microseconds) |
| --- | ---: |
| GEMM | 1399.525954538329 |
| GQA | 448.3431869327951 |
| GELU | 67.9701942857143 |
| Sum | 36.0492 |

These default-path results preserve existing semantic limitations: GEMM/GQA
still report represented-program coverage, not complete source semantics. The
separate new dependency stage still skips WS; GELU is complete and Sum retains
its conditional-access/projection findings. This change does not claim that
the staged dependency pass is already the default latency consumer.

Remaining diagnostic case counts within the 98-case subset overlap:

| Finding | Cases |
| --- | ---: |
| Data candidates not fully projected | 33 |
| Conditional access effects retained | 26 |
| Loop-exit footprint retained | 15 |
| Operation-internal guards retained | 3 |
| Deferred cross-loop shared WAW | 3 |
| Execution condition projection pending | 1 |
| Input contents not supplied | 1 |

No fixes to these remaining categories were made. This was a targeted rerun of
the 98 previously affected cases, not a fresh 273-case full-catalog scan.

### Evidence and reproduction

Remote evidence root on `tileops-jp`:

```text
/data/home/ang.gao/development/copy-data-events-20261023-TuNoiH/
  repo/                            isolated prior checkout plus this change
  dependency-regression-final.xml  155-test result
  focused-final-r3.xml              32-test subset
  smoke-abs/                       real TileOps elementwise entry
  examples-dependency/             separate staged reports
  examples-model/                  current default-path reports
  examples-model-before/           fresh prior-code default-path reports
  scan-copy98/                     frozen selection, run hashes and 98 results
```

The baseline is the frozen `coordinate-selection-20261023-r4/scan-repo` overlay
on adapter commit `55a333d03eea4560f784fa8c9a3782a900bb5ab4`.
TileOps: `ec7637d9bc886aceb861a4c99782ac9b42c614cf`; TileSight: `75428c41`.
Only `event_projection.py` changed in executable production code relative to
that overlay. Its SHA256 is
`4f5fadd3929b3f5d9e41eda1d4cdcf0df717877692d54e382fd9743bc7bedf0e`.
The final `test_dependency_projection.py` SHA256 is
`64d638b454024c70b778f3b7af337b91320391e6c19518be6f6a82855855f458`.
An initial extra test used a Python integer instead of an IR integer in call
annotations; only that fixture was corrected and the final suite rerun.

After activating the existing model environment, from the isolated repository:

```bash
PYTHONPATH=src:. CUDA_VISIBLE_DEVICES='' python -m pytest \
  tests/test_dependency*.py -q
PYTHONPATH=src:. CUDA_VISIBLE_DEVICES='' python examples/run.py all \
  --mode model --tilesight-source-root /path/to/TileSight \
  --output-dir /path/to/new-model-reports
```

For the staged entry add `--stop-after dependency`; this stops before latency
analysis. The exact 98 case IDs and scan command configuration are retained in
`scan-copy98/run.json`. No GPU execution or NCU recollection was performed.

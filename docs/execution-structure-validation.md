# Execution-structure pass: initial validation

Date: 2026-10-26. Scope: P1 structure normalization and its report interface.
This is not Pipeline inference, Program emission or new latency coverage.

## Running the pass

```bash
python examples/run.py all --mode model --stop-after execution-structure \
  --output-dir reports/execution-structure

python -m tools.tileops_cases.run coverage \
  --case abs-regcopy-bf16-67108864 --stop-after execution-structure \
  --jobs 1 --output reports/execution-structure-abs

python -m tools.tileops_cases.background start \
  --stop-after execution-structure --jobs 4 \
  --output reports/execution-structure-catalog
```

The Python API accepts `profile_request(..., stop_after="execution-structure")`.
The installed CLI accepts the same stop. TileLang lowering is required; this
stage does not load TileSight, execute GPU kernels or collect NCU observations.

Per-case bundles contain report.json, report.md and report.html. The new JSON
section is `execution_structure`, with the target tree, operation ownership,
execution domains, original retained subtrees, source mappings, selected
scenarios, local diagnostics and inherited context. Elapsed stage time is in
`passes.execution-structure`. Program readiness remains `not_assessed`.

## Native validation

| Check | Result |
| --- | --- |
| Initial P1 native tests | 12 passed, 0.33 s |
| P1 and existing structure/selection regression selection | 83 passed, 43.54 s |
| Final ownership correction, native P1 tests | 12 passed, 0.62 s |
| P1 examples: GEMM, GQA, GELU, Sum, pipelined GEMM | All reports generated |
| Full model example comparison against branch-exits r2 | All five estimates and source-coverage records unchanged |
| Abs catalog case via new staged runner | Report generated; element aggregation explicitly deferred |
| Independent code and frozen example-report review | Passed |

The test sets overlap and must not be added together. Native validation ran on
tileops-jp with CUDA_VISIBLE_DEVICES empty. The final source snapshot matches the
local product files byte-for-byte. Full model comparison ran before the final
P1-only ownership correction; the default model entry and all model consumers
are identical between those snapshots.

## Expected local limitations in the examples

- GEMM/GQA: WS candidates are recognized and retained. Automatic grouping,
  conversion to a common PipelineLoop and barrier inference have not run.
- Compiler-marked pipelined GEMM: its WS region is retained before role traversal.
- GELU/Sum/Abs: explicit element-loop aggregation is deferred. Original operations,
  execution domains and subtrees remain available; work is not multiplied here.
- Other retained coordinate/thread branches require a later reviewed target
  transformation. The first slice has zero expansion budget and does not choose
  one slot branch for all loop iterations.

These are documented boundaries of the initial P1 slice, not kernel-validity
findings. A completed stage with diagnostics is not a complete target program.

## Frozen full-catalog run

The final scan completed under:

```text
/data/home/ang.gao/development/execution-structure-p1-20261026-r2/full-execution-structure/
```

`run.json` fingerprints the overlaid product sources and frozen TileOps catalog;
`state.json` records worker completion; `coverage.json` and `coverage.md` record
case outcomes and report paths. The copied checkout's Git HEAD alone does not
identify the overlay. The worker exited with code 0 after 879.36 s; the coverage
runner recorded 871.77 s (approximately 14.5 minutes).

| Outcome | Cases |
| --- | ---: |
| Fixed catalog | 273 |
| P1 completed, with diagnostics | 248 |
| P1 completed, without diagnostics | 4 |
| Entry/capture did not complete | 21 |
| P1 execution failures | 0 |
| Report generation failures | 0 |

The 252 completed P1 reports are not latency successes. In particular, the 248
limited reports retain transformations that this initial slice has not performed.

Final independent review passed for all 252 P1 reports: 11,685 operation records
and 10,773 source-node mappings were checked against the selected input. Every
operation has exactly one valid owner, effective deferred status is consistent,
all downstream stages remain not_run, and JSON/HTML/Markdown bundles are present.
All 143 frozen source-file hashes match the run manifest. This audit did not
modify code or rerun the scan.

| Local P1 diagnostic | Affected cases |
| --- | ---: |
| Explicit element-loop aggregation pending | 200 |
| Coordinate-dependent branch transformation deferred | 18 |
| Thread partition transformation deferred | 20 |
| Compiler-marked WS conversion deferred | 27 |
| WS-candidate conversion deferred | 9 |
| Symbolic loop header retained | 8 |
| Pipeline body contains nested loops or deferred regions | 26 |

Diagnostic categories overlap and must not be added together. The next P1
design discussion should address explicit element-loop representation and retained
coordinate/thread branches. WS conversion remains intentionally out of scope.
Nested Pipeline diagnostics can be consequences of these deferred children;
they are not all independent loop-modeling defects. No scan-driven fixes were
made in this checkpoint.

The 21 pre-P1 outcomes comprise 14 multiple-device-kernel captures, one lowering
failure, two builder target errors (SM50 selected for cp.async), two builder
compilation failures, and two builders requiring a CUDA device in this CPU-only
run. They do not establish errors in the kernels themselves. Entry/build issues
remain outside this checkpoint's repair scope.

Other evidence:

```text
execution-structure-p1-20261026-r2/examples-p1/
execution-structure-p1-20261026-r2/smoke-abs/
execution-structure-p1-20261026-r1/examples-model/
branch-exits-20261026-r2/examples-model/  # unchanged-model comparison baseline
```

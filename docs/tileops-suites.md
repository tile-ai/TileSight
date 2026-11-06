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

For another workload on an existing implementation, add a case referencing its
`kernel_id`. For another implementation, register its original entry first,
then add the case. Kernel declarations cannot provide hidden parameter defaults;
cases cannot override source declarations. Supplied values and layouts belong
to the specific case, not just its Op name.

The shared loader expands references and validates symbols, inputs and builder
arguments. Listing, foreground workers and background scans use this same
configuration. Reports retain the expanded inputs and configuration hashes.
Unconfigured inventory entries cannot be referenced by runnable cases.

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

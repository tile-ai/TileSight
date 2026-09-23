# Fixed TileOps kernel cases

This suite validates real kernels from the TileOps high-performance operator
library. Cases are organized by **TileOps operator**; each row explicitly names
the kernel, configuration, and inputs. It does not reproduce arbitrary Op
dispatch or execute `Op.forward` to discover a kernel.

## Centralized inputs

| Location | Purpose |
|---|---|
| `cases.yaml` | Single case catalog: Op, kernel path/symbol, builder, parameters, input metadata and values |
| `snapshot.json` | Upstream revision, source hashes, license, and snapshot identity |
| `sources/src/tileops/` | Frozen upstream package with original relative paths |
| `sources/LICENSE`, `sources/pyproject.toml` | Upstream license and dependency declaration |
| `builders.py`, `inputs.py` | External construction adapters and deterministic input recipes |
| `run.py` | Catalog checks, isolated model runs, and CUPTI comparison |
| `ncu.py`, `batch.py` | NCU, joint analysis, and batch orchestration |

Upstream: `https://github.com/tile-ai/TileOPs.git`, revision
`ec7637d9bc886aceb861a4c99782ac9b42c614cf`, MIT License. The snapshot contains
317 files, including 315 in `src/tileops`. Do not edit its algorithm or change
the frozen table merely to improve reported coverage.

## List and check

From the repository root, with Python and PyYAML:

```bash
python -m tools.tileops_cases.run list
python -m tools.tileops_cases.run check
```

These commands do not import TileLang or execute GPU kernels. They expose the
operator-to-kernel mapping and validate the catalog/snapshot.

## Run a selected model case

Install this project, TileLang/TVM, Torch, and the pinned TileSight dependency.
Then select an exact case ID:

```bash
python -m tools.tileops_cases.run model --case gemm-ws-f16-8192 --analysis-path high-ir --tilesight-source-root /path/to/TileSight --output /tmp/tileops-gemm-high
python -m tools.tileops_cases.run model --case gemm-ws-f16-8192 --analysis-path middle-ir --tilesight-source-root /path/to/TileSight --output /tmp/tileops-gemm-middle
```

Other initial representative IDs include `gqa-ws-f16-s8192-h16-kv4-d128`,
`sum-simple-f16-8192x8192`, `gelu-regcopy-bf16-67108864`, and
`groupnorm-affine-f16-m8192-d256`. The case catalog, not a kernel name alone,
defines the parameters. Example-directory configurations are intentionally
separate and must not be treated as numerically identical.

Each case runs in an isolated process, preparing its builder and calling the
public model entry. Model subprocesses hide the GPU. Known static information
is used directly; `input_values` provides necessary concrete workload inputs.
Insufficient input is reported, not filled by executing the Op.

Output must be outside the source suite and use an empty directory. Model
artifacts include `kernel.tir.txt`, `profile.json`, `result.json`, `process.json`,
and `worker.log`. A failure is not converted to zero latency. Identity records
retain case, source snapshot, tool versions/hashes, and IR information.

## NCU, joint analysis, and CUPTI

Install the matching runtime package. A selected batch can run model, NCU,
joint, and CUPTI stages:

```bash
python -m tools.tileops_cases.batch \
  --case gelu-regcopy-bf16-67108864 \
  --output /tmp/tileops-gelu-batch \
  --tilesight-source-root /path/to/TileSight \
  --expected-uuid GPU-REPLACE-ME --ncu /path/to/ncu --nsys nsys
```

Use `--model-only` for model results without collection. Omit `--case` only
when deliberately requesting the full explicit catalog; this is not required
for ordinary delivery validation and does not imply all upstream kernels have
cases. Check each command's `--help` before combining optional flags.

A standalone CUPTI comparison requires a complete model result for the same
case and an available GPU:

```bash
python -m tools.tileops_cases.run cupti --case gemm-ws-f16-8192 --model /tmp/tileops-gemm-model --output /tmp/tileops-gemm-cupti --device 0 --expected-uuid GPU-REPLACE-ME --captures 20
```

Optional expected-clock flags check, but do not set, GPU clocks. NCU and CUPTI
durations remain distinct measurements with separately recorded replay/cache
conditions. Identity and single-target checks prevent unrelated launches from
being counted as the case. Unsupported observations can remain in independent
reports without being adopted by the joint model.

Batch `results.json/csv` records stage statuses, predictions, measurements, and
comparison results. Raw evidence is retained. Device/permission failures and
timeouts are not silently bypassed, and previous output is not overwritten.

## Coverage declarations

Publish supported **Op names** backed by successful kernel/case records. Count
an Op once even when multiple configurations pass; exclude `source_only` from
named-operator totals. A successful case does not prove every kernel or dispatch
variant of the Op. The public successful-case inventory and the complete internal
scan ledger serve different purposes. See [validation scope](../../docs/validation/current.md).

Historical source-audit paths inside `cases.yaml` remain immutable provenance.
Their retained documents are resolved by `provenance/index.json` after document
cleanup; this relocation does not change the case table or its hashes.

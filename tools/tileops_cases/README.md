# TileOps kernel cases

Real kernels from the [TileOps](https://github.com/tile-ai/TileOPs.git) operator
library, frozen at revision `ec7637d9bc886aceb861a4c99782ac9b42c614cf` (MIT
License) under `sources/`. Each case in `cases.yaml` names one kernel, its
builder arguments, and the inputs that steer its control flow. Cases never run
`Op.forward` or automatic dispatch. Do not edit the frozen sources or the case
table to improve coverage.

| File | Purpose |
|---|---|
| `cases.yaml` | Case catalog: operator, kernel, builder, arguments, inputs |
| `snapshot.json`, `sources/` | Frozen upstream sources with their hashes |
| `provenance/` | Audits behind the catalog (unmapped declarations, manifest resolution) |
| `core.py`, `builders.py`, `fixture_values.py` | Catalog validation and direct kernel construction |
| `run.py` | `list`, `check`, `model` and `coverage` commands |
| `coverage.csv` | Result of `coverage` for the current translator (see below) |

## Commands

From the repository root:

```bash
python -m tools.tileops_cases.run list                 # cases, no TileLang needed (PyYAML only)
python -m tools.tileops_cases.run check                # validate the catalog against the snapshot
python -m tools.tileops_cases.run model --case gemm-ws-f16-8192 --output out/gemm
python -m tools.tileops_cases.run coverage --output out/coverage --jobs 16
```

`model` and `coverage` need TileLang and TileSight (`--tilesight-source-root` or
`TILESIGHT_SOURCE_ROOT`). Every case is built and profiled in its own process
with the GPU hidden. Integer inputs, scalar parameters and declared tensor
contents (sequence offsets, block tables) are passed as bindings; nothing else
about the inputs is assumed. A case that cannot be modeled is recorded with its
refusal code, never as a time.

## Coverage

`coverage.csv` lists the status of all 273 cases with TileLang 0.1.14, TileSight
`75428c4` and the `H200_SXM` / `set_to_microbench` architecture: 148 complete,
119 refused, 6 failed while building the kernel (the builders need a CUDA build
of PyTorch, an SM80+ target object, or a compiler header the host lacks).

| Refusal | Cases | Typical construct |
|---|---:|---|
| `INDEX_UNSUPPORTED` | 45 | windowed (pooling, convolution) reads, data-dependent gathers, nested grid splits |
| `BRANCH_UNSUPPORTED` | 22 | branches on the CTA index or on data |
| `KERNEL_COUNT_UNSUPPORTED` | 14 | one source lowering to several device kernels |
| `PARALLEL_UNSUPPORTED` | 10 | per-thread state inside `T.Parallel`, conflicting writes |
| `OPERATION_UNSUPPORTED` | 10 | atomics, random numbers, tile `cumsum`, global-to-global copy |
| `GEMM_LAYOUT_UNSUPPORTED` | 8 | GEMM with transposed A (not expressible in TileSight's builder) |
| others | 10 | |

Estimates in the table are model output for regression tracking, not accuracy
claims.

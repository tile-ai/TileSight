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

`coverage.csv` lists the status of all 273 cases with TileLang 0.1.12, TileSight
`75428c4` and the `H200_SXM` / `set_to_microbench` architecture: 130 complete,
137 refused, six failed while building the kernel (2026-10-15, R1a).
The original baseline had 148 complete cases; structured-semantics checks reduced
that to 127 by rejecting 21 additional unsupported access/state projections.
R1a recovers the three fixed All, Any and CountNonzero edge-reduction cases
through proved lazy global-read domains, without changing any catalog inputs.
These are adapter boundaries, not declarations that those kernels are invalid.
See [validation](../../docs/validation.md) for review status and test scope.

| Refusal | Cases | Typical construct |
|---|---:|---|
| `ACCESS_REGION_UNSUPPORTED` | 23 | unproved partial, composite or broadcast access coverage |
| `INDEX_UNSUPPORTED` | 21 | unsupported index expressions and projections |
| `BRANCH_UNSUPPORTED` | 18 | unresolved conditional structure |
| `KERNEL_COUNT_UNSUPPORTED` | 14 | one source lowering to several device kernels |
| `TARGET_ACCESS_PREDICATE_UNSUPPORTED` | 13 | conditional access domains without a supported target projection |
| `EXPRESSION_DOMAIN_UNSUPPORTED` | 9 | expression guards outside the proved one-axis interval domain |
| `CALL_EFFECT_UNSUPPORTED` | 8 | reachable calls without supported effect interpretation |
| `PARALLEL_UNSUPPORTED` | 8 | unsupported parallel structure |
| `PARALLEL_STATE_UNSUPPORTED` | 6 | parallel private-state interpretation |
| `TARGET_STATE_VERSION_UNSUPPORTED` | 5 | state versions not preserved by the target operation |
| others | 12 | see the individual refusal records |

Estimates in the table are model output for regression tracking, not accuracy
claims.

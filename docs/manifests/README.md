# Manifest roles

Manifests are catalogs or identity records with defined consumers. Historical
experiment outputs are not all called manifests merely because they are JSON.

| Record | Authoritative location | Role |
|---|---|---|
| TileOps cases | `tools/tileops_cases/cases.yaml` | Operator, kernel, configuration, deterministic inputs |
| Upstream snapshot | `tools/tileops_cases/snapshot.json` | Revision, files, hashes, license |
| Source/runtime manifest | Generated per run | Identity and observation association |
| Generated semantic catalogs | Explicit generator output | Derived developer references, not historical support claims |
| Regression fixtures | `tests/fixtures/` | Fixed test inputs |
| Tool/experiment reference data | Respective `tools/data/` or `experiments/data/` | Retained comparisons |
| Validation results | Release attachment and `docs/validation/current.md` | Version-qualified outcomes |

Cases are centrally maintained; the source tree keeps upstream relative paths.
An operator count is deduplicated by named TileOps Op, with successful kernel
and case records as evidence. `source_only` is not a named operator.

Fixture relocation preserves bytes and updates executable readers. Immutable
case provenance remains unchanged; a relocation index identifies historical
paths without changing case identity. Comparative results retain their original
versions and scope.

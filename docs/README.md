# Design and validation documentation

User instructions belong with their entry points: [project README](../README.md),
[four examples](../examples/README.md), [runtime](../runtime/README.md), and
[TileOps cases](../tools/tileops_cases/README.md).

## Design

- [Architecture](design/architecture.md): components and information flow.
- [IR analysis paths](design/analysis-paths.md): independent middle/high analysis and fallback boundaries.
- [Data contracts](design/data-contracts.md): authoritative formats and identities.
- [Semantic mapping](design/semantic-mapping.md): operations, structure, quantities, and dependencies.
- [Runtime feedback](design/runtime-feedback.md): observations, adoption, and joint recomputation.
- [Reporting](design/reporting.md): shared diagnostics, tables, HTML, and Perfetto.

## Manifests and results

- [Manifest roles](manifests/README.md): catalogs, identities, and evidence.
- [Current validation overview](validation/current.md): version-qualified results.

Detailed case results are release attachments, not additional narrative pages.
Superseded plans, daily progress, and review conversations are not current design
documents. Historical files remain recoverable from Git; active fixtures live
with their consumers. No historical result is relabelled as a new release result.

Extended conceptual material is in the
[public technical documentation](https://github.com/superAngGao/tilelang4tilesight-doc).

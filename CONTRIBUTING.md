# Development

Install both packages in editable mode. Model integration additionally requires
the pinned TileLang/TileSight environment in the [README](README.md).

```bash
python -m pip install -e .
python -m pip install -e ./runtime
python -m pytest tests/test_refactor_documentation.py -q
```

## Ownership

- Shared formats and pure validation belong in `contracts/`.
- IR interpretation, workload, dependencies, and backend behavior belong in `model/`.
- Collection and feedback orchestration belong in `runtime/`.
- Diagnosis and rendering belong in `report/`; never fix latency in a renderer.
- Case selection and input recipes belong in `tools/tileops_cases/`.

Use operation and structural rules rather than kernel-name special cases.
Common interpretation changes must preserve representative examples on both
explicit paths. Runtime changes must preserve identity checks, rejected-feedback
visibility, and standalone reporting.

## Tests and evidence

Monitor current contracts, interpretation, public entries, and reports.
Dependency skips are not passes. Targeted tests are not release-wide evidence.
Do not update expected numbers to accommodate unexplained regressions.
Use fresh output directories and preserve raw observations and identity digests.
GPU collection is explicit; document and schema tests should not launch kernels.

## Documentation

Use formal English. User instructions live beside entry points. `docs/` contains
current designs, manifest references, and necessary result summaries. Retain
useful comparative evidence without publishing session diaries as designs.
Before relocating data, check executable consumers and preserve its bytes and
provenance.

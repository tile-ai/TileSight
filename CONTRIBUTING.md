# Development

```bash
python -m pip install -e .
export TILESIGHT_SOURCE_ROOT=/path/to/TileSight   # clean checkout at the pinned revision
python -m pytest tests
```

## Rules

- Translate structure, never kernel names: roles, rings, lanes and views come from
  the compiled IR. A new construct gets a general rule and a test.
- The adapter never prices anything. If TileSight cannot express a construct,
  refuse with a code and the missing fact; if an approximation is unavoidable,
  write it into the program notes.
- A lowering that fails is a refusal, not a fallback.
- Profiling runs no compiler: TileLang lowers the kernel, TileSight decides the
  rest (registers and residency included). `nvcc` belongs to NCU capture only.
- Do not change expected numbers in `tests/test_examples.py` to absorb an
  unexplained change; explain it first.
- After a translator change, rerun `python -m tools.tileops_cases.run coverage`
  and update `tools/tileops_cases/coverage.csv` together with the change.
- GPU collection is explicit (`examples/run.py --mode capture`); tests never
  launch kernels.

## Layout

| Module | Responsibility |
|---|---|
| `entry.py` | resolve a file, factory and specialization into one PrimFunc |
| `capture.py` | the one lowering, the planned snapshot and device launch facts |
| `translate.py` | planned IR to a neutral tile program |
| `emit.py` | neutral program to TileSight `KernelBuilder` calls |
| `residency.py` | resident CTAs per SM from TileSight's declared-storage checks |
| `backend.py` | the pinned TileSight checkout, analysis and resident-CTA composition |
| `api.py`, `cli.py` | `Profile`, the JSON payload, the command line |
| `diagnose.py`, `report.py` | diagnoses and report files |
| `ncu.py`, `driver.py`, `joint.py` | NCU capture and import, the capture driver, joint analysis |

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
- Model analysis may run TileLang lowering, but must not invoke device compilers
  such as `nvcc` or `ptxas`. Device compilation belongs to explicit runtime
  collection. Some catalog fixture builders currently enter JIT compilation;
  these are known entry-point failures, not evidence of a compiler-free scan.
- The adapter collects and interprets execution-environment evidence and uses
  TileSight's resource capabilities for residency estimation and composition.
  Declared-storage estimates are not final compiler register allocations.
- Do not change expected numbers in `tests/test_examples.py` to absorb an
  unexplained change; explain it first.
- After a translator change, rerun `python -m tools.tileops_cases.run coverage`
  and update `tools/tileops_cases/coverage.csv` together with the change.
- GPU collection is explicit (`examples/run.py --mode capture`); tests never
  launch kernels.

## Layout

The parser refactor and its review gates are described in
[Structured semantic analysis plan](docs/structured-semantics-plan.md).
The module layout below describes the current implementation, not the proposal.

| Module | Responsibility |
|---|---|
| `entry.py` | resolve a file, factory and specialization into one PrimFunc |
| `capture.py` | the one lowering, the planned snapshot and device launch facts |
| `translate.py` | thin orchestration of semantic interpretation and normalization; compatibility aliases reference the same implementation |
| `semantics/analyze.py` | recursive interpretation under shared expression, scope and participation contexts |
| `semantics/program.py` | normalize interpreted facts into the neutral program and verify target projection |
| `semantics/contracts.py` | shared neutral-program data structures |
| `semantics/structure.py` | statement tree and unevaluated source facts |
| `semantics/context.py` | shared expression evaluation for translation |
| `semantics/loops.py` | scoped private-scalar loop transitions and recurrence proofs |
| `semantics/operations.py` | reachable-call schemas, effects and arithmetic work rules |
| `semantics/accesses.py` | storage, access coverage and participation proofs |
| `semantics/provenance.py` | planned-IR occurrence references through semantic transformations |
| `semantics/collector.py` | ordered source events, barrier declarations and immutable transformation snapshots |
| `semantics/target.py` | copy-mechanism decisions and proved mapped-operand descriptors |
| `semantics/emission.py` | public Program relations, actual operation identities and report attribution |
| `semantics/protocols.py` | finite source-effect, pipeline-plan and boundary proofs; supplemental official dependencies, never a scheduler |
| `emit.py` | neutral program to TileSight `KernelBuilder` calls and one reusable emission artifact |
| `residency.py` | resident CTAs per SM from TileSight's declared-storage checks |
| `backend.py` | the pinned TileSight checkout, analysis and resident-CTA composition |
| `api.py`, `cli.py` | `Profile`, the JSON payload, the command line |
| `diagnose.py`, `report.py` | diagnoses and report files |
| `ncu.py`, `driver.py`, `joint.py` | NCU capture and import, the capture driver, joint analysis |

## Temporary development guards

Use the literal marker `dev_guard` for temporary migration and non-regression
checks introduced during development:

- Test functions: `test_dev_guard_<behavior>`.
- Helper functions and fixtures: `dev_guard_<purpose>`.
- Test files: `tests/dev_guards/test_dev_guard_<area>.py`.
- Supporting files remain under `tests/dev_guards/`; production code must not
  import this directory or depend on its checks.

Each guard must have a docstring identifying its purpose, the development step
it protects, and the condition for removal or promotion to a permanent test.
Existing temporary checks must adopt this convention when identified; do not
rename permanent tests merely because they prevent regressions.

Before release, search for `dev_guard` and review every result. Remove obsolete
guards, promote useful behavior checks into the regular test suite, or explicitly
retain a guard with a reason. Promotion removes the temporary prefix and moves
the test out of `tests/dev_guards/`. Never bulk-delete by name alone. Production
input validation, semantic completeness checks, and permanent regression tests
are not temporary guards and must remain enabled.

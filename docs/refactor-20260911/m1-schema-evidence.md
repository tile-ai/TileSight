# M1 vNext schema / validation / codec evidence

Baseline: `2357b769`. Worktree: `tilesight-for-tilelang-refactor-20260911`.
This record covers the schema worker's implementation and CPU verification;
the parent task owns the final M1 review and the rest of the contracts migration.

## Implemented ownership

| Owner | Contents |
| --- | --- |
| `contracts/schema/common.py` | Shared guards, immutable cloning, annotation validation, identities, `PostconditionReport`, version and two cross-domain aliases |
| `contracts/schema/semantic.py` | 22 semantic dataclasses, their aliases and local literal guards |
| `contracts/schema/physical.py` | 18 physical dataclasses and physical aliases |
| `contracts/schema/graph.py` | 25 derived-evidence / candidate / hint / resolved-graph dataclasses and local guards |
| `contracts/schema/bundle.py` | `AnalysisPlanBundle`, with unchanged digest computation |
| `contracts/schema/validation.py` | Pure semantic, topology, layer-separation and physical-completeness checks |
| `contracts/relations.py` | Original semantic-order module, unchanged |
| `contracts/codec/vnext.py` | Original `_encode` / `_decode` and explicit registry of 67 schema types plus `Diagnostic` and `FactSource` |
| `model/validation/resolution.py` | Original `_validate_resolution_references`, including all projector calls |
| `model/validation/bundle.py` | Original graph completeness, bundle validation and require-valid entrypoints |
| `model/codec.py` | Original strict public encode/decode entrypoints |

`vnext_schema.py` forwards the original contract objects and lazily resolves the
four model validator functions. Its original 104-item `__all__` is unchanged.
All original private schema definitions remain accessible, including `_error`,
`_validate_resolution_references` and the unexported-but-used
`physical_group_coverage_signature`. `vnext_codec.py` forwards its original
public and private codec functions to their canonical owners. `semantic_order.py`
aliases `contracts.relations` as the same module object.

`tools/refactor/migrate_vnext.py` reads the baseline revision and emits reviewable
`apply_patch` chunks. It does not write files itself. All implementation edits
were applied through `apply_patch`. Its output is explicitly UTF-8 to support
the workspace path on Windows.

No fixture, historical manifest, numeric algorithm, main checkout or remote was
changed by this worker. An initial terminal-encoding failure created 13 generated
files in a malformed sibling path; those exact files and their empty directories
were removed before verification. The original schema was untouched by that
failed attempt.

## Verification results

Executed from the worktree root:

```powershell
python -X utf8 tools\refactor\check_baseline.py --with-gqa
```

PASS: all eight frozen oracle groups (`call_descriptors`, `finite_pipeline`,
`handler_registrations`, `minimal_bundle`, `reports`, `semantic_surfaces`,
`synchronization`, `typed_copy`) and strict roundtrip of the captured GQA graph.
The command was rerun after adding the regression tests and passed again.

```powershell
python -m pytest -q tests\test_refactor_vnext_contracts.py
```

PASS: **3 tests and 69 subtests**. These cover:

- 67 schema type identities plus two core type identities; runtime
  `get_type_hints` for each registry type; legacy private helper identity;
  same-module relations and same-function public codec forwarding.
- Fresh-process imports of the pure codec, bundle and legacy schema facade
  without loading model, resolver, extractor, TileLang, TVM or TileSight.
- A structurally decodable bundle whose resolved graph drops its phases:
  `decode(..., validate=False)` still works, while public encode and default
  decode both reject it through complete model postconditions.

An additional read-only AST comparison matched all **100 original class and
function definitions** against their new owners, ignoring line locations and
normalizing only relocated local imports. Bodies and decorators were equal.
The original 104-item `__all__` was compared directly with `git show` baseline
source, including order. `git diff --check` reported no whitespace errors.

```powershell
python -m pytest -q tests\test_vnext_phase0_contracts.py tests\test_typed_copy_conversion.py tests\test_source_report_rendering.py tests\test_semantic_order.py
```

Result: **110 passed, 5 skipped, 10 subtests passed, 3 failed**. All three failures
were then reproduced with the original baseline production modules, using the
in-memory loader below. They are not attributed to this migration:

| Exact test | Baseline and migrated result |
| --- | --- |
| `VNextPhase0PostconditionTest::test_access_predicate_reference_is_global_and_encoder_enforced` | `KeyError: 'expr:does-not-exist'` from `SemanticValueIndex.children` |
| `VNextPhase0PostconditionTest::test_expression_graph_requires_typed_roots_and_is_acyclic` | `ValueError: unresolved expression node 'expr:index'` from `SourceSemanticIndex` |
| `Phase0FixtureManifestTest::test_manifest_paths_and_digests_are_immutable` | Existing manifest hash mismatch: actual `0d5577f9c16b4f67672386cce5c86edd5f281b39017321fd66293cdfcb07c3bd`, expected `1be81cc3e100e788171d7761a0b94fe1d602d41aabb3d6495b8c85766eb59a7e` |

No baseline behavior or fixture was altered to make these failures pass.

## Read-only baseline reproduction

The loader is also available as `tools/refactor/run_frozen_tests.py`. This exact
command was run after extracting the reusable tool and again reproduced all
three failures:

```powershell
python -X utf8 tools\refactor\run_frozen_tests.py -- pytest -q tests\test_vnext_phase0_contracts.py::VNextPhase0PostconditionTest::test_access_predicate_reference_is_global_and_encoder_enforced tests\test_vnext_phase0_contracts.py::VNextPhase0PostconditionTest::test_expression_graph_requires_typed_roots_and_is_acyclic tests\test_vnext_phase0_contracts.py::Phase0FixtureManifestTest::test_manifest_paths_and_digests_are_immutable --tb=short
```

The fixed baseline cannot be changed by a CLI option. Missing baseline package
modules raise an import error rather than falling through to current production
source. The reusable tool also populates Python's in-memory line cache so
tracebacks show frozen source. Tests which explicitly open source files still
read the current worktree; use this tool for runtime behavior, not filesystem
ownership or source-inventory assertions. Tests, fixtures and external libraries
are not substituted by this loader.

This exact PowerShell command was executed and returned the same three failures.
The finder resolves every `tilesight_for_tilelang` module from Git revision
`2357b769` into memory, before the normal filesystem importer. It does not reset,
replace or write production source. Tests and immutable fixtures are read from
the worktree. Traceback source display may show current file lines because the
synthetic modules deliberately retain their historical filesystem origins.

```powershell
@'
import importlib.abc, importlib.util, pathlib, subprocess, sys
sys.dont_write_bytecode = True
root = pathlib.Path.cwd()
paths = subprocess.check_output([
    'git', 'ls-tree', '-r', '--name-only', '2357b769',
    'src/tilesight_for_tilelang',
]).decode().splitlines()
modules = {}
for path in paths:
    if not path.endswith('.py'):
        continue
    name = path[len('src/'):].replace('/', '.')[:-3]
    package = name.endswith('.__init__')
    if package:
        name = name[:-9]
    modules[name] = (path, package)

class Baseline(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in modules:
            return None
        filename, package = modules[fullname]
        return importlib.util.spec_from_loader(
            fullname, self, origin=str(root / filename), is_package=package,
        )

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        filename, package = modules[module.__name__]
        module.__file__ = str(root / filename)
        if package:
            module.__path__ = [str((root / filename).parent)]
        source = subprocess.check_output([
            'git', 'show', '2357b769:' + filename,
        ]).decode('utf-8')
        exec(compile(source, module.__file__, 'exec'), module.__dict__)

sys.meta_path.insert(0, Baseline())
import pytest
raise SystemExit(pytest.main([
    '-q',
    'tests/test_vnext_phase0_contracts.py::VNextPhase0PostconditionTest::test_access_predicate_reference_is_global_and_encoder_enforced',
    'tests/test_vnext_phase0_contracts.py::VNextPhase0PostconditionTest::test_expression_graph_requires_typed_roots_and_is_acyclic',
    'tests/test_vnext_phase0_contracts.py::Phase0FixtureManifestTest::test_manifest_paths_and_digests_are_immutable',
    '--tb=short',
]))
'@ | python -X utf8 -
```

## Remaining review scope

The parent task should check catalog symbol/path discovery and coverage scanner
ownership after the complete M1 migration. Historical strings still resolve
through the schema facade, but scanners which inspect source ownership may need
updated canonical paths. This worker did not modify catalog manifests or scans.

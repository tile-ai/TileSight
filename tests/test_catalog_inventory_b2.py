from __future__ import annotations

import ast
import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tests.catalog_inventory_session_fixture import real_source_inventory_result
from tilesight_for_tilelang.catalog import build_stage_a_catalog
from tilesight_for_tilelang.catalog.inventory import (
    InventoryContext,
    ObservationKind,
    ScanCompleteness,
)
from tilesight_for_tilelang.catalog.inventory.scanners import (
    DeclaredSymbolProjectorScanner,
    LegacyReferenceScanner,
    ProductionDiagnosticScanner,
    TestDiagnosticExpectationScanner,
    UpstreamSourceLocatorScanner,
)
from tilesight_for_tilelang.catalog.inventory.scanners._python_ast import (
    LexicalBindingIndex,
)
from tilesight_for_tilelang.catalog.inventory.scanners.upstream_locators import (
    _cpp_symbol_anchors,
)
from tilesight_for_tilelang.catalog.types import SourceLocator

_ADAPTER_REVISION = "1" * 40
_PINNED_TILELANG_REVISION = "2d63708c8ad57196051c4636a1167c5453c73a48"


def _context(
    *,
    source_root: Path | None = None,
    tests_root: Path | None = None,
    tilelang_root: Path | None = None,
) -> InventoryContext:
    return InventoryContext(
        REPO_ROOT.resolve(),
        (source_root or REPO_ROOT / "src" / "tilesight_for_tilelang").resolve(),
        (tests_root or REPO_ROOT / "tests").resolve(),
        build_stage_a_catalog(),
        _ADAPTER_REVISION,
        "tilelang-v0.1.12-sm90a-v1",
        "sm_90a",
        tilelang_source_root=tilelang_root.resolve() if tilelang_root else None,
    )


def _payload(observation):
    return dict(observation.normalized_payload)


def _catalog_locators() -> tuple[SourceLocator, ...]:
    catalog = build_stage_a_catalog()
    return tuple(
        sorted(
            {
                locator
                for item in (*catalog.surfaces(), *catalog.relations())
                for locator in item.authority_refs
                if locator.repository == "tile-ai/tilelang"
            },
            key=lambda item: (item.relative_path, item.symbol),
        )
    )


def _write_synthetic_tilelang_root(root: Path) -> None:
    by_path: dict[str, list[SourceLocator]] = {}
    for locator in _catalog_locators():
        by_path.setdefault(locator.relative_path, []).append(locator)
    for relative_path, locators in by_path.items():
        source = root / relative_path
        source.parent.mkdir(parents=True, exist_ok=True)
        if relative_path.endswith(".py"):
            text = "\n".join(
                f"def {locator.symbol}():\n    pass\n" for locator in locators
            )
        else:
            cpp_anchors: list[str] = []
            for locator in locators:
                if locator.symbol.startswith("TIR_REGISTER_TL_TILE_OP"):
                    cpp_anchors.append(locator.symbol)
                elif locator.symbol.startswith("TVM_REGISTER_OP"):
                    op = locator.symbol.split('"', 2)[1]
                    cpp_anchors.append(
                        f'TVM_REGISTER_OP("{op}")'
                        '.set_attr<OpBuilderFunc>("TLOpBuilder", nullptr);'
                    )
                elif locator.symbol == "__launch_bounds__ rendering":
                    cpp_anchors.append(
                        'void render() { stream << " __launch_bounds__("; }'
                    )
                else:
                    for group in locator.symbol.split("/"):
                        tokens = [
                            token
                            for token in group.split()
                            if token not in {"lowering", "rendering"}
                        ]
                        cpp_anchors.append("_".join(tokens))
            text = "\n".join(cpp_anchors)
        source.write_text(text, encoding="utf-8")


class DiagnosticInventoryTest(unittest.TestCase):
    def test_conditional_class_alias_write_preserves_each_target_fallback(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_conditional_class_alias_write_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "def ordinary(*args): pass\n"
                "class C:\n"
                "    factory = Diagnostic\n"
                "class D:\n"
                "    factory = Diagnostic\n"
                "Alias = C if FLAG else D\n"
                "Alias.factory = ordinary\n"
                "C.factory('X', 'error', 'c')\n"
                "D.factory('Y', 'error', 'd')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )

        payloads = [_payload(item) for item in result.observations]
        self.assertEqual({item["line"] for item in payloads}, {9, 10})
        self.assertTrue(
            all(item["evidence_status"] == "unresolved" for item in payloads)
        )

    def test_classmethod_alias_and_shadowing_use_binding_provenance(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_classmethod_decorator_provenance_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "alias.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "cm = classmethod\n"
                "class Worker:\n"
                "    @cm\n"
                "    def invoke(cls, factory):\n"
                "        factory('X', 'error', 'alias')\n"
                "Worker.invoke(Diagnostic)\n",
                encoding="utf-8",
            )
            (source_root / "shadow.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "def classmethod(fn): return fn\n"
                "class Worker:\n"
                "    @classmethod\n"
                "    def invoke(cls, factory):\n"
                "        cls('Y', 'error', 'shadow')\n"
                "Worker.invoke(Diagnostic)\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )

        observations = {
            (Path(item.evidence[0].path).name, _payload(item)["line"])
            for item in result.observations
        }
        self.assertEqual(
            observations,
            {
                ("alias.py", 6),
                ("shadow.py", 6),
            },
        )

    def test_conditional_definition_marks_expression_provenance_incomplete(self):
        tree = ast.parse(
            "from tilesight_for_tilelang.models import Diagnostic\n"
            "if FLAG:\n"
            "    factory = Diagnostic\n"
            "factory('X', 'error', 'x')\n"
        )
        call = next(node for node in ast.walk(tree) if type(node) is ast.Call)
        provenance = LexicalBindingIndex("fixture", tree).expression_provenance(
            call.func,
            call.func,
        )
        self.assertEqual(
            provenance.symbols,
            ("tilesight_for_tilelang.models.Diagnostic",),
        )
        self.assertFalse(provenance.complete)

    def test_exhaustive_container_slot_writes_kill_predecessor_value(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_container_slot_frontier_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "def ordinary(*args): pass\n"
                "box = [Diagnostic]\n"
                "if FLAG:\n"
                "    box[0] = ordinary\n"
                "else:\n"
                "    box[0] = ordinary\n"
                "box[0]('X', 'error', 'not diagnostic')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )

        self.assertFalse(result.observations)

    def test_production_and_test_evidence_are_separate_and_critical_codes_close(self):
        catalog = build_stage_a_catalog()
        production = real_source_inventory_result("builtin.production_diagnostics")
        expectations = real_source_inventory_result(
            "builtin.test_diagnostic_expectations"
        )
        self.assertIs(production.run.completeness, ScanCompleteness.COMPLETE)
        self.assertIs(expectations.run.completeness, ScanCompleteness.COMPLETE)
        self.assertTrue(production.observations)
        self.assertTrue(expectations.observations)
        self.assertEqual(
            {_payload(item)["evidence_role"] for item in production.observations},
            {"production_emission"},
        )
        self.assertEqual(
            {_payload(item)["evidence_role"] for item in expectations.observations},
            {"test_expectation"},
        )
        self.assertTrue(
            all(
                item.evidence[0].path.startswith("src/")
                for item in production.observations
            )
        )
        self.assertTrue(
            all(
                item.evidence[0].path.startswith("tests/")
                for item in expectations.observations
            )
        )

        resolved = {
            _payload(item)["code"]
            for item in production.observations
            if _payload(item)["evidence_status"] == "resolved"
        }
        owners: dict[str, list[str]] = {}
        for rule in catalog.rules():
            for code in rule.diagnostic_codes:
                owners.setdefault(code, []).append(rule.id)
        self.assertTrue(owners)
        self.assertTrue(all(len(rule_ids) == 1 for rule_ids in owners.values()))
        self.assertEqual(set(owners) - resolved, set())

        error_debt = {
            _payload(item)["code"]
            for item in production.observations
            if _payload(item)["evidence_status"] == "resolved"
            and _payload(item)["severity"] == "error"
            and _payload(item)["code"] not in owners
        }
        self.assertTrue(error_debt)
        expected_codes = {_payload(item)["code"] for item in expectations.observations}
        self.assertIn("FIXTURE_ERROR", expected_codes - resolved)

    def test_dynamic_diagnostic_forms_are_unresolved_not_evaluated(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_dynamic_diagnostics_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "import tilesight_for_tilelang.models as models\n"
                "def custom_factory(code):\n"
                "    return Diagnostic(code, 'error', 'dynamic')\n"
                "def invoke(factory_parameter):\n"
                "    return factory_parameter('PARAMETER_FACTORY', 'error', 'dynamic')\n"
                "def outer():\n"
                "    def closure_factory(code):\n"
                "        return Diagnostic(code, 'error', 'dynamic')\n"
                "    return closure_factory('CLOSURE_FACTORY')\n"
                "factory = Diagnostic\n"
                "factories = {'main': Diagnostic}\n"
                "Diagnostic(f'DYNAMIC_{1}', 'error', 'dynamic')\n"
                "factory('ALIASED_FACTORY', 'error', 'dynamic')\n"
                "custom_factory('UNREGISTERED_FACTORY')\n"
                "factories['main']('CONTAINER_FACTORY', 'error', 'dynamic')\n"
                "getattr(models, 'Diagnostic')('REFLECTIVE_FACTORY', 'error', 'dynamic')\n"
                "invoke(Diagnostic)\n"
                "outer()\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        self.assertIs(result.run.completeness, ScanCompleteness.COMPLETE)
        self.assertIn("INV_EVIDENCE_UNRESOLVED", result.run.diagnostic_codes)
        unresolved_reasons = {
            _payload(item)["reason"]
            for item in result.observations
            if _payload(item)["evidence_status"] == "unresolved"
        }
        self.assertTrue(
            {
                "dynamic_code",
                "factory_alias_assignment",
                "unregistered_factory",
                "container_factory_lookup",
                "reflective_factory_lookup",
                "parameter_callable",
            }.issubset(unresolved_reasons)
        )
        self.assertGreaterEqual(
            sum(
                _payload(item)["reason"] == "unregistered_factory"
                for item in result.observations
            ),
            2,
        )

    def test_diagnostic_bindings_are_scope_aware_and_names_are_not_literals(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_scoped_diagnostics_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'VARIABLE_CODE'\n"
                "Diagnostic(CODE, 'error', 'must stay unresolved')\n"
                "def emit():\n"
                "    from tilesight_for_tilelang.models import Diagnostic as LocalDiagnostic\n"
                "    LocalDiagnostic('LOCAL_IMPORT', 'error', 'resolved')\n"
                "    alias = LocalDiagnostic\n"
                "    return alias('LOCAL_ALIAS', 'error', 'unresolved')\n"
                "def late_assignment():\n"
                "    Diagnostic('LATE_ASSIGNMENT', 'error', 'unresolved')\n"
                "    Diagnostic = lambda *args: None\n"
                "def late_import():\n"
                "    LocalDiagnostic('LATE_IMPORT', 'error', 'unresolved')\n"
                "    from tilesight_for_tilelang.models import Diagnostic as LocalDiagnostic\n"
                "def late_alias():\n"
                "    alias('LATE_ALIAS', 'error', 'unresolved')\n"
                "    alias = Diagnostic\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        payloads = [_payload(item) for item in result.observations]
        self.assertEqual(len(payloads), 3)
        self.assertIn(
            {
                "code": None,
                "column": 0,
                "evidence_role": "production_emission",
                "evidence_status": "unresolved",
                "factory_symbol": "tilesight_for_tilelang.models.Diagnostic",
                "line": 3,
                "reason": "dynamic_code",
                "severity": "error",
            },
            payloads,
        )
        self.assertTrue(
            any(
                item["code"] == "LOCAL_IMPORT" and item["evidence_status"] == "resolved"
                for item in payloads
            )
        )
        self.assertFalse(any(item["line"] in {10, 13, 16} for item in payloads))
        self.assertTrue(
            any(
                item["reason"] == "factory_alias_assignment"
                and item["evidence_status"] == "unresolved"
                for item in payloads
            )
        )

    def test_comprehension_target_shadows_diagnostic_factory(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_comprehension_diagnostic_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "factories = [lambda *args: None]\n"
                "values = [Diagnostic('COMPREHENSION_SHADOW', 'error', 'x') "
                "for Diagnostic in factories]\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        self.assertEqual(result.observations, ())

    def test_walrus_global_and_nonlocal_binding_owners_are_respected(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_binding_owners_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "fake = lambda *args: None\n"
                "def walrus_emit(items):\n"
                "    [(Diagnostic := fake) for item in items]\n"
                "    Diagnostic('WALRUS', 'error', 'unresolved')\n"
                "def global_emit():\n"
                "    global Diagnostic\n"
                "    Diagnostic('GLOBAL_DIRECT', 'error', 'resolved')\n"
                "def outer():\n"
                "    alias = Diagnostic\n"
                "    def inner():\n"
                "        nonlocal alias\n"
                "        return alias('NONLOCAL_ALIAS', 'error', 'unresolved')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        payloads = [_payload(item) for item in result.observations]
        self.assertEqual(len(payloads), 2)
        by_line = {item["line"]: item for item in payloads}
        self.assertEqual(by_line[8]["evidence_status"], "resolved")
        self.assertEqual(by_line[8]["code"], "GLOBAL_DIRECT")
        self.assertEqual(by_line[13]["evidence_status"], "unresolved")
        self.assertEqual(by_line[13]["reason"], "factory_alias_assignment")

    def test_dynamic_alias_code_and_runtime_only_bindings_fail_closed(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_runtime_bindings_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "factory = Diagnostic\n"
                "factory(CODE, 'error', 'unresolved')\n"
                "class Scope:\n"
                "    from tilesight_for_tilelang.models import Diagnostic as ClassDiagnostic\n"
                "    via_lambda = lambda: ClassDiagnostic('CLASS_LAMBDA', 'error', 'x')\n"
                "    via_comp = [ClassDiagnostic('CLASS_COMP', 'error', 'x') for _ in ()]\n"
                "def install():\n"
                "    global RuntimeDiagnostic\n"
                "    from tilesight_for_tilelang.models import Diagnostic as RuntimeDiagnostic\n"
                "def use_runtime():\n"
                "    RuntimeDiagnostic('RUNTIME_ONLY', 'error', 'must not resolve')\n"
                "def delete_shadow():\n"
                "    Diagnostic('DELETE_SHADOW', 'error', 'unresolved')\n"
                "    del Diagnostic\n"
                "def match_shadow(value):\n"
                "    Diagnostic('MATCH_SHADOW', 'error', 'unresolved')\n"
                "    match value:\n"
                "        case Diagnostic:\n"
                "            pass\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        payloads = [_payload(item) for item in result.observations]
        self.assertEqual(len(payloads), 1)
        by_line = {item["line"]: item for item in payloads}
        self.assertEqual(by_line[4]["reason"], "factory_alias_assignment+dynamic_code")
        self.assertNotIn(7, by_line)
        self.assertNotIn(8, by_line)
        self.assertNotIn(13, by_line)
        self.assertNotIn(15, by_line)
        self.assertNotIn(18, by_line)

    def test_all_identified_indirect_factories_preserve_dynamic_code(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_dynamic_factory_code_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "import tilesight_for_tilelang.models as models\n"
                "CODE = 'DYNAMIC'\n"
                "FACTORIES = {'x': Diagnostic}\n"
                "base = Diagnostic\n"
                "indirect = base\n"
                "def parameter_case(factory):\n"
                "    factory(CODE, 'error', 'x')\n"
                "def helper(code):\n"
                "    return Diagnostic(code, 'error', 'x')\n"
                "FACTORIES['x'](CODE, 'error', 'x')\n"
                "getattr(models, 'Diagnostic')(CODE, 'error', 'x')\n"
                "indirect(CODE, 'error', 'x')\n"
                "helper(CODE)\n"
                "parameter_case(Diagnostic)\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        reasons = {_payload(item)["reason"] for item in result.observations}
        self.assertTrue(
            {
                "parameter_callable+dynamic_code",
                "container_factory_lookup+dynamic_code",
                "reflective_factory_lookup+dynamic_code",
                "factory_alias_assignment+dynamic_code",
                "unregistered_factory+dynamic_code",
            }.issubset(reasons)
        )

    def test_ordinary_dynamic_callables_are_not_diagnostic_emissions(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_ordinary_callables_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "def ordinary(value=None):\n"
                "    return value\n"
                "callback = ordinary\n"
                "callback(1)\n"
                "def invoke(fn):\n"
                "    return fn()\n"
                "invoke(ordinary)\n"
                "callbacks = {'main': ordinary}\n"
                "callbacks['main']()\n"
                "class Holder:\n"
                "    method = ordinary\n"
                "holder = Holder()\n"
                "getattr(holder, 'method')()\n"
                "(lambda value: value)(1)\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        self.assertIs(result.run.completeness, ScanCompleteness.COMPLETE)
        self.assertEqual(result.observations, ())

    def test_attribute_factory_alias_across_methods_is_preserved_unresolved(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_attribute_factory_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "class Emitter:\n"
                "    def __init__(self):\n"
                "        self.factory = Diagnostic\n"
                "    def emit(self):\n"
                "        return self.factory(CODE, 'error', 'unresolved')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        self.assertIs(result.run.completeness, ScanCompleteness.COMPLETE)
        self.assertIn("INV_EVIDENCE_UNRESOLVED", result.run.diagnostic_codes)
        self.assertEqual(len(result.observations), 1)
        payload = _payload(result.observations[0])
        self.assertEqual(payload["evidence_status"], "unresolved")
        self.assertEqual(payload["reason"], "attribute_factory_alias+dynamic_code")
        self.assertIsNone(payload["code"])

    def test_attribute_factory_candidates_follow_aliases_and_unordered_methods(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_attribute_candidates_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "class AliasChain:\n"
                "    def setup(self):\n"
                "        self.a = Diagnostic\n"
                "        self.b = self.a\n"
                "    def emit(self):\n"
                "        self.b(CODE, 'error', 'alias')\n"
                "class Rebound:\n"
                "    def install(self):\n"
                "        self.factory = Diagnostic\n"
                "    def overwrite(self):\n"
                "        self.factory = lambda *args: None\n"
                "    def emit(self):\n"
                "        self.factory(CODE, 'error', 'unordered')\n"
                "class ClassReceiver:\n"
                "    @classmethod\n"
                "    def install(cls):\n"
                "        cls.factory = Diagnostic\n"
                "    def emit(self):\n"
                "        self.factory(CODE, 'error', 'receiver')\n"
                "class Ordinary:\n"
                "    def method(self):\n"
                "        return None\n"
                "    def emit(self):\n"
                "        self.method()\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        payloads = [_payload(item) for item in result.observations]
        self.assertEqual(len(payloads), 3)
        self.assertEqual(
            {item["line"] for item in payloads},
            {8, 15, 21},
        )
        self.assertTrue(
            all(
                item["reason"] == "attribute_factory_alias+dynamic_code"
                for item in payloads
            )
        )

    def test_attribute_candidates_respect_override_direction_and_class_identity(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_attribute_isolation_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "class LocalOverride:\n"
                "    def install(self):\n"
                "        self.factory = Diagnostic\n"
                "    def emit(self):\n"
                "        self.factory = lambda *args: None\n"
                "        self.factory(CODE, 'error', 'not diagnostic')\n"
                "class InstanceToClass:\n"
                "    def install(self):\n"
                "        self.factory = Diagnostic\n"
                "    @classmethod\n"
                "    def emit(cls):\n"
                "        cls.factory(CODE, 'error', 'not visible')\n"
                "class Repeated:\n"
                "    def install(self):\n"
                "        self.factory = Diagnostic\n"
                "class Repeated:\n"
                "    def emit(self):\n"
                "        self.factory(CODE, 'error', 'different class')\n"
                "class OverrideBase:\n"
                "    factory = Diagnostic\n"
                "class OverrideChild(OverrideBase):\n"
                "    factory = lambda *args: None\n"
                "    def emit(self):\n"
                "        self.factory(CODE, 'error', 'base is shadowed')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        self.assertEqual(result.observations, ())

    def test_attribute_override_requires_control_flow_dominance(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_attribute_dominance_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "class IfCase:\n"
                "    def install(self): self.factory = Diagnostic\n"
                "    def emit(self, cond):\n"
                "        if cond: self.factory = lambda *args: None\n"
                "        self.factory(CODE, 'error', 'if')\n"
                "class LoopCase:\n"
                "    def install(self): self.factory = Diagnostic\n"
                "    def emit(self, items):\n"
                "        for _ in items: self.factory = lambda *args: None\n"
                "        self.factory(CODE, 'error', 'loop')\n"
                "class TryCase:\n"
                "    def install(self): self.factory = Diagnostic\n"
                "    def emit(self, may_fail):\n"
                "        try:\n"
                "            may_fail()\n"
                "            self.factory = lambda *args: None\n"
                "        except Exception: pass\n"
                "        self.factory(CODE, 'error', 'try')\n"
                "class MatchCase:\n"
                "    def install(self): self.factory = Diagnostic\n"
                "    def emit(self, value):\n"
                "        match value:\n"
                "            case 1: self.factory = lambda *args: None\n"
                "        self.factory(CODE, 'error', 'match')\n"
                "class BranchLocal:\n"
                "    def install(self): self.factory = Diagnostic\n"
                "    def emit(self, cond):\n"
                "        if cond:\n"
                "            self.factory = lambda *args: None\n"
                "            self.factory(CODE, 'error', 'dominated')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        payloads = [_payload(item) for item in result.observations]
        attribute_payloads = [
            item
            for item in payloads
            if item["reason"] == "attribute_factory_alias+dynamic_code"
        ]
        self.assertEqual(len(attribute_payloads), 4)
        self.assertNotIn(
            32,
            {item["line"] for item in attribute_payloads},
        )

    def test_attribute_candidates_follow_loop_and_try_reachability(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_attribute_control_regions_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "class Worker:\n"
                "    factory = Diagnostic\n"
                "    def loop_else(self, items):\n"
                "        for item in items:\n"
                "            self.factory = lambda *args: None\n"
                "        else:\n"
                "            self.factory(CODE, 'error', 'loop else')\n"
                "    def loop_carried(self, items):\n"
                "        for item in items:\n"
                "            self.factory(CODE, 'error', 'loop carried')\n"
                "            self.factory = lambda *args: None\n"
                "    def try_finally(self):\n"
                "        try:\n"
                "            self.factory = lambda *args: None\n"
                "        finally:\n"
                "            self.factory(CODE, 'error', 'try finally')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )

        attribute_lines = {
            _payload(item)["line"]
            for item in result.observations
            if _payload(item).get("reason") == "attribute_factory_alias+dynamic_code"
        }
        self.assertEqual(attribute_lines, {9, 12, 18})

    def test_exhaustive_branches_and_finally_kill_predecessor_factories(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_control_join_must_definition_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "def ordinary(*args): pass\n"
                "def branch_kill(cond):\n"
                "    factory = Diagnostic\n"
                "    if cond:\n"
                "        factory = ordinary\n"
                "    else:\n"
                "        factory = ordinary\n"
                "    factory(CODE, 'error', 'not diagnostic')\n"
                "def branch_mixed(cond):\n"
                "    factory = ordinary\n"
                "    if cond:\n"
                "        factory = Diagnostic\n"
                "    else:\n"
                "        factory = ordinary\n"
                "    factory(CODE, 'error', 'possible diagnostic')\n"
                "def finally_kill():\n"
                "    factory = Diagnostic\n"
                "    try:\n"
                "        work()\n"
                "    finally:\n"
                "        factory = ordinary\n"
                "    factory(CODE, 'error', 'not diagnostic')\n"
                "def conditional_finally(cond):\n"
                "    factory = Diagnostic\n"
                "    try:\n"
                "        work()\n"
                "    finally:\n"
                "        if cond:\n"
                "            factory = ordinary\n"
                "    factory(CODE, 'error', 'possible diagnostic')\n"
                "class Worker:\n"
                "    factory = Diagnostic\n"
                "    def kill(self, cond):\n"
                "        if cond:\n"
                "            self.factory = ordinary\n"
                "        else:\n"
                "            self.factory = ordinary\n"
                "        self.factory(CODE, 'error', 'not diagnostic')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )

        observed_lines = {_payload(item)["line"] for item in result.observations}
        self.assertNotIn(10, observed_lines)
        self.assertIn(17, observed_lines)
        self.assertNotIn(24, observed_lines)
        self.assertIn(32, observed_lines)
        self.assertNotIn(40, observed_lines)

    def test_branch_frontier_preserves_later_writes_in_each_branch(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_branch_frontier_tail_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "def ordinary(*args): pass\n"
                "def use(cond, nested):\n"
                "    factory = Diagnostic\n"
                "    if cond:\n"
                "        factory = ordinary\n"
                "        if nested:\n"
                "            factory = Diagnostic\n"
                "    else:\n"
                "        factory = ordinary\n"
                "    factory(CODE, 'error', 'possible diagnostic')\n"
                "class Worker:\n"
                "    factory = ordinary\n"
                "    def use(self, cond, nested):\n"
                "        if cond:\n"
                "            self.factory = ordinary\n"
                "            if nested:\n"
                "                self.factory = Diagnostic\n"
                "        else:\n"
                "            self.factory = ordinary\n"
                "        self.factory(CODE, 'error', 'possible diagnostic')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )

        self.assertEqual(
            {_payload(item)["line"] for item in result.observations},
            {12, 22},
        )

    def test_class_body_collective_override_uses_shared_reaching_definitions(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_class_body_collective_override_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "def ordinary(*args): pass\n"
                "class Base:\n"
                "    factory = Diagnostic\n"
                "class Worker(Base):\n"
                "    if FLAG:\n"
                "        factory = ordinary\n"
                "    else:\n"
                "        factory = ordinary\n"
                "Worker.factory(CODE, 'error', 'not diagnostic')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )

        self.assertFalse(result.observations)

    def test_explicit_class_attribute_uses_external_reaching_overrides(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_explicit_class_external_override_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "def ordinary(*args): pass\n"
                "class ToOrdinary:\n"
                "    factory = Diagnostic\n"
                "ToOrdinary.factory = ordinary\n"
                "ToOrdinary.factory(CODE, 'error', 'not diagnostic')\n"
                "class ToDiagnostic:\n"
                "    factory = ordinary\n"
                "ToDiagnostic.factory = Diagnostic\n"
                "ToDiagnostic.factory(CODE, 'error', 'diagnostic')\n"
                "class AliasTarget:\n"
                "    factory = ordinary\n"
                "Alias = AliasTarget\n"
                "Alias.factory = Diagnostic\n"
                "AliasTarget.factory(CODE, 'error', 'diagnostic alias')\n"
                "class ReverseAliasTarget:\n"
                "    factory = Diagnostic\n"
                "ReverseAlias = ReverseAliasTarget\n"
                "ReverseAlias.factory = ordinary\n"
                "ReverseAliasTarget.factory(CODE, 'error', 'not diagnostic')\n"
                "class BoundTarget:\n"
                "    factory = ordinary\n"
                "    @classmethod\n"
                "    def emit_cls(cls):\n"
                "        cls.factory(CODE, 'error', 'diagnostic cls')\n"
                "    def emit_self(self):\n"
                "        self.factory(CODE, 'error', 'diagnostic self')\n"
                "BoundTarget.factory = Diagnostic\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )

        self.assertEqual(
            {_payload(item)["line"] for item in result.observations},
            {11, 16, 26, 28},
        )

    def test_bound_classmethod_factory_argument_skips_implicit_receiver(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_bound_classmethod_factory_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "class Worker:\n"
                "    @classmethod\n"
                "    def invoke(cls, factory):\n"
                "        factory('DYNAMIC', 'error', 'x')\n"
                "Worker.invoke(Diagnostic)\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )

        self.assertEqual(
            {_payload(item)["line"] for item in result.observations},
            {5},
        )

    def test_nested_exhaustive_branches_prove_recursive_must_definition(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_recursive_must_definition_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "def ordinary(*args): pass\n"
                "def use(a, b):\n"
                "    factory = Diagnostic\n"
                "    if a:\n"
                "        if b:\n"
                "            factory = ordinary\n"
                "        else:\n"
                "            factory = ordinary\n"
                "    else:\n"
                "        factory = ordinary\n"
                "    factory(CODE, 'error', 'not diagnostic')\n"
                "class Worker:\n"
                "    factory = Diagnostic\n"
                "    def use(self, a, b):\n"
                "        if a:\n"
                "            if b:\n"
                "                self.factory = ordinary\n"
                "            else:\n"
                "                self.factory = ordinary\n"
                "        else:\n"
                "            self.factory = ordinary\n"
                "        self.factory(CODE, 'error', 'not diagnostic')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )

        self.assertFalse(result.observations)

    def test_container_callable_provenance_projects_selected_elements(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_container_callable_provenance_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "def ordinary(*args): pass\n"
                "box = [Diagnostic, ordinary]\n"
                "box(CODE, 'error', 'container is not callable')\n"
                "box[0](CODE, 'error', 'diagnostic')\n"
                "box[1](CODE, 'error', 'ordinary')\n"
                "box[index](CODE, 'error', 'dynamic')\n"
                "mapping = {'diagnostic': Diagnostic, 'ordinary': ordinary}\n"
                "mapping['diagnostic'](CODE, 'error', 'diagnostic')\n"
                "mapping['ordinary'](CODE, 'error', 'ordinary')\n"
                "mapping[key](CODE, 'error', 'dynamic')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )

        payloads = [_payload(item) for item in result.observations]
        observed_lines = {item["line"] for item in payloads}
        self.assertNotIn(5, observed_lines)
        self.assertIn(6, observed_lines)
        self.assertNotIn(7, observed_lines)
        self.assertIn(8, observed_lines)
        self.assertIn(10, observed_lines)
        self.assertNotIn(11, observed_lines)
        self.assertIn(12, observed_lines)
        self.assertTrue(
            all(
                item["reason"].startswith("container_factory_lookup")
                for item in payloads
                if item["line"] in {6, 8, 10, 12}
            )
        )

    def test_container_projection_tracks_mutation_nested_choices_and_unpack(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_container_projection_extended_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "def ordinary(*args): pass\n"
                "to_diagnostic = [ordinary]\n"
                "to_diagnostic[0] = Diagnostic\n"
                "to_diagnostic[0](CODE, 'error', 'diagnostic')\n"
                "to_ordinary = [Diagnostic]\n"
                "to_ordinary[0] = ordinary\n"
                "to_ordinary[0](CODE, 'error', 'ordinary')\n"
                "nested = [[Diagnostic], [ordinary]]\n"
                "nested[0][0](CODE, 'error', 'nested')\n"
                "left = [Diagnostic]\n"
                "right = [ordinary]\n"
                "(left if FLAG else right)[0](CODE, 'error', 'choice')\n"
                "mapping = {**{'diagnostic': Diagnostic}, 'ordinary': ordinary}\n"
                "mapping['diagnostic'](CODE, 'error', 'unpacked')\n"
                "truthy = [ordinary, Diagnostic]\n"
                "truthy[True](CODE, 'error', 'bool index')\n"
                "not_truthy = [Diagnostic, ordinary]\n"
                "not_truthy[True](CODE, 'error', 'ordinary bool index')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )

        observed_lines = {_payload(item)["line"] for item in result.observations}
        self.assertEqual(observed_lines, {6, 11, 14, 16, 18})

    def test_container_mutation_preserves_path_and_alias_certainty(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_container_mutation_path_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "def ordinary(*args): pass\n"
                "nested = [[Diagnostic], [Diagnostic]]\n"
                "nested[1][0] = ordinary\n"
                "nested[0][0](CODE, 'error', 'diagnostic')\n"
                "nested[1][0](CODE, 'error', 'ordinary')\n"
                "a = [Diagnostic]\n"
                "c = [Diagnostic]\n"
                "b = a if FLAG else c\n"
                "b[0] = ordinary\n"
                "a[0](CODE, 'error', 'possible diagnostic')\n"
                "b[0](CODE, 'error', 'ordinary')\n"
                "if FLAG2:\n"
                "    branch_box = [Diagnostic]\n"
                "else:\n"
                "    branch_box = [Diagnostic]\n"
                "branch_box[0] = ordinary\n"
                "branch_box[0](CODE, 'error', 'ordinary')\n"
                "chain_a = chain_b = [ordinary]\n"
                "chain_b[0] = Diagnostic\n"
                "chain_a[0](CODE, 'error', 'diagnostic shared allocation')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )

        self.assertEqual(
            {_payload(item)["line"] for item in result.observations},
            {6, 12, 22},
        )

    def test_class_body_and_choice_expression_factory_candidates_are_preserved(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_attribute_choices_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "fallback = lambda *args: None\n"
                "class ClassBody:\n"
                "    factory = Diagnostic\n"
                "    def emit(self):\n"
                "        self.factory(CODE, 'error', 'class body')\n"
                "class ClassBodyCls:\n"
                "    factory = Diagnostic\n"
                "    @classmethod\n"
                "    def emit(cls):\n"
                "        cls.factory(CODE, 'error', 'class body cls')\n"
                "class IfExpression:\n"
                "    def emit(self, cond):\n"
                "        self.factory = Diagnostic if cond else fallback\n"
                "        self.factory(CODE, 'error', 'if expression')\n"
                "class BoolExpression:\n"
                "    def emit(self, cond):\n"
                "        self.factory = cond and Diagnostic\n"
                "        self.factory(CODE, 'error', 'bool expression')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        payloads = [_payload(item) for item in result.observations]
        self.assertEqual(len(payloads), 4)
        self.assertTrue(
            all(
                item["reason"] == "attribute_factory_alias+dynamic_code"
                for item in payloads
            )
        )

    def test_static_factory_and_local_inheritance_candidates_are_preserved(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_class_lineage_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "class StaticFactory:\n"
                "    @staticmethod\n"
                "    def factory(code, severity, message):\n"
                "        return Diagnostic(code, severity, message)\n"
                "    def emit(self):\n"
                "        self.factory(CODE, 'error', 'static helper')\n"
                "class Base:\n"
                "    factory = Diagnostic\n"
                "class Child(Base):\n"
                "    def emit(self):\n"
                "        self.factory(CODE, 'error', 'inherited')\n"
                "class ConditionalChild(Base):\n"
                "    if FLAG: factory = lambda *args: None\n"
                "    def emit(self):\n"
                "        self.factory(CODE, 'error', 'conditional override')\n"
                "class ExplicitBase:\n"
                "    factory = Diagnostic\n"
                "class ExplicitChild(ExplicitBase):\n"
                "    pass\n"
                "ExplicitChild.factory(CODE, 'error', 'explicit inherited')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        reasons = [_payload(item)["reason"] for item in result.observations]
        self.assertIn(
            "attribute_unregistered_factory_alias+dynamic_code",
            reasons,
        )
        self.assertEqual(
            reasons.count("attribute_factory_alias+dynamic_code"),
            3,
        )

    def test_static_class_aliases_preserve_receiver_and_lineage_identity(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_class_aliases_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "class Emitter:\n"
                "    factory = Diagnostic\n"
                "class Ordinary:\n"
                "    factory = lambda *args: None\n"
                "Alias = Emitter\n"
                "Alias.factory(CODE, 'error', 'direct alias')\n"
                "BaseAlias = Emitter\n"
                "class Child(BaseAlias):\n"
                "    pass\n"
                "Child.factory(CODE, 'error', 'aliased base')\n"
                "Choice = Emitter if FLAG else Ordinary\n"
                "Choice.factory(CODE, 'error', 'choice alias')\n"
                "Target = Emitter\n"
                "Target = Ordinary\n"
                "Target.factory(CODE, 'error', 'dominated alias')\n"
                "if FLAG:\n"
                "    BranchAlias = Emitter\n"
                "else:\n"
                "    BranchAlias = Ordinary\n"
                "BranchAlias.factory(CODE, 'error', 'branch alias')\n"
                "CycleA = CycleB\n"
                "CycleB = CycleA\n"
                "CycleA.factory(CODE, 'error', 'cycle')\n"
                "LoopAlias = Emitter\n"
                "for LoopAlias in items:\n"
                "    pass\n"
                "LoopAlias.factory(CODE, 'error', 'zero-trip fallback')\n"
                "InsideAlias = Emitter\n"
                "for InsideAlias in items:\n"
                "    InsideAlias.factory(CODE, 'error', 'loop item')\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )

        attribute_lines = {
            _payload(item)["line"]
            for item in result.observations
            if _payload(item).get("reason") == "attribute_factory_alias+dynamic_code"
        }
        self.assertEqual(attribute_lines, {8, 12, 14, 22, 29})

    def test_functions_that_only_emit_diagnostics_are_not_callable_factories(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_non_factory_emitter_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "class Worker:\n"
                "    def process(self, value):\n"
                "        Diagnostic('INTERNAL_CLASS', 'error', 'emitted')\n"
                "        return value\n"
                "    def run(self):\n"
                "        return self.process(CODE)\n"
                "def process(value):\n"
                "    Diagnostic('INTERNAL_FUNCTION', 'error', 'emitted')\n"
                "    return value\n"
                "process(CODE)\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        payloads = [_payload(item) for item in result.observations]
        self.assertEqual(
            {item["code"] for item in payloads},
            {"INTERNAL_CLASS", "INTERNAL_FUNCTION"},
        )
        self.assertFalse(any(item["reason"] for item in payloads))

    def test_unregistered_factory_identity_survives_redefinition_and_aliasing(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_factory_redefinition_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "def helper(code):\n"
                "    return Diagnostic(code, 'error', 'factory')\n"
                "helper(CODE)\n"
                "saved = helper\n"
                "def helper(code):\n"
                "    return code\n"
                "helper(CODE)\n"
                "saved(CODE)\n"
                "def other(code):\n"
                "    return code\n"
                "other(CODE)\n"
                "def other(code):\n"
                "    return Diagnostic(code, 'error', 'factory')\n"
                "other(CODE)\n"
                "def outer():\n"
                "    def local(code):\n"
                "        return Diagnostic(code, 'error', 'factory')\n"
                "    local(CODE)\n"
                "    def local(code):\n"
                "        return code\n"
                "    local(CODE)\n",
                encoding="utf-8",
            )
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        unregistered_lines = {
            _payload(item)["line"]
            for item in result.observations
            if (_payload(item)["reason"] or "").startswith("unregistered_factory")
        }
        self.assertEqual(unregistered_lines, {5, 10, 16, 20})

    def test_mutually_exclusive_name_bindings_are_order_independent(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_branch_name_bindings_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "test_fixture.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "CODE = 'DYNAMIC'\n"
                "def factory_first(flag):\n"
                "    if flag:\n"
                "        def helper(code):\n"
                "            return Diagnostic(code, 'error', 'factory')\n"
                "    else:\n"
                "        def helper(code):\n"
                "            return code\n"
                "    helper(CODE)\n"
                "def factory_last(flag):\n"
                "    if flag:\n"
                "        def helper(code):\n"
                "            return code\n"
                "    else:\n"
                "        def helper(code):\n"
                "            return Diagnostic(code, 'error', 'factory')\n"
                "    helper(CODE)\n"
                "class Expectations:\n"
                "    def first(self, flag, ordinary):\n"
                "        if flag:\n"
                "            value = Diagnostic('A', 'error', 'x').code\n"
                "        else:\n"
                "            value = ordinary\n"
                "        self.assertEqual(value, 'EXPECTED_A')\n"
                "    def last(self, flag, ordinary):\n"
                "        if flag:\n"
                "            value = ordinary\n"
                "        else:\n"
                "            value = Diagnostic('B', 'error', 'x').code\n"
                "        self.assertEqual(value, 'EXPECTED_B')\n",
                encoding="utf-8",
            )
            context = _context(source_root=source_root, tests_root=source_root)
            production = ProductionDiagnosticScanner().scan(context)
            expectations = TestDiagnosticExpectationScanner().scan(context)

        unregistered_lines = {
            _payload(item)["line"]
            for item in production.observations
            if str(_payload(item).get("reason", "")).startswith("unregistered_factory")
        }
        self.assertEqual(unregistered_lines, {10, 18})
        self.assertEqual(
            {
                _payload(item)["code"]
                for item in expectations.observations
                if _payload(item)["expectation_kind"] == "assertEqual"
            },
            {"EXPECTED_A", "EXPECTED_B"},
        )

    def test_diagnostic_parse_failure_is_partial_and_preserves_success(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_diagnostic_parse_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "good.py").write_text(
                "from tilesight_for_tilelang.models import Diagnostic\n"
                "Diagnostic('GOOD_DIAGNOSTIC', 'error', 'good')\n",
                encoding="utf-8",
            )
            (source_root / "broken.py").write_text("def broken(:\n", encoding="utf-8")
            result = ProductionDiagnosticScanner().scan(
                _context(source_root=source_root)
            )
        self.assertIs(result.run.completeness, ScanCompleteness.PARTIAL)
        self.assertIn("INV_SCANNER_PARTIAL", result.run.diagnostic_codes)
        self.assertEqual(
            {_payload(item)["code"] for item in result.observations},
            {"GOOD_DIAGNOSTIC"},
        )

        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_expectation_parse_"
        ) as directory:
            tests_root = Path(directory)
            (tests_root / "test_good.py").write_text(
                "class TestGood:\n"
                "    def test_good(self):\n"
                "        self.assertEqual(diagnostic.code, 'GOOD_EXPECTATION')\n",
                encoding="utf-8",
            )
            (tests_root / "test_broken.py").write_text(
                "def broken(:\n", encoding="utf-8"
            )
            expectation_result = TestDiagnosticExpectationScanner().scan(
                _context(tests_root=tests_root)
            )
        self.assertIs(expectation_result.run.completeness, ScanCompleteness.PARTIAL)
        self.assertEqual(
            {_payload(item)["code"] for item in expectation_result.observations},
            {"GOOD_EXPECTATION"},
        )

    def test_expectation_aliases_are_lexical_and_rebinding_aware(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_expectation_bindings_"
        ) as directory:
            tests_root = Path(directory)
            (tests_root / "test_fixture.py").write_text(
                "def test_source(diag):\n"
                "    codes = [diag.code]\n"
                "def test_unrelated(self):\n"
                "    codes = ['ordinary']\n"
                "    self.assertIn('FALSE_EXPECTATION', codes)\n"
                "def test_rebound(self, diag):\n"
                "    codes = [diag.code]\n"
                "    codes = ['ordinary']\n"
                "    self.assertIn('REBIND_FALSE', codes)\n"
                "def test_alias(self, diag):\n"
                "    codes = [diag.code]\n"
                "    alias = codes\n"
                "    self.assertIn('REAL_EXPECTATION', alias)\n"
                "def test_nested(self, diag):\n"
                "    codes = [diag.code]\n"
                "    def inner():\n"
                "        codes = ['ordinary']\n"
                "        self.assertIn('NESTED_FALSE', codes)\n"
                "def test_comprehension(self, diag):\n"
                "    codes = [diag.code]\n"
                "    [self.assertIn('COMP_FALSE', codes) for codes in ()]\n",
                encoding="utf-8",
            )
            result = TestDiagnosticExpectationScanner().scan(
                _context(tests_root=tests_root)
            )
        self.assertEqual(
            {_payload(item)["code"] for item in result.observations},
            {"REAL_EXPECTATION"},
        )

    def test_empty_diagnostic_scopes_fail_closed(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_empty_diagnostic_scope_"
        ) as directory:
            empty = Path(directory)
            production = ProductionDiagnosticScanner().scan(_context(source_root=empty))
            expectations = TestDiagnosticExpectationScanner().scan(
                _context(tests_root=empty)
            )
        self.assertIs(production.run.completeness, ScanCompleteness.FAILED)
        self.assertIs(expectations.run.completeness, ScanCompleteness.FAILED)


class SymbolProjectorInventoryTest(unittest.TestCase):
    def test_declared_symbols_and_scheduling_critical_projectors_close(self):
        catalog = build_stage_a_catalog()
        result = real_source_inventory_result("builtin.declared_symbols_and_projectors")
        self.assertIs(result.run.completeness, ScanCompleteness.COMPLETE)
        symbols = [
            item
            for item in result.observations
            if item.kind is ObservationKind.DECLARED_SYMBOL
        ]
        expected_symbol_count = sum(
            1 + len(item.implementation_symbols) for item in catalog.components()
        )
        self.assertEqual(len(symbols), expected_symbol_count)
        self.assertTrue(all(_payload(item)["contract_valid"] for item in symbols))

        references = [
            item
            for item in result.observations
            if item.kind is ObservationKind.PROJECTOR_REFERENCE
            and _payload(item)["evidence_status"] == "resolved"
        ]
        observed_component_ids = {_payload(item)["component_id"] for item in references}
        required_component_ids = {
            component_id
            for rule in catalog.rules()
            for component_id in rule.projector_component_ids
        }
        self.assertEqual(required_component_ids - observed_component_ids, set())
        candidates = [
            item
            for item in result.observations
            if item.kind is ObservationKind.PROJECTOR_CANDIDATE
        ]
        self.assertTrue(candidates)
        self.assertTrue(
            all(
                _payload(item)["evidence_status"] == "review_only"
                for item in candidates
            )
        )

    def test_missing_symbol_and_dynamic_projector_call_fail_closed(self):
        import tilesight_for_tilelang.catalog.inventory.scanners.symbols as symbol_scanner_module

        original_resolver = symbol_scanner_module.resolve_python_symbol
        missing = "tilesight_for_tilelang.schedule_resolver.resolve_schedule"

        def resolve_with_one_missing(symbol):
            if symbol == missing:
                raise ImportError("missing component symbol")
            return original_resolver(symbol)

        with patch.object(
            symbol_scanner_module,
            "resolve_python_symbol",
            side_effect=resolve_with_one_missing,
        ):
            result = DeclaredSymbolProjectorScanner().scan(_context())
        self.assertIs(result.run.completeness, ScanCompleteness.PARTIAL)
        self.assertIn("INV_SCANNER_PARTIAL", result.run.diagnostic_codes)
        self.assertNotIn(
            missing,
            {
                _payload(item)["symbol"]
                for item in result.observations
                if item.kind is ObservationKind.DECLARED_SYMBOL
            },
        )

        from tilesight_for_tilelang.physical_extractors.tilelang_cuda import (
            GeneratedCudaExtractor,
        )

        with patch.object(GeneratedCudaExtractor, "extract", None):
            invalid_contract = DeclaredSymbolProjectorScanner().scan(_context())
        self.assertIs(invalid_contract.run.completeness, ScanCompleteness.PARTIAL)
        invalid_symbols = [
            item
            for item in invalid_contract.observations
            if item.kind is ObservationKind.DECLARED_SYMBOL
            and not _payload(item)["contract_valid"]
        ]
        self.assertEqual(
            {_payload(item)["component_id"] for item in invalid_symbols},
            {"PHY.EXTRACTOR.GENERATED_CUDA.V1"},
        )

        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_dynamic_projector_"
        ) as directory:
            module_name = "b2_dynamic_projector_fixture"
            source = Path(directory) / f"{module_name}.py"
            source.write_text(
                "from tilesight_for_tilelang.phase_projector import "
                "action_semantic_regions\n"
                "class Holder:\n"
                "    def project(self):\n"
                "        return None\n"
                "class ProjectorBase:\n"
                "    phase = action_semantic_regions\n"
                "class ProjectorChild(ProjectorBase):\n"
                "    pass\n"
                "holder = Holder()\n"
                "def root(projector=None):\n"
                "    def hidden():\n"
                "        return action_semantic_regions(None, None)\n"
                "    alias = action_semantic_regions\n"
                "    alias(None, None)\n"
                "    [action_semantic_regions(None, None) "
                "for action_semantic_regions in ()]\n"
                "    [(phase_alias := projector) for item in ()]\n"
                "    phase_alias(None, None)\n"
                "    later_alias(None, None)\n"
                "    later_alias = action_semantic_regions\n"
                "    holder.projector = action_semantic_regions\n"
                "    holder.projector(None, None)\n"
                "    holder.second = holder.projector\n"
                "    holder.second(None, None)\n"
                "    holder.projector = lambda *args: None\n"
                "    holder.projector(None, None)\n"
                "    if projector:\n"
                "        holder.projector = action_semantic_regions\n"
                "    holder.projector(None, None)\n"
                "    if projector:\n"
                "        holder.projector = lambda *args: None\n"
                "        holder.projector(None, None)\n"
                "    holder.choice = (\n"
                "        action_semantic_regions if projector else holder.project\n"
                "    )\n"
                "    holder.choice(None, None)\n"
                "    holder.boolean = projector and action_semantic_regions\n"
                "    holder.boolean(None, None)\n"
                "    if projector:\n"
                "        branch_alias = action_semantic_regions\n"
                "    else:\n"
                "        branch_alias = holder.project\n"
                "    branch_alias(None, None)\n"
                "    if projector:\n"
                "        reverse_alias = holder.project\n"
                "    else:\n"
                "        reverse_alias = action_semantic_regions\n"
                "    reverse_alias(None, None)\n"
                "    ProjectorBase.phase(None, None)\n"
                "    ProjectorChild.phase(None, None)\n"
                "    getattr(holder, 'project')()\n"
                "    return projector()\n",
                encoding="utf-8",
            )
            sys.path.insert(0, directory)
            try:
                importlib.invalidate_caches()
                dynamic_root = symbol_scanner_module._ProjectorRoot(
                    f"{module_name}.root", ()
                )
                with patch.object(
                    symbol_scanner_module,
                    "_PROJECTOR_ROOTS",
                    (dynamic_root,),
                ):
                    result = DeclaredSymbolProjectorScanner().scan(_context())
            finally:
                sys.path.remove(directory)
                sys.modules.pop(module_name, None)
                importlib.invalidate_caches()
        self.assertIs(result.run.completeness, ScanCompleteness.PARTIAL)
        unresolved = [
            item
            for item in result.observations
            if item.kind is ObservationKind.PROJECTOR_REFERENCE
            and _payload(item)["evidence_status"] == "unresolved"
        ]
        self.assertEqual(
            {_payload(item)["reason"] for item in unresolved},
            {
                "attribute_projector_alias",
                "dynamic_callable",
                "parameter_callable",
            },
        )
        self.assertEqual(
            sum(_payload(item)["reason"] == "dynamic_callable" for item in unresolved),
            7,
        )
        self.assertEqual(
            sum(
                _payload(item)["reason"] == "attribute_projector_alias"
                for item in unresolved
            ),
            7,
        )
        self.assertFalse(
            any(
                item.kind is ObservationKind.PROJECTOR_REFERENCE
                and _payload(item)["caller_symbol"] == f"{module_name}.root"
                and _payload(item)["evidence_status"] == "resolved"
                for item in result.observations
            )
        )


class LegacyAndUpstreamInventoryTest(unittest.TestCase):
    def test_legacy_inventory_is_observational_and_uses_known_target_ids(self):
        first = real_source_inventory_result("builtin.legacy_references")
        self.assertIs(first.run.completeness, ScanCompleteness.COMPLETE)
        target_ids = {
            _payload(item)["target_id"]
            for item in first.observations
            if _payload(item)["target_id"] is not None
        }
        self.assertTrue(first.observations)
        self.assertLessEqual(
            target_ids,
            {
                "LEGACY.TILELANG_DECODER_MODULE.V1",
                "LEGACY.VNEXT_TO_LEGACY_PROJECTOR.V1",
                "LEGACY.KERNEL_PLAN.V1",
                "LEGACY.PRIMITIVE_GRAPH_MODULE.V1",
                "LEGACY.GEMM_SCHEDULE_MODULE.V1",
                "LEGACY.DECODER_REGISTRY_MODULE.V1",
            },
        )
        self.assertTrue(
            any(
                _payload(item)["evidence_status"] == "unresolved"
                for item in first.observations
            )
        )

    def test_legacy_import_alias_is_resolved(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_legacy_alias_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.legacy_projector import "
                "project_vnext_bundle_to_legacy as bridge\n"
                "def use(bundle):\n"
                "    return bridge(bundle)\n",
                encoding="utf-8",
            )
            (source_root / "broken.py").write_text("def broken(:\n", encoding="utf-8")
            result = LegacyReferenceScanner().scan(_context(source_root=source_root))
        self.assertIs(result.run.completeness, ScanCompleteness.PARTIAL)
        resolved = [
            item
            for item in result.observations
            if _payload(item)["target_id"] == "LEGACY.VNEXT_TO_LEGACY_PROJECTOR.V1"
        ]
        self.assertTrue(resolved)
        self.assertTrue(
            all(_payload(item)["evidence_status"] == "resolved" for item in resolved)
        )

        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_empty_legacy_scope_"
        ) as directory:
            empty = LegacyReferenceScanner().scan(_context(source_root=Path(directory)))
        self.assertIs(empty.run.completeness, ScanCompleteness.FAILED)

    def test_legacy_local_alias_does_not_leak_across_function_scopes(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_legacy_lexical_scope_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "def first(bundle):\n"
                "    from tilesight_for_tilelang.legacy_projector import "
                "project_vnext_bundle_to_legacy as bridge\n"
                "    return bridge(bundle)\n"
                "def second(bundle):\n"
                "    bridge = lambda value: value\n"
                "    return bridge(bundle)\n",
                encoding="utf-8",
            )
            result = LegacyReferenceScanner().scan(_context(source_root=source_root))
        resolved = [
            _payload(item)
            for item in result.observations
            if _payload(item)["target_id"] == "LEGACY.VNEXT_TO_LEGACY_PROJECTOR.V1"
        ]
        self.assertTrue(resolved)
        self.assertEqual({item["line"] for item in resolved}, {2, 3})
        self.assertTrue(all(item["evidence_status"] == "resolved" for item in resolved))

    def test_legacy_branch_alias_candidates_are_order_independent(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_legacy_branch_alias_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.legacy_projector import "
                "project_vnext_bundle_to_legacy as legacy\n"
                "def ordinary(bundle):\n"
                "    return bundle\n"
                "def first(flag, bundle):\n"
                "    if flag:\n"
                "        selected = legacy\n"
                "    else:\n"
                "        selected = ordinary\n"
                "    return selected(bundle)\n"
                "def last(flag, bundle):\n"
                "    if flag:\n"
                "        selected = ordinary\n"
                "    else:\n"
                "        selected = legacy\n"
                "    return selected(bundle)\n"
                "def loop(items, bundle):\n"
                "    selected = legacy\n"
                "    for selected in items:\n"
                "        pass\n"
                "    return selected(bundle)\n"
                "def unknown_first(flag, bundle, ordinary):\n"
                "    if flag:\n"
                "        selected = legacy\n"
                "    else:\n"
                "        selected = ordinary\n"
                "    return selected(bundle)\n"
                "def unknown_last(flag, bundle, ordinary):\n"
                "    if flag:\n"
                "        selected = ordinary\n"
                "    else:\n"
                "        selected = legacy\n"
                "    return selected(bundle)\n",
                encoding="utf-8",
            )
            result = LegacyReferenceScanner().scan(_context(source_root=source_root))

        branch_calls = {
            _payload(item)["line"]: _payload(item)["evidence_status"]
            for item in result.observations
            if _payload(item)["target_id"] == "LEGACY.VNEXT_TO_LEGACY_PROJECTOR.V1"
            and _payload(item)["line"] in {9, 15, 20, 26, 32}
        }
        self.assertEqual(
            branch_calls,
            {
                9: "unresolved",
                15: "unresolved",
                20: "unresolved",
                26: "unresolved",
                32: "unresolved",
            },
        )

    def test_legacy_loop_and_try_regions_preserve_reaching_candidates(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_legacy_control_regions_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.legacy_projector import "
                "project_vnext_bundle_to_legacy as legacy\n"
                "def ordinary(bundle):\n"
                "    return bundle\n"
                "def for_else(items, bundle):\n"
                "    selected = legacy\n"
                "    for selected in items:\n"
                "        pass\n"
                "    else:\n"
                "        result = selected(bundle)\n"
                "def while_else(flag, bundle):\n"
                "    selected = legacy\n"
                "    while flag:\n"
                "        selected = ordinary\n"
                "    else:\n"
                "        return selected(bundle)\n"
                "def try_else(bundle):\n"
                "    selected = legacy\n"
                "    try:\n"
                "        selected = ordinary\n"
                "    except Exception:\n"
                "        pass\n"
                "    else:\n"
                "        return selected(bundle)\n"
                "def try_finally(bundle):\n"
                "    selected = legacy\n"
                "    try:\n"
                "        selected = ordinary\n"
                "    finally:\n"
                "        result = selected(bundle)\n"
                "def handler_finally(bundle):\n"
                "    selected = legacy\n"
                "    try:\n"
                "        fail()\n"
                "    except Exception:\n"
                "        selected = ordinary\n"
                "    finally:\n"
                "        result = selected(bundle)\n",
                encoding="utf-8",
            )
            result = LegacyReferenceScanner().scan(_context(source_root=source_root))

        control_calls = {
            _payload(item)["line"]: _payload(item)["evidence_status"]
            for item in result.observations
            if _payload(item)["target_id"] == "LEGACY.VNEXT_TO_LEGACY_PROJECTOR.V1"
            and _payload(item)["line"] in {9, 15, 23, 29, 37}
        }
        self.assertEqual(
            control_calls,
            {
                9: "unresolved",
                15: "unresolved",
                23: "unresolved",
                29: "unresolved",
                37: "unresolved",
            },
        )

    def test_legacy_boolop_regions_preserve_sequential_candidates(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_legacy_boolop_regions_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.legacy_projector import "
                "project_vnext_bundle_to_legacy as legacy\n"
                "def ordinary(bundle):\n"
                "    return bundle\n"
                "def use(flag, bundle):\n"
                "    selected = ordinary\n"
                "    flag and (selected := legacy) and selected(bundle)\n",
                encoding="utf-8",
            )
            result = LegacyReferenceScanner().scan(_context(source_root=source_root))
        calls = [
            _payload(item)
            for item in result.observations
            if _payload(item)["line"] == 6
            and _payload(item)["target_id"] == "LEGACY.VNEXT_TO_LEGACY_PROJECTOR.V1"
            and _payload(item)["evidence_status"] == "unresolved"
        ]
        self.assertEqual(len(calls), 1)

    def test_current_iteration_dominator_kills_loop_carried_factory(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_loop_carried_kill_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.legacy_projector import "
                "project_vnext_bundle_to_legacy as legacy\n"
                "def ordinary(bundle):\n"
                "    return bundle\n"
                "def use(flag, bundle):\n"
                "    selected = ordinary\n"
                "    while flag:\n"
                "        selected = ordinary\n"
                "        selected(bundle)\n"
                "        selected = legacy\n",
                encoding="utf-8",
            )
            result = LegacyReferenceScanner().scan(_context(source_root=source_root))
        self.assertFalse(
            any(
                _payload(item)["line"] == 8
                and _payload(item)["target_id"] == "LEGACY.VNEXT_TO_LEGACY_PROJECTOR.V1"
                for item in result.observations
            )
        )

    def test_legacy_subscript_calls_share_container_projection(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_legacy_container_projection_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.legacy_projector import "
                "project_vnext_bundle_to_legacy as legacy\n"
                "def ordinary(bundle): return bundle\n"
                "box = [legacy, ordinary]\n"
                "box[0](bundle)\n"
                "box[1](bundle)\n"
                "box[index](bundle)\n"
                "mapping = {'legacy': legacy, 'ordinary': ordinary}\n"
                "mapping['legacy'](bundle)\n"
                "mapping['ordinary'](bundle)\n"
                "mapping[key](bundle)\n"
                "to_legacy = [ordinary]\n"
                "to_legacy[0] = legacy\n"
                "to_legacy[0](bundle)\n"
                "to_ordinary = [legacy]\n"
                "to_ordinary[0] = ordinary\n"
                "to_ordinary[0](bundle)\n"
                "nested = [[legacy]]\n"
                "nested[0][0](bundle)\n",
                encoding="utf-8",
            )
            result = LegacyReferenceScanner().scan(_context(source_root=source_root))

        calls = {
            _payload(item)["line"]: _payload(item)["evidence_status"]
            for item in result.observations
            if _payload(item)["reference_kind"] == "subscript_call"
            and _payload(item)["target_id"] == "LEGACY.VNEXT_TO_LEGACY_PROJECTOR.V1"
        }
        self.assertEqual(
            calls,
            {
                4: "resolved",
                6: "unresolved",
                8: "resolved",
                10: "unresolved",
                13: "resolved",
                18: "resolved",
            },
        )

    def test_conditional_container_definition_is_not_reported_as_resolved(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_legacy_conditional_container_"
        ) as directory:
            source_root = Path(directory) / "fixture_package"
            source_root.mkdir()
            (source_root / "fixture.py").write_text(
                "from tilesight_for_tilelang.models import KernelPlan\n"
                "if FLAG:\n"
                "    box = [KernelPlan]\n"
                "box[0]()\n",
                encoding="utf-8",
            )
            result = LegacyReferenceScanner().scan(_context(source_root=source_root))

        observations = [
            _payload(item)
            for item in result.observations
            if _payload(item)["reference_kind"] == "subscript_call"
            and _payload(item)["target_id"] == "LEGACY.KERNEL_PLAN.V1"
        ]
        self.assertEqual(len(observations), 1)
        self.assertEqual(observations[0]["evidence_status"], "unresolved")

    def test_upstream_locator_modes_revision_and_all_symbols(self):
        no_root = UpstreamSourceLocatorScanner().scan(_context())
        self.assertIs(no_root.run.completeness, ScanCompleteness.PARTIAL)
        self.assertEqual(no_root.observations, ())
        missing_root = (REPO_ROOT / "missing-stage-b-tilelang-source-root").resolve()
        missing = UpstreamSourceLocatorScanner().scan(
            _context(tilelang_root=missing_root)
        )
        self.assertIs(missing.run.completeness, ScanCompleteness.FAILED)
        self.assertEqual(missing.run.diagnostic_codes, ("INV_SCANNER_FAILED",))

        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_tilelang_fixture_"
        ) as directory:
            root = Path(directory)
            _write_synthetic_tilelang_root(root)
            with patch(
                "tilesight_for_tilelang.catalog.inventory.scanners.upstream_locators._checkout_revision",
                return_value=_PINNED_TILELANG_REVISION,
            ):
                complete = UpstreamSourceLocatorScanner().scan(
                    _context(tilelang_root=root)
                )
            self.assertIs(complete.run.completeness, ScanCompleteness.COMPLETE)
            self.assertEqual(len(complete.observations), len(_catalog_locators()))
            self.assertTrue(
                all(_payload(item)["symbol_verified"] for item in complete.observations)
            )

            first_cpp = next(
                item
                for item in _catalog_locators()
                if not item.relative_path.endswith(".py")
            )
            (root / first_cpp.relative_path).write_text(
                "missing anchors", encoding="utf-8"
            )
            with patch(
                "tilesight_for_tilelang.catalog.inventory.scanners.upstream_locators._checkout_revision",
                return_value=_PINNED_TILELANG_REVISION,
            ):
                partial = UpstreamSourceLocatorScanner().scan(
                    _context(tilelang_root=root)
                )
            self.assertIs(partial.run.completeness, ScanCompleteness.PARTIAL)
            self.assertIn("INV_EVIDENCE_UNRESOLVED", partial.run.diagnostic_codes)

            with patch(
                "tilesight_for_tilelang.catalog.inventory.scanners.upstream_locators._checkout_revision",
                return_value="0" * 40,
            ):
                mismatch = UpstreamSourceLocatorScanner().scan(
                    _context(tilelang_root=root)
                )
            self.assertIs(mismatch.run.completeness, ScanCompleteness.FAILED)
            self.assertEqual(
                mismatch.run.diagnostic_codes,
                ("INV_UPSTREAM_REVISION_MISMATCH",),
            )

    def test_cpp_locator_rejects_comment_and_unrelated_identifier_tokens(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b2_cpp_anchor_"
        ) as directory:
            root = Path(directory)
            _write_synthetic_tilelang_root(root)
            locator = next(
                item
                for item in _catalog_locators()
                if item.symbol == "TIR_REGISTER_TL_TILE_OP(Gemm, gemm)"
            )
            (root / locator.relative_path).write_text(
                'const char* ordinary = "TIR_REGISTER_TL_TILE_OP(Gemm, gemm)";\n'
                'const char* raw = R"(TIR_REGISTER_TL_TILE_OP(Gemm, gemm))";\n'
                'TVM_REGISTER_OP("tl.tileop.wgmma_gemm")\n'
                '    .set_attr("description", "TLOpBuilder");\n'
                'TVM_REGISTER_OP("unrelated")\n'
                '    .set_attr<OpBuilderFunc>("TLOpBuilder", nullptr);\n'
                "int Gemm = 0;\n"
                "int gemm = 0;\n",
                encoding="utf-8",
            )
            generic = next(
                item for item in _catalog_locators() if item.symbol == "Gemm lowering"
            )
            (root / generic.relative_path).write_text(
                'const char* fake = "Gemm lowering";\nint NotGemmishAtAll = 0;\n',
                encoding="utf-8",
            )
            with patch(
                "tilesight_for_tilelang.catalog.inventory.scanners.upstream_locators._checkout_revision",
                return_value=_PINNED_TILELANG_REVISION,
            ):
                result = UpstreamSourceLocatorScanner().scan(
                    _context(tilelang_root=root)
                )
        self.assertIs(result.run.completeness, ScanCompleteness.PARTIAL)
        observed_symbols = {_payload(item)["symbol"] for item in result.observations}
        self.assertNotIn(locator.symbol, observed_symbols)
        self.assertNotIn(
            'TVM_REGISTER_OP("tl.tileop.wgmma_gemm")/TLOpBuilder',
            observed_symbols,
        )
        self.assertNotIn(generic.symbol, observed_symbols)

    def test_cpp_anchor_grammar_handles_adjacent_and_escaped_literals(self):
        _, description = _cpp_symbol_anchors(
            'TVM_REGISTER_OP("tl.tileop.wgmma_gemm")/TLOpBuilder',
            'TVM_REGISTER_OP("tl.tileop.wgmma_gemm")'
            '.set_attr("description", "TLOpBuilder");',
        )
        self.assertEqual(description, ())
        _, prefixed_macro = _cpp_symbol_anchors(
            "TIR_REGISTER_TL_TILE_OP(Gemm, gemm)",
            "FAKE_TIR_REGISTER_TL_TILE_OP(Gemm, gemm);",
        )
        self.assertEqual(prefixed_macro, ())
        _, prefixed_tvm = _cpp_symbol_anchors(
            'TVM_REGISTER_OP("tl.tileop.wgmma_gemm")/TLOpBuilder',
            'FAKE_TVM_REGISTER_OP("tl.tileop.wgmma_gemm")'
            '.set_attr<OpBuilderFunc>("TLOpBuilder", nullptr);',
        )
        self.assertEqual(prefixed_tvm, ())
        _, nested_builder = _cpp_symbol_anchors(
            'TVM_REGISTER_OP("tl.tileop.wgmma_gemm")/TLOpBuilder',
            'TVM_REGISTER_OP("tl.tileop.wgmma_gemm")'
            '.set_attr<Other>("x", [] {'
            'obj.set_attr<OpBuilderFunc>("TLOpBuilder", nullptr);'
            "return 0; });",
        )
        self.assertEqual(nested_builder, ())
        for detached_operator in ("+", ","):
            _, detached_builder = _cpp_symbol_anchors(
                'TVM_REGISTER_OP("tl.tileop.wgmma_gemm")/TLOpBuilder',
                'TVM_REGISTER_OP("tl.tileop.wgmma_gemm") '
                + detached_operator
                + ' other.set_attr<OpBuilderFunc>("TLOpBuilder", nullptr);',
            )
            self.assertEqual(detached_builder, ())
        _, substring = _cpp_symbol_anchors("Gemm lowering", "int NotGemmishAtAll = 0;")
        self.assertEqual(substring, ())
        _, emitted = _cpp_symbol_anchors(
            "__launch_bounds__ rendering",
            'stream << "prefix \\" " "__launch_bounds__(";',
        )
        self.assertEqual(emitted, ("__launch_bounds__",))
        _, nested_literal = _cpp_symbol_anchors(
            "__launch_bounds__ rendering",
            'stream << invoke([] { const char* fake = "__launch_bounds__("; '
            "return 0; });",
        )
        self.assertEqual(nested_literal, ())
        _, split_literal = _cpp_symbol_anchors(
            "__launch_bounds__ rendering",
            'stream << "__launch_" << runtime_value << "bounds__(";',
        )
        self.assertEqual(split_literal, ())


if __name__ == "__main__":
    unittest.main()

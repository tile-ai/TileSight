from __future__ import annotations

import dataclasses
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# Registry inspection is intentionally live rather than catalog-derived.  Import
# the built-in producer explicitly so this module has a self-contained bootstrap
# boundary and never depends on another test module's import order.
import tilesight_for_tilelang.semantic_extractor as _builtin_semantic_handlers  # noqa: F401
from tests.catalog_inventory_session_fixture import (
    real_source_inventory_results,
    real_source_inventory_scan_passes,
)
from tilesight_for_tilelang.catalog import build_stage_a_catalog
from tilesight_for_tilelang.catalog.inventory import (
    InventoryContext,
    InventoryScannerCatalog,
    ObservationKind,
    ScanCompleteness,
    ScannerResult,
    ScannerRun,
    default_inventory_scanner_registry,
)
from tilesight_for_tilelang.catalog.inventory.scanners import (
    PermanentTestClaimScanner,
    SemanticHandlerScanner,
)
from tilesight_for_tilelang.catalog.types import (
    ArtifactInstructionSurface,
    ComponentKind,
    TileLangSurface,
)
from tilesight_for_tilelang.semantic_handler_registry import (
    registered_semantic_tileop_handlers,
    registered_semantic_tileop_names,
)

_ADAPTER_REVISION = "1" * 40


def _context(*, tests_root: Path | None = None) -> InventoryContext:
    return InventoryContext(
        REPO_ROOT.resolve(),
        (REPO_ROOT / "src" / "tilesight_for_tilelang").resolve(),
        (tests_root or REPO_ROOT / "tests").resolve(),
        build_stage_a_catalog(),
        _ADAPTER_REVISION,
        "tilelang-v0.1.12-sm90a-v1",
        "sm_90a",
    )


def _payload(observation):
    return dict(observation.normalized_payload)


def _injected_semantic_handler(*_args):
    return None


class RegistryInspectionTest(unittest.TestCase):
    def test_semantic_inspection_is_generated_from_the_live_registry(self):
        registrations = registered_semantic_tileop_handlers()
        self.assertEqual(
            tuple(item.call_identity for item in registrations),
            registered_semantic_tileop_names(),
        )
        self.assertEqual(len(registrations), 8)
        self.assertEqual(
            {item.call_identity for item in registrations},
            {
                "tl.tileop.atomicadd",
                "tl.tileop.async_copy",
                "tl.tileop.copy",
                "tl.tileop.fill",
                "tl.tileop.gemm",
                "tl.tileop.reduce",
                "tl.tileop.tma_copy",
                "tl.tileop.wgmma_gemm",
            },
        )

        import tilesight_for_tilelang.semantic_handler_registry as handler_registry

        handlers = vars(handler_registry)["_HANDLERS"]
        with patch.dict(
            handlers,
            {**handlers, "tl.tileop.injected": _injected_semantic_handler},
            clear=True,
        ):
            snapshot = registered_semantic_tileop_handlers()
            self.assertIn(
                "tl.tileop.injected", {item.call_identity for item in snapshot}
            )
        self.assertNotIn("tl.tileop.injected", registered_semantic_tileop_names())



class B1ScannerTest(unittest.TestCase):
    def test_default_scanners_share_one_session_snapshot_and_are_complete(self):
        registry = default_inventory_scanner_registry()
        b1_scanner_ids = {
            "builtin.permanent_test_claims",
            "builtin.semantic_handlers",
        }
        self.assertTrue(
            b1_scanner_ids.issubset({item.scanner_id for item in registry.scanners()})
        )
        first = real_source_inventory_results()
        self.assertIs(first, real_source_inventory_results())
        self.assertEqual(real_source_inventory_scan_passes(), 1)
        by_id = {item.run.scanner_id: item for item in first}
        self.assertTrue(
            all(
                by_id[scanner_id].run.completeness is ScanCompleteness.COMPLETE
                for scanner_id in b1_scanner_ids
            )
        )
        self.assertEqual(len(by_id["builtin.semantic_handlers"].observations), 8)
        self.assertEqual(len(by_id["builtin.permanent_test_claims"].observations), 9)

    def test_permanent_tests_use_context_root_not_caller_working_directory(self):
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(REPO_ROOT / "src")
        code = """
import json
import sys
from pathlib import Path

from tilesight_for_tilelang.catalog import build_stage_a_catalog
from tilesight_for_tilelang.catalog.inventory import InventoryContext
from tilesight_for_tilelang.catalog.inventory.scanners import PermanentTestClaimScanner

root = Path(sys.argv[1]).resolve()
context = InventoryContext(
    root,
    root / "src" / "tilesight_for_tilelang",
    root / "tests",
    build_stage_a_catalog(),
    "1" * 40,
    "tilelang-v0.1.12-sm90a-v1",
    "sm_90a",
)
result = PermanentTestClaimScanner().scan(context)
payloads = [dict(item.normalized_payload) for item in result.observations]
print(json.dumps({
    "completeness": result.run.completeness.value,
    "count": len(payloads),
    "all_discovered": all(item["runtime_discovered"] for item in payloads),
    "all_passed": all(item["runtime_passed"] for item in payloads),
}))
"""
        with tempfile.TemporaryDirectory() as directory:
            completed = subprocess.run(
                (sys.executable, "-c", code, str(REPO_ROOT)),
                cwd=directory,
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["completeness"], "complete")
        self.assertEqual(payload["count"], 9)
        self.assertTrue(payload["all_discovered"])
        self.assertTrue(payload["all_passed"])

    def test_real_observations_have_unique_catalog_owners(self):
        context = _context()
        results = {
            item.run.scanner_id: item for item in real_source_inventory_results()
        }
        catalog = context.catalog_registry

        semantic_surfaces = tuple(
            item for item in catalog.surfaces() if type(item) is TileLangSurface
        )
        for observation in results["builtin.semantic_handlers"].observations:
            call_identity = _payload(observation)["call_identity"]
            owners = tuple(
                surface
                for surface in semantic_surfaces
                if any(
                    selector.value == call_identity for selector in surface.selectors
                )
            )
            self.assertEqual(len(owners), 1, observation.subject_key)

        tests = {item.id: item for item in catalog.tests()}
        for observation in results["builtin.permanent_test_claims"].observations:
            payload = _payload(observation)
            descriptor = tests[payload["test_id"]]
            self.assertEqual(payload["rule_ids"], descriptor.rule_ids)
            self.assertEqual(
                payload["expected_policy"], descriptor.expected_policy.value
            )
            self.assertEqual(payload["evidence_kind"], descriptor.evidence_kind.value)
            self.assertTrue(payload["runtime_discovered"])
            self.assertTrue(payload["runtime_passed"])
            self.assertFalse(payload["runtime_skipped"])

    def test_registry_rejects_duplicate_ids_and_authority_scopes(self):
        class FakeScanner:
            scanner_id = "test.scanner.one"
            scanner_version = "1.0"
            scope_id = "test.scope"
            observation_kinds = (ObservationKind.SEMANTIC_HANDLER,)

            def scan(self, _context):
                raise AssertionError("not used")

        class DuplicateIdScanner(FakeScanner):
            scope_id = "test.other_scope"

        class DuplicateAuthorityScanner(FakeScanner):
            scanner_id = "test.scanner.two"

        catalog = InventoryScannerCatalog()
        catalog.extend((FakeScanner(), DuplicateIdScanner()))
        with self.assertRaisesRegex(ValueError, "ID already"):
            catalog.freeze()
        catalog = InventoryScannerCatalog()
        catalog.extend((FakeScanner(), DuplicateAuthorityScanner()))
        with self.assertRaisesRegex(ValueError, "authority already"):
            catalog.freeze()

    def test_frozen_registration_rejects_runtime_identity_drift(self):
        class MutableScanner:
            scanner_id = "test.mutable"
            scanner_version = "1.0"
            scope_id = "test.mutable_scope"
            observation_kinds = (ObservationKind.SEMANTIC_HANDLER,)

            def scan(self, _context):
                return ScannerResult(
                    ScannerRun(
                        self.scanner_id,
                        self.scanner_version,
                        self.scope_id,
                        ScanCompleteness.COMPLETE,
                        (),
                        (),
                    ),
                    (),
                )

        scanner = MutableScanner()
        catalog = InventoryScannerCatalog()
        catalog.register(scanner)
        registry = catalog.freeze()
        registration = registry.registrations()[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            registration.scope_id = "forged"
        scanner.scanner_id = "test.drifted"
        with self.assertRaisesRegex(ValueError, "identity drifted"):
            registry.scan_all(_context())

    def test_frozen_registration_rejects_kind_and_post_scan_drift(self):
        class MutableScanner:
            scanner_id = "test.mutable_kinds"
            scanner_version = "1.0"
            scope_id = "test.mutable_kind_scope"
            observation_kinds = (ObservationKind.SEMANTIC_HANDLER,)

            def scan(self, _context):
                return ScannerResult(
                    ScannerRun(
                        self.scanner_id,
                        self.scanner_version,
                        self.scope_id,
                        ScanCompleteness.COMPLETE,
                        (),
                        (),
                    ),
                    (),
                )

        scanner = MutableScanner()
        catalog = InventoryScannerCatalog()
        catalog.register(scanner)
        registry = catalog.freeze()
        scanner.observation_kinds = (ObservationKind.ARTIFACT_PROVIDER,)
        with self.assertRaisesRegex(ValueError, "identity drifted"):
            registry.scan_all(_context())

        scanner = MutableScanner()
        catalog = InventoryScannerCatalog()
        catalog.register(scanner)
        registry = catalog.freeze()
        scanner.scope_id = "test.drifted_kind_scope"
        with self.assertRaisesRegex(ValueError, "identity drifted"):
            registry.scan_all(_context())

        class PostScanMutableScanner(MutableScanner):
            scanner_id = "test.post_scan_mutable"
            scope_id = "test.post_scan_mutable_scope"

            def scan(self, _context):
                result = super().scan(_context)
                self.scanner_version = "2.0"
                return result

        scanner = PostScanMutableScanner()
        catalog = InventoryScannerCatalog()
        catalog.register(scanner)
        registry = catalog.freeze()
        with self.assertRaisesRegex(ValueError, "identity drifted"):
            registry.scan_all(_context())

    def test_scanner_evidence_failures_are_explicit_states(self):
        import tilesight_for_tilelang.catalog.inventory.scanners.semantic_handlers as semantic_scanner_module

        original_semantic_evidence = semantic_scanner_module.symbol_evidence
        calls = 0

        def fail_one_semantic(context, symbol):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError("source unavailable")
            return original_semantic_evidence(context, symbol)

        with patch.object(
            semantic_scanner_module,
            "symbol_evidence",
            side_effect=fail_one_semantic,
        ):
            semantic_result = SemanticHandlerScanner().scan(_context())
        self.assertIs(semantic_result.run.completeness, ScanCompleteness.PARTIAL)
        self.assertEqual(semantic_result.run.diagnostic_codes, ("INV_SCANNER_PARTIAL",))
        self.assertGreater(len(semantic_result.observations), 0)

    def test_source_less_live_objects_are_partial_not_escaped(self):
        import tilesight_for_tilelang.semantic_handler_registry as handler_registry

        handlers = vars(handler_registry)["_HANDLERS"]
        with patch.dict(
            handlers,
            {**handlers, "tl.tileop.source_less": len},
            clear=True,
        ):
            semantic_result = SemanticHandlerScanner().scan(_context())
        self.assertIs(semantic_result.run.completeness, ScanCompleteness.PARTIAL)
        self.assertEqual(semantic_result.run.diagnostic_codes, ("INV_SCANNER_PARTIAL",))
        self.assertEqual(len(semantic_result.observations), len(handlers))
        self.assertNotIn(
            "semantic_handler:tl.tileop.source_less",
            {item.subject_key for item in semantic_result.observations},
        )




    def test_unregistered_handler_and_provider_are_observed_not_owned(self):
        context = _context()
        catalog = context.catalog_registry

        import tilesight_for_tilelang.semantic_handler_registry as handler_registry

        handlers = vars(handler_registry)["_HANDLERS"]
        with patch.dict(
            handlers,
            {**handlers, "tl.tileop.injected": _injected_semantic_handler},
            clear=True,
        ):
            observations = SemanticHandlerScanner().scan(context).observations
        injected = next(
            item
            for item in observations
            if _payload(item)["call_identity"] == "tl.tileop.injected"
        )
        semantic_owners = tuple(
            surface
            for surface in catalog.surfaces()
            if type(surface) is TileLangSurface
            and any(
                selector.value == "tl.tileop.injected" for selector in surface.selectors
            )
        )
        self.assertEqual(semantic_owners, ())
        self.assertEqual(injected.kind, ObservationKind.SEMANTIC_HANDLER)

    def test_unregistered_test_claim_is_observed_and_scanner_becomes_partial(self):
        with tempfile.TemporaryDirectory(
            dir=REPO_ROOT, prefix="b1_injected_claim_"
        ) as directory:
            source = Path(directory) / "test_injected_claim.py"
            source.write_text(
                "from tests.catalog_coverage import covers_catalog_rules as catalog_cover\n"
                "from tilesight_for_tilelang.catalog.types import FallbackPolicy\n"
                "class InjectedTest:\n"
                "    @catalog_cover(\n"
                "        test_id='TEST.SEM.INJECTED.999',\n"
                "        rule_ids=('SEM.COVERAGE.REGISTERED_SURFACES.002',),\n"
                "        expected_policy=FallbackPolicy.REJECT,\n"
                "    )\n"
                "    def test_injected(self):\n"
                "        pass\n",
                encoding="utf-8",
            )
            result = PermanentTestClaimScanner().scan(
                _context(tests_root=Path(directory))
            )
        self.assertEqual(len(result.observations), 1)
        self.assertEqual(
            _payload(result.observations[0])["test_id"], "TEST.SEM.INJECTED.999"
        )
        self.assertNotIn(
            "TEST.SEM.INJECTED.999",
            {item.id for item in build_stage_a_catalog().tests()},
        )
        self.assertIn(
            result.run.completeness,
            (ScanCompleteness.COMPLETE, ScanCompleteness.PARTIAL),
        )

    def test_missing_test_root_fails_closed(self):
        missing = (REPO_ROOT / "missing-stage-b-tests-root").resolve()
        result = PermanentTestClaimScanner().scan(_context(tests_root=missing))
        self.assertIs(result.run.completeness, ScanCompleteness.FAILED)
        self.assertEqual(result.run.diagnostic_codes, ("INV_SCANNER_FAILED",))
        self.assertEqual(result.observations, ())

    def test_skipped_permanent_test_is_explicitly_partial(self):
        from tilesight_for_tilelang.catalog.providers import resolve_python_symbol

        descriptor = build_stage_a_catalog().tests()[0]
        method = resolve_python_symbol(descriptor.unittest_symbol)
        with patch.object(method, "__unittest_skip__", True, create=True):
            result = PermanentTestClaimScanner().scan(_context())
        observation = next(
            item
            for item in result.observations
            if _payload(item)["test_id"] == descriptor.id
        )
        self.assertIs(result.run.completeness, ScanCompleteness.PARTIAL)
        self.assertTrue(_payload(observation)["runtime_skipped"])
        self.assertFalse(_payload(observation)["runtime_passed"])
        self.assertEqual(result.run.diagnostic_codes, ("INV_EVIDENCE_UNRESOLVED",))

    def test_individual_scanners_expose_frozen_scope_contracts(self):
        scanners = (
            PermanentTestClaimScanner(),
            SemanticHandlerScanner(),
        )
        for scanner in scanners:
            with self.subTest(scanner=scanner.scanner_id):
                self.assertTrue(scanner.scanner_id.startswith("builtin."))
                self.assertEqual(scanner.scanner_version, "1.0")
                self.assertTrue(scanner.scope_id.startswith("adapter."))
                self.assertEqual(
                    scanner.observation_kinds,
                    tuple(
                        sorted(scanner.observation_kinds, key=lambda item: item.value)
                    ),
                )


if __name__ == "__main__":
    unittest.main()

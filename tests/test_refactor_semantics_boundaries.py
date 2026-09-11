"""M2 identity and bounded maintenance-scanner relocation checks."""
import importlib

import pytest


@pytest.mark.parametrize("old,new", [
    ("entry", "model.frontend.entry"),
    ("ir_utils", "model.frontend.ir"),
    ("tilelang_compat", "model.frontend.compat"),
    ("source_normalization", "model.frontend.normalization"),
    ("_tileops.entry_provider", "model.frontend.tileops"),
    ("semantic_extractor", "model.semantics.extract"),
    ("semantic_literals", "model.semantics.literals"),
    ("semantic_handler_registry", "model.semantics.registry"),
])
def test_compatibility_names_share_live_module_state(old, new):
    assert importlib.import_module("tilesight_for_tilelang." + old) is importlib.import_module("tilesight_for_tilelang." + new)


def test_builtin_handler_public_identity_does_not_fake_source_module():
    from tilesight_for_tilelang.model.semantics import extract, registry
    from tilesight_for_tilelang.catalog.providers import resolve_python_symbol
    for record in registry.registered_semantic_tileop_handlers():
        handler = registry.get_semantic_tileop_handler(record.call_identity)
        assert handler.__module__ == extract.__name__
        assert record.implementation_symbol.startswith("tilesight_for_tilelang.semantic_extractor.")
        assert resolve_python_symbol(record.implementation_symbol) is handler


def test_external_handler_identity_is_not_rewritten(monkeypatch):
    from tilesight_for_tilelang.model.semantics import registry
    monkeypatch.setattr(registry, "_HANDLERS", {})

    @registry.register_semantic_tileop_handler("test.external")
    def external_handler(*args):
        return args

    record, = registry.registered_semantic_tileop_handlers()
    assert record.implementation_symbol == f"{external_handler.__module__}.{external_handler.__qualname__}"


def test_diagnostic_scanner_recognizes_canonical_and_legacy_imports(tmp_path):
    from tilesight_for_tilelang.catalog import build_stage_a_catalog
    from tilesight_for_tilelang.catalog.inventory.registry import InventoryContext
    from tilesight_for_tilelang.catalog.inventory.scanners.diagnostics import ProductionDiagnosticScanner

    package = tmp_path / "tilesight_for_tilelang"
    package.mkdir()
    (package / "sample.py").write_text(
        "from tilesight_for_tilelang.models import Diagnostic as Legacy\n"
        "from tilesight_for_tilelang.contracts.core import Diagnostic as Canonical\n"
        "from tilesight_for_tilelang.vnext_schema import _error as old_error\n"
        "from tilesight_for_tilelang.contracts.schema.common import _error as new_error\n"
        "Legacy('OLD', 'error', 'old')\n"
        "Canonical('NEW', 'error', 'new')\n"
        "old_error('OLD_WRAPPED', 'old')\n"
        "new_error('NEW_WRAPPED', 'new')\n",
        encoding="utf-8",
    )
    context = InventoryContext(tmp_path, package, tmp_path / "tests", build_stage_a_catalog(), "1" * 40, "test-profile", "sm_90a")
    result = ProductionDiagnosticScanner().scan(context)
    payloads = [dict(item.normalized_payload) for item in result.observations]
    assert {item["code"] for item in payloads} == {"OLD", "NEW", "OLD_WRAPPED", "NEW_WRAPPED"}
    assert {item["evidence_status"] for item in payloads} == {"resolved"}

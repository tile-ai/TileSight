"""Behavioral boundaries for the M1 canonical vNext contracts."""
from __future__ import annotations

from dataclasses import is_dataclass, replace
import importlib
from pathlib import Path
import subprocess
import sys
from typing import get_type_hints
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


class RefactorVNextContractTest(unittest.TestCase):
    def test_legacy_types_and_helpers_resolve_to_one_canonical_owner(self):
        from tilesight_for_tilelang import semantic_order, vnext_codec, vnext_schema
        from tilesight_for_tilelang.contracts import relations
        from tilesight_for_tilelang.contracts.codec.vnext import _type_registry
        from tilesight_for_tilelang.contracts.schema.common import _error
        from tilesight_for_tilelang.contracts.schema.execution import KernelExecutionSelection
        from tilesight_for_tilelang.contracts.schema.validation import (
            physical_group_coverage_signature,
        )
        from tilesight_for_tilelang.model import codec
        from tilesight_for_tilelang.model.validation.resolution import (
            _validate_resolution_references,
        )

        self.assertEqual(len(vnext_schema.__all__), 106)
        schema_types = {
            name: getattr(vnext_schema, name)
            for name in vnext_schema.__all__
            if isinstance(getattr(vnext_schema, name), type)
            and is_dataclass(getattr(vnext_schema, name))
        }
        self.assertEqual(len(schema_types), 69)
        registry = _type_registry()
        # New contracts use canonical modules, not the frozen legacy facade.
        canonical_only = {"KernelExecutionSelection": KernelExecutionSelection}
        self.assertEqual(set(registry), {*schema_types, "Diagnostic", "FactSource", *canonical_only})
        self.assertFalse(hasattr(vnext_schema, "KernelExecutionSelection"))
        for name, value_type in registry.items():
            with self.subTest(contract=name):
                if name in canonical_only:
                    self.assertIs(canonical_only[name], value_type)
                else:
                    self.assertIs(getattr(vnext_schema, name), value_type)
                self.assertIs(
                    getattr(importlib.import_module(value_type.__module__), name),
                    value_type,
                )
                # Runtime validation resolves annotations in each owner's module.
                self.assertIsInstance(get_type_hints(value_type), dict)
        self.assertIs(vnext_schema._error, _error)
        self.assertIs(
            vnext_schema.physical_group_coverage_signature,
            physical_group_coverage_signature,
        )
        self.assertIs(
            vnext_schema._validate_resolution_references,
            _validate_resolution_references,
        )
        self.assertIs(semantic_order, relations)
        self.assertIs(vnext_codec.encode_analysis_plan_bundle, codec.encode_analysis_plan_bundle)
        self.assertIs(vnext_codec.decode_analysis_plan_bundle, codec.decode_analysis_plan_bundle)

    def test_cold_contract_and_schema_imports_do_not_load_model_or_backends(self):
        code = """
import sys
sys.path.insert(0, sys.argv[1])
from tilesight_for_tilelang.contracts.codec.vnext import _type_registry
from tilesight_for_tilelang.contracts.schema.bundle import AnalysisPlanBundle
from tilesight_for_tilelang.contracts.schema.execution import KernelExecutionSelection
from tilesight_for_tilelang import vnext_schema
blocked_roots = (
    'tilesight_for_tilelang.model',
    'tilesight_for_tilelang.schedule_resolver',
    'tilesight_for_tilelang.semantic_extractor',
    'tilelang', 'tvm', 'tilesight',
)
blocked = [
    name for name in sys.modules
    if any(name == root or name.startswith(root + '.') for root in blocked_roots)
]
assert not blocked, blocked
assert len(_type_registry()) == 72
assert _type_registry()['KernelExecutionSelection'] is KernelExecutionSelection
assert not hasattr(vnext_schema, 'KernelExecutionSelection')
assert vnext_schema.AnalysisPlanBundle is AnalysisPlanBundle
"""
        result = subprocess.run(
            [sys.executable, "-I", "-c", code, str(REPO_ROOT / "src")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_public_codec_keeps_complete_postconditions_by_default(self):
        from tests.test_vnext_phase0_contracts import _valid_bundle
        from tilesight_for_tilelang.contracts.codec.vnext import _encode
        from tilesight_for_tilelang.vnext_codec import (
            decode_analysis_plan_bundle,
            encode_analysis_plan_bundle,
        )

        valid = _valid_bundle()
        bad = replace(
            valid,
            resolved_schedule=replace(valid.resolved_schedule, phases=()),
        )
        payload = _encode(bad)
        # The tagged structure is decodable, but the schedule drops its actions.
        self.assertEqual(decode_analysis_plan_bundle(payload, validate=False), bad)
        with self.assertRaisesRegex(ValueError, "invalid vNext plan bundle:"):
            encode_analysis_plan_bundle(bad)
        with self.assertRaisesRegex(ValueError, "invalid vNext plan bundle:"):
            decode_analysis_plan_bundle(payload)


if __name__ == "__main__":
    unittest.main()

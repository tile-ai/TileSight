"""Structural reporting stays pure while legacy validation remains strict."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _payload(*stages):
    from tilesight_for_tilelang.contracts.results.profile import AdapterProfileReport
    from tilesight_for_tilelang.contracts.results.validation import require_structural_report

    payload = require_structural_report(AdapterProfileReport(None, None, None, None))
    payload["stages"] = [
        {"stage": name, "status": status, "requested": True}
        for name, status in stages
    ]
    return payload


class RefactorReportValidationTest(unittest.TestCase):
    def test_structural_api_accepts_shape_but_legacy_still_decodes_semantics(self):
        from tilesight_for_tilelang.contracts.errors import ArtifactValidationError
        from tilesight_for_tilelang.contracts.results.validation import (
            require_structural_report_payload,
        )
        from tilesight_for_tilelang.report_validation import require_valid_report_payload

        payload = _payload(("semantic", "complete"), ("readiness", "complete"))
        payload.update(semantic_plan={}, semantic_analysis={}, readiness={})
        self.assertEqual(require_structural_report_payload(payload), payload)
        with self.assertRaisesRegex(ArtifactValidationError, "embedded vNext artifact is invalid"):
            require_valid_report_payload(payload)

    def test_strict_error_order_keeps_semantic_decode_before_readiness_shape(self):
        from tilesight_for_tilelang.contracts.errors import ArtifactValidationError
        from tilesight_for_tilelang.report_validation import require_valid_report_payload

        payload = _payload(("semantic", "complete"), ("readiness", "complete"))
        payload["semantic_plan"] = {}
        with patch(
            "tilesight_for_tilelang.model.codec.decode_analysis_plan_bundle",
            side_effect=ValueError("semantic-first"),
        ) as decoder:
            with self.assertRaisesRegex(
                ArtifactValidationError,
                "embedded vNext artifact is invalid: ValueError: semantic-first",
            ):
                require_valid_report_payload(payload)
            decoder.assert_called_once_with({})

    def test_strict_error_order_keeps_readiness_decode_before_numeric_tail(self):
        from tilesight_for_tilelang.contracts.errors import ArtifactValidationError
        from tilesight_for_tilelang.report_validation import require_valid_report_payload

        payload = _payload(("readiness", "complete"))
        payload.update(semantic_analysis={}, readiness={}, numeric_results="invalid")
        with patch(
            "tilesight_for_tilelang.model.lowering.codec.decode_lowering_contract",
            side_effect=TypeError("readiness-first"),
        ) as decoder:
            with self.assertRaisesRegex(
                ArtifactValidationError,
                "embedded readiness artifact is invalid: TypeError: readiness-first",
            ):
                require_valid_report_payload(payload)
            decoder.assert_called_once_with({})

    def test_envelope_and_shape_checks_run_before_their_model_decoders(self):
        from tilesight_for_tilelang.contracts.errors import ArtifactValidationError
        from tilesight_for_tilelang.report_validation import require_valid_report_payload

        payload = _payload(("semantic", "complete"))
        with patch("tilesight_for_tilelang.model.codec.decode_analysis_plan_bundle") as decoder:
            with self.assertRaisesRegex(ArtifactValidationError, "requires a semantic plan"):
                require_valid_report_payload(payload)
            payload["schema_version"] = "invalid"
            with self.assertRaisesRegex(ArtifactValidationError, "unsupported report schema"):
                require_valid_report_payload(payload)
            decoder.assert_not_called()

    def test_public_namespace_and_pure_standalone_validators_are_same_objects(self):
        from tilesight_for_tilelang import public_contracts, report_validation
        from tilesight_for_tilelang.contracts.results import legacy, validation
        from tilesight_for_tilelang.model.validation import profile

        self.assertIs(public_contracts, legacy)
        self.assertIs(vars(public_contracts), vars(legacy))
        self.assertIs(report_validation, profile)
        self.assertIs(profile._REGISTERED, validation._REGISTERED)
        self.assertIs(profile._decode_typed, validation._decode_typed)
        for name in (
            "require_valid_model_performance_report_payload",
            "require_valid_numeric_request_result_payload",
            "require_valid_numeric_request_result",
        ):
            self.assertIs(getattr(profile, name), getattr(validation, name))

    def test_cold_structural_validation_does_not_import_model_or_report(self):
        code = """
import sys
sys.path.insert(0, sys.argv[1])
from tilesight_for_tilelang.contracts.results.profile import AdapterProfileReport
from tilesight_for_tilelang.contracts.results.validation import require_structural_report
require_structural_report(AdapterProfileReport(None, None, None, None))
for name in sys.modules:
    assert not any(name == root or name.startswith(root + '.') for root in (
        'tilesight_for_tilelang.model', 'tilesight_for_tilelang.report',
        'tilelang', 'tvm', 'tilesight',
    )), name
assert 'tilesight_for_tilelang.public_contracts' not in sys.modules
"""
        result = subprocess.run(
            [sys.executable, "-I", "-c", code, str(ROOT / "src")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()

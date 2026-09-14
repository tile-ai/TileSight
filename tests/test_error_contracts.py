from __future__ import annotations

import ast
import errno
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tilesight_for_tilelang.errors import (
    ARTIFACT_INVALID,
    RESOURCE_EXHAUSTED,
    is_confirmed_resource_exhaustion,
)
from tilesight_for_tilelang.models import Diagnostic, StageResult
from tilesight_for_tilelang.public_contracts import (
    REPORT_SCHEMA_VERSION,
    AdapterProfileReport,
)
from tilesight_for_tilelang.report_validation import (
    require_valid_report,
    require_valid_report_payload,
)
from tilesight_for_tilelang.serialization import dumps


class PrimFunc:
    def script(self):
        return "fake tir"


class EmptyCompiled:
    def get_kernel_source(self, *, kernel_only):
        return ""


class ErrorContractTest(unittest.TestCase):
    def test_exception_text_is_not_used_in_branch_conditions(self):
        source_root = Path(__file__).resolve().parents[1] / "src/tilesight_for_tilelang"
        violations = []
        for path in source_root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for handler in (
                node for node in ast.walk(tree) if isinstance(node, ast.ExceptHandler)
            ):
                if not handler.name:
                    continue
                conditions = [
                    node.test
                    for node in ast.walk(handler)
                    if isinstance(node, (ast.If, ast.While, ast.IfExp))
                ]
                for condition in conditions:
                    for node in ast.walk(condition):
                        reads_text = (
                            isinstance(node, ast.Call)
                            and isinstance(node.func, ast.Name)
                            and node.func.id == "str"
                            and any(
                                isinstance(argument, ast.Name)
                                and argument.id == handler.name
                                for argument in node.args
                            )
                        ) or (
                            isinstance(node, ast.Attribute)
                            and isinstance(node.value, ast.Name)
                            and node.value.id == handler.name
                            and node.attr in {"message", "args"}
                        )
                        if reads_text:
                            violations.append(f"{path.name}:{node.lineno}")
        self.assertEqual(violations, [])

    def test_boundary_is_an_open_dotted_namespace(self):
        diagnostic = Diagnostic(
            "CUSTOM_FAILURE",
            "error",
            "failed",
            boundary="third_party.experimental_backend.call",
        )
        payload = json.loads(dumps(diagnostic))
        self.assertEqual(payload["boundary"], "third_party.experimental_backend.call")
        for boundary in ("bad..boundary", "bad. boundary"):
            with self.subTest(boundary=boundary), self.assertRaisesRegex(
                ValueError, "dotted namespace"
            ):
                Diagnostic("BAD", "error", "bad", boundary=boundary)

    def test_resource_exhaustion_requires_typed_evidence(self):
        self.assertTrue(is_confirmed_resource_exhaustion(MemoryError()))
        self.assertTrue(
            is_confirmed_resource_exhaustion(OSError(errno.ENOSPC, "disk full"))
        )
        self.assertFalse(
            is_confirmed_resource_exhaustion(RuntimeError("CUDA out of memory"))
        )






    def test_v03_report_validation_recomputes_status_and_rejects_nonfinite(self):
        report = AdapterProfileReport(
            None,
            None,
            None,
            None,
            stages=(
                StageResult("entry", "complete"),
                StageResult("semantic", "partial"),
            ),
        )
        payload = require_valid_report(report)
        self.assertEqual(payload["schema_version"], REPORT_SCHEMA_VERSION)
        self.assertEqual(payload["overall_status"], "partial")
        payload["overall_status"] = "complete"
        with self.assertRaisesRegex(ValueError, "differs from stages"):
            require_valid_report_payload(payload)
        payload["overall_status"] = "partial"
        payload["hidden"] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            require_valid_report_payload(payload)


if __name__ == "__main__":
    unittest.main()

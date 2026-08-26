from __future__ import annotations

import ast
import errno
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tilesight_for_tilelang.api import (
    _composition_cost_coverage,
    profile,
    profile_primfunc,
)
from tilesight_for_tilelang.compiler import TileLangCompiler
from tilesight_for_tilelang.device import query_cuda_device
from tilesight_for_tilelang.errors import (
    ARTIFACT_INVALID,
    RESOURCE_EXHAUSTED,
    is_confirmed_resource_exhaustion,
)
from tilesight_for_tilelang.models import (
    AdapterProfileReport,
    Diagnostic,
    REPORT_SCHEMA_VERSION,
    StageResult,
)
from tilesight_for_tilelang.outcome import _nonnegative_finite, _positive_finite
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

    def test_contextual_cost_coverage_comes_from_bound_compositions(self):
        binding = SimpleNamespace(
            wave=SimpleNamespace(
                wave_kind="full",
                active_ctas=132,
                resident_ctas_per_sm=1,
            )
        )
        composition = SimpleNamespace(
            records=(
                SimpleNamespace(
                    phase_id="load",
                    status="resolved",
                    fidelity="exact_workload",
                ),
                SimpleNamespace(
                    phase_id="mma",
                    status="resolved",
                    fidelity="mixed_evidence",
                ),
                SimpleNamespace(
                    phase_id="store",
                    status="fallback",
                    fidelity="resource_capacity_bound",
                ),
            )
        )
        coverage = _composition_cost_coverage((binding,), (composition,))
        self.assertEqual(coverage["status"], "resolved")
        self.assertEqual(coverage["exact_count"], 1)
        self.assertEqual(coverage["mixed_evidence_count"], 1)
        self.assertEqual(coverage["capacity_bound_count"], 1)
        self.assertEqual(coverage["unresolved_count"], 0)
        self.assertEqual(coverage["phase_evaluations"], 3)

    def test_cost_coverage_reports_cross_wave_fidelity_as_mixed(self):
        bindings = tuple(
            SimpleNamespace(
                wave=SimpleNamespace(
                    wave_kind=kind,
                    active_ctas=active,
                    resident_ctas_per_sm=1,
                )
            )
            for kind, active in (("full", 132), ("underfilled", 1))
        )
        compositions = (
            SimpleNamespace(
                records=(
                    SimpleNamespace(
                        phase_id="mma",
                        status="resolved",
                        fidelity="exact_workload",
                    ),
                )
            ),
            SimpleNamespace(
                records=(
                    SimpleNamespace(
                        phase_id="mma",
                        status="fallback",
                        fidelity="resource_capacity_bound",
                    ),
                )
            ),
        )
        coverage = _composition_cost_coverage(bindings, compositions)
        self.assertEqual(coverage["unique_phase_count"], 1)
        self.assertEqual(coverage["exact_count"], 0)
        self.assertEqual(coverage["mixed_evidence_count"], 1)
        self.assertEqual(coverage["capacity_bound_count"], 0)
        self.assertEqual(coverage["phase_evaluations"], 2)
        self.assertEqual(coverage["evaluation_counts"]["exact_count"], 1)
        self.assertEqual(coverage["evaluation_counts"]["capacity_bound_count"], 1)

    def test_boundary_is_public_open_namespace(self):
        diagnostic = Diagnostic(
            "CUSTOM_FAILURE",
            "error",
            "failed",
            boundary="third_party.experimental_backend.call",
        )
        payload = json.loads(dumps(diagnostic))
        self.assertEqual(payload["boundary"], "third_party.experimental_backend.call")
        with self.assertRaisesRegex(ValueError, "dotted namespace"):
            Diagnostic("BAD", "error", "bad", boundary="bad..boundary")
        with self.assertRaisesRegex(ValueError, "dotted namespace"):
            Diagnostic("BAD", "error", "bad", boundary="bad. boundary")

    def test_resource_exhaustion_requires_typed_evidence(self):
        self.assertTrue(is_confirmed_resource_exhaustion(MemoryError()))
        self.assertTrue(is_confirmed_resource_exhaustion(OSError(errno.ENOSPC, "disk full")))
        self.assertFalse(is_confirmed_resource_exhaustion(RuntimeError("CUDA out of memory")))
        self.assertFalse(is_confirmed_resource_exhaustion(RuntimeError("killed")))

    def test_compiler_message_does_not_control_error_code(self):
        for message in ("nvcc not found", "编译器不存在", "completely different"):
            fake_tilelang = SimpleNamespace(
                __version__="0.test",
                compile=lambda *args, _message=message, **kwargs: (_ for _ in ()).throw(
                    RuntimeError(_message)
                ),
            )
            with self.subTest(message=message), patch.dict(
                sys.modules, {"tilelang": fake_tilelang}
            ):
                result = TileLangCompiler().compile(PrimFunc(), target_arch="sm_90a")
            diagnostic = result.diagnostics[-1]
            self.assertEqual(diagnostic.code, "COMPILATION_FAILED")
            self.assertEqual(diagnostic.boundary, "tilelang.compile")
            self.assertEqual(diagnostic.severity, "error")

    def test_compiler_resource_and_artifact_failures_are_distinct(self):
        resource_tilelang = SimpleNamespace(
            __version__="0.test",
            compile=lambda *args, **kwargs: (_ for _ in ()).throw(MemoryError()),
        )
        with patch.dict(sys.modules, {"tilelang": resource_tilelang}):
            resource = TileLangCompiler().compile(PrimFunc(), target_arch="sm_90a")
        self.assertEqual(resource.diagnostics[-1].code, RESOURCE_EXHAUSTED)

        artifact_tilelang = SimpleNamespace(
            __version__="0.test",
            compile=lambda *args, **kwargs: EmptyCompiled(),
        )
        with patch.dict(sys.modules, {"tilelang": artifact_tilelang}):
            artifact = TileLangCompiler().compile(PrimFunc(), target_arch="sm_90a")
        self.assertEqual(artifact.diagnostics[-1].code, ARTIFACT_INVALID)

    def test_explicit_device_query_failure_is_error_evidence(self):
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: False,
                device_count=lambda: 0,
            )
        )
        with patch.dict(sys.modules, {"torch": fake_torch}):
            device, diagnostics = query_cuda_device(0)
        self.assertIsNone(device)
        self.assertEqual(diagnostics[0].severity, "error")
        self.assertEqual(diagnostics[0].boundary, "cuda.device_query")

    def test_semantic_failure_returns_a_failed_report(self):
        with patch(
            "tilesight_for_tilelang.api.analyze_primfunc",
            side_effect=RuntimeError("message can change"),
        ):
            report = profile_primfunc(
                object(),
                kernel_id="broken",
                target_arch="sm_90a",
                arch=object(),
            )
        self.assertEqual(report.overall_status, "failed")
        self.assertEqual(report.stages[0].stage, "semantic")
        self.assertEqual(report.stages[0].status, "failed")
        self.assertEqual(
            report.stages[0].diagnostics[0].boundary,
            "adapter.semantic_analysis",
        )

    def test_high_level_request_errors_are_reports_not_worker_failures(self):
        report = profile(
            file="missing.py",
            function="build",
            gpu="h200",
            ir_only=True,
            device=0,
        )
        self.assertEqual(report.overall_status, "failed")
        diagnostic = report.stages[0].diagnostics[0]
        self.assertEqual(diagnostic.code, "USER_INPUT_INVALID")
        self.assertEqual(diagnostic.boundary, "adapter.profile.request")

    def test_tilesight_numeric_postconditions(self):
        self.assertEqual(_positive_finite(1.0, label="ii", boundary="tilesight.schedule"), 1.0)
        self.assertEqual(_nonnegative_finite(0.0, label="bound", boundary="tilesight.schedule"), 0.0)
        for value in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite and positive"):
                _positive_finite(value, label="ii", boundary="tilesight.schedule")

    def test_report_postconditions_recompute_overall_status(self):
        report = AdapterProfileReport(
            None,
            None,
            None,
            stages=(
                StageResult("entry", "complete"),
                StageResult("semantic", "complete"),
                StageResult("physical", "partial"),
            ),
        )
        payload = require_valid_report(report)
        self.assertEqual(payload["schema_version"], REPORT_SCHEMA_VERSION)
        self.assertEqual(payload["overall_status"], "partial")
        payload["overall_status"] = "complete"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            require_valid_report_payload(payload)

    def test_complete_model_requires_complete_positive_outcome(self):
        payload = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "overall_status": "complete",
            "stages": [
                {
                    "stage": "model",
                    "status": "complete",
                    "requested": True,
                    "diagnostics": [],
                }
            ],
            "outcome": None,
        }
        with self.assertRaisesRegex(ValueError, "requires an outcome"):
            require_valid_report_payload(payload)
        payload["outcome"] = {
            "status": "complete",
            "coverage": {},
            "estimates": [
                {
                    "scope": "kernel_body",
                    "order_policy": "model_best",
                    "value_s": 0.0,
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "positive kernel_body"):
            require_valid_report_payload(payload)

    def test_strict_unresolved_cost_requires_partial_model(self):
        payload = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "overall_status": "partial",
            "stages": [
                {
                    "stage": "model",
                    "status": "partial",
                    "requested": True,
                    "diagnostics": [],
                }
            ],
            "calibration": {"fallback_policy": "strict"},
            "outcome": {
                "status": "incomplete",
                "coverage": {
                    "cost": {
                        "unique_phase_count": 1,
                        "unresolved_count": 1,
                    }
                },
                "estimates": [],
            },
        }
        self.assertEqual(require_valid_report_payload(payload), payload)
        payload["overall_status"] = "complete"
        payload["stages"][0]["status"] = "complete"
        payload["outcome"]["status"] = "complete"
        payload["outcome"]["estimates"] = [
            {
                "scope": "kernel_body",
                "order_policy": "model_best",
                "value_s": 1e-6,
            }
        ]
        with self.assertRaisesRegex(ValueError, "unresolved phase costs"):
            require_valid_report_payload(payload)

    def test_cost_fidelity_counts_cannot_exceed_unique_phases(self):
        payload = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "overall_status": "partial",
            "stages": [
                {
                    "stage": "model",
                    "status": "partial",
                    "requested": True,
                    "diagnostics": [],
                }
            ],
            "outcome": {
                "status": "incomplete",
                "coverage": {
                    "cost": {
                        "unique_phase_count": 1,
                        "exact_count": 1,
                        "capacity_bound_count": 1,
                    }
                },
                "estimates": [],
            },
        }
        with self.assertRaisesRegex(ValueError, "exceed unique_phase_count"):
            require_valid_report_payload(payload)


if __name__ == "__main__":
    unittest.main()

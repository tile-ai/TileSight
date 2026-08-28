from __future__ import annotations

import ast
import errno
import json
import sys
import unittest
from collections import UserList
from dataclasses import dataclass as standard_dataclass
from enum import Enum, IntEnum
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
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
    REPORT_SCHEMA_VERSION,
    SCHEMA_VERSION,
    AdapterProfileReport,
    AnalysisPlanBundle,
    AnalysisProvenance,
    BufferPlan,
    CompilationArtifact,
    CoverageReport,
    Diagnostic,
    KernelPlan,
    LaunchPlan,
    ProfileOutcome,
    Provenance,
    StageResult,
    _FrozenJsonMap,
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

    def test_public_json_boundaries_reject_nonfinite_numbers(self):
        from dataclasses import replace

        from tilesight_for_tilelang.vnext_schema import (
            PrimitiveArgument,
            SemanticAnnotationFact,
            ValueExpressionFact,
        )

        bundle_source = __import__(
            "tilesight_for_tilelang.models", fromlist=["FactSource"]
        ).FactSource(
            "semantic_tir",
            "fixture",
            checkpoint="semantic_tir",
            confidence="exact",
            source_ref="fixture:nonfinite",
            extractor_version="1",
        )
        expression = ValueExpressionFact(
            "expr:literal",
            "expr:literal",
            bundle_source,
            ("occ:literal",),
            "value",
            "literal",
            "float32",
            "literal",
            literal=1.0,
        )
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite"):
                    StageResult("semantic", "complete", duration_s=value)
                with self.assertRaisesRegex(ValueError, "finite"):
                    replace(expression, literal=value)
                with self.assertRaisesRegex(ValueError, "finite"):
                    PrimitiveArgument("alpha", "scalar", literal=value)
                with self.assertRaisesRegex(ValueError, "finite"):
                    SemanticAnnotationFact(
                        "annotation:test",
                        "annotation:test",
                        bundle_source,
                        ("occ:literal",),
                        "alpha",
                        literal=value,
                    )
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    require_valid_report_payload(
                        {
                            "schema_version": REPORT_SCHEMA_VERSION,
                            "overall_status": "partial",
                            "stages": [
                                {
                                    "stage": "semantic",
                                    "status": "partial",
                                    "requested": True,
                                    "diagnostics": [],
                                    "coverage": {"hidden": value},
                                }
                            ],
                            "outcome": None,
                        }
                    )
                with self.assertRaises(ValueError):
                    dumps({"hidden": value})
        for invalid in ({float("nan")}, object(), {1: "non-string-key"}):
            with self.subTest(invalid=repr(invalid)):
                with self.assertRaises((TypeError, ValueError)):
                    StageResult(
                        "semantic", "partial", coverage={"hidden": invalid}
                    )
                with self.assertRaisesRegex(ValueError, "non-JSON|non-string"):
                    require_valid_report_payload(
                        {
                            "schema_version": REPORT_SCHEMA_VERSION,
                            "overall_status": "partial",
                            "stages": [
                                {
                                    "stage": "semantic",
                                    "status": "partial",
                                    "requested": True,
                                    "diagnostics": [],
                                    "coverage": {"hidden": invalid},
                                }
                            ],
                            "outcome": None,
                        }
                    )

        frozen_stage = StageResult("semantic", "complete", coverage={})
        with self.assertRaises(TypeError):
            frozen_stage.coverage["hidden"] = object()  # type: ignore[index]
        with self.assertRaises(TypeError):
            frozen_stage.artifact_hashes["tir"] = "forged"  # type: ignore[index]

        outcome_source: dict[str, object] = {}
        frozen_outcome = ProfileOutcome(
            "incomplete", "structure_only", False, coverage=outcome_source
        )
        outcome_source["forged"] = True
        self.assertNotIn("forged", frozen_outcome.coverage)
        with self.assertRaises(TypeError):
            frozen_outcome.coverage["forged"] = True  # type: ignore[index]

        source_summary: dict[str, object] = {}
        frozen_report = AdapterProfileReport(
            None, None, None, lowering_summary=source_summary
        )
        source_summary["hidden"] = object()
        self.assertNotIn("hidden", frozen_report.lowering_summary)
        with self.assertRaises(TypeError):
            frozen_report.lowering_summary["hidden"] = object()  # type: ignore[index]

        diagnostic_source = {"before": 1}
        diagnostic = Diagnostic(
            "AUDIT", "info", "immutable", details=diagnostic_source
        )
        diagnostic_source["after"] = 2
        self.assertNotIn("after", diagnostic.details)
        with self.assertRaises(TypeError):
            diagnostic.details["after"] = 2  # type: ignore[index]
        with self.assertRaises(TypeError):
            diagnostic.details._items = ()  # type: ignore[attr-defined]

        compilation_source = {"registers": 1}
        compilation = CompilationArtifact(
            "cuda",
            "sm_90a",
            None,
            None,
            function_attributes=compilation_source,
        )
        compilation_source["registers"] = 2
        self.assertEqual(compilation.function_attributes["registers"], 1)

        provenance_source = {"sm_count": 132}
        provenance = AnalysisProvenance(
            "test", gpu_profile_overrides=provenance_source
        )
        provenance_source["sm_count"] = 1
        self.assertEqual(provenance.gpu_profile_overrides["sm_count"], 132)

        class SplitDict(dict):
            def items(self):
                return (("safe", 1),)

        with self.assertRaisesRegex(TypeError, "trusted mapping|JSON-like"):
            ProfileOutcome(
                "incomplete",
                "structure_only",
                False,
                coverage=SplitDict({1: object()}),
            )
        with self.assertRaisesRegex(ValueError, "untrusted mapping"):
            require_valid_report_payload(
                SplitDict(
                    {
                        1: object(),
                        "schema_version": REPORT_SCHEMA_VERSION,
                    }
                )
            )

        for invalid_hashes in (
            {"tir": 7},
            {"tir": {"nested": "not-a-hash"}},
            {"tir": ["not", "a", "hash"]},
        ):
            with self.subTest(
                invalid_hashes=invalid_hashes
            ), self.assertRaisesRegex(TypeError, "string-to-string"):
                StageResult(
                    "semantic",
                    "partial",
                    artifact_hashes=invalid_hashes,  # type: ignore[arg-type]
                )
        bad_hash_payload = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "overall_status": "partial",
            "stages": [
                {
                    "stage": "semantic",
                    "status": "partial",
                    "requested": True,
                    "diagnostics": [],
                    "artifact_hashes": {"tir": 7},
                }
            ],
            "outcome": None,
        }
        with self.assertRaisesRegex(ValueError, "artifact_hashes"):
            require_valid_report_payload(bad_hash_payload)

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

    def test_public_report_graph_owns_all_declared_collections(self):
        buffers: list[BufferPlan] = []
        loops: list[object] = []
        operations: list[object] = []
        dependencies: list[object] = []
        diagnostics: list[Diagnostic] = []
        plan = KernelPlan(
            SCHEMA_VERSION,
            "kernel",
            Provenance("test", None, "sm_90a", "tir", {}, "digest"),
            LaunchPlan((1, 1, 1), (128, 1, 1)),
            buffers,  # type: ignore[arg-type]
            loops,  # type: ignore[arg-type]
            operations,  # type: ignore[arg-type]
            dependencies,  # type: ignore[arg-type]
            {},
            CoverageReport(0, 0, 0, 0, (), (), True, True),
            diagnostics,  # type: ignore[arg-type]
        )
        report = AdapterProfileReport(
            None,
            AnalysisPlanBundle("0.3", plan),
            None,
        )
        buffers.append(BufferPlan("b", "b", (1,), "float16", "global", "input"))
        loops.append(object())
        diagnostics.append(Diagnostic("LATE", "info", "late mutation"))
        self.assertEqual(plan.buffers, ())
        self.assertEqual(plan.loops, ())
        self.assertEqual(plan.diagnostics, ())
        self.assertEqual(require_valid_report(report)["plan"]["semantic"]["buffers"], [])

    def test_report_snapshot_rejects_unregistered_objects_and_mapping_proxies(self):
        @standard_dataclass
        class ForeignDataclass:
            value: int

        class ForeignEnum(Enum):
            VALUE = "value"

        class ForeignIntEnum(IntEnum):
            VALUE = 1

        class ForeignStringEnum(str, Enum):
            VALUE = "value"

        valid = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "overall_status": "partial",
            "stages": [
                {
                    "stage": "semantic",
                    "status": "partial",
                    "requested": True,
                    "diagnostics": [],
                }
            ],
            "outcome": None,
        }
        for invalid in (
            ForeignDataclass(1),
            ForeignEnum.VALUE,
            ForeignIntEnum.VALUE,
            ForeignStringEnum.VALUE,
        ):
            payload = dict(valid)
            payload["foreign"] = invalid
            with self.subTest(invalid=type(invalid).__name__), self.assertRaisesRegex(
                ValueError, "non-JSON"
            ):
                require_valid_report_payload(payload)

        class SplitDict(dict):
            def items(self):
                return (("apparently_safe", 1),)

        class SplitList(list):
            def __iter__(self):
                return iter(())

        proxy = MappingProxyType(SplitDict({1: object()}))
        with self.assertRaisesRegex(TypeError, "trusted mapping|JSON-like"):
            Diagnostic("BAD", "error", "bad", details=proxy)  # type: ignore[arg-type]
        payload = dict(valid)
        payload["foreign"] = proxy
        with self.assertRaisesRegex(ValueError, "untrusted mapping"):
            require_valid_report_payload(payload)

        class StringKey(str):
            pass

        payload = dict(valid)
        payload[StringKey("foreign")] = "value"
        with self.assertRaisesRegex(ValueError, "non-string JSON object key"):
            require_valid_report_payload(payload)
        with self.assertRaisesRegex(
            TypeError, "trusted list or tuple|untrusted sequence|plain list or tuple"
        ):
            ProfileOutcome(
                "incomplete",
                "structure_only",
                False,
                estimates=SplitList(),  # type: ignore[arg-type]
            )

        with self.assertRaisesRegex(TypeError, "plain tuple"):
            _FrozenJsonMap([])  # type: ignore[arg-type]
        nested_source: list[object] = []
        frozen = _FrozenJsonMap((("nested", nested_source),))
        frozen_report = AdapterProfileReport(
            None, None, None, lowering_summary=frozen
        )
        nested_source.append("late")
        self.assertEqual(
            require_valid_report(frozen_report)["lowering_summary"],
            {"nested": []},
        )
        proxied_sequence = UserList([1])
        with self.assertRaisesRegex(TypeError, "plain (trusted )?list or tuple"):
            _FrozenJsonMap((("nested", proxied_sequence),))

        class IntegerSubclass(int):
            pass

        for invalid in (
            (item for item in [1, 2]),
            object(),
            IntegerSubclass(1),
            float("nan"),
        ):
            with self.subTest(frozen_invalid=type(invalid).__name__), self.assertRaisesRegex(
                TypeError, "strict JSON|not a strict JSON"
            ):
                _FrozenJsonMap((("nested", invalid),))
        with self.assertRaisesRegex(TypeError, "plain list or tuple"):
            BufferPlan(
                "b",
                "b",
                proxied_sequence,  # type: ignore[arg-type]
                "float16",
                "global",
                "input",
            )
        with self.assertRaisesRegex(TypeError, "plain list or tuple"):
            BufferPlan(
                "b",
                "b",
                iter([1]),  # type: ignore[arg-type]
                "float16",
                "global",
                "input",
            )

    def test_analysis_provenance_must_be_an_object_or_null(self):
        valid = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "overall_status": "partial",
            "stages": [
                {
                    "stage": "semantic",
                    "status": "partial",
                    "requested": True,
                    "diagnostics": [],
                }
            ],
            "outcome": None,
        }
        for invalid in (1, [], "provenance"):
            payload = dict(valid)
            payload["analysis_provenance"] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(
                ValueError, "analysis_provenance"
            ):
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

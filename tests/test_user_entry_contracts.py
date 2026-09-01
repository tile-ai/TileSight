from __future__ import annotations

import json
import unittest
from importlib import metadata as importlib_metadata
from types import SimpleNamespace
from unittest.mock import patch

from tilesight_for_tilelang.contracts import (
    content_digest,
    normalize_compile_options,
    normalize_target_arch,
)
from tilesight_for_tilelang.instrumentation import StageTimer
from tilesight_for_tilelang.models import (
    AdapterProfileReport,
    AnalysisProvenance,
    CompilationArtifact,
    CompilationCacheKey,
    Diagnostic,
    EntryArtifact,
    StageResult,
)
from tilesight_for_tilelang.serialization import dumps


class UserEntryContractsTest(unittest.TestCase):
    def test_package_version_prefers_module_then_distribution_metadata(self):
        from tilesight_for_tilelang.vnext_api import _package_version

        with patch("tilesight_for_tilelang.vnext_api.importlib_metadata.version") as version:
            self.assertEqual(
                _package_version(SimpleNamespace(__version__="2.0"), "tilesight"),
                "2.0",
            )
            version.assert_not_called()

            version.return_value = "0.1.0"
            self.assertEqual(
                _package_version(SimpleNamespace(), "tilesight"),
                "0.1.0",
            )

            version.side_effect = importlib_metadata.PackageNotFoundError("tilesight")
            self.assertEqual(
                _package_version(SimpleNamespace(), "tilesight"),
                "unknown",
            )

    def test_overall_status_is_derived_from_requested_stages(self):
        report = AdapterProfileReport(
            None,
            None,
            None,
            stages=(
                StageResult("entry", "complete"),
                StageResult("semantic", "complete"),
                StageResult(
                    "compilation",
                    "failed",
                    diagnostics=(
                        Diagnostic(
                            "COMPILATION_ENVIRONMENT_MISSING",
                            "warning",
                            "CUDA toolkit is unavailable",
                            category="environment",
                            stage="compilation",
                        ),
                    ),
                ),
                StageResult("physical", "skipped", requested=False),
            ),
        )
        self.assertEqual(report.overall_status, "partial")

        failed = AdapterProfileReport(
            None,
            None,
            None,
            stages=(StageResult("entry", "failed"),),
        )
        self.assertEqual(failed.overall_status, "failed")

    def test_artifact_contract_does_not_expose_temporary_binary(self):
        with self.assertRaisesRegex(ValueError, "temporary path"):
            CompilationArtifact(
                "cuda",
                "sm_90a",
                None,
                None,
                binary_storage="none",
                binary_path="/tmp/ephemeral.cubin",
            )
        persistent = CompilationArtifact(
            "cuda",
            "sm_90a",
            "__global__ void k() {}",
            "source-hash",
            binary_hash="binary-hash",
            binary_storage="external",
            binary_path="artifacts/binary-hash.cubin",
        )
        self.assertEqual(persistent.binary_storage, "external")

    def test_report_contract_is_json_serializable(self):
        entry = EntryArtifact(
            canonical_file="kernels/gemm.py",
            source_file_hash="file",
            function_qualname="gemm",
            factory_args_hash="args",
            specialization_hash="schedule",
            prim_func_name="main",
            prim_func_structural_hash="tir",
            selection="named",
            module_name="_tilesight_entry_deadbeef",
        )
        report = AdapterProfileReport(
            None,
            None,
            None,
            stages=(StageResult("entry", "complete"),),
            entry=entry,
            analysis_provenance=AnalysisProvenance(
                adapter_version="0.2.0",
                entry_hash="entry",
                analysis_duration_s=0.01,
            ),
        )
        payload = json.loads(dumps(report))
        self.assertEqual(payload["overall_status"], "complete")
        self.assertEqual(payload["entry"]["prim_func_name"], "main")

    def test_cache_key_distinguishes_compiler_identity_not_override_source(self):
        implicit = CompilationCacheKey(
            "tir",
            "cuda",
            "sm_90a",
            "0.1.12",
            "tilelang-commit",
            "tvm-version",
            "12.8",
        )
        explicit = CompilationCacheKey(
            "tir",
            "cuda",
            "sm_90a",
            "0.1.12",
            "tilelang-commit",
            "tvm-version",
            "12.8",
        )
        different_compiler = CompilationCacheKey(
            "tir",
            "cuda",
            "sm_90a",
            "0.1.12",
            "tilelang-commit",
            "tvm-version",
            "12.9",
        )
        self.assertEqual(implicit, explicit)
        self.assertNotEqual(implicit, different_compiler)

    def test_canonical_hash_and_compile_options_are_order_independent(self):
        self.assertEqual(content_digest({"b": 2, "a": 1}), content_digest({"a": 1, "b": 2}))
        self.assertEqual(
            normalize_compile_options({"z": [1, 2], "a": True}),
            (("a", True), ("z", [1, 2])),
        )
        self.assertEqual(normalize_target_arch("SM90A"), "sm_90a")
        self.assertEqual(normalize_target_arch("sm-90a"), "sm_90a")

    def test_stage_timer_is_one_shot_and_nonnegative(self):
        timer = StageTimer("semantic")
        result = timer.finish("complete", artifact_hashes={"tir": "abc"})
        self.assertGreaterEqual(result.duration_s or 0.0, 0.0)
        self.assertEqual(result.artifact_hashes["tir"], "abc")
        with self.assertRaisesRegex(RuntimeError, "already finished"):
            timer.finish("complete")


if __name__ == "__main__":
    unittest.main()

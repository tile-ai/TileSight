from __future__ import annotations

import unittest

from tilesight_for_tilelang.contracts import (
    content_digest,
    normalize_compile_options,
    normalize_target_arch,
)
from tilesight_for_tilelang.instrumentation import StageTimer
from tilesight_for_tilelang.models import (
    CompilationArtifact,
    CompilationCacheKey,
)


class UserEntryContractsTest(unittest.TestCase):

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

from __future__ import annotations

import json
import math
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts" / "attention-primitive-calibration"


def _load(name: str) -> dict:
    return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))


class AttentionValidationArtifactsTest(unittest.TestCase):
    def test_wgmma_profiles_match_attention_half_tiles(self) -> None:
        qk = _load("qk-ss-profile.json")["profile"]
        pv = _load("pv-rs-profile.json")["profile"]

        self.assertEqual(qk["key"]["operand_mode"], "shared_shared")
        self.assertEqual(pv["key"]["operand_mode"], "register_shared")
        for profile in (qk, pv):
            self.assertEqual(profile["key"]["instructions_per_iteration"], 8)
            self.assertEqual(profile["key"]["instruction_m"], 64)
            self.assertEqual(profile["key"]["instruction_n"], 128)
            self.assertEqual(profile["key"]["instruction_k"], 16)
            self.assertEqual(profile["provenance"]["sm_clock_mhz"], 1500)
            self.assertEqual(
                profile["provenance"]["timing_source"], "CUPTI activity"
            )

    def test_dual_wg_softmax_service_is_independent_of_latency(self) -> None:
        single = _load("softmax-chain-wgmma-layout-profile.json")
        dual = _load("dual-wg-softmax-chain-profile.json")

        self.assertGreater(
            dual["dual_wg_advance_ns_per_iteration"],
            single["dependent_latency_ns_per_iteration"],
        )
        self.assertTrue(
            math.isclose(
                dual["aggregate_service_ns_per_softmax_op"] * 2,
                dual["dual_wg_advance_ns_per_iteration"],
                rel_tol=1.0e-12,
            )
        )
        self.assertGreater(dual["r_squared"], 0.9999)
        for profile in (single, dual):
            self.assertEqual(profile["provenance"]["sm_clock_mhz"], 1500)
            self.assertEqual(profile["provenance"]["memory_clock_mhz"], 3201)
            self.assertTrue(
                profile["provenance"]["tags"]["expected_clock_guard_used"]
            )

    def test_new_api_dag_and_cupti_grid_envelope_are_consistent(self) -> None:
        dag = _load("dual-wg-mainloop-dag.json")
        comparison = _load("end-to-end-comparison.json")

        self.assertEqual(dag["physical_execution"]["threads_per_cta"], 384)
        self.assertEqual(dag["physical_execution"]["consumer_warpgroups"], 2)
        self.assertEqual(
            dag["physical_execution"]["registers_per_thread"],
            [24, 240, 240],
        )
        self.assertEqual(dag["physical_execution"]["resident_ctas_per_sm"], 1)
        self.assertTrue(dag["schedule"]["search_complete"])
        self.assertEqual(dag["schedule"]["orderings_explored"], 720)
        self.assertTrue(
            math.isclose(
                dag["schedule"]["best_ii_ns"],
                dag["lower_bounds_ns"]["resource"],
                rel_tol=1.0e-12,
            )
        )
        self.assertGreater(
            dag["schedule"]["worst_ii_ns"], dag["schedule"]["best_ii_ns"]
        )

        self.assertEqual(
            [point["sequence"] for point in comparison["points"]],
            [2048, 4096, 8192],
        )
        self.assertTrue(
            all(
                point["cupti_within_predicted_envelope"]
                for point in comparison["points"]
            )
        )
        self.assertIn("CUPTI activity", comparison["timing_source"])


if __name__ == "__main__":
    unittest.main()

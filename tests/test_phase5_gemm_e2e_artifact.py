from __future__ import annotations

import json
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]


class Phase5GemmE2EArtifactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(
            (REPO_ROOT / "artifacts" / "phase5-public-gemm-component-v1.json").read_text(
                encoding="utf-8"
            )
        )

    def test_public_component_path_matches_cupti_steady_slope(self):
        self.assertEqual(self.report["gpu_profile"], "h200-sm90a-1500mhz-locked")
        self.assertLess(self.report["steady_slope_relative_error"], 0.02)
        self.assertAlmostEqual(
            self.report["model_fit"]["slope_ns_per_k_tile"],
            381.9541622245913,
        )
        self.assertAlmostEqual(
            self.report["cupti_fit"]["slope_ns_per_k_tile"],
            387.4091847826088,
        )

    def test_long_k_body_and_all_component_matches_pass(self):
        case = next(item for item in self.report["cases"] if item["k"] == 8192)
        self.assertLess(case["absolute_percentage_error"], 0.06)
        self.assertAlmostEqual(case["model_kernel_body_us"], 99.43665618737907)
        self.assertAlmostEqual(case["cupti_average_us"], 105.01930000000002)
        self.assertTrue(
            all(item["status"] == "exact" for item in case["matches"].values())
        )
        self.assertEqual(case["calibration_pack_id"], "h200-sm90a-1500mhz-v2")
        self.assertEqual(
            case["matches"]["wgmma_dependency_chain/v1"]["payload_digest"],
            "94b0102f79da3499d6a885aeecac8b43f577d4e32bd9c2a3d3197cacfaab2fa4",
        )
        self.assertEqual(
            case["matches"]["tma_periodic_resource_bundle/v1"]["payload_digest"],
            "877b192da1203f05ccdd9c29ca57a3e709d683a68aae39d4d33d3157cdd6fee5",
        )


if __name__ == "__main__":
    unittest.main()

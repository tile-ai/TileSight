from __future__ import annotations

import json
import math
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]


class Phase5AttentionDagArtifactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(
            (
                REPO_ROOT
                / "artifacts"
                / "phase5-attention-generic-dag-v1.json"
            ).read_text(encoding="utf-8")
        )

    def test_adapter_backend_preserves_generic_dag_schedule(self):
        self.assertEqual(self.report["outcome_status"], "complete")
        self.assertEqual(self.report["backend_id"], "tilesight")
        self.assertFalse(self.report["attention_family_classifier_used"])
        self.assertEqual(self.report["phase_count"], 12)
        self.assertEqual(self.report["orderings_explored"], 720)
        self.assertTrue(self.report["search_complete"])
        self.assertTrue(
            math.isclose(
                self.report["best_ii_ns"],
                1487.6433837890622,
                rel_tol=1.0e-12,
            )
        )
        self.assertTrue(
            math.isclose(
                self.report["worst_ii_ns"],
                2206.3883031063333,
                rel_tol=1.0e-12,
            )
        )
        self.assertEqual(len(self.report["facts_digest"]), 64)
        self.assertEqual(len(self.report["backend_registry_digest"]), 64)

    def test_locked_h200_cupti_bodies_are_inside_adapter_envelope(self):
        points = self.report["cupti_points"]
        self.assertEqual([point["sequence"] for point in points], [2048, 4096, 8192])
        self.assertTrue(
            all(point["cupti_within_adapter_envelope"] for point in points)
        )
        self.assertEqual(
            [point["cupti_kernel_body_us"] for point in points],
            [85.3713, 290.9747, 1081.3293],
        )


if __name__ == "__main__":
    unittest.main()

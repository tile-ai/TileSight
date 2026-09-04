from __future__ import annotations

import copy
import unittest
from pathlib import Path

from tools.analyze_h200_admission_additivity import (
    _bootstrap_intervals,
    _percentile,
    analyze,
)
from tools.tileops_cupti_validation import stable_json_digest

ADMISSION_PATH = Path(__file__)


def _admission() -> dict:
    payload = {
        "schema_version": "h200-admission-surface-analysis/v2",
        "model_revision": "h200-admission-capacity-wave/v2",
        "target": {
            "architecture": "sm_90a",
            "gpu": "NVIDIA H200",
            "memory_clock_mhz": 3201,
            "sm_clock_mhz": 1500,
            "sm_count": 132,
        },
        "gate": {"all_acceptance_checks_passed": True},
        "train_cases": [
            {
                "pair_id": "pair.train",
                "predicted_s": 1.0e-6,
                "result_digest": "zero-train",
            }
        ],
        "original_holdout_diagnostic_cases": [],
        "confirmation_cases": [],
    }
    payload["analysis_digest"] = stable_json_digest(payload)
    return payload


def _pairs(store_s: float = 1.2e-6) -> list[dict]:
    return [
        {
            "pair_id": "pair.train",
            "split": "train",
            "position_role": None,
            "parameters": {
                "active_ctas": 132,
                "threads_per_cta": 128,
                "requested_resident_ctas_per_sm": 1,
            },
            "bodies": {
                "zero_semantic_work": {
                    "gpu_uuid": "GPU-test",
                    "run_identity_digest": "run",
                    "result_digest": "zero-train",
                    "measurement": {
                        "median_s": 1.0e-6,
                        "durations_s": [1.0e-6] * 20,
                    },
                },
                "observable_store": {
                    "gpu_uuid": "GPU-test",
                    "run_identity_digest": "run",
                    "result_digest": "store-train",
                    "measurement": {
                        "median_s": store_s,
                        "durations_s": [store_s] * 20,
                    },
                },
            },
        }
    ]


class H200AdmissionAdditivityTest(unittest.TestCase):
    def test_percentile_interpolates(self):
        self.assertEqual(_percentile([0.0, 10.0], 0.25), 2.5)

    def test_bootstrap_is_deterministic(self):
        arguments = {
            "store_samples": [1.1e-6, 1.2e-6, 1.3e-6],
            "zero_samples": [0.9e-6, 1.0e-6, 1.1e-6],
            "store_median_s": 1.2e-6,
            "zero_median_s": 1.0e-6,
            "admission_s": 1.0e-6,
            "tilesight_body_s": 0.2e-6,
            "seed_text": "pair",
            "draws": 128,
        }
        self.assertEqual(
            _bootstrap_intervals(**arguments), _bootstrap_intervals(**arguments)
        )

    def test_matching_body_and_admission_pass(self):
        artifact = analyze(
            admission=_admission(),
            pairs=_pairs(),
            body_modeler=lambda _parameters: {
                "tilesight_scheduled_body_s": 0.2e-6,
                "calibration_ids": ["transfer.copy.fragment-global.v1"],
            },
            body_model_evidence={"kind": "test"},
            source_evidence=(),
            admission_path=ADMISSION_PATH,
            draws=32,
        )
        self.assertTrue(artifact["gate"]["all_acceptance_checks_passed"])
        self.assertEqual(
            artifact["gate"]["next_action"],
            "freeze_device_execution_residual_owner",
        )

    def test_nonadditive_body_fails_without_refitting(self):
        artifact = analyze(
            admission=_admission(),
            pairs=_pairs(store_s=1.4e-6),
            body_modeler=lambda _parameters: {
                "tilesight_scheduled_body_s": 0.01e-6,
                "calibration_ids": ["transfer.copy.fragment-global.v1"],
            },
            body_model_evidence={"kind": "test"},
            source_evidence=(),
            admission_path=ADMISSION_PATH,
            draws=32,
        )
        self.assertFalse(artifact["gate"]["all_acceptance_checks_passed"])
        self.assertEqual(
            artifact["gate"]["next_action"], "return_to_phase_cost_calibration"
        )
        self.assertAlmostEqual(
            artifact["pairs"][0]["admission_surface_s"], 1.0e-6
        )

    def test_rejects_unaccepted_or_digest_drifted_admission(self):
        rejected = _admission()
        rejected["gate"]["all_acceptance_checks_passed"] = False
        rejected["analysis_digest"] = stable_json_digest(
            {key: value for key, value in rejected.items() if key != "analysis_digest"}
        )
        with self.assertRaisesRegex(ValueError, "acceptance Gate"):
            analyze(
                admission=rejected,
                pairs=_pairs(),
                body_modeler=lambda _: {},
                body_model_evidence={},
                source_evidence=(),
                admission_path=ADMISSION_PATH,
            )
        drifted = copy.deepcopy(_admission())
        drifted["train_cases"][0]["predicted_s"] = 2.0e-6
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            analyze(
                admission=drifted,
                pairs=_pairs(),
                body_modeler=lambda _: {},
                body_model_evidence={},
                source_evidence=(),
                admission_path=ADMISSION_PATH,
            )


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.analyze_h200_admission_additivity_v2 import (
    _admission_models,
    _admission_prediction,
    _bootstrap,
    _case_pairs,
    _percentile,
    _validate_frozen_programs,
    _validate_profile,
    analyze,
)
from tools.h200_admission_additivity_v2 import build_additivity_v2_manifest

ROOT = Path(__file__).resolve().parents[1]
ADMISSION_PATH = (
    ROOT / "docs/manifests/h200-admission-surface-analysis-v2-confirmed-20260904.json"
)
MANIFEST_PATH = ROOT / "docs/manifests/h200-admission-additivity-split-v2.json"


def _admission() -> dict:
    return json.loads(ADMISSION_PATH.read_text(encoding="utf-8"))


def _synthetic_results(*, bad_first: bool = False) -> tuple[dict, dict, list[dict]]:
    manifest = build_additivity_v2_manifest()
    admission = _admission()
    models = _admission_models(admission, manifest)
    pairs = _case_pairs(manifest)
    results = []
    for index, (pair_id, pair) in enumerate(sorted(pairs.items())):
        parameters = pair["nonzero"]["parameters"]
        admission_s = _admission_prediction(
            parameters=parameters,
            models=models,
            sm_count=manifest["target"]["sm_count"],
        )
        body_s = 2.0e-7
        nonzero_s = admission_s + body_s
        if bad_first and index == 0:
            nonzero_s *= 2.0
        zero_values = [admission_s] * 20
        nonzero_values = [nonzero_s] * 20
        results.append(
            {
                "pair_id": pair_id,
                "parameters": parameters,
                "gpu_uuid": "GPU-test",
                "run_identity_digest": "run-test",
                "result_digest": f"result-{index}",
                "zero_measurement": {
                    "instances": 20,
                    "median_s": admission_s,
                    "durations_s": zero_values,
                },
                "nonzero_measurement": {
                    "instances": 20,
                    "median_s": nonzero_s,
                    "durations_s": nonzero_values,
                },
                "raw_observation_tuples": [
                    {
                        "repetition": repetition,
                        "zero_activity_s": admission_s,
                        "nonzero_activity_s": nonzero_s,
                    }
                    for repetition in range(20)
                ],
            }
        )
    return manifest, admission, results


def _model(_parameters: dict) -> dict:
    return {
        "tilesight_scheduled_body_s": 2.0e-7,
        "calibration_ids": ["transfer.copy.fragment-global.v1"],
        "timing_owner": "tilesight_scheduled_body",
    }


def test_type_7_percentile_interpolates() -> None:
    assert _percentile([0.0, 10.0], 0.25) == 2.5


def test_frozen_profile_identity_is_recomputed_from_bytes() -> None:
    manifest = build_additivity_v2_manifest()
    source = manifest["source_contract"]
    profile = _validate_profile(ROOT / source["work_cost_profile_path"], source)
    assert profile["profile_id"] == source["work_cost_profile_id"]
    assert profile["profile_digest"] == source["work_cost_profile_digest"]


def test_capture_and_analysis_programs_are_frozen_before_measurement() -> None:
    manifest = build_additivity_v2_manifest()
    source = manifest["source_contract"]
    _validate_frozen_programs(
        manifest=manifest,
        cuda_source=ROOT / source["capture_cuda_source_path"],
        runner=ROOT / source["capture_runner_path"],
        analyzer=ROOT / source["analysis_program_path"],
    )


def test_bootstrap_is_deterministic_and_product_does_not_resample_zero() -> None:
    row = {
        "parameters": {"payload_bytes_per_cta": 2048},
        "raw_observation_tuples": [
            {"zero_activity_s": 1.0 + index, "nonzero_activity_s": 10.0 + index}
            for index in range(20)
        ],
        "admission_surface_s": 2.0,
        "tilesight_scheduled_body_s": 8.0,
    }
    first = _bootstrap([row], draws=64, seed=7)
    second = _bootstrap([row], draws=64, seed=7)
    assert first == second

    changed = copy.deepcopy(row)
    for item in changed["raw_observation_tuples"]:
        item["zero_activity_s"] *= 100.0
    changed_result = _bootstrap([changed], draws=64, seed=7)
    assert (
        first["points"][0]["product_signed_relative_error_95"]
        == changed_result["points"][0]["product_signed_relative_error_95"]
    )
    assert (
        first["points"][0]["paired_signed_relative_error_95"]
        != changed_result["points"][0]["paired_signed_relative_error_95"]
    )


def test_exact_synthetic_additivity_passes_all_gates() -> None:
    manifest, admission, results = _synthetic_results()
    artifact = analyze(
        manifest=manifest,
        admission=admission,
        results=results,
        body_modeler=_model,
        body_model_evidence={"kind": "synthetic"},
        source_evidence=(),
        admission_path=ADMISSION_PATH,
        manifest_path=MANIFEST_PATH,
        draws=32,
    )
    assert artifact["gate"]["all_numerical_checks_passed"]
    assert not artifact["gate"]["all_acceptance_checks_passed"]
    assert not artifact["gate"]["frozen_10000_bootstrap_repetitions_used"]
    assert not artifact["gate"]["formal_backend_provenance_verified"]
    assert artifact["gate"]["all_204_pairs_comparable_and_modeled"]
    assert artifact["metrics"]["overall"]["maximum_absolute_relative_error"] < 1e-12


def test_one_large_error_fails_without_changing_any_model() -> None:
    manifest, admission, results = _synthetic_results(bad_first=True)
    artifact = analyze(
        manifest=manifest,
        admission=admission,
        results=results,
        body_modeler=_model,
        body_model_evidence={"kind": "synthetic"},
        source_evidence=(),
        admission_path=ADMISSION_PATH,
        manifest_path=MANIFEST_PATH,
        draws=32,
    )
    assert not artifact["gate"]["all_acceptance_checks_passed"]
    assert not artifact["gate"]["all_points_within_25_percent"]
    assert artifact["gate"]["next_action"] == "classify_residuals_without_hotfix"
    assert artifact["contract"]["p3_cupti_values_used_to_fit_admission_or_body"] is False


def test_duplicate_pair_cannot_be_folded_into_a_formal_pass() -> None:
    manifest, admission, results = _synthetic_results()
    duplicated = [*results, copy.deepcopy(results[0])]
    with pytest.raises(ValueError, match="do not cover"):
        analyze(
            manifest=manifest,
            admission=admission,
            results=duplicated,
            body_modeler=_model,
            body_model_evidence={"kind": "synthetic"},
            source_evidence=(),
            admission_path=ADMISSION_PATH,
            manifest_path=MANIFEST_PATH,
            draws=1,
        )

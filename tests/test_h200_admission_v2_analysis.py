from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.analyze_h200_admission_v2 import (
    _capacity_features,
    _design_diagnostics,
    analyze,
)
from tools.h200_admission_split import (
    build_admission_confirmation,
    build_admission_split,
)
from tools.tileops_cupti_validation import stable_json_digest


def _seal(value: dict[str, object], field: str) -> dict[str, object]:
    value.pop(field, None)
    value[field] = stable_json_digest(value)
    return value


def _measurement(parameters: dict[str, object]) -> float:
    residency = int(parameters["requested_resident_ctas_per_sm"])
    threads = int(parameters["threads_per_cta"])
    intercept = 0.40e-6 + residency * 0.001e-6 + threads * 0.00001e-6
    features = _capacity_features(parameters, sm_count=132)
    return intercept * features[0] + 0.08e-6 * features[1] + 0.02e-6 * features[2]


def _index_for_manifest(
    tmp_path: Path, manifest: dict[str, object], name: str
) -> tuple[Path, dict[str, object]]:
    results = []
    for case in manifest["cases"]:
        parameters = case["parameters"]
        measured = _measurement(parameters)
        if parameters["body"] == "observable_store":
            measured += 0.02e-6
        result = {
            "schema_version": "h200-admission-calibration-result/v1",
            "status": "comparable",
            "case_id": case["case_id"],
            "case_spec_digest": case["case_spec_digest"],
            "pair_id": case["pair_id"],
            "body": parameters["body"],
            "run_identity_digest": "run-one",
            "gpu_uuid": "GPU-one",
            "measurement": {"median_s": measured},
        }
        results.append(_seal(result, "result_digest"))
    index = {
        "schema_version": "h200-admission-calibration-index/v1",
        "complete": True,
        "expected_case_count": len(results),
        "completed_case_count": len(results),
        "results": results,
    }
    _seal(index, "index_digest")
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(index), encoding="utf-8")
    return path, index


def _manifests(tmp_path: Path):
    training = build_admission_split()
    confirmation = build_admission_confirmation()
    training_path = tmp_path / "training.json"
    confirmation_path = tmp_path / "confirmation.json"
    training_path.write_text(json.dumps(training), encoding="utf-8")
    confirmation_path.write_text(json.dumps(confirmation), encoding="utf-8")
    return training, training_path, confirmation, confirmation_path


def test_capacity_features_distinguish_full_and_underfilled_capacity_waves() -> None:
    base = {
        "requested_resident_ctas_per_sm": 4,
        "threads_per_cta": 256,
    }

    partial = _capacity_features({**base, "active_ctas": 64}, sm_count=132)
    full = _capacity_features({**base, "active_ctas": 528}, sm_count=132)
    opened = _capacity_features({**base, "active_ctas": 529}, sm_count=132)

    assert partial == pytest.approx([1.0, 16 / 132, 1 - 16 / 132])
    assert full == [1.0, 1.0, 0.0]
    assert opened == pytest.approx([1.0, 1 + 1 / 132, 1 - 1 / 132])


def test_v2_without_confirmation_is_diagnostic_not_accepted(tmp_path: Path) -> None:
    training, training_path, _confirmation, _confirmation_path = _manifests(tmp_path)
    training_index = _index_for_manifest(tmp_path, training, "training-index")

    artifact = analyze(
        split_manifest=training,
        result_indexes=[training_index],
        source_manifest_path=training_path,
    )

    assert artifact["gate"]["all_domains_fitted"] is True
    assert artifact["gate"]["training_all_within_20_percent"] is True
    assert artifact["gate"][
        "original_holdout_diagnostic_all_within_25_percent"
    ] is True
    assert artifact["gate"]["confirmation_complete"] is False
    assert artifact["gate"]["all_acceptance_checks_passed"] is False
    assert all(
        item["design_matrix"]["rank"] == 3
        and item["design_matrix"]["condition_2"] <= 100
        for item in artifact["domains"]
    )


def test_v2_uses_confirmation_only_for_acceptance(tmp_path: Path) -> None:
    training, training_path, confirmation, confirmation_path = _manifests(tmp_path)
    training_index = _index_for_manifest(tmp_path, training, "training-index")
    confirmation_index = _index_for_manifest(
        tmp_path, confirmation, "confirmation-index"
    )

    artifact = analyze(
        split_manifest=training,
        result_indexes=[training_index],
        source_manifest_path=training_path,
        confirmation_manifest=confirmation,
        confirmation_result_indexes=[confirmation_index],
        confirmation_manifest_path=confirmation_path,
    )

    assert artifact["gate"]["confirmation_complete"] is True
    assert artifact["gate"]["confirmation_all_within_25_percent"] is True
    assert artifact["gate"]["all_acceptance_checks_passed"] is True
    assert artifact["metrics"]["confirmation"]["case_count"] == 102
    assert artifact["metrics"]["confirmation"][
        "maximum_absolute_relative_error"
    ] < 1e-8


def test_design_diagnostics_match_frozen_identifiability_gate() -> None:
    diagnostics = _design_diagnostics(
        [
            [1.0, 0.25, 0.75],
            [1.0, 1.0, 0.0],
            [1.0, 3.01, 0.99],
            [1.0, 3.75, 0.25],
        ]
    )

    assert diagnostics["rank"] == 3
    assert diagnostics["condition_2"] < 100


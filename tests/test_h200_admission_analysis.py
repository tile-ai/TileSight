from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.analyze_h200_admission_split import FEATURE_NAMES, _features, analyze, main
from tools.h200_admission_split import build_admission_split
from tools.run_h200_admission_split import _partition_paired_cases
from tools.tileops_cupti_validation import stable_json_digest


def _seal(value: dict[str, object], field: str) -> dict[str, object]:
    value.pop(field, None)
    value[field] = stable_json_digest(value)
    return value


def _evidence(tmp_path: Path):
    split = build_admission_split()
    coefficients = [0.35e-6, 0.01e-6, 0.02e-6, 0.003e-6] + [
        (index + 1) * 0.004e-6 for index in range(len(FEATURE_NAMES) - 4)
    ]
    indexes = []
    for partition in range(3):
        results = []
        cases = _partition_paired_cases(
            split["cases"], partition_count=3, partition_index=partition
        )
        for case in cases:
            parameters = case["parameters"]
            measured = sum(
                coefficient * feature
                for coefficient, feature in zip(
                    coefficients,
                    _features(parameters, sm_count=132),
                    strict=True,
                )
            )
            if parameters["body"] == "observable_store":
                measured += 0.02e-6
            result = {
                "schema_version": "h200-admission-calibration-result/v1",
                "status": "comparable",
                "case_id": case["case_id"],
                "case_spec_digest": case["case_spec_digest"],
                "pair_id": case["pair_id"],
                "body": parameters["body"],
                "run_identity_digest": f"run-{partition}",
                "gpu_uuid": f"GPU-{partition}",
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
        path = tmp_path / f"part-{partition}.json"
        path.write_text(json.dumps(index), encoding="utf-8")
        indexes.append((path, index))
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps(split), encoding="utf-8")
    return split, manifest, indexes


def test_admission_analysis_fits_only_zero_work_train_and_accepts_holdout(
    tmp_path: Path,
) -> None:
    split, manifest, indexes = _evidence(tmp_path)

    artifact = analyze(
        split_manifest=split,
        result_indexes=indexes,
        source_manifest_path=manifest,
    )

    assert artifact["fit_contract"]["holdout_used_for_fit"] is False
    assert artifact["fit_contract"]["selected_model"] == "grid_warp_wave_surface"
    assert artifact["gate"]["comparable_case_count"] == 470
    assert artifact["gate"]["all_pairs_same_gpu_and_run"] is True
    assert artifact["gate"]["selected_train_all_within_20_percent"] is True
    assert artifact["gate"]["all_acceptance_checks_passed"] is True
    assert artifact["metrics"]["holdout"]["maximum_absolute_relative_error"] < 1e-8
    assert artifact["metrics"]["paired_store_minus_zero"]["median_s"] == pytest.approx(
        0.02e-6
    )


def test_admission_analysis_holdout_does_not_change_coefficients(tmp_path: Path) -> None:
    split, manifest, indexes = _evidence(tmp_path)
    baseline = analyze(
        split_manifest=split,
        result_indexes=indexes,
        source_manifest_path=manifest,
    )
    changed_indexes = copy.deepcopy(indexes)
    changed = changed_indexes[0][1]
    for result in changed["results"]:
        case = next(item for item in split["cases"] if item["case_id"] == result["case_id"])
        if case["split"] == "holdout":
            result["measurement"]["median_s"] *= 2
            _seal(result, "result_digest")
    _seal(changed, "index_digest")
    changed_indexes[0][0].write_text(json.dumps(changed), encoding="utf-8")

    observed = analyze(
        split_manifest=split,
        result_indexes=changed_indexes,
        source_manifest_path=manifest,
    )

    assert observed["fit_contract"]["selected_model"] == baseline["fit_contract"][
        "selected_model"
    ]
    assert observed["selected_coefficients_s"] == baseline["selected_coefficients_s"]
    assert observed["gate"]["holdout_all_within_25_percent"] is False
    assert observed["gate"]["all_acceptance_checks_passed"] is False


def test_admission_analysis_selects_simplest_training_model(tmp_path: Path) -> None:
    split, manifest, indexes = _evidence(tmp_path)
    for path, index in indexes:
        for result in index["results"]:
            result["measurement"]["median_s"] = (
                0.82e-6 if result["body"] == "observable_store" else 0.80e-6
            )
            _seal(result, "result_digest")
        _seal(index, "index_digest")
        path.write_text(json.dumps(index), encoding="utf-8")

    artifact = analyze(
        split_manifest=split,
        result_indexes=indexes,
        source_manifest_path=manifest,
    )

    assert artifact["fit_contract"]["selected_model"] == "one_time_constant"
    assert artifact["gate"]["holdout_all_within_25_percent"] is True
    assert artifact["gate"]["all_acceptance_checks_passed"] is True


def test_admission_analysis_rejects_selected_model_with_bad_training_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    split, manifest, indexes = _evidence(tmp_path)
    changed = indexes[0][1]
    changed_pair = None
    for result in changed["results"]:
        case = next(item for item in split["cases"] if item["case_id"] == result["case_id"])
        if case["split"] == "train" and changed_pair is None:
            changed_pair = result["pair_id"]
        if result["pair_id"] == changed_pair:
            result["measurement"]["median_s"] *= 2
            _seal(result, "result_digest")
    _seal(changed, "index_digest")
    indexes[0][0].write_text(json.dumps(changed), encoding="utf-8")

    artifact = analyze(
        split_manifest=split,
        result_indexes=indexes,
        source_manifest_path=manifest,
    )

    assert artifact["gate"]["selected_train_all_within_20_percent"] is False
    assert artifact["gate"]["holdout_all_within_25_percent"] is True
    assert artifact["gate"]["all_acceptance_checks_passed"] is False

    output = tmp_path / "failed-analysis.json"
    arguments = [
        "analyze_h200_admission_split.py",
        "--split-manifest",
        str(manifest),
    ]
    for path, _index in indexes:
        arguments.extend(("--result-index", str(path)))
    arguments.extend(("--output", str(output)))
    monkeypatch.setattr("sys.argv", arguments)

    assert main() == 1
    assert output.exists()


def test_admission_analysis_rejects_cross_gpu_pair(tmp_path: Path) -> None:
    split, manifest, indexes = _evidence(tmp_path)
    changed = copy.deepcopy(indexes[0][1])
    changed["results"][0]["gpu_uuid"] = "GPU-other"
    _seal(changed["results"][0], "result_digest")
    _seal(changed, "index_digest")

    with pytest.raises(ValueError, match="crossed GPUs"):
        analyze(
            split_manifest=split,
            result_indexes=[(indexes[0][0], changed), *indexes[1:]],
            source_manifest_path=manifest,
        )

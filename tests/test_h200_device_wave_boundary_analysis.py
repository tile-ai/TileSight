from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.analyze_h200_device_wave_boundary import analyze
from tools.h200_calibration_split import build_calibration_split
from tools.tileops_cupti_validation import stable_json_digest


def _sealed(value: dict[str, object], field: str) -> dict[str, object]:
    value[field] = stable_json_digest(value)
    return value


def _evidence(tmp_path: Path):
    split = build_calibration_split()
    wave_cases = [
        case for case in split["cases"] if case["experiment"] == "device_wave_boundary"
    ]
    indexes = []
    for partition in range(2):
        results = []
        for case in wave_cases[partition::2]:
            parameters = case["parameters"]
            active = parameters["active_ctas"]
            residency = parameters["requested_resident_ctas_per_sm"]
            waves = -(-active // (132 * residency))
            measured = (
                0.60e-6
                + 0.09e-6 * active / 132
                + {1: 0.30e-6, 2: 0.24e-6, 4: 0.21e-6, 8: 0.25e-6}[
                    residency
                ]
                * waves
            )
            result = {
                "schema_version": "h200-device-wave-boundary-result/v1",
                "status": "comparable",
                "case_id": case["case_id"],
                "case_spec_digest": case["case_spec_digest"],
                "run_identity_digest": f"run-{partition}",
                "gpu_uuid": "GPU-test",
                "measurement": {"median_s": measured},
            }
            results.append(_sealed(result, "result_digest"))
        index = {
            "schema_version": "h200-device-wave-boundary-index/v1",
            "complete": True,
            "expected_case_count": len(results),
            "completed_case_count": len(results),
            "results": results,
        }
        _sealed(index, "index_digest")
        path = tmp_path / f"part-{partition}.json"
        path.write_text(json.dumps(index), encoding="utf-8")
        indexes.append((path, index))
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps(split), encoding="utf-8")
    return split, manifest, indexes


def test_wave_calibration_fits_train_and_accepts_unseen_holdout(tmp_path: Path) -> None:
    split, manifest, indexes = _evidence(tmp_path)

    artifact = analyze(
        split_manifest=split,
        result_indexes=indexes,
        source_manifest_path=manifest,
    )

    assert artifact["fit_contract"]["holdout_used_for_fit"] is False
    assert artifact["metrics"]["train"]["case_count"] == 84
    assert artifact["metrics"]["holdout"]["case_count"] == 24
    assert artifact["metrics"]["holdout"]["maximum_absolute_relative_error"] < 1e-8
    assert artifact["gate"]["holdout_all_within_25_percent"] is True


def test_wave_calibration_rejects_tampered_evidence(tmp_path: Path) -> None:
    split, manifest, indexes = _evidence(tmp_path)
    tampered = copy.deepcopy(indexes[0][1])
    tampered["results"][0]["measurement"]["median_s"] *= 2

    with pytest.raises(ValueError, match="index digest drifted"):
        analyze(
            split_manifest=split,
            result_indexes=[(indexes[0][0], tampered), indexes[1]],
            source_manifest_path=manifest,
        )


def test_recorded_wave_calibration_recomputes_from_repository_evidence() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = Path("docs/manifests/h200-primitive-calibration-split-v1.json")
    index_paths = [
        Path("docs/manifests/h200-device-wave-boundary-part0-v3-index.json"),
        Path("docs/manifests/h200-device-wave-boundary-part1-v3-index.json"),
    ]
    expected_path = root / "docs/manifests/h200-device-wave-boundary-calibration-v1.json"
    expected = json.loads(expected_path.read_text(encoding="utf-8"))

    observed = analyze(
        split_manifest=json.loads((root / manifest).read_text(encoding="utf-8")),
        result_indexes=[
            (path, json.loads((root / path).read_text(encoding="utf-8")))
            for path in index_paths
        ],
        source_manifest_path=manifest,
    )

    assert observed == expected

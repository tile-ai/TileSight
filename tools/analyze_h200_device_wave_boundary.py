"""Fit the raw H200 minimal-observable-store activity surface.

The historical schema/file names say ``device-wave-boundary``.  The measured
kernel also performs shared/global stores, so the fitted surface is diagnostic
and must not be consumed as a pure device boundary without body subtraction.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_calibration_split import validate_calibration_split
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from h200_calibration_split import validate_calibration_split
    from tileops_cupti_validation import file_sha256, stable_json_digest

RESIDENCIES = (1, 2, 4, 8)
FEATURE_NAMES = (
    "intercept",
    "active_ctas_per_sm",
    "waves_at_residency_1",
    "waves_at_residency_2",
    "waves_at_residency_4",
    "waves_at_residency_8",
)


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _without_digest(value: Mapping[str, Any], field: str) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key != field}


def _validate_index(value: Mapping[str, Any], *, source: Path) -> list[dict[str, Any]]:
    if value.get("schema_version") != "h200-device-wave-boundary-index/v1":
        raise ValueError(f"unexpected wave index schema: {source}")
    if value.get("complete") is not True:
        raise ValueError(f"wave index is incomplete: {source}")
    if value.get("index_digest") != stable_json_digest(
        _without_digest(value, "index_digest")
    ):
        raise ValueError(f"wave index digest drifted: {source}")
    results = value.get("results")
    if not isinstance(results, list):
        raise TypeError(f"wave index has no result list: {source}")
    if value.get("expected_case_count") != len(results) or value.get(
        "completed_case_count"
    ) != len(results):
        raise ValueError(f"wave index counts do not match results: {source}")
    validated = []
    for result in results:
        if not isinstance(result, dict):
            raise TypeError(f"wave result is not an object: {source}")
        if result.get("schema_version") != "h200-device-wave-boundary-result/v1":
            raise ValueError(f"unexpected wave result schema: {source}")
        if result.get("status") != "comparable":
            raise ValueError(f"wave result is not comparable: {result.get('case_id')}")
        if not isinstance(result.get("run_identity_digest"), str) or not result[
            "run_identity_digest"
        ]:
            raise ValueError(f"wave result has no run identity: {result.get('case_id')}")
        if result.get("result_digest") != stable_json_digest(
            _without_digest(result, "result_digest")
        ):
            raise ValueError(f"wave result digest drifted: {result.get('case_id')}")
        measurement = result.get("measurement")
        if (
            not isinstance(measurement, Mapping)
            or not isinstance(measurement.get("median_s"), (int, float))
            or float(measurement["median_s"]) <= 0
        ):
            raise ValueError(f"wave result has no positive CUPTI median: {source}")
        validated.append(result)
    return validated


def _features(parameters: Mapping[str, Any], *, sm_count: int) -> list[float]:
    active_ctas = int(parameters["active_ctas"])
    threads = int(parameters["threads_per_cta"])
    residency = int(parameters["requested_resident_ctas_per_sm"])
    if active_ctas <= 0 or threads <= 0 or residency not in RESIDENCIES:
        raise ValueError("invalid device-wave case parameters")
    waves = math.ceil(active_ctas / (sm_count * residency))
    return [
        1.0,
        active_ctas / sm_count,
        *(float(waves) if residency == item else 0.0 for item in RESIDENCIES),
    ]


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [matrix[row][:] + [vector[row]] for row in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("device-wave calibration matrix is rank deficient")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [item / divisor for item in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                left - factor * right
                for left, right in zip(augmented[row], augmented[column], strict=True)
            ]
    return [augmented[row][-1] for row in range(size)]


def _least_squares(rows: Sequence[Sequence[float]], values: Sequence[float]) -> list[float]:
    if len(rows) != len(values) or not rows:
        raise ValueError("device-wave training matrix is empty or misaligned")
    width = len(rows[0])
    if len(rows) < width or any(len(row) != width for row in rows):
        raise ValueError("device-wave training matrix has invalid shape")
    normal = [[0.0 for _ in range(width)] for _ in range(width)]
    projected = [0.0 for _ in range(width)]
    for row, value in zip(rows, values, strict=True):
        for left in range(width):
            projected[left] += row[left] * value
            for right in range(width):
                normal[left][right] += row[left] * row[right]
    return _solve_linear_system(normal, projected)


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    errors = [float(row["absolute_relative_error"]) for row in rows]
    return {
        "case_count": len(rows),
        "median_absolute_relative_error": statistics.median(errors),
        "p90_absolute_relative_error": _percentile(errors, 0.9),
        "maximum_absolute_relative_error": max(errors),
        "over_25_percent_count": sum(error > 0.25 for error in errors),
        "all_within_25_percent": all(error <= 0.25 for error in errors),
    }


def analyze(
    *,
    split_manifest: Mapping[str, Any],
    result_indexes: Iterable[tuple[Path, Mapping[str, Any]]],
    source_manifest_path: Path,
) -> dict[str, Any]:
    validate_calibration_split(split_manifest)
    target = split_manifest["target"]
    sm_count = int(target["sm_count"])
    cases = {
        item["case_id"]: item
        for item in split_manifest["cases"]
        if item["experiment"] == "device_wave_boundary"
    }
    results: dict[str, dict[str, Any]] = {}
    index_sources = []
    gpu_uuids = set()
    for source, index in result_indexes:
        validated_results = _validate_index(index, source=source)
        index_sources.append(
            {
                "path": source.as_posix(),
                "sha256": file_sha256(source),
                "index_digest": index["index_digest"],
                "run_identity_digests": sorted(
                    {str(result["run_identity_digest"]) for result in validated_results}
                ),
            }
        )
        for result in validated_results:
            case_id = result["case_id"]
            if case_id in results:
                raise ValueError(f"duplicate device-wave result: {case_id}")
            results[case_id] = result
            gpu_uuid = result.get("gpu_uuid")
            if not isinstance(gpu_uuid, str) or not gpu_uuid:
                raise ValueError(f"wave result has no GPU UUID: {case_id}")
            gpu_uuids.add(gpu_uuid)
    missing = sorted(set(cases) - set(results))
    extra = sorted(set(results) - set(cases))
    if missing or extra:
        raise ValueError(f"device-wave evidence coverage mismatch: missing={missing}, extra={extra}")
    if not gpu_uuids:
        raise ValueError("device-wave evidence has no GPU identity")

    observations = []
    for case_id, case in sorted(cases.items()):
        result = results[case_id]
        if result["case_spec_digest"] != case["case_spec_digest"]:
            raise ValueError(f"device-wave case specification drifted: {case_id}")
        observations.append(
            {
                "case_id": case_id,
                "split": case["split"],
                "parameters": case["parameters"],
                "features": _features(case["parameters"], sm_count=sm_count),
                "cupti_median_s": float(result["measurement"]["median_s"]),
                "result_digest": result["result_digest"],
            }
        )
    training = [row for row in observations if row["split"] == "train"]
    coefficients = _least_squares(
        [row["features"] for row in training],
        [row["cupti_median_s"] for row in training],
    )
    evaluated = []
    for row in observations:
        predicted = sum(
            coefficient * feature
            for coefficient, feature in zip(coefficients, row["features"], strict=True)
        )
        actual = row["cupti_median_s"]
        error = abs(predicted - actual) / actual
        evaluated.append(
            {
                **row,
                "predicted_s": predicted,
                "absolute_relative_error": error,
                "within_25_percent": error <= 0.25,
            }
        )
    train_rows = [row for row in evaluated if row["split"] == "train"]
    holdout_rows = [row for row in evaluated if row["split"] == "holdout"]
    artifact = {
        "schema_version": "h200-device-wave-boundary-calibration/v1",
        "interpretation": {
            "measured_body": "minimal_observable_store",
            "contains_shared_and_global_store_service": True,
            "deployable_as_device_boundary": False,
            "required_before_deployment": (
                "zero-semantic-work or paired TileSight-scheduled-body subtraction"
            ),
        },
        "target": target,
        "fit_contract": {
            "fitted_split": "train",
            "holdout_used_for_fit": False,
            "timing_source": "CUPTI activity median",
            "model": "ordinary_least_squares",
            "feature_names": list(FEATURE_NAMES),
            "equation": (
                "raw_minimal_skeleton_activity = intercept + active_ctas_per_sm + "
                "residency-specific "
                "ceil(active_ctas / (sm_count * residency))"
            ),
            "acceptance_threshold": 0.25,
        },
        "coefficients_s": dict(zip(FEATURE_NAMES, coefficients, strict=True)),
        "metrics": {
            "train": _metrics(train_rows),
            "holdout": _metrics(holdout_rows),
        },
        "gate": {
            "holdout_case_count": len(holdout_rows),
            "holdout_all_within_25_percent": all(
                row["within_25_percent"] for row in holdout_rows
            ),
        },
        "evidence": {
            "split_manifest": {
                "path": source_manifest_path.as_posix(),
                "sha256": file_sha256(source_manifest_path),
                "inventory_digest": split_manifest["inventory_digest"],
            },
            "result_indexes": sorted(index_sources, key=lambda row: row["sha256"]),
            "gpu_uuids": sorted(gpu_uuids),
        },
        "cases": evaluated,
    }
    artifact["analysis_digest"] = stable_json_digest(artifact)
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--result-index", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    split = _read(arguments.split_manifest)
    artifact = analyze(
        split_manifest=split,
        result_indexes=[(path, _read(path)) for path in arguments.result_index],
        source_manifest_path=arguments.split_manifest,
    )
    _write(arguments.output, artifact)
    print(json.dumps(artifact["metrics"], indent=2, sort_keys=True))
    return 0 if artifact["gate"]["holdout_all_within_25_percent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

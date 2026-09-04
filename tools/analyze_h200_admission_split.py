"""Fit the H200 zero-semantic-work admission surface and audit paired deltas."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_admission_split import (
        OBSERVED_RESIDENCY_THREAD_PAIRS,
        validate_admission_split,
    )
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from h200_admission_split import (  # type: ignore[no-redef]
        OBSERVED_RESIDENCY_THREAD_PAIRS,
        validate_admission_split,
    )
    from tileops_cupti_validation import (  # type: ignore[no-redef]
        file_sha256,
        stable_json_digest,
    )

RESIDENCIES = tuple(sorted({item[0] for item in OBSERVED_RESIDENCY_THREAD_PAIRS}))
FEATURE_NAMES = (
    "intercept",
    "warps_per_cta",
    "active_ctas_per_sm",
    "active_warps_per_sm",
    *(f"physical_waves_at_residency_{item}" for item in RESIDENCIES),
)


def _without_digest(value: Mapping[str, Any], field: str) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key != field}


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


def _features(parameters: Mapping[str, Any], *, sm_count: int) -> list[float]:
    active_ctas = int(parameters["active_ctas"])
    threads = int(parameters["threads_per_cta"])
    residency = int(parameters["requested_resident_ctas_per_sm"])
    if active_ctas <= 0 or threads <= 0 or residency not in RESIDENCIES:
        raise ValueError("invalid H200 admission parameters")
    warps = math.ceil(threads / 32)
    waves = math.ceil(active_ctas / (sm_count * residency))
    return [
        1.0,
        float(warps),
        active_ctas / sm_count,
        active_ctas * warps / sm_count,
        *(float(waves) if residency == item else 0.0 for item in RESIDENCIES),
    ]


def _underfilled_features(
    parameters: Mapping[str, Any], *, sm_count: int
) -> list[float]:
    active_ctas = int(parameters["active_ctas"])
    residency = int(parameters["requested_resident_ctas_per_sm"])
    capacity = sm_count * residency
    tail = active_ctas % capacity
    underfilled = tail > 0 and math.ceil(tail / residency) < sm_count
    return [1.0, float(underfilled)]


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [matrix[row][:] + [vector[row]] for row in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("H200 admission calibration matrix is rank deficient")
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


def _least_squares(
    rows: Sequence[Sequence[float]], values: Sequence[float]
) -> list[float]:
    if not rows or len(rows) != len(values):
        raise ValueError("H200 admission training matrix is empty or misaligned")
    width = len(rows[0])
    if len(rows) < width or any(len(row) != width for row in rows):
        raise ValueError("H200 admission training matrix has invalid shape")
    normal = [[0.0] * width for _ in range(width)]
    projected = [0.0] * width
    for row, value in zip(rows, values, strict=True):
        for left in range(width):
            projected[left] += row[left] * value
            for right in range(width):
                normal[left][right] += row[left] * row[right]
    return _solve(normal, projected)


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _error_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    errors = [float(item["absolute_relative_error"]) for item in rows]
    return {
        "case_count": len(rows),
        "median_absolute_relative_error": statistics.median(errors),
        "p90_absolute_relative_error": _percentile(errors, 0.9),
        "maximum_absolute_relative_error": max(errors),
        "over_25_percent_count": sum(item > 0.25 for item in errors),
        "all_within_25_percent": all(item <= 0.25 for item in errors),
    }


def _delta_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = [float(item["store_minus_zero_s"]) for item in rows]
    return {
        "pair_count": len(values),
        "minimum_s": min(values),
        "p10_s": _percentile(values, 0.1),
        "median_s": statistics.median(values),
        "p90_s": _percentile(values, 0.9),
        "maximum_s": max(values),
        "negative_count": sum(item < 0 for item in values),
    }


def _candidate_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, Any]:
    rows = [
        {"absolute_relative_error": abs(left - right) / left}
        for left, right in zip(actual, predicted, strict=True)
    ]
    return _error_metrics(rows)


def _validate_index(
    value: Mapping[str, Any], *, source: Path
) -> list[dict[str, Any]]:
    if value.get("schema_version") != "h200-admission-calibration-index/v1":
        raise ValueError(f"unexpected admission index schema: {source}")
    if value.get("complete") is not True:
        raise ValueError(f"admission index is incomplete: {source}")
    if value.get("index_digest") != stable_json_digest(
        _without_digest(value, "index_digest")
    ):
        raise ValueError(f"admission index digest drifted: {source}")
    results = value.get("results")
    if not isinstance(results, list):
        raise TypeError(f"admission index has no result list: {source}")
    if value.get("expected_case_count") != len(results) or value.get(
        "completed_case_count"
    ) != len(results):
        raise ValueError(f"admission index counts do not match: {source}")
    validated = []
    for result in results:
        if not isinstance(result, dict):
            raise TypeError(f"admission result is not an object: {source}")
        if result.get("schema_version") != "h200-admission-calibration-result/v1":
            raise ValueError(f"unexpected admission result schema: {source}")
        if result.get("status") != "comparable":
            raise ValueError(f"admission result is not comparable: {result.get('case_id')}")
        if result.get("result_digest") != stable_json_digest(
            _without_digest(result, "result_digest")
        ):
            raise ValueError(f"admission result digest drifted: {result.get('case_id')}")
        measurement = result.get("measurement")
        if (
            not isinstance(measurement, Mapping)
            or not isinstance(measurement.get("median_s"), (int, float))
            or float(measurement["median_s"]) <= 0
        ):
            raise ValueError(f"admission result has no positive CUPTI median: {source}")
        validated.append(result)
    return validated


def analyze(
    *,
    split_manifest: Mapping[str, Any],
    result_indexes: Iterable[tuple[Path, Mapping[str, Any]]],
    source_manifest_path: Path,
) -> dict[str, Any]:
    validate_admission_split(split_manifest)
    target = split_manifest["target"]
    sm_count = int(target["sm_count"])
    cases = {item["case_id"]: item for item in split_manifest["cases"]}
    results: dict[str, dict[str, Any]] = {}
    index_sources = []
    for source, index in result_indexes:
        validated = _validate_index(index, source=source)
        index_sources.append(
            {
                "path": source.as_posix(),
                "sha256": file_sha256(source),
                "index_digest": index["index_digest"],
                "run_identity_digests": sorted(
                    {str(item["run_identity_digest"]) for item in validated}
                ),
            }
        )
        for result in validated:
            case_id = str(result["case_id"])
            if case_id in results:
                raise ValueError(f"duplicate H200 admission result: {case_id}")
            results[case_id] = result
    missing = sorted(set(cases) - set(results))
    extra = sorted(set(results) - set(cases))
    if missing or extra:
        raise ValueError(
            f"H200 admission evidence coverage mismatch: missing={missing}, extra={extra}"
        )

    observations = []
    paired: dict[str, dict[str, Any]] = {}
    for case_id, case in sorted(cases.items()):
        result = results[case_id]
        if result["case_spec_digest"] != case["case_spec_digest"]:
            raise ValueError(f"H200 admission case specification drifted: {case_id}")
        if result["pair_id"] != case["pair_id"]:
            raise ValueError(f"H200 admission pair identity drifted: {case_id}")
        if result["body"] != case["parameters"]["body"]:
            raise ValueError(f"H200 admission body identity drifted: {case_id}")
        measurement_s = float(result["measurement"]["median_s"])
        paired.setdefault(case["pair_id"], {})[result["body"]] = {
            "case_id": case_id,
            "measurement_s": measurement_s,
            "gpu_uuid": result["gpu_uuid"],
            "run_identity_digest": result["run_identity_digest"],
            "result_digest": result["result_digest"],
            "split": case["split"],
            "parameters": case["parameters"],
        }
        if result["body"] == "zero_semantic_work":
            observations.append(
                {
                    "case_id": case_id,
                    "pair_id": case["pair_id"],
                    "split": case["split"],
                    "parameters": case["parameters"],
                    "features": _features(case["parameters"], sm_count=sm_count),
                    "cupti_median_s": measurement_s,
                    "gpu_uuid": result["gpu_uuid"],
                    "result_digest": result["result_digest"],
                }
            )

    deltas = []
    for pair_id, bodies in sorted(paired.items()):
        if set(bodies) != {"zero_semantic_work", "observable_store"}:
            raise ValueError(f"H200 admission pair is incomplete: {pair_id}")
        zero = bodies["zero_semantic_work"]
        store = bodies["observable_store"]
        if zero["gpu_uuid"] != store["gpu_uuid"]:
            raise ValueError(f"H200 admission pair crossed GPUs: {pair_id}")
        if zero["run_identity_digest"] != store["run_identity_digest"]:
            raise ValueError(f"H200 admission pair crossed runs: {pair_id}")
        deltas.append(
            {
                "pair_id": pair_id,
                "split": zero["split"],
                "parameters": {
                    key: value
                    for key, value in zero["parameters"].items()
                    if key != "body"
                },
                "gpu_uuid": zero["gpu_uuid"],
                "zero_s": zero["measurement_s"],
                "store_s": store["measurement_s"],
                "store_minus_zero_s": store["measurement_s"]
                - zero["measurement_s"],
                "zero_result_digest": zero["result_digest"],
                "store_result_digest": store["result_digest"],
            }
        )

    training = [item for item in observations if item["split"] == "train"]
    full_coefficients = _least_squares(
        [item["features"] for item in training],
        [item["cupti_median_s"] for item in training],
    )
    training_actual = [item["cupti_median_s"] for item in training]
    constant_coefficients = [statistics.median(training_actual)]
    underfilled_coefficients = _least_squares(
        [
            _underfilled_features(item["parameters"], sm_count=sm_count)
            for item in training
        ],
        training_actual,
    )
    candidates = {
        "one_time_constant": {
            "feature_names": ["intercept"],
            "coefficients_s": constant_coefficients,
            "training_metrics": _candidate_metrics(
                training_actual,
                [constant_coefficients[0]] * len(training),
            ),
        },
        "constant_plus_underfilled_tail": {
            "feature_names": ["intercept", "underfilled_tail"],
            "coefficients_s": underfilled_coefficients,
            "training_metrics": _candidate_metrics(
                training_actual,
                [
                    sum(
                        coefficient * feature
                        for coefficient, feature in zip(
                            underfilled_coefficients,
                            _underfilled_features(
                                item["parameters"], sm_count=sm_count
                            ),
                            strict=True,
                        )
                    )
                    for item in training
                ],
            ),
        },
        "grid_warp_wave_surface": {
            "feature_names": list(FEATURE_NAMES),
            "coefficients_s": full_coefficients,
            "training_metrics": _candidate_metrics(
                training_actual,
                [
                    sum(
                        coefficient * feature
                        for coefficient, feature in zip(
                            full_coefficients, item["features"], strict=True
                        )
                    )
                    for item in training
                ],
            ),
        },
    }
    selection_margin = 0.20
    if (
        candidates["one_time_constant"]["training_metrics"][
            "maximum_absolute_relative_error"
        ]
        <= selection_margin
    ):
        selected_model = "one_time_constant"
    elif (
        candidates["constant_plus_underfilled_tail"]["training_metrics"][
            "maximum_absolute_relative_error"
        ]
        <= selection_margin
    ):
        selected_model = "constant_plus_underfilled_tail"
    else:
        selected_model = "grid_warp_wave_surface"

    def predict(item: Mapping[str, Any]) -> float:
        if selected_model == "one_time_constant":
            return constant_coefficients[0]
        if selected_model == "constant_plus_underfilled_tail":
            features = _underfilled_features(item["parameters"], sm_count=sm_count)
            return sum(
                coefficient * feature
                for coefficient, feature in zip(
                    underfilled_coefficients, features, strict=True
                )
            )
        return sum(
            coefficient * feature
            for coefficient, feature in zip(
                full_coefficients, item["features"], strict=True
            )
        )

    evaluated = []
    for item in observations:
        predicted = predict(item)
        if predicted <= 0:
            raise ValueError(f"H200 admission model predicted non-positive time: {item['case_id']}")
        actual = item["cupti_median_s"]
        error = abs(predicted - actual) / actual
        evaluated.append(
            {
                **item,
                "predicted_s": predicted,
                "absolute_relative_error": error,
                "within_25_percent": error <= 0.25,
            }
        )
    train_rows = [item for item in evaluated if item["split"] == "train"]
    holdout_rows = [item for item in evaluated if item["split"] == "holdout"]
    selected_train_all_within_20_percent = (
        candidates[selected_model]["training_metrics"][
            "maximum_absolute_relative_error"
        ]
        <= selection_margin
    )
    holdout_all_within_25_percent = all(
        item["within_25_percent"] for item in holdout_rows
    )
    artifact = {
        "schema_version": "h200-admission-surface-analysis/v1",
        "target": target,
        "fit_contract": {
            "measured_body": "zero_semantic_work",
            "fitted_split": "train",
            "holdout_used_for_fit": False,
            "timing_source": "CUPTI kernel activity median",
            "model": "ordinary_least_squares",
            "feature_names": list(FEATURE_NAMES),
            "equation": (
                "admission_s = intercept + warps_per_cta + active_ctas_per_sm + "
                "active_warps_per_sm + residency-specific physical waves"
            ),
            "acceptance_threshold": 0.25,
            "training_selection_margin": selection_margin,
            "selection_order": [
                "one_time_constant",
                "constant_plus_underfilled_tail",
                "grid_warp_wave_surface",
            ],
            "selected_model": selected_model,
            "holdout_may_change_selection": False,
            "owner_selection_deferred_until_pair_additivity": True,
        },
        "candidate_models": candidates,
        "selected_coefficients_s": dict(
            zip(
                candidates[selected_model]["feature_names"],
                candidates[selected_model]["coefficients_s"],
                strict=True,
            )
        ),
        "metrics": {
            "train": _error_metrics(train_rows),
            "holdout": _error_metrics(holdout_rows),
            "paired_store_minus_zero": _delta_metrics(deltas),
        },
        "gate": {
            "expected_case_count": len(cases),
            "comparable_case_count": len(results),
            "zero_work_holdout_case_count": len(holdout_rows),
            "holdout_all_within_25_percent": holdout_all_within_25_percent,
            "selected_train_all_within_20_percent": (
                selected_train_all_within_20_percent
            ),
            "all_pairs_same_gpu_and_run": True,
            "all_acceptance_checks_passed": (
                selected_train_all_within_20_percent
                and holdout_all_within_25_percent
            ),
        },
        "evidence": {
            "split_manifest": {
                "path": source_manifest_path.as_posix(),
                "sha256": file_sha256(source_manifest_path),
                "inventory_digest": split_manifest["inventory_digest"],
            },
            "result_indexes": sorted(index_sources, key=lambda item: item["sha256"]),
            "gpu_uuids": sorted({item["gpu_uuid"] for item in observations}),
        },
        "zero_work_cases": evaluated,
        "paired_deltas": deltas,
    }
    artifact["analysis_digest"] = stable_json_digest(artifact)
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--result-index", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    artifact = analyze(
        split_manifest=_read(arguments.split_manifest),
        result_indexes=[(path, _read(path)) for path in arguments.result_index],
        source_manifest_path=arguments.split_manifest,
    )
    _write(arguments.output, artifact)
    print(json.dumps(artifact["metrics"], indent=2, sort_keys=True))
    return 0 if artifact["gate"]["all_acceptance_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

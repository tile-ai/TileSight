"""Fit and validate the reviewed H200 capacity-wave admission model."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from tools.analyze_h200_admission_split import (
        _error_metrics,
        _least_squares,
        _validate_index,
        _write,
    )
    from tools.h200_admission_split import (
        OBSERVED_RESIDENCY_THREAD_PAIRS,
        validate_admission_confirmation,
        validate_admission_split,
    )
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from analyze_h200_admission_split import (  # type: ignore[no-redef]
        _error_metrics,
        _least_squares,
        _validate_index,
        _write,
    )
    from h200_admission_split import (  # type: ignore[no-redef]
        OBSERVED_RESIDENCY_THREAD_PAIRS,
        validate_admission_confirmation,
        validate_admission_split,
    )
    from tileops_cupti_validation import (  # type: ignore[no-redef]
        file_sha256,
        stable_json_digest,
    )

MODEL_REVISION = "h200-admission-capacity-wave/v2"
FEATURE_NAMES = (
    "intercept",
    "equivalent_capacity_waves",
    "underfilled_amount",
)
MAX_CONDITION_2 = 100.0
TRAIN_MAX_ERROR = 0.20
VALIDATION_MAX_ERROR = 0.25


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _capacity_features(
    parameters: Mapping[str, Any], *, sm_count: int
) -> list[float]:
    active_ctas = int(parameters["active_ctas"])
    residency = int(parameters["requested_resident_ctas_per_sm"])
    threads = int(parameters["threads_per_cta"])
    if active_ctas <= 0 or residency <= 0 or threads <= 0 or sm_count <= 0:
        raise ValueError("invalid H200 admission capacity-wave parameters")
    capacity = sm_count * residency
    full_waves, tail_ctas = divmod(active_ctas, capacity)
    if tail_ctas:
        tail_groups = math.ceil(tail_ctas / residency)
        tail_fraction = tail_groups / sm_count
        underfilled = 1.0 - tail_fraction
    else:
        tail_fraction = 0.0
        underfilled = 0.0
    return [1.0, full_waves + tail_fraction, underfilled]


def _jacobi_eigenvalues_symmetric(matrix: Sequence[Sequence[float]]) -> list[float]:
    """Return eigenvalues of a small real symmetric matrix without a dependency."""
    size = len(matrix)
    values = [list(row) for row in matrix]
    if size == 0 or any(len(row) != size for row in values):
        raise ValueError("Jacobi input must be a non-empty square matrix")
    for _iteration in range(64):
        left, right = max(
            (
                (row, column)
                for row in range(size)
                for column in range(row + 1, size)
            ),
            key=lambda item: abs(values[item[0]][item[1]]),
            default=(0, 0),
        )
        off_diagonal = abs(values[left][right]) if left != right else 0.0
        diagonal_scale = max(abs(values[index][index]) for index in range(size))
        if off_diagonal <= max(1.0, diagonal_scale) * 1e-15:
            break
        angle = 0.5 * math.atan2(
            2.0 * values[left][right],
            values[right][right] - values[left][left],
        )
        cosine = math.cos(angle)
        sine = math.sin(angle)
        old_left = values[left][left]
        old_right = values[right][right]
        old_cross = values[left][right]
        values[left][left] = (
            cosine * cosine * old_left
            - 2.0 * sine * cosine * old_cross
            + sine * sine * old_right
        )
        values[right][right] = (
            sine * sine * old_left
            + 2.0 * sine * cosine * old_cross
            + cosine * cosine * old_right
        )
        values[left][right] = values[right][left] = 0.0
        for index in range(size):
            if index in (left, right):
                continue
            old_index_left = values[index][left]
            old_index_right = values[index][right]
            values[index][left] = values[left][index] = (
                cosine * old_index_left - sine * old_index_right
            )
            values[index][right] = values[right][index] = (
                sine * old_index_left + cosine * old_index_right
            )
    return sorted(values[index][index] for index in range(size))


def _design_diagnostics(rows: Sequence[Sequence[float]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("capacity-wave design matrix is empty")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("capacity-wave design matrix is ragged")
    gram = [[0.0] * width for _ in range(width)]
    for row in rows:
        for left in range(width):
            for right in range(width):
                gram[left][right] += row[left] * row[right]
    eigenvalues = _jacobi_eigenvalues_symmetric(gram)
    singular_values = sorted(
        (math.sqrt(max(0.0, item)) for item in eigenvalues), reverse=True
    )
    largest = singular_values[0]
    tolerance = max(len(rows), width) * 2.220446049250313e-16 * largest
    rank = sum(item > tolerance for item in singular_values)
    smallest = singular_values[-1]
    condition = math.inf if smallest <= 0 else largest / smallest
    return {
        "row_count": len(rows),
        "column_count": width,
        "rank": rank,
        "singular_values": singular_values,
        "condition_2": condition,
        "maximum_condition_2": MAX_CONDITION_2,
    }


def _constraints_hold(coefficients: Sequence[float]) -> bool:
    intercept, wave_slope, tail_adjust = coefficients
    return (
        intercept > 0
        and wave_slope >= tail_adjust >= 0
    )


def _fit_domain(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    design = [item["capacity_features"] for item in rows]
    actual = [float(item["cupti_median_s"]) for item in rows]
    diagnostics = _design_diagnostics(design)
    base = {
        "design_matrix": diagnostics,
        "training_case_ids": [str(item["case_id"]) for item in rows],
        "training_result_digests": [str(item["result_digest"]) for item in rows],
    }
    if diagnostics["rank"] != len(FEATURE_NAMES):
        return {**base, "status": "failed", "reason": "design_matrix_rank"}
    if diagnostics["condition_2"] > MAX_CONDITION_2:
        return {**base, "status": "failed", "reason": "design_matrix_condition"}

    coefficients = _least_squares(design, actual)
    constraint_path = "unconstrained"
    if not _constraints_hold(coefficients):
        intercept, wave_slope, tail_adjust = coefficients
        only_negative_tail = (
            intercept > 0
            and wave_slope >= 0
            and tail_adjust < 0
        )
        if not only_negative_tail:
            return {
                **base,
                "status": "failed",
                "reason": "coefficient_constraints",
                "unconstrained_coefficients_s": dict(
                    zip(FEATURE_NAMES, coefficients, strict=True)
                ),
            }
        reduced = _least_squares(
            [[row[0], row[1]] for row in design], actual
        )
        coefficients = [reduced[0], reduced[1], 0.0]
        constraint_path = "tail_adjust_fixed_zero"
        if not _constraints_hold(coefficients):
            return {
                **base,
                "status": "failed",
                "reason": "refitted_coefficient_constraints",
                "refitted_coefficients_s": dict(
                    zip(FEATURE_NAMES, coefficients, strict=True)
                ),
            }
    predicted = [
        sum(
            coefficient * feature
            for coefficient, feature in zip(coefficients, features, strict=True)
        )
        for features in design
    ]
    if any(item <= 0 for item in predicted):
        return {**base, "status": "failed", "reason": "nonpositive_prediction"}
    return {
        **base,
        "status": "fitted",
        "constraint_path": constraint_path,
        "coefficients_s": dict(zip(FEATURE_NAMES, coefficients, strict=True)),
    }


def _load_observations(
    *,
    manifest: Mapping[str, Any],
    result_indexes: Iterable[tuple[Path, Mapping[str, Any]]],
    sm_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cases = {str(item["case_id"]): item for item in manifest["cases"]}
    results: dict[str, dict[str, Any]] = {}
    sources = []
    for source, index in result_indexes:
        validated = _validate_index(index, source=source)
        sources.append(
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
    pair_runs: dict[str, tuple[str, str]] = {}
    pair_bodies: dict[str, set[str]] = {}
    for case_id, case in sorted(cases.items()):
        result = results[case_id]
        if result["case_spec_digest"] != case["case_spec_digest"]:
            raise ValueError(f"H200 admission case specification drifted: {case_id}")
        if result["pair_id"] != case["pair_id"]:
            raise ValueError(f"H200 admission pair identity drifted: {case_id}")
        if result["body"] != case["parameters"]["body"]:
            raise ValueError(f"H200 admission body identity drifted: {case_id}")
        pair_id = str(case["pair_id"])
        identity = (str(result["gpu_uuid"]), str(result["run_identity_digest"]))
        if pair_id in pair_runs and pair_runs[pair_id] != identity:
            raise ValueError(f"H200 admission pair crossed GPU or run: {pair_id}")
        pair_runs[pair_id] = identity
        pair_bodies.setdefault(pair_id, set()).add(str(result["body"]))
        if result["body"] != "zero_semantic_work":
            continue
        parameters = case["parameters"]
        observations.append(
            {
                "case_id": case_id,
                "pair_id": pair_id,
                "split": case["split"],
                "position_role": case.get("position_role"),
                "domain": {
                    "resident_ctas_per_sm": int(
                        parameters["requested_resident_ctas_per_sm"]
                    ),
                    "threads_per_cta": int(parameters["threads_per_cta"]),
                },
                "parameters": parameters,
                "capacity_features": _capacity_features(
                    parameters, sm_count=sm_count
                ),
                "cupti_median_s": float(result["measurement"]["median_s"]),
                "gpu_uuid": result["gpu_uuid"],
                "result_digest": result["result_digest"],
            }
        )
    expected_bodies = {"zero_semantic_work", "observable_store"}
    if any(bodies != expected_bodies for bodies in pair_bodies.values()):
        raise ValueError("H200 admission evidence contains an incomplete pair")
    return observations, sorted(sources, key=lambda item: item["sha256"])


def _domain_key(item: Mapping[str, Any]) -> tuple[int, int]:
    domain = item["domain"]
    return int(domain["resident_ctas_per_sm"]), int(domain["threads_per_cta"])


def _evaluate(
    rows: Sequence[Mapping[str, Any]],
    fitted: Mapping[tuple[int, int], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    evaluated = []
    for item in rows:
        model = fitted[_domain_key(item)]
        if model["status"] != "fitted":
            evaluated.append(
                {**item, "predicted_s": None, "absolute_relative_error": None}
            )
            continue
        coefficients = [
            float(model["coefficients_s"][name]) for name in FEATURE_NAMES
        ]
        predicted = sum(
            coefficient * feature
            for coefficient, feature in zip(
                coefficients, item["capacity_features"], strict=True
            )
        )
        actual = float(item["cupti_median_s"])
        evaluated.append(
            {
                **item,
                "predicted_s": predicted,
                "absolute_relative_error": abs(predicted - actual) / actual,
            }
        )
    return evaluated


def _metrics(
    rows: Sequence[Mapping[str, Any]], *, threshold: float
) -> dict[str, Any]:
    comparable = [item for item in rows if item["predicted_s"] is not None]
    if not comparable:
        return {
            "case_count": len(rows),
            "predicted_case_count": 0,
            "all_within_threshold": False,
            "threshold": threshold,
        }
    compatible_rows = [
        {
            "absolute_relative_error": item["absolute_relative_error"],
            "within_25_percent": item["absolute_relative_error"] <= 0.25,
        }
        for item in comparable
    ]
    result = _error_metrics(compatible_rows)
    result.pop("over_25_percent_count")
    result.pop("all_within_25_percent")
    result.update(
        {
            "case_count": len(rows),
            "predicted_case_count": len(comparable),
            "threshold": threshold,
            "over_threshold_count": sum(
                float(item["absolute_relative_error"]) > threshold
                for item in comparable
            ),
            "all_within_threshold": (
                len(comparable) == len(rows)
                and all(
                    float(item["absolute_relative_error"]) <= threshold
                    for item in comparable
                )
            ),
        }
    )
    return result


def analyze(
    *,
    split_manifest: Mapping[str, Any],
    result_indexes: Iterable[tuple[Path, Mapping[str, Any]]],
    source_manifest_path: Path,
    confirmation_manifest: Mapping[str, Any] | None = None,
    confirmation_result_indexes: Iterable[tuple[Path, Mapping[str, Any]]] = (),
    confirmation_manifest_path: Path | None = None,
) -> dict[str, Any]:
    validate_admission_split(split_manifest)
    sm_count = int(split_manifest["target"]["sm_count"])
    original, original_sources = _load_observations(
        manifest=split_manifest,
        result_indexes=result_indexes,
        sm_count=sm_count,
    )
    training = [item for item in original if item["split"] == "train"]
    diagnostic = [item for item in original if item["split"] == "holdout"]

    fitted: dict[tuple[int, int], dict[str, Any]] = {}
    for domain in OBSERVED_RESIDENCY_THREAD_PAIRS:
        rows = [item for item in training if _domain_key(item) == domain]
        fitted[domain] = _fit_domain(rows)
    expected_domains = set(OBSERVED_RESIDENCY_THREAD_PAIRS)
    if {_domain_key(item) for item in original} != expected_domains:
        raise ValueError("H200 admission original evidence domain coverage drifted")

    confirmation: list[dict[str, Any]] = []
    confirmation_sources: list[dict[str, Any]] = []
    confirmation_complete = confirmation_manifest is not None
    if confirmation_manifest is not None:
        validate_admission_confirmation(confirmation_manifest)
        if confirmation_manifest_path is None:
            raise ValueError("confirmation manifest path is required")
        confirmation, confirmation_sources = _load_observations(
            manifest=confirmation_manifest,
            result_indexes=confirmation_result_indexes,
            sm_count=sm_count,
        )
        if {_domain_key(item) for item in confirmation} != expected_domains:
            raise ValueError("H200 admission confirmation domain coverage drifted")
    elif tuple(confirmation_result_indexes):
        raise ValueError("confirmation results require a confirmation manifest")

    train_rows = _evaluate(training, fitted)
    diagnostic_rows = _evaluate(diagnostic, fitted)
    confirmation_rows = _evaluate(confirmation, fitted)
    train_metrics = _metrics(train_rows, threshold=TRAIN_MAX_ERROR)
    diagnostic_metrics = _metrics(
        diagnostic_rows, threshold=VALIDATION_MAX_ERROR
    )
    confirmation_metrics = _metrics(
        confirmation_rows, threshold=VALIDATION_MAX_ERROR
    )
    domains_fitted = all(item["status"] == "fitted" for item in fitted.values())
    all_acceptance_checks_passed = (
        domains_fitted
        and train_metrics["all_within_threshold"]
        and diagnostic_metrics["all_within_threshold"]
        and confirmation_complete
        and confirmation_metrics["all_within_threshold"]
    )
    artifact = {
        "schema_version": "h200-admission-surface-analysis/v2",
        "model_revision": MODEL_REVISION,
        "target": split_manifest["target"],
        "fit_contract": {
            "fitted_body": "zero_semantic_work",
            "fitted_split": "train",
            "original_holdout_role": "diagnostic_after_v1_failure",
            "confirmation_used_for_fit": False,
            "domain_key": ["resident_ctas_per_sm", "threads_per_cta"],
            "feature_names": list(FEATURE_NAMES),
            "constraints": "intercept > 0; wave_slope >= tail_adjust >= 0",
            "unscaled_design_matrix_max_condition_2": MAX_CONDITION_2,
            "unseen_domain_policy": "fail_closed",
            "owner_selection_deferred_until_pair_additivity": True,
        },
        "domains": [
            {
                "domain": {
                    "resident_ctas_per_sm": domain[0],
                    "threads_per_cta": domain[1],
                },
                **fitted[domain],
            }
            for domain in OBSERVED_RESIDENCY_THREAD_PAIRS
        ],
        "metrics": {
            "train": train_metrics,
            "original_holdout_diagnostic": diagnostic_metrics,
            "confirmation": confirmation_metrics,
        },
        "gate": {
            "domain_count": len(fitted),
            "all_domains_fitted": domains_fitted,
            "training_all_within_20_percent": train_metrics[
                "all_within_threshold"
            ],
            "original_holdout_diagnostic_all_within_25_percent": (
                diagnostic_metrics["all_within_threshold"]
            ),
            "confirmation_complete": confirmation_complete,
            "confirmation_all_within_25_percent": (
                confirmation_complete
                and confirmation_metrics["all_within_threshold"]
            ),
            "owner_selection_deferred": True,
            "all_acceptance_checks_passed": all_acceptance_checks_passed,
        },
        "evidence": {
            "training_split_manifest": {
                "path": source_manifest_path.as_posix(),
                "sha256": file_sha256(source_manifest_path),
                "inventory_digest": split_manifest["inventory_digest"],
            },
            "training_result_indexes": original_sources,
            "confirmation_manifest": (
                {
                    "path": confirmation_manifest_path.as_posix(),
                    "sha256": file_sha256(confirmation_manifest_path),
                    "inventory_digest": confirmation_manifest["inventory_digest"],
                }
                if confirmation_manifest is not None
                and confirmation_manifest_path is not None
                else None
            ),
            "confirmation_result_indexes": confirmation_sources,
        },
        "train_cases": train_rows,
        "original_holdout_diagnostic_cases": diagnostic_rows,
        "confirmation_cases": confirmation_rows,
    }
    artifact["analysis_digest"] = stable_json_digest(artifact)
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--result-index", type=Path, action="append", required=True)
    parser.add_argument("--confirmation-manifest", type=Path)
    parser.add_argument("--confirmation-result-index", type=Path, action="append")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if bool(arguments.confirmation_manifest) != bool(
        arguments.confirmation_result_index
    ):
        parser.error(
            "confirmation manifest and confirmation result indexes must be supplied together"
        )
    artifact = analyze(
        split_manifest=_read(arguments.split_manifest),
        result_indexes=[(path, _read(path)) for path in arguments.result_index],
        source_manifest_path=arguments.split_manifest,
        confirmation_manifest=(
            _read(arguments.confirmation_manifest)
            if arguments.confirmation_manifest is not None
            else None
        ),
        confirmation_result_indexes=[
            (path, _read(path))
            for path in (arguments.confirmation_result_index or [])
        ],
        confirmation_manifest_path=arguments.confirmation_manifest,
    )
    _write(arguments.output, artifact)
    print(json.dumps(artifact["metrics"], indent=2, sort_keys=True))
    return 0 if artifact["gate"]["all_acceptance_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

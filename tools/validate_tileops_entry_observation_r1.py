"""Validate Stage-R1 entry observations and cross-process identity stability."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

EXPECTED_CLASS_COUNT = 191
REQUIRED_ALIAS_CLASSES = {
    "tileops.kernels.dropout.DropoutKernel",
    "tileops.kernels.rope.RopeLlama31Kernel",
    "tileops.kernels.rope.RopeLongRopeKernel",
    "tileops.kernels.rope.RopeNeoxKernel",
    "tileops.kernels.rope.RopeNeoxPositionIdsKernel",
    "tileops.kernels.rope.RopeNonNeoxKernel",
    "tileops.kernels.rope.RopeYarnKernel",
}
REQUIRED_SIGNATURE_FILTER_CLASSES = {
    "tileops.kernels.reduction.logsumexp.LogSumExpKernel",
    "tileops.kernels.reduction.softmax.SoftmaxKernel",
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _records(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["kernel_class"]: item for item in payload["records"]}


def validate(
    primary: dict[str, Any], repeat: dict[str, Any]
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    left = _records(primary)
    right = _records(repeat)
    for label, payload, records in (
        ("primary", primary, left),
        ("repeat", repeat, right),
    ):
        if payload.get("pytest_exitstatus") != 0:
            errors.append(f"{label} pytest exit status is not zero")
        if payload.get("record_count") != EXPECTED_CLASS_COUNT:
            errors.append(f"{label} record denominator drifted")
        if payload.get("unique_kernel_class_count") != EXPECTED_CLASS_COUNT:
            errors.append(f"{label} unique class denominator drifted")
        if len(records) != EXPECTED_CLASS_COUNT:
            errors.append(f"{label} class map is incomplete")
        failed = [
            class_id
            for class_id, record in records.items()
            if record["resolution"]["status"] == "failed"
        ]
        if failed:
            errors.append(f"{label} contains failed provider resolutions: {failed!r}")
    if set(left) != set(right):
        errors.append("cross-process kernel class sets differ")
    identity_drift: list[str] = []
    disposition_drift: list[str] = []
    candidate_count = 0
    stable_ids: list[str] = []
    for class_id in sorted(set(left) & set(right)):
        left_resolution = left[class_id]["resolution"]
        right_resolution = right[class_id]["resolution"]
        if left_resolution["status"] != right_resolution["status"]:
            disposition_drift.append(class_id)
        left_candidates = left_resolution["candidates"]
        right_candidates = right_resolution["candidates"]
        candidate_count += len(left_candidates)
        stable_ids.extend(
            item["concrete_specialization_id"] for item in left_candidates
        )
        left_identity = [
            {
                "entry_id": item["entry_id"],
                "stable_id": item["concrete_specialization_id"],
                "identity_payload": item["identity_payload"],
                "source_surface_id": item["source_surface_id"],
                "execution_ordinal": item["execution_ordinal"],
            }
            for item in left_candidates
        ]
        right_identity = [
            {
                "entry_id": item["entry_id"],
                "stable_id": item["concrete_specialization_id"],
                "identity_payload": item["identity_payload"],
                "source_surface_id": item["source_surface_id"],
                "execution_ordinal": item["execution_ordinal"],
            }
            for item in right_candidates
        ]
        if left_identity != right_identity:
            identity_drift.append(class_id)
    if disposition_drift:
        errors.append(f"cross-process disposition drift: {disposition_drift!r}")
    if identity_drift:
        errors.append(f"cross-process specialization identity drift: {identity_drift!r}")
    if len(stable_ids) != len(set(stable_ids)):
        errors.append("primary observation contains duplicate stable specialization IDs")
    for class_id in sorted(REQUIRED_ALIAS_CLASSES):
        resolution = left.get(class_id, {}).get("resolution", {})
        candidates = resolution.get("candidates") or []
        kwargs = {} if not candidates else candidates[0]["builder_kwargs"]
        if resolution.get("status") != "single" or not {
            "threads_arg",
            "npt_arg",
        } <= set(kwargs):
            errors.append(f"versioned alias projection failed for {class_id}")
    for class_id in sorted(REQUIRED_SIGNATURE_FILTER_CLASSES):
        resolution = left.get(class_id, {}).get("resolution", {})
        candidates = resolution.get("candidates") or []
        kwargs = {} if not candidates else candidates[0]["builder_kwargs"]
        if resolution.get("status") != "single" or "tile_n" in kwargs:
            errors.append(f"signature-filtered projection failed for {class_id}")
    receipt = {
        "schema_version": "tileops-entry-observation-stability-receipt/v1",
        "status": "passed" if not errors else "failed",
        "kernel_class_count": len(left),
        "candidate_count": candidate_count,
        "status_counts": primary.get("status_counts"),
        "stable_specialization_id_count": len(set(stable_ids)),
        "cross_process_disposition_drift": disposition_drift,
        "cross_process_identity_drift": identity_drift,
        "alias_projection_class_count": len(REQUIRED_ALIAS_CLASSES),
        "signature_filter_class_count": len(REQUIRED_SIGNATURE_FILTER_CLASSES),
    }
    return errors, receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--repeat", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    primary = _load(arguments.primary)
    repeat = _load(arguments.repeat)
    errors, receipt = validate(primary, repeat)
    receipt["primary_sha256"] = hashlib.sha256(arguments.primary.read_bytes()).hexdigest()
    receipt["repeat_sha256"] = hashlib.sha256(arguments.repeat.read_bytes()).hexdigest()
    receipt["errors"] = errors
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

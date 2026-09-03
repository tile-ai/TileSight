"""Freeze the identity-complete TileOps CUPTI regression inventory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tileops_cupti_validation import (
    file_sha256,
    stable_json_digest,
    validate_prediction_identity,
    validate_stable_workload_identity,
)


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def build_inventory(
    *, model_summary: dict[str, Any], previous_cupti_summary: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    records = model_summary.get("records")
    comparison_rows = previous_cupti_summary.get("comparable_rows")
    if not isinstance(records, list) or not isinstance(comparison_rows, list):
        raise TypeError("source summaries do not contain record inventories")
    by_class = {row.get("kernel_class"): row for row in records}
    if len(by_class) != len(records):
        raise ValueError("model summary repeats a kernel class")
    selected = []
    cases = []
    for comparison in comparison_rows:
        kernel_class = comparison.get("kernel_class")
        record = by_class.get(kernel_class)
        if not isinstance(record, dict):
            raise TypeError(f"regression case has no model record: {kernel_class}")
        stable = record.get("stable_workload_identity")
        prediction = record.get("prediction_identity")
        if not isinstance(stable, dict) or not isinstance(prediction, dict):
            raise TypeError(f"regression case has no formal identities: {kernel_class}")
        validate_stable_workload_identity(stable)
        validate_prediction_identity(prediction)
        if prediction["stable_workload_identity_digest"] != stable["identity_digest"]:
            raise ValueError(f"prediction/workload identity mismatch: {kernel_class}")
        selected.append(record)
        cases.append(
            {
                "stable_workload_identity": stable,
                "prediction_identity": prediction,
                "kernel_class": kernel_class,
                "test_id": record.get("test_id"),
                "source_role": "previous_formal_cupti_comparable_case",
            }
        )
    stable_digests = [row["stable_workload_identity"]["identity_digest"] for row in cases]
    if len(stable_digests) != len(set(stable_digests)):
        raise ValueError("regression inventory repeats a stable workload identity")
    inventory = {
        "schema_version": "tileops-official-regression-inventory/v1",
        "role": "official_regression_inventory",
        "case_count": len(cases),
        "cases": sorted(cases, key=lambda row: row["stable_workload_identity"]["identity_digest"]),
    }
    inventory["inventory_digest"] = stable_json_digest(inventory)
    filtered_summary = {
        "schema_version": "tileops-cupti-model-inventory/v1",
        "role": "official_regression_inventory",
        "inventory_digest": inventory["inventory_digest"],
        "records": selected,
    }
    filtered_summary["summary_digest"] = stable_json_digest(filtered_summary)
    return inventory, filtered_summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-summary", type=Path, required=True)
    parser.add_argument("--previous-cupti-summary", type=Path, required=True)
    parser.add_argument("--inventory-output", type=Path, required=True)
    parser.add_argument("--runner-summary-output", type=Path, required=True)
    arguments = parser.parse_args()
    model_summary = _read(arguments.model_summary)
    previous = _read(arguments.previous_cupti_summary)
    inventory, filtered = build_inventory(
        model_summary=model_summary,
        previous_cupti_summary=previous,
    )
    inventory["sources"] = {
        "model_summary_sha256": file_sha256(arguments.model_summary),
        "previous_cupti_summary_sha256": file_sha256(
            arguments.previous_cupti_summary
        ),
    }
    body = {key: value for key, value in inventory.items() if key != "inventory_digest"}
    inventory["inventory_digest"] = stable_json_digest(body)
    filtered["inventory_digest"] = inventory["inventory_digest"]
    filtered_body = {key: value for key, value in filtered.items() if key != "summary_digest"}
    filtered["summary_digest"] = stable_json_digest(filtered_body)
    _write(arguments.inventory_output, inventory)
    _write(arguments.runner_summary_output, filtered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

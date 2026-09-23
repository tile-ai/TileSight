"""Fail-closed consistency checks for the Stage-7 TileOps scan evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    arguments = parser.parse_args()
    root = arguments.repo_root.resolve()
    manifests = root / "tools" / "data" / "historical-baselines"
    static = _load(manifests / "tileops-kernel-static-inventory-stage7.json")
    construction = _load(
        manifests / "tileops-kernel-construction-inventory-stage7.json"
    )
    dispatch = _load(
        manifests / "tileops-all-smoke-dispatch-observation-stage7.json"
    )
    reconciliation = _load(
        manifests / "tileops-kernel-dispatch-reconciliation-stage7.json"
    )
    profiles = _load(
        manifests / "tileops-kernel-ir-only-profile-observation-stage7.json"
    )
    numeric = _load(
        manifests / "tileops-five-kernel-observation-numeric-stage7.json"
    )
    comparisons = _load(
        manifests / "tileops-kernel-cupti-comparisons-stage7.json"
    )
    matrix = _load(
        manifests / "tileops-kernel-specialization-matrix-stage7.json"
    )
    errors = []
    revision = static["tileops_revision"]
    for name, payload in (
        ("construction", construction),
        ("reconciliation", reconciliation),
        ("comparisons", comparisons),
        ("matrix", matrix),
    ):
        if payload.get("tileops_revision") != revision:
            errors.append(f"{name}: TileOps revision mismatch")
    kernel_ids = [item["kernel_class"] for item in static["kernels"]]
    if (
        len(kernel_ids) != len(set(kernel_ids))
        or len(kernel_ids) != static["kernel_class_count"]
    ):
        errors.append("static kernel IDs/count are inconsistent")
    if static["kernel_class_count"] != 226 or static["op_class_count"] != 204:
        errors.append("frozen static denominator drifted")
    if reconciliation["observed_kernel_class_count"] != 191:
        errors.append("dispatch reconciliation count drifted")
    profile_rows = profiles["profile_observations"]
    profile_ids = [item["kernel_class"] for item in profile_rows]
    if len(profile_ids) != len(set(profile_ids)) or len(profile_ids) != 191:
        errors.append("IR-only profile observations are not one per observed class")
    if not set(profile_ids) <= set(kernel_ids):
        errors.append("IR-only profile includes a class outside static inventory")
    if dispatch["record_count"] != 1901:
        errors.append("official dispatch observation count drifted")
    if profiles.get("pytest_exitstatus") != 0:
        errors.append("representative IR-only pytest run did not pass")
    if matrix.get("scan_policy") != "observation_only_no_production_hotfix":
        errors.append("matrix lost observation-only policy")
    if len(matrix["rows"]) != 231:
        errors.append("specialization matrix row count drifted")
    numeric_by_fixture = {
        item["fixture_id"]: item
        for item in numeric["kernel_profiles"]
        if item.get("fixture_id")
    }
    matrix_by_fixture = {
        item["fixture_id"]: item for item in matrix["rows"] if item.get("fixture_id")
    }
    if len(comparisons["comparisons"]) != 3:
        errors.append("CUPTI comparison count drifted")
    for comparison in comparisons["comparisons"]:
        fixture_id = comparison["fixture_id"]
        source = numeric_by_fixture.get(fixture_id)
        rendered = matrix_by_fixture.get(fixture_id)
        if source is None or rendered is None:
            errors.append(f"{fixture_id}: comparison is orphaned")
            continue
        if source["kernel_class"] != comparison["kernel_class"]:
            errors.append(f"{fixture_id}: numeric/comparison kernel mismatch")
        if rendered["relative_error"] != comparison["relative_error"]:
            errors.append(f"{fixture_id}: rendered comparison drifted")
        measurement = comparison["measurement"]
        if measurement.get("timing_source") != "CUPTI activity timestamp":
            errors.append(f"{fixture_id}: timing authority is not CUPTI activity")
        if measurement.get("cuda_events_used") is not False:
            errors.append(f"{fixture_id}: CUDA events are not explicitly excluded")
        if int(measurement.get("instances", 0)) <= 0:
            errors.append(f"{fixture_id}: no CUPTI samples")
    if errors:
        print(json.dumps({"status": "failed", "errors": errors}, indent=2))
        return 1
    print(
        json.dumps(
            {
                "status": "complete",
                "tileops_revision": revision,
                "static_kernel_classes": len(kernel_ids),
                "dispatch_records": dispatch["record_count"],
                "profiled_kernel_classes": len(profile_ids),
                "matrix_rows": len(matrix["rows"]),
                "cupti_comparisons": len(comparisons["comparisons"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Render the closed transition for the 28 legacy entry-unavailable rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-matrix", type=Path, required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--surface-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    legacy = _load(arguments.legacy_matrix)
    observation = _load(arguments.observation)
    audit = _load(arguments.surface_audit)
    old_rows = [
        item
        for item in legacy["rows"]
        if item.get("actual_support") == "entry_unavailable"
    ]
    observed_by_class = {
        item["kernel_class"]: item for item in observation["records"]
    }
    audit_by_class = {item["kernel_class"]: item for item in audit["rows"]}
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    for old in old_rows:
        class_id = old["kernel_class"]
        observed = observed_by_class.get(class_id)
        source = audit_by_class.get(class_id)
        if observed is None or source is None:
            errors.append(f"legacy unavailable class lacks R1 closure: {class_id}")
            continue
        resolution = observed["resolution"]
        status = resolution["status"]
        if status == "failed":
            errors.append(f"legacy unavailable class remains failed: {class_id}")
        diagnostics = resolution["diagnostics"]
        if status in {"opaque", "multi_inseparable"} and not diagnostics:
            errors.append(f"unresolved disposition lacks evidence: {class_id}")
        candidates = resolution["candidates"]
        if status in {"single", "multi_separable"} and not candidates:
            errors.append(f"resolved disposition lacks concrete candidate: {class_id}")
        rows.append(
            {
                "legacy_fixture_id": old.get("fixture_id"),
                "kernel_class": class_id,
                "legacy_disposition": "builder_unavailable",
                "r1_disposition": status,
                "candidate_count": len(candidates),
                "concrete_specialization_ids": [
                    item["concrete_specialization_id"] for item in candidates
                ],
                "source_surface_ids": [
                    item["source_surface_id"] for item in candidates
                ],
                "diagnostic_codes": [item["code"] for item in diagnostics],
                "diagnostic_details": [item["details"] for item in diagnostics],
                "source_file": source["source_file"],
                "source_sha256": source["source_sha256"],
                "forward_line": source["forward_line"],
                "static_provisional_disposition": source[
                    "provisional_disposition"
                ],
                "reachable_builder_factories": source[
                    "reachable_builder_factories"
                ],
            }
        )
    counts: dict[str, int] = {}
    for row in rows:
        status = row["r1_disposition"]
        counts[status] = counts.get(status, 0) + 1
    if len(old_rows) != 28 or len(rows) != 28:
        errors.append(
            f"legacy unavailable denominator drifted: old={len(old_rows)}, closed={len(rows)}"
        )
    payload = {
        "schema_version": "tileops-entry-transition-r1/v1",
        "status": "passed" if not errors else "failed",
        "tileops_revision": observation["provider_revision"],
        "legacy_matrix_sha256": hashlib.sha256(
            arguments.legacy_matrix.read_bytes()
        ).hexdigest(),
        "observation_sha256": hashlib.sha256(
            arguments.observation.read_bytes()
        ).hexdigest(),
        "surface_audit_sha256": hashlib.sha256(
            arguments.surface_audit.read_bytes()
        ).hexdigest(),
        "legacy_unavailable_count": len(old_rows),
        "closed_row_count": len(rows),
        "r1_disposition_counts": dict(sorted(counts.items())),
        "errors": errors,
        "rows": rows,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in payload.items() if key != "rows"},
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

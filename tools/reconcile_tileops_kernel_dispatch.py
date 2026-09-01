"""Reconcile static TileOps inventory with official pytest dispatch observations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--static-inventory", type=Path, required=True)
    parser.add_argument("--dispatch-observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    static = json.loads(arguments.static_inventory.read_text(encoding="utf-8"))
    dispatch = json.loads(
        arguments.dispatch_observations.read_text(encoding="utf-8")
    )
    by_class: dict[str, list[dict]] = {}
    for record in dispatch["records"]:
        identifier = record["selected_kernel"]["kernel_class"]
        if not identifier.startswith("tileops.kernels."):
            continue
        by_class.setdefault(identifier, []).append(record)

    rows = []
    representative_test_ids = []
    for kernel in static["kernels"]:
        records = by_class.get(kernel["kernel_class"], ())
        representative = records[0] if records else None
        if representative is not None:
            representative_test_ids.append(representative["test_id"])
        rows.append(
            {
                "kernel_class": kernel["kernel_class"],
                "op_classes": kernel["op_classes"],
                "dispatch_status": "observed" if records else "not_observed",
                "observation_count": len(records),
                "representative": representative,
                "observed_test_ids": [item["test_id"] for item in records],
            }
        )
    payload = {
        "schema_version": "tileops-kernel-dispatch-reconciliation/v1",
        "tileops_revision": static.get("tileops_revision"),
        "static_kernel_class_count": len(rows),
        "observed_kernel_class_count": sum(
            row["dispatch_status"] == "observed" for row in rows
        ),
        "not_observed_kernel_class_count": sum(
            row["dispatch_status"] == "not_observed" for row in rows
        ),
        "representative_test_ids": representative_test_ids,
        "rows": rows,
    }
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in payload.items() if key not in {"rows", "representative_test_ids"}}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

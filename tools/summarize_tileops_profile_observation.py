"""Build a compact, auditable summary of a TileOps profile observation."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path}: JSON root must be an object")
    return value


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--override", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    sources = (arguments.observation, *arguments.override)
    observations: dict[str, dict[str, Any]] = {}
    for path in sources:
        payload = _load(path)
        if payload.get("pytest_exitstatus") != 0:
            raise ValueError(f"{path}: pytest capture did not complete")
        for item in payload.get("profile_observations", ()):
            observations[item["kernel_class"]] = item

    disposition_counts = Counter()
    kernel_status_counts = Counter()
    request_status_counts = Counter()
    diagnostic_counts = Counter()
    records = []
    for kernel_class in sorted(observations):
        item = observations[kernel_class]
        disposition_counts[item.get("disposition")] += 1
        kernel_status_counts[item.get("overall_status") or "not_profiled"] += 1
        requests = []
        for request in item.get("numeric_requests", ()):
            request_status_counts[request["overall_status"]] += 1
            requests.append(
                {
                    "request_id": request["request_id"],
                    "request_scope": request["request_scope"],
                    "status": request["overall_status"],
                    "error_code": request["error_code"],
                    "kernel_body_s": (
                        None
                        if request.get("native") is None
                        else request["native"]["kernel_body_s"]
                    ),
                    "selected_ii_s": [
                        estimate["selected_ii_s"]
                        for estimate in request.get("periodic", ())
                    ],
                }
            )
        codes = []
        for stage in item.get("stages", ()):
            for diagnostic in stage.get("diagnostics", ()):
                code = diagnostic["code"]
                diagnostic_counts[code] += 1
                codes.append(code)
        records.append(
            {
                "kernel_class": kernel_class,
                "test_id": item.get("test_id"),
                "disposition": item.get("disposition"),
                "entry_provider_status": item.get("entry_provider_status"),
                "overall_status": item.get("overall_status"),
                "requests": requests,
                "diagnostic_codes": sorted(set(codes)),
            }
        )

    result = {
        "schema_version": "tileops-thin-dag-numeric-summary/v1",
        "source_evidence": [
            {"file": path.name, "sha256": _digest(path)} for path in sources
        ],
        "counts": {
            "kernel_classes": len(records),
            "dispositions": dict(sorted(disposition_counts.items())),
            "kernel_statuses": dict(sorted(kernel_status_counts.items())),
            "request_statuses": dict(sorted(request_status_counts.items())),
        },
        "diagnostic_incidence": dict(sorted(diagnostic_counts.items())),
        "records": records,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["counts"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

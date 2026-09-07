"""Promote an unchanged spatial-v4 payload to the formal-oracle P3 gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

if __package__:
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from tileops_cupti_validation import file_sha256, stable_json_digest


def promote_spatial_v4(
    *, candidate_path: Path, holdout_report_path: Path
) -> dict[str, Any]:
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    candidate_payload = {
        key: value for key, value in candidate.items() if key != "pack_digest"
    }
    if candidate.get("pack_digest") != stable_json_digest(candidate_payload):
        raise ValueError("spatial-v4 candidate digest drifted")
    if candidate.get("schema_version") != "h200-direct-global-store-model/v4":
        raise ValueError("promotion requires a spatial-v4 candidate")
    if candidate.get("status") != "frozen_for_spatial_v4_holdout":
        raise ValueError("candidate is not frozen for the spatial-v4 holdout")
    validity = candidate.get("validity", {})
    if validity.get("calibration_gate_passed") is not True:
        raise ValueError("candidate calibration gate did not pass")
    if validity.get("product_installation_allowed") is not False:
        raise ValueError("pre-holdout candidate unexpectedly permits installation")

    report = json.loads(holdout_report_path.read_text(encoding="utf-8"))
    report_payload = {
        key: value for key, value in report.items() if key != "report_digest"
    }
    if report.get("report_digest") != stable_json_digest(report_payload):
        raise ValueError("spatial-v4 holdout report digest drifted")
    if report.get("schema_version") != "h200-transfer-spatial-holdout-report/v4":
        raise ValueError("promotion requires the spatial-v4 holdout report")
    if report.get("status") != "pass":
        raise ValueError("spatial-v4 holdout did not pass")
    if report.get("holdout_used_for_fitting") is not False:
        raise ValueError("spatial-v4 holdout was used for fitting")
    if report.get("product_installation_allowed") is not True:
        raise ValueError("holdout report does not authorize formal integration")
    if report.get("model_pack_digest") != candidate["pack_digest"]:
        raise ValueError("holdout report is bound to a different candidate")
    metrics = report.get("overall_metrics", {})
    if (
        metrics.get("over_25_percent_count") != 0
        or float(metrics.get("maximum_absolute_relative_error", 1.0)) > 0.25
    ):
        raise ValueError("spatial-v4 holdout metrics fail the 25-percent gate")

    promoted = {
        key: value
        for key, value in candidate.items()
        if key not in {"pack_digest", "status", "source", "validity"}
    }
    promoted["status"] = "validated_for_formal_oracle_p3"
    promoted["source"] = {
        **candidate["source"],
        "holdout_candidate_pack_digest": candidate["pack_digest"],
        "holdout_candidate_file_sha256": file_sha256(candidate_path),
        "primitive_holdout_report_digest": report["report_digest"],
        "primitive_holdout_report_file_sha256": file_sha256(holdout_report_path),
        "primitive_holdout_inventory_digest": report["inventory_digest"],
        "primitive_holdout_run_identity_digest": report["run_identity_digest"],
        "primitive_holdout_compilation_digest": report["compilation_digest"],
    }
    promoted["validity"] = {
        "bound": candidate["validity"]["bound"],
        "calibration_gate_passed": True,
        "primitive_holdout_gate_passed": True,
        "formal_oracle_installation_allowed": True,
        "product_release_allowed": False,
        "next_gate": "formal_oracle_p3",
    }
    promoted["pack_digest"] = stable_json_digest(promoted)
    return promoted


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--holdout-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    promoted = promote_spatial_v4(
        candidate_path=arguments.candidate,
        holdout_report_path=arguments.holdout_report,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(promoted, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

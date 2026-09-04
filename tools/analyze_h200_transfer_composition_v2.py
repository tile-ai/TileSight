"""Validate and summarize composition-v2 calibration observations."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

if __package__:
    from tools.analyze_h200_transfer_calibration import (
        _validate_digest,
        summarize_raw_pairs,
    )
    from tools.h200_transfer_composition_inventory_v2 import (
        build_composition_v2_inventories,
    )
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from analyze_h200_transfer_calibration import _validate_digest, summarize_raw_pairs
    from h200_transfer_composition_inventory_v2 import (
        build_composition_v2_inventories,
    )
    from tileops_cupti_validation import file_sha256, stable_json_digest


def build_composition_calibration_observations(
    *, manifest: Mapping[str, Any], results_dir: Path
) -> dict[str, Any]:
    expected = build_composition_v2_inventories()["calibration"]
    if manifest != expected:
        raise ValueError("composition calibration manifest differs from builder")
    compilation = json.loads(
        (results_dir / "compilation.json").read_text(encoding="utf-8")
    )
    run_identity = json.loads(
        (results_dir / "run-identity.json").read_text(encoding="utf-8")
    )
    index = json.loads((results_dir / "results-index.json").read_text(encoding="utf-8"))
    _validate_digest(compilation, "compilation_digest", "composition compilation")
    _validate_digest(run_identity, "run_identity_digest", "composition run identity")
    _validate_digest(index, "index_digest", "composition result index")
    if run_identity.get("dataset_role") != "calibration":
        raise ValueError("composition analyzer accepts calibration only")
    if run_identity.get("model_pack_sha256") is not None:
        raise ValueError("composition calibration unexpectedly binds a model pack")
    if run_identity.get("inventory_digest") != manifest["inventory_digest"]:
        raise ValueError("composition calibration inventory drifted")
    if run_identity.get("compilation_digest") != compilation["compilation_digest"]:
        raise ValueError("composition compilation/run identity mismatch")
    if index.get("dataset_role") != "calibration" or index.get("fit_allowed") is not True:
        raise ValueError("composition result index role drifted")
    if index.get("run_identity_digest") != run_identity["run_identity_digest"]:
        raise ValueError("composition index/run identity mismatch")
    if index.get("result_count") != manifest["case_count"]:
        raise ValueError("composition calibration run is incomplete")
    if run_identity.get("case_ids") != [case["case_id"] for case in manifest["cases"]]:
        raise ValueError("composition calibration case order drifted")
    binary = results_dir / "h200-transfer-calibration-control"
    sass = results_dir / "h200-transfer-calibration-control.sass"
    if compilation.get("binary_sha256") != file_sha256(binary):
        raise ValueError("composition calibration binary drifted")
    if compilation.get("sass_sha256") != file_sha256(sass):
        raise ValueError("composition calibration SASS drifted")

    indexed = {item["case_id"]: item["result_digest"] for item in index["results"]}
    artifact_names = {
        "nsys_report": "capture.nsys-rep",
        "metadata": "metadata.json",
        "summary": "kernel-summary.csv",
        "trace": "kernel-trace.csv",
        "gpu_monitor": "gpu-monitor.json",
    }
    rows: list[dict[str, Any]] = []
    observation_ids: set[str] = set()
    for case in manifest["cases"]:
        case_dir = results_dir / case["case_id"].replace(".", "-")
        result = json.loads((case_dir / "result.json").read_text(encoding="utf-8"))
        _validate_digest(result, "result_digest", f"composition result {case['case_id']}")
        if result.get("result_digest") != indexed.get(case["case_id"]):
            raise ValueError(f"composition index drifted: {case['case_id']}")
        if result.get("case_spec_digest") != case["case_spec_digest"]:
            raise ValueError(f"composition case digest drifted: {case['case_id']}")
        if result.get("stimulus") != case["stimulus"]:
            raise ValueError(f"composition stimulus drifted: {case['case_id']}")
        if result.get("dataset_role") != "calibration" or result.get("fit_allowed") is not True:
            raise ValueError(f"composition result role drifted: {case['case_id']}")
        if result.get("run_identity_digest") != run_identity["run_identity_digest"]:
            raise ValueError(f"composition run identity drifted: {case['case_id']}")
        recorded = result.get("artifact_sha256")
        if not isinstance(recorded, dict) or set(recorded) != set(artifact_names):
            raise ValueError(f"composition artifacts drifted: {case['case_id']}")
        for role, filename in artifact_names.items():
            path = case_dir / filename
            if not path.is_file() or recorded[role] != file_sha256(path):
                raise ValueError(f"composition artifact drifted: {case['case_id']}:{role}")
        raw = result.get("raw_observation_tuples")
        if not isinstance(raw, list) or len(raw) != 20:
            raise ValueError(f"composition observations are incomplete: {case['case_id']}")
        for item in raw:
            identity = {
                "stimulus_digest": case["stimulus"]["stimulus_digest"],
                "dataset_role": "calibration",
                "gpu_uuid": result["gpu_uuid"],
                "replication_label": result["replication_label"],
                "repetition": item["repetition"],
                "run_identity_digest": run_identity["run_identity_digest"],
            }
            digest = stable_json_digest(identity)
            if item.get("observation_identity_digest") != digest:
                raise ValueError(f"composition observation identity drifted: {case['case_id']}")
            if digest in observation_ids:
                raise ValueError("composition observation identity is duplicated")
            observation_ids.add(digest)
        summary = summarize_raw_pairs(raw)
        if summary["paired_delta_median_s"] <= 0:
            raise ValueError(f"composition paired body is non-positive: {case['case_id']}")
        stimulus = case["stimulus"]
        residency = int(stimulus["requested_resident_ctas_per_sm"])
        logical_capacity = 132 * residency
        full_waves, tail_slots = divmod(int(stimulus["grid_ctas"]), logical_capacity)
        rows.append(
            {
                "case_id": case["case_id"],
                "purpose": case["purpose"],
                "stimulus": stimulus,
                "launch_logical_bytes": int(stimulus["grid_ctas"])
                * int(stimulus["total_logical_bytes_per_cta"]),
                "derived_context": {
                    "active_warps_per_cta": math.ceil(
                        int(stimulus["participating_threads"]) / 32
                    ),
                    "logical_slots_per_full_wave": logical_capacity,
                    "full_wave_count": full_waves,
                    "tail_active_logical_slots": tail_slots,
                    "tail_active_physical_sms": (
                        math.ceil(tail_slots / residency) if tail_slots else 0
                    ),
                    "wave_count": full_waves + bool(tail_slots),
                },
                "summary": summary,
                "result_digest": result["result_digest"],
            }
        )
    expected_observations = manifest["case_count"] * 20
    if len(observation_ids) != expected_observations:
        raise ValueError("composition observation count is incomplete")
    artifact = {
        "schema_version": "h200-transfer-composition-observations/v2",
        "selection_or_fit_performed": False,
        "retired_holdout_or_new_holdout_read": False,
        "inventory_digest": manifest["inventory_digest"],
        "program_contract_digest": manifest["program_contract"][
            "program_contract_digest"
        ],
        "compilation_digest": compilation["compilation_digest"],
        "run_identity_digest": run_identity["run_identity_digest"],
        "gpu_uuid": run_identity["gpu_uuid"],
        "analyzer_source_sha256": file_sha256(Path(__file__)),
        "case_count": len(rows),
        "observation_count": len(observation_ids),
        "rows": rows,
    }
    artifact["artifact_digest"] = stable_json_digest(artifact)
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    artifact = build_composition_calibration_observations(
        manifest=json.loads(arguments.manifest.read_text(encoding="utf-8")),
        results_dir=arguments.results_dir,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

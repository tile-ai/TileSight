"""Validate the one-shot H200 transfer composition-v2 holdout.

The analyzer is intentionally frozen before holdout collection.  It accepts only
the reviewed composition-v2 inventory and a calibration-only model pack, then
checks every raw artifact before revealing accuracy.  A failed holdout is
retired; its observations are never eligible for fitting.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from tools import fit_h200_transfer_composition_v2 as composition_fit
    from tools.analyze_h200_transfer_calibration import (
        _validate_digest,
        summarize_raw_pairs,
    )
    from tools.h200_transfer_composition_inventory_v2 import (
        build_composition_v2_inventories,
    )
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    import fit_h200_transfer_composition_v2 as composition_fit
    from analyze_h200_transfer_calibration import _validate_digest, summarize_raw_pairs
    from h200_transfer_composition_inventory_v2 import (
        build_composition_v2_inventories,
    )
    from tileops_cupti_validation import file_sha256, stable_json_digest


_OVERLAP_FUNCTIONS = {
    "complete_overlap": composition_fit._overlap_complete,
    "fixed_partial_overlap": composition_fit._overlap_fixed,
    "log_round_partial_overlap": composition_fit._overlap_log_round,
}


def _wave_slot_counts(stimulus: Mapping[str, Any]) -> list[int]:
    target = stimulus["target"]
    capacity = int(target["sm_count"]) * int(
        stimulus["requested_resident_ctas_per_sm"]
    )
    remaining = int(stimulus["grid_ctas"])
    result: list[int] = []
    while remaining:
        active_slots = min(remaining, capacity)
        result.append(active_slots)
        remaining -= active_slots
    return result


def _validate_stimulus_support(
    stimulus: Mapping[str, Any], pack: Mapping[str, Any]
) -> None:
    support = pack["supported_workload"]
    for name in ("direction", "dependency_chain", "address_layout"):
        if stimulus[name] != support[name]:
            raise ValueError(f"composition holdout {name} is outside model support")
    if int(stimulus["semantic_access_bytes"]) not in {
        int(value) for value in support["semantic_access_bytes"]
    }:
        raise ValueError(
            "composition holdout semantic_access_bytes is outside model support"
        )
    for name in (
        "participating_threads",
        "max_accesses_per_thread",
        "block_threads",
        "requested_resident_ctas_per_sm",
    ):
        lower, upper = support[name]
        value = int(stimulus[name])
        if value < int(lower) or value > int(upper):
            raise ValueError(
                f"composition holdout {name} is outside model support"
            )


def predict_composition_holdout_body_s(
    stimulus: Mapping[str, Any], pack: Mapping[str, Any]
) -> dict[str, Any]:
    """Project the frozen composition rule over all finite launch waves."""

    _validate_stimulus_support(stimulus, pack)
    phase_composition = pack["phase_composition"]
    family = phase_composition["family"]
    try:
        overlap_function = _OVERLAP_FUNCTIONS[family]
    except KeyError as error:
        raise ValueError(f"unsupported phase composition family: {family}") from error
    parameters = phase_composition["parameters"]
    acceptance = int(
        pack["finite_acceptance"][
            "largest_demonstrated_cta_acceptance_bytes"
        ]
    )
    physical_bytes_per_cta = (
        math.ceil(int(stimulus["total_logical_bytes_per_cta"]) / 128) * 128
    )
    waves: list[dict[str, Any]] = []
    total_completion_s = 0.0
    for wave_index, active_slots in enumerate(_wave_slot_counts(stimulus)):
        wave_stimulus = dict(stimulus)
        wave_stimulus["grid_ctas"] = active_slots
        row = {"stimulus": wave_stimulus}
        local_s, service_s = composition_fit._parts(row, pack)
        if physical_bytes_per_cta <= acceptance:
            completion_s = local_s
            completion_policy = "local_completion_with_deferred_resource_service"
            overlap_fraction = None
        else:
            overlap_fraction = overlap_function(
                int(stimulus["max_accesses_per_thread"]), parameters
            )
            completion_s = (
                local_s
                + service_s
                - overlap_fraction * min(local_s, service_s)
            )
            completion_policy = "completion_visible_calibrated_overlap"
        active_sms = min(
            int(stimulus["target"]["sm_count"]),
            math.ceil(
                active_slots
                / int(stimulus["requested_resident_ctas_per_sm"])
            ),
        )
        total_completion_s += completion_s
        waves.append(
            {
                "wave_index": wave_index,
                "active_logical_slots": active_slots,
                "active_physical_sms": active_sms,
                "local_completion_s": local_s,
                "resource_service_s": service_s,
                "overlap_fraction": overlap_fraction,
                "completion_policy": completion_policy,
                "wave_completion_s": completion_s,
            }
        )
    return {
        "predicted_body_s": total_completion_s,
        "physical_bytes_per_cta": physical_bytes_per_cta,
        "wave_count": len(waves),
        "phase_composition_family": family,
        "wave_records": waves,
    }


def _metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    errors = [float(row["absolute_relative_error"]) for row in rows]
    signed = [float(row["signed_relative_error"]) for row in rows]
    return {
        "case_count": len(rows),
        "median_absolute_relative_error": statistics.median(errors),
        "mean_absolute_relative_error": statistics.fmean(errors),
        "maximum_absolute_relative_error": max(errors),
        "mean_signed_relative_error": statistics.fmean(signed),
        "over_25_percent_count": sum(error > 0.25 for error in errors),
    }


def _load_and_validate_pack(pack_path: Path) -> dict[str, Any]:
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    payload = {key: value for key, value in pack.items() if key != "pack_digest"}
    if pack.get("pack_digest") != stable_json_digest(payload):
        raise ValueError("composition holdout model pack digest drifted")
    if pack.get("schema_version") != "h200-direct-global-store-model/v2":
        raise ValueError("unsupported composition holdout model pack schema")
    if pack.get("status") != "frozen_for_composition_v2_holdout":
        raise ValueError("model pack is not eligible for composition-v2 holdout")
    validity = pack.get("validity", {})
    if validity.get("calibration_gate_passed") is not True:
        raise ValueError("composition calibration gate did not pass")
    if validity.get("product_installation_allowed") is not False:
        raise ValueError("pre-holdout model pack unexpectedly permits product install")
    source = pack.get("source", {})
    if source.get("retired_holdout_read_for_fit") is not False:
        raise ValueError("composition model pack discloses retired holdout access")
    if source.get("new_holdout_read_for_fit") is not False:
        raise ValueError("composition model pack discloses new holdout access")
    fitter_path = Path(composition_fit.__file__).resolve()
    if source.get("fitter_source_sha256") != file_sha256(fitter_path):
        raise ValueError("composition fitter source drifted from model pack")
    family = pack.get("phase_composition", {}).get("family")
    if family not in _OVERLAP_FUNCTIONS:
        raise ValueError("composition model pack has an unsupported family")
    return pack


def _validate_run(
    *, manifest: Mapping[str, Any], pack_path: Path, results_dir: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    compilation = json.loads(
        (results_dir / "compilation.json").read_text(encoding="utf-8")
    )
    run_identity = json.loads(
        (results_dir / "run-identity.json").read_text(encoding="utf-8")
    )
    index = json.loads((results_dir / "results-index.json").read_text(encoding="utf-8"))
    _validate_digest(compilation, "compilation_digest", "composition holdout compilation")
    _validate_digest(run_identity, "run_identity_digest", "composition holdout run")
    _validate_digest(index, "index_digest", "composition holdout index")
    pack_sha = file_sha256(pack_path)
    if run_identity.get("dataset_role") != "holdout":
        raise ValueError("composition holdout run role drifted")
    if run_identity.get("model_pack_sha256") != pack_sha:
        raise ValueError("composition holdout run is not bound to this model pack")
    if run_identity.get("inventory_digest") != manifest["inventory_digest"]:
        raise ValueError("composition holdout inventory drifted")
    if run_identity.get("compilation_digest") != compilation["compilation_digest"]:
        raise ValueError("composition holdout compilation/run identity mismatch")
    if index.get("dataset_role") != "holdout" or index.get("fit_allowed") is not False:
        raise ValueError("composition holdout index role drifted")
    if index.get("inventory_digest") != manifest["inventory_digest"]:
        raise ValueError("composition holdout index inventory drifted")
    if index.get("run_identity_digest") != run_identity["run_identity_digest"]:
        raise ValueError("composition holdout index/run identity mismatch")
    if index.get("model_pack_sha256") != pack_sha:
        raise ValueError("composition holdout index model pack drifted")
    if index.get("result_count") != manifest["case_count"]:
        raise ValueError("composition holdout run is incomplete")
    if run_identity.get("case_ids") != [case["case_id"] for case in manifest["cases"]]:
        raise ValueError("composition holdout case order drifted")
    binary = results_dir / "h200-transfer-calibration-control"
    sass = results_dir / "h200-transfer-calibration-control.sass"
    if compilation.get("binary_sha256") != file_sha256(binary):
        raise ValueError("composition holdout binary drifted")
    if compilation.get("sass_sha256") != file_sha256(sass):
        raise ValueError("composition holdout SASS drifted")
    return compilation, run_identity, index


def analyze_composition_holdout(
    *, manifest: Mapping[str, Any], pack_path: Path, results_dir: Path
) -> dict[str, Any]:
    expected = build_composition_v2_inventories()["holdout"]
    if manifest != expected:
        raise ValueError("composition holdout manifest differs from frozen builder")
    pack = _load_and_validate_pack(pack_path)
    compilation, run_identity, index = _validate_run(
        manifest=manifest, pack_path=pack_path, results_dir=results_dir
    )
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
        _validate_digest(result, "result_digest", f"composition holdout {case['case_id']}")
        if result.get("result_digest") != indexed.get(case["case_id"]):
            raise ValueError(f"composition holdout index drifted: {case['case_id']}")
        if result.get("case_spec_digest") != case["case_spec_digest"]:
            raise ValueError(f"composition holdout case drifted: {case['case_id']}")
        if result.get("stimulus") != case["stimulus"]:
            raise ValueError(f"composition holdout stimulus drifted: {case['case_id']}")
        if result.get("dataset_role") != "holdout" or result.get("fit_allowed"):
            raise ValueError(f"composition holdout role drifted: {case['case_id']}")
        if result.get("run_identity_digest") != run_identity["run_identity_digest"]:
            raise ValueError(f"composition holdout run drifted: {case['case_id']}")
        recorded = result.get("artifact_sha256")
        if not isinstance(recorded, dict) or set(recorded) != set(artifact_names):
            raise ValueError(f"composition holdout artifacts drifted: {case['case_id']}")
        for role, filename in artifact_names.items():
            path = case_dir / filename
            if not path.is_file() or recorded[role] != file_sha256(path):
                raise ValueError(
                    f"composition holdout artifact drifted: {case['case_id']}:{role}"
                )
        raw = result.get("raw_observation_tuples")
        if not isinstance(raw, list) or len(raw) != 20:
            raise ValueError(
                f"composition holdout observations incomplete: {case['case_id']}"
            )
        for item in raw:
            identity = {
                "stimulus_digest": case["stimulus"]["stimulus_digest"],
                "dataset_role": "holdout",
                "gpu_uuid": result["gpu_uuid"],
                "replication_label": result["replication_label"],
                "repetition": item["repetition"],
                "run_identity_digest": run_identity["run_identity_digest"],
            }
            digest = stable_json_digest(identity)
            if item.get("observation_identity_digest") != digest:
                raise ValueError(
                    f"composition holdout observation drifted: {case['case_id']}"
                )
            if digest in observation_ids:
                raise ValueError("composition holdout observation identity duplicated")
            observation_ids.add(digest)
        summary = summarize_raw_pairs(raw)
        observed = float(summary["paired_delta_median_s"])
        if observed <= 0:
            raise ValueError(
                f"composition holdout body is non-positive: {case['case_id']}"
            )
        projection = predict_composition_holdout_body_s(case["stimulus"], pack)
        predicted = float(projection["predicted_body_s"])
        signed_error = (predicted - observed) / observed
        rows.append(
            {
                "case_id": case["case_id"],
                "purpose": case["purpose"],
                "stimulus": case["stimulus"],
                "observed_body_s": observed,
                "predicted_body_s": predicted,
                "signed_relative_error": signed_error,
                "absolute_relative_error": abs(signed_error),
                "projection": projection,
                "result_digest": result["result_digest"],
            }
        )
    expected_observations = int(manifest["case_count"]) * 20
    if len(observation_ids) != expected_observations:
        raise ValueError("composition holdout observation count is incomplete")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        stimulus = row["stimulus"]
        for label in (
            f"participants={stimulus['participating_threads']}",
            f"width={stimulus['semantic_access_bytes']}",
            f"rounds={stimulus['max_accesses_per_thread']}",
            f"grid={stimulus['grid_ctas']}",
        ):
            groups[label].append(row)
    overall = _metrics(rows)
    group_metrics = {label: _metrics(values) for label, values in sorted(groups.items())}
    passed = overall["over_25_percent_count"] == 0 and all(
        item["maximum_absolute_relative_error"] <= 0.25
        for item in group_metrics.values()
    )
    report = {
        "schema_version": "h200-transfer-composition-holdout-report/v2",
        "status": "pass" if passed else "fail_retire_holdout",
        "holdout_used_for_fitting": False,
        "product_installation_allowed": passed,
        "inventory_digest": manifest["inventory_digest"],
        "model_pack_digest": pack["pack_digest"],
        "model_pack_sha256": file_sha256(pack_path),
        "analyzer_source_sha256": file_sha256(Path(__file__)),
        "fitter_source_sha256": file_sha256(Path(composition_fit.__file__)),
        "compilation_digest": compilation["compilation_digest"],
        "run_identity_digest": run_identity["run_identity_digest"],
        "gpu_uuid": run_identity["gpu_uuid"],
        "case_count": len(rows),
        "observation_count": len(observation_ids),
        "overall_metrics": overall,
        "group_metrics": group_metrics,
        "rows": rows,
    }
    report["report_digest"] = stable_json_digest(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-pack", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    report = analyze_composition_holdout(
        manifest=json.loads(arguments.manifest.read_text(encoding="utf-8")),
        pack_path=arguments.model_pack,
        results_dir=arguments.results_dir,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

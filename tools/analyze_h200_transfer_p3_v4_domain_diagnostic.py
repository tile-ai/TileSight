"""Project v4 outside its declared domain for diagnosis only.

This analyzer is intentionally not a product gate.  It consumes the frozen
formal P3 report, reuses the unchanged spatial-v4 numeric formula for every
row, and reports whether an independently measured confirmation set is worth
running.  It never expands the calibration validity declared by the pack.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from tools.analyze_h200_transfer_formal_p3_v4 import (
        _admission_models,
        _admission_s,
    )
    from tools.fit_h200_transfer_spatial_v4 import predict_spatial_v4_body_s
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from analyze_h200_transfer_formal_p3_v4 import _admission_models, _admission_s
    from fit_h200_transfer_spatial_v4 import predict_spatial_v4_body_s
    from tileops_cupti_validation import file_sha256, stable_json_digest


_FORMAL_REPORT_DIGEST = (
    "2cebd958ad73e13ce160ae938bb4eb10db64f183dfd92d665d94ce40c3218973"
)
_MODEL_PACK_DIGEST = "f927bf257927a530a899ebdff8f45a166743c4a061ba9d850d67af14de01b029"
_ADMISSION_ANALYSIS_DIGEST = (
    "10940ed51b68f86a51aa235f31960d8afa222a7df4b20e1146bf0ede5412bae8"
)


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _stable_path(path: Path) -> str:
    resolved = path.resolve()
    repository = Path(__file__).resolve().parents[1]
    try:
        return resolved.relative_to(repository).as_posix()
    except ValueError:
        return resolved.as_posix()


def _validate_digest(
    value: Mapping[str, Any], field: str, expected: str, label: str
) -> None:
    payload = {key: item for key, item in value.items() if key != field}
    actual = stable_json_digest(payload)
    if value.get(field) != actual or actual != expected:
        raise ValueError(f"{label} digest drifted")


def _metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    absolute = [abs(float(row["product_signed_relative_error"])) for row in rows]
    signed = [float(row["product_signed_relative_error"]) for row in rows]
    return {
        "case_count": len(rows),
        "median_absolute_relative_error": statistics.median(absolute),
        "mean_absolute_relative_error": statistics.fmean(absolute),
        "maximum_absolute_relative_error": max(absolute),
        "median_signed_relative_error": statistics.median(signed),
        "over_25_percent_count": sum(value > 0.25 for value in absolute),
        "all_within_25_percent": all(value <= 0.25 for value in absolute),
    }


def _group_metrics(rows: Sequence[Mapping[str, Any]], key) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(key(row))].append(row)
    return {name: _metrics(selected) for name, selected in sorted(groups.items())}


def analyze(
    *,
    formal_report_path: Path,
    model_pack_path: Path,
    admission_analysis_path: Path,
) -> dict[str, Any]:
    formal = _read(formal_report_path)
    pack = _read(model_pack_path)
    admission = _read(admission_analysis_path)
    formal_analyzer_path = Path(__file__).with_name(
        "analyze_h200_transfer_formal_p3_v4.py"
    )
    admission_feature_path = Path(__file__).with_name("analyze_h200_admission_v2.py")
    _validate_digest(formal, "report_digest", _FORMAL_REPORT_DIGEST, "formal P3")
    _validate_digest(pack, "pack_digest", _MODEL_PACK_DIGEST, "direct-store v4")
    _validate_digest(
        admission,
        "analysis_digest",
        _ADMISSION_ANALYSIS_DIGEST,
        "admission v2",
    )
    if formal.get("status") != "partial_calibration_coverage":
        raise ValueError("formal P3 status drifted")
    if formal.get("case_count") != 204 or formal.get("observation_count") != 4080:
        raise ValueError("formal P3 inventory is incomplete")
    if formal.get("model_pack_digest") != pack["pack_digest"]:
        raise ValueError("formal P3 report is bound to another model pack")
    if formal.get("admission_analysis_digest") != admission["analysis_digest"]:
        raise ValueError("formal P3 report is bound to another admission model")
    formal_analyzer_sha = file_sha256(formal_analyzer_path)
    if formal.get("analyzer_source_sha256") != formal_analyzer_sha:
        raise ValueError("formal P3 analyzer source differs from frozen evidence")

    target = formal["rows"][0]["stimulus"]["target"]
    admission_models = _admission_models(admission, target)
    projected = []
    supported_projection_mismatches = []
    for source_row in formal["rows"]:
        stimulus = source_row["stimulus"]
        body = float(predict_spatial_v4_body_s(stimulus, pack)["predicted_body_s"])
        admission_s = _admission_s(stimulus, admission_models)
        observed_kernel_s = float(source_row["cupti_store_median_s"])
        predicted_kernel_s = admission_s + body
        row = {
            "case_id": source_row["case_id"],
            "stimulus": stimulus,
            "formal_status": source_row["formal_status"],
            "calibration_domain_issues": source_row["calibration_domain_issues"],
            "cupti_store_median_s": observed_kernel_s,
            "diagnostic_body_s": body,
            "admission_v2_s": admission_s,
            "diagnostic_kernel_s": predicted_kernel_s,
            "product_signed_relative_error": (predicted_kernel_s - observed_kernel_s)
            / observed_kernel_s,
        }
        projected.append(row)
        if source_row["formal_status"] == "complete":
            formal_body = float(source_row["formal_tilesight_body_s"])
            if abs(formal_body - body) > 1e-18:
                supported_projection_mismatches.append(source_row["case_id"])
    if supported_projection_mismatches:
        raise ValueError(
            "diagnostic formula differs from the formal TileSight route for "
            f"supported rows: {supported_projection_mismatches[:5]}"
        )

    outside = [row for row in projected if row["formal_status"] != "complete"]
    if len(outside) != 60:
        raise ValueError("expected exactly 60 domain-outside P3 rows")
    by_reason: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in outside:
        for reason in row["calibration_domain_issues"]:
            by_reason[reason].append(row)

    report = {
        "schema_version": "h200-transfer-p3-v4-domain-diagnostic/v1",
        "status": "diagnostic_only",
        "scope": (
            "unchanged spatial-v4 formula projected outside its declared "
            "calibration validity"
        ),
        "policy": {
            "calibration_domain_bypassed": True,
            "official_tilesight_entry_called_for_outside_rows": False,
            "p3_used_for_fit": False,
            "used_for_acceptance": False,
            "product_release_allowed": False,
            "permitted_use": "select a fresh confirmation domain only",
        },
        "inputs": {
            "formal_report": {
                "path": _stable_path(formal_report_path),
                "file_sha256": file_sha256(formal_report_path),
                "report_digest": formal["report_digest"],
            },
            "model_pack": {
                "path": _stable_path(model_pack_path),
                "file_sha256": file_sha256(model_pack_path),
                "pack_digest": pack["pack_digest"],
            },
            "admission_analysis": {
                "path": _stable_path(admission_analysis_path),
                "file_sha256": file_sha256(admission_analysis_path),
                "analysis_digest": admission["analysis_digest"],
            },
            "numeric_formula_source": {
                "path": "tools/fit_h200_transfer_spatial_v4.py",
                "file_sha256": file_sha256(
                    Path(__file__).with_name("fit_h200_transfer_spatial_v4.py")
                ),
                "entry": "predict_spatial_v4_body_s",
            },
            "formal_p3_analyzer_dependency": {
                "path": "tools/analyze_h200_transfer_formal_p3_v4.py",
                "file_sha256": formal_analyzer_sha,
                "entries": ["_admission_models", "_admission_s"],
                "matches_frozen_p3_analyzer_sha256": True,
            },
            "admission_capacity_feature_dependency": {
                "path": "tools/analyze_h200_admission_v2.py",
                "file_sha256": file_sha256(admission_feature_path),
                "entry": "_capacity_features",
            },
        },
        "metrics": {
            "outside_declared_domain": _metrics(outside),
            "outside_by_physical_domain": _group_metrics(
                outside,
                lambda row: (
                    f"r{row['stimulus']['requested_resident_ctas_per_sm']}."
                    f"t{row['stimulus']['block_threads']}"
                ),
            ),
            "outside_by_payload_bytes_per_cta": _group_metrics(
                outside,
                lambda row: row["stimulus"]["total_logical_bytes_per_cta"],
            ),
            "outside_by_domain_issue": {
                reason: _metrics(selected)
                for reason, selected in sorted(by_reason.items())
            },
            "all_204_diagnostic_projection": _metrics(projected),
        },
        "analyzer_source_sha256": file_sha256(Path(__file__)),
        "outside_rows": outside,
    }
    report["report_digest"] = stable_json_digest(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal-report", type=Path, required=True)
    parser.add_argument("--model-pack", type=Path, required=True)
    parser.add_argument("--admission-analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    report = analyze(
        formal_report_path=arguments.formal_report,
        model_pack_path=arguments.model_pack,
        admission_analysis_path=arguments.admission_analysis,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

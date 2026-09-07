from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.promote_h200_transfer_spatial_v4 import promote_spatial_v4
from tools.tileops_cupti_validation import stable_json_digest


def _paths() -> tuple[Path, Path]:
    root = Path(__file__).resolve().parents[1]
    return (
        root
        / "docs/manifests/h200-direct-global-store-spatial-v4-holdout-candidate.json",
        root / "docs/validation/h200-transfer-spatial-v4-holdout-pass.json",
    )


def test_spatial_v4_promotion_changes_only_qualification_metadata() -> None:
    candidate_path, report_path = _paths()
    candidate = json.loads(candidate_path.read_text())
    promoted = promote_spatial_v4(
        candidate_path=candidate_path, holdout_report_path=report_path
    )
    excluded = {"pack_digest", "status", "source", "validity"}
    assert {key: value for key, value in promoted.items() if key not in excluded} == {
        key: value for key, value in candidate.items() if key not in excluded
    }
    assert promoted["status"] == "validated_for_formal_oracle_p3"
    assert promoted["validity"] == {
        "bound": "achievable",
        "calibration_gate_passed": True,
        "primitive_holdout_gate_passed": True,
        "formal_oracle_installation_allowed": True,
        "product_release_allowed": False,
        "next_gate": "formal_oracle_p3",
    }
    assert promoted["source"]["holdout_candidate_pack_digest"] == candidate[
        "pack_digest"
    ]
    assert promoted["pack_digest"] == stable_json_digest(
        {key: value for key, value in promoted.items() if key != "pack_digest"}
    )


def test_spatial_v4_promotion_rejects_failed_metrics(tmp_path: Path) -> None:
    candidate_path, report_path = _paths()
    report = copy.deepcopy(json.loads(report_path.read_text()))
    report["overall_metrics"]["over_25_percent_count"] = 1
    report["report_digest"] = stable_json_digest(
        {key: value for key, value in report.items() if key != "report_digest"}
    )
    changed = tmp_path / "failed.json"
    changed.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="25-percent gate"):
        promote_spatial_v4(
            candidate_path=candidate_path, holdout_report_path=changed
        )

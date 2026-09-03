from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.analyze_tileops_formal_residuals import analyze, render_csv, render_markdown
from tools.tileops_cupti_validation import stable_json_digest


def _inputs() -> tuple[Path, dict, Path, dict]:
    root = Path(__file__).resolve().parents[1]
    formal_path = Path(
        "docs/manifests/tileops-model-cupti-formal-analysis-v2-20260904.json"
    )
    wave_path = Path("docs/manifests/h200-device-wave-boundary-calibration-v1.json")
    return (
        formal_path,
        json.loads((root / formal_path).read_text(encoding="utf-8")),
        wave_path,
        json.loads((root / wave_path).read_text(encoding="utf-8")),
    )


def test_recorded_formal_residual_audit_is_complete_and_diagnostic_only() -> None:
    formal_path, formal, wave_path, wave = _inputs()

    artifact = analyze(
        formal_analysis=formal,
        wave_calibration=wave,
        formal_analysis_path=formal_path,
        wave_calibration_path=wave_path,
    )

    assert artifact["contract"]["modifies_model"] is False
    assert artifact["contract"]["raw_skeleton_is_not_a_deployable_boundary"] is True
    assert artifact["formal_acceptance_eligible"] is False
    assert artifact["counts"] == {
        "case_count": 134,
        "original_within_25_percent": 5,
        "original_over_25_percent": 129,
        "raw_skeleton_surface_supported": 102,
        "raw_skeleton_surface_domain_gap": 32,
        "counterfactual_within_25_percent": 65,
        "counterfactual_over_25_percent": 37,
    }
    assert len(artifact["cases"]) == 134
    assert sum(artifact["next_evidence_groups"].values()) == 134
    assert "counterfactual_model_us" in render_csv(artifact)
    assert "原始误差超过 25% 的逐项记录" in render_markdown(artifact)

    bitwise_not = next(
        case
        for case in artifact["cases"]
        if case["kernel_class"] == "tileops.kernels.elementwise.BitwiseNotFwdKernel"
    )
    assert bitwise_not["launched_physical_ctas"] == 4096
    assert bitwise_not["logical_work_units"] == 4096
    assert bitwise_not["active_work_units_per_wave"] == 1056
    assert bitwise_not["active_physical_ctas_per_wave"] == 1056
    assert bitwise_not["active_physical_ctas_per_wave_source"].startswith("derived_")

    div = next(
        case
        for case in artifact["cases"]
        if case["kernel_class"] == "tileops.kernels.elementwise.DivFwdKernel"
    )
    assert div["resident_ctas_per_sm"] == 6
    assert div["counterfactual_model_s"] is None
    assert div["next_evidence_code"] == "RAW_SKELETON_RESIDENCY_DOMAIN_GAP"

    overshot_underprediction = next(
        case
        for case in artifact["cases"]
        if case["kernel_class"] == "tileops.kernels.elementwise.AlibiFwdKernel"
    )
    assert overshot_underprediction["original_signed_relative_error"] < 0
    assert overshot_underprediction["counterfactual_signed_relative_error"] > 0.25
    assert (
        overshot_underprediction["next_evidence_code"]
        == "RAW_SKELETON_UPLIFT_OVERSHOOT_REQUIRES_DECOMPOSITION"
    )


def test_formal_residual_audit_rejects_digest_drift() -> None:
    formal_path, formal, wave_path, wave = _inputs()
    changed = copy.deepcopy(formal)
    changed["counts"]["within_25_percent"] += 1

    with pytest.raises(ValueError, match="formal analysis digest drifted"):
        analyze(
            formal_analysis=changed,
            wave_calibration=wave,
            formal_analysis_path=formal_path,
            wave_calibration_path=wave_path,
        )


def test_formal_residual_audit_rejects_target_mismatch() -> None:
    formal_path, formal, wave_path, wave = _inputs()
    changed = copy.deepcopy(wave)
    changed["target"]["sm_clock_mhz"] = 1499
    changed["analysis_digest"] = stable_json_digest(
        {key: value for key, value in changed.items() if key != "analysis_digest"}
    )

    with pytest.raises(ValueError, match="formal/calibration target mismatch"):
        analyze(
            formal_analysis=formal,
            wave_calibration=changed,
            formal_analysis_path=formal_path,
            wave_calibration_path=wave_path,
        )


def test_formal_residual_audit_rejects_deployable_boundary_claim() -> None:
    formal_path, formal, wave_path, wave = _inputs()
    changed = copy.deepcopy(wave)
    changed["interpretation"]["deployable_as_device_boundary"] = True
    changed["analysis_digest"] = stable_json_digest(
        {key: value for key, value in changed.items() if key != "analysis_digest"}
    )

    with pytest.raises(ValueError, match="raw skeleton interpretation contract"):
        analyze(
            formal_analysis=formal,
            wave_calibration=changed,
            formal_analysis_path=formal_path,
            wave_calibration_path=wave_path,
        )


def test_committed_residual_artifacts_recompute_exactly() -> None:
    root = Path(__file__).resolve().parents[1]
    formal_path, formal, wave_path, wave = _inputs()
    artifact = analyze(
        formal_analysis=formal,
        wave_calibration=wave,
        formal_analysis_path=formal_path,
        wave_calibration_path=wave_path,
    )
    expected_json = json.loads(
        (root / "docs/manifests/tileops-formal-residual-audit-v1-20260904.json").read_text(
            encoding="utf-8"
        )
    )
    expected_csv = (
        root / "docs/manifests/tileops-formal-residual-audit-v1-20260904.csv"
    ).read_bytes().decode("utf-8")
    expected_markdown = (
        root / "docs/validation/tileops-formal-residual-audit-v1-20260904-cn.md"
    ).read_text(encoding="utf-8")

    assert artifact == expected_json
    assert render_csv(artifact) == expected_csv
    assert "\r\r\n" not in expected_csv
    assert len(expected_csv.splitlines()) == 135
    assert render_markdown(artifact) == expected_markdown

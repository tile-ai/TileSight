from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.analyze_h200_transfer_spatial_holdout_v4 import (
    _load_and_validate_pack,
)
from tools.fit_h200_transfer_spatial_v4 import predict_spatial_v4_body_s
from tools.h200_transfer_spatial_inventory_v4 import (
    FILENAMES,
    build_spatial_v4_inventories,
    validate_spatial_v4_inventories,
)
from tools.tileops_cupti_validation import stable_json_digest


def _baseline_pack() -> dict[str, object]:
    root = Path(__file__).resolve().parents[1]
    return json.loads(
        (
            root
            / "docs"
            / "manifests"
            / "h200-direct-global-store-holdout-candidate.json"
        ).read_text()
    )


def test_spatial_v4_inventory_is_fresh_and_covers_tail_boundaries() -> None:
    inventories = build_spatial_v4_inventories()
    validate_spatial_v4_inventories(inventories)
    assert set(inventories) == {"holdout"}
    manifest = inventories["holdout"]
    assert manifest["case_count"] == 54
    stimuli = [case["stimulus"] for case in manifest["cases"]]
    assert {item["participating_threads"] for item in stimuli} == {96, 192, 384}
    assert {item["max_accesses_per_thread"] for item in stimuli} == {20, 40}
    assert {item["grid_ctas"] for item in stimuli} == {131, 263, 397}
    assert all(case["fit_allowed"] is False for case in manifest["cases"])


def test_recorded_spatial_v4_inventory_matches_builder() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = build_spatial_v4_inventories()["holdout"]
    recorded = json.loads((root / "docs/manifests" / FILENAMES["holdout"]).read_text())
    assert recorded == manifest


def test_spatial_v4_overflow_joins_continuous_device_service() -> None:
    pack = _baseline_pack()
    stimulus = copy.deepcopy(
        build_spatial_v4_inventories()["holdout"]["cases"][-1]["stimulus"]
    )
    assert stimulus["grid_ctas"] == 397
    projection = predict_spatial_v4_body_s(stimulus, pack)
    assert projection["execution_wave_capacity"] == 264
    assert projection["execution_wave_count"] == 2
    assert projection["initial_resident_service_cohort_count"] == 2
    assert [
        item["active_ctas"]
        for item in projection["initial_resident_service_cohorts"]
    ] == [132, 132]
    assert projection["overflow_ctas"] == 133
    expected_overflow = (
        projection["physical_bytes_per_cta"]
        * 133
        / pack["resource_service"]["device_bandwidth_bytes_per_s"]
    )
    assert projection["overflow_resource_service_s"] == pytest.approx(
        expected_overflow
    )
    assert projection["resource_service_total_s"] == pytest.approx(
        projection["initial_resident_service_sum_s"] + expected_overflow
    )
    assert projection["predicted_body_s"] == pytest.approx(
        max(
            projection["local_completion_wave_sum_s"],
            projection["resource_service_total_s"],
        )
    )


def test_spatial_v4_does_not_create_an_isolated_one_cta_tail() -> None:
    pack = _baseline_pack()
    stimulus = copy.deepcopy(
        build_spatial_v4_inventories()["holdout"]["cases"][0]["stimulus"]
    )
    stimulus["grid_ctas"] = 265
    projection = predict_spatial_v4_body_s(stimulus, pack)
    assert projection["initial_resident_service_cohort_count"] == 2
    assert projection["overflow_ctas"] == 1
    assert projection["overflow_resource_service_s"] == pytest.approx(
        projection["physical_bytes_per_cta"]
        / pack["resource_service"]["device_bandwidth_bytes_per_s"]
    )


def test_recorded_spatial_v4_pack_is_frozen_but_not_installable() -> None:
    root = Path(__file__).resolve().parents[1]
    pack = _load_and_validate_pack(
        root
        / "docs"
        / "manifests"
        / "h200-direct-global-store-spatial-v4-holdout-candidate.json"
    )
    assert pack["status"] == "frozen_for_spatial_v4_holdout"
    assert pack["validity"]["calibration_gate_passed"] is True
    assert pack["validity"]["product_installation_allowed"] is False
    assert pack["phase_composition"]["parameters"] == {}


def test_spatial_v4_pack_validation_rejects_recomputed_tampering(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1]
    pack = json.loads(
        (
            root
            / "docs"
            / "manifests"
            / "h200-direct-global-store-spatial-v4-holdout-candidate.json"
        ).read_text()
    )
    pack["phase_composition"]["parameters"] = {"forbidden": 1}
    pack["pack_digest"] = stable_json_digest(
        {key: value for key, value in pack.items() if key != "pack_digest"}
    )
    path = tmp_path / "tampered-pack.json"
    path.write_text(json.dumps(pack), encoding="utf-8")
    with pytest.raises(ValueError, match="phase composition drifted"):
        _load_and_validate_pack(path)

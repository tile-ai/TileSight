from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.analyze_h200_transfer_composition_holdout_v2 import (
    _load_and_validate_pack,
    predict_composition_holdout_body_s,
)
from tools.analyze_h200_transfer_spatial_holdout_v3 import (
    _load_and_validate_pack as load_spatial_v3_pack,
)
from tools.fit_h200_transfer_composition_v2 import _candidate_families, _parts
from tools.fit_h200_transfer_spatial_v3 import predict_spatial_v3_body_s
from tools.h200_transfer_composition_inventory_v2 import (
    FILENAMES,
    build_composition_v2_inventories,
    validate_composition_v2_inventories,
)
from tools.tileops_cupti_validation import stable_json_digest


@pytest.fixture(scope="module")
def inventories() -> dict[str, dict[str, object]]:
    return build_composition_v2_inventories()


def test_composition_v2_freezes_disjoint_calibration_and_holdout(
    inventories: dict[str, dict[str, object]],
) -> None:
    validate_composition_v2_inventories(inventories)
    assert inventories["calibration"]["case_count"] == 144
    assert inventories["holdout"]["case_count"] == 54
    calibration = {
        case["stimulus"]["stimulus_digest"]
        for case in inventories["calibration"]["cases"]
    }
    holdout = {
        case["stimulus"]["stimulus_digest"]
        for case in inventories["holdout"]["cases"]
    }
    assert calibration.isdisjoint(holdout)


def test_composition_v2_covers_medium_rounds_and_active_sm_counts(
    inventories: dict[str, dict[str, object]],
) -> None:
    calibration = [case["stimulus"] for case in inventories["calibration"]["cases"]]
    assert {item["max_accesses_per_thread"] for item in calibration} == {
        12,
        16,
        24,
        64,
    }
    assert {item["grid_ctas"] for item in calibration} == {88, 176, 264}
    assert {item["semantic_access_bytes"] for item in calibration} == {4, 8, 16}
    holdout = [case["stimulus"] for case in inventories["holdout"]["cases"]]
    assert {item["participating_threads"] for item in holdout} == {80, 160, 320}
    assert {item["max_accesses_per_thread"] for item in holdout} == {16, 48}
    assert {item["grid_ctas"] for item in holdout} == {132, 220, 265}


def test_recorded_composition_v2_manifests_match_builder(
    inventories: dict[str, dict[str, object]],
) -> None:
    root = Path(__file__).resolve().parents[1]
    for role, filename in FILENAMES.items():
        recorded = json.loads((root / "docs/manifests" / filename).read_text())
        assert recorded == inventories[role]


def test_composition_v2_rejects_manifest_tampering(
    inventories: dict[str, dict[str, object]],
) -> None:
    changed = copy.deepcopy(inventories)
    changed["calibration"]["cases"][0]["stimulus"][
        "max_accesses_per_thread"
    ] = 17
    manifest = changed["calibration"]
    manifest["inventory_digest"] = stable_json_digest(
        {key: value for key, value in manifest.items() if key != "inventory_digest"}
    )
    with pytest.raises(ValueError, match="case digest drifted"):
        validate_composition_v2_inventories(changed)


def test_composition_v2_preregisters_distinct_overlap_families() -> None:
    root = Path(__file__).resolve().parents[1]
    baseline = json.loads(
        (
            root
            / "docs/manifests/h200-direct-global-store-holdout-candidate.json"
        ).read_text()
    )
    manifest = build_composition_v2_inventories()["calibration"]
    rows = []
    for case in manifest["cases"][:12]:
        row = {
            "case_id": case["case_id"],
            "purpose": case["purpose"],
            "stimulus": case["stimulus"],
            "summary": {},
        }
        local_s, service_s = _parts(row, baseline)
        row["summary"]["paired_delta_median_s"] = (
            local_s + service_s - 0.65 * min(local_s, service_s)
        )
        rows.append(row)
    candidates = _candidate_families(rows, baseline)
    assert [item["family"] for item in candidates] == [
        "complete_overlap",
        "fixed_partial_overlap",
        "log_round_partial_overlap",
    ]
    fixed = candidates[1]
    assert fixed["parameters"]["fraction"] == pytest.approx(0.65)
    assert fixed["metrics"]["maximum_absolute_relative_error"] < 1e-12


def _synthetic_composition_pack() -> dict[str, object]:
    root = Path(__file__).resolve().parents[1]
    baseline = json.loads(
        (
            root
            / "docs/manifests/h200-direct-global-store-holdout-candidate.json"
        ).read_text()
    )
    return {
        **baseline,
        "schema_version": "h200-direct-global-store-model/v2",
        "status": "frozen_for_composition_v2_holdout",
        "phase_composition": {
            "family": "fixed_partial_overlap",
            "formula": "synthetic-test-only",
            "parameters": {"fraction": 0.5},
        },
    }


def test_composition_holdout_projection_sums_full_and_tail_waves(
    inventories: dict[str, dict[str, object]],
) -> None:
    pack = _synthetic_composition_pack()
    stimulus = copy.deepcopy(inventories["holdout"]["cases"][-1]["stimulus"])
    projection = predict_composition_holdout_body_s(stimulus, pack)
    assert projection["wave_count"] == 2
    assert [item["active_logical_slots"] for item in projection["wave_records"]] == [
        264,
        1,
    ]
    assert projection["predicted_body_s"] == pytest.approx(
        sum(item["wave_completion_s"] for item in projection["wave_records"])
    )
    for wave in projection["wave_records"]:
        expected = (
            wave["local_completion_s"]
            + wave["resource_service_s"]
            - 0.5 * min(wave["local_completion_s"], wave["resource_service_s"])
        )
        assert wave["wave_completion_s"] == pytest.approx(expected)


def test_composition_holdout_projection_keeps_small_service_deferred(
    inventories: dict[str, dict[str, object]],
) -> None:
    pack = _synthetic_composition_pack()
    stimulus = copy.deepcopy(inventories["holdout"]["cases"][0]["stimulus"])
    stimulus["total_logical_bytes_per_cta"] = 2048
    projection = predict_composition_holdout_body_s(stimulus, pack)
    for wave in projection["wave_records"]:
        assert wave["completion_policy"] == (
            "local_completion_with_deferred_resource_service"
        )
        assert wave["wave_completion_s"] == pytest.approx(
            wave["local_completion_s"]
        )


def test_composition_holdout_pack_validation_rejects_digest_tampering(
    tmp_path: Path,
) -> None:
    pack = _synthetic_composition_pack()
    pack["validity"] = {
        "calibration_gate_passed": True,
        "product_installation_allowed": False,
    }
    pack["source"] = {
        "retired_holdout_read_for_fit": False,
        "new_holdout_read_for_fit": False,
        "fitter_source_sha256": "not-the-live-fitter",
    }
    pack["pack_digest"] = stable_json_digest(
        {key: value for key, value in pack.items() if key != "pack_digest"}
    )
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack), encoding="utf-8")
    with pytest.raises(ValueError, match="fitter source drifted"):
        _load_and_validate_pack(path)


def test_spatial_v3_separates_execution_waves_from_service_rounds(
    inventories: dict[str, dict[str, object]],
) -> None:
    pack = _synthetic_composition_pack()
    stimulus = copy.deepcopy(inventories["holdout"]["cases"][-1]["stimulus"])
    projection = predict_spatial_v3_body_s(stimulus, pack)
    assert projection["execution_wave_capacity"] == 264
    assert projection["execution_wave_count"] == 2
    assert projection["service_assignment_round_count"] == 3
    assert [
        item["active_ctas"] for item in projection["service_assignment_rounds"]
    ] == [132, 132, 1]
    assert projection["predicted_body_s"] == pytest.approx(
        max(
            projection["local_completion_wave_sum_s"],
            projection["resource_service_round_sum_s"],
        )
    )


def test_spatial_v3_grid_176_is_not_packed_onto_88_sms(
    inventories: dict[str, dict[str, object]],
) -> None:
    pack = _synthetic_composition_pack()
    stimulus = copy.deepcopy(inventories["calibration"]["cases"][0]["stimulus"])
    stimulus["grid_ctas"] = 176
    projection = predict_spatial_v3_body_s(stimulus, pack)
    assert projection["execution_wave_count"] == 1
    assert [
        item["active_physical_sms"]
        for item in projection["service_assignment_rounds"]
    ] == [132, 44]


def test_recorded_spatial_v3_pack_is_frozen_for_one_shot_holdout() -> None:
    root = Path(__file__).resolve().parents[1]
    pack = load_spatial_v3_pack(
        root
        / "docs"
        / "manifests"
        / "h200-direct-global-store-spatial-v3-holdout-candidate.json"
    )
    assert pack["status"] == "frozen_for_spatial_v3_holdout"
    assert pack["validity"]["calibration_gate_passed"] is True
    assert pack["validity"]["product_installation_allowed"] is False
    assert pack["phase_composition"]["parameters"] == {}


def test_spatial_v3_pack_validation_rejects_recomputed_tampering(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1]
    pack = json.loads(
        (
            root
            / "docs"
            / "manifests"
            / "h200-direct-global-store-spatial-v3-holdout-candidate.json"
        ).read_text()
    )
    pack["phase_composition"]["parameters"] = {"forbidden": 1}
    pack["pack_digest"] = stable_json_digest(
        {key: value for key, value in pack.items() if key != "pack_digest"}
    )
    path = tmp_path / "tampered-pack.json"
    path.write_text(json.dumps(pack), encoding="utf-8")
    with pytest.raises(ValueError, match="phase composition drifted"):
        load_spatial_v3_pack(path)

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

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

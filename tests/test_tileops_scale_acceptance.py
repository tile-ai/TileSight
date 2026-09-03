from __future__ import annotations

from copy import deepcopy

import pytest

from tools.tileops_cupti_validation import stable_json_digest
from tools.tileops_scale_acceptance import (
    GRID_TIERS,
    WORK_TIERS,
    WORKLOADS,
    build_frozen_inventory,
    probe_recipes,
    validate_frozen_inventory,
)


def _probes() -> list[dict[str, object]]:
    result = []
    for index, recipe in enumerate(probe_recipes()):
        result.append(
            {
                "declared_workload": recipe["declared_workload"],
                "work_tier": recipe["work_tier"],
                "sm_count": 132,
                "resident_ctas_per_sm": 1 + index % 4,
                "evidence_digest": stable_json_digest(recipe),
            }
        )
    return result


def test_scale_inventory_is_complete_deterministic_and_cross_product() -> None:
    inventory = build_frozen_inventory(
        probe_evidence=_probes(), source_provenance={"fixture_sha256": "a" * 64}
    )

    assert len(inventory["cases"]) == len(WORKLOADS) * len(WORK_TIERS) * len(GRID_TIERS)
    assert inventory == build_frozen_inventory(
        probe_evidence=_probes(), source_provenance={"fixture_sha256": "a" * 64}
    )
    for case in inventory["cases"]:
        capacity = case["sm_count"] * case["resident_ctas_per_sm"]
        if case["grid_tier"] == "exact_one_wave":
            assert case["grid_count"] == capacity
        if case["grid_tier"] == "multi_wave":
            assert case["grid_count"] > 2 * capacity


def test_scale_inventory_rejects_missing_probe_and_tampered_case() -> None:
    with pytest.raises(ValueError, match="probe coverage mismatch"):
        build_frozen_inventory(
            probe_evidence=_probes()[:-1], source_provenance={"fixture_sha256": "a" * 64}
        )

    inventory = build_frozen_inventory(
        probe_evidence=_probes(), source_provenance={"fixture_sha256": "a" * 64}
    )
    tampered = deepcopy(inventory)
    tampered["cases"][0]["grid_count"] += 1
    with pytest.raises(ValueError, match="case spec digest drifted"):
        validate_frozen_inventory(tampered)

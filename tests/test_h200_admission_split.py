from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.h200_admission_split import (
    OBSERVED_RESIDENCY_THREAD_PAIRS,
    build_admission_split,
    validate_admission_split,
)


def test_admission_split_covers_observed_pairs_and_paired_bodies() -> None:
    manifest = build_admission_split()
    validate_admission_split(manifest)

    assert manifest["case_count"] == len(manifest["cases"]) == 470
    observed = {
        (
            item["parameters"]["requested_resident_ctas_per_sm"],
            item["parameters"]["threads_per_cta"],
        )
        for item in manifest["cases"]
    }
    assert observed == set(OBSERVED_RESIDENCY_THREAD_PAIRS)
    assert {item["split"] for item in manifest["cases"]} == {"train", "holdout"}
    assert all(
        {item["parameters"]["body"] for item in manifest["cases"] if item["pair_id"] == pair}
        == {"zero_semantic_work", "observable_store"}
        for pair in {item["pair_id"] for item in manifest["cases"]}
    )


def test_admission_split_rejects_incomplete_pair() -> None:
    manifest = build_admission_split()
    changed = copy.deepcopy(manifest)
    changed["cases"].pop()

    with pytest.raises(ValueError, match="digest drifted"):
        validate_admission_split(changed)


def test_recorded_admission_split_matches_builder() -> None:
    root = Path(__file__).resolve().parents[1]
    recorded = json.loads(
        (root / "docs/manifests/h200-admission-calibration-split-v1.json").read_text(
            encoding="utf-8"
        )
    )

    assert recorded == build_admission_split()
    assert any(
        case["split"] == "train"
        and case["parameters"]["active_ctas"]
        == 16
        * 132
        * case["parameters"]["requested_resident_ctas_per_sm"]
        for case in recorded["cases"]
    )

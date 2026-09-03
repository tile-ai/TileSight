from __future__ import annotations

from copy import deepcopy

import pytest

from tools.h200_calibration_split import (
    build_calibration_split,
    validate_calibration_split,
)


def test_calibration_split_is_deterministic_and_separates_holdout() -> None:
    first = build_calibration_split()
    second = build_calibration_split()

    assert first == second
    assert first["split_policy"]["tileops_acceptance_workloads_consumed"] is False
    train = {item["case_id"] for item in first["cases"] if item["split"] == "train"}
    holdout = {item["case_id"] for item in first["cases"] if item["split"] == "holdout"}
    assert train
    assert holdout
    assert not train & holdout
    assert {item["experiment"] for item in first["cases"]} == {
        "device_wave_boundary",
        "phase_completion",
        "resource_service",
    }


def test_calibration_split_rejects_tampering() -> None:
    value = deepcopy(build_calibration_split())
    value["cases"][0]["parameters"]["active_ctas"] = 999
    with pytest.raises(ValueError, match="digest drifted"):
        validate_calibration_split(value)

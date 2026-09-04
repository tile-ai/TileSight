from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import tools.run_h200_admission_split as admission_runner
from tools.h200_admission_split import (
    OBSERVED_RESIDENCY_THREAD_PAIRS,
    build_admission_confirmation,
    build_admission_split,
    validate_admission_confirmation,
    validate_admission_split,
)
from tools.run_h200_admission_split import _partition_paired_cases, _validate_manifest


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


def test_admission_confirmation_is_unseen_paired_and_deterministic() -> None:
    original = build_admission_split()
    confirmation = build_admission_confirmation()
    validate_admission_confirmation(confirmation)

    assert confirmation["case_count"] == len(confirmation["cases"]) == 204
    assert confirmation["independence_contract"] == {
        "confirmation_measurements_read_before_freeze": False,
        "confirmation_used_for_fit": False,
        "retire_all_confirmation_on_model_contract_change": True,
    }
    original_grids = {
        (
            item["parameters"]["requested_resident_ctas_per_sm"],
            item["parameters"]["threads_per_cta"],
            item["parameters"]["active_ctas"],
        )
        for item in original["cases"]
    }
    confirmation_grids = {
        (
            item["parameters"]["requested_resident_ctas_per_sm"],
            item["parameters"]["threads_per_cta"],
            item["parameters"]["active_ctas"],
        )
        for item in confirmation["cases"]
    }
    assert original_grids.isdisjoint(confirmation_grids)
    assert len(confirmation_grids) == 17 * 6
    assert {
        item["position_role"] for item in confirmation["cases"]
    } == set(confirmation["position_roles"])
    assert any(
        item["parameters"]["requested_resident_ctas_per_sm"] == 3
        and item["position_role"] == "one_third_wave"
        and item["parameters"]["active_ctas"] == 131
        for item in confirmation["cases"]
    )
    bodies_by_pair: dict[str, set[str]] = {}
    for item in confirmation["cases"]:
        bodies_by_pair.setdefault(item["pair_id"], set()).add(
            item["parameters"]["body"]
        )
    assert len(bodies_by_pair) == 102
    assert all(
        bodies == {"zero_semantic_work", "observable_store"}
        for bodies in bodies_by_pair.values()
    )


def test_admission_confirmation_rejects_drift() -> None:
    changed = copy.deepcopy(build_admission_confirmation())
    changed["model_contract"]["confirmation_max_absolute_relative_error"] = 0.30

    with pytest.raises(ValueError, match="confirmation manifest drifted"):
        validate_admission_confirmation(changed)


def test_recorded_admission_confirmation_matches_builder() -> None:
    root = Path(__file__).resolve().parents[1]
    recorded = json.loads(
        (
            root
            / "docs/manifests/h200-admission-confirmation-split-v1.json"
        ).read_text(encoding="utf-8")
    )

    assert recorded == build_admission_confirmation()


def test_runner_partitions_whole_pairs_without_loss_or_overlap() -> None:
    cases = build_admission_split()["cases"]
    partitions = [
        _partition_paired_cases(cases, partition_count=3, partition_index=index)
        for index in range(3)
    ]

    case_ids = [{item["case_id"] for item in partition} for partition in partitions]
    assert set().union(*case_ids) == {item["case_id"] for item in cases}
    assert not (case_ids[0] & case_ids[1])
    assert not (case_ids[0] & case_ids[2])
    assert not (case_ids[1] & case_ids[2])
    for partition in partitions:
        bodies_by_pair: dict[str, set[str]] = {}
        for item in partition:
            bodies_by_pair.setdefault(item["pair_id"], set()).add(
                item["parameters"]["body"]
            )
        assert all(
            bodies == {"zero_semantic_work", "observable_store"}
            for bodies in bodies_by_pair.values()
        )


def test_runner_rejects_invalid_partition_contract() -> None:
    cases = build_admission_split()["cases"]

    with pytest.raises(ValueError, match="positive"):
        _partition_paired_cases(cases, partition_count=0, partition_index=0)
    with pytest.raises(ValueError, match="outside"):
        _partition_paired_cases(cases, partition_count=3, partition_index=3)


def test_runner_accepts_both_frozen_admission_manifests() -> None:
    _validate_manifest(build_admission_split())
    _validate_manifest(build_admission_confirmation())

    with pytest.raises(ValueError, match="unsupported"):
        _validate_manifest({"schema_version": "unknown"})


def test_runner_requires_one_continuous_idle_window(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeClock:
        value = 0.0

        def monotonic(self) -> float:
            self.value += 0.25
            return self.value

        @staticmethod
        def sleep(_seconds: float) -> None:
            return None

    calls = 0

    def assert_idle(*_arguments: object) -> dict[str, str]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("foreign workload appeared")
        return {"uuid": "test-gpu"}

    clock = FakeClock()
    monkeypatch.setattr(admission_runner.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(admission_runner.time, "sleep", clock.sleep)
    monkeypatch.setattr(admission_runner, "_assert_idle_locked_gpu", assert_idle)
    arguments = SimpleNamespace(
        device=0,
        expected_sm_clock_mhz=1500,
        expected_memory_clock_mhz=3201,
        idle_wait_timeout_seconds=10.0,
    )

    result = admission_runner._wait_for_idle_locked_gpu(
        arguments,
        stable_seconds=0.5,
    )

    assert result == {"uuid": "test-gpu"}
    assert calls == 4

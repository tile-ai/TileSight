"""Freeze zero-work and paired-store H200 admission calibration cases."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

if __package__:
    from tools.tileops_cupti_validation import stable_json_digest
else:
    from tileops_cupti_validation import stable_json_digest

TARGET = {
    "gpu": "NVIDIA H200",
    "architecture": "sm_90a",
    "sm_count": 132,
    "sm_clock_mhz": 1500,
    "memory_clock_mhz": 3201,
}

# Frozen from compiled launch facts, before reading any new admission CUPTI time.
OBSERVED_RESIDENCY_THREAD_PAIRS = (
    (1, 8),
    (1, 128),
    (1, 256),
    (3, 128),
    (4, 128),
    (4, 256),
    (4, 512),
    (5, 128),
    (5, 256),
    (5, 288),
    (6, 256),
    (7, 128),
    (8, 256),
    (10, 128),
    (12, 128),
    (16, 128),
    (32, 32),
)


def _case_spec(
    *, case_id: str, split: str, pair_id: str, body: str, residency: int,
    threads: int, active_ctas: int
) -> dict[str, Any]:
    case = {
        "schema_version": "h200-admission-calibration-case/v1",
        "case_id": case_id,
        "split": split,
        "pair_id": pair_id,
        "parameters": {
            "body": body,
            "requested_resident_ctas_per_sm": residency,
            "threads_per_cta": threads,
            "active_ctas": active_ctas,
        },
    }
    case["case_spec_digest"] = stable_json_digest(case)
    return case


def build_admission_split() -> dict[str, Any]:
    cases = []
    ordinal = 0
    for residency, threads in OBSERVED_RESIDENCY_THREAD_PAIRS:
        capacity = TARGET["sm_count"] * residency
        train_grids = (1, 64, 132, capacity, 2 * capacity, 8 * capacity, 16 * capacity)
        holdout_grids = (
            2,
            16,
            capacity - 1,
            capacity + 1,
            capacity + capacity // 2,
            4 * capacity,
            12 * capacity,
        )
        for split, grids in (("train", train_grids), ("holdout", holdout_grids)):
            for active_ctas in dict.fromkeys(grids):
                pair_id = (
                    f"admission.pair.r{residency}.t{threads}.g{active_ctas}.{split}"
                )
                for body in ("zero_semantic_work", "observable_store"):
                    case_id = f"calibration.h200_admission.{split}.{ordinal:04d}"
                    cases.append(
                        _case_spec(
                            case_id=case_id,
                            split=split,
                            pair_id=pair_id,
                            body=body,
                            residency=residency,
                            threads=threads,
                            active_ctas=active_ctas,
                        )
                    )
                    ordinal += 1
    manifest = {
        "schema_version": "h200-admission-calibration-split/v1",
        "role": "independent_microbenchmark_train_holdout",
        "frozen_before_measurement": True,
        "target": TARGET,
        "source_contract": {
            "residency_thread_pairs": "compiled TileOps launch/resource facts only",
            "tileops_cupti_durations_read": False,
            "bodies": ["zero_semantic_work", "observable_store"],
            "zero_work_semantic_work": 0,
            "paired_body_difference": "one global int32 store per CTA",
        },
        "observed_residency_thread_pairs": [
            {"resident_ctas_per_sm": residency, "threads_per_cta": threads}
            for residency, threads in OBSERVED_RESIDENCY_THREAD_PAIRS
        ],
        "cases": cases,
        "case_count": len(cases),
    }
    manifest["inventory_digest"] = stable_json_digest(manifest)
    return manifest


def _select_fractional_confirmation_grid(
    *,
    capacity: int,
    residency: int,
    base_waves: int,
    group_count: int,
    used_grids: set[int],
) -> int:
    """Choose the first unused integer in one frozen residency-group bucket."""
    nominal = base_waves * capacity + group_count * residency
    lower = base_waves * capacity + (group_count - 1) * residency + 1
    for candidate in range(nominal, lower - 1, -1):
        if candidate not in used_grids:
            return candidate
    raise ValueError("no unused grid remains in the frozen confirmation bucket")


def build_admission_confirmation() -> dict[str, Any]:
    """Freeze unseen capacity-wave points before reading confirmation timings."""
    original = build_admission_split()
    original_grids: dict[tuple[int, int], set[int]] = {}
    for case in original["cases"]:
        parameters = case["parameters"]
        key = (
            parameters["requested_resident_ctas_per_sm"],
            parameters["threads_per_cta"],
        )
        original_grids.setdefault(key, set()).add(parameters["active_ctas"])

    cases = []
    ordinal = 0
    for residency, threads in OBSERVED_RESIDENCY_THREAD_PAIRS:
        capacity = TARGET["sm_count"] * residency
        used_grids = set(original_grids[(residency, threads)])
        positions = []
        for role, base_waves, group_count in (
            ("one_third_wave", 0, 44),
            ("two_thirds_wave", 0, 88),
            ("one_and_one_third_waves", 1, 44),
        ):
            grid = _select_fractional_confirmation_grid(
                capacity=capacity,
                residency=residency,
                base_waves=base_waves,
                group_count=group_count,
                used_grids=used_grids,
            )
            used_grids.add(grid)
            positions.append((role, grid))
        for role, grid in (
            ("exact_three_waves", 3 * capacity),
            ("three_waves_plus_one_cta", 3 * capacity + 1),
        ):
            if grid in used_grids:
                raise ValueError(f"frozen exact confirmation grid collided: {role}")
            used_grids.add(grid)
            positions.append((role, grid))
        final_grid = _select_fractional_confirmation_grid(
            capacity=capacity,
            residency=residency,
            base_waves=3,
            group_count=88,
            used_grids=used_grids,
        )
        used_grids.add(final_grid)
        positions.append(("three_and_two_thirds_waves", final_grid))

        for position_role, active_ctas in positions:
            pair_id = (
                f"admission.confirmation.r{residency}.t{threads}."
                f"g{active_ctas}.{position_role}"
            )
            for body in ("zero_semantic_work", "observable_store"):
                case = _case_spec(
                    case_id=f"calibration.h200_admission.confirmation.{ordinal:04d}",
                    split="confirmation",
                    pair_id=pair_id,
                    body=body,
                    residency=residency,
                    threads=threads,
                    active_ctas=active_ctas,
                )
                case["position_role"] = position_role
                case["case_spec_digest"] = stable_json_digest(
                    {
                        key: item
                        for key, item in case.items()
                        if key != "case_spec_digest"
                    }
                )
                cases.append(case)
                ordinal += 1

    manifest = {
        "schema_version": "h200-admission-confirmation-split/v1",
        "role": "independent_microbenchmark_confirmation",
        "frozen_before_measurement": True,
        "target": TARGET,
        "source_training_inventory_digest": original["inventory_digest"],
        "model_contract": {
            "model_revision": "h200-admission-capacity-wave/v2",
            "domain_key": ["resident_ctas_per_sm", "threads_per_cta"],
            "features": [
                "intercept",
                "equivalent_capacity_waves",
                "underfilled_amount",
            ],
            "constraints": "intercept > 0; wave_slope >= tail_adjust >= 0",
            "unscaled_design_matrix_max_condition_2": 100.0,
            "training_max_absolute_relative_error": 0.20,
            "confirmation_max_absolute_relative_error": 0.25,
            "unseen_domain_policy": "fail_closed",
        },
        "independence_contract": {
            "confirmation_measurements_read_before_freeze": False,
            "confirmation_used_for_fit": False,
            "retire_all_confirmation_on_model_contract_change": True,
        },
        "position_roles": [
            "one_third_wave",
            "two_thirds_wave",
            "one_and_one_third_waves",
            "exact_three_waves",
            "three_waves_plus_one_cta",
            "three_and_two_thirds_waves",
        ],
        "observed_residency_thread_pairs": [
            {"resident_ctas_per_sm": residency, "threads_per_cta": threads}
            for residency, threads in OBSERVED_RESIDENCY_THREAD_PAIRS
        ],
        "cases": cases,
        "case_count": len(cases),
    }
    manifest["inventory_digest"] = stable_json_digest(manifest)
    return manifest


def validate_admission_split(value: Mapping[str, Any]) -> None:
    if value.get("schema_version") != "h200-admission-calibration-split/v1":
        raise ValueError("unexpected admission split schema")
    if value.get("frozen_before_measurement") is not True:
        raise ValueError("admission split was not frozen before measurement")
    if value.get("target") != TARGET:
        raise ValueError("admission split target drifted")
    if value.get("inventory_digest") != stable_json_digest(
        {key: item for key, item in value.items() if key != "inventory_digest"}
    ):
        raise ValueError("admission split digest drifted")
    cases = value.get("cases")
    if not isinstance(cases, list) or value.get("case_count") != len(cases):
        raise ValueError("admission split case count drifted")
    identities = set()
    pairs: dict[str, set[str]] = {}
    for case in cases:
        if case.get("case_spec_digest") != stable_json_digest(
            {key: item for key, item in case.items() if key != "case_spec_digest"}
        ):
            raise ValueError("admission case digest drifted")
        identity = case["case_id"]
        if identity in identities:
            raise ValueError("duplicate admission case id")
        identities.add(identity)
        pairs.setdefault(case["pair_id"], set()).add(case["parameters"]["body"])
    expected_bodies = {"zero_semantic_work", "observable_store"}
    if not pairs or any(bodies != expected_bodies for bodies in pairs.values()):
        raise ValueError("admission pair is incomplete")


def validate_admission_confirmation(value: Mapping[str, Any]) -> None:
    """Reject any change to the pre-measurement confirmation contract."""
    expected = build_admission_confirmation()
    if value != expected:
        raise ValueError("admission confirmation manifest drifted")


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirmation", action="store_true")
    arguments = parser.parse_args()
    artifact = (
        build_admission_confirmation()
        if arguments.confirmation
        else build_admission_split()
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

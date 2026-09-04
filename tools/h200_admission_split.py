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


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    artifact = build_admission_split()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

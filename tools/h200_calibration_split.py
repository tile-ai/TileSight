"""Deterministic train/holdout specification for the H200 primitive study."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise
from typing import Any

if __package__:
    from tools.tileops_cupti_validation import stable_json_digest
else:
    from tileops_cupti_validation import stable_json_digest


def _case(
    *,
    experiment: str,
    split: str,
    ordinal: int,
    parameters: Mapping[str, Any],
) -> dict[str, Any]:
    value = {
        "case_id": f"calibration.{experiment}.{split}.{ordinal:04d}",
        "experiment": experiment,
        "split": split,
        "parameters": dict(parameters),
        "origin": "adapter_h200_primitive_microbenchmark",
        "timing_source": "CUPTI activity",
    }
    value["case_spec_digest"] = stable_json_digest(value)
    return value


def build_calibration_split() -> dict[str, Any]:
    """Freeze independent boundary, completion and service experiments."""

    cases: list[dict[str, Any]] = []

    def add(experiment: str, split: str, parameters: Mapping[str, Any]) -> None:
        ordinal = sum(
            item["experiment"] == experiment and item["split"] == split
            for item in cases
        )
        cases.append(
            _case(
                experiment=experiment,
                split=split,
                ordinal=ordinal,
                parameters=parameters,
            )
        )

    for split, grids, threads, residencies in (
        ("train", (1, 8, 32, 132, 264, 528, 1056), (32, 128, 256), (1, 2, 4, 8)),
        ("holdout", (2, 16, 64, 396, 792, 1320), (64,), (1, 2, 4, 8)),
    ):
        for grid in grids:
            for thread_count in threads:
                for residency in residencies:
                    add(
                        "device_wave_boundary",
                        split,
                        {
                            "active_ctas": grid,
                            "threads_per_cta": thread_count,
                            "requested_resident_ctas_per_sm": residency,
                            "body": "minimal_observable_store",
                        },
                    )

    completion_shapes = {
        "pointwise": (1, 4, 16, 64),
        "reduction_barrier": (32, 128, 512, 2048),
        "coalesced_ldst": (512, 4096, 32768, 262144),
        "tma": (1024, 8192, 65536, 524288),
        "sfu": (1, 4, 16, 64),
        "wgmma": (64, 256, 1024, 4096),
    }
    completion_holdouts = {
        "pointwise": (2, 8, 32),
        "reduction_barrier": (64, 256, 1024),
        "coalesced_ldst": (2048, 16384, 131072),
        "tma": (4096, 32768, 262144),
        "sfu": (2, 8, 32),
        "wgmma": (128, 512, 2048),
    }
    for workload, values in completion_shapes.items():
        for value in values:
            for threads in (32, 128, 256):
                add(
                    "phase_completion",
                    "train",
                    {
                        "workload": workload,
                        "dependency_chain_work": value,
                        "active_ctas": 1,
                        "threads_per_cta": threads,
                    },
                )
        for value in completion_holdouts[workload]:
            add(
                "phase_completion",
                "holdout",
                {
                    "workload": workload,
                    "dependency_chain_work": value,
                    "active_ctas": 1,
                    "threads_per_cta": 64,
                },
            )

    service_shapes = {
        "scalar_cuda": (4096, 65536, 1048576),
        "coalesced_ldst": (16384, 262144, 4194304),
        "tma": (16384, 262144, 4194304),
        "reduction_barrier": (128, 2048, 32768),
        "sfu": (1024, 16384, 262144),
        "wgmma": (2097152, 33554432, 536870912),
    }
    for workload, values in service_shapes.items():
        for value in values:
            for active_ctas in (132, 528, 1188):
                add(
                    "resource_service",
                    "train",
                    {
                        "workload": workload,
                        "work_per_active_cta": value,
                        "active_ctas": active_ctas,
                        "threads_per_cta": 128,
                    },
                )
        for lower, upper in pairwise(values):
            add(
                "resource_service",
                "holdout",
                {
                    "workload": workload,
                    "work_per_active_cta": (lower + upper) // 2,
                    "active_ctas": 792,
                    "threads_per_cta": 256,
                },
            )

    result = {
        "schema_version": "h200-primitive-calibration-split/v1",
        "role": "calibration_split",
        "state": "frozen_before_measurement",
        "target": {
            "gpu": "NVIDIA H200",
            "architecture": "sm_90a",
            "sm_count": 132,
            "sm_clock_mhz": 1500,
            "memory_clock_mhz": 3201,
        },
        "split_policy": {
            "train_may_fit_model": True,
            "holdout_may_fit_model": False,
            "holdout_rotation_required_after_model_change": True,
            "tileops_acceptance_workloads_consumed": False,
        },
        "cases": cases,
    }
    validate_calibration_split(result)
    result["inventory_digest"] = stable_json_digest(result)
    return result


def validate_calibration_split(value: Mapping[str, Any]) -> None:
    if value.get("schema_version") != "h200-primitive-calibration-split/v1":
        raise ValueError("unexpected calibration split schema")
    cases = value.get("cases")
    if not isinstance(cases, list) or not cases:
        raise TypeError("calibration split cases must be a non-empty list")
    ids = [item.get("case_id") for item in cases if isinstance(item, Mapping)]
    if len(ids) != len(cases) or len(ids) != len(set(ids)):
        raise ValueError("calibration case IDs must be unique")
    experiments = {(item.get("experiment"), item.get("split")) for item in cases}
    expected = {
        (experiment, split)
        for experiment in ("device_wave_boundary", "phase_completion", "resource_service")
        for split in ("train", "holdout")
    }
    if experiments != expected:
        raise ValueError("every calibration experiment requires train and holdout cases")
    for item in cases:
        if item.get("origin") != "adapter_h200_primitive_microbenchmark":
            raise ValueError("calibration split contains a non-microbenchmark origin")
        body = {key: field for key, field in item.items() if key != "case_spec_digest"}
        if item.get("case_spec_digest") != stable_json_digest(body):
            raise ValueError(f"calibration case digest drifted: {item.get('case_id')}")

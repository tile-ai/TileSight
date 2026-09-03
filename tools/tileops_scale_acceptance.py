"""Frozen-case construction and validation for TileOps scale acceptance."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

if __package__:
    from tools.tileops_cupti_validation import stable_json_digest
else:
    from tileops_cupti_validation import stable_json_digest

WORK_TIERS = ("small", "medium", "large")
GRID_TIERS = ("underfilled", "exact_one_wave", "multi_wave")

WORKLOADS: dict[str, dict[str, Any]] = {
    "pointwise": {
        "fixture_kind": "pointwise",
        "kernel_builder": "tileops.kernels.elementwise.AddFwdKernel",
        "metric_kind": "logical_arithmetic_operations_per_active_cta",
        "work_values": (256, 1024, 4096),
    },
    "reduction": {
        "fixture_kind": "reduction",
        "kernel_builder": "tileops.kernels.reduction.reduce.ReduceKernel",
        "metric_kind": "reduced_elements_per_active_cta",
        "work_values": (256, 4096, 8192),
    },
    "coalesced_ldst": {
        "fixture_kind": "coalesced_ldst",
        "kernel_builder": "tileops.kernels.elementwise.NegFwdKernel",
        "metric_kind": "logical_bytes_per_active_cta",
        "work_values": (1024, 4096, 16384),
    },
    "tma_transport": {
        "fixture_kind": "tma_transport",
        "kernel_builder": "tileops.kernels.gemm.GemmKernel",
        "metric_kind": "tma_logical_bytes_per_active_cta",
        "work_values": (32768, 262144, 2097152),
    },
    "sfu_chain": {
        "fixture_kind": "sfu_chain",
        "kernel_builders": {
            "small": "tileops.kernels.elementwise.ExpFwdKernel",
            "medium": "tileops.kernels.elementwise.SoftplusFwdKernel",
            "large": "tileops.kernels.elementwise.MishFwdKernel",
        },
        "metric_kind": "dependent_sfu_operations_per_element",
        "work_values": (1, 2, 3),
    },
    "wgmma": {
        "fixture_kind": "wgmma",
        "kernel_builder": "tileops.kernels.gemm.GemmKernel",
        "metric_kind": "tensor_flops_per_active_cta",
        "work_values": (2097152, 16777216, 134217728),
    },
    "composite_dag": {
        "fixture_kind": "composite_dag",
        "kernel_builder": (
            "tileops.kernels.attention.gqa_dense_prefill."
            "GQAPrefillDenseFwdKernel"
        ),
        "metric_kind": "qk_tensor_flops_per_query_cta",
        "work_values": (524288, 4194304, 16777216),
    },
}


def probe_recipes() -> list[dict[str, Any]]:
    """Return one one-CTA compile-only probe for every workload/work tier."""

    recipes = []
    for workload, descriptor in WORKLOADS.items():
        for index, tier in enumerate(WORK_TIERS):
            recipes.append(
                _case_recipe(
                    workload=workload,
                    work_tier=tier,
                    grid_count=1,
                    work_value=int(descriptor["work_values"][index]),
                )
            )
    return recipes


def _case_recipe(
    *, workload: str, work_tier: str, grid_count: int, work_value: int
) -> dict[str, Any]:
    descriptor = WORKLOADS[workload]
    base: dict[str, Any] = {
        "fixture_kind": descriptor["fixture_kind"],
        "declared_workload": workload,
        "declared_work_metric": descriptor["metric_kind"],
        "declared_work_value": work_value,
        "work_tier": work_tier,
        "requested_grid_count": grid_count,
    }
    if workload in {"pointwise", "coalesced_ldst"}:
        operations_or_bytes = work_value
        per_element = 1 if workload == "pointwise" else 4
        npt = operations_or_bytes // (256 * per_element)
        base.update(
            {
                "element_count": grid_count * 256 * npt,
                "kernel_config": {
                    "strategy": "register_copy",
                    "threads": 256,
                    "num_per_thread": npt,
                },
            }
        )
    elif workload == "sfu_chain":
        base.update(
            {
                "element_count": grid_count * 256 * 8,
                "sfu_variant": {"small": "exp", "medium": "softplus", "large": "mish"}[
                    work_tier
                ],
                "kernel_config": {
                    "strategy": "register_copy",
                    "threads": 256,
                    "num_per_thread": 8,
                },
            }
        )
    elif workload == "reduction":
        base.update(
            {
                "rows": grid_count,
                "columns": work_value,
                "kernel_config": {"block_m": 1, "threads": 128},
            }
        )
    elif workload in {"tma_transport", "wgmma"}:
        k = {"small": 64, "medium": 512, "large": 4096}[work_tier]
        base.update(
            {
                "m": 128,
                "n": 128 * grid_count,
                "k": k,
                "kernel_config": {
                    "block_m": 128,
                    "block_n": 128,
                    "block_k": 64,
                    "num_stages": 3,
                },
            }
        )
    elif workload == "composite_dag":
        kv_len = {"small": 64, "medium": 512, "large": 2048}[work_tier]
        base.update(
            {
                "batch": 1,
                "heads": 1,
                "heads_kv": 1,
                "q_len": 64 * grid_count,
                "kv_len": kv_len,
                "head_dim": 64,
                "kernel_config": {
                    "block_m": 64,
                    "block_n": 64,
                    "num_stages": 1,
                    "threads": 128,
                },
            }
        )
    else:  # pragma: no cover - WORKLOADS is a closed module constant
        raise AssertionError(workload)
    return base


def build_frozen_inventory(
    *,
    probe_evidence: Sequence[Mapping[str, Any]],
    source_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Expand compile-only residency facts into the frozen 7 x 3 x 3 matrix."""

    probes = {
        (str(row["declared_workload"]), str(row["work_tier"])): row
        for row in probe_evidence
    }
    expected = {(workload, tier) for workload in WORKLOADS for tier in WORK_TIERS}
    if set(probes) != expected:
        missing = sorted(expected - set(probes))
        extra = sorted(set(probes) - expected)
        raise ValueError(f"probe coverage mismatch: missing={missing!r}, extra={extra!r}")

    cases: list[dict[str, Any]] = []
    for workload, descriptor in WORKLOADS.items():
        for work_index, work_tier in enumerate(WORK_TIERS):
            probe = probes[(workload, work_tier)]
            sm_count = int(probe["sm_count"])
            residency = int(probe["resident_ctas_per_sm"])
            if sm_count <= 0 or residency <= 0:
                raise ValueError("probe residency facts must be positive")
            capacity = sm_count * residency
            grid_counts = (1, capacity, 2 * capacity + max(1, capacity // 3))
            for grid_tier, grid_count in zip(GRID_TIERS, grid_counts, strict=True):
                recipe = _case_recipe(
                    workload=workload,
                    work_tier=work_tier,
                    grid_count=grid_count,
                    work_value=int(descriptor["work_values"][work_index]),
                )
                case = {
                    "case_id": f"scale.{workload}.{work_tier}.{grid_tier}",
                    "workload": workload,
                    "work_tier": work_tier,
                    "grid_tier": grid_tier,
                    "metric_kind": descriptor["metric_kind"],
                    "metric_value": int(descriptor["work_values"][work_index]),
                    "sm_count": sm_count,
                    "resident_ctas_per_sm": residency,
                    "wave_capacity": capacity,
                    "grid_count": grid_count,
                    "fixture_case": recipe,
                    "residency_evidence_digest": str(probe["evidence_digest"]),
                }
                case["case_spec_digest"] = stable_json_digest(case)
                cases.append(case)
    result = {
        "schema_version": "tileops-scale-acceptance-inventory/v1",
        "role": "scale_acceptance_inventory",
        "state": "frozen_before_measurement",
        "selection_policy": {
            "work_tiers": list(WORK_TIERS),
            "grid_tiers": list(GRID_TIERS),
            "multi_wave_grid_formula": "2 * wave_capacity + max(1, wave_capacity // 3)",
            "timing_evidence_used": False,
        },
        "source_provenance": deepcopy(dict(source_provenance)),
        "cases": cases,
    }
    validate_frozen_inventory(result)
    result["inventory_digest"] = stable_json_digest(result)
    return result


def validate_frozen_inventory(value: Mapping[str, Any]) -> None:
    if value.get("schema_version") != "tileops-scale-acceptance-inventory/v1":
        raise ValueError("unexpected scale inventory schema")
    cases = value.get("cases")
    if not isinstance(cases, list):
        raise TypeError("scale inventory cases must be a list")
    expected_slots = {
        (workload, work, grid)
        for workload in WORKLOADS
        for work in WORK_TIERS
        for grid in GRID_TIERS
    }
    actual_slots = [
        (case.get("workload"), case.get("work_tier"), case.get("grid_tier"))
        for case in cases
        if isinstance(case, Mapping)
    ]
    duplicates = [slot for slot, count in Counter(actual_slots).items() if count != 1]
    if set(actual_slots) != expected_slots or duplicates:
        raise ValueError("scale inventory must contain every 7 x 3 x 3 slot exactly once")
    for case in cases:
        body = {key: item for key, item in case.items() if key != "case_spec_digest"}
        if case.get("case_spec_digest") != stable_json_digest(body):
            raise ValueError(f"case spec digest drifted: {case.get('case_id')}")
        capacity = int(case["sm_count"]) * int(case["resident_ctas_per_sm"])
        expected_grid = {
            "underfilled": 1,
            "exact_one_wave": capacity,
            "multi_wave": 2 * capacity + max(1, capacity // 3),
        }[str(case["grid_tier"])]
        if int(case["grid_count"]) != expected_grid:
            raise ValueError(f"grid tier is inconsistent: {case.get('case_id')}")
        if int(case["fixture_case"]["requested_grid_count"]) != expected_grid:
            raise ValueError(f"fixture grid is inconsistent: {case.get('case_id')}")

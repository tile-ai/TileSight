"""Freeze the H200 direct-store v4.1 support and confirmation contracts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_admission_split import TARGET
    from tools.h200_transfer_calibration_inventory import (
        FREE_MEMORY_RESERVE_BYTES,
        MEASUREMENT_REPETITIONS,
        OUTPUT_BUDGET_BYTES,
        WARMUP_REPETITIONS,
        _stimulus,
        build_transfer_inventories,
    )
    from tools.tileops_cupti_validation import stable_json_digest
else:
    from h200_admission_split import TARGET
    from h200_transfer_calibration_inventory import (
        FREE_MEMORY_RESERVE_BYTES,
        MEASUREMENT_REPETITIONS,
        OUTPUT_BUDGET_BYTES,
        WARMUP_REPETITIONS,
        _stimulus,
        build_transfer_inventories,
    )
    from tileops_cupti_validation import stable_json_digest


ROOT = Path(__file__).resolve().parents[1]
OLD_PACK_PATH = Path(
    "calibration_packs/h200-sm90a-1500mhz-direct-store-v4/manifest.json"
)
P3_REPORT_PATH = Path("docs/validation/h200-transfer-formal-p3-v4-20260907.json")
DOMAIN_DIAGNOSTIC_PATH = Path(
    "docs/validation/h200-transfer-p3-v4-domain-diagnostic-20260907.json"
)
ADMISSION_PATH = Path(
    "docs/manifests/h200-admission-surface-analysis-v2-confirmed-20260904.json"
)
WORK_PROFILE_PATH = Path("calibration_packs/h200-sm90a-1500mhz-work-v1/manifest.json")
PLAN_PATH = Path("docs/h200-direct-store-v4-product-promotion-plan-cn.md")
CUDA_SOURCE_PATH = Path("experiments/drivers/h200_transfer_calibration_control.cu")
RUNNER_PATH = Path("tools/run_h200_direct_store_v4_1_confirmation.py")
ANALYZER_PATH = Path("tools/analyze_h200_direct_store_v4_1_confirmation.py")
VERIFIER_PATH = Path("tools/h200_transfer_calibration_contract.py")
BUILDER_PATH = Path("tools/h200_direct_store_v4_1_inventory.py")
DEPENDENCY_PATHS = {
    "shared_transfer_runner": Path("tools/run_h200_transfer_calibration.py"),
    "gpu_isolation": Path("tools/run_h200_admission_split.py"),
    "gpu_monitor": Path("tools/run_tileops_model_cupti_validation.py"),
    "cupti_parser": Path("tools/tileops_cupti_validation.py"),
    "cupti_parser_implementation": Path("tools/compare/cupti.py"),
    "cupti_statistics_contract": Path("src/tilesight_for_tilelang/contracts/runtime/cupti.py"),
    "comparison_contract": Path("src/tilesight_for_tilelang/contracts/comparison.py"),
    "comparison_implementation": Path("src/tilesight_for_tilelang/report/comparison.py"),
    "workload_identity_contract": Path("src/tilesight_for_tilelang/contracts/identity/workload.py"),
    "formal_p3_helpers": Path("tools/analyze_h200_transfer_formal_p3_v4.py"),
    "transfer_analysis_helpers": Path("tools/analyze_h200_transfer_calibration.py"),
    "admission_analysis_helpers": Path("tools/analyze_h200_admission_v2.py"),
    "direct_access_cost": Path(
        "src/tilesight_for_tilelang/model/lowering/direct_access_cost.py"
    ),
    "work_cost_oracle": Path("src/tilesight_for_tilelang/model/lowering/costs.py"),
    "work_component_router": Path("src/tilesight_for_tilelang/model/lowering/components.py"),
    "direct_access_contracts": Path(
        "src/tilesight_for_tilelang/model/lowering/transfer_contracts.py"
    ),
    "direct_access_data_contract": Path("src/tilesight_for_tilelang/contracts/work/transfer.py"),
    "lowering_contracts": Path("src/tilesight_for_tilelang/contracts/work/__init__.py"),
    "adapter_contracts": Path("src/tilesight_for_tilelang/contracts/__init__.py"),
    "adapter_json_contract": Path("src/tilesight_for_tilelang/contracts/codec/json.py"),
    "adapter_core_contract": Path("src/tilesight_for_tilelang/contracts/core.py"),
    **{
        f"work_contract_{name}": Path(f"src/tilesight_for_tilelang/contracts/work/{name}.py")
        for name in ("common", "facts", "topology", "requests", "readiness", "results", "policies")
    },
    "architecture_bridge": Path("src/tilesight_for_tilelang/architecture.py"),
    "work_cost_profile": WORK_PROFILE_PATH,
}

EXTENSION_DOMAINS = (
    (1, 8),
    (10, 128),
    (12, 128),
    (16, 128),
    (32, 32),
)
P3_PAYLOADS = (2048, 16384, 65536)
CONFIRMATION_PAYLOADS = (4096, 32768, 98304)
POSITION_NAMES = (
    "underfilled",
    "exact_one_wave",
    "just_over_one_wave",
    "non_integer_multi_wave",
)
GPU_LABELS = ("gpu_a", "gpu_b")
SENTINELS = (
    (1, 8, 8192, 293),
    (10, 128, 49152, 2669),
    (12, 128, 81920, 3197),
    (16, 128, 8192, 4253),
    (32, 32, 49152, 8477),
)


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def portable_text_sha256(path: Path) -> str:
    """Hash repository text after canonicalizing platform line endings."""

    canonical = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(canonical).hexdigest()


def _program_contract(root: Path) -> dict[str, Any]:
    files = {
        "cuda_source": CUDA_SOURCE_PATH,
        "runner": RUNNER_PATH,
        "analyzer": ANALYZER_PATH,
        "sass_and_metadata_verifier": VERIFIER_PATH,
        "inventory_builder": BUILDER_PATH,
        **DEPENDENCY_PATHS,
    }
    payload = {
        name: {
            "path": path.as_posix(),
            "sha256": portable_text_sha256(root / path),
        }
        for name, path in files.items()
    }
    work_profile = _read(root / WORK_PROFILE_PATH)
    profile_identity = {
        "path": WORK_PROFILE_PATH.as_posix(),
        "file_sha256": portable_text_sha256(root / WORK_PROFILE_PATH),
        "profile_id": work_profile["profile_id"],
        "profile_digest": work_profile["profile_digest"],
    }
    external_tilesight = {
        "revision": "c8be8db3e0230cb739effeae01fc65a5fd981561",
        "clean_checkout_required": True,
    }
    return {
        "files": payload,
        "work_profile": profile_identity,
        "external_tilesight": external_tilesight,
        "program_contract_digest": stable_json_digest(
            {
                "files": payload,
                "work_profile": profile_identity,
                "external_tilesight": external_tilesight,
            }
        ),
    }


def _numeric_model(pack: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: pack[name]
        for name in (
            "finite_acceptance",
            "local_completion",
            "resource_service",
            "phase_composition",
        )
    }


def _p3_grids(residency: int) -> tuple[int, ...]:
    capacity = TARGET["sm_count"] * residency
    return (44 * residency, capacity, 3 * capacity, 3 * capacity + 88 * residency)


def _confirmation_grids(residency: int) -> tuple[int, ...]:
    capacity = TARGET["sm_count"] * residency
    return (
        44 * residency + 1,
        capacity,
        capacity + 17,
        2 * capacity + 44 * residency + 1,
    )


def _workload_tuples(payloads: Sequence[int], threads: int) -> list[list[int]]:
    result = []
    for payload in payloads:
        accesses = payload // 4
        if accesses % threads:
            raise ValueError("v4.1 workload must use uniform full-thread rounds")
        result.append([payload, accesses, accesses // threads])
    return result


def _common_predicates(residency: int, threads: int) -> dict[str, Any]:
    return {
        "direction": {"kind": "exact", "value": "write"},
        "coalescing_policy": {"kind": "exact", "value": "ideal_contiguous"},
        "address_layout": {
            "kind": "exact",
            "value": "lane_major_contiguous_disjoint",
        },
        "dependency_chain": {"kind": "exact", "value": "independent_accesses"},
        "block_threads": {"kind": "exact_integer", "value": threads},
        "requested_resident_ctas_per_sm": {
            "kind": "exact_integer",
            "value": residency,
        },
        "participating_threads": {"kind": "exact_integer", "value": threads},
        "semantic_access_bytes": {"kind": "exact_integer", "value": 4},
    }


def _extension_region(residency: int, threads: int) -> dict[str, Any]:
    return {
        "region_id": f"extension-r{residency}-t{threads}",
        "origin": "P3 plus fresh v4.1 confirmation",
        "predicates": _common_predicates(residency, threads),
        "workload_cells": [
            {
                "cell_id": "p3-measured",
                "workload_tuples": {
                    "fields": [
                        "total_logical_bytes_per_cta",
                        "total_access_count",
                        "max_accesses_per_thread",
                    ],
                    "values": _workload_tuples(P3_PAYLOADS, threads),
                },
                "grid_ctas": {
                    "kind": "integer_set",
                    "values": list(_p3_grids(residency)),
                },
            },
            {
                "cell_id": "v4.1-confirmation",
                "workload_tuples": {
                    "fields": [
                        "total_logical_bytes_per_cta",
                        "total_access_count",
                        "max_accesses_per_thread",
                    ],
                    "values": _workload_tuples(CONFIRMATION_PAYLOADS, threads),
                },
                "grid_ctas": {
                    "kind": "integer_set",
                    "values": list(_confirmation_grids(residency)),
                },
            },
        ],
    }


def build_support_candidate(root: Path = ROOT) -> dict[str, Any]:
    pack = _read(root / OLD_PACK_PATH)
    p3 = _read(root / P3_REPORT_PATH)
    diagnostic = _read(root / DOMAIN_DIAGNOSTIC_PATH)
    admission = _read(root / ADMISSION_PATH)
    baseline = pack["supported_workload"]
    numeric = _numeric_model(pack)
    candidate = {
        "schema_version": "h200-direct-store-validity-regions/v1",
        "status": "frozen_candidate_unmeasured",
        "match_policy": "any_region_matches_all_predicates_and_one_whole_cell",
        "predicate_language": (
            "exact values, integer sets, closed integer intervals and workload "
            "tuple cells only; no evaluated formula strings"
        ),
        "target": pack["target"],
        "numeric_model_digest": stable_json_digest(numeric),
        "numeric_model_subtrees": list(numeric),
        "regions": [
            {
                "region_id": "baseline-v4",
                "origin": "copy exactly from v4 supported_workload",
                "legacy_rectangular_predicates": baseline,
            },
            *(
                _extension_region(residency, threads)
                for residency, threads in EXTENSION_DOMAINS
            ),
        ],
        "source": {
            "v4_pack_digest": pack["pack_digest"],
            "v4_pack_file_sha256": portable_text_sha256(root / OLD_PACK_PATH),
            "p3_report_digest": p3["report_digest"],
            "p3_report_file_sha256": portable_text_sha256(root / P3_REPORT_PATH),
            "domain_diagnostic_report_digest": diagnostic["report_digest"],
            "domain_diagnostic_file_sha256": portable_text_sha256(
                root / DOMAIN_DIAGNOSTIC_PATH
            ),
            "design_plan_file_sha256": portable_text_sha256(root / PLAN_PATH),
            "inventory_builder_file_sha256": portable_text_sha256(root / BUILDER_PATH),
            "admission_analysis_path": ADMISSION_PATH.as_posix(),
            "admission_analysis_digest": admission["analysis_digest"],
            "admission_analysis_file_sha256": portable_text_sha256(
                root / ADMISSION_PATH
            ),
        },
        "promotion_policy": {
            "fresh_confirmation_required": True,
            "failed_candidate_must_be_retired_whole": True,
            "shrink_after_reveal_allowed": False,
            "confirmation_data_may_fit_numeric_model": False,
        },
    }
    candidate["candidate_digest"] = stable_json_digest(candidate)
    return candidate


def _predicate_matches(value: Any, predicate: Mapping[str, Any]) -> bool:
    kind = predicate["kind"]
    if kind in {"exact", "exact_integer"}:
        return value == predicate["value"]
    if kind == "integer_set":
        return type(value) is int and value in predicate["values"]
    if kind == "closed_integer_interval":
        return type(value) is int and int(predicate["min"]) <= value <= int(
            predicate["max"]
        )
    if kind == "positive_integer":
        return type(value) is int and value > 0
    raise ValueError(f"unknown v4.1 predicate kind: {kind!r}")


def match_support_candidate(
    candidate: Mapping[str, Any], stimulus: Mapping[str, Any]
) -> tuple[str, str | None] | None:
    """Return a whole region/cell match; never combine fields across cells."""

    normalized = {"coalescing_policy": "ideal_contiguous", **stimulus}
    for region in candidate["regions"]:
        if region["region_id"] == "baseline-v4":
            supported = region["legacy_rectangular_predicates"]
            if normalized.get("direction") != supported["direction"]:
                continue
            if normalized.get("address_layout") != supported["address_layout"]:
                continue
            if normalized.get("dependency_chain") != supported["dependency_chain"]:
                continue
            ranged = (
                "block_threads",
                "max_accesses_per_thread",
                "participating_threads",
                "requested_resident_ctas_per_sm",
            )
            if not all(
                int(supported[name][0])
                <= int(normalized[name])
                <= int(supported[name][1])
                for name in ranged
            ):
                continue
            if (
                normalized["semantic_access_bytes"]
                not in supported["semantic_access_bytes"]
            ):
                continue
            if normalized["coalescing_policy"] != supported["coalescing_policy"]:
                continue
            return region["region_id"], None
        if not all(
            name in normalized and _predicate_matches(normalized[name], predicate)
            for name, predicate in region["predicates"].items()
        ):
            continue
        for cell in region["workload_cells"]:
            tuple_fields = cell["workload_tuples"]["fields"]
            observed = [normalized[name] for name in tuple_fields]
            if observed not in cell["workload_tuples"]["values"]:
                continue
            if not _predicate_matches(normalized["grid_ctas"], cell["grid_ctas"]):
                continue
            return region["region_id"], cell["cell_id"]
    return None


def _cost_owner_matrix() -> dict[str, Any]:
    rows = [
        {
            "quantity": "device_admission",
            "owner": "h200-admission-capacity-wave/v2",
            "composition": "add_once_outside_tilesight_body",
        },
        {
            "quantity": "scalar_store_instruction_issue",
            "owner": "pointwise.cuda.operation-mix.v1",
            "composition": "max_with_direct_cta_local_completion",
        },
        {
            "quantity": "direct_cta_local_completion",
            "owner": "h200.direct-store.local-completion.v4",
            "composition": "max_with_scalar_store_issue",
        },
        {
            "quantity": "ddr_resource_service",
            "owner": "h200.direct-store.resource-service.v4",
            "composition": "blocking_service_max_with_phase_local_completion",
        },
        {
            "quantity": "host_dispatch",
            "owner": "constant.zero.for-cupti-kernel-gate",
            "composition": "zero",
        },
        {
            "quantity": "tilesight_kernel_launch",
            "owner": "constant.zero.for-cupti-kernel-gate",
            "composition": "zero",
        },
    ]
    return {
        "schema_version": "h200-direct-store-cost-owner-matrix/v1",
        "rows": rows,
        "phase_composition": (
            "max(max(scalar_store_issue, direct_cta_local_completion), "
            "blocking_ddr_service)"
        ),
        "kernel_composition": "device_admission + tilesight_kernel_body",
        "cupti_kernel_gate_host_dispatch_s": 0.0,
        "cupti_kernel_gate_tilesight_launch_s": 0.0,
        "matrix_digest": stable_json_digest(rows),
    }


def _make_stimulus(
    *,
    program_digest: str,
    residency: int,
    threads: int,
    payload: int,
    grid: int,
) -> dict[str, Any]:
    accesses = payload // 4
    stimulus = _stimulus(
        program_contract_digest=program_digest,
        block_threads=threads,
        participating_threads=threads,
        semantic_access_bytes=4,
        max_accesses_per_thread=accesses // threads,
        grid_ctas=grid,
        requested_resident_ctas_per_sm=residency,
        total_access_count=accesses,
    )
    unsigned = {
        key: value
        for key, value in stimulus.items()
        if key not in {"stimulus_digest", "stimulus_id"}
    }
    unsigned["coalescing_policy"] = "ideal_contiguous"
    digest = stable_json_digest(unsigned)
    return {
        **unsigned,
        "stimulus_digest": digest,
        "stimulus_id": f"stimulus.{digest[:24]}",
    }


def _case(
    *,
    role: str,
    ordinal: int,
    purpose: str,
    stimulus: Mapping[str, Any],
    execution_assignment: Mapping[str, Any],
) -> dict[str, Any]:
    launch_bytes = int(stimulus["grid_ctas"]) * int(
        stimulus["total_logical_bytes_per_cta"]
    )
    launch_pitch = (launch_bytes + 127) // 128 * 128
    allocation_bytes = launch_pitch * (WARMUP_REPETITIONS + MEASUREMENT_REPETITIONS)
    value = {
        "schema_version": "h200-transfer-case/v1",
        "case_id": f"h200.transfer.{role}.{ordinal:04d}",
        "role": role,
        "fit_allowed": False,
        "purpose": purpose,
        "stimulus": dict(stimulus),
        "execution_assignment": dict(execution_assignment),
        "memory_contract": {
            "launch_logical_bytes": launch_bytes,
            "launch_pitch_bytes": launch_pitch,
            "allocation_bytes": allocation_bytes,
            "output_budget_bytes": OUTPUT_BUDGET_BYTES,
            "required_free_bytes": allocation_bytes + FREE_MEMORY_RESERVE_BYTES,
        },
    }
    value["case_spec_digest"] = stable_json_digest(value)
    return value


def _confirmation_cases(program_digest: str) -> list[dict[str, Any]]:
    cases = []
    ordinal = 0
    for residency, threads in EXTENSION_DOMAINS:
        for payload in CONFIRMATION_PAYLOADS:
            for position_index, (position, grid) in enumerate(
                zip(
                    POSITION_NAMES,
                    _confirmation_grids(residency),
                    strict=True,
                )
            ):
                cases.append(
                    _case(
                        role="v4_1_confirmation",
                        ordinal=ordinal,
                        purpose=f"{position}_{payload // 1024}k",
                        stimulus=_make_stimulus(
                            program_digest=program_digest,
                            residency=residency,
                            threads=threads,
                            payload=payload,
                            grid=grid,
                        ),
                        execution_assignment={
                            "gpu_label": GPU_LABELS[position_index % 2],
                            "position_index": position_index,
                        },
                    )
                )
                ordinal += 1
    return cases


def _sentinel_cases(program_digest: str) -> list[dict[str, Any]]:
    return [
        _case(
            role="v4_1_environment_sentinel",
            ordinal=ordinal,
            purpose="cross_gpu_environment_consistency",
            stimulus=_make_stimulus(
                program_digest=program_digest,
                residency=residency,
                threads=threads,
                payload=payload,
                grid=grid,
            ),
            execution_assignment={
                "gpu_labels": list(GPU_LABELS),
                "replicate_same_stimulus_on_every_label": True,
            },
        )
        for ordinal, (residency, threads, payload, grid) in enumerate(SENTINELS)
    ]


def _manifest(
    *,
    role: str,
    program: Mapping[str, Any],
    candidate: Mapping[str, Any],
    cases: list[dict[str, Any]],
    cost_owners: Mapping[str, Any],
) -> dict[str, Any]:
    value = {
        "schema_version": "h200-direct-store-v4.1-inventory/v1",
        "role": role,
        "fit_allowed": False,
        "frozen_before_measurement": True,
        "target": TARGET,
        "program_contract": dict(program),
        "frozen_inputs": {
            "direct_store_v4": {
                "path": OLD_PACK_PATH.as_posix(),
                "file_sha256": candidate["source"]["v4_pack_file_sha256"],
                "pack_digest": candidate["source"]["v4_pack_digest"],
            },
            "admission_v2": {
                "path": candidate["source"]["admission_analysis_path"],
                "file_sha256": candidate["source"]["admission_analysis_file_sha256"],
                "analysis_digest": candidate["source"]["admission_analysis_digest"],
            },
            "work_profile": dict(program["work_profile"]),
        },
        "support_candidate_digest": candidate["candidate_digest"],
        "cost_owner_matrix": dict(cost_owners),
        "capture_contract": {
            "timing_source": "external_cupti_activity_timestamp",
            "cuda_events_used": False,
            "warmup_repetitions_per_body": WARMUP_REPETITIONS,
            "measurement_repetitions": MEASUREMENT_REPETITIONS,
            "raw_tuple": ["zero_activity_s", "store_activity_s"],
            "counterbalanced_order": "even:zero-store;odd:store-zero",
            "same_process_pair": True,
            "same_gpu_run_pair": True,
        },
        "memory_contract": {
            "output_budget_bytes": OUTPUT_BUDGET_BYTES,
            "free_memory_reserve_bytes": FREE_MEMORY_RESERVE_BYTES,
            "one_case_allocation_live_at_a_time": True,
            "release_after_each_case": True,
        },
        "selection_contract": {
            "role_may_fit_model": False,
            "failed_candidate_must_be_retired_whole": True,
            "shrink_after_reveal_allowed": False,
            "replication_observations_count_as_accuracy_points": False,
        },
        "execution_contract": {
            "gpu_labels": list(GPU_LABELS),
            "accuracy_assignment": "position_index modulo 2",
            "sentinel_replication": "every sentinel on both GPU labels",
            "sentinel_relative_difference_formula": "abs(a-b) / ((a+b)/2)",
            "sentinel_maximum_relative_difference": 0.10,
        },
        "case_count": len(cases),
        "maximum_allocation_bytes": max(
            case["memory_contract"]["allocation_bytes"] for case in cases
        ),
        "cases": cases,
    }
    value["inventory_digest"] = stable_json_digest(value)
    return value


def _physical_stimulus_key(stimulus: Mapping[str, Any]) -> str:
    ignored = {
        "schema_version",
        "target",
        "program_contract_digest",
        "stimulus_digest",
        "stimulus_id",
        "coalescing_policy",
    }
    return stable_json_digest(
        {key: value for key, value in stimulus.items() if key not in ignored}
    )


def validate_program_contract(manifest: Mapping[str, Any], root: Path = ROOT) -> None:
    program = manifest["program_contract"]
    for entry in program["files"].values():
        path = root / entry["path"]
        if not path.is_file() or portable_text_sha256(path) != entry["sha256"]:
            raise ValueError(f"v4.1 program dependency drifted: {entry['path']}")
    work_profile = _read(root / WORK_PROFILE_PATH)
    profile_unsigned = {
        key: value for key, value in work_profile.items() if key != "profile_digest"
    }
    identity = program["work_profile"]
    if (
        work_profile.get("profile_digest") != stable_json_digest(profile_unsigned)
        or identity.get("profile_id") != work_profile.get("profile_id")
        or identity.get("profile_digest") != work_profile.get("profile_digest")
        or identity.get("file_sha256") != portable_text_sha256(root / WORK_PROFILE_PATH)
    ):
        raise ValueError("v4.1 Work cost profile identity drifted")
    expected_digest = stable_json_digest(
        {
            "files": program["files"],
            "work_profile": program["work_profile"],
            "external_tilesight": program["external_tilesight"],
        }
    )
    if program.get("program_contract_digest") != expected_digest:
        raise ValueError("v4.1 program contract digest drifted")


def validate_frozen_model_pack(
    manifest: Mapping[str, Any], path: Path
) -> dict[str, Any]:
    expected = manifest["frozen_inputs"]["direct_store_v4"]
    pack = _read(path)
    unsigned = {key: value for key, value in pack.items() if key != "pack_digest"}
    if (
        portable_text_sha256(path) != expected["file_sha256"]
        or pack.get("pack_digest") != expected["pack_digest"]
        or pack.get("pack_digest") != stable_json_digest(unsigned)
    ):
        raise ValueError("selected direct-store v4 pack differs from preregistration")
    return pack


def validate_frozen_admission(
    manifest: Mapping[str, Any], path: Path
) -> dict[str, Any]:
    expected = manifest["frozen_inputs"]["admission_v2"]
    admission = _read(path)
    unsigned = {
        key: value for key, value in admission.items() if key != "analysis_digest"
    }
    if (
        portable_text_sha256(path) != expected["file_sha256"]
        or admission.get("analysis_digest") != expected["analysis_digest"]
        or admission.get("analysis_digest") != stable_json_digest(unsigned)
    ):
        raise ValueError("selected admission v2 differs from preregistration")
    return admission


def _validate_case(case: Mapping[str, Any], role: str) -> None:
    unsigned_case = {
        key: value for key, value in case.items() if key != "case_spec_digest"
    }
    if case.get("case_spec_digest") != stable_json_digest(unsigned_case):
        raise ValueError("v4.1 case digest drifted")
    stimulus = case["stimulus"]
    unsigned_stimulus = {
        key: value
        for key, value in stimulus.items()
        if key not in {"stimulus_digest", "stimulus_id"}
    }
    digest = stable_json_digest(unsigned_stimulus)
    if stimulus.get("stimulus_digest") != digest:
        raise ValueError("v4.1 stimulus digest drifted")
    if case.get("role") != role or case.get("fit_allowed") is not False:
        raise ValueError("v4.1 case role drifted")
    if int(stimulus["total_access_count"]) * 4 != int(
        stimulus["total_logical_bytes_per_cta"]
    ):
        raise ValueError("v4.1 access bytes drifted")
    if int(stimulus["total_access_count"]) // int(
        stimulus["participating_threads"]
    ) != int(stimulus["max_accesses_per_thread"]):
        raise ValueError("v4.1 access rounds drifted")
    if case["memory_contract"]["allocation_bytes"] > OUTPUT_BUDGET_BYTES:
        raise ValueError("v4.1 case exceeds output budget")


def validate_v4_1_artifacts(artifacts: Mapping[str, Mapping[str, Any]]) -> None:
    if set(artifacts) != {"support_candidate", "confirmation", "sentinel"}:
        raise ValueError("v4.1 artifact set is incomplete")
    candidate = artifacts["support_candidate"]
    unsigned_candidate = {
        key: value for key, value in candidate.items() if key != "candidate_digest"
    }
    if candidate.get("candidate_digest") != stable_json_digest(unsigned_candidate):
        raise ValueError("v4.1 support candidate digest drifted")
    if len(candidate["regions"]) != 6:
        raise ValueError("v4.1 support candidate region count drifted")

    confirmation = artifacts["confirmation"]
    sentinel = artifacts["sentinel"]
    for manifest, role, expected_count in (
        (confirmation, "v4_1_confirmation", 60),
        (sentinel, "v4_1_environment_sentinel", 5),
    ):
        unsigned = {
            key: value for key, value in manifest.items() if key != "inventory_digest"
        }
        if manifest.get("inventory_digest") != stable_json_digest(unsigned):
            raise ValueError("v4.1 inventory digest drifted")
        if manifest.get("role") != role or manifest.get("case_count") != expected_count:
            raise ValueError("v4.1 inventory role or count drifted")
        ids = [case["case_id"] for case in manifest["cases"]]
        digests = [case["stimulus"]["stimulus_digest"] for case in manifest["cases"]]
        if len(ids) != len(set(ids)) or len(digests) != len(set(digests)):
            raise ValueError("v4.1 inventory contains duplicates")
        for case in manifest["cases"]:
            _validate_case(case, role)
        if manifest["support_candidate_digest"] != candidate["candidate_digest"]:
            raise ValueError("v4.1 manifest support candidate drifted")
        validate_program_contract(manifest)
        validate_frozen_model_pack(manifest, ROOT / OLD_PACK_PATH)
        validate_frozen_admission(manifest, ROOT / ADMISSION_PATH)

    assignments = Counter(
        case["execution_assignment"]["gpu_label"] for case in confirmation["cases"]
    )
    if assignments != Counter({"gpu_a": 30, "gpu_b": 30}):
        raise ValueError("v4.1 accuracy GPU assignment drifted")
    if any(
        match_support_candidate(candidate, case["stimulus"])[1] != "v4.1-confirmation"
        for case in confirmation["cases"]
    ):
        raise ValueError("v4.1 confirmation does not match its whole candidate cell")
    if any(
        match_support_candidate(candidate, case["stimulus"]) is not None
        for case in sentinel["cases"]
    ):
        raise ValueError("v4.1 sentinel unexpectedly expands product support")

    old = build_transfer_inventories()
    old_keys = {
        _physical_stimulus_key(case["stimulus"])
        for manifest in old.values()
        for case in manifest["cases"]
    }
    confirmation_keys = {
        _physical_stimulus_key(case["stimulus"]) for case in confirmation["cases"]
    }
    sentinel_keys = {
        _physical_stimulus_key(case["stimulus"]) for case in sentinel["cases"]
    }
    if (
        old_keys & confirmation_keys
        or old_keys & sentinel_keys
        or confirmation_keys & sentinel_keys
    ):
        raise ValueError("v4.1 physical stimuli overlap an earlier or sentinel set")

    p3 = old["p3_replacement"]
    newly_matched_p3 = [
        case
        for case in p3["cases"]
        if match_support_candidate(candidate, case["stimulus"])
        and not (
            128 <= int(case["stimulus"]["block_threads"]) <= 512
            and 1 <= int(case["stimulus"]["requested_resident_ctas_per_sm"]) <= 8
            and int(case["stimulus"]["max_accesses_per_thread"]) <= 512
        )
    ]
    if len(newly_matched_p3) != 60:
        raise ValueError(
            "v4.1 candidate does not recover exactly 60 P3 domain-outside cases"
        )

    owner_rows = confirmation["cost_owner_matrix"]["rows"]
    quantities = [row["quantity"] for row in owner_rows]
    if len(quantities) != len(set(quantities)) or len(quantities) != 6:
        raise ValueError("v4.1 cost-owner quantities are not unique and complete")
    if confirmation["cost_owner_matrix"] != sentinel["cost_owner_matrix"]:
        raise ValueError("v4.1 inventories disagree on cost ownership")


def build_v4_1_artifacts(root: Path = ROOT) -> dict[str, dict[str, Any]]:
    candidate = build_support_candidate(root)
    program = _program_contract(root)
    owners = _cost_owner_matrix()
    confirmation = _manifest(
        role="v4_1_confirmation",
        program=program,
        candidate=candidate,
        cases=_confirmation_cases(program["program_contract_digest"]),
        cost_owners=owners,
    )
    sentinel = _manifest(
        role="v4_1_environment_sentinel",
        program=program,
        candidate=candidate,
        cases=_sentinel_cases(program["program_contract_digest"]),
        cost_owners=owners,
    )
    artifacts = {
        "support_candidate": candidate,
        "confirmation": confirmation,
        "sentinel": sentinel,
    }
    validate_v4_1_artifacts(artifacts)
    return artifacts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    artifacts = build_v4_1_artifacts()
    names = {
        "support_candidate": "h200-direct-store-v4_1-support-candidate.json",
        "confirmation": "h200-direct-store-v4_1-confirmation.json",
        "sentinel": "h200-direct-store-v4_1-sentinel.json",
    }
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    for key, value in artifacts.items():
        (arguments.output_dir / names[key]).write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

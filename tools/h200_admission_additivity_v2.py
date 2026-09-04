"""Freeze the P3 v2 H200 admission/body additivity validation inventory."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_admission_split import OBSERVED_RESIDENCY_THREAD_PAIRS, TARGET
    from tools.tileops_cupti_validation import stable_json_digest
else:
    from h200_admission_split import OBSERVED_RESIDENCY_THREAD_PAIRS, TARGET
    from tileops_cupti_validation import stable_json_digest

PAYLOAD_BYTES = (2048, 16384, 65536)
POSITION_ROLES = (
    "one_third_wave",
    "exact_one_wave",
    "exact_three_waves",
    "three_and_two_thirds_waves",
)
WARMUP_REPETITIONS = 5
MEASUREMENT_REPETITIONS = 20
OUTPUT_BUDGET_BYTES = 32 * 1024**3
FREE_MEMORY_RESERVE_BYTES = 16 * 1024**3
BOOTSTRAP_REPETITIONS = 10_000
PRACTICAL_EQUIVALENCE_MARGIN = 0.125
WORK_COST_PROFILE_PATH = Path(
    "calibration_packs/h200-sm90a-1500mhz-work-v1/manifest.json"
)
ADAPTER_MODEL_SOURCE_PATH = Path("src/tilesight_for_tilelang")
CAPTURE_CUDA_SOURCE_PATH = Path(
    "experiments/drivers/h200_admission_additivity_v2_control.cu"
)
CAPTURE_RUNNER_PATH = Path("tools/run_h200_admission_additivity_v2.py")
ANALYZER_PATH = Path("tools/analyze_h200_admission_additivity_v2.py")


def _source_tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*.py") if path.is_file())
    if not files:
        raise ValueError("adapter model source tree is empty")
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        body = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(body).to_bytes(8, "big"))
        digest.update(body)
    return digest.hexdigest()


def _work_cost_profile_contract() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    body = (root / WORK_COST_PROFILE_PATH).read_bytes()
    profile = json.loads(body.decode("utf-8"))
    declared = profile.get("profile_digest")
    payload = {name: item for name, item in profile.items() if name != "profile_digest"}
    if declared != stable_json_digest(payload):
        raise ValueError("frozen work cost profile digest drifted")
    if profile.get("profile_id") != "h200-sm90a-1500mhz-work-v1":
        raise ValueError("frozen work cost profile ID drifted")
    return {
        "work_cost_profile_path": WORK_COST_PROFILE_PATH.as_posix(),
        "work_cost_profile_id": str(profile["profile_id"]),
        "work_cost_profile_digest": str(declared),
        "work_cost_profile_sha256": hashlib.sha256(body).hexdigest(),
    }


def _frozen_program_contract(root: Path) -> dict[str, str]:
    paths = {
        "capture_cuda_source": CAPTURE_CUDA_SOURCE_PATH,
        "capture_runner": CAPTURE_RUNNER_PATH,
        "analysis_program": ANALYZER_PATH,
    }
    result: dict[str, str] = {}
    for name, relative in paths.items():
        body = (root / relative).read_bytes()
        result[f"{name}_path"] = relative.as_posix()
        result[f"{name}_sha256"] = hashlib.sha256(body).hexdigest()
    return result


def _position_grids(residency: int) -> tuple[tuple[str, int], ...]:
    capacity = TARGET["sm_count"] * residency
    return (
        ("one_third_wave", 44 * residency),
        ("exact_one_wave", capacity),
        ("exact_three_waves", 3 * capacity),
        ("three_and_two_thirds_waves", 3 * capacity + 88 * residency),
    )


def _case(
    *,
    ordinal: int,
    pair_id: str,
    body: str,
    payload_bytes: int,
    position_role: str,
    residency: int,
    threads: int,
    active_ctas: int,
) -> dict[str, Any]:
    output_bytes_per_launch = active_ctas * payload_bytes
    pair_output_allocation_bytes = output_bytes_per_launch * (
        WARMUP_REPETITIONS + MEASUREMENT_REPETITIONS
    )
    case = {
        "schema_version": "h200-admission-additivity-case/v2",
        "case_id": f"validation.h200_admission_additivity_v2.{ordinal:04d}",
        "pair_id": pair_id,
        "role": "independent_validation_only",
        "position_role": position_role,
        "parameters": {
            "active_ctas": active_ctas,
            "body": body,
            "payload_bytes_per_cta": payload_bytes,
            "requested_resident_ctas_per_sm": residency,
            "threads_per_cta": threads,
        },
        "memory_contract": {
            "body_output_bytes_per_launch": (
                0 if body == "zero_semantic_work" else output_bytes_per_launch
            ),
            "pair_output_allocation_bytes": pair_output_allocation_bytes,
            "output_budget_bytes": OUTPUT_BUDGET_BYTES,
            "required_free_bytes": (
                pair_output_allocation_bytes + FREE_MEMORY_RESERVE_BYTES
            ),
        },
    }
    case["case_spec_digest"] = stable_json_digest(case)
    return case


def build_additivity_v2_manifest() -> dict[str, Any]:
    """Build the immutable inventory without reading P3 v2 CUPTI durations."""
    root = Path(__file__).resolve().parents[1]
    profile_contract = _work_cost_profile_contract()
    adapter_source_digest = _source_tree_sha256(root / ADAPTER_MODEL_SOURCE_PATH)
    program_contract = _frozen_program_contract(root)
    cases: list[dict[str, Any]] = []
    ordinal = 0
    for residency, threads in OBSERVED_RESIDENCY_THREAD_PAIRS:
        for position_role, active_ctas in _position_grids(residency):
            for payload_bytes in PAYLOAD_BYTES:
                payload_kib = payload_bytes // 1024
                pair_id = (
                    f"admission.additivity_v2.r{residency}.t{threads}."
                    f"g{active_ctas}.{position_role}.p{payload_kib}k"
                )
                for body in (
                    "zero_semantic_work",
                    f"coalesced_store_{payload_kib}k",
                ):
                    cases.append(
                        _case(
                            ordinal=ordinal,
                            pair_id=pair_id,
                            body=body,
                            payload_bytes=payload_bytes,
                            position_role=position_role,
                            residency=residency,
                            threads=threads,
                            active_ctas=active_ctas,
                        )
                    )
                    ordinal += 1

    max_allocation = max(
        item["memory_contract"]["pair_output_allocation_bytes"] for item in cases
    )
    manifest = {
        "schema_version": "h200-admission-additivity-split/v2",
        "role": "independent_admission_body_additivity_validation",
        "frozen_before_measurement": True,
        "target": TARGET,
        "source_contract": {
            "p3_v2_cupti_durations_read": False,
            "p3_v2_cases_used_for_fit": False,
            "retire_inventory_on_model_contract_change": True,
            "admission_model_revision": "h200-admission-capacity-wave/v2",
            "admission_confirmation_analysis_digest": (
                "10940ed51b68f86a51aa235f31960d8afa222a7df4b20e1146bf0ede5412bae8"
            ),
            "tilesight_revision": "c8be8db3e0230cb739effeae01fc65a5fd981561",
            "workload_component_id": "transfer.copy.fragment-global.v1",
            "work_cost_oracle": "TileLangWorkloadCostOracle",
            "work_cost_oracle_module": "tilesight_for_tilelang.lowering.costs",
            "adapter_model_source_path": ADAPTER_MODEL_SOURCE_PATH.as_posix(),
            "adapter_model_source_tree_sha256": adapter_source_digest,
            **program_contract,
            **profile_contract,
            "tilesight_entry": "model_native",
            "kernel_launch_s": 0,
            "host_dispatch_s": 0,
            "small_tile_adjustment": "neutral",
        },
        "design": {
            "observed_residency_thread_pairs": [
                {"resident_ctas_per_sm": residency, "threads_per_cta": threads}
                for residency, threads in OBSERVED_RESIDENCY_THREAD_PAIRS
            ],
            "payload_bytes_per_cta": list(PAYLOAD_BYTES),
            "position_roles": list(POSITION_ROLES),
            "position_formulas": {
                "one_third_wave": "44 * resident_ctas_per_sm",
                "exact_one_wave": "132 * resident_ctas_per_sm",
                "exact_three_waves": "396 * resident_ctas_per_sm",
                "three_and_two_thirds_waves": "484 * resident_ctas_per_sm",
            },
            "case_count": len(cases),
            "pair_count": len(cases) // 2,
        },
        "address_contract": {
            "element_dtype": "int32",
            "element_bytes": 4,
            "linear_formula": "i * threads_per_cta + threadIdx.x",
            "predicate": "linear < payload_bytes_per_cta / 4",
            "output_formula": (
                "launch_base_element + blockIdx.x * elements_per_cta + linear"
            ),
            "launch_base_alignment_bytes": 128,
            "cta_intervals_disjoint": True,
            "warmup_and_capture_launch_intervals_disjoint": True,
            "compiler_elision_guard": "value(blockIdx.x, threadIdx.x, i)",
        },
        "capture_contract": {
            "timing_source": "external_cupti_activity_timestamp",
            "cuda_events_used": False,
            "warmup_repetitions_per_body": WARMUP_REPETITIONS,
            "measurement_repetitions": MEASUREMENT_REPETITIONS,
            "raw_tuple": ["zero_activity_s", "nonzero_activity_s"],
            "counterbalanced_order": {
                "even_repetition": ["zero_semantic_work", "coalesced_store"],
                "odd_repetition": ["coalesced_store", "zero_semantic_work"],
            },
            "same_process_pair": True,
            "same_gpu_run_pair": True,
            "captured_launches_per_pair": 2 * MEASUREMENT_REPETITIONS,
        },
        "memory_contract": {
            "scope": "isolated_calibration_runner_only",
            "output_budget_bytes": OUTPUT_BUDGET_BYTES,
            "free_memory_reserve_bytes": FREE_MEMORY_RESERVE_BYTES,
            "preflight": "cuda_free_bytes >= allocation_bytes + reserve_bytes",
            "one_pair_allocation_live_at_a_time": True,
            "release_after_each_pair": True,
            "maximum_pair_output_allocation_bytes": max_allocation,
        },
        "statistical_contract": {
            "point_estimator": "median_middle_pair_average",
            "paired_interaction_residual_s": "N - Z - B",
            "product_prediction_residual_s": "N - A - B",
            "paired_signed_relative_error": "(Z + B - N) / N",
            "product_signed_relative_error": "(A + B - N) / N",
            "relative_error_denominator": "median_nonzero_activity_s",
            "positive_residual_meaning": "model_underprediction",
            "positive_signed_error_meaning": "model_overprediction",
            "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
            "bootstrap_seed_derivation": "first_64_bits_of_inventory_digest",
            "configuration_weights": "fixed_equal_weights_no_configuration_resampling",
            "paired_bootstrap": "joint_resample_of_20_raw_zero_nonzero_tuples",
            "product_bootstrap": "resample_20_raw_nonzero_values_only",
            "model_values_in_bootstrap": "A_and_B_fixed",
            "confidence_interval": {
                "kind": "percentile",
                "lower_quantile": 0.025,
                "upper_quantile": 0.975,
                "quantile_algorithm": "type_7_linear_interpolation",
            },
        },
        "gate_contract": {
            "point_max_absolute_relative_error": 0.25,
            "domain_max_absolute_relative_error": 0.25,
            "payload_max_absolute_relative_error": 0.25,
            "practical_equivalence_margin": PRACTICAL_EQUIVALENCE_MARGIN,
            "aggregate_product_median_ci_wholly_inside_margin": True,
            "per_payload_product_median_ci_wholly_inside_margin": True,
            "aggregate_paired_median_ci_wholly_inside_margin": True,
            "per_payload_paired_median_ci_wholly_inside_margin": True,
            "unknown_domain_policy": "fail_closed",
            "evidence_mismatch_policy": "fail_closed",
        },
        "cases": cases,
        "case_count": len(cases),
        "pair_count": len(cases) // 2,
    }
    manifest["inventory_digest"] = stable_json_digest(manifest)
    return manifest


def validate_additivity_v2_manifest(value: Mapping[str, Any]) -> None:
    """Reject any drift from the reviewed, pre-measurement inventory."""
    expected = build_additivity_v2_manifest()
    if value != expected:
        raise ValueError("H200 admission additivity v2 manifest drifted")


def validate_frozen_additivity_v2_manifest(value: Mapping[str, Any]) -> None:
    """Validate historical evidence without rebinding it to the current HEAD."""

    if value.get("schema_version") != "h200-admission-additivity-split/v2":
        raise ValueError("unexpected historical additivity schema")
    if value.get("frozen_before_measurement") is not True:
        raise ValueError("historical additivity manifest was not frozen")
    source = value.get("source_contract")
    if (
        not isinstance(source, Mapping)
        or source.get("retire_inventory_on_model_contract_change") is not True
    ):
        raise ValueError("historical additivity retirement policy is missing")
    cases = value.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("historical additivity cases are missing")
    ids: list[str] = []
    for case in cases:
        if not isinstance(case, Mapping):
            raise TypeError("historical additivity case is not an object")
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError("historical additivity case ID is invalid")
        ids.append(case_id)
        payload = {key: item for key, item in case.items() if key != "case_spec_digest"}
        if case.get("case_spec_digest") != stable_json_digest(payload):
            raise ValueError(f"historical additivity case drifted: {case_id}")
    if len(ids) != len(set(ids)) or value.get("case_count") != len(cases):
        raise ValueError("historical additivity case inventory is inconsistent")
    payload = {key: item for key, item in value.items() if key != "inventory_digest"}
    if value.get("inventory_digest") != stable_json_digest(payload):
        raise ValueError("historical additivity inventory digest drifted")


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    artifact = build_additivity_v2_manifest()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.h200_admission_additivity_v2 import (
    BOOTSTRAP_REPETITIONS,
    FREE_MEMORY_RESERVE_BYTES,
    MEASUREMENT_REPETITIONS,
    OUTPUT_BUDGET_BYTES,
    PAYLOAD_BYTES,
    build_additivity_v2_manifest,
    validate_additivity_v2_manifest,
    validate_frozen_additivity_v2_manifest,
)
from tools.h200_admission_split import OBSERVED_RESIDENCY_THREAD_PAIRS


def test_additivity_v2_inventory_is_complete_and_paired() -> None:
    manifest = build_additivity_v2_manifest()
    validate_additivity_v2_manifest(manifest)

    assert manifest["case_count"] == len(manifest["cases"]) == 408
    assert manifest["pair_count"] == 204
    assert manifest["design"]["pair_count"] == 204
    pairs: dict[str, list[dict[str, object]]] = {}
    for case in manifest["cases"]:
        pairs.setdefault(case["pair_id"], []).append(case)
    assert len(pairs) == 204
    for pair in pairs.values():
        assert len(pair) == 2
        parameters = [item["parameters"] for item in pair]
        assert {item["body"] for item in parameters} == {
            "zero_semantic_work",
            f"coalesced_store_{parameters[0]['payload_bytes_per_cta'] // 1024}k",
        }
        assert len(
            {
                (
                    item["active_ctas"],
                    item["payload_bytes_per_cta"],
                    item["requested_resident_ctas_per_sm"],
                    item["threads_per_cta"],
                )
                for item in parameters
            }
        ) == 1


def test_additivity_v2_inventory_covers_all_domains_positions_and_payloads() -> None:
    manifest = build_additivity_v2_manifest()
    nonzero = [
        item
        for item in manifest["cases"]
        if item["parameters"]["body"] != "zero_semantic_work"
    ]
    assert {
        (
            item["parameters"]["requested_resident_ctas_per_sm"],
            item["parameters"]["threads_per_cta"],
        )
        for item in nonzero
    } == set(OBSERVED_RESIDENCY_THREAD_PAIRS)
    assert {item["parameters"]["payload_bytes_per_cta"] for item in nonzero} == set(
        PAYLOAD_BYTES
    )
    assert {item["position_role"] for item in nonzero} == {
        "one_third_wave",
        "exact_one_wave",
        "exact_three_waves",
        "three_and_two_thirds_waves",
    }


def test_additivity_v2_maximum_allocation_and_budget_are_exact() -> None:
    manifest = build_additivity_v2_manifest()
    expected = 15_488 * 65_536 * 25
    assert expected == 25_375_539_200
    assert manifest["memory_contract"]["maximum_pair_output_allocation_bytes"] == expected
    assert expected < OUTPUT_BUDGET_BYTES
    assert manifest["memory_contract"]["free_memory_reserve_bytes"] == (
        FREE_MEMORY_RESERVE_BYTES
    )
    assert max(
        item["memory_contract"]["required_free_bytes"]
        for item in manifest["cases"]
    ) == expected + FREE_MEMORY_RESERVE_BYTES


def test_additivity_v2_freezes_address_capture_and_statistics() -> None:
    manifest = build_additivity_v2_manifest()
    assert manifest["address_contract"] == {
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
    }
    assert manifest["capture_contract"]["measurement_repetitions"] == (
        MEASUREMENT_REPETITIONS
    )
    assert manifest["capture_contract"]["captured_launches_per_pair"] == 40
    statistics = manifest["statistical_contract"]
    assert statistics["bootstrap_repetitions"] == BOOTSTRAP_REPETITIONS
    assert statistics["paired_signed_relative_error"] == "(Z + B - N) / N"
    assert statistics["product_signed_relative_error"] == "(A + B - N) / N"
    assert statistics["confidence_interval"]["quantile_algorithm"] == (
        "type_7_linear_interpolation"
    )
    source = manifest["source_contract"]
    assert source["workload_component_id"] == "transfer.copy.fragment-global.v1"
    assert source["work_cost_profile_id"] == "h200-sm90a-1500mhz-work-v1"
    assert source["work_cost_profile_digest"] == (
        "60c104a0f6ec0fd4dda28c13d41c484f3ffdfdb87f38ba61598e1ec899c2d8ef"
    )
    assert source["work_cost_profile_sha256"] == (
        "be375a08fbaafe0dfb7ef3aed9846065fe9db7aaa9d633aef562554ff8fc4cff"
    )
    assert source["work_cost_oracle_module"] == (
        "tilesight_for_tilelang.lowering.costs"
    )
    assert source["adapter_model_source_path"] == "src/tilesight_for_tilelang"
    assert len(source["adapter_model_source_tree_sha256"]) == 64
    assert source["capture_cuda_source_path"] == (
        "experiments/drivers/h200_admission_additivity_v2_control.cu"
    )
    assert source["capture_runner_path"] == (
        "tools/run_h200_admission_additivity_v2.py"
    )
    assert source["analysis_program_path"] == (
        "tools/analyze_h200_admission_additivity_v2.py"
    )
    assert len(source["capture_cuda_source_sha256"]) == 64
    assert len(source["capture_runner_sha256"]) == 64
    assert len(source["analysis_program_sha256"]) == 64


def test_additivity_v2_manifest_rejects_drift() -> None:
    changed = copy.deepcopy(build_additivity_v2_manifest())
    changed["gate_contract"]["practical_equivalence_margin"] = 0.15
    with pytest.raises(ValueError, match="manifest drifted"):
        validate_additivity_v2_manifest(changed)


def test_recorded_additivity_v2_manifest_is_immutable_historical_evidence() -> None:
    root = Path(__file__).resolve().parents[1]
    recorded = json.loads(
        (root / "docs/manifests/h200-admission-additivity-split-v2.json").read_text(
            encoding="utf-8"
        )
    )
    validate_frozen_additivity_v2_manifest(recorded)
    current = build_additivity_v2_manifest()
    if recorded != current:
        assert recorded["source_contract"]["retire_inventory_on_model_contract_change"]
        with pytest.raises(ValueError, match="manifest drifted"):
            validate_additivity_v2_manifest(recorded)

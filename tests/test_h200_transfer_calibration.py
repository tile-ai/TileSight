from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.analyze_h200_transfer_calibration import summarize_raw_pairs
from tools.analyze_h200_transfer_holdout import predict_holdout_body_s
from tools.fit_h200_transfer_calibration import fit_transfer_model
from tools.h200_transfer_calibration_contract import (
    expected_trace_order,
    validate_driver_metadata,
    verify_source_and_sass,
)
from tools.h200_transfer_calibration_inventory import (
    FIT_ALLOWED,
    ROLES,
    build_transfer_inventories,
    validate_transfer_inventory_suite,
)
from tools.tileops_cupti_validation import file_sha256, stable_json_digest


@pytest.fixture(scope="module")
def inventories() -> dict[str, dict[str, object]]:
    return build_transfer_inventories()


def test_transfer_inventories_have_disjoint_acceptance_stimuli(
    inventories: dict[str, dict[str, object]],
) -> None:
    validate_transfer_inventory_suite(inventories)
    sets = {
        role: {case["stimulus"]["stimulus_digest"] for case in manifest["cases"]}
        for role, manifest in inventories.items()
    }
    for index, left in enumerate(ROLES):
        for right in ROLES[index + 1 :]:
            assert sets[left].isdisjoint(sets[right])


def test_only_calibration_role_may_fit(
    inventories: dict[str, dict[str, object]],
) -> None:
    assert {
        role: manifest["fit_allowed"] for role, manifest in inventories.items()
    } == FIT_ALLOWED
    for role, manifest in inventories.items():
        assert {case["fit_allowed"] for case in manifest["cases"]} == {
            FIT_ALLOWED[role]
        }


def test_transfer_inventories_share_one_program_contract(
    inventories: dict[str, dict[str, object]],
) -> None:
    digests = {
        manifest["program_contract"]["program_contract_digest"]
        for manifest in inventories.values()
    }
    files = {
        json.dumps(manifest["program_contract"]["files"], sort_keys=True)
        for manifest in inventories.values()
    }
    assert len(digests) == 1
    assert len(files) == 1


def test_recorded_transfer_inventory_suite_matches_builder(
    inventories: dict[str, dict[str, object]],
) -> None:
    root = Path(__file__).resolve().parents[1]
    recorded = {
        role: json.loads(
            (root / "docs/manifests" / f"h200-transfer-{role}.json").read_text(
                encoding="utf-8"
            )
        )
        for role in ROLES
    }
    assert recorded == inventories


def test_calibration_design_is_full_rank_and_has_same_byte_controls(
    inventories: dict[str, dict[str, object]],
) -> None:
    design = inventories["calibration"]["design_evidence"]
    assert design["matrix_rank"] == design["required_rank"] == 7
    assert design["same_byte_orthogonal_control_values"]
    purposes = {case["purpose"] for case in inventories["calibration"]["cases"]}
    assert purposes == {"completion_surface", "service_surface"}
    completion = [
        case["stimulus"]
        for case in inventories["calibration"]["cases"]
        if case["purpose"] == "completion_surface"
    ]
    assert {item["participating_threads"] for item in completion} == {
        8,
        32,
        64,
        128,
        256,
        512,
    }
    assert {item["semantic_access_bytes"] for item in completion} == {4, 8, 16}
    assert {item["max_accesses_per_thread"] for item in completion} == {
        1,
        2,
        4,
        8,
        32,
        128,
        512,
    }


def test_p3_replacement_recreates_204_stimuli_without_old_measurements(
    inventories: dict[str, dict[str, object]],
) -> None:
    manifest = inventories["p3_replacement"]
    assert manifest["case_count"] == 204
    forbidden_case_fields = {
        "zero_measurement",
        "store_measurement",
        "raw_observation_tuples",
        "measured_s",
    }
    assert all(forbidden_case_fields.isdisjoint(case) for case in manifest["cases"])
    assert manifest["selection_contract"]["existing_p3_v2_durations_read"] is False


def test_dataset_role_is_not_part_of_stimulus_identity(
    inventories: dict[str, dict[str, object]],
) -> None:
    for manifest in inventories.values():
        for case in manifest["cases"]:
            stimulus = case["stimulus"]
            assert "role" not in stimulus
            assert "fit_allowed" not in stimulus
            assert "case_id" not in stimulus


def test_transfer_inventory_rejects_tampering(
    inventories: dict[str, dict[str, object]],
) -> None:
    changed = copy.deepcopy(inventories)
    changed["holdout"]["cases"][0]["stimulus"]["grid_ctas"] += 1
    with pytest.raises(ValueError, match="case digest drifted"):
        validate_transfer_inventory_suite(changed)


def test_transfer_source_and_sass_verifier_accepts_declared_stores() -> None:
    root = Path(__file__).resolve().parents[1]
    source = root / "experiments/drivers/h200_transfer_calibration_control.cu"
    source_text = source.read_text(encoding="utf-8")
    sass = """
 Function : h200_transfer_store_16b
 /*0000*/ STG.E.128 desc[UR10][R2.64], R4 ;
 Function : h200_transfer_store_8b
 /*0000*/ STG.E.64 desc[UR10][R2.64], R6 ;
 Function : h200_transfer_store_4b
 /*0000*/ STG.E desc[UR10][R2.64], R7 ;
 Function : h200_transfer_zero_work
 /*0000*/ MOV R1, RZ ;
 """
    evidence = verify_source_and_sass(source_text, sass)
    assert evidence["source_lane_major_formula_verified"] is True
    assert set(evidence["store_sass_facts"]) == {"4", "8", "16"}


def test_transfer_source_and_sass_verifier_rejects_zero_data_access() -> None:
    root = Path(__file__).resolve().parents[1]
    source_text = (
        root / "experiments/drivers/h200_transfer_calibration_control.cu"
    ).read_text(encoding="utf-8")
    sass = """
 Function : h200_transfer_store_16b
 STG.E.128 desc[UR10][R2.64], R4 ;
 Function : h200_transfer_store_8b
 STG.E.64 desc[UR10][R2.64], R6 ;
 Function : h200_transfer_store_4b
 STG.E desc[UR10][R2.64], R7 ;
 Function : h200_transfer_zero_work
 LDG.E R0, desc[UR4][R2.64] ;
 """
    with pytest.raises(ValueError, match="zero-work SASS"):
        verify_source_and_sass(source_text, sass)


def test_metadata_contract_uses_participating_thread_rounds(
    inventories: dict[str, dict[str, object]],
) -> None:
    manifest = inventories["calibration"]
    case = next(
        case
        for case in manifest["cases"]
        if case["stimulus"]["participating_threads"] == 8
        and case["stimulus"]["max_accesses_per_thread"] == 8
    )
    stimulus = case["stimulus"]
    capture = manifest["capture_contract"]
    memory = manifest["memory_contract"]
    launch_bytes = stimulus["grid_ctas"] * stimulus["total_logical_bytes_per_cta"]
    pitch = (launch_bytes + 127) // 128 * 128
    count = capture["warmup_repetitions_per_body"] + capture["measurement_repetitions"]
    metadata = {
        "schema_version": "h200-transfer-control/v1",
        "allocation_bytes": pitch * count,
        "block_threads": stimulus["block_threads"],
        "captured_launches_per_body": capture["measurement_repetitions"],
        "cuda_events_used": False,
        "dynamic_shared_bytes_per_cta": 0,
        "free_memory_before_bytes": pitch * count + memory["free_memory_reserve_bytes"],
        "free_memory_after_release_bytes": memory["free_memory_reserve_bytes"],
        "free_memory_reserve_bytes": memory["free_memory_reserve_bytes"],
        "gpu_name": manifest["target"]["gpu"],
        "grid_ctas": stimulus["grid_ctas"],
        "intervals_disjoint": True,
        "launch_base_alignment_bytes": 128,
        "launch_base_offsets_bytes": [index * pitch for index in range(count)],
        "launch_pitch_bytes": pitch,
        "max_accesses_per_thread": 8,
        "measurement_repetitions": capture["measurement_repetitions"],
        "observed_store_resident_ctas_per_sm": stimulus[
            "requested_resident_ctas_per_sm"
        ],
        "observed_zero_resident_ctas_per_sm": stimulus[
            "requested_resident_ctas_per_sm"
        ],
        "output_budget_bytes": memory["output_budget_bytes"],
        "output_released": True,
        "participating_threads": 8,
        "requested_resident_ctas_per_sm": stimulus["requested_resident_ctas_per_sm"],
        "semantic_access_bytes": stimulus["semantic_access_bytes"],
        "sm_count": manifest["target"]["sm_count"],
        "store_symbol": f"h200_transfer_store_{stimulus['semantic_access_bytes']}b",
        "timing_source": "external CUPTI activity",
        "total_access_count": stimulus["total_access_count"],
        "total_logical_bytes_per_cta": stimulus["total_logical_bytes_per_cta"],
        "warmup_launches_per_body": capture["warmup_repetitions_per_body"],
        "zero_symbol": "h200_transfer_zero_work",
    }
    validate_driver_metadata(
        metadata,
        stimulus=stimulus,
        capture_contract=capture,
        memory_contract=memory,
        target=manifest["target"],
    )


def test_counterbalanced_trace_order() -> None:
    assert expected_trace_order(4, "store") == [
        "h200_transfer_zero_work",
        "store",
        "store",
        "h200_transfer_zero_work",
        "h200_transfer_zero_work",
        "store",
        "store",
        "h200_transfer_zero_work",
    ]


def test_transfer_pair_summary_uses_paired_differences() -> None:
    summary = summarize_raw_pairs(
        [
            {"repetition": 0, "zero_activity_s": 1.0, "store_activity_s": 3.0},
            {"repetition": 1, "zero_activity_s": 10.0, "store_activity_s": 11.0},
            {"repetition": 2, "zero_activity_s": 2.0, "store_activity_s": 6.0},
        ]
    )
    assert summary["paired_delta_median_s"] == 2.0
    assert summary["difference_of_medians_s"] == 4.0
    assert summary["raw_paired_delta_s"] == [2.0, 1.0, 4.0]


def test_transfer_pair_summary_rejects_noncontiguous_repetitions() -> None:
    with pytest.raises(ValueError, match="not contiguous"):
        summarize_raw_pairs(
            [
                {
                    "repetition": 1,
                    "zero_activity_s": 1.0,
                    "store_activity_s": 2.0,
                }
            ]
        )


def _synthetic_calibration_observations() -> dict[str, object]:
    manifest = build_transfer_inventories()["calibration"]
    rows: list[dict[str, object]] = []
    per_sm = {1: 42e9, 2: 77e9, 4: 70e9, 8: 85e9}
    for case in manifest["cases"]:
        stimulus = case["stimulus"]
        residency = stimulus["requested_resident_ctas_per_sm"]
        active_slots = min(stimulus["grid_ctas"], 132 * residency)
        active_sms = min(132, (active_slots + residency - 1) // residency)
        warps = (stimulus["participating_threads"] + 31) // 32
        local_s = (
            183 + 39 * stimulus["max_accesses_per_thread"] + 8 * warps
        ) / 1_500_000_000
        launch_bytes = (
            stimulus["grid_ctas"] * stimulus["total_logical_bytes_per_cta"]
        )
        service_s = launch_bytes / min(4.15e12, active_sms * per_sm[residency])
        observed_s = max(local_s, service_s)
        if (
            case["purpose"] == "service_surface"
            and stimulus["total_logical_bytes_per_cta"] == 2048
        ):
            observed_s = max(local_s, service_s * 0.2)
        rows.append(
            {
                "case_id": case["case_id"],
                "purpose": case["purpose"],
                "stimulus": stimulus,
                "launch_logical_bytes": launch_bytes,
                "derived_context": {"active_warps_per_cta": warps},
                "summary": {"paired_delta_median_s": observed_s},
            }
        )
    artifact: dict[str, object] = {
        "schema_version": "h200-transfer-calibration-observations/v1",
        "selection_or_fit_performed": False,
        "holdout_or_p3_read": False,
        "inventory_digest": manifest["inventory_digest"],
        "program_contract_digest": manifest["program_contract"][
            "program_contract_digest"
        ],
        "compilation_digest": "synthetic-compilation",
        "run_identity_digest": "synthetic-run",
        "gpu_uuid": "GPU-synthetic",
        "analyzer_source_sha256": file_sha256(
            Path("tools/analyze_h200_transfer_calibration.py")
        ),
        "case_count": len(rows),
        "observation_count": len(rows) * 20,
        "rows": rows,
    }
    artifact["artifact_digest"] = stable_json_digest(artifact)
    return artifact


def test_transfer_fitter_uses_calibration_only_and_separates_deferred_service() -> None:
    pack, report = fit_transfer_model(_synthetic_calibration_observations())
    assert pack["validity"]["product_installation_allowed"] is False
    assert pack["validity"]["next_gate"] == "one_shot_holdout"
    assert pack["resource_service"]["completion_relation"] == "deferred"
    assert report["holdout_or_p3_read"] is False
    assert report["local_completion_fit"]["over_25_percent_count"] == 0
    assert report["service_hypothesis"][
        "universal_blocking_hypothesis_rejected"
    ] is True


def test_transfer_fitter_rejects_noncalibration_artifact() -> None:
    observations = _synthetic_calibration_observations()
    observations["holdout_or_p3_read"] = True
    observations["artifact_digest"] = stable_json_digest(
        {key: value for key, value in observations.items() if key != "artifact_digest"}
    )
    with pytest.raises(ValueError, match="holdout or P3"):
        fit_transfer_model(observations)


def test_transfer_holdout_projection_interpolates_residency_and_keeps_service() -> None:
    pack, _report = fit_transfer_model(_synthetic_calibration_observations())
    stimulus = next(
        case["stimulus"]
        for case in build_transfer_inventories()["holdout"]["cases"]
        if case["stimulus"]["requested_resident_ctas_per_sm"] == 3
    )
    projection = predict_holdout_body_s(stimulus, pack)
    left = pack["resource_service"][
        "per_sm_bandwidth_bytes_per_s_by_residency"
    ]["2"]
    right = pack["resource_service"][
        "per_sm_bandwidth_bytes_per_s_by_residency"
    ]["4"]
    assert projection["interpolated_per_sm_bandwidth_bytes_per_s"] == pytest.approx(
        (left + right) / 2
    )
    assert projection["predicted_body_s"] > 0
    assert projection["wave_records"]


def test_transfer_holdout_projection_rejects_out_of_domain_width() -> None:
    pack, _report = fit_transfer_model(_synthetic_calibration_observations())
    stimulus = copy.deepcopy(
        build_transfer_inventories()["holdout"]["cases"][0]["stimulus"]
    )
    stimulus["semantic_access_bytes"] = 32
    with pytest.raises(ValueError, match="semantic_access_bytes"):
        predict_holdout_body_s(stimulus, pack)

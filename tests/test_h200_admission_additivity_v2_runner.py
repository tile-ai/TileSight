from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.h200_admission_additivity_v2 import build_additivity_v2_manifest
from tools.run_h200_admission_additivity_v2 import (
    STORE_SYMBOLS,
    ZERO_SYMBOL,
    _expected_order,
    _pairs,
    _partition_pairs,
    _same_physical_launch,
    _validate_metadata,
    _validate_resumed_result,
    _validate_target_arguments,
)
from tools.tileops_cupti_validation import file_sha256, stable_json_digest


def test_runner_groups_and_partitions_whole_payload_specific_pairs() -> None:
    manifest = build_additivity_v2_manifest()
    pairs = _pairs(manifest["cases"])
    partitions = [
        _partition_pairs(pairs, partition_count=3, partition_index=index)
        for index in range(3)
    ]
    identities = [{item["pair_id"] for item in part} for part in partitions]
    assert len(pairs) == 204
    assert set().union(*identities) == {item["pair_id"] for item in pairs}
    assert not identities[0].intersection(identities[1], identities[2])
    assert not identities[1].intersection(identities[2])
    assert all(item["zero"]["parameters"]["body"] == "zero_semantic_work" for item in pairs)
    assert all(item["nonzero"]["parameters"]["body"].startswith("coalesced_store_") for item in pairs)


def test_runner_rejects_bad_partition_and_incomplete_pair() -> None:
    manifest = build_additivity_v2_manifest()
    pairs = _pairs(manifest["cases"])
    with pytest.raises(ValueError, match="positive"):
        _partition_pairs(pairs, partition_count=0, partition_index=0)
    with pytest.raises(ValueError, match="outside"):
        _partition_pairs(pairs, partition_count=2, partition_index=2)
    with pytest.raises(ValueError, match="incomplete"):
        _pairs(manifest["cases"][:-1])


def test_expected_trace_order_is_counterbalanced() -> None:
    store = STORE_SYMBOLS[2048]
    assert _expected_order(4, store) == [
        ZERO_SYMBOL,
        store,
        store,
        ZERO_SYMBOL,
        ZERO_SYMBOL,
        store,
        store,
        ZERO_SYMBOL,
    ]


def _valid_metadata(manifest: dict, parameters: dict) -> dict:
    capture = manifest["capture_contract"]
    memory = manifest["memory_contract"]
    output_per_launch = parameters["active_ctas"] * parameters["payload_bytes_per_cta"]
    launches = capture["warmup_repetitions_per_body"] + capture["measurement_repetitions"]
    allocation = output_per_launch * launches
    return {
        "schema_version": "h200-admission-additivity-control/v2",
        "allocation_bytes": allocation,
        "captured_launches_per_body": capture["measurement_repetitions"],
        "counterbalanced_order": "even:zero-store;odd:store-zero",
        "cuda_events_used": False,
        "dynamic_shared_bytes_per_cta": 1024,
        "free_memory_before_bytes": allocation + memory["free_memory_reserve_bytes"],
        "free_memory_after_release_bytes": memory["free_memory_reserve_bytes"],
        "free_memory_reserve_bytes": memory["free_memory_reserve_bytes"],
        "gpu_name": manifest["target"]["gpu"],
        "grid_ctas": parameters["active_ctas"],
        "intervals_disjoint": True,
        "launch_base_alignment_bytes": 128,
        "launch_base_offsets_bytes": [index * output_per_launch for index in range(launches)],
        "measurement_repetitions": capture["measurement_repetitions"],
        "observed_store_resident_ctas_per_sm": parameters[
            "requested_resident_ctas_per_sm"
        ],
        "observed_zero_resident_ctas_per_sm": parameters[
            "requested_resident_ctas_per_sm"
        ],
        "output_budget_bytes": memory["output_budget_bytes"],
        "output_released": True,
        "payload_bytes_per_cta": parameters["payload_bytes_per_cta"],
        "requested_resident_ctas_per_sm": parameters[
            "requested_resident_ctas_per_sm"
        ],
        "same_dynamic_shared_bytes": True,
        "sm_count": manifest["target"]["sm_count"],
        "store_symbol": STORE_SYMBOLS[parameters["payload_bytes_per_cta"]],
        "threads_per_cta": parameters["threads_per_cta"],
        "timing_source": "external CUPTI activity",
        "warmup_launches_per_body": capture["warmup_repetitions_per_body"],
        "zero_symbol": ZERO_SYMBOL,
    }


def test_driver_metadata_validator_enforces_budget_offsets_and_release() -> None:
    manifest = build_additivity_v2_manifest()
    pair = _pairs(manifest["cases"])[-1]
    parameters = pair["nonzero"]["parameters"]
    metadata = _valid_metadata(manifest, parameters)
    _validate_metadata(metadata, parameters=parameters, manifest=manifest)

    for field, value, message in (
        ("output_released", False, "output_released"),
        ("intervals_disjoint", False, "intervals_disjoint"),
        ("launch_base_offsets_bytes", [0], "launch_base_offsets_bytes"),
    ):
        changed = copy.deepcopy(metadata)
        changed[field] = value
        with pytest.raises(ValueError, match=message):
            _validate_metadata(changed, parameters=parameters, manifest=manifest)


def test_same_physical_launch_ignores_register_count_but_not_geometry() -> None:
    zero = {
        "GrdX": "132",
        "GrdY": "1",
        "GrdZ": "1",
        "BlkX": "128",
        "BlkY": "1",
        "BlkZ": "1",
        "Reg/Trd": "8",
        "StcSMem (MB)": "0",
        "DymSMem (MB)": "0.1",
    }
    store = {**zero, "Reg/Trd": "16"}
    assert _same_physical_launch(zero, store)
    store["DymSMem (MB)"] = "0.2"
    assert not _same_physical_launch(zero, store)


def test_resume_result_must_be_comparable_and_raw_artifact_bound(tmp_path: Path) -> None:
    manifest = build_additivity_v2_manifest()
    pair = _pairs(manifest["cases"])[0]
    artifact_names = {
        "nsys_report": "capture.nsys-rep",
        "metadata": "metadata.json",
        "summary": "kernel-summary.csv",
        "trace": "kernel-trace.csv",
        "gpu_monitor": "gpu-monitor.json",
    }
    for role, filename in artifact_names.items():
        (tmp_path / filename).write_text(role, encoding="utf-8")
    value = {
        "schema_version": "h200-admission-additivity-result/v2",
        "status": "comparable",
        "pair_id": pair["pair_id"],
        "run_identity_digest": "run",
        "body_cases": {
            name: {
                "case_id": pair[name]["case_id"],
                "case_spec_digest": pair[name]["case_spec_digest"],
            }
            for name in ("zero", "nonzero")
        },
        "parameters": pair["nonzero"]["parameters"],
        "compiled_symbols": {
            "zero": ZERO_SYMBOL,
            "nonzero": STORE_SYMBOLS[
                pair["nonzero"]["parameters"]["payload_bytes_per_cta"]
            ],
        },
        "zero_measurement": {"instances": 20, "durations_s": [1.0e-6] * 20},
        "nonzero_measurement": {"instances": 20, "durations_s": [2.0e-6] * 20},
        "raw_observation_tuples": [
            {
                "repetition": index,
                "zero_activity_s": 1.0e-6,
                "nonzero_activity_s": 2.0e-6,
            }
            for index in range(20)
        ],
        "artifact_sha256": {
            role: file_sha256(tmp_path / filename)
            for role, filename in artifact_names.items()
        },
    }
    value["result_digest"] = stable_json_digest(value)
    _validate_resumed_result(
        value,
        pair=pair,
        pair_dir=tmp_path,
        run_identity_digest="run",
        measurement_repetitions=20,
    )

    changed = copy.deepcopy(value)
    changed["status"] = "failed"
    changed["result_digest"] = stable_json_digest(
        {name: item for name, item in changed.items() if name != "result_digest"}
    )
    with pytest.raises(ValueError, match="not comparable"):
        _validate_resumed_result(
            changed,
            pair=pair,
            pair_dir=tmp_path,
            run_identity_digest="run",
            measurement_repetitions=20,
        )

    changed = copy.deepcopy(value)
    changed["result_digest"] = "0" * 64
    with pytest.raises(ValueError, match="digest drifted"):
        _validate_resumed_result(
            changed,
            pair=pair,
            pair_dir=tmp_path,
            run_identity_digest="run",
            measurement_repetitions=20,
        )

    (tmp_path / "kernel-trace.csv").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="raw artifact differs: trace"):
        _validate_resumed_result(
            value,
            pair=pair,
            pair_dir=tmp_path,
            run_identity_digest="run",
            measurement_repetitions=20,
        )


def test_runner_requires_manifest_target_clocks() -> None:
    manifest = build_additivity_v2_manifest()
    arguments = SimpleNamespace(
        expected_sm_clock_mhz=1500,
        expected_memory_clock_mhz=3201,
    )
    _validate_target_arguments(arguments, manifest)
    arguments.expected_sm_clock_mhz = 1499
    with pytest.raises(ValueError, match="SM clock"):
        _validate_target_arguments(arguments, manifest)


def test_cuda_driver_contains_frozen_lane_major_formula_and_no_event_timing() -> None:
    root = Path(__file__).resolve().parents[1]
    source = (
        root / "experiments/drivers/h200_admission_additivity_v2_control.cu"
    ).read_text(encoding="utf-8")
    assert "linear = i * blockDim.x + threadIdx.x" in source
    assert "linear >= kElementsPerCta" in source
    assert "blockIdx.x) * kElementsPerCta" in source
    assert "cudaProfilerStart" in source and "cudaProfilerStop" in source
    assert "cudaEvent" not in source

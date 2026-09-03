from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))

from analyze_tileops_model_cupti_baseline import (
    _cross_request_phase_contexts,
    _flat_rows,
    _issue_code,
    _load_observations,
    _markdown,
    _selected_timings,
    build_analysis,
    verify_analysis_artifact_contract,
)
from run_tileops_model_cupti_validation import _verify_environment_manifest
from summarize_tileops_model_cupti_validation import _merge_override_run
from tileops_cupti_pytest_plugin import (
    _capture_count,
    _cuda_kernel_symbols,
    _tensor_bytes,
)


def test_baseline_analysis_loads_batched_model_shards(tmp_path: Path) -> None:
    _write(
        tmp_path / "index.json",
        json.dumps({"shards": [{"output": "shard.json"}]}),
    )
    _write(
        tmp_path / "shard.json",
        json.dumps(
            {
                "profile_observations": [
                    {"kernel_class": "module.First"},
                    {"kernel_class": "module.Second"},
                ]
            }
        ),
    )

    observations = _load_observations(tmp_path)

    assert set(observations) == {"module.First", "module.Second"}
from tileops_cupti_validation import (
    assign_input_size_terciles,
    compare_model_to_cupti,
    duration_band,
    full_native_model_time,
    read_cupti_kernel_statistics,
    seal_result_payload,
    stable_json_digest,
    validate_measurement_evidence_identity,
    validate_prediction_identity,
    validate_stable_workload_identity,
    validation_case_identity,
    verify_result_payload,
)


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _sealed_identity(payload: dict[str, object]) -> dict[str, object]:
    return {**payload, "identity_digest": stable_json_digest(payload)}


def _stable_workload_identity() -> dict[str, object]:
    return _sealed_identity(
        {
            "schema_version": "stable-tileops-workload-identity/v2",
            "kernel_class": "module.Kernel",
            "test_id": "test_x",
            "resolved_specialization": {},
            "kernel_config": {"threads": 256},
            "call_arguments": {
                "positional": [
                    {
                        "kind": "tensor",
                        "shape": [4096],
                        "dtype": "float16",
                        "device": "cuda:0",
                    }
                ],
                "keyword": {},
            },
            "semantic_entry_identity": {
                "provider_status": "single",
                "concrete_specialization_status": "complete",
                "entry_id": "tke1:" + "1" * 64,
                "concrete_specialization_id": "tks1:" + "2" * 64,
            },
            "gpu_target": {
                "architecture": "sm_90a",
                "device_class": "NVIDIA H200",
            },
        }
    )


def _specialization_evidence() -> dict[str, object]:
    identity = _stable_workload_identity()["semantic_entry_identity"]
    return {
        "provider_status": identity["provider_status"],
        "concrete_specialization_status": identity[
            "concrete_specialization_status"
        ],
        "candidates": [
            {
                "entry_id": identity["entry_id"],
                "concrete_specialization_id": identity[
                    "concrete_specialization_id"
                ],
            }
        ],
    }


def _prediction_identity(
    workload: dict[str, object], request: dict[str, object]
) -> dict[str, object]:
    return _sealed_identity(
        {
            "schema_version": "tileops-prediction-identity/v1",
            "stable_workload_identity_digest": workload["identity_digest"],
            "adapter_revision": "a" * 40,
            "tilesight_revision": "b" * 40,
            "calibration_digest": "c" * 64,
            "model_request_digest": stable_json_digest(request),
        }
    )


def _measurement_identity(
    workload: dict[str, object],
    compiled: dict[str, object],
    *,
    measurement_contract: dict[str, object] | None = None,
    run_digest: str = "1" * 64,
) -> dict[str, object]:
    measurement_contract = measurement_contract or {"timing_source": "test"}
    return _sealed_identity(
        {
            "schema_version": "tileops-measurement-evidence-identity/v1",
            "stable_workload_identity_digest": workload["identity_digest"],
            "compiled_kernel_identity": compiled,
            "exact_cuda_symbol": compiled["exact_lowered_symbol"],
            "launch_signature": compiled["observed_launch_signature"],
            "gpu_uuid": "GPU-test",
            "measurement_contract_digest": stable_json_digest(measurement_contract),
            "run_digest": run_digest,
        }
    )


def test_identity_validators_recompute_canonical_digests() -> None:
    workload = _stable_workload_identity()
    validate_stable_workload_identity(workload)

    prediction = _sealed_identity(
        {
            "schema_version": "tileops-prediction-identity/v1",
            "stable_workload_identity_digest": workload["identity_digest"],
            "adapter_revision": "a" * 40,
            "tilesight_revision": "b" * 40,
            "calibration_digest": "c" * 64,
            "model_request_digest": "d" * 64,
        }
    )
    validate_prediction_identity(prediction)

    measurement = _sealed_identity(
        {
            "schema_version": "tileops-measurement-evidence-identity/v1",
            "stable_workload_identity_digest": workload["identity_digest"],
            "compiled_kernel_identity": {
                "exact_lowered_symbol": "main_kernel",
                "compiled_artifact_digest": "e" * 64,
            },
            "exact_cuda_symbol": "main_kernel",
            "launch_signature": [["GrdX", "2"], ["BlkX", "256"]],
            "gpu_uuid": "GPU-test",
            "measurement_contract_digest": "f" * 64,
            "run_digest": "1" * 64,
        }
    )
    validate_measurement_evidence_identity(measurement)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_field",
        "digest_tamper",
        "payload_tamper",
        "different_call",
        "different_config",
        "different_semantic_entry",
    ],
)
def test_stable_workload_identity_rejects_incomplete_or_tampered_payload(
    mutation: str,
) -> None:
    identity = _stable_workload_identity()
    if mutation == "missing_field":
        del identity["gpu_target"]
    elif mutation == "digest_tamper":
        identity["identity_digest"] = "0" * 64
    elif mutation == "payload_tamper":
        identity["test_id"] = "different_test"
    elif mutation == "different_call":
        identity["call_arguments"]["positional"][0]["shape"] = [8192]
    elif mutation == "different_config":
        identity["kernel_config"]["threads"] = 128
    elif mutation == "different_semantic_entry":
        identity["semantic_entry_identity"]["entry_id"] = "tke1:" + "3" * 64

    with pytest.raises((TypeError, ValueError)):
        validate_stable_workload_identity(identity)


def test_read_cupti_kernel_statistics_uses_trace_samples(tmp_path: Path) -> None:
    summary = _write(
        tmp_path / "summary.csv",
        "notice before csv\n"
        "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"
        "100,150,5,30,30,10,50,14.1,main_kernel\n",
    )
    trace = _write(
        tmp_path / "trace.csv",
        "Start (ns),Duration (ns),CorrId,Name\n"
        "0,10,1,main_kernel\n"
        "20,20,2,main_kernel\n"
        "50,30,3,main_kernel\n"
        "90,40,4,main_kernel\n"
        "140,50,5,main_kernel\n",
    )

    result = read_cupti_kernel_statistics(summary, trace, expected_instances=5)

    assert result.kernel_name == "main_kernel"
    assert result.instances == 5
    assert result.median_s == pytest.approx(30e-9)
    assert result.p10_s == pytest.approx(14e-9)
    assert result.p90_s == pytest.approx(46e-9)


@pytest.mark.parametrize(
    ("summary_rows", "trace_rows", "message"),
    [
        (2, 5, "exactly one kernel summary row"),
        (1, 4, "summary has 5 launches, expected 4"),
    ],
)
def test_read_cupti_kernel_statistics_rejects_non_single_kernel_contract(
    tmp_path: Path,
    summary_rows: int,
    trace_rows: int,
    message: str,
) -> None:
    summary_lines = [
        "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name"
    ]
    summary_lines.extend(
        f"50,50,5,10,10,10,10,0,kernel_{index}" for index in range(summary_rows)
    )
    trace_lines = ["Start (ns),Duration (ns),CorrId,Name"]
    trace_lines.extend(
        f"{index * 20},10,{index},kernel_0" for index in range(trace_rows)
    )
    summary = _write(tmp_path / "summary.csv", "\n".join(summary_lines) + "\n")
    trace = _write(tmp_path / "trace.csv", "\n".join(trace_lines) + "\n")

    with pytest.raises(ValueError, match=message):
        read_cupti_kernel_statistics(summary, trace, expected_instances=trace_rows)


def test_cupti_parser_selects_exact_compiled_symbol_among_other_kernels(
    tmp_path: Path,
) -> None:
    summary = _write(
        tmp_path / "summary.csv",
        "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"
        "90,200,2,100,100,90,110,10,_tilelang_main_kernel\n"
        "10,20,1,20,20,20,20,0,torch_fill\n",
    )
    trace = _write(
        tmp_path / "trace.csv",
        "Start (ns),Duration (ns),CorrId,GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,Reg/Trd,StcSMem (MB),DymSMem (MB),Name\n"
        "0,20,1,1,1,1,32,1,1,8,0,0,torch_fill\n"
        "30,90,2,8,1,1,128,1,1,32,0,0,_tilelang_main_kernel\n"
        "130,110,3,8,1,1,128,1,1,32,0,0,_tilelang_main_kernel\n",
    )

    statistics = read_cupti_kernel_statistics(
        summary,
        trace,
        expected_instances=2,
        expected_kernel_name="_tilelang_main_kernel",
    )

    assert statistics.kernel_name == "_tilelang_main_kernel"
    assert statistics.instances == 2
    assert dict(statistics.launch_signature)["GrdX"] == "8"


def test_cupti_parser_rejects_one_symbol_with_multiple_launch_signatures(
    tmp_path: Path,
) -> None:
    summary = _write(
        tmp_path / "summary.csv",
        "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"
        "100,200,2,100,100,90,110,10,k\n",
    )
    trace = _write(
        tmp_path / "trace.csv",
        "Start (ns),Duration (ns),CorrId,GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,Reg/Trd,StcSMem (MB),DymSMem (MB),Name\n"
        "0,90,1,8,1,1,128,1,1,32,0,0,k\n"
        "100,110,2,9,1,1,128,1,1,32,0,0,k\n",
    )

    with pytest.raises(ValueError, match="more than one CUPTI launch signature"):
        read_cupti_kernel_statistics(
            summary,
            trace,
            expected_instances=2,
            expected_kernel_name="k",
        )


def test_comparison_is_signed_and_uses_median(tmp_path: Path) -> None:
    summary = _write(
        tmp_path / "summary.csv",
        "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"
        "100,30000,5,6000,6000,6000,6000,0,k\n",
    )
    trace = _write(
        tmp_path / "trace.csv",
        "Start (ns),Duration (ns),CorrId,Name\n"
        + "".join(f"{index},6000,{index},k\n" for index in range(5)),
    )
    statistics = read_cupti_kernel_statistics(summary, trace, expected_instances=5)

    comparison = compare_model_to_cupti(
        kernel_class="module.Kernel",
        test_id="tests/test_x.py::test_x",
        model_s=7.2e-6,
        statistics=statistics,
    )

    assert comparison.signed_relative_error == pytest.approx(0.2)
    assert comparison.absolute_relative_error == pytest.approx(0.2)
    assert comparison.within_25_percent is True


def test_input_size_terciles_are_deterministic_and_balanced() -> None:
    result = assign_input_size_terciles(
        [("case-5", 50), ("case-0", 0), ("case-2", 20), ("case-4", 40),
         ("case-1", 10), ("case-3", 30), ("case-6", 60)]
    )

    assert list(result.values()).count("small") == 3
    assert list(result.values()).count("medium") == 2
    assert list(result.values()).count("large") == 2
    assert result["case-0"] == "small"
    assert result["case-6"] == "large"


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(9e-6, "under_10_us"), (10e-6, "10_to_100_us"), (100e-6, "at_least_100_us")],
)
def test_duration_band(seconds: float, expected: str) -> None:
    assert duration_band(seconds) == expected


@pytest.mark.parametrize("cache_used_for_latency", [True, False])
def test_full_native_model_time_selects_complete_request_independent_of_cache_use(
    cache_used_for_latency: bool,
) -> None:
    record = {
        "requests": [
            {
                "request_id": "native.full_kernel",
                "used_for_latency": cache_used_for_latency,
                "overall_status": "complete",
                "latency": {"kind": "full_native", "kernel_body_s": 3e-6},
            },
            {
                "request_id": "periodic.primary",
                "used_for_latency": False,
                "overall_status": "complete",
                "latency": {"kind": "periodic_dag", "selected_ii_s": [1e-6]},
            },
        ]
    }

    assert full_native_model_time(json.loads(json.dumps(record))) == 3e-6


class _FakeTensor:
    shape = (4,)

    def numel(self) -> int:
        return 4

    def element_size(self) -> int:
        return 2


def test_capture_budget_counts_aliased_tensor_only_once_per_call() -> None:
    tensor = _FakeTensor()

    assert _tensor_bytes(((tensor, tensor), {"also": tensor})) == 8
    assert _capture_count(requested=20, bytes_per_call=8, budget_bytes=80) == 10
    with pytest.raises(MemoryError, match="five disjoint calls"):
        _capture_count(requested=20, bytes_per_call=8, budget_bytes=39)


def test_cuda_symbol_extraction_deduplicates_prototype_and_definition() -> None:
    source = (
        'extern "C" __global__ void k(const half* x);\n'
        'extern "C" __global__ void __launch_bounds__(128, 1) k(const half* x) {}\n'
    )

    assert _cuda_kernel_symbols(source) == ("k",)


def test_case_identity_and_sealed_result_reject_artifact_tampering(
    tmp_path: Path,
) -> None:
    record = {
        "kernel_class": "module.Kernel",
        "test_id": "tests/test_x.py::test_x",
        "specialization": {"dtype": "float16"},
        "requests": [
            {
                "request_id": "native.full_kernel",
                "used_for_latency": True,
                "overall_status": "complete",
                "latency": {"kind": "full_native", "kernel_body_s": 1e-6},
            }
        ],
    }
    identity = validation_case_identity(record)
    artifact = _write(tmp_path / "trace.csv", "evidence")
    result = seal_result_payload(
        {
            "status": "comparable",
            "case_identity": identity,
            "artifact_inventory": {
                "trace.csv": {
                    "relative_path": "trace.csv",
                    "sha256": hashlib.sha256(b"evidence").hexdigest(),
                }
            },
        }
    )

    verify_result_payload(
        result, expected_case_identity=identity, case_dir=tmp_path
    )
    artifact.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact digest mismatch"):
        verify_result_payload(
            result, expected_case_identity=identity, case_dir=tmp_path
        )


def _identity(name: str, test_id: str | None = None) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": "tileops-cupti-validation-case/v1",
        "kernel_class": f"module.{name}",
        "test_id": test_id or f"tests/test_x.py::test_{name}",
        "specialization_digest": f"specialization-{name}",
        "model_request_digest": f"model-{name}",
    }
    payload["identity_digest"] = stable_json_digest(payload)
    return payload


def _environment(identities: list[dict[str, object]], *, uuid: str = "GPU-1") -> dict:
    payload = {
        "schema_version": "tileops-model-cupti-run-identity/v1",
        "sources": {"adapter": "revision"},
        "python": "python",
        "python_executable": "/python",
        "nsys_version": "nsys",
        "gpu_contract": {
            "physical_gpu_index": 2,
            "uuid": uuid,
            "expected_sm_clock_mhz": 1500,
            "expected_memory_clock_mhz": 3201,
        },
        "measurement_contract": {"source": "CUPTI"},
        "model_summary": {"sha256": "model"},
        "calibration_manifests": [{"sha256": "calibration"}],
        "ordered_case_identities": identities,
    }
    return {
        "run_identity": {
            "payload": payload,
            "run_identity_digest": stable_json_digest(payload),
        }
    }


def _result(run_dir: Path, identity: dict[str, object], *, status: str) -> dict:
    case_dir = run_dir / str(identity["identity_digest"])
    case_dir.mkdir(parents=True)
    artifact = _write(case_dir / "trace.csv", "evidence")
    return seal_result_payload(
        {
            "status": status,
            "kernel_class": identity["kernel_class"],
            "test_id": identity["test_id"],
            "comparison": {"kernel_class": identity["kernel_class"]},
            "case_identity": identity,
            "case_artifact_dir": case_dir.name,
            "artifact_inventory": {
                "trace.csv": {
                    "relative_path": artifact.name,
                    "sha256": hashlib.sha256(b"evidence").hexdigest(),
                }
            },
        }
    )


def _write_run(
    run_dir: Path,
    identities: list[dict[str, object]],
    results: list[dict],
    *,
    uuid: str = "GPU-1",
    complete: bool = True,
) -> dict:
    environment = _environment(identities, uuid=uuid)
    _write(run_dir / "environment.json", json.dumps(environment))
    _write(
        run_dir / "index.json",
        json.dumps(
            {
                "complete": complete,
                "expected_case_count": len(identities),
                "completed_case_count": len(results),
                "results": results,
            }
        ),
    )
    return environment


def test_retry_run_replaces_only_the_same_composite_case_identity(
    tmp_path: Path,
) -> None:
    identity_a = _identity("KernelA")
    identity_b = _identity("KernelB")
    base = tmp_path / "base"
    override = tmp_path / "retry"
    base.mkdir()
    override.mkdir()
    original = [
        _result(base, identity_a, status="comparable"),
        _result(base, identity_b, status="capture_failed"),
    ]
    environment = _write_run(base, [identity_a, identity_b], original)
    replacement = _result(override, identity_b, status="comparable")
    _write_run(override, [identity_b], [replacement])

    merged = _merge_override_run(
        original,
        base_environment=environment,
        override_run=override,
    )

    assert merged[0] == original[0]
    assert merged[1]["status"] == "comparable"


def test_retry_run_rejects_wrong_test_identity(tmp_path: Path) -> None:
    base_identity = _identity("Kernel")
    wrong_identity = _identity("Kernel", "tests/test_x.py::test_other")
    base = tmp_path / "base"
    override = tmp_path / "retry"
    base.mkdir()
    override.mkdir()
    original = [_result(base, base_identity, status="capture_failed")]
    environment = _write_run(base, [base_identity], original)
    replacement = _result(override, wrong_identity, status="comparable")
    _write_run(override, [wrong_identity], [replacement])

    with pytest.raises(ValueError, match="outside the base inventory"):
        _merge_override_run(
            original,
            base_environment=environment,
            override_run=override,
        )


def test_retry_run_rejects_wrong_model_request_identity(tmp_path: Path) -> None:
    base_identity = _identity("Kernel")
    wrong_identity = dict(base_identity)
    wrong_identity["model_request_digest"] = "different-model-request"
    wrong_identity.pop("identity_digest")
    wrong_identity["identity_digest"] = stable_json_digest(wrong_identity)
    base = tmp_path / "base"
    override = tmp_path / "retry"
    base.mkdir()
    override.mkdir()
    original = [_result(base, base_identity, status="capture_failed")]
    environment = _write_run(base, [base_identity], original)
    replacement = _result(override, wrong_identity, status="comparable")
    _write_run(override, [wrong_identity], [replacement])

    with pytest.raises(ValueError, match="outside the base inventory"):
        _merge_override_run(
            original,
            base_environment=environment,
            override_run=override,
        )


def test_retry_run_rejects_duplicate_case_identity(tmp_path: Path) -> None:
    identity = _identity("Kernel")
    base = tmp_path / "base"
    override = tmp_path / "retry"
    base.mkdir()
    override.mkdir()
    original = [_result(base, identity, status="capture_failed")]
    environment = _write_run(base, [identity], original)
    replacement = _result(override, identity, status="comparable")
    _write_run(override, [identity, identity], [replacement, replacement])

    with pytest.raises(ValueError, match="duplicate/invalid case identities"):
        _merge_override_run(
            original,
            base_environment=environment,
            override_run=override,
        )


def test_retry_run_rejects_gpu_or_completion_drift(tmp_path: Path) -> None:
    identity = _identity("Kernel")
    base = tmp_path / "base"
    override = tmp_path / "retry"
    base.mkdir()
    override.mkdir()
    original = [_result(base, identity, status="capture_failed")]
    environment = _write_run(base, [identity], original)
    replacement = _result(override, identity, status="comparable")
    _write_run(override, [identity], [replacement], uuid="GPU-2")

    with pytest.raises(ValueError, match="immutable experiment contract"):
        _merge_override_run(
            original,
            base_environment=environment,
            override_run=override,
        )

    _write_run(override, [identity], [replacement], complete=False)
    with pytest.raises(ValueError, match="index is incomplete"):
        _merge_override_run(
            original,
            base_environment=environment,
            override_run=override,
        )


def test_resume_environment_is_digest_sealed_and_identity_bound() -> None:
    identity = _identity("Kernel")
    environment = _environment([identity])
    environment["schema_version"] = "tileops-model-cupti-environment/v2"
    environment["created_at_utc"] = "2026-09-04T00:00:00+00:00"
    environment["gpu_state_before"] = {"uuid": "GPU-1"}
    environment["manifest_digest"] = stable_json_digest(environment)

    _verify_environment_manifest(environment, environment["run_identity"])
    tampered = json.loads(json.dumps(environment))
    tampered["created_at_utc"] = "2026-09-05T00:00:00+00:00"
    with pytest.raises(ValueError, match="environment manifest digest mismatch"):
        _verify_environment_manifest(tampered, environment["run_identity"])

@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (
            {
                "signed_relative_error": -0.8,
                "model_s": 0.2e-6,
                "measured_s": 1.0e-6,
                "native": {"waves": 1},
                "family": "elementwise",
            },
            "SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION",
        ),
        (
            {
                "signed_relative_error": 11.0,
                "model_s": 120e-6,
                "measured_s": 10e-6,
                "native": {"waves": 2},
                "family": "grouped_gemm",
            },
            "ACCESS_OR_MULTIPLICITY_OVERPROJECTION_CANDIDATE",
        ),
        (
            {
                "signed_relative_error": 0.1,
                "model_s": 11e-6,
                "measured_s": 10e-6,
                "native": {"waves": 1},
                "family": "gemm",
            },
            "WITHIN_TARGET",
        ),
    ],
)
def test_baseline_issue_classification_is_explicit(
    row: dict[str, object], expected: str
) -> None:
    assert _issue_code(row) == expected


def test_phase_timing_is_selected_by_request_context_not_list_order() -> None:
    phase = {
        "phase_id": "phase.0",
        "timings": [
            {"context_digest": "other", "modeled_latency_s": 9.0},
            {"context_digest": "selected", "modeled_latency_s": 2.0},
        ],
    }
    request = {"cost_contexts": {"context_digest": "selected"}}

    assert _selected_timings(phase, request) == [phase["timings"][1]]


def test_phase_timings_select_all_contexts_used_by_multi_wave_request() -> None:
    phase = {
        "phase_id": "phase.0",
        "timings": [
            {"context_digest": "full", "modeled_latency_s": 2.0},
            {"context_digest": "tail", "modeled_latency_s": 3.0},
            {"context_digest": "unused", "modeled_latency_s": 9.0},
        ],
    }
    request = {
        "cost_contexts": [
            {"context_digest": "full"},
            {"context_digest": "tail"},
        ]
    }

    assert _selected_timings(phase, request) == phase["timings"][:2]


def test_phase_timing_rejects_nonmatching_explicit_request_context() -> None:
    phase = {
        "phase_id": "phase.0",
        "timings": [{"context_digest": "actual", "modeled_latency_s": 2.0}],
    }
    request = {"cost_contexts": {"context_digest": "different"}}

    with pytest.raises(ValueError, match="has no timing for request contexts"):
        _selected_timings(phase, request)


def test_cross_request_comparison_preserves_work_and_cost_context_change() -> None:
    binding = {
        "phase_id": "phase.0",
        "work_digest": "same-work",
        "workload": {"kind": "transfer", "bytes": 8192},
    }
    native = {
        "cost_contexts": {"context_digest": "native"},
        "phases": [
            {
                "phase_id": "phase.0",
                "timings": [
                    {"context_digest": "native", "modeled_latency_s": 1.5e-6}
                ],
            }
        ],
        "official_graph": {"phase_work_bindings": [binding]},
    }
    periodic = {
        "cost_contexts": {"context_digest": "periodic"},
        "phases": [
            {
                "phase_id": "phase.0",
                "timings": [
                    {"context_digest": "periodic", "modeled_latency_s": 0.25e-6}
                ],
            }
        ],
        "official_graph": {"phase_work_bindings": [binding]},
    }

    comparison = _cross_request_phase_contexts(native, periodic)

    assert comparison == [
        {
            "phase_id": "phase.0",
            "same_work_digest": True,
            "native_workload": {"kind": "transfer", "bytes": 8192},
            "periodic_workload": {"kind": "transfer", "bytes": 8192},
            "native_selected_latencies_s": [1.5e-6],
            "periodic_selected_latencies_s": [0.25e-6],
            "native_to_periodic_latency_ratios": [6.0],
        }
    ]


def test_baseline_analysis_machine_contract_is_explicitly_exploratory(
    tmp_path: Path,
) -> None:
    shards = tmp_path / "shards"
    shards.mkdir()
    _write(
        shards / "index.json",
        json.dumps({"shards": [{"output": "shard.json"}]}),
    )
    _write(
        shards / "shard.json",
        json.dumps(
            {
                "profile_observations": [
                    {
                        "kernel_class": "module.Kernel",
                        "test_id": "test_x",
                        "entry_specialization": {},
                        "kernel_config": {"threads": 256},
                        "kernel_call_arguments": {
                            "positional": [
                                {
                                    "kind": "tensor",
                                    "shape": [4096],
                                    "dtype": "float16",
                                    "device": "cuda:0",
                                }
                            ],
                            "keyword": {},
                        },
                        "tir_structural_hash": "0123456789abcdef",
                        "specialization_evidence": _specialization_evidence(),
                        "model_performance": {
                            "diagnoses": [],
                            "request_reports": [
                                {
                                    "request_id": "native.full_kernel",
                                    "whole_kernel": {
                                        "waves": 1,
                                        "work_units": 1,
                                        "active_work_units": 1,
                                        "wave_capacity": 132,
                                        "resident_ctas_per_sm": 1,
                                        "kernel_body_s": 1e-6,
                                    },
                                    "phases": [],
                                    "official_graph": {},
                                }
                            ],
                        },
                    }
                ]
            }
        ),
    )
    summary = tmp_path / "summary.json"
    _write(
        summary,
        json.dumps(
            {
                "summary_digest": "summary",
                "counts": {
                    "expected": 1,
                    "comparable": 1,
                    "within_25_percent": 1,
                    "over_25_percent": 0,
                    "not_comparable": 0,
                },
                "environment": {},
                "comparable_rows": [
                    {
                        "kernel_class": "module.Kernel",
                        "test_id": "test_x",
                        "family": "unknown",
                        "model_s": 1e-6,
                        "measured_s": 1e-6,
                        "cupti_p10_s": 0.9e-6,
                        "cupti_p90_s": 1.1e-6,
                        "signed_relative_error": 0.0,
                        "absolute_relative_error": 0.0,
                        "within_25_percent": True,
                    }
                ],
                "not_comparable_rows": [],
            }
        ),
    )
    summary_payload = json.loads(summary.read_text(encoding="utf-8"))
    summary_payload.pop("summary_digest")
    summary_payload["summary_digest"] = stable_json_digest(summary_payload)
    _write(summary, json.dumps(summary_payload))

    analysis = build_analysis(model_shards_dir=shards, cupti_summary_path=summary)

    assert analysis["evidence_status"] == "exploratory"
    assert analysis["formal_acceptance_eligible"] is False
    assert analysis["unmet_gates"]
    assert analysis["comparable_cases"][0]["analysis_confidence"].endswith(
        "_exploratory"
    )
    flat = _flat_rows(analysis)
    assert flat[0]["evidence_status"] == "exploratory"
    assert flat[0]["comparison_status"] == "provisional"
    assert flat[0]["measurement_evidence_formal"] is False
    assert flat[0]["cross_version_identity_verified"] is False
    assert flat[0]["prediction_identity_verified"] is False
    assert flat[0]["measurement_identity_verified"] is False
    assert flat[0]["formal_comparison_eligible"] is False
    assert flat[0]["formal_acceptance_eligible"] is False
    markdown = _markdown(analysis)
    assert "测量证据正式资格=False" in markdown
    assert "稳定 workload 身份连接=False" in markdown
    assert "prediction_identity_verified=False" in markdown
    assert "measurement_identity_verified=False" in markdown
    assert "跨版本比较状态=provisional" in markdown
    verify_analysis_artifact_contract(analysis, flat, markdown)
    tampered_flat = [dict(flat[0], formal_comparison_eligible=True)]
    with pytest.raises(ValueError, match="CSV eligibility field drifted"):
        verify_analysis_artifact_contract(analysis, tampered_flat, markdown)
    with pytest.raises(ValueError, match="Markdown eligibility marker"):
        verify_analysis_artifact_contract(analysis, flat, "incomplete report")
    tampered_analysis = dict(analysis, comparison_status="formal")
    with pytest.raises(ValueError, match="analysis digest mismatch"):
        verify_analysis_artifact_contract(tampered_analysis, flat, markdown)


def test_baseline_analysis_recomputes_error_from_current_model_shards(
    tmp_path: Path,
) -> None:
    shards = tmp_path / "shards"
    shards.mkdir()
    _write(
        shards / "index.json",
        json.dumps({"shards": [{"output": "shard.json"}]}),
    )
    _write(
        shards / "shard.json",
        json.dumps(
            {
                "profile_observations": [
                    {
                        "kernel_class": "module.Kernel",
                        "test_id": "test_x",
                        "entry_specialization": {},
                        "kernel_config": {"threads": 256},
                        "kernel_call_arguments": {
                            "positional": [
                                {
                                    "kind": "tensor",
                                    "shape": [4096],
                                    "dtype": "float16",
                                    "device": "cuda:0",
                                }
                            ],
                            "keyword": {},
                        },
                        "tir_structural_hash": "0123456789abcdef",
                        "specialization_evidence": _specialization_evidence(),
                        "model_performance": {
                            "diagnoses": [],
                            "request_reports": [
                                {
                                    "request_id": "native.full_kernel",
                                    "whole_kernel": {
                                        "waves": 1,
                                        "work_units": 1,
                                        "active_work_units": 1,
                                        "wave_capacity": 132,
                                        "resident_ctas_per_sm": 1,
                                        "kernel_body_s": 1.2e-6,
                                    },
                                    "phases": [],
                                    "official_graph": {},
                                }
                            ],
                        },
                    }
                ]
            }
        ),
    )
    model_environment = tmp_path / "model-environment.json"
    _write(
        model_environment,
        json.dumps(
            {
                "adapter_revision": "a" * 40,
                "tilesight_source_revision": "b" * 40,
                "calibration_profile_digest": "c" * 64,
                "gpu": {"name": "NVIDIA H200"},
            }
        ),
    )
    summary = tmp_path / "summary.json"
    _write(
        summary,
        json.dumps(
            {
                "summary_digest": "summary",
                "evidence_status": "formal",
                "formal_acceptance_eligible": True,
                "counts": {
                    "expected": 1,
                    "comparable": 1,
                    "within_25_percent": 0,
                    "over_25_percent": 1,
                    "not_comparable": 0,
                },
                "environment": {},
                "comparable_rows": [
                    {
                        "kernel_class": "module.Kernel",
                        "test_id": "test_x",
                        "family": "unknown",
                        "model_s": 4e-6,
                        "measured_s": 1e-6,
                        "cupti_p10_s": 0.9e-6,
                        "cupti_p90_s": 1.1e-6,
                        "signed_relative_error": 3.0,
                        "absolute_relative_error": 3.0,
                        "within_25_percent": False,
                    }
                ],
                "not_comparable_rows": [],
            }
        ),
    )
    formal_summary_payload = json.loads(summary.read_text(encoding="utf-8"))
    formal_summary_payload.pop("summary_digest")
    formal_summary_payload["summary_digest"] = stable_json_digest(
        formal_summary_payload
    )
    _write(summary, json.dumps(formal_summary_payload))

    analysis = build_analysis(
        model_shards_dir=shards,
        cupti_summary_path=summary,
        model_environment_path=model_environment,
    )

    row = analysis["comparable_cases"][0]
    assert row["source_summary_model_s"] == 4e-6
    assert row["model_s"] == 1.2e-6
    assert row["signed_relative_error"] == pytest.approx(0.2)
    assert row["within_25_percent"] is True
    assert analysis["counts"]["within_25_percent"] == 1
    assert analysis["counts"]["over_25_percent"] == 0
    assert analysis["evidence_status"] == "formal"
    assert analysis["measurement_evidence_formal"] is True
    assert analysis["cross_version_identity_verified"] is False
    assert analysis["formal_comparison_eligible"] is False
    assert analysis["comparison_status"] == "provisional"
    assert analysis["formal_acceptance_eligible"] is False
    assert "stable_workload_identity_exact_join" in analysis["unmet_gates"]
    assert "unseen_scale_acceptance_inventory" in analysis["unmet_gates"]
    assert analysis["remediation_acceptance_inventory_frozen"] is False

    identity = _stable_workload_identity()
    shard_payload = json.loads((shards / "shard.json").read_text(encoding="utf-8"))
    shard_payload["profile_observations"][0]["stable_workload_identity"] = identity
    _write(shards / "shard.json", json.dumps(shard_payload))
    summary_payload = json.loads(summary.read_text(encoding="utf-8"))
    summary_payload.pop("summary_digest")
    summary_payload["comparable_rows"][0]["stable_workload_identity"] = identity
    summary_payload["summary_digest"] = stable_json_digest(summary_payload)
    _write(summary, json.dumps(summary_payload))

    verified = build_analysis(
        model_shards_dir=shards,
        cupti_summary_path=summary,
        model_environment_path=model_environment,
    )
    assert verified["stable_identity_payload_joined"] is True
    assert verified["cross_version_identity_verified"] is False
    assert verified["prediction_identity_verified"] is False
    assert verified["measurement_identity_verified"] is False
    assert verified["formal_comparison_eligible"] is False
    assert verified["comparison_status"] == "provisional"
    assert verified["formal_acceptance_eligible"] is False
    assert "stable_workload_identity_exact_join" in verified["unmet_gates"]
    assert "prediction_identity_exact_binding" in verified["unmet_gates"]
    assert "measurement_evidence_identity_exact_binding" in verified["unmet_gates"]

    request = shard_payload["profile_observations"][0]["model_performance"][
        "request_reports"
    ][0]
    shard_payload["profile_observations"][0]["prediction_identity"] = (
        _prediction_identity(identity, request)
    )
    _write(shards / "shard.json", json.dumps(shard_payload))
    compiled = {
        "exact_lowered_symbol": "main_kernel",
        "compiled_artifact_digest": "e" * 64,
        "observed_launch_signature": [["GrdX", "1"], ["BlkX", "256"]],
        "target": '{"arch":"sm_90a"}',
    }
    summary_payload.pop("summary_digest")
    comparison = summary_payload["comparable_rows"][0]
    comparison["kernel_config"] = identity["kernel_config"]
    comparison["call_arguments"] = identity["call_arguments"]
    comparison["semantic_entry_identity"] = identity["semantic_entry_identity"]
    comparison["compiled_kernel_identity"] = compiled
    comparison["cupti_kernel_name"] = "main_kernel"
    measurement_contract = {"timing_source": "test"}
    run_payload = {
        "gpu_contract": {"uuid": "GPU-test", "name": "NVIDIA H200"},
        "measurement_contract": measurement_contract,
    }
    run_digest = stable_json_digest(run_payload)
    summary_payload["environment"] = {
        "run_identity": {
            "payload": run_payload,
            "run_identity_digest": run_digest,
        }
    }
    comparison["measurement_evidence_identity"] = _measurement_identity(
        identity,
        compiled,
        measurement_contract=measurement_contract,
        run_digest=run_digest,
    )
    summary_payload["summary_digest"] = stable_json_digest(summary_payload)
    _write(summary, json.dumps(summary_payload))

    fully_verified = build_analysis(
        model_shards_dir=shards,
        cupti_summary_path=summary,
        model_environment_path=model_environment,
    )
    assert fully_verified["cross_version_identity_verified"] is True
    assert fully_verified["prediction_identity_verified"] is True
    assert fully_verified["measurement_identity_verified"] is True
    assert fully_verified["formal_comparison_eligible"] is True
    assert fully_verified["comparison_status"] == "formal"
    assert fully_verified["formal_acceptance_eligible"] is False
    assert fully_verified["unmet_gates"] == ["unseen_scale_acceptance_inventory"]

    bad_shard = json.loads(json.dumps(shard_payload))
    bad_shard["profile_observations"][0]["kernel_config"]["threads"] = 128
    _write(shards / "shard.json", json.dumps(bad_shard))
    with pytest.raises(ValueError, match="identity fact mismatch for kernel_config"):
        build_analysis(
            model_shards_dir=shards,
            cupti_summary_path=summary,
            model_environment_path=model_environment,
        )
    _write(shards / "shard.json", json.dumps(shard_payload))

    bad_shard = json.loads(json.dumps(shard_payload))
    bad_shard["profile_observations"][0]["kernel_call_arguments"]["positional"][0][
        "shape"
    ] = [8192]
    _write(shards / "shard.json", json.dumps(bad_shard))
    with pytest.raises(ValueError, match="identity fact mismatch for call_arguments"):
        build_analysis(
            model_shards_dir=shards,
            cupti_summary_path=summary,
            model_environment_path=model_environment,
        )
    _write(shards / "shard.json", json.dumps(shard_payload))

    bad_shard = json.loads(json.dumps(shard_payload))
    bad_prediction = bad_shard["profile_observations"][0]["prediction_identity"]
    bad_prediction.pop("identity_digest")
    bad_prediction["stable_workload_identity_digest"] = "0" * 64
    bad_prediction["identity_digest"] = stable_json_digest(bad_prediction)
    _write(shards / "shard.json", json.dumps(bad_shard))
    with pytest.raises(ValueError, match="prediction identity points"):
        build_analysis(
            model_shards_dir=shards,
            cupti_summary_path=summary,
            model_environment_path=model_environment,
        )
    _write(shards / "shard.json", json.dumps(shard_payload))

    bad_shard = json.loads(json.dumps(shard_payload))
    bad_prediction = bad_shard["profile_observations"][0]["prediction_identity"]
    bad_prediction.pop("identity_digest")
    bad_prediction["calibration_digest"] = "9" * 64
    bad_prediction["identity_digest"] = stable_json_digest(bad_prediction)
    _write(shards / "shard.json", json.dumps(bad_shard))
    with pytest.raises(ValueError, match="calibration_digest"):
        build_analysis(
            model_shards_dir=shards,
            cupti_summary_path=summary,
            model_environment_path=model_environment,
        )
    _write(shards / "shard.json", json.dumps(shard_payload))

    bad_summary = json.loads(json.dumps(summary_payload))
    bad_summary.pop("summary_digest")
    bad_measurement = bad_summary["comparable_rows"][0][
        "measurement_evidence_identity"
    ]
    bad_measurement.pop("identity_digest")
    bad_measurement["stable_workload_identity_digest"] = "0" * 64
    bad_measurement["identity_digest"] = stable_json_digest(bad_measurement)
    bad_summary["summary_digest"] = stable_json_digest(bad_summary)
    _write(summary, json.dumps(bad_summary))
    with pytest.raises(ValueError, match="measurement identity points"):
        build_analysis(
            model_shards_dir=shards,
            cupti_summary_path=summary,
            model_environment_path=model_environment,
        )

    for field, value, message in (
        ("gpu_uuid", "GPU-other", "gpu_uuid"),
        ("measurement_contract_digest", "8" * 64, "measurement_contract_digest"),
        ("run_digest", "7" * 64, "run_digest"),
    ):
        bad_summary = json.loads(json.dumps(summary_payload))
        bad_summary.pop("summary_digest")
        bad_measurement = bad_summary["comparable_rows"][0][
            "measurement_evidence_identity"
        ]
        bad_measurement.pop("identity_digest")
        bad_measurement[field] = value
        bad_measurement["identity_digest"] = stable_json_digest(bad_measurement)
        bad_summary["summary_digest"] = stable_json_digest(bad_summary)
        _write(summary, json.dumps(bad_summary))
        with pytest.raises(ValueError, match=message):
            build_analysis(
                model_shards_dir=shards,
                cupti_summary_path=summary,
                model_environment_path=model_environment,
            )

    bad_summary = json.loads(json.dumps(summary_payload))
    bad_summary.pop("summary_digest")
    bad_summary["comparable_rows"][0]["cupti_kernel_name"] = "other_kernel"
    bad_summary["summary_digest"] = stable_json_digest(bad_summary)
    _write(summary, json.dumps(bad_summary))
    with pytest.raises(ValueError, match="exact CUDA symbol mismatch"):
        build_analysis(
            model_shards_dir=shards,
            cupti_summary_path=summary,
            model_environment_path=model_environment,
        )

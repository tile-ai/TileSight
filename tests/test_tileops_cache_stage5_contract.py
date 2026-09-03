from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tilesight_for_tilelang.models import StageResult
from tilesight_for_tilelang.numeric_progress import NumericRequestPlanItem
from tilesight_for_tilelang.public_contracts import (
    CacheUtilizationFinding,
    NativeEstimate,
    NumericRequestResult,
    RequestMemoryAnalysis,
)
from tools import run_tileops_cache_stage5_shards as shards
from tools import run_tileops_profile_observation as runner
from tools import summarize_tileops_cache_stage5 as summary
from tools import tileops_scan_pytest_plugin as plugin


def _write(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cache_policy() -> dict[str, object]:
    return {
        "tilelang_disable_cache": "0",
        "cache_dir_scope": "per_worker_initial_empty",
        "tmp_dir_scope": "per_worker_initial_empty",
        "reuse_scope": "within_worker_only",
        "adapter_cache_dir": None,
    }


def _summary_environment(
    reconciliation_path: Path, historical_path: Path
) -> dict[str, object]:
    return {
        "schema_version": "tileops-cache-stage5-environment/v2",
        "tileops_revision": "b" * 40,
        "reconciliation_sha256": _sha(reconciliation_path),
        "historical_latency_manifest_sha256": _sha(historical_path),
        "compiler_cache_policy": _cache_policy(),
    }


def test_stage5_environment_is_bound_to_gpu_and_source_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reconciliation = {
        "tileops_revision": "b" * 40,
        "representative_test_ids": [],
        "rows": [],
    }
    reconciliation_path = _write(tmp_path / "reconciliation.json", reconciliation)
    environment = {
        "schema_version": "tileops-cache-stage5-environment/v2",
        "adapter_revision": "a" * 40,
        "adapter_source_digest": "1" * 64,
        "scanner_source_digest": "2" * 64,
        "tileops_revision": "b" * 40,
        "tilesight_source_revision": None,
        "tilesight_source_digest": "3" * 64,
        "calibration_profile_id": "fixture",
        "calibration_profile_digest": "4" * 64,
        "reconciliation_sha256": _sha(reconciliation_path),
        "historical_latency_manifest_sha256": "5" * 64,
        "gpu": {
            "device_index": 0,
            "name": "NVIDIA H200",
            "sm_clock_mhz": 1500,
            "memory_clock_mhz": 3201,
            "clock_lock_state": "locked",
        },
        "per_test_timeout_seconds": 60.0,
        "compiler_cache_policy": _cache_policy(),
    }
    cache_dir = tmp_path / "cache"
    temporary_dir = tmp_path / "temporary"
    cache_dir.mkdir()
    temporary_dir.mkdir()
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "0")
    monkeypatch.setenv("TILELANG_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("TILELANG_TMP_DIR", str(temporary_dir))
    monkeypatch.setenv("TILESIGHT_STAGE5_CACHE_INITIAL_EMPTY", "1")
    completed = SimpleNamespace(
        stdout="NVIDIA H200, 1500, 3201\n", returncode=0
    )
    with patch.object(runner.subprocess, "run", return_value=completed):
        assert (
            runner._validate_stage5_environment(
                environment,
                reconciliation_path=reconciliation_path,
                reconciliation=reconciliation,
                timeout_seconds=60.0,
            )
            is environment
        )
    environment["adapter_source_digest"] = "short"
    with pytest.raises(ValueError, match="adapter_source_digest"):
        runner._validate_stage5_environment(
            environment,
            reconciliation_path=reconciliation_path,
            reconciliation=reconciliation,
            timeout_seconds=60.0,
        )


def test_typed_timeout_preserves_concrete_call_facts() -> None:
    class Kernel:
        def __init__(self) -> None:
            self.config = {"block_m": 128, "threads": 256}

    with patch.object(
        plugin,
        "_run_with_profile_deadline",
        side_effect=plugin._ProfileTimeout(12.5),
    ):
        record = plugin._profile_kernel_with_deadline(
            Kernel(),
            numeric=True,
            call_args=(SimpleNamespace(shape=(4, 8), dtype="float16", device="cuda"),),
            call_kwargs={},
        )
    assert record["disposition"] == "profile_timeout"
    assert record["timeout_seconds"] == 12.5
    assert record["kernel_config"] == {"block_m": 128, "threads": 256}
    assert record["kernel_call_arguments"]["positional"][0]["shape"] == [4, 8]
    assert (
        record["specialization_evidence"]["concrete_specialization_status"]
        == "observed_call_facts_only"
    )


def test_isolated_worker_uses_parent_deadline_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TILESIGHT_TILEOPS_ISOLATED_WORKER", "1")
    monkeypatch.setenv("TILESIGHT_TILEOPS_PROFILE_TIMEOUT_SECONDS", "0")
    assert plugin._run_with_profile_deadline(lambda: "completed") == "completed"


def test_formal_scan_rejects_checkpoint_or_inventory_drift(tmp_path: Path) -> None:
    kernel_class = "tileops.kernels.fixture.Kernel"
    test_id = "tests/test_fixture.py::test_kernel"
    reconciliation = {
        "tileops_revision": "b" * 40,
        "representative_test_ids": [test_id],
        "rows": [
            {
                "kernel_class": kernel_class,
                "representative": {"test_id": test_id},
            }
        ],
    }
    reconciliation_path = _write(tmp_path / "reconciliation.json", reconciliation)
    historical_path = _write(tmp_path / "historical.json", {"kernels": []})
    environment = _summary_environment(reconciliation_path, historical_path)
    environment_path = _write(tmp_path / "environment.json", environment)
    record = {
        "kernel_class": kernel_class,
        "test_id": test_id,
        "disposition": "builder_unavailable",
    }
    checkpoint_path = tmp_path / "observation.json.checkpoint.jsonl"
    checkpoint_path.write_text(
        json.dumps(record, sort_keys=True) + "\n", encoding="utf-8"
    )
    observation = {
        "pytest_exitstatus": 0,
        "stage5_capture_complete": True,
        "stage5_contract_errors": [],
        "stage5_environment_identity_digest": summary._content_digest(environment),
        "stage5_selection_kernel_classes": [kernel_class],
        "profile_observations": [record],
        "stage5_checkpoint": {
            "file": checkpoint_path.name,
            "record_count": 1,
            "sha256": _sha(checkpoint_path),
        },
    }
    observation_path = _write(tmp_path / "observation.json", observation)
    validated, _environment = summary._validate_scan(
        observation_path,
        environment_path,
        reconciliation=reconciliation,
        reconciliation_path=reconciliation_path,
        historical_path=historical_path,
    )
    assert validated["profile_observations"] == [record]

    checkpoint_path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint closure"):
        summary._validate_scan(
            observation_path,
            environment_path,
            reconciliation=reconciliation,
            reconciliation_path=reconciliation_path,
            historical_path=historical_path,
        )


def test_stage5_summary_accepts_disjoint_fail_closed_scan_shards() -> None:
    classes = ("tileops.kernels.fixture.A", "tileops.kernels.fixture.B")
    reconciliation = {
        "representative_test_ids": [
            f"tests/test_fixture.py::{index}" for index in range(len(classes))
        ],
        "rows": [
            {
                "kernel_class": kernel_class,
                "representative": {"test_id": f"tests/test_fixture.py::{index}"},
            }
            for index, kernel_class in enumerate(classes)
        ]
    }
    environment = {
        "schema_version": "tileops-cache-stage5-environment/v2",
        "adapter_revision": "a" * 40,
        "per_test_timeout_seconds": 60.0,
        "gpu": {"name": "NVIDIA H200"},
        "compiler_cache_policy": _cache_policy(),
    }
    scans = [
        (
            {
                "stage5_selection_kernel_classes": [kernel_class],
                "profile_observations": [
                    {
                        "kernel_class": kernel_class,
                        "disposition": "profiled",
                    }
                ],
            },
            environment,
        )
        for kernel_class in classes
    ]
    records, replay = summary._merge_scans(
        scans,
        reconciliation=reconciliation,
    )
    assert [item["kernel_class"] for item in records] == list(classes)
    assert replay == []

    with pytest.raises(ValueError, match="overlap"):
        summary._merge_scans(
            [scans[0], scans[0]],
            reconciliation={
                "representative_test_ids": reconciliation[
                    "representative_test_ids"
                ][:1],
                "rows": reconciliation["rows"][:1],
            },
        )


def test_stage5_shard_partition_is_total_and_singletons_are_isolated() -> None:
    kernel_classes = tuple(f"tileops.kernels.fixture.K{index}" for index in range(7))
    partitions = shards._partition(
        kernel_classes,
        batch_size=3,
        singleton_classes=frozenset({kernel_classes[1], kernel_classes[5]}),
    )
    flattened = [item for partition in partitions for item in partition]
    assert sorted(flattened) == sorted(kernel_classes)
    assert len(flattened) == len(set(flattened))
    assert (kernel_classes[1],) in partitions
    assert (kernel_classes[5],) in partitions
    assert all(len(partition) <= 3 for partition in partitions)


def test_hard_worker_timeout_is_closed_and_accepted(tmp_path: Path) -> None:
    kernel_class = "tileops.kernels.fixture.Kernel"
    test_id = "tests/test_fixture.py::test_kernel"
    reconciliation = {
        "tileops_revision": "b" * 40,
        "representative_test_ids": [test_id],
        "rows": [
            {
                "kernel_class": kernel_class,
                "representative": {
                    "test_id": test_id,
                    "kernel_call_arguments": {
                        "positional": [{"kind": "tensor", "shape": [4, 8]}],
                        "keyword": {},
                    },
                    "selected_kernel": {"kernel_config": {"threads": 128}},
                },
            }
        ],
    }
    reconciliation_path = _write(tmp_path / "reconciliation.json", reconciliation)
    historical_path = _write(tmp_path / "historical.json", {"kernels": []})
    environment = _summary_environment(reconciliation_path, historical_path)
    environment_path = _write(tmp_path / "environment.json", environment)
    observation_path = tmp_path / "observation.json"
    shards._write_hard_timeout_observation(
        observation_path,
        kernel_class=kernel_class,
        representative=reconciliation["rows"][0]["representative"],
        environment=environment,
        deadline_seconds=120.0,
    )
    observation, _validated_environment = summary._validate_scan(
        observation_path,
        environment_path,
        reconciliation=reconciliation,
        reconciliation_path=reconciliation_path,
        historical_path=historical_path,
    )
    record = observation["profile_observations"][0]
    assert record["disposition"] == "profile_timeout"
    assert record["timeout_boundary"] == "isolated_worker_process"
    assert record["kernel_config"] == {"threads": 128}


def test_hard_timeout_recovers_only_validated_durable_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "observation.json"
    kernel_class = "tileops.kernels.fixture.Kernel"
    environment = {"identity": "frozen"}
    monkeypatch.setenv("TILESIGHT_TILEOPS_CAPTURE", str(output))
    monkeypatch.setenv(
        "TILESIGHT_TILEOPS_STAGE5_ENVIRONMENT_DIGEST",
        shards._content_digest(environment),
    )
    observer = plugin._Stage5NumericProgressObserver(kernel_class)
    plans = (
        NumericRequestPlanItem("native.full_kernel", "full_native", "1" * 64),
        NumericRequestPlanItem("periodic.primary", "periodic_dag", "2" * 64),
    )
    observer.begin(plans)
    memory = RequestMemoryAnalysis(
        request_id="native.full_kernel",
        status="cache_fallback",
        used_for_latency=False,
        hierarchy=(),
        phase_bindings=(),
        cache_findings=(
            CacheUtilizationFinding(
                evidence_digest=None,
                access_name=None,
                l2_hit_rate_threshold=0.5,
                observed_l2_hit_rate=None,
                l2_request_bytes=None,
                outcome="insufficient_evidence",
            ),
        ),
        shared_memory_phases=(),
        semantic_shared_bytes_per_cta=None,
        compiled_static_smem_bytes_per_cta=None,
        compiled_dynamic_smem_bytes_per_cta=None,
        capacity_bytes_per_sm=None,
        smem_allocation_basis="unknown",
        smem_only_resident_ctas_per_sm_limit=None,
        reason_code="CACHE_PROJECTION_UNAVAILABLE",
        reason="fixture",
    )
    result = NumericRequestResult(
        request_id="native.full_kernel",
        request_scope="full_native",
        numeric_scope="kernel_duration_no_host_dispatch",
        overall_status="complete",
        executable_scope="full_native",
        error_code=None,
        native=NativeEstimate(1e-6, 2e-6, 1e-6, 1, 1, 1),
        phase_cost_count=1,
        context_count=1,
        memory_analysis=memory,
    )
    observer.complete(plans[0], result)
    representative = {
        "test_id": "tests/test_fixture.py::test_kernel",
        "selected_kernel": {"kernel_config": {}},
        "kernel_call_arguments": {"positional": [], "keyword": {}},
    }
    shards._write_hard_timeout_observation(
        output,
        kernel_class=kernel_class,
        representative=representative,
        environment=environment,
        deadline_seconds=120.0,
    )
    record = json.loads(output.read_text(encoding="utf-8"))["profile_observations"][
        0
    ]
    assert record["overall_status"] == "partial"
    assert [item["request_id"] for item in record["numeric_requests"]] == [
        "native.full_kernel"
    ]
    assert record["numeric_request_progress"]["incomplete_request_ids"] == [
        "periodic.primary"
    ]


def test_hard_timeout_recovers_public_profile_stage_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "observation.json"
    kernel_class = "tileops.kernels.fixture.Kernel"
    environment = {"identity": "frozen"}
    monkeypatch.setenv("TILESIGHT_TILEOPS_CAPTURE", str(output))
    monkeypatch.setenv(
        "TILESIGHT_TILEOPS_STAGE5_ENVIRONMENT_DIGEST",
        shards._content_digest(environment),
    )
    structural = plugin._Stage5ProfileProgressObserver(
        kernel_class, "structural"
    )
    structural.begin("entry_materialization")
    structural.complete(
        StageResult(
            stage="entry_materialization",
            status="complete",
            duration_s=0.25,
        )
    )
    structural.begin("semantic")
    representative = {
        "test_id": "tests/test_fixture.py::test_kernel",
        "selected_kernel": {"kernel_config": {}},
        "kernel_call_arguments": {"positional": [], "keyword": {}},
    }
    shards._write_hard_timeout_observation(
        output,
        kernel_class=kernel_class,
        representative=representative,
        environment=environment,
        deadline_seconds=120.0,
    )
    record = json.loads(output.read_text(encoding="utf-8"))["profile_observations"][
        0
    ]
    progress = record["profile_stage_progress"]
    assert len(progress) == 1
    assert progress[0]["invocation"] == "structural"
    assert progress[0]["status"] == "active"
    assert progress[0]["active_stage"] == "semantic"


def test_profile_stage_observer_distinguishes_initialized_from_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "observation.json"
    kernel_class = "tileops.kernels.fixture.Kernel"
    environment = {"identity": "frozen"}
    monkeypatch.setenv("TILESIGHT_TILEOPS_CAPTURE", str(output))
    monkeypatch.setenv(
        "TILESIGHT_TILEOPS_STAGE5_ENVIRONMENT_DIGEST",
        shards._content_digest(environment),
    )
    observer = plugin._Stage5ProfileProgressObserver(kernel_class, "numeric")
    assert observer.summary()["status"] == "initialized"
    recovered = shards._load_durable_profile_progress(
        output,
        kernel_class=kernel_class,
        environment=environment,
    )
    assert recovered[0]["status"] == "initialized"


def test_durable_profile_stage_digest_is_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "observation.json"
    kernel_class = "tileops.kernels.fixture.Kernel"
    environment = {"identity": "frozen"}
    monkeypatch.setenv("TILESIGHT_TILEOPS_CAPTURE", str(output))
    monkeypatch.setenv(
        "TILESIGHT_TILEOPS_STAGE5_ENVIRONMENT_DIGEST",
        shards._content_digest(environment),
    )
    observer = plugin._Stage5ProfileProgressObserver(kernel_class, "numeric")
    observer.begin("model")
    payload = json.loads(observer.path.read_text(encoding="utf-8"))
    payload["events"][0]["stage"] = "semantic"
    observer.path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="digest drifted"):
        shards._load_durable_profile_progress(
            output,
            kernel_class=kernel_class,
            environment=environment,
        )


def test_shard_index_requires_closed_rows(tmp_path: Path) -> None:
    environment_path = _write(tmp_path / "environment.json", {})
    index_path = _write(
        tmp_path / "index.json",
        {
            "schema_version": "tileops-cache-stage5-shards/v2",
            "complete": True,
            "expected_kernel_class_count": 2,
            "shards": [
                {
                    "kernel_classes": ["A"],
                    "output": "a.json",
                    "returncode": 0,
                    "hard_timeout": False,
                    "compiler_cache_runtime": {
                        "tilelang_disable_cache": "0",
                        "cache_dir_initial_empty": True,
                        "tmp_dir_initial_empty": True,
                        "reuse_scope": "within_worker_only",
                        "cleanup_complete": True,
                    },
                },
                {
                    "kernel_classes": ["B"],
                    "output": "b.json",
                    "returncode": None,
                    "hard_timeout": True,
                    "compiler_cache_runtime": {
                        "tilelang_disable_cache": "0",
                        "cache_dir_initial_empty": True,
                        "tmp_dir_initial_empty": True,
                        "reuse_scope": "within_worker_only",
                        "cleanup_complete": True,
                    },
                },
            ],
        },
    )
    assert summary._scan_inputs_from_shard_index(index_path, environment_path) == [
        (tmp_path / "a.json", environment_path),
        (tmp_path / "b.json", environment_path),
    ]
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["shards"][1]["hard_timeout"] = False
    _write(index_path, index)
    with pytest.raises(ValueError, match="did not close"):
        summary._scan_inputs_from_shard_index(index_path, environment_path)


def test_shard_orchestrator_converts_process_deadline_to_typed_result(
    tmp_path: Path,
) -> None:
    kernel_class = "tileops.kernels.fixture.Kernel"
    test_id = "tests/test_fixture.py::test_kernel"
    reconciliation_path = _write(
        tmp_path / "reconciliation.json",
        {
            "representative_test_ids": [test_id],
            "rows": [
                {
                    "kernel_class": kernel_class,
                    "representative": {
                        "test_id": test_id,
                        "kernel_call_arguments": {
                            "positional": [],
                            "keyword": {},
                        },
                        "selected_kernel": {"kernel_config": {"threads": 128}},
                    },
                }
            ],
        },
    )
    environment_path = _write(
        tmp_path / "environment.json",
        {"frozen": True, "compiler_cache_policy": _cache_policy()},
    )
    output_dir = tmp_path / "shards"
    argv = [
        "run_tileops_cache_stage5_shards.py",
        "--reconciliation",
        str(reconciliation_path),
        "--tileops-root",
        str(tmp_path),
        "--environment",
        str(environment_path),
        "--output-dir",
        str(output_dir),
        "--batch-size",
        "1",
        "--kernel-class",
        kernel_class,
        "--per-test-timeout-seconds",
        "5",
        "--worker-timeout-grace-seconds",
        "2",
    ]
    with (
        patch.object(sys, "argv", argv),
        patch.object(
            shards,
            "_run_isolated_worker",
            return_value=(None, True),
        ) as run,
        patch.object(shards.time, "sleep") as sleep,
    ):
        assert shards.main() == 0
    assert (
        run.call_args.kwargs["environment"]["TILESIGHT_TILEOPS_ISOLATED_WORKER"]
        == "1"
    )
    assert run.call_args.kwargs["environment"]["TILELANG_DISABLE_CACHE"] == "0"
    sleep.assert_called_once_with(15.0)
    index = json.loads((output_dir / "index.json").read_text(encoding="utf-8"))
    assert index["complete"] is True
    assert index["shards"][0]["hard_timeout"] is True
    assert index["shards"][0]["compiler_cache_runtime"]["cleanup_complete"] is True
    observation = json.loads(
        (output_dir / "shard-000.json").read_text(encoding="utf-8")
    )
    assert observation["stage5_worker_hard_timeout"] is True
    assert observation["profile_observations"][0]["timeout_seconds"] == 7.0


def test_isolated_worker_returns_and_times_out_cleanly(tmp_path: Path) -> None:
    environment = dict(os.environ)
    completed, timed_out = shards._run_isolated_worker(
        [sys.executable, "-c", "pass"],
        environment=environment,
        timeout_seconds=5.0,
        log_path=tmp_path / "completed.log",
    )
    assert (completed, timed_out) == (0, False)

    completed, timed_out = shards._run_isolated_worker(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        environment=environment,
        timeout_seconds=0.1,
        log_path=tmp_path / "timeout.log",
    )
    assert (completed, timed_out) == (None, True)

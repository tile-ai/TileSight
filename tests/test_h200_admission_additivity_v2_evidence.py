from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from tools.analyze_h200_admission_additivity_v2 import _load_results
from tools.h200_admission_additivity_v2 import build_additivity_v2_manifest
from tools.run_h200_admission_additivity_v2 import STORE_SYMBOLS, ZERO_SYMBOL
from tools.tileops_cupti_validation import (
    file_sha256,
    read_cupti_kernel_statistics,
    stable_json_digest,
)


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _seal(value: dict, field: str) -> dict:
    value[field] = stable_json_digest(value)
    return value


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fixture(root: Path) -> tuple[dict, Path, Path, Path, Path]:
    full = build_additivity_v2_manifest()
    manifest = {
        **full,
        "cases": full["cases"][:2],
        "case_count": 2,
        "pair_count": 1,
    }
    manifest_path = root / "manifest.json"
    _write_json(manifest_path, manifest)
    cuda_source = root / "control.cu"
    runner = root / "runner.py"
    cuda_source.write_text("source", encoding="utf-8")
    runner.write_text("runner", encoding="utf-8")
    binary = root / "h200-admission-additivity-v2-control"
    sass = root / "h200-admission-additivity-v2-control.sass"
    binary.write_bytes(b"binary")
    sass.write_text("sass", encoding="utf-8")
    compilation = _seal(
        {
            "schema_version": "h200-admission-additivity-compilation/v2",
            "cuda_source_sha256": file_sha256(cuda_source),
            "binary_sha256": file_sha256(binary),
            "sass_sha256": file_sha256(sass),
            "source_lane_major_formula_verified": True,
            "zero_work_sass_has_data_memory_instruction": False,
            "store_sass_facts": {
                str(payload): {
                    "symbol": symbol,
                    "has_global_store": True,
                    "has_undeclared_load_tma_atomic": False,
                }
                for payload, symbol in STORE_SYMBOLS.items()
            },
        },
        "compilation_digest",
    )
    _write_json(root / "compilation.json", compilation)

    zero_case, nonzero_case = manifest["cases"]
    pair_id = zero_case["pair_id"]
    parameters = nonzero_case["parameters"]
    run = _seal(
        {
            "schema_version": "h200-admission-additivity-run/v2",
            "split_inventory_digest": manifest["inventory_digest"],
            "split_manifest_sha256": file_sha256(manifest_path),
            "target": manifest["target"],
            "cuda_source_sha256": file_sha256(cuda_source),
            "runner_sha256": file_sha256(runner),
            "compilation_digest": compilation["compilation_digest"],
            "capture_contract": manifest["capture_contract"],
            "memory_contract": manifest["memory_contract"],
            "pair_ids": [pair_id],
            "gpu_uuid": "GPU-test",
        },
        "run_identity_digest",
    )
    _write_json(root / "run-identity.json", run)

    pair_dir = root / pair_id.replace(".", "-")
    pair_dir.mkdir()
    summary = pair_dir / "kernel-summary.csv"
    trace = pair_dir / "kernel-trace.csv"
    payload = parameters["payload_bytes_per_cta"]
    store_symbol = STORE_SYMBOLS[payload]
    _write_csv(
        summary,
        [
            {
                "Time (%)": 33.3,
                "Total Time (ns)": 20000,
                "Instances": 20,
                "Avg (ns)": 1000,
                "Med (ns)": 1000,
                "Min (ns)": 1000,
                "Max (ns)": 1000,
                "StdDev (ns)": 0,
                "Name": ZERO_SYMBOL,
            },
            {
                "Time (%)": 66.7,
                "Total Time (ns)": 40000,
                "Instances": 20,
                "Avg (ns)": 2000,
                "Med (ns)": 2000,
                "Min (ns)": 2000,
                "Max (ns)": 2000,
                "StdDev (ns)": 0,
                "Name": store_symbol,
            },
        ],
        [
            "Time (%)",
            "Total Time (ns)",
            "Instances",
            "Avg (ns)",
            "Med (ns)",
            "Min (ns)",
            "Max (ns)",
            "StdDev (ns)",
            "Name",
        ],
    )
    trace_rows = []
    start = 0
    for repetition in range(20):
        symbols = (
            (ZERO_SYMBOL, store_symbol)
            if repetition % 2 == 0
            else (store_symbol, ZERO_SYMBOL)
        )
        for symbol in symbols:
            duration = 1000 if symbol == ZERO_SYMBOL else 2000
            trace_rows.append(
                {
                    "Start (ns)": start,
                    "Duration (ns)": duration,
                    "GrdX": parameters["active_ctas"],
                    "GrdY": 1,
                    "GrdZ": 1,
                    "BlkX": parameters["threads_per_cta"],
                    "BlkY": 1,
                    "BlkZ": 1,
                    "Reg/Trd": 16,
                    "StcSMem (MB)": "0.000",
                    "DymSMem (MB)": "0.116",
                    "Name": symbol,
                }
            )
            start += duration
    trace_fields = [
        "Start (ns)",
        "Duration (ns)",
        "GrdX",
        "GrdY",
        "GrdZ",
        "BlkX",
        "BlkY",
        "BlkZ",
        "Reg/Trd",
        "StcSMem (MB)",
        "DymSMem (MB)",
        "Name",
    ]
    _write_csv(trace, trace_rows, trace_fields)
    zero_statistics = read_cupti_kernel_statistics(
        summary, trace, expected_instances=20, expected_kernel_name=ZERO_SYMBOL
    )
    nonzero_statistics = read_cupti_kernel_statistics(
        summary, trace, expected_instances=20, expected_kernel_name=store_symbol
    )
    output_per_launch = parameters["active_ctas"] * payload
    allocation = output_per_launch * 25
    metadata = {
        "schema_version": "h200-admission-additivity-control/v2",
        "allocation_bytes": allocation,
        "captured_launches_per_body": 20,
        "counterbalanced_order": "even:zero-store;odd:store-zero",
        "cuda_events_used": False,
        "dynamic_shared_bytes_per_cta": 115968,
        "free_memory_before_bytes": allocation + 20 * 1024**3,
        "free_memory_after_release_bytes": 20 * 1024**3,
        "free_memory_reserve_bytes": manifest["memory_contract"][
            "free_memory_reserve_bytes"
        ],
        "gpu_name": manifest["target"]["gpu"],
        "grid_ctas": parameters["active_ctas"],
        "intervals_disjoint": True,
        "launch_base_alignment_bytes": 128,
        "launch_base_offsets_bytes": [index * output_per_launch for index in range(25)],
        "measurement_repetitions": 20,
        "observed_store_resident_ctas_per_sm": parameters[
            "requested_resident_ctas_per_sm"
        ],
        "observed_zero_resident_ctas_per_sm": parameters[
            "requested_resident_ctas_per_sm"
        ],
        "output_budget_bytes": manifest["memory_contract"]["output_budget_bytes"],
        "output_released": True,
        "payload_bytes_per_cta": payload,
        "requested_resident_ctas_per_sm": parameters[
            "requested_resident_ctas_per_sm"
        ],
        "same_dynamic_shared_bytes": True,
        "sm_count": manifest["target"]["sm_count"],
        "store_symbol": store_symbol,
        "threads_per_cta": parameters["threads_per_cta"],
        "timing_source": "external CUPTI activity",
        "warmup_launches_per_body": 5,
        "zero_symbol": ZERO_SYMBOL,
    }
    _write_json(pair_dir / "metadata.json", metadata)
    monitor = _seal(
        {
            "schema_version": "h200-calibration-gpu-monitor/v1",
            "interval_seconds": 0.2,
            "samples": [
                {
                    "foreign_compute_pids": [],
                    "clock_valid": True,
                    "gpu_state": {
                        "uuid": "GPU-test",
                        "name": "NVIDIA H200",
                        "clocks.current.sm": 1500,
                        "clocks.current.memory": 3201,
                    },
                }
            ],
        },
        "monitor_digest",
    )
    _write_json(pair_dir / "gpu-monitor.json", monitor)
    (pair_dir / "capture.nsys-rep").write_bytes(b"nsys")
    raw_tuples = [
        {
            "repetition": index,
            "zero_activity_s": zero_statistics.durations_s[index],
            "nonzero_activity_s": nonzero_statistics.durations_s[index],
        }
        for index in range(20)
    ]
    artifact_names = {
        "nsys_report": "capture.nsys-rep",
        "metadata": "metadata.json",
        "summary": "kernel-summary.csv",
        "trace": "kernel-trace.csv",
        "gpu_monitor": "gpu-monitor.json",
    }
    result = _seal(
        {
            "schema_version": "h200-admission-additivity-result/v2",
            "status": "comparable",
            "pair_id": pair_id,
            "run_identity_digest": run["run_identity_digest"],
            "gpu_uuid": "GPU-test",
            "body_cases": {
                "zero": {
                    "case_id": zero_case["case_id"],
                    "case_spec_digest": zero_case["case_spec_digest"],
                },
                "nonzero": {
                    "case_id": nonzero_case["case_id"],
                    "case_spec_digest": nonzero_case["case_spec_digest"],
                },
            },
            "parameters": parameters,
            "compiled_symbols": {"zero": ZERO_SYMBOL, "nonzero": store_symbol},
            "zero_measurement": json.loads(json.dumps(asdict(zero_statistics))),
            "nonzero_measurement": json.loads(json.dumps(asdict(nonzero_statistics))),
            "raw_observation_tuples": raw_tuples,
            "artifact_sha256": {
                role: file_sha256(pair_dir / filename)
                for role, filename in artifact_names.items()
            },
        },
        "result_digest",
    )
    _write_json(pair_dir / "result.json", result)
    index = _seal(
        {
            "schema_version": "h200-admission-additivity-index/v2",
            "complete": True,
            "expected_pair_count": 1,
            "completed_pair_count": 1,
            "results": [result],
        },
        "index_digest",
    )
    index_path = root / "index.json"
    _write_json(index_path, index)
    return manifest, manifest_path, index_path, cuda_source, runner


def test_analyzer_revalidates_complete_raw_evidence(tmp_path: Path) -> None:
    manifest, manifest_path, index_path, cuda_source, runner = _fixture(tmp_path)
    results, sources = _load_results(
        manifest_path=manifest_path,
        manifest=manifest,
        index_paths=[index_path],
        cuda_source=cuda_source,
        runner=runner,
    )
    assert len(results) == len(sources) == 1


@pytest.mark.parametrize(
    ("relative_path", "message"),
    [
        ("h200-admission-additivity-v2-control", "binary evidence"),
        ("h200-admission-additivity-v2-control.sass", "SASS evidence"),
        ("PAIR/result.json", "result.json"),
        ("PAIR/kernel-trace.csv", "raw artifact differs: trace"),
        ("PAIR/gpu-monitor.json", "raw artifact differs: gpu_monitor"),
    ],
)
def test_analyzer_rejects_tampered_evidence(
    tmp_path: Path, relative_path: str, message: str
) -> None:
    manifest, manifest_path, index_path, cuda_source, runner = _fixture(tmp_path)
    pair_id = manifest["cases"][0]["pair_id"]
    target = relative_path.replace("PAIR", pair_id.replace(".", "-"))
    (tmp_path / target).write_bytes(b"tampered")
    with pytest.raises(ValueError, match=message):
        _load_results(
            manifest_path=manifest_path,
            manifest=manifest,
            index_paths=[index_path],
            cuda_source=cuda_source,
            runner=runner,
        )


def test_analyzer_recomputes_clock_validity_from_raw_gpu_state(tmp_path: Path) -> None:
    manifest, manifest_path, index_path, cuda_source, runner = _fixture(tmp_path)
    pair_id = manifest["cases"][0]["pair_id"]
    pair_dir = tmp_path / pair_id.replace(".", "-")
    monitor_path = pair_dir / "gpu-monitor.json"
    monitor = json.loads(monitor_path.read_text(encoding="utf-8"))
    monitor["samples"][0]["gpu_state"]["clocks.current.sm"] = 1499
    monitor["monitor_digest"] = stable_json_digest(
        {key: value for key, value in monitor.items() if key != "monitor_digest"}
    )
    _write_json(monitor_path, monitor)

    result_path = pair_dir / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["artifact_sha256"]["gpu_monitor"] = file_sha256(monitor_path)
    result["result_digest"] = stable_json_digest(
        {key: value for key, value in result.items() if key != "result_digest"}
    )
    _write_json(result_path, result)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["results"] = [result]
    index["index_digest"] = stable_json_digest(
        {key: value for key, value in index.items() if key != "index_digest"}
    )
    _write_json(index_path, index)

    with pytest.raises(ValueError, match="GPU isolation/clock"):
        _load_results(
            manifest_path=manifest_path,
            manifest=manifest,
            index_paths=[index_path],
            cuda_source=cuda_source,
            runner=runner,
        )

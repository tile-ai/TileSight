"""Run the frozen paired H200 admission/body additivity v2 inventory."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_admission_additivity_v2 import validate_additivity_v2_manifest
    from tools.run_h200_admission_split import _wait_for_idle_locked_gpu, _write
    from tools.run_tileops_model_cupti_validation import _gpu_monitor_sample
    from tools.tileops_cupti_validation import (
        file_sha256,
        read_cupti_kernel_statistics,
        retain_proven_owned_compute_pids,
        stable_json_digest,
    )
else:
    from h200_admission_additivity_v2 import validate_additivity_v2_manifest
    from run_h200_admission_split import _wait_for_idle_locked_gpu, _write
    from run_tileops_model_cupti_validation import _gpu_monitor_sample
    from tileops_cupti_validation import (
        file_sha256,
        read_cupti_kernel_statistics,
        retain_proven_owned_compute_pids,
        stable_json_digest,
    )

ZERO_SYMBOL = "h200_additivity_v2_zero_semantic_work"
STORE_SYMBOLS = {
    2048: "h200_additivity_v2_coalesced_store_2k",
    16384: "h200_additivity_v2_coalesced_store_16k",
    65536: "h200_additivity_v2_coalesced_store_64k",
}


def _pairs(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        grouped.setdefault(case["pair_id"], []).append(case)
    result = []
    for pair_id, members in grouped.items():
        if len(members) != 2:
            raise ValueError(f"additivity pair is incomplete: {pair_id}")
        by_body = {item["parameters"]["body"]: item for item in members}
        zero = by_body.pop("zero_semantic_work", None)
        if zero is None or len(by_body) != 1:
            raise ValueError(f"additivity pair has invalid bodies: {pair_id}")
        nonzero = next(iter(by_body.values()))
        frozen = (
            "active_ctas",
            "payload_bytes_per_cta",
            "requested_resident_ctas_per_sm",
            "threads_per_cta",
        )
        if any(
            zero["parameters"][name] != nonzero["parameters"][name]
            for name in frozen
        ):
            raise ValueError(f"additivity pair launch parameters differ: {pair_id}")
        result.append({"pair_id": pair_id, "zero": zero, "nonzero": nonzero})
    return result


def _partition_pairs(
    pairs: list[dict[str, Any]], *, partition_count: int, partition_index: int
) -> list[dict[str, Any]]:
    if partition_count <= 0:
        raise ValueError("partition count must be positive")
    if not 0 <= partition_index < partition_count:
        raise ValueError("partition index is outside partition count")
    return [
        pair
        for index, pair in enumerate(pairs)
        if index % partition_count == partition_index
    ]


def _sass_function(text: str, symbol: str) -> str:
    match = re.search(
        rf"Function\s*:\s*{re.escape(symbol)}(?P<body>.*?)(?:Function\s*:|\Z)",
        text,
        re.DOTALL,
    )
    if match is None:
        raise RuntimeError(f"expected additivity symbol absent from SASS: {symbol}")
    return match.group("body")


def _compile_driver(arguments: argparse.Namespace) -> dict[str, Any]:
    source_text = arguments.cuda_source.read_text(encoding="utf-8")
    normalized_source = re.sub(r"\s+", " ", source_text)
    for required in (
        "linear = i * blockDim.x + threadIdx.x",
        "linear >= kElementsPerCta",
        "blockIdx.x) * kElementsPerCta + linear",
    ):
        if required not in normalized_source:
            raise RuntimeError(f"CUDA source lacks frozen lane-major fact: {required}")

    binary = arguments.output_dir / "h200-admission-additivity-v2-control"
    sass = arguments.output_dir / "h200-admission-additivity-v2-control.sass"
    completed = subprocess.run(
        [
            str(arguments.nvcc),
            "-O3",
            "-std=c++17",
            "-arch=sm_90a",
            str(arguments.cuda_source),
            "-o",
            str(binary),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    (arguments.output_dir / "nvcc.stdout.log").write_text(
        completed.stdout, encoding="utf-8"
    )
    (arguments.output_dir / "nvcc.stderr.log").write_text(
        completed.stderr, encoding="utf-8"
    )
    if completed.returncode != 0:
        raise RuntimeError("nvcc failed to compile additivity v2 control")
    cuobjdump = arguments.nvcc.parent / "cuobjdump"
    dumped = subprocess.run(
        [str(cuobjdump), "--dump-sass", str(binary)],
        check=False,
        capture_output=True,
        text=True,
    )
    sass.write_text(dumped.stdout, encoding="utf-8")
    if dumped.returncode != 0:
        raise RuntimeError("cuobjdump failed for additivity v2 control")

    zero = _sass_function(dumped.stdout, ZERO_SYMBOL)
    data_op = re.compile(r"\b(?:LDG|STG|LDS|STS|LDGSTS|ATOM|RED|TMA|CP\.ASYNC)\b")
    if data_op.search(zero):
        raise RuntimeError("zero-work SASS contains a data-memory instruction")
    store_facts = {}
    undeclared = re.compile(r"\b(?:LDG|ATOM|RED|TMA|CP\.ASYNC)\b")
    for payload, symbol in STORE_SYMBOLS.items():
        body = _sass_function(dumped.stdout, symbol)
        if not re.search(r"\bSTG\b", body):
            raise RuntimeError(f"coalesced-store SASS has no STG: {symbol}")
        if undeclared.search(body):
            raise RuntimeError(f"coalesced-store SASS has undeclared data op: {symbol}")
        store_facts[str(payload)] = {
            "symbol": symbol,
            "has_global_store": True,
            "has_undeclared_load_tma_atomic": False,
        }
    version = subprocess.run(
        [str(arguments.nvcc), "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {
        "binary": binary,
        "sass": sass,
        "cuda_source_sha256": file_sha256(arguments.cuda_source),
        "binary_sha256": file_sha256(binary),
        "sass_sha256": file_sha256(sass),
        "nvcc_version": version.strip(),
        "source_lane_major_formula_verified": True,
        "zero_work_sass_has_data_memory_instruction": False,
        "store_sass_facts": store_facts,
    }


def _trace_order(path: Path, expected_symbols: set[str]) -> list[str]:
    lines = path.read_text(encoding="utf-8-sig", errors="strict").splitlines()
    try:
        header = next(index for index, line in enumerate(lines) if line.startswith("Start (ns)"))
    except StopIteration as error:
        raise ValueError("no CUPTI kernel trace header") from error
    rows = list(csv.DictReader(lines[header:]))
    names = [row.get("Name", "") for row in rows]
    if set(names) != expected_symbols:
        raise ValueError(f"capture contains unexpected kernel activities: {sorted(set(names))}")
    return names


def _expected_order(repetitions: int, store_symbol: str) -> list[str]:
    result = []
    for repetition in range(repetitions):
        result.extend(
            [ZERO_SYMBOL, store_symbol]
            if repetition % 2 == 0
            else [store_symbol, ZERO_SYMBOL]
        )
    return result


def _validate_metadata(
    value: dict[str, Any], *, parameters: dict[str, Any], manifest: dict[str, Any]
) -> None:
    payload = parameters["payload_bytes_per_cta"]
    memory = manifest["memory_contract"]
    capture = manifest["capture_contract"]
    output_per_launch = parameters["active_ctas"] * payload
    expected_allocation = output_per_launch * (
        capture["warmup_repetitions_per_body"] + capture["measurement_repetitions"]
    )
    expected_offsets = [
        index * output_per_launch
        for index in range(
            capture["warmup_repetitions_per_body"]
            + capture["measurement_repetitions"]
        )
    ]
    expected = {
        "schema_version": "h200-admission-additivity-control/v2",
        "allocation_bytes": expected_allocation,
        "captured_launches_per_body": capture["measurement_repetitions"],
        "counterbalanced_order": "even:zero-store;odd:store-zero",
        "cuda_events_used": False,
        "free_memory_reserve_bytes": memory["free_memory_reserve_bytes"],
        "gpu_name": manifest["target"]["gpu"],
        "grid_ctas": parameters["active_ctas"],
        "intervals_disjoint": True,
        "launch_base_alignment_bytes": 128,
        "launch_base_offsets_bytes": expected_offsets,
        "measurement_repetitions": capture["measurement_repetitions"],
        "observed_store_resident_ctas_per_sm": parameters[
            "requested_resident_ctas_per_sm"
        ],
        "observed_zero_resident_ctas_per_sm": parameters[
            "requested_resident_ctas_per_sm"
        ],
        "output_budget_bytes": memory["output_budget_bytes"],
        "output_released": True,
        "payload_bytes_per_cta": payload,
        "requested_resident_ctas_per_sm": parameters[
            "requested_resident_ctas_per_sm"
        ],
        "same_dynamic_shared_bytes": True,
        "sm_count": manifest["target"]["sm_count"],
        "store_symbol": STORE_SYMBOLS[payload],
        "threads_per_cta": parameters["threads_per_cta"],
        "timing_source": "external CUPTI activity",
        "warmup_launches_per_body": capture["warmup_repetitions_per_body"],
        "zero_symbol": ZERO_SYMBOL,
    }
    for name, expected_value in expected.items():
        if value.get(name) != expected_value:
            raise ValueError(f"driver metadata mismatch for {name}")
    if value.get("dynamic_shared_bytes_per_cta", -1) < 0:
        raise ValueError("driver metadata has invalid dynamic shared memory")
    if value.get("allocation_bytes", 0) > value.get("output_budget_bytes", 0):
        raise ValueError("driver exceeded output budget")
    if value.get("free_memory_before_bytes", 0) < (
        value["allocation_bytes"] + value["free_memory_reserve_bytes"]
    ):
        raise ValueError("driver violated free-memory reserve")
    if value.get("free_memory_after_release_bytes", 0) <= 0:
        raise ValueError("driver lacks release evidence")


def _same_physical_launch(zero: dict[str, str], store: dict[str, str]) -> bool:
    fields = ("GrdX", "GrdY", "GrdZ", "BlkX", "BlkY", "BlkZ", "StcSMem (MB)", "DymSMem (MB)")
    return all(zero.get(field) == store.get(field) for field in fields)


def _validate_resumed_result(
    value: dict[str, Any],
    *,
    pair: dict[str, Any],
    pair_dir: Path,
    run_identity_digest: str,
    measurement_repetitions: int,
) -> None:
    digest = value.get("result_digest")
    payload = {name: item for name, item in value.items() if name != "result_digest"}
    if digest != stable_json_digest(payload):
        raise ValueError("resume result digest drifted")
    if value.get("schema_version") != "h200-admission-additivity-result/v2":
        raise ValueError("resume result schema drifted")
    if value.get("status") != "comparable":
        raise ValueError("resume result is not comparable; use a fresh output directory")
    if value.get("pair_id") != pair["pair_id"]:
        raise ValueError("resume result pair identity drifted")
    if value.get("run_identity_digest") != run_identity_digest:
        raise ValueError("resume result run identity drifted")
    expected_cases = {
        name: {
            "case_id": pair[name]["case_id"],
            "case_spec_digest": pair[name]["case_spec_digest"],
        }
        for name in ("zero", "nonzero")
    }
    if value.get("body_cases") != expected_cases:
        raise ValueError("resume result case identity drifted")
    parameters = pair["nonzero"]["parameters"]
    if value.get("parameters") != parameters:
        raise ValueError("resume result parameters drifted")
    expected_symbols = {
        "zero": ZERO_SYMBOL,
        "nonzero": STORE_SYMBOLS[parameters["payload_bytes_per_cta"]],
    }
    if value.get("compiled_symbols") != expected_symbols:
        raise ValueError("resume result symbols drifted")
    for name in ("zero_measurement", "nonzero_measurement"):
        measurement = value.get(name)
        if (
            not isinstance(measurement, dict)
            or measurement.get("instances") != measurement_repetitions
            or not isinstance(measurement.get("durations_s"), list)
            or len(measurement["durations_s"]) != measurement_repetitions
            or not all(item > 0 for item in measurement["durations_s"])
        ):
            raise ValueError(f"resume result {name} is incomplete")
    tuples = value.get("raw_observation_tuples")
    if not isinstance(tuples, list) or len(tuples) != measurement_repetitions:
        raise ValueError("resume result raw tuple count drifted")
    for index, item in enumerate(tuples):
        if (
            not isinstance(item, dict)
            or item.get("repetition") != index
            or item.get("zero_activity_s", 0) <= 0
            or item.get("nonzero_activity_s", 0) <= 0
        ):
            raise ValueError("resume result raw tuple content drifted")
    artifact_names = {
        "nsys_report": "capture.nsys-rep",
        "metadata": "metadata.json",
        "summary": "kernel-summary.csv",
        "trace": "kernel-trace.csv",
        "gpu_monitor": "gpu-monitor.json",
    }
    recorded_artifacts = value.get("artifact_sha256")
    if not isinstance(recorded_artifacts, dict) or set(recorded_artifacts) != set(
        artifact_names
    ):
        raise ValueError("resume result artifact inventory drifted")
    for role, filename in artifact_names.items():
        path = pair_dir / filename
        if not path.is_file() or recorded_artifacts[role] != file_sha256(path):
            raise ValueError(f"resume raw artifact differs: {role}")


def _validate_target_arguments(
    arguments: argparse.Namespace, manifest: dict[str, Any]
) -> None:
    target = manifest["target"]
    if arguments.expected_sm_clock_mhz != target["sm_clock_mhz"]:
        raise ValueError("CLI SM clock differs from frozen manifest target")
    if arguments.expected_memory_clock_mhz != target["memory_clock_mhz"]:
        raise ValueError("CLI memory clock differs from frozen manifest target")


def _run_pair(
    *,
    pair: dict[str, Any],
    pair_dir: Path,
    arguments: argparse.Namespace,
    binary: Path,
    manifest: dict[str, Any],
    run_identity_digest: str,
) -> dict[str, Any]:
    pair_dir.mkdir(parents=True, exist_ok=False)
    prefix = pair_dir / "capture"
    metadata_path = pair_dir / "metadata.json"
    stdout_path = pair_dir / "stdout.log"
    stderr_path = pair_dir / "stderr.log"
    parameters = pair["nonzero"]["parameters"]
    capture = manifest["capture_contract"]
    memory = manifest["memory_contract"]
    command = [
        arguments.nsys,
        "profile",
        "--trace=cuda,nvtx",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--force-overwrite=true",
        "-o",
        str(prefix),
        str(binary),
        "--grid-ctas",
        str(parameters["active_ctas"]),
        "--threads",
        str(parameters["threads_per_cta"]),
        "--requested-resident-ctas-per-sm",
        str(parameters["requested_resident_ctas_per_sm"]),
        "--payload-bytes",
        str(parameters["payload_bytes_per_cta"]),
        "--warmup",
        str(capture["warmup_repetitions_per_body"]),
        "--repetitions",
        str(capture["measurement_repetitions"]),
        "--output-budget-bytes",
        str(memory["output_budget_bytes"]),
        "--free-memory-reserve-bytes",
        str(memory["free_memory_reserve_bytes"]),
        "--metadata-output",
        str(metadata_path),
    ]
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = str(arguments.device)
    started = time.monotonic()
    samples: list[dict[str, Any]] = []
    owned_compute_pids: set[int] = set()
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        process = subprocess.Popen(command, env=environment, stdout=stdout, stderr=stderr)
        deadline = started + arguments.case_timeout_seconds
        while process.poll() is None:
            if time.monotonic() >= deadline:
                process.kill()
                process.wait()
                raise TimeoutError(f"additivity capture timed out: {pair['pair_id']}")
            sample = _gpu_monitor_sample(
                device=arguments.device,
                root_pid=process.pid,
                expected_sm_clock_mhz=arguments.expected_sm_clock_mhz,
                expected_memory_clock_mhz=arguments.expected_memory_clock_mhz,
            )
            retain_proven_owned_compute_pids(sample, owned_compute_pids)
            samples.append(sample)
            time.sleep(arguments.gpu_monitor_interval_seconds)
    if process.returncode != 0:
        stderr_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-1000:]
        raise RuntimeError(f"nsys returned {process.returncode}: {stderr_tail}")
    monitor = {
        "schema_version": "h200-calibration-gpu-monitor/v1",
        "interval_seconds": arguments.gpu_monitor_interval_seconds,
        "samples": samples,
    }
    monitor["monitor_digest"] = stable_json_digest(monitor)
    monitor_path = pair_dir / "gpu-monitor.json"
    _write(monitor_path, monitor)
    if not samples or any(sample["foreign_compute_pids"] for sample in samples):
        raise RuntimeError(f"GPU isolation failed: {pair['pair_id']}")
    if not all(sample["clock_valid"] for sample in samples):
        raise RuntimeError(f"GPU clock contract failed: {pair['pair_id']}")

    report = Path(f"{prefix}.nsys-rep")
    summary = pair_dir / "kernel-summary.csv"
    trace = pair_dir / "kernel-trace.csv"
    for report_name, destination in (
        ("cuda_gpu_kern_sum", summary),
        ("cuda_gpu_trace", trace),
    ):
        completed = subprocess.run(
            [
                arguments.nsys,
                "stats",
                "--force-export=true",
                "--report",
                report_name,
                "--format",
                "csv",
                str(report),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        destination.write_text(completed.stdout, encoding="utf-8")
        if completed.returncode != 0:
            raise RuntimeError(f"nsys stats failed: {pair['pair_id']}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    _validate_metadata(metadata, parameters=parameters, manifest=manifest)
    repetitions = capture["measurement_repetitions"]
    store_symbol = STORE_SYMBOLS[parameters["payload_bytes_per_cta"]]
    zero_statistics = read_cupti_kernel_statistics(
        summary,
        trace,
        expected_instances=repetitions,
        expected_kernel_name=ZERO_SYMBOL,
    )
    store_statistics = read_cupti_kernel_statistics(
        summary,
        trace,
        expected_instances=repetitions,
        expected_kernel_name=store_symbol,
    )
    names = _trace_order(trace, {ZERO_SYMBOL, store_symbol})
    if names != _expected_order(repetitions, store_symbol):
        raise ValueError("CUPTI trace does not match frozen AB/BA order")
    zero_signature = dict(zero_statistics.launch_signature)
    store_signature = dict(store_statistics.launch_signature)
    if not _same_physical_launch(zero_signature, store_signature):
        raise ValueError("zero/store CUPTI physical launch signatures differ")
    raw_tuples = [
        {"repetition": index, "zero_activity_s": zero, "nonzero_activity_s": store}
        for index, (zero, store) in enumerate(
            zip(
                zero_statistics.durations_s,
                store_statistics.durations_s,
                strict=True,
            )
        )
    ]
    result = {
        "schema_version": "h200-admission-additivity-result/v2",
        "status": "comparable",
        "pair_id": pair["pair_id"],
        "run_identity_digest": run_identity_digest,
        "gpu_uuid": samples[0]["gpu_state"]["uuid"],
        "body_cases": {
            "zero": {
                "case_id": pair["zero"]["case_id"],
                "case_spec_digest": pair["zero"]["case_spec_digest"],
            },
            "nonzero": {
                "case_id": pair["nonzero"]["case_id"],
                "case_spec_digest": pair["nonzero"]["case_spec_digest"],
            },
        },
        "parameters": parameters,
        "compiled_symbols": {"zero": ZERO_SYMBOL, "nonzero": store_symbol},
        "dynamic_shared_bytes_per_cta": metadata[
            "dynamic_shared_bytes_per_cta"
        ],
        "zero_measurement": asdict(zero_statistics),
        "nonzero_measurement": asdict(store_statistics),
        "raw_observation_tuples": raw_tuples,
        "memory_evidence": {
            name: metadata[name]
            for name in (
                "allocation_bytes",
                "free_memory_before_bytes",
                "free_memory_after_release_bytes",
                "free_memory_reserve_bytes",
                "output_budget_bytes",
                "output_released",
                "launch_base_offsets_bytes",
                "intervals_disjoint",
            )
        },
        "wall_time_s": time.monotonic() - started,
        "artifact_sha256": {
            "nsys_report": file_sha256(report),
            "metadata": file_sha256(metadata_path),
            "summary": file_sha256(summary),
            "trace": file_sha256(trace),
            "gpu_monitor": file_sha256(monitor_path),
        },
    }
    result["result_digest"] = stable_json_digest(result)
    _write(pair_dir / "result.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--cuda-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--expected-sm-clock-mhz", type=int, default=1500)
    parser.add_argument("--expected-memory-clock-mhz", type=int, default=3201)
    parser.add_argument("--partition-count", type=int, default=1)
    parser.add_argument("--partition-index", type=int, default=0)
    parser.add_argument("--case-timeout-seconds", type=float, default=600.0)
    parser.add_argument("--gpu-monitor-interval-seconds", type=float, default=0.2)
    parser.add_argument("--initial-stable-idle-seconds", type=float, default=60.0)
    parser.add_argument("--inter-case-stable-idle-seconds", type=float, default=0.75)
    parser.add_argument("--idle-wait-timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--nsys", default="nsys")
    parser.add_argument("--nvcc", type=Path, default=Path("/usr/local/cuda/bin/nvcc"))
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()

    manifest = json.loads(arguments.split_manifest.read_text(encoding="utf-8"))
    validate_additivity_v2_manifest(manifest)
    _validate_target_arguments(arguments, manifest)
    source_contract = manifest["source_contract"]
    if file_sha256(arguments.cuda_source) != source_contract["capture_cuda_source_sha256"]:
        raise ValueError("CUDA capture source differs from frozen manifest")
    if file_sha256(Path(__file__)) != source_contract["capture_runner_sha256"]:
        raise ValueError("capture runner differs from frozen manifest")
    selected = _partition_pairs(
        _pairs(manifest["cases"]),
        partition_count=arguments.partition_count,
        partition_index=arguments.partition_index,
    )
    if arguments.output_dir.exists() and not arguments.resume:
        parser.error("--output-dir must be fresh unless --resume is supplied")
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    compilation_path = arguments.output_dir / "compilation.json"
    if arguments.resume and compilation_path.is_file():
        compilation = json.loads(compilation_path.read_text(encoding="utf-8"))
        binary = arguments.output_dir / "h200-admission-additivity-v2-control"
        sass = arguments.output_dir / "h200-admission-additivity-v2-control.sass"
        compilation_payload = {
            name: item
            for name, item in compilation.items()
            if name != "compilation_digest"
        }
        if compilation.get("compilation_digest") != stable_json_digest(
            compilation_payload
        ):
            raise ValueError("resume compilation digest drifted")
        if compilation.get("cuda_source_sha256") != file_sha256(arguments.cuda_source):
            raise ValueError("resume CUDA source differs from compiled source")
        if not binary.is_file() or compilation["binary_sha256"] != file_sha256(binary):
            raise ValueError("resume binary does not match compilation evidence")
        if not sass.is_file() or compilation["sass_sha256"] != file_sha256(sass):
            raise ValueError("resume SASS does not match compilation evidence")
    else:
        compilation = _compile_driver(arguments)
        binary = compilation.pop("binary")
        compilation.pop("sass")
        compilation["schema_version"] = "h200-admission-additivity-compilation/v2"
        compilation["compilation_digest"] = stable_json_digest(compilation)
        _write(compilation_path, compilation)

    gpu = _wait_for_idle_locked_gpu(
        arguments, stable_seconds=arguments.initial_stable_idle_seconds
    )
    if gpu.get("name") != manifest["target"]["gpu"]:
        raise ValueError("physical GPU name differs from frozen manifest target")
    run_identity = {
        "schema_version": "h200-admission-additivity-run/v2",
        "split_manifest_sha256": file_sha256(arguments.split_manifest),
        "split_inventory_digest": manifest["inventory_digest"],
        "cuda_source_sha256": file_sha256(arguments.cuda_source),
        "runner_sha256": file_sha256(Path(__file__)),
        "compilation_digest": compilation["compilation_digest"],
        "device": arguments.device,
        "gpu_uuid": gpu["uuid"],
        "target": manifest["target"],
        "sm_clock_mhz": arguments.expected_sm_clock_mhz,
        "memory_clock_mhz": arguments.expected_memory_clock_mhz,
        "partition_count": arguments.partition_count,
        "partition_index": arguments.partition_index,
        "pair_ids": [item["pair_id"] for item in selected],
        "capture_contract": manifest["capture_contract"],
        "memory_contract": manifest["memory_contract"],
    }
    run_identity["run_identity_digest"] = stable_json_digest(run_identity)
    identity_path = arguments.output_dir / "run-identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != run_identity:
            raise ValueError("resume identity does not match frozen additivity run")
    else:
        _write(identity_path, run_identity)

    results = []
    for pair in selected:
        pair_dir = arguments.output_dir / pair["pair_id"].replace(".", "-")
        result_path = pair_dir / "result.json"
        if arguments.resume and result_path.is_file():
            resumed = json.loads(result_path.read_text(encoding="utf-8"))
            _validate_resumed_result(
                resumed,
                pair=pair,
                pair_dir=pair_dir,
                run_identity_digest=run_identity["run_identity_digest"],
                measurement_repetitions=manifest["capture_contract"][
                    "measurement_repetitions"
                ],
            )
            results.append(resumed)
            continue
        try:
            _wait_for_idle_locked_gpu(
                arguments,
                stable_seconds=arguments.inter_case_stable_idle_seconds,
            )
            result = _run_pair(
                pair=pair,
                pair_dir=pair_dir,
                arguments=arguments,
                binary=binary,
                manifest=manifest,
                run_identity_digest=run_identity["run_identity_digest"],
            )
        except Exception as error:  # noqa: BLE001 - durable failure evidence
            message = str(error)
            result = {
                "schema_version": "h200-admission-additivity-result/v2",
                "status": (
                    "resource_exhausted" if "resource_exhausted" in message else "failed"
                ),
                "pair_id": pair["pair_id"],
                "run_identity_digest": run_identity["run_identity_digest"],
                "body_cases": {
                    name: {
                        "case_id": pair[name]["case_id"],
                        "case_spec_digest": pair[name]["case_spec_digest"],
                    }
                    for name in ("zero", "nonzero")
                },
                "error_type": type(error).__name__,
                "error": message,
            }
            result["result_digest"] = stable_json_digest(result)
            pair_dir.mkdir(parents=True, exist_ok=True)
            _write(result_path, result)
        results.append(result)
        index = {
            "schema_version": "h200-admission-additivity-index/v2",
            "complete": False,
            "expected_pair_count": len(selected),
            "completed_pair_count": len(results),
            "results": results,
        }
        _write(arguments.output_dir / "index.json", index)
        if result["status"] != "comparable":
            return 1
    index = {
        "schema_version": "h200-admission-additivity-index/v2",
        "complete": True,
        "expected_pair_count": len(selected),
        "completed_pair_count": len(results),
        "results": results,
    }
    index["index_digest"] = stable_json_digest(index)
    _write(arguments.output_dir / "index.json", index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

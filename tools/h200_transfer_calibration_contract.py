"""Shared source, SASS, and observation contracts for H200 transfer calibration."""

from __future__ import annotations

import csv
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ZERO_SYMBOL = "h200_transfer_zero_work"
STORE_SYMBOLS = {
    4: "h200_transfer_store_4b",
    8: "h200_transfer_store_8b",
    16: "h200_transfer_store_16b",
}


def sass_function(text: str, symbol: str) -> str:
    """Return one named function body from cuobjdump output."""

    match = re.search(
        rf"Function\s*:\s*{re.escape(symbol)}(?P<body>.*?)(?:Function\s*:|\Z)",
        text,
        re.DOTALL,
    )
    if match is None:
        raise ValueError(f"expected transfer symbol absent from SASS: {symbol}")
    return match.group("body")


def verify_source_and_sass(source_text: str, sass_text: str) -> dict[str, Any]:
    """Prove the lane-major source contract and the declared data instructions."""

    normalized = re.sub(r"\s+", " ", source_text)
    required_source = (
        "threadIdx.x >= participating_threads",
        "round * participating_threads + threadIdx.x",
        "logical >= total_access_count",
        "blockIdx.x) * total_access_count + logical",
    )
    for fact in required_source:
        if fact not in normalized:
            raise ValueError(f"CUDA source lacks frozen access fact: {fact}")

    data_op = re.compile(r"\b(?:LDG|STG|LDS|STS|LDGSTS|ATOM|RED|TMA|CP\.ASYNC)\b")
    zero_body = sass_function(sass_text, ZERO_SYMBOL)
    if data_op.search(zero_body):
        raise ValueError("zero-work SASS contains a data-memory instruction")

    forbidden_store_op = re.compile(r"\b(?:LDG|ATOM|RED|TMA|CP\.ASYNC)\b")
    expected_width = {4: r"\bSTG\.E\b", 8: r"\bSTG\.E\.64\b", 16: r"\bSTG\.E\.128\b"}
    stores: dict[str, Any] = {}
    for width, symbol in STORE_SYMBOLS.items():
        body = sass_function(sass_text, symbol)
        if re.search(expected_width[width], body) is None:
            raise ValueError(f"store SASS width does not match {width} bytes: {symbol}")
        if forbidden_store_op.search(body):
            raise ValueError(f"store SASS has undeclared data operation: {symbol}")
        stores[str(width)] = {
            "symbol": symbol,
            "semantic_access_bytes": width,
            "global_store_width_verified": True,
            "undeclared_load_tma_atomic": False,
        }
    return {
        "source_lane_major_formula_verified": True,
        "zero_work_sass_has_data_memory_instruction": False,
        "store_sass_facts": stores,
    }


def expected_trace_order(repetitions: int, store_symbol: str) -> list[str]:
    """Return the counterbalanced zero/store activity order."""

    result: list[str] = []
    for repetition in range(repetitions):
        result.extend(
            [ZERO_SYMBOL, store_symbol]
            if repetition % 2 == 0
            else [store_symbol, ZERO_SYMBOL]
        )
    return result


def read_trace_order(path: Path, expected_symbols: set[str]) -> list[str]:
    """Read CUDA activity order from an Nsight Systems CSV report."""

    lines = path.read_text(encoding="utf-8-sig", errors="strict").splitlines()
    try:
        header = next(
            index for index, line in enumerate(lines) if line.startswith("Start (ns)")
        )
    except StopIteration as error:
        raise ValueError("no CUPTI kernel trace header") from error
    rows = list(csv.DictReader(lines[header:]))
    names = [row.get("Name", "") for row in rows]
    if set(names) != expected_symbols:
        raise ValueError(
            f"capture contains unexpected kernel activities: {sorted(set(names))}"
        )
    return names


def validate_driver_metadata(
    value: Mapping[str, Any],
    *,
    stimulus: Mapping[str, Any],
    capture_contract: Mapping[str, Any],
    memory_contract: Mapping[str, Any],
    target: Mapping[str, Any],
) -> None:
    """Validate that the compiled workload executed the frozen stimulus exactly."""

    launch_bytes = int(stimulus["grid_ctas"]) * int(
        stimulus["total_logical_bytes_per_cta"]
    )
    launch_pitch_bytes = (launch_bytes + 127) // 128 * 128
    launch_count = int(capture_contract["warmup_repetitions_per_body"]) + int(
        capture_contract["measurement_repetitions"]
    )
    expected_offsets = [index * launch_pitch_bytes for index in range(launch_count)]
    expected = {
        "schema_version": "h200-transfer-control/v1",
        "allocation_bytes": launch_pitch_bytes * launch_count,
        "block_threads": stimulus["block_threads"],
        "captured_launches_per_body": capture_contract["measurement_repetitions"],
        "cuda_events_used": False,
        "free_memory_reserve_bytes": memory_contract["free_memory_reserve_bytes"],
        "gpu_name": target["gpu"],
        "grid_ctas": stimulus["grid_ctas"],
        "intervals_disjoint": True,
        "launch_base_alignment_bytes": 128,
        "launch_base_offsets_bytes": expected_offsets,
        "launch_pitch_bytes": launch_pitch_bytes,
        "max_accesses_per_thread": stimulus["max_accesses_per_thread"],
        "measurement_repetitions": capture_contract["measurement_repetitions"],
        "observed_store_resident_ctas_per_sm": stimulus[
            "requested_resident_ctas_per_sm"
        ],
        "observed_zero_resident_ctas_per_sm": stimulus[
            "requested_resident_ctas_per_sm"
        ],
        "output_budget_bytes": memory_contract["output_budget_bytes"],
        "output_released": True,
        "participating_threads": stimulus["participating_threads"],
        "requested_resident_ctas_per_sm": stimulus["requested_resident_ctas_per_sm"],
        "semantic_access_bytes": stimulus["semantic_access_bytes"],
        "sm_count": target["sm_count"],
        "store_symbol": STORE_SYMBOLS[int(stimulus["semantic_access_bytes"])],
        "timing_source": "external CUPTI activity",
        "total_access_count": stimulus["total_access_count"],
        "total_logical_bytes_per_cta": stimulus["total_logical_bytes_per_cta"],
        "warmup_launches_per_body": capture_contract["warmup_repetitions_per_body"],
        "zero_symbol": ZERO_SYMBOL,
    }
    for name, expected_value in expected.items():
        if value.get(name) != expected_value:
            raise ValueError(f"transfer driver metadata mismatch for {name}")
    if int(value.get("dynamic_shared_bytes_per_cta", -1)) < 0:
        raise ValueError("transfer driver metadata has invalid dynamic shared memory")
    if int(value.get("free_memory_before_bytes", 0)) < int(
        value["allocation_bytes"]
    ) + int(value["free_memory_reserve_bytes"]):
        raise ValueError("transfer driver violated the free-memory reserve")
    if int(value.get("free_memory_after_release_bytes", 0)) <= 0:
        raise ValueError("transfer driver lacks release evidence")
    if int(value["allocation_bytes"]) > int(value["output_budget_bytes"]):
        raise ValueError("transfer driver exceeded its output budget")

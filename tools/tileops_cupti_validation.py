"""Auditable TileOps model-versus-CUPTI comparison helpers.

This module contains no profiling side effects.  It parses the two CSV reports
emitted by ``nsys stats``, enforces the single-kernel comparison contract, and
joins that evidence to one full-kernel model result.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean, median, pstdev
from typing import Any


@dataclass(frozen=True)
class CuptiKernelStatistics:
    """CUPTI Activity durations for one exact captured kernel name."""

    kernel_name: str
    instances: int
    mean_s: float
    median_s: float
    p10_s: float
    p90_s: float
    minimum_s: float
    maximum_s: float
    standard_deviation_s: float
    durations_s: tuple[float, ...]


@dataclass(frozen=True)
class ModelCuptiComparison:
    """One like-for-like full-kernel timing comparison."""

    kernel_class: str
    test_id: str
    model_s: float
    measured_s: float
    signed_relative_error: float
    absolute_relative_error: float
    within_25_percent: bool


def _read_csv_rows(path: str | Path, header_prefix: str) -> list[dict[str, str]]:
    source = Path(path)
    lines = source.read_text(encoding="utf-8-sig", errors="strict").splitlines()
    try:
        header_index = next(
            index for index, line in enumerate(lines) if line.startswith(header_prefix)
        )
    except StopIteration as error:
        raise ValueError(f"no {header_prefix!r} CSV header in {source}") from error
    return list(csv.DictReader(lines[header_index:]))


def _linear_percentile(values: Sequence[float], percentile: float) -> float:
    """Return a deterministic linearly interpolated percentile."""

    if not values:
        raise ValueError("a percentile needs at least one value")
    if not 0.0 <= percentile <= 1.0:
        raise ValueError("percentile must be in [0, 1]")
    ordered = sorted(values)
    position = percentile * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def read_cupti_kernel_statistics(
    summary_path: str | Path,
    trace_path: str | Path,
    *,
    expected_instances: int,
) -> CuptiKernelStatistics:
    """Parse and validate one single-kernel CUPTI capture.

    Kernel identity is intentionally taken from the CUPTI reports rather than
    guessed from a TileLang or Python function name.  The capture is comparable
    only when both reports contain exactly one kernel name and exactly the
    requested number of launches.
    """

    if expected_instances <= 0:
        raise ValueError("expected_instances must be positive")
    summary_rows = _read_csv_rows(summary_path, "Time (%)")
    if len(summary_rows) != 1:
        raise ValueError(
            "CUPTI capture must contain exactly one kernel summary row; "
            f"found {len(summary_rows)}"
        )
    summary = summary_rows[0]
    summary_name = summary.get("Name", "")
    summary_instances = int(summary["Instances"])
    if summary_instances != expected_instances:
        raise ValueError(
            f"CUPTI summary has {summary_instances} launches, expected "
            f"{expected_instances}"
        )

    trace_rows = _read_csv_rows(trace_path, "Start (ns)")
    trace_names = {row.get("Name", "") for row in trace_rows}
    if trace_names != {summary_name}:
        raise ValueError(
            "CUPTI summary/trace kernel identity mismatch: "
            f"summary={summary_name!r}, trace={sorted(trace_names)!r}"
        )
    if len(trace_rows) != expected_instances:
        raise ValueError(
            f"CUPTI trace has {len(trace_rows)} launches, expected "
            f"{expected_instances}"
        )
    durations_s = tuple(float(row["Duration (ns)"]) * 1.0e-9 for row in trace_rows)
    if not durations_s or not all(value > 0.0 and math.isfinite(value) for value in durations_s):
        raise ValueError("CUPTI trace contains a non-positive or non-finite duration")

    # The trace is the canonical sample set.  Summary values are checked only
    # for identity/count because nsys rounds its displayed aggregate columns.
    return CuptiKernelStatistics(
        kernel_name=summary_name,
        instances=len(durations_s),
        mean_s=fmean(durations_s),
        median_s=median(durations_s),
        p10_s=_linear_percentile(durations_s, 0.10),
        p90_s=_linear_percentile(durations_s, 0.90),
        minimum_s=min(durations_s),
        maximum_s=max(durations_s),
        standard_deviation_s=pstdev(durations_s),
        durations_s=durations_s,
    )


def compare_model_to_cupti(
    *,
    kernel_class: str,
    test_id: str,
    model_s: float,
    statistics: CuptiKernelStatistics,
) -> ModelCuptiComparison:
    """Compare full-kernel model time with the CUPTI median duration."""

    if not kernel_class or not test_id:
        raise ValueError("kernel_class and test_id must be non-empty")
    if model_s <= 0.0 or not math.isfinite(model_s):
        raise ValueError("model_s must be positive and finite")
    measured_s = statistics.median_s
    signed_error = (model_s - measured_s) / measured_s
    absolute_error = abs(signed_error)
    return ModelCuptiComparison(
        kernel_class=kernel_class,
        test_id=test_id,
        model_s=model_s,
        measured_s=measured_s,
        signed_relative_error=signed_error,
        absolute_relative_error=absolute_error,
        within_25_percent=absolute_error <= 0.25,
    )


def assign_input_size_terciles(
    rows: Iterable[tuple[str, int]],
) -> dict[str, str]:
    """Assign deterministic small/medium/large bins by observed input bytes."""

    ordered = sorted(rows, key=lambda item: (item[1], item[0]))
    if not ordered:
        return {}
    if any(size < 0 for _, size in ordered):
        raise ValueError("input byte counts cannot be negative")
    count = len(ordered)
    result: dict[str, str] = {}
    for index, (case_id, _) in enumerate(ordered):
        # Integer ranks produce bin counts that differ by at most one.
        rank = min(2, (3 * index) // count)
        result[case_id] = ("small", "medium", "large")[rank]
    return result


def duration_band(seconds: float) -> str:
    """Classify the measured kernel duration independently of input size."""

    if seconds <= 0.0 or not math.isfinite(seconds):
        raise ValueError("duration must be positive and finite")
    if seconds < 10.0e-6:
        return "under_10_us"
    if seconds < 100.0e-6:
        return "10_to_100_us"
    return "at_least_100_us"


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stable_json_digest(value: Any) -> str:
    body = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def comparison_payload(
    comparison: ModelCuptiComparison,
    statistics: CuptiKernelStatistics,
    *,
    logical_input_bytes: int,
    input_size_tier: str | None = None,
) -> dict[str, Any]:
    """Create the stable JSON form written by the experiment harness."""

    payload = {
        "schema_version": "tileops-model-cupti-comparison/v1",
        "comparison": asdict(comparison),
        "cupti": asdict(statistics),
        "logical_tensor_argument_bytes_per_launch": logical_input_bytes,
        "input_size_tier": input_size_tier,
        "duration_band": duration_band(statistics.median_s),
    }
    payload["payload_digest"] = stable_json_digest(payload)
    return payload


def full_native_model_time(record: Mapping[str, Any]) -> float:
    """Extract the sole full-native kernel-body time from a summary record."""

    requests = record.get("requests")
    if not isinstance(requests, list):
        raise TypeError("model record has no request list")
    matches = [
        request
        for request in requests
        if isinstance(request, Mapping)
        and request.get("request_id") == "native.full_kernel"
        and request.get("used_for_latency") is True
        and request.get("overall_status") == "complete"
    ]
    if len(matches) != 1:
        raise ValueError(
            "expected exactly one complete native.full_kernel model request, "
            f"found {len(matches)}"
        )
    latency = matches[0].get("latency")
    if not isinstance(latency, Mapping) or latency.get("kind") != "full_native":
        raise ValueError("native.full_kernel has no full-native latency")
    value = float(latency["kernel_body_s"])
    if value <= 0.0 or not math.isfinite(value):
        raise ValueError("kernel_body_s must be positive and finite")
    return value

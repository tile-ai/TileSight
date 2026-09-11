"""Single implementation of the existing model/CUPTI comparison arithmetic."""
from __future__ import annotations
import math
from dataclasses import asdict
from collections.abc import Mapping
from typing import Any
from tilesight_for_tilelang.contracts.comparison import ModelCuptiComparison
from tilesight_for_tilelang.contracts.runtime.cupti import CuptiKernelStatistics
from tilesight_for_tilelang.contracts.identity.workload import stable_json_digest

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


def duration_band(seconds: float) -> str:
    """Classify the measured kernel duration independently of input size."""

    if seconds <= 0.0 or not math.isfinite(seconds):
        raise ValueError("duration must be positive and finite")
    if seconds < 10.0e-6:
        return "under_10_us"
    if seconds < 100.0e-6:
        return "10_to_100_us"
    return "at_least_100_us"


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

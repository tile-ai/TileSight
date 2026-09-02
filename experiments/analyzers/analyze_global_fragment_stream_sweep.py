"""Fit effective memory-to-fragment bandwidth from locked-H200 CUPTI data."""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tilesight_for_tilelang.gemm_validation import (
    fit_cupti_k_sweep,
    read_nsys_kernel_summary,
)


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--pointwise-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sm-clock-mhz", type=int, required=True)
    parser.add_argument("--memory-clock-mhz", type=int, required=True)
    parser.add_argument(
        "--mode",
        choices=("global_fragment_stream", "shared_fragment_stream"),
        default="global_fragment_stream",
    )
    arguments = parser.parse_args()

    records = []
    for metadata_path in arguments.input_dir.glob("*.metadata.json"):
        metadata = _load(metadata_path)
        if metadata["mode"] != arguments.mode:
            raise ValueError("input directory contains a non-stream profile")
        count = int(metadata["chain_iterations_per_cta"])
        summary = metadata_path.with_name(
            metadata_path.name.replace(".metadata.json", ".kernel-summary.csv")
        )
        source = metadata_path.with_name(
            metadata_path.name.replace(".metadata.json", ".cu")
        )
        records.append(
            (
                count,
                metadata,
                read_nsys_kernel_summary(
                    summary,
                    k=count,
                    block_k=1,
                    kernel_name="stream_kernel_kernel",
                ),
                sha256(source.read_bytes()).hexdigest(),
            )
        )
    records.sort(key=lambda item: item[0])
    if len(records) < 4:
        raise ValueError("global-fragment calibration needs at least four points")
    reference = records[0][1]
    invariant_fields = (
        "mode",
        "grid_ctas",
        "domain_shape",
        "logical_elements",
        "dtype",
        "semantic_threads",
        "captured_iterations",
        "gpu_name",
        "sm_count",
        "target_arch",
        "request_bytes_per_iteration_per_cta",
        "checksum_lane_operations_per_iteration",
        "stream_addresses_reused_within_launch",
        "disjoint_slab_per_launch",
        "boundary_policy",
    )
    if "shared_ring_tiles" in reference:
        invariant_fields = (*invariant_fields, "shared_ring_tiles")
    for _count, metadata, _point, _source_digest in records[1:]:
        for name in invariant_fields:
            if metadata[name] != reference[name]:
                raise ValueError(f"stream sweep disagrees on {name}")

    fit = fit_cupti_k_sweep(tuple(item[2] for item in records))
    pointwise = _load(arguments.pointwise_model)
    pointwise_digest = _digest(pointwise)
    lane_coefficient = float(
        pointwise["cta_latency_s_per_lane_op"]["arithmetic"]  # type: ignore[index]
    )
    checksum_lane_ops = int(reference["checksum_lane_operations_per_iteration"])
    checksum_latency = checksum_lane_ops * lane_coefficient
    transfer_latency = fit.slope_s_per_iteration - checksum_latency
    if transfer_latency <= 0:
        raise ValueError("checksum correction consumes the complete fitted slope")
    request_bytes = int(reference["request_bytes_per_iteration_per_cta"])
    sm_count = int(reference["sm_count"])
    bandwidth = request_bytes * sm_count / transfer_latency
    output = {
        "schema_version": (
            "tl.global-fragment-stream-cupti/v1"
            if arguments.mode == "global_fragment_stream"
            else "tl.memory-fragment-stream-cupti/v1"
        ),
        "experiment": (
            "locked_h200_tilelang_global_fragment_stream_slope"
            if arguments.mode == "global_fragment_stream"
            else "locked_h200_tilelang_shared_fragment_stream_slope"
        ),
        "key": {name: reference[name] for name in invariant_fields},
        "raw_dependent_latency_s_per_iteration": fit.slope_s_per_iteration,
        "checksum_latency_s_per_iteration": checksum_latency,
        "transfer_latency_s_per_iteration": transfer_latency,
        "effective_device_bandwidth_bytes_per_s": bandwidth,
        "startup_s": 0.0,
        "clock_period_s": 1.0 / (arguments.sm_clock_mhz * 1.0e6),
        "fitted_intercept_s": fit.intercept_s,
        "r_squared": fit.r_squared,
        "fit_iteration_min": records[0][0],
        "fit_iteration_max": records[-1][0],
        "statistic": "average",
        "timing_source": "CUPTI activity",
        "correction": {
            "kind": "digest_bound_pointwise_arithmetic_subtraction",
            "pointwise_model_file_sha256": sha256(
                arguments.pointwise_model.read_bytes()
            ).hexdigest(),
            "pointwise_model_payload_digest": pointwise_digest,
            "lane_operations_per_iteration": checksum_lane_ops,
            "lane_operation_latency_s": lane_coefficient,
        },
        "input_sources": {
            "pointwise-operation-model-20260901": pointwise_digest,
        },
        "validity": {
            "address_policy": "disjoint_global_stream",
            "dtype_scaling": "byte_equivalent",
            "request_scaling": "linear_bytes",
            "reference_request_bytes_per_cta": request_bytes,
        },
        "provenance": {
            "kind": "local_workload_microbenchmark",
            "gpu_name": reference["gpu_name"],
            "sm_clock_mhz": arguments.sm_clock_mhz,
            "memory_clock_mhz": arguments.memory_clock_mhz,
            "generated_cuda_audited": True,
            "disjoint_address_stream": True,
            "affine_intercept_applied": False,
        },
        "points": [
            {
                "chain_iterations": count,
                "average_us": point.average_s * 1e6,
                "median_us": point.median_s * 1e6,
                "stddev_us": point.standard_deviation_s * 1e6,
                "generated_cuda_sha256": source_digest,
            }
            for count, _metadata, point, source_digest in records
        ],
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

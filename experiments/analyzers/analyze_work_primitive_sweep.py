"""Fit locked-H200 CUPTI Work-primitive sweep slopes."""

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sm-clock-mhz", type=int, required=True)
    parser.add_argument("--memory-clock-mhz", type=int)
    arguments = parser.parse_args()

    records = []
    for metadata_path in arguments.input_dir.glob("*.metadata.json"):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        count = int(metadata["chain_iterations_per_cta"])
        summary = metadata_path.with_name(
            metadata_path.name.replace(".metadata.json", ".kernel-summary.csv")
        )
        source = metadata_path.with_name(
            metadata_path.name.replace(".metadata.json", ".cu")
        )
        kernel_name = (
            "sfu_kernel_kernel"
            if metadata["mode"]
            in {
                "exp_chain",
                "log_chain",
                "log2_chain",
                "sqrt_chain",
                "rsqrt_chain",
                "sin_chain",
                "cos_chain",
            }
            else "kernel_kernel"
        )
        records.append(
            (
                count,
                metadata,
                read_nsys_kernel_summary(
                    summary, k=count, block_k=1, kernel_name=kernel_name
                ),
                sha256(source.read_bytes()).hexdigest(),
            )
        )
    records.sort(key=lambda item: item[0])
    if len(records) < 3:
        raise ValueError("a Work primitive profile needs at least three sweep points")
    reference = records[0][1]
    invariant_fields = (
        "mode",
        "grid_ctas",
        "domain_shape",
        "logical_elements",
        "combine_count",
        "finalize_count",
        "dtype",
        "semantic_threads",
        "captured_iterations",
        "gpu_name",
        "sm_count",
        "target_arch",
        "boundary_policy",
    )
    optional_invariant_fields = tuple(
        name
        for name in (
            "sfu_operation",
            "sfu_operations_per_element",
            "arithmetic_operations_per_element",
        )
        if name in reference
    )
    invariant_fields = (*invariant_fields, *optional_invariant_fields)
    for _count, metadata, _point, _source_digest in records[1:]:
        for name in invariant_fields:
            if metadata[name] != reference[name]:
                raise ValueError(f"Work primitive sweep disagrees on {name}")
    fit = fit_cupti_k_sweep(tuple(item[2] for item in records))
    output = {
        "schema_version": "tl.work-primitive-cupti/v1",
        "experiment": "locked_h200_tilelang_work_primitive_slope",
        "key": {name: reference[name] for name in invariant_fields},
        "dependent_latency_s_per_iteration": fit.slope_s_per_iteration,
        "fitted_intercept_s": fit.intercept_s,
        "r_squared": fit.r_squared,
        "fit_iteration_min": records[0][0],
        "fit_iteration_max": records[-1][0],
        "statistic": "average",
        "timing_source": "CUPTI activity",
        "provenance": {
            "kind": "local_workload_microbenchmark",
            "gpu_name": reference["gpu_name"],
            "sm_clock_mhz": arguments.sm_clock_mhz,
            "memory_clock_mhz": arguments.memory_clock_mhz,
            "generated_cuda_audited": True,
            "disjoint_slab_per_launch": True,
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

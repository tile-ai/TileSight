"""Run the public file/function API over the locked-H200 GEMM K sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tilesight_for_tilelang import profile
from tilesight_for_tilelang.gemm_validation import (
    CuptiSweepPoint,
    fit_cupti_k_sweep,
    read_nsys_kernel_summary,
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kernel-file",
        type=Path,
        default=Path(__file__).with_name("tilelang_gemm_wave_cupti.py"),
    )
    parser.add_argument("--cupti-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--grid-ctas", type=int, default=132)
    parser.add_argument("--k-values", type=int, nargs="+", default=(1024, 2048, 4096, 8192))
    return parser.parse_args()


def _fit(points: tuple[CuptiSweepPoint, ...]) -> dict[str, float]:
    value = fit_cupti_k_sweep(points)
    return {
        "intercept_us": value.intercept_s * 1e6,
        "slope_ns_per_k_tile": value.slope_s_per_iteration * 1e9,
        "r_squared": value.r_squared,
    }


def main() -> None:
    args = _args()
    cases = []
    model_points = []
    measured_points = []
    for k in args.k_values:
        report = profile(
            file=str(args.kernel_file.resolve()),
            function="_build_kernel",
            factory_args={"m": 128, "n": args.grid_ctas * 128, "k": k},
            specialization={
                "block_M": 128,
                "block_N": 128,
                "block_K": 32,
                "num_stages": 3,
                "thread_num": 128,
                "enable_rasteration": True,
            },
            gpu="h200",
            device=args.device,
            calibration="auto",
        )
        if report.outcome is None or report.outcome.status != "complete":
            raise RuntimeError(f"K={k} did not model successfully: {report.outcome!r}")
        body = next(
            item.value_s
            for item in report.outcome.estimates
            if item.scope == "kernel_body" and item.order_policy == "model_best"
        )
        ii = report.outcome.order_envelopes[0].optimistic.ii_s
        model_points.append(
            CuptiSweepPoint(k, 32, body, body, 0.0, 0.0, 0.0, 1, "public-api")
        )
        bindings = report.lowering_summary["cost_binding_plans"]
        full = next(
            item
            for item in bindings
            if item["wave"]["wave_kind"] == "full"
            and item["wave"]["active_ctas"] == 132
        )
        match = {item["component_schema"]: item for item in full["matches"]}
        case = {
            "k": k,
            "k_tiles": k // 32,
            "model_kernel_body_us": body * 1e6,
            "model_steady_ii_ns": ii * 1e9,
            "facts_digest": report.plan.facts_digest,
            "calibration_pack_id": report.calibration.pack_id,
            "calibration_manifest_digest": report.calibration.manifest_digest,
            "component_registry_digest": report.lowering_summary[
                "component_registry_digest"
            ],
            "matches": {
                schema: {
                    "status": item["status"],
                    "entry_id": item["entry_id"],
                    "entry_digest": item["calibration_entry_digest"],
                    "payload_digest": item["payload_digest"],
                }
                for schema, item in sorted(match.items())
            },
        }
        if args.cupti_dir is not None:
            measured = read_nsys_kernel_summary(
                args.cupti_dir / f"grid132_k{k}.kernel-summary.csv",
                k=k,
                block_k=32,
            )
            measured_points.append(measured)
            case.update(
                {
                    "cupti_average_us": measured.average_s * 1e6,
                    "model_minus_cupti_us": (body - measured.average_s) * 1e6,
                    "absolute_percentage_error": abs(body - measured.average_s)
                    / measured.average_s,
                }
            )
        cases.append(case)
    model_fit = _fit(tuple(model_points))
    output = {
        "experiment": "public_api_component_gemm_vs_cupti",
        "gpu_profile": "h200-sm90a-1500mhz-locked",
        "timing_source": "TileSight model and CUPTI activity",
        "model_fit": model_fit,
        "cases": cases,
    }
    if measured_points:
        cupti_fit = _fit(tuple(measured_points))
        output["cupti_fit"] = cupti_fit
        output["steady_slope_relative_error"] = abs(
            model_fit["slope_ns_per_k_tile"] - cupti_fit["slope_ns_per_k_tile"]
        ) / cupti_fit["slope_ns_per_k_tile"]
    rendered = json.dumps(output, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

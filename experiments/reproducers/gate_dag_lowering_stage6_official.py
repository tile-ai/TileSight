"""Run official TileSight Stage-6 numeric lowering and optional CUPTI comparison."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--observed-sm-clock-mhz", type=int, required=True)
    parser.add_argument(
        "--clock-lock-state", choices=("locked", "unlocked"), required=True
    )
    parser.add_argument("--cupti-dir", type=Path)
    parser.add_argument("--minimum-cupti-launches", type=int, default=100)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("quantile requires observations")
    position = fraction * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _trace_durations(path: Path, kernel_name: str) -> list[float]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header_index = next(
        index
        for index, line in enumerate(lines)
        if "Duration (ns)" in line and "Name" in line
    )
    rows = csv.DictReader(lines[header_index:])
    durations = [
        float(row["Duration (ns)"]) * 1.0e-9
        for row in rows
        if row.get("Name") == kernel_name
    ]
    if not durations:
        raise ValueError(f"no CUPTI activity rows for {kernel_name!r} in {path}")
    return durations


def _cupti_measurement(directory: Path, short_name: str) -> dict[str, Any]:
    metadata_path = directory / f"{short_name}.metadata.json"
    trace_path = directory / f"{short_name}.kernel-trace.csv"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["capture"]["timing_source"] != "external_cupti_activity":
        raise ValueError("CUPTI metadata has the wrong timing source")
    if metadata["capture"]["cuda_events_used"] is not False:
        raise ValueError("Stage-6 CUPTI capture must not use CUDA events")
    if metadata["compiled"]["initial_cache_entry_count"] != 0:
        raise ValueError("Stage-6 capture did not start from an empty TileLang cache")
    if metadata["compiled"]["compiled_cache_entry_count"] <= 0:
        raise ValueError("Stage-6 fresh compilation produced no cache artifacts")
    kernel_name = metadata["compiled"]["kernel_name"]
    durations = _trace_durations(trace_path, kernel_name)
    return {
        "case_id": metadata["case_id"],
        "kernel_name": kernel_name,
        "instances": len(durations),
        "median_s": _quantile(durations, 0.5),
        "p10_s": _quantile(durations, 0.1),
        "p90_s": _quantile(durations, 0.9),
        "minimum_s": min(durations),
        "maximum_s": max(durations),
        "timing_source": "CUPTI activity timestamp",
        "cuda_events_used": False,
        "generated_cuda_sha256": sha256(
            metadata["compiled"]["generated_cuda"].encode("utf-8")
        ).hexdigest(),
        "fresh_compile": {
            "cache_directory": metadata["compiled"]["fresh_cache_directory"],
            "initial_entry_count": metadata["compiled"][
                "initial_cache_entry_count"
            ],
            "compiled_entry_count": metadata["compiled"][
                "compiled_cache_entry_count"
            ],
        },
    }


def _context_record(context: Any) -> dict[str, Any]:
    from tilesight_for_tilelang.contracts import content_digest

    return {
        "digest": content_digest(context),
        "wave_kind": context.wave_kind,
        "physical_sm_count": context.physical_sm_count,
        "logical_slot_count": context.logical_slot_count,
        "active_physical_sms": context.active_physical_sms,
        "active_logical_slots": context.active_logical_slots,
        "resident_work_units_per_slot": context.resident_work_units_per_slot,
        "work_units": context.work_units,
        "topology": dict(context.topology),
        "estimate_scope": context.estimate_scope,
    }


def _cost_summary(
    resolutions: tuple[Any, ...], contexts: tuple[Any, ...]
) -> dict[str, Any]:
    scopes = {
        item.evidence.estimate_scope
        for item in resolutions
        if item.evidence is not None
    }
    return {
        "resolution_count": len(resolutions),
        "context_count": len(contexts),
        "contexts": [_context_record(item) for item in contexts],
        "estimate_scopes": sorted(scopes),
        "all_complete": all(item.status == "complete" for item in resolutions),
    }


def _numeric_matches(actual: float, expected: dict[str, Any], field: str) -> bool:
    return math.isclose(
        actual,
        float(expected[field]),
        rel_tol=float(expected["relative_tolerance"]),
        abs_tol=float(expected["absolute_tolerance_s"]),
    )


def _contexts_match(actual: tuple[Any, ...], expected: dict[str, Any]) -> bool:
    actual_records = [_context_record(item) for item in actual]
    # Digests are independently recomputed and published, but the manifest
    # freezes the auditable fields rather than duplicating their hash.
    actual_payloads = [
        {key: value for key, value in item.items() if key != "digest"}
        for item in actual_records
    ]
    expected_payloads = expected["cost_contexts"]
    return sorted(
        json.dumps(item, sort_keys=True, separators=(",", ":"))
        for item in actual_payloads
    ) == sorted(
        json.dumps(item, sort_keys=True, separators=(",", ":"))
        for item in expected_payloads
    )


def main() -> int:
    arguments = _arguments()
    manifest = json.loads(arguments.manifest.read_text(encoding="utf-8"))

    import tilelang
    import torch
    from tilesight.arch import H200_SXM

    from experiments.reproducers.gate_dag_lowering_stage1_semantics import (
        _primfunc,
        _resolve_symbol,
    )
    from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
    from tilesight_for_tilelang.lowering import (
        FullNativeArtifact,
        PeriodicArtifact,
        WorkCostEnvironment,
        build_stage6_lowering_results,
        load_work_cost_profile,
    )

    profile = load_work_cost_profile(arguments.profile)
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    environment = WorkCostEnvironment(
        target_arch=manifest["environment"]["target_arch"],
        gpu_name=device.name,
        sm_clock_mhz=arguments.observed_sm_clock_mhz,
        clock_lock_state=arguments.clock_lock_state,
        physical_sm_count=device.multi_processor_count,
        tilelang_version=tilelang.__version__,
    )
    profile.validate_environment(environment)
    arch = H200_SXM().set_to_microbench()
    errors: list[str] = []
    observations: list[dict[str, Any]] = []
    full_native_models: dict[str, float] = {}

    for case in manifest["cases"]:
        case_id = case["case_id"]
        try:
            builder = _resolve_symbol(case["factory_symbol"])(
                *case["factory_args"], **case["factory_kwargs"]
            )
            prim_func = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id=case_id,
                target_arch=manifest["environment"]["target_arch"],
                specialization=case["get_tir_kwargs"],
            )
            analysis, readiness, suite = build_stage6_lowering_results(
                bundle.semantic,
                case_id=case_id,
                profile=profile,
                environment=environment,
                arch=arch,
                tilesight_revision=manifest["environment"]["tilesight_revision"],
            )
            expected_requests = {
                item["request_id"]
                for item in case["tilesight_readiness_expected"]["requests"]
                if item["readiness"] == "complete_except_cost"
            }
            if set(suite.results) != expected_requests:
                errors.append(
                    f"{case_id}: numeric request inventory {sorted(suite.results)} "
                    f"differs from {sorted(expected_requests)}"
                )
            request_reports: list[dict[str, Any]] = []
            for request_id, result in suite.results.items():
                if result.overall_status != "complete":
                    errors.append(
                        f"{case_id}/{request_id}: {result.overall_status} "
                        f"({[item.code for item in result.diagnostics]})"
                    )
                    continue
                artifact = result.artifact
                report: dict[str, Any] = {
                    "request_id": request_id,
                    "scope": result.request_scope,
                    "executable_scope": result.executable_scope,
                    "numeric_scope": result.numeric_scope,
                    "cost": _cost_summary(
                        result.cost_resolutions, result.cost_contexts
                    ),
                }
                if isinstance(artifact, PeriodicArtifact):
                    expected = case["periodic_lowering_expected"]
                    expected_regions = expected.get(
                        "region_ids", case.get("periodic_selection", {}).get("region_ids")
                    )
                    if (
                        result.request_scope != expected["scope"]
                        or result.launch_status != expected["launch"]
                        or result.cost_status != expected["cost"]
                        or result.execution_status != expected["execution"]
                        or set(artifact.schedules) != set(expected_regions or ())
                    ):
                        errors.append(
                            f"{case_id}/{request_id}: periodic result differs from manifest"
                        )
                    if not _contexts_match(result.cost_contexts, expected):
                        errors.append(
                            f"{case_id}/{request_id}: periodic cost contexts differ "
                            "from manifest"
                        )
                    for region_id, schedule in artifact.schedules.items():
                        if not _numeric_matches(
                            schedule.selected_ii_s,
                            expected,
                            "expected_selected_ii_s",
                        ):
                            errors.append(
                                f"{case_id}/{request_id}/{region_id}: selected II "
                                "exceeds manifest tolerance"
                            )
                    report["periodic"] = {
                        region_id: {
                            "selected_ii_s": item.selected_ii_s,
                            "best_ii_s": item.best_ii_s,
                            "worst_ii_s": item.worst_ii_s,
                            "resource_ii_s": item.resource_ii_s,
                            "recurrence_ii_s": item.recurrence_ii_s,
                            "credit_ii_s": item.credit_ii_s,
                            "search_complete": item.search_complete,
                            "endpoint_scope": item.endpoint_scope,
                            "phase_starts": dict(item.phase_starts),
                            "resource_orders": dict(item.resource_orders),
                        }
                        for region_id, item in artifact.schedules.items()
                    }
                    if case_id.startswith("attention_"):
                        values = {
                            round(item.selected_ii_s, 18)
                            for item in artifact.schedules.values()
                        }
                        if len(artifact.schedules) != 14 or len(values) != 1:
                            errors.append(
                                "attention periodic descriptors are not fourteen homogeneous IIs"
                            )
                elif isinstance(artifact, FullNativeArtifact):
                    expected = case["full_native_lowering_expected"]
                    selected = readiness.report(request_id).selected_region_ids
                    if (
                        result.request_scope != expected["scope"]
                        or result.launch_status != expected["launch"]
                        or result.cost_status != expected["cost"]
                        or result.execution_status != expected["execution"]
                        or selected != (expected["root_region_id"],)
                        or result.numeric_scope != expected["numeric_scope"]
                    ):
                        errors.append(
                            f"{case_id}/{request_id}: full-native result differs from manifest"
                        )
                    if not _contexts_match(result.cost_contexts, expected):
                        errors.append(
                            f"{case_id}/{request_id}: full-native cost contexts differ "
                            "from manifest"
                        )
                    if not _numeric_matches(
                        artifact.total_s, expected, "expected_total_s"
                    ):
                        errors.append(
                            f"{case_id}/{request_id}: total duration exceeds "
                            "manifest tolerance"
                        )
                    report["full_native"] = {
                        "kernel_body_s": artifact.kernel_body_s,
                        "total_s": artifact.total_s,
                        "per_work_unit_s": artifact.per_work_unit_s,
                        "resident_ctas_per_sm": artifact.resident_ctas_per_sm,
                        "effective_resident_ctas_per_sm": (
                            artifact.effective_resident_ctas_per_sm
                        ),
                        "waves": artifact.waves,
                    }
                    full_native_models[case_id] = artifact.total_s
                request_reports.append(report)
            if case_id.startswith("fft_"):
                unresolved = readiness.report("fft.unresolved")
                if suite.results or unresolved.readiness != "not_ready":
                    errors.append("FFT must remain not-ready with no numeric result")
            observations.append(
                {
                    "case_id": case_id,
                    "analysis": {
                        "semantic": analysis.semantic_status,
                        "work": analysis.work_status,
                        "topology": analysis.topology_status,
                    },
                    "requests": request_reports,
                }
            )
        except Exception as error:  # noqa: BLE001 - executable gate boundary
            errors.append(f"{case_id}: {type(error).__name__}: {error}")

    comparisons: list[dict[str, Any]] = []
    if arguments.cupti_dir is not None:
        for short_name in ("gemm", "reduce", "conv1x1"):
            try:
                measured = _cupti_measurement(arguments.cupti_dir, short_name)
                if measured["instances"] < arguments.minimum_cupti_launches:
                    errors.append(
                        f"{short_name}: only {measured['instances']} CUPTI launches"
                    )
                model_s = full_native_models[measured["case_id"]]
                comparisons.append(
                    {
                        **measured,
                        "model_s": model_s,
                        "signed_error_s": model_s - measured["median_s"],
                        "relative_error": (
                            model_s / measured["median_s"] - 1.0
                        ),
                        "acceptance": "reported_not_structural_gate",
                    }
                )
            except Exception as error:  # noqa: BLE001 - evidence boundary
                errors.append(f"{short_name} CUPTI: {type(error).__name__}: {error}")

    payload = {
        "schema_version": "dag-lowering-stage6-official-gate/v1",
        "status": "passed" if not errors else "failed",
        "profile": {
            "profile_id": profile.profile_id,
            "profile_digest": profile.profile_digest,
        },
        "environment": {
            "gpu_name": device.name,
            "physical_sm_count": device.multi_processor_count,
            "sm_clock_mhz": arguments.observed_sm_clock_mhz,
            "clock_lock_state": arguments.clock_lock_state,
            "tilelang_version": tilelang.__version__,
            "tilesight_revision": manifest["environment"]["tilesight_revision"],
        },
        "observations": observations,
        "cupti_comparisons": comparisons,
        "errors": errors,
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

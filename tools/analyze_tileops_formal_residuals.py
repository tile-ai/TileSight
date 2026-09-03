"""Audit formal TileOps errors against a raw minimal-skeleton H200 surface.

This module is deliberately diagnostic-only.  It computes a counterfactual in
which the measured minimal-skeleton surface is added to the frozen model
result.  The surface still contains shared/global-store work and is therefore
not a deployable device-boundary calibration.  This module never alters the
adapter or TileSight model.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from tileops_cupti_validation import file_sha256, stable_json_digest

SUPPORTED_RESIDENCIES = (1, 2, 4, 8)
THRESHOLD = 0.25


def _without_digest(value: Mapping[str, Any], field: str) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key != field}


def _validate_inputs(
    analysis: Mapping[str, Any], calibration: Mapping[str, Any]
) -> None:
    if analysis.get("schema_version") != "tileops-model-cupti-baseline-analysis/v1":
        raise ValueError("unexpected formal analysis schema")
    if analysis.get("comparison_status") != "formal":
        raise ValueError("formal residual analysis requires a formal comparison")
    if analysis.get("formal_comparison_eligible") is not True:
        raise ValueError("formal comparison eligibility is false")
    if analysis.get("analysis_digest") != stable_json_digest(
        _without_digest(analysis, "analysis_digest")
    ):
        raise ValueError("formal analysis digest drifted")
    if calibration.get("schema_version") != "h200-device-wave-boundary-calibration/v1":
        raise ValueError("unexpected wave calibration schema")
    if calibration.get("analysis_digest") != stable_json_digest(
        _without_digest(calibration, "analysis_digest")
    ):
        raise ValueError("wave calibration digest drifted")
    if calibration.get("gate", {}).get("holdout_all_within_25_percent") is not True:
        raise ValueError("wave calibration holdout gate is not satisfied")
    interpretation = calibration.get("interpretation")
    if (
        not isinstance(interpretation, Mapping)
        or interpretation.get("deployable_as_device_boundary") is not False
        or interpretation.get("contains_shared_and_global_store_service") is not True
    ):
        raise ValueError("raw skeleton interpretation contract is missing or unsafe")
    target = calibration.get("target")
    if not isinstance(target, Mapping) or int(target.get("sm_count", 0)) <= 0:
        raise ValueError("wave calibration has no positive SM count")
    environment = analysis.get("environment")
    if not isinstance(environment, Mapping):
        raise TypeError("formal analysis has no environment")
    gpu_state = environment.get("gpu_state_before")
    run_identity = environment.get("run_identity")
    if not isinstance(gpu_state, Mapping) or not isinstance(run_identity, Mapping):
        raise TypeError("formal analysis has no GPU identity")
    payload = run_identity.get("payload")
    gpu_contract = payload.get("gpu_contract") if isinstance(payload, Mapping) else None
    if not isinstance(gpu_contract, Mapping):
        raise TypeError("formal analysis has no GPU contract")
    expected = {
        "gpu": str(gpu_state.get("name")),
        "sm_clock_mhz": int(gpu_contract.get("expected_sm_clock_mhz", 0)),
        "memory_clock_mhz": int(gpu_contract.get("expected_memory_clock_mhz", 0)),
    }
    observed = {name: target.get(name) for name in expected}
    if observed != expected:
        raise ValueError(
            f"formal/calibration target mismatch: expected={expected}, observed={observed}"
        )
    architecture = str(target.get("architecture"))
    sm_count = int(target["sm_count"])
    for case in analysis.get("comparable_cases", []):
        compiled_target = json.loads(case["compiled_kernel_identity"]["target"])
        if compiled_target.get("arch") != architecture:
            raise ValueError("formal/calibration architecture mismatch")
        native = case["native"]
        residency = int(native["resident_ctas_per_sm"])
        if int(native["wave_capacity"]) != sm_count * residency:
            raise ValueError("formal/calibration SM-count mismatch")


def _launch_grid(identity: Mapping[str, Any]) -> int:
    signature = identity.get("observed_launch_signature")
    if not isinstance(signature, Sequence):
        raise TypeError("compiled identity has no launch signature")
    fields = dict(signature)
    try:
        grid = int(fields["GrdX"]) * int(fields["GrdY"]) * int(fields["GrdZ"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("compiled launch signature has no integral grid") from error
    if grid <= 0:
        raise ValueError("compiled launch grid must be positive")
    return grid


def _phase_profile(case: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize only native-selected top timing contexts for triage."""

    work_kinds: set[str] = set()
    semantic_kinds: set[str] = set()
    resources: set[str] = set()
    phases = case.get("top_modeled_phases", [])
    if not isinstance(phases, Sequence):
        raise TypeError("top modeled phases must be a sequence")
    for phase in phases:
        work_kinds.update(str(item) for item in phase.get("work_kinds", []))
        semantic_kinds.update(
            str(item) for item in phase.get("semantic_operation_kinds", [])
        )
        for resource in phase.get("resources", []):
            name = resource.get("resource")
            if name:
                resources.add(str(name))
    return {
        "work_kinds": sorted(work_kinds),
        "semantic_operation_kinds": sorted(semantic_kinds),
        "resources": sorted(resources),
    }


def _next_evidence_code(
    *,
    original_within: bool,
    residency_supported: bool,
    counterfactual_signed_error: float | None,
    profile: Mapping[str, Sequence[str]],
) -> str:
    if original_within:
        return "CONTROL_ALREADY_WITHIN_25_PERCENT"
    if not residency_supported:
        return "RAW_SKELETON_RESIDENCY_DOMAIN_GAP"
    assert counterfactual_signed_error is not None
    if abs(counterfactual_signed_error) <= THRESHOLD:
        return "RAW_SKELETON_UPLIFT_WITHIN_25_PERCENT"
    if counterfactual_signed_error > THRESHOLD:
        return "RAW_SKELETON_UPLIFT_OVERSHOOT_REQUIRES_DECOMPOSITION"
    work_kinds = set(profile["work_kinds"])
    resources = set(profile["resources"])
    if "reduction" in work_kinds:
        return "NATIVE_TOP_PHASE_REDUCTION_AFTER_SKELETON_DECOMPOSITION"
    if "contraction" in work_kinds or "tensor" in resources:
        return "NATIVE_TOP_PHASE_CONTRACTION_AFTER_SKELETON_DECOMPOSITION"
    if "sfu" in resources:
        return "NATIVE_TOP_PHASE_SFU_AFTER_SKELETON_DECOMPOSITION"
    if "transfer" in work_kinds or any(item.startswith("memory.") for item in resources):
        return "NATIVE_TOP_PHASE_MEMORY_AFTER_SKELETON_DECOMPOSITION"
    return "NATIVE_TOP_PHASE_OTHER_AFTER_SKELETON_DECOMPOSITION"


def analyze(
    *,
    formal_analysis: Mapping[str, Any],
    wave_calibration: Mapping[str, Any],
    formal_analysis_path: Path,
    wave_calibration_path: Path,
) -> dict[str, Any]:
    _validate_inputs(formal_analysis, wave_calibration)
    sm_count = int(wave_calibration["target"]["sm_count"])
    coefficients = wave_calibration["coefficients_s"]
    cases = []
    for source in formal_analysis["comparable_cases"]:
        active_ctas = _launch_grid(source["compiled_kernel_identity"])
        residency = int(source["native"]["resident_ctas_per_sm"])
        profile = _phase_profile(source)
        supported = residency in SUPPORTED_RESIDENCIES
        raw_skeleton_uplift_s = None
        predicted_s = None
        signed_error = None
        absolute_error = None
        waves = None
        if supported:
            waves = math.ceil(active_ctas / (sm_count * residency))
            raw_skeleton_uplift_s = (
                float(coefficients["intercept"])
                + float(coefficients["active_ctas_per_sm"]) * active_ctas / sm_count
                + float(coefficients[f"waves_at_residency_{residency}"]) * waves
            )
            predicted_s = float(source["model_s"]) + raw_skeleton_uplift_s
            signed_error = (predicted_s - float(source["measured_s"])) / float(
                source["measured_s"]
            )
            absolute_error = abs(signed_error)
        code = _next_evidence_code(
            original_within=bool(source["within_25_percent"]),
            residency_supported=supported,
            counterfactual_signed_error=signed_error,
            profile=profile,
        )
        cases.append(
            {
                "stable_workload_identity": source["stable_workload_identity"],
                "kernel_class": source["kernel_class"],
                "test_id": source["test_id"],
                "family": source["family"],
                "input_size_tier": source["input_size_tier"],
                "model_s": source["model_s"],
                "cupti_median_s": source["measured_s"],
                "original_signed_relative_error": source["signed_relative_error"],
                "original_within_25_percent": source["within_25_percent"],
                "launched_physical_ctas": active_ctas,
                "logical_work_units": source["native"]["work_units"],
                "active_work_units_per_wave": source["native"]["active_work_units"],
                "active_physical_ctas_per_wave": min(
                    active_ctas, int(source["native"]["wave_capacity"])
                ),
                "active_physical_ctas_per_wave_source": (
                    "derived_ordinary_cta_one_to_one_from_compiled_grid_and_wave_capacity"
                ),
                "resident_ctas_per_sm": residency,
                "raw_skeleton_surface_supported": supported,
                "physical_waves": waves,
                "counterfactual_raw_skeleton_uplift_s": raw_skeleton_uplift_s,
                "counterfactual_model_s": predicted_s,
                "counterfactual_signed_relative_error": signed_error,
                "counterfactual_absolute_relative_error": absolute_error,
                "counterfactual_within_25_percent": (
                    None if absolute_error is None else absolute_error <= THRESHOLD
                ),
                "next_evidence_code": code,
                "phase_profile": profile,
            }
        )
    counts = Counter(case["next_evidence_code"] for case in cases)
    supported_cases = [case for case in cases if case["raw_skeleton_surface_supported"]]
    artifact = {
        "schema_version": "tileops-formal-residual-audit/v1",
        "contract": {
            "purpose": "diagnostic_counterfactual_only",
            "modifies_model": False,
            "counterfactual": (
                "frozen model kernel_body_s plus raw minimal-observable-store "
                "skeleton activity surface"
            ),
            "raw_skeleton_contains_phase_service": True,
            "raw_skeleton_is_not_a_deployable_boundary": True,
            "formal_acceptance_eligible": False,
            "acceptance_threshold": THRESHOLD,
            "active_cta_source": "compiled launch grid",
            "logical_or_active_work_units_are_not_used_as_launched_ctas": True,
            "unsupported_residency_is_not_interpolated": True,
            "next_evidence_codes_are_hypotheses_not_root_causes": True,
            "phase_triage_source": "native-selected top modeled phases only",
        },
        "inputs": {
            "formal_analysis": {
                "path": formal_analysis_path.as_posix(),
                "sha256": file_sha256(formal_analysis_path),
                "analysis_digest": formal_analysis["analysis_digest"],
            },
            "wave_calibration": {
                "path": wave_calibration_path.as_posix(),
                "sha256": file_sha256(wave_calibration_path),
                "analysis_digest": wave_calibration["analysis_digest"],
                "interpretation": (
                    "raw minimal-observable-store activity; shared/global-store "
                    "service has not been subtracted"
                ),
            },
        },
        "diagnostic_only": True,
        "formal_acceptance_eligible": False,
        "counts": {
            "case_count": len(cases),
            "original_within_25_percent": sum(
                bool(case["original_within_25_percent"]) for case in cases
            ),
            "original_over_25_percent": sum(
                not bool(case["original_within_25_percent"]) for case in cases
            ),
            "raw_skeleton_surface_supported": len(supported_cases),
            "raw_skeleton_surface_domain_gap": len(cases) - len(supported_cases),
            "counterfactual_within_25_percent": sum(
                case["counterfactual_within_25_percent"] is True
                for case in supported_cases
            ),
            "counterfactual_over_25_percent": sum(
                case["counterfactual_within_25_percent"] is False
                for case in supported_cases
            ),
        },
        "next_evidence_groups": dict(sorted(counts.items())),
        "cases": cases,
    }
    artifact["audit_digest"] = stable_json_digest(artifact)
    return artifact


def render_csv(artifact: Mapping[str, Any]) -> str:
    output = io.StringIO(newline="")
    fields = [
        "kernel_class",
        "test_id",
        "stable_workload_identity_digest",
        "diagnostic_only",
        "formal_acceptance_eligible",
        "family",
        "input_size_tier",
        "model_us",
        "cupti_median_us",
        "original_error_percent",
        "launched_physical_ctas",
        "logical_work_units",
        "active_work_units_per_wave",
        "active_physical_ctas_per_wave",
        "resident_ctas_per_sm",
        "physical_waves",
        "raw_skeleton_uplift_us",
        "counterfactual_model_us",
        "counterfactual_error_percent",
        "next_evidence_code",
    ]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for case in artifact["cases"]:
        writer.writerow(
            {
                "kernel_class": case["kernel_class"],
                "test_id": case["test_id"],
                "stable_workload_identity_digest": case["stable_workload_identity"][
                    "identity_digest"
                ],
                "diagnostic_only": True,
                "formal_acceptance_eligible": False,
                "family": case["family"],
                "input_size_tier": case["input_size_tier"],
                "model_us": float(case["model_s"]) * 1e6,
                "cupti_median_us": float(case["cupti_median_s"]) * 1e6,
                "original_error_percent": float(
                    case["original_signed_relative_error"]
                )
                * 100,
                "launched_physical_ctas": case["launched_physical_ctas"],
                "logical_work_units": case["logical_work_units"],
                "active_work_units_per_wave": case["active_work_units_per_wave"],
                "active_physical_ctas_per_wave": case[
                    "active_physical_ctas_per_wave"
                ],
                "resident_ctas_per_sm": case["resident_ctas_per_sm"],
                "physical_waves": case["physical_waves"],
                "raw_skeleton_uplift_us": (
                    ""
                    if case["counterfactual_raw_skeleton_uplift_s"] is None
                    else float(case["counterfactual_raw_skeleton_uplift_s"]) * 1e6
                ),
                "counterfactual_model_us": (
                    ""
                    if case["counterfactual_model_s"] is None
                    else float(case["counterfactual_model_s"]) * 1e6
                ),
                "counterfactual_error_percent": (
                    ""
                    if case["counterfactual_signed_relative_error"] is None
                    else float(case["counterfactual_signed_relative_error"]) * 100
                ),
                "next_evidence_code": case["next_evidence_code"],
            }
        )
    return output.getvalue()


def render_markdown(artifact: Mapping[str, Any]) -> str:
    counts = artifact["counts"]
    lines = [
        "# TileOps 正式误差的最小 skeleton 反事实审计",
        "",
        (
            "> 本报告不修改模型，也不把反事实结果当作验收结果。它只回答：若将独立定标的 H200 "
            "minimal-observable-store skeleton 的完整 CUPTI 曲面加到冻结模型结果，哪些案例值得优先"
            "检查。该曲面仍含 shared/global store，不能作为正式 cost 接入。"
        ),
        "",
        f"- `audit_digest={artifact['audit_digest']}`",
        f"- 正式案例：{counts['case_count']}；原始 ±25% 内：{counts['original_within_25_percent']}。",
        f"- raw skeleton 曲面域内：{counts['raw_skeleton_surface_supported']}；域外驻留配置：{counts['raw_skeleton_surface_domain_gap']}。",
        f"- 域内反事实进入 ±25%：{counts['counterfactual_within_25_percent']}；仍超限：{counts['counterfactual_over_25_percent']}。",
        "",
        (
            "反事实使用编译产物的物理 grid 作为 launched CTA 数，并分别记录 logical work units、"
            "每波 active work units 和 active physical CTAs；驻留数不在 1/2/4/8 时不插值。"
            "问题代码只是下一项证据需求，不是根因结论或正式验收结果。"
        ),
        "",
        "## 下一项证据分组",
        "",
        "| 代码 | 数量 |",
        "|---|---:|",
    ]
    for code, count in artifact["next_evidence_groups"].items():
        lines.append(f"| `{code}` | {count} |")
    lines.extend(
        [
            "",
            "## 原始误差超过 25% 的逐项记录",
            "",
            "| kernel | family/size | 原模型 (µs) | CUPTI (µs) | 原误差 | launched grid/residency | raw-skeleton 反事实 (µs) | 反事实误差 | 下一项证据 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    rows = [case for case in artifact["cases"] if not case["original_within_25_percent"]]
    rows.sort(key=lambda item: abs(float(item["original_signed_relative_error"])), reverse=True)
    for case in rows:
        predicted = case["counterfactual_model_s"]
        error = case["counterfactual_signed_relative_error"]
        lines.append(
            "| `{kernel}` | {family}/{size} | {model:.3f} | {cupti:.3f} | {original:+.1f}% | "
            "{grid}/{residency} | {predicted} | {error} | `{code}` |".format(
                kernel=case["kernel_class"],
                family=case["family"],
                size=case["input_size_tier"],
                model=float(case["model_s"]) * 1e6,
                cupti=float(case["cupti_median_s"]) * 1e6,
                original=float(case["original_signed_relative_error"]) * 100,
                grid=case["launched_physical_ctas"],
                residency=case["resident_ctas_per_sm"],
                predicted=("—" if predicted is None else f"{float(predicted) * 1e6:.3f}"),
                error=("—" if error is None else f"{float(error) * 100:+.1f}%"),
                code=case["next_evidence_code"],
            )
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal-analysis", type=Path, required=True)
    parser.add_argument("--wave-calibration", type=Path, required=True)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--csv-output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, required=True)
    arguments = parser.parse_args()
    formal = json.loads(arguments.formal_analysis.read_text(encoding="utf-8"))
    calibration = json.loads(arguments.wave_calibration.read_text(encoding="utf-8"))
    artifact = analyze(
        formal_analysis=formal,
        wave_calibration=calibration,
        formal_analysis_path=arguments.formal_analysis,
        wave_calibration_path=arguments.wave_calibration,
    )
    arguments.json_output.parent.mkdir(parents=True, exist_ok=True)
    arguments.json_output.write_text(
        json.dumps(artifact, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    arguments.csv_output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.csv_output.open("w", encoding="utf-8", newline="") as output:
        output.write(render_csv(artifact))
    arguments.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    arguments.markdown_output.write_text(render_markdown(artifact), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

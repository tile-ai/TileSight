"""Join frozen model and CUPTI artifacts and classify validation discrepancies.

This tool is intentionally diagnostic-only.  Its issue codes describe observed
error shapes and reviewable hypotheses; they do not alter prediction results.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return value


def _request(observation: dict[str, Any], request_id: str) -> dict[str, Any] | None:
    performance = observation.get("model_performance")
    if not isinstance(performance, dict):
        raise TypeError("profile observation has no model_performance")
    reports = performance.get("request_reports")
    if not isinstance(reports, list):
        raise TypeError("model_performance has no request_reports")
    matches = [row for row in reports if row.get("request_id") == request_id]
    if len(matches) > 1:
        raise ValueError(f"expected at most one {request_id} request report")
    return matches[0] if matches else None


def _native_request(observation: dict[str, Any]) -> dict[str, Any]:
    request = _request(observation, "native.full_kernel")
    if request is None:
        raise ValueError("expected exactly one native.full_kernel request report")
    return request


def _payload_bytes(observation: dict[str, Any], request_id: str) -> float | None:
    performance = observation.get("model_performance", {})
    for diagnosis in performance.get("diagnoses", []):
        if (
            diagnosis.get("request_id") != request_id
            or diagnosis.get("kind") != "transfer_anomaly"
        ):
            continue
        for value in diagnosis.get("modeled_values", []):
            if value.get("name") == "payload_bytes":
                return float(value["value"])
    return None


def _request_context_digests(request: dict[str, Any]) -> set[str]:
    contexts = request.get("cost_contexts")
    if isinstance(contexts, dict):
        contexts = [contexts]
    if not isinstance(contexts, list):
        return set()
    return {
        str(context["context_digest"])
        for context in contexts
        if isinstance(context, dict) and isinstance(context.get("context_digest"), str)
    }


def _selected_timings(
    phase: dict[str, Any], request: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return all timings selected by this request's cost contexts.

    A phase may retain timings for several contexts.  List order is not an
    execution-selection contract, so never use ``timings[0]`` implicitly.
    """

    timings = phase.get("timings", [])
    if not isinstance(timings, list) or not timings:
        return []
    context_digests = _request_context_digests(request)
    if context_digests:
        matches = [row for row in timings if row.get("context_digest") in context_digests]
        matched_digests = [str(row.get("context_digest")) for row in matches]
        if len(matched_digests) != len(set(matched_digests)):
            raise ValueError(
                f"phase {phase.get('phase_id')} has duplicate selected timing contexts"
            )
        if matches:
            return matches
        raise ValueError(
            f"phase {phase.get('phase_id')} has no timing for request contexts "
            f"{sorted(context_digests)!r}"
        )
    if len(timings) == 1:
        return [timings[0]]
    return []


def _work_bindings(request: dict[str, Any]) -> dict[str, dict[str, Any]]:
    graph = request.get("official_graph")
    if not isinstance(graph, dict):
        return {}
    bindings = graph.get("phase_work_bindings", [])
    if not isinstance(bindings, list):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for binding in bindings:
        if not isinstance(binding, dict) or not isinstance(binding.get("phase_id"), str):
            continue
        result[str(binding["phase_id"])] = binding
    return result


def _timing_snapshot(timing: dict[str, Any], *, selected: bool) -> dict[str, Any]:
    return {
        "context_digest": timing.get("context_digest"),
        "selected_by_request_context": selected,
        "modeled_latency_s": float(timing.get("modeled_latency_s", 0.0)),
        "resources": [
            {
                "resource": resource.get("resource"),
                "service_time_s": resource.get("service_time_s"),
                "offset_s": resource.get("offset_s"),
                "source": resource.get("source"),
            }
            for resource in timing.get("resources", [])
        ],
    }


def _phase_snapshot(phase: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
    selected = _selected_timings(phase, request)
    selected_ids = {id(timing) for timing in selected}
    binding = _work_bindings(request).get(str(phase.get("phase_id")), {})
    return {
        "phase_id": phase.get("phase_id"),
        "actor_id": phase.get("actor_id"),
        "placement": phase.get("placement"),
        "work_kinds": phase.get("work_kinds", []),
        "semantic_operation_kinds": phase.get("semantic_operation_kinds", []),
        "work_digest": binding.get("work_digest"),
        "workload": binding.get("workload"),
        "timings": [
            _timing_snapshot(timing, selected=id(timing) in selected_ids)
            for timing in phase.get("timings", [])
        ],
        "selected_modeled_latencies_s": [
            float(timing.get("modeled_latency_s", 0.0)) for timing in selected
        ],
    }


def _request_snapshot(request: dict[str, Any]) -> dict[str, Any]:
    graph = request.get("official_graph")
    phases = [
        _phase_snapshot(phase, request)
        for phase in request.get("phases", [])
        if isinstance(phase, dict)
    ]
    return {
        "request_id": request.get("request_id"),
        "numeric_scope": request.get("numeric_scope"),
        "cost_contexts": request.get("cost_contexts"),
        "whole_kernel": request.get("whole_kernel"),
        "periodic_regions": request.get("periodic_regions"),
        "region_memberships": (
            graph.get("region_memberships", []) if isinstance(graph, dict) else []
        ),
        "phase_count": len(phases),
        "phases": phases,
    }


def _cross_request_phase_contexts(
    native: dict[str, Any], periodic: dict[str, Any] | None
) -> list[dict[str, Any]]:
    if periodic is None:
        return []
    native_phases = {
        str(phase.get("phase_id")): phase
        for phase in native.get("phases", [])
        if isinstance(phase, dict)
    }
    periodic_phases = {
        str(phase.get("phase_id")): phase
        for phase in periodic.get("phases", [])
        if isinstance(phase, dict)
    }
    native_work = _work_bindings(native)
    periodic_work = _work_bindings(periodic)
    rows = []
    for phase_id in sorted(native_phases.keys() & periodic_phases.keys()):
        native_timings = _selected_timings(native_phases[phase_id], native)
        periodic_timings = _selected_timings(periodic_phases[phase_id], periodic)
        native_latencies = [
            float(timing.get("modeled_latency_s", 0.0)) for timing in native_timings
        ]
        periodic_latencies = [
            float(timing.get("modeled_latency_s", 0.0)) for timing in periodic_timings
        ]
        ratios = [
            native_latency / periodic_latency
            for native_latency in native_latencies
            for periodic_latency in periodic_latencies
            if periodic_latency != 0.0
        ]
        rows.append(
            {
                "phase_id": phase_id,
                "same_work_digest": native_work.get(phase_id, {}).get("work_digest")
                == periodic_work.get(phase_id, {}).get("work_digest"),
                "native_workload": native_work.get(phase_id, {}).get("workload"),
                "periodic_workload": periodic_work.get(phase_id, {}).get("workload"),
                "native_selected_latencies_s": native_latencies,
                "periodic_selected_latencies_s": periodic_latencies,
                "native_to_periodic_latency_ratios": ratios,
            }
        )
    return rows


def _top_phases(request: dict[str, Any], limit: int = 3) -> list[dict[str, Any]]:
    result = []
    for phase in request.get("phases", []):
        for timing in _selected_timings(phase, request):
            result.append(
                {
                    "phase_id": phase.get("phase_id"),
                    "actor_id": phase.get("actor_id"),
                    "placement": phase.get("placement"),
                    "work_kinds": phase.get("work_kinds", []),
                    "semantic_operation_kinds": phase.get(
                        "semantic_operation_kinds", []
                    ),
                    "modeled_latency_s": float(
                        timing.get("modeled_latency_s", 0.0)
                    ),
                    "context_digest": timing.get("context_digest"),
                    "resources": [
                        {
                            "resource": resource.get("resource"),
                            "service_time_s": resource.get("service_time_s"),
                        }
                        for resource in timing.get("resources", [])
                    ],
                }
            )
    return sorted(result, key=lambda row: row["modeled_latency_s"], reverse=True)[
        :limit
    ]


def _issue_code(row: dict[str, Any]) -> str:
    error = float(row["signed_relative_error"])
    native = row["native"]
    if abs(error) <= 0.25:
        return "WITHIN_TARGET"
    if error < -0.25:
        if int(native.get("waves", 0)) == 1:
            return "SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION"
        return "MULTI_WAVE_COMPOSITION_UNDERPREDICTION"
    ratio = float(row["model_s"]) / float(row["measured_s"])
    if ratio > 10.0 and int(native.get("waves", 0)) > 1:
        return "ACCESS_OR_MULTIPLICITY_OVERPROJECTION_CANDIDATE"
    if row["family"] == "attention":
        return "PERIODIC_NATIVE_COST_CONTEXT_DIVERGENCE_CANDIDATE"
    return "PHASE_WORK_OR_COST_OVERPREDICTION_CANDIDATE"


def _issue_explanation(code: str) -> str:
    return {
        "WITHIN_TARGET": "CUPTI 中位数与模型值的绝对相对误差不超过 25%。",
        "SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION": (
            "单 wave 模型显著低于 CUPTI；需区分 CTA 执行边界成本、phase 延迟和不规则访存。"
        ),
        "MULTI_WAVE_COMPOSITION_UNDERPREDICTION": (
            "多 wave 模型显著低于 CUPTI；需同时核查每 wave 成本、实际 residency 和 wave 组合。"
        ),
        "ACCESS_OR_MULTIPLICITY_OVERPROJECTION_CANDIDATE": (
            "多 wave 工作负载被严重高估；需分别核查 Work、访存投影和 region 重复次数的归属。"
        ),
        "PERIODIC_NATIVE_COST_CONTEXT_DIVERGENCE_CANDIDATE": (
            "复合 DAG 的完整 native 预测高于实测；需比较 periodic 与 native 对同一 phase 的 cost context。"
        ),
        "PHASE_WORK_OR_COST_OVERPREDICTION_CANDIDATE": (
            "部分 phase 的工作量、重复次数或 cost 可能高估，需按主导 phase 继续核查。"
        ),
        "CAPTURE_BOUNDARY_AMBIGUOUS": (
            "同一测例的捕获窗口包含额外 CUDA kernel，不能据此归因目标 TileOps kernel。"
        ),
    }[code]


def _load_observations(shards_dir: Path) -> dict[str, dict[str, Any]]:
    index = _read_json(shards_dir / "index.json")
    observations: dict[str, dict[str, Any]] = {}
    for shard in index.get("shards", []):
        payload = _read_json(shards_dir / shard["output"])
        rows = payload.get("profile_observations", [])
        if len(rows) != 1:
            raise ValueError(f"expected one observation in {shard['output']}")
        kernel_class = rows[0].get("kernel_class")
        if not isinstance(kernel_class, str) or kernel_class in observations:
            raise ValueError(f"invalid or duplicate kernel identity: {kernel_class}")
        observations[kernel_class] = rows[0]
    return observations


def build_analysis(
    *, model_shards_dir: Path, cupti_summary_path: Path
) -> dict[str, Any]:
    summary = _read_json(cupti_summary_path)
    observations = _load_observations(model_shards_dir)
    rows: list[dict[str, Any]] = []
    for comparison in summary.get("comparable_rows", []):
        kernel_class = comparison["kernel_class"]
        observation = observations[kernel_class]
        request = _native_request(observation)
        periodic_request = _request(observation, "periodic.primary")
        whole = request.get("whole_kernel")
        if not isinstance(whole, dict):
            raise TypeError(f"native request has no whole_kernel: {kernel_class}")
        row = {
            **comparison,
            "kernel_config": observation.get("kernel_config", {}),
            "kernel_call_arguments": observation.get("kernel_call_arguments", {}),
            "modeled_payload_bytes": _payload_bytes(
                observation, "native.full_kernel"
            ),
            "native": {
                key: whole.get(key)
                for key in (
                    "work_units",
                    "active_work_units",
                    "wave_capacity",
                    "waves",
                    "full_waves",
                    "tail_work_units",
                    "resident_ctas_per_sm",
                    "effective_resident_ctas_per_sm",
                    "per_work_unit_s",
                    "resident_group_s",
                    "tail_wave_s",
                    "kernel_body_s",
                )
            },
            "phase_count": len(request.get("phases", [])),
            "top_modeled_phases": _top_phases(request),
            "model_requests": {
                "native.full_kernel": _request_snapshot(request),
                "periodic.primary": (
                    _request_snapshot(periodic_request)
                    if periodic_request is not None
                    else None
                ),
            },
            "cross_request_phase_contexts": _cross_request_phase_contexts(
                request, periodic_request
            ),
        }
        row["issue_code"] = _issue_code(row)
        row["issue_explanation"] = _issue_explanation(row["issue_code"])
        evidence_flags = []
        if int(row["native"].get("resident_ctas_per_sm") or 0) == 1:
            evidence_flags.append("RESIDENCY_ONE")
        if float(row["model_s"]) < 2.0e-6:
            evidence_flags.append("MODEL_BELOW_2_US")
        if (
            int(row["native"].get("waves") or 0) == 1
            and int(row["native"].get("active_work_units") or 0)
            < int(row["native"].get("wave_capacity") or 0)
        ):
            evidence_flags.append("UNDERFILLED_GRID")
        row["evidence_flags"] = evidence_flags
        row["analysis_confidence"] = (
            "computed_under_legacy_activity_contract_exploratory"
            if row["issue_code"] == "WITHIN_TARGET"
            else "mechanical_grouping_requires_case_analysis"
        )
        rows.append(row)

    not_comparable = []
    for failure in summary.get("not_comparable_rows", []):
        row = dict(failure)
        status = str(row.get("status", "capture_failed"))
        row["issue_code"] = (
            "CAPTURE_BOUNDARY_AMBIGUOUS"
            if "exactly one kernel" in str(row.get("error_message", ""))
            else f"CUPTI_{status.upper()}"
        )
        row["issue_explanation"] = (
            _issue_explanation("CAPTURE_BOUNDARY_AMBIGUOUS")
            if row["issue_code"] == "CAPTURE_BOUNDARY_AMBIGUOUS"
            else "CUPTI 捕获未形成可比较结果；保留原始状态和错误，不推断数值模型根因。"
        )
        row["analysis_confidence"] = "confirmed_capture_contract_failure"
        not_comparable.append(row)

    failing = [row for row in rows if row["issue_code"] != "WITHIN_TARGET"]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in failing:
        grouped[row["issue_code"]].append(row)
    issue_groups = []
    for code, group in sorted(grouped.items()):
        issue_groups.append(
            {
                "issue_code": code,
                "explanation": _issue_explanation(code),
                "case_count": len(group),
                "families": dict(sorted(Counter(row["family"] for row in group).items())),
                "median_absolute_relative_error": median(
                    float(row["absolute_relative_error"]) for row in group
                ),
                "mean_absolute_relative_error": fmean(
                    float(row["absolute_relative_error"]) for row in group
                ),
                "kernel_classes": sorted(row["kernel_class"] for row in group),
            }
        )
    if not_comparable:
        issue_groups.append(
            {
                "issue_code": "CUPTI_NOT_COMPARABLE",
                "explanation": "CUPTI 捕获未满足可比较合同，按原始状态逐项保留。",
                "case_count": len(not_comparable),
                "families": {},
                "kernel_classes": sorted(
                    str(row.get("kernel_class")) for row in not_comparable
                ),
            }
        )
    return {
        "schema_version": "tileops-model-cupti-baseline-analysis/v1",
        "evidence_status": "exploratory",
        "formal_acceptance_eligible": False,
        "unmet_gates": [
            "compiled_artifact_exact_symbol_binding",
            "immutable_resume_identity_and_artifact_validation",
            "capture_interval_gpu_interference_monitoring",
            "prefrozen_small_medium_large_acceptance_inventory",
        ],
        "source_summary": str(cupti_summary_path.resolve()),
        "source_summary_digest": summary.get("summary_digest"),
        "model_shards_dir": str(model_shards_dir.resolve()),
        "environment": summary.get("environment"),
        "counts": {
            **summary.get("counts", {}),
            "analyzed_over_25_percent": len(failing),
            "classified_not_comparable": len(not_comparable),
        },
        "issue_groups": issue_groups,
        "evidence_flag_counts": dict(
            sorted(
                Counter(
                    flag
                    for row in rows
                    for flag in row.get("evidence_flags", [])
                ).items()
            )
        ),
        "comparable_cases": rows,
        "not_comparable_cases": not_comparable,
    }


def _markdown(analysis: dict[str, Any]) -> str:
    counts = analysis["counts"]
    lines = [
        "# TileOps 全仓模型时间与 CUPTI 实测探索性基线",
        "",
        (
            "> 本文只记录冻结代码上的探索性实验事实、误差形态和待验证假设，不包含模型修改。"
            "当前 runner 尚未通过 exact-symbol、resume 和运行期间 GPU 干扰 gate，不能作为最终验收证据。"
        ),
        "",
        "## 结果摘要",
        "",
        f"- 模型侧候选：{counts['expected']} 个 kernel class。",
        f"- 满足旧版单 activity 合同的可比候选：{counts['comparable']} 个；不可比：{counts['not_comparable']} 个。",
        f"- 误差不超过 25%：{counts['within_25_percent']} 个。",
        f"- 误差超过 25%：{counts['over_25_percent']} 个，已逐项归类 {counts['analyzed_over_25_percent']} 个。",
        "",
        "这里的 CUPTI 时间是 GPU kernel activity 时长，不含 Python 调用和 CPU 提交时间。",
        "模型值固定取完整 native 请求的 `kernel_body_s`，不使用 II 代替完整 kernel 时间。",
        "每个 case 的 JSON 同时保留 periodic/native request、全部 timing context、Work binding 和 region membership。",
        "",
        "## 问题分组",
        "",
        "| 问题代码 | 数量 | 说明 |",
        "|---|---:|---|",
    ]
    for group in analysis["issue_groups"]:
        lines.append(
            f"| `{group['issue_code']}` | {group['case_count']} | {group['explanation']} |"
        )
    lines.extend(
        [
            "",
            (
                "这些代码是审计入口，不是未经验证的根因结论。尤其是执行下界、动态次数和复合 DAG "
                "问题，必须分别用独立 microbenchmark 或 graph 审计确认后才能进入实现。"
            ),
            "",
            "## 逐项结果",
            "",
            "| kernel | family | 模型 (us) | CUPTI 中位数 [P10, P90] (us) | 误差 | waves | phases | 归类 |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    rows = sorted(
        analysis["comparable_cases"],
        key=lambda row: float(row["absolute_relative_error"]),
        reverse=True,
    )
    for row in rows:
        lines.append(
            f"| `{row['kernel_class']}` | {row['family']} | {row['model_s'] * 1e6:.3f} | "
            f"{row['measured_s'] * 1e6:.3f} [{row['cupti_p10_s'] * 1e6:.3f}, "
            f"{row['cupti_p90_s'] * 1e6:.3f}] | {row['signed_relative_error']:+.1%} | "
            f"{row['native'].get('waves')} | {row['phase_count']} | `{row['issue_code']}` |"
        )
    lines.extend(
        [
            "",
            "## 不可比较的捕获",
            "",
            "| kernel | 原因 |",
            "|---|---|",
        ]
    )
    for row in analysis["not_comparable_cases"]:
        message = str(row.get("error_message", "")).replace("|", "\\|")
        lines.append(f"| `{row.get('kernel_class')}` | {message} |")
    lines.extend(
        [
            "",
            "## 规模字段的限制",
            "",
            (
                "`logical_tensor_argument_bytes_per_launch` 只统计调用时已经存在的输入张量。"
                "对只生成输出的 kernel，它可能是 0，因此不能单独代表工作规模。报告同时保留模型侧的 "
                "`modeled_payload_bytes`、work units、waves 和具体参数；后续规模分组应改用语义工作量，"
                "不能根据输入字节数做模型修补。"
            ),
            "",
            (
                "完整实验环境、每次 CUPTI 采样的均值/中位数/标准差/极值、产物 SHA-256、"
                "kernel 参数、主导 phase 和 native wave 信息保存在同名 JSON/CSV 文件中。"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _flat_rows(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "evidence_status": analysis["evidence_status"],
            "formal_acceptance_eligible": analysis["formal_acceptance_eligible"],
            "kernel_class": row["kernel_class"],
            "test_id": row["test_id"],
            "family": row["family"],
            "model_us": row["model_s"] * 1e6,
            "cupti_median_us": row["measured_s"] * 1e6,
            "cupti_p10_us": row["cupti_p10_s"] * 1e6,
            "cupti_p90_us": row["cupti_p90_s"] * 1e6,
            "signed_relative_error": row["signed_relative_error"],
            "within_25_percent": row["within_25_percent"],
            "waves": row["native"].get("waves"),
            "work_units": row["native"].get("work_units"),
            "phase_count": row["phase_count"],
            "issue_code": row["issue_code"],
        }
        for row in analysis["comparable_cases"]
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-shards-dir", type=Path, required=True)
    parser.add_argument("--cupti-summary", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    arguments = parser.parse_args()
    analysis = build_analysis(
        model_shards_dir=arguments.model_shards_dir,
        cupti_summary_path=arguments.cupti_summary,
    )
    arguments.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_prefix.with_suffix(".json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    arguments.output_prefix.with_suffix(".md").write_text(
        _markdown(analysis), encoding="utf-8"
    )
    flat_rows = _flat_rows(analysis)
    fields = list(flat_rows[0]) if flat_rows else ["kernel_class"]
    with arguments.output_prefix.with_suffix(".csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

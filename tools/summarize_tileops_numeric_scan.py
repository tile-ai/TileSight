"""Summarize an observation-only full TileOps numeric scan.

This tool is deliberately read-only with respect to adapter behavior.  It
classifies the earliest boundary reached by every statically discovered kernel
class and preserves all diagnostic-code-to-kernel relationships for later,
systematic remediation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _merge_observation_layers(paths: list[Path]) -> dict[str, Any]:
    """Overlay later calibration/replay captures by kernel-class identity."""

    layers = [_load(path) for path in paths]
    if not layers:
        raise ValueError("at least one numeric observation layer is required")
    by_class: dict[str, dict[str, Any]] = {}
    for path, layer in zip(paths, layers, strict=True):
        if layer.get("pytest_exitstatus") != 0:
            raise ValueError(f"observation layer did not complete: {path}")
        for profile in layer.get("profile_observations", ()):
            by_class[profile["kernel_class"]] = profile
    merged = dict(layers[0])
    merged["profile_observations"] = list(by_class.values())
    merged["profile_observation_count"] = len(by_class)
    merged["pytest_exitstatus"] = 0
    return merged


def _stage_status(profile: dict[str, Any], name: str) -> str | None:
    return next(
        (
            stage["status"]
            for stage in profile.get("stages", ())
            if stage["stage"] == name
        ),
        None,
    )


def _diagnostics(profile: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "stage": stage["stage"],
            "stage_status": stage["status"],
            **diagnostic,
        }
        for stage in profile.get("stages", ())
        for diagnostic in stage.get("diagnostics", ())
    ]


def _latencies(requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    for request in requests:
        native = request.get("native")
        if native is not None:
            values.append(
                {
                    "request_id": request["request_id"],
                    "request_scope": request["request_scope"],
                    "numeric_scope": request["numeric_scope"],
                    "kind": "native",
                    "kernel_body_s": native["kernel_body_s"],
                    "total_s": native["total_s"],
                }
            )
        for estimate in request.get("periodic", ()):
            values.append(
                {
                    "request_id": request["request_id"],
                    "request_scope": request["request_scope"],
                    "numeric_scope": request["numeric_scope"],
                    "kind": "periodic",
                    "region_id": estimate["region_id"],
                    "selected_ii_s": estimate["selected_ii_s"],
                    "best_ii_s": estimate["best_ii_s"],
                    "worst_ii_s": estimate["worst_ii_s"],
                }
            )
    return values


def _classify(profile: dict[str, Any] | None) -> str:
    if profile is None:
        return "static_without_concrete_fixture"
    if profile.get("disposition") == "builder_unavailable":
        return "precall_builder_unavailable"
    if _stage_status(profile, "entry") == "failed":
        return "entry_failed"
    if _stage_status(profile, "semantic") == "failed":
        return "semantic_failed"
    if _stage_status(profile, "readiness") == "partial":
        return "readiness_partial"
    if _latencies(profile.get("numeric_requests", [])):
        return "latency_produced"
    return "numeric_blocked"


def _short(kernel_class: str) -> str:
    return kernel_class.rsplit(".", 1)[-1]


def _microseconds(value: float) -> str:
    return f"{value * 1e6:.6f} us"


def _render_markdown(summary: dict[str, Any]) -> str:
    counts = summary["outcome_counts"]
    lines = [
        "# TileOps 全 kernel 通用数值路径扫描（R6）",
        "",
        "> 本轮只观测并登记问题，不修改 decoder、semantic、topology、Work、cost 或 TileSight assembly 规则；不比较 CUPTI。",
        "",
        "## 扫描口径",
        "",
        f"- TileOps revision：`{summary['tileops_revision']}`",
        f"- 静态发现：{summary['static_kernel_classes']} 个 kernel class",
        f"- 官方测试可提供 concrete specialization：{summary['observed_kernel_classes']} 个",
        f"- 真正进入 adapter 公共 API：{summary['adapter_attempted_kernel_classes']} 个",
        f"- semantic 完整：{summary['semantic_complete_kernel_classes']} 个",
        f"- 至少一个 TileSight request 产出 latency：{summary['latency_kernel_classes']} 个",
        f"- 所有正式 request 均完成：{summary['fully_numeric_complete_kernel_classes']} 个",
        "- GPU/calibration：H200，`h200-sm90a-1500mhz-work-v1`；结果不是 CUPTI 准确度验证。",
        "",
        "扫描单位是每个 kernel class 的一个官方 concrete specialization，不穷举 shape/dtype 参数空间。Op 只作为来源信息，支持结论针对 kernel。",
        "",
        "## 互斥结果",
        "",
        "| 最早边界 | class 数 | 含义 |",
        "|---|---:|---|",
        f"| `static_without_concrete_fixture` | {counts.get('static_without_concrete_fixture', 0)} | 静态发现，但官方测试未提供可重建 specialization；不判定支持与否 |",
        f"| `precall_builder_unavailable` | {counts.get('precall_builder_unavailable', 0)} | 已捕获真实 Kernel，但 pre-call 时没有 `get_tir`/PrimFunc 入口；属于入口面缺口 |",
        f"| `entry_failed` | {counts.get('entry_failed', 0)} | specialization 无法按当前公共入口 materialize |",
        f"| `semantic_failed` | {counts.get('semantic_failed', 0)} | 已得到 TIR，但 semantic 建树硬失败 |",
        f"| `readiness_partial` | {counts.get('readiness_partial', 0)} | semantic 完整，但 Work/topology/compile readiness 不闭合 |",
        f"| `numeric_blocked` | {counts.get('numeric_blocked', 0)} | readiness 完整，但 cost composition/calibration 未产生数值 |",
        f"| `latency_produced` | {counts.get('latency_produced', 0)} | 至少一个正式 TileSight request 返回正数 latency |",
        "",
        "结论：当前不能声称 TileOps 全仓已支持。通用路径能自然覆盖少量 GEMM/attention/conv/elementwise/Mamba 实例，但主要缺口集中在 Work 证明、表达式语义、入口 materialization 和 cost composition。",
        "",
        "## 已产出 latency 的 kernel",
        "",
        "| kernel | request | scope | latency |",
        "|---|---|---|---:|",
    ]
    rows_by_class = {row["kernel_class"]: row for row in summary["kernels"]}
    for kernel_class in summary["latency_kernel_class_ids"]:
        for latency in rows_by_class[kernel_class]["latencies"]:
            value = (
                _microseconds(latency["total_s"])
                if latency["kind"] == "native"
                else _microseconds(latency["selected_ii_s"])
            )
            scope = latency["numeric_scope"]
            if latency["kind"] == "periodic":
                scope += f" / `{latency['region_id']}`"
            lines.append(
                f"| `{kernel_class}` | `{latency['request_id']}` | {scope} | {value} |"
            )
    lines.extend(
        [
            "",
            "一个 class 可能只完成 periodic request、而 full-native request 仍失败；因此这里的口径是“至少一个 latency”，不是“所有请求完整”。",
            "",
            "## 问题族",
            "",
            "| diagnostic | 受影响 class | 出现次数 |",
            "|---|---:|---:|",
        ]
    )
    for code, issue in summary["diagnostic_groups"].items():
        lines.append(
            f"| `{code}` | {issue['kernel_class_count']} | {issue['occurrence_count']} |"
        )
    lines.extend(
        [
            "",
            "完整的 `diagnostic → kernel class` 集合、每个 kernel 的来源 Op、测试入口、阶段状态和 numeric payload 均保存在同目录 JSON 中。后续修复应按问题族统一设计，再重跑全量扫描；本轮不接受逐 kernel hotfix。",
            "",
            "## 硬失败明细",
            "",
            "| kernel | 边界 | error |",
            "|---|---|---|",
        ]
    )
    for failure in summary["hard_failures"]:
        message = failure["message"].replace("|", "\\|")
        exception = failure.get("exception_message")
        if exception:
            message += f" — {exception}".replace("|", "\\|")
        lines.append(
            f"| `{failure['kernel_class']}` | `{failure['stage']}` | {message} |"
        )
    lines.extend(
        [
            "",
            "## 后续统一修改边界",
            "",
            "1. 先解决 concrete entry/materialization 的统一协议，不在 scanner 中猜 kernel family。",
            "2. 再按 expression effect、address/footprint proof、transfer symbolic、multi-launch topology 四类扩充通用事实与证明能力。",
            "3. semantic/readiness 闭合后，集中解决 cost composition 与 calibration 覆盖；不得用 fallback 数字伪造 latency。",
            "4. 每轮修改后重跑相同 226/191 分母，并检查旧问题集合是否按预期收缩、是否产生新回归。",
            "",
        ]
    )
    return "\n".join(lines)


def build_summary(
    static: dict[str, Any], observations: dict[str, Any]
) -> dict[str, Any]:
    profiles = observations["profile_observations"]
    by_class = {profile["kernel_class"]: profile for profile in profiles}
    if len(by_class) != len(profiles):
        raise ValueError("numeric observations contain duplicate kernel classes")
    static_classes = {item["kernel_class"] for item in static["kernels"]}
    if not set(by_class) <= static_classes:
        raise ValueError(
            "numeric observations contain a class outside static inventory"
        )
    if observations.get("pytest_exitstatus") != 0:
        raise ValueError("the official pytest observation run did not complete")

    diagnostic_classes: dict[str, set[str]] = defaultdict(set)
    diagnostic_occurrences: Counter[str] = Counter()
    diagnostic_boundaries: dict[str, set[str]] = defaultdict(set)
    diagnostic_messages: dict[str, set[str]] = defaultdict(set)
    hard_failures: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for static_kernel in static["kernels"]:
        kernel_class = static_kernel["kernel_class"]
        profile = by_class.get(kernel_class)
        diagnostics = [] if profile is None else _diagnostics(profile)
        for diagnostic in diagnostics:
            code = diagnostic["code"]
            diagnostic_classes[code].add(kernel_class)
            diagnostic_occurrences[code] += 1
            diagnostic_boundaries[code].add(diagnostic["boundary"])
            diagnostic_messages[code].add(diagnostic["message"])
            if diagnostic["stage_status"] == "failed":
                details = diagnostic.get("details") or {}
                hard_failures.append(
                    {
                        "kernel_class": kernel_class,
                        "stage": diagnostic["stage"],
                        "code": code,
                        "message": diagnostic["message"],
                        "exception_type": details.get("exception_type"),
                        "exception_message": details.get("exception_message"),
                    }
                )
        requests = [] if profile is None else profile.get("numeric_requests", [])
        rows.append(
            {
                "kernel_class": kernel_class,
                "op_classes": static_kernel["op_classes"],
                "source_file": static_kernel["source_file"],
                "source_line": static_kernel["source_line"],
                "static_extern_candidate": static_kernel["static_extern_candidate"],
                "test_id": None if profile is None else profile.get("test_id"),
                "disposition": None if profile is None else profile.get("disposition"),
                "kernel_config": None
                if profile is None
                else profile.get("kernel_config"),
                "entry_specialization": None
                if profile is None
                else profile.get("entry_specialization"),
                "tir_structural_hash": None
                if profile is None
                else profile.get("tir_structural_hash"),
                "outcome": _classify(profile),
                "overall_status": None
                if profile is None
                else profile.get("overall_status"),
                "stage_statuses": (
                    {}
                    if profile is None
                    else {
                        stage["stage"]: stage["status"]
                        for stage in profile.get("stages", ())
                    }
                ),
                "diagnostic_codes": sorted({item["code"] for item in diagnostics}),
                "numeric_requests": requests,
                "latencies": _latencies(requests),
            }
        )

    outcomes = Counter(row["outcome"] for row in rows)
    latency_ids = sorted(row["kernel_class"] for row in rows if row["latencies"])
    semantic_complete = sum(
        row["stage_statuses"].get("semantic") == "complete" for row in rows
    )
    return {
        "schema_version": "tileops-full-numeric-generic-scan-summary/v1",
        "scan_policy": "observation_only_no_production_hotfix_no_cupti_comparison",
        "profile_unit": "one_official_concrete_specialization_per_kernel_class",
        "tileops_revision": static["tileops_revision"],
        "static_kernel_classes": len(rows),
        "observed_kernel_classes": len(profiles),
        "adapter_attempted_kernel_classes": sum(
            row["outcome"]
            not in {"static_without_concrete_fixture", "precall_builder_unavailable"}
            for row in rows
        ),
        "semantic_complete_kernel_classes": semantic_complete,
        "latency_kernel_classes": len(latency_ids),
        "fully_numeric_complete_kernel_classes": sum(
            row["overall_status"] == "complete" for row in rows
        ),
        "latency_kernel_class_ids": latency_ids,
        "outcome_counts": dict(sorted(outcomes.items())),
        "diagnostic_groups": {
            code: {
                "kernel_class_count": len(diagnostic_classes[code]),
                "occurrence_count": diagnostic_occurrences[code],
                "boundaries": sorted(diagnostic_boundaries[code]),
                "sample_messages": sorted(diagnostic_messages[code])[:5],
                "kernel_classes": sorted(diagnostic_classes[code]),
            }
            for code in sorted(diagnostic_classes)
        },
        "hard_failures": sorted(
            hard_failures, key=lambda item: (item["stage"], item["kernel_class"])
        ),
        "kernels": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--static-inventory", type=Path, required=True)
    parser.add_argument(
        "--observations",
        type=Path,
        action="append",
        required=True,
        help=(
            "numeric capture layer; repeat in chronological order so focused "
            "replays replace their earlier kernel-class observation"
        ),
    )
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, required=True)
    arguments = parser.parse_args()
    summary = build_summary(
        _load(arguments.static_inventory),
        _merge_observation_layers(arguments.observations),
    )
    summary["source_artifacts"] = {
        "static_inventory": {
            "name": arguments.static_inventory.name,
            "sha256": _sha256(arguments.static_inventory),
        },
        "numeric_observations": [
            {"name": path.name, "sha256": _sha256(path)}
            for path in arguments.observations
        ],
    }
    arguments.json_output.parent.mkdir(parents=True, exist_ok=True)
    arguments.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    arguments.json_output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    arguments.markdown_output.write_text(_render_markdown(summary), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

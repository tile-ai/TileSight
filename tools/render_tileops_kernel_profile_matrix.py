"""Render a kernel-centric TileOps scan matrix without changing scan results."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _short(value: str) -> str:
    return value.rsplit(".", 1)[-1]


def _codes(profile: dict[str, Any]) -> list[str]:
    return sorted(
        {
            diagnostic["code"]
            for stage in profile.get("stages", ())
            for diagnostic in stage.get("diagnostics", ())
        }
    )


def _json_cell(value: Any) -> str:
    if value in (None, {}, []):
        return "—"
    return "`" + json.dumps(value, sort_keys=True, separators=(",", ":")) + "`"


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _requested_scopes(value: Any) -> tuple[str, ...]:
    result = set()
    if isinstance(value, dict):
        scope = value.get("requested_scope")
        if isinstance(scope, str):
            result.add(scope)
        for item in value.values():
            result.update(_requested_scopes(item))
    elif isinstance(value, list):
        for item in value:
            result.update(_requested_scopes(item))
    return tuple(sorted(result))


def _normalized_profiles(dynamic_payloads: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_class: dict[str, list[dict[str, Any]]] = {}
    for payload in dynamic_payloads:
        if "kernel_profiles" in payload:
            profiles = payload["kernel_profiles"]
            for profile in profiles:
                item = dict(profile)
                item["observation_source"] = "explicit_fixture"
                by_class.setdefault(item["kernel_class"], []).append(item)
            continue
        records = {
            (item["test_id"], item["selected_kernel"]["kernel_class"]): item
            for item in payload.get("records", ())
        }
        for profile in payload.get("profile_observations", ()):
            item = dict(profile)
            item["observation_source"] = "official_pytest_dispatch"
            dispatch = records.get((item.get("test_id"), item["kernel_class"]))
            if dispatch is not None:
                item["workload_parameters"] = dispatch.get("kernel_call_arguments")
            by_class.setdefault(item["kernel_class"], []).append(item)
    return by_class


def _numeric_summary(profile: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for request in profile.get("numeric_requests", ()):
        item: dict[str, Any] = {
            "request_id": request["request_id"],
            "scope": request.get("request_scope"),
            "numeric_scope": request.get("numeric_scope"),
            "status": request.get("overall_status"),
        }
        if request.get("periodic"):
            values = request["periodic"]
            item["selected_ii_s"] = sorted(
                {value["selected_ii_s"] for value in values}
            )
            item["best_ii_s"] = sorted({value["best_ii_s"] for value in values})
            item["worst_ii_s"] = sorted({value["worst_ii_s"] for value in values})
        if request.get("native") is not None:
            item["kernel_body_s"] = request["native"]["kernel_body_s"]
            item["total_s"] = request["native"]["total_s"]
        result.append(item)
    return result


def build_rows(
    static: dict[str, Any],
    dynamic_payloads: list[dict[str, Any]],
    cupti_comparisons: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    profiles_by_class = _normalized_profiles(dynamic_payloads)

    rows: list[dict[str, Any]] = []
    for kernel in static["kernels"]:
        profiles = profiles_by_class.get(kernel["kernel_class"], ())
        if not profiles:
            profiles = ({},)
        for profile in profiles:
            disposition = profile.get("disposition", "fixture_missing")
            overall = profile.get("overall_status")
            numeric = _numeric_summary(profile)
            if disposition == "excluded_call_extern":
                actual = "excluded_call_extern"
            elif overall is None:
                actual = (
                    "entry_unavailable" if disposition == "builder_unavailable" else "not_evaluated"
                )
            elif numeric and all(item.get("status") == "complete" for item in numeric):
                actual = "numeric_complete"
            else:
                actual = f"ir_only_{overall}"
            if disposition == "excluded_call_extern":
                theoretical = "excluded"
            elif numeric and all(item.get("status") == "complete" for item in numeric):
                theoretical = "supported_current_specialization"
            elif overall == "complete":
                theoretical = "pending_numeric_cost_gate"
            elif profile:
                theoretical = "not_ready_on_current_adapter"
            else:
                theoretical = "not_evaluated"
            fixture_id = profile.get("fixture_id") or profile.get("test_id")
            comparison = cupti_comparisons.get(fixture_id)
            row = {
                    "kernel_class": kernel["kernel_class"],
                    "op_classes": kernel["op_classes"],
                    "fixture_id": fixture_id,
                    "observation_source": profile.get("observation_source"),
                    "workload_parameters": profile.get("workload_parameters"),
                    "kernel_config": profile.get("specialization") or profile.get("kernel_config"),
                    "extern_disposition": (
                        "excluded_concrete_tir"
                        if disposition == "excluded_call_extern"
                        else (
                            "source_candidate_requires_tir"
                            if kernel["static_extern_candidate"]
                            else "no_static_evidence"
                        )
                    ),
                    "bound_type": (
                        ",".join(
                            sorted(
                                {
                                    item["scope"]
                                    for item in numeric
                                    if item.get("scope")
                                }
                            )
                        )
                        or ",".join(_requested_scopes(profile.get("readiness")))
                        or "not_evaluated"
                    ),
                    "theoretical_support": theoretical,
                    "actual_support": actual,
                    "model_estimate_s": numeric or None,
                    "measurement": (
                        None if comparison is None else comparison["measurement"]
                    ),
                    "relative_error": (
                        None if comparison is None else comparison["relative_error"]
                    ),
                    "diagnostic_codes": _codes(profile),
                    "source_file": kernel["source_file"],
                    "source_line": kernel["source_line"],
                }
            if comparison is not None:
                if comparison["kernel_class"] != row["kernel_class"]:
                    raise ValueError(f"CUPTI comparison kernel mismatch for {fixture_id}")
                if comparison["bound_type"] != row["bound_type"]:
                    raise ValueError(f"CUPTI comparison scope mismatch for {fixture_id}")
            rows.append(row)
    return rows


def render(rows: list[dict[str, Any]], static: dict[str, Any]) -> str:
    actual = Counter(row["actual_support"] for row in rows)
    lines = [
        "# TileOps kernel profiling 扫描矩阵",
        "",
        "> 本表是扫描证据，不是支持列表。扫描期冻结生产 decoder、topology、Work、cost 与 TileSight assembly；失败只登记，扫描结束后统一修改。",
        "",
        "## 扫描身份",
        "",
        f"- TileOps revision：`{static.get('tileops_revision')}`；dirty：`{static.get('tileops_dirty')}`",
        f"- 静态 kernel class：{static['kernel_class_count']}；Op class：{static['op_class_count']}",
        f"- 当前矩阵行：{len(rows)}；状态：`{dict(sorted(actual.items()))}`",
        "- `ir_only_complete` 只代表结构/readiness 链通过，不代表已经得到数值 latency；数值支持必须再过 calibration、TileSight 与同 scope CUPTI gate。",
        "",
        "## Kernel 级矩阵",
        "",
        "| kernel | discovering Op | fixture / 实验参数 | kernel config | extern | bound | 理论支持 | 实际支持 | model | CUPTI | error | diagnostic |",
        "|---|---|---|---|---|---|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        fixture = row["fixture_id"] or "—"
        if row["observation_source"]:
            fixture += "<br>" + row["observation_source"]
        if row["workload_parameters"]:
            fixture += "<br>" + _json_cell(row["workload_parameters"])
        lines.append(
            "| "
            + " | ".join(
                _escape(value)
                for value in (
                    f"`{row['kernel_class']}`",
                    "<br>".join(f"`{item}`" for item in row["op_classes"]) or "—",
                    fixture,
                    _json_cell(row["kernel_config"]),
                    row["extern_disposition"],
                    row["bound_type"],
                    row["theoretical_support"],
                    row["actual_support"],
                    _json_cell(row["model_estimate_s"]),
                    _json_cell(row["measurement"]),
                    ("—" if row["relative_error"] is None else f"{row['relative_error']:+.2%}"),
                    ", ".join(f"`{item}`" for item in row["diagnostic_codes"]) or "—",
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 当前缺口",
            "",
            "- `fixture_missing/not_evaluated` 是显式扫描缺口，不等价于不支持。",
            "- `pending_numeric_cost_gate` 尚未运行 microbenchmark profile、TileSight 数值 lowering 与 CUPTI 同 scope 对照。",
            "- 源码层 extern 命中只作候选；只有 concrete TIR evidence 才能执行排除。",
            "- 多-kernel Op 不在本轮数值范围；Op 只保留 discovery provenance。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--static-inventory", type=Path, required=True)
    parser.add_argument("--dynamic-observations", type=Path, action="append", default=[])
    parser.add_argument("--cupti-comparisons", type=Path)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, required=True)
    arguments = parser.parse_args()
    static = json.loads(arguments.static_inventory.read_text(encoding="utf-8"))
    dynamic_payloads = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in arguments.dynamic_observations
    ]
    cupti_payload = (
        {"comparisons": []}
        if arguments.cupti_comparisons is None
        else json.loads(arguments.cupti_comparisons.read_text(encoding="utf-8"))
    )
    cupti_comparisons = {
        item["fixture_id"]: item for item in cupti_payload["comparisons"]
    }
    rows = build_rows(static, dynamic_payloads, cupti_comparisons)
    payload = {
        "schema_version": "tileops-kernel-profile-matrix/v1",
        "scan_policy": "observation_only_no_production_hotfix",
        "tileops_revision": static.get("tileops_revision"),
        "rows": rows,
    }
    arguments.json_output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    arguments.markdown_output.write_text(render(rows, static), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

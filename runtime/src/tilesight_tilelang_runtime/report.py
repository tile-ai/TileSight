"""One numerical report model feeds JSON, CSV and HTML without a model import."""

import csv
from html import escape
import json
from pathlib import Path

from .comparison import numerical_comparison
from .contracts import digest, validate_observation, write_json
from .diagnostics import diagnose


def build_report(observation, joint=None, *, thresholds=None):
    validate_observation(observation)
    if joint is not None and joint.get("observed_model_inputs", {}).get("observation_digest") != digest(observation):
        raise ValueError("joint result belongs to a different observation")
    comparison = numerical_comparison(observation, joint) if joint is not None else None
    # An unverified/different source cannot be used for demand comparisons either.
    diagnosis_joint = joint if comparison and comparison["numerical_eligibility"]["same_source"] else None
    questions, rates, config = diagnose(observation, diagnosis_joint, thresholds)
    if comparison:
        compared = comparison["joint_relative_difference"] is not None or comparison["baseline_relative_difference"] is not None
        def percent(value):
            return "未比较" if value is None else f"{value:+.2%}"
        questions[-1].update(status="compared" if compared else "not_compared", metric_keys=["duration_s"] if comparison["ncu_duration_s"] is not None else [],
            interpretation=(f"纯模型差异 {percent(comparison['baseline_relative_difference'])}；联合模型差异 {percent(comparison['joint_relative_difference'])}。" + comparison["interpretation"]) if compared else "拒绝数值比较：" + "; ".join(comparison["numerical_eligibility"]["reasons"]),
            rules=[{"rule_id": "same_source_kernel_body_difference", **comparison}])
    return {"schema_version": "tilesight-runtime-report/v2", "mode": "joint" if joint else "runtime", "status": observation["status"],
            "observation": observation, "questions": questions, "cache_rates": rates, "comparison": comparison, "joint_result": joint,
            "diagnostic_configuration": config,
            "source_index": (diagnosis_joint["source_manifest"] if diagnosis_joint else observation["request"].get("source_manifest", {})).get("source_index"),
            "source_index_scope": "current_joint_process" if diagnosis_joint else "capture_process",
            "capture_source_index": observation["request"].get("source_manifest", {}).get("source_index"),
            "timeline": [], "timeline_status": "not_observed", "accounting": "raw kernel totals have one owner; allocated sets are views of those totals"}


def export_report(report, output):
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "report.json", report)
    observation = report["observation"]
    def safe(value):
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, ensure_ascii=False)
        if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
            return "'" + value
        return value
    def write_csv(name, columns, rows):
        with (directory / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows({k: safe(row.get(k)) for k in columns} for row in rows)
    write_csv("metrics.csv", ["key", "name", "category", "status", "scope", "layer", "direction", "path", "unit", "value", "raw_unit", "raw_value", "denominator", "reason"], observation["metrics"].values())
    write_csv("questions.csv", ["id", "question", "status", "scope", "metric_keys", "missing_metric_keys", "interpretation", "rules"], report["questions"])
    if report["source_index"]:
        rows = report["source_index"]["operations"]
        write_csv("tile_operations.csv", list(rows[0]) if rows else ["id"], rows)
    if report["joint_result"]:
        allocations = []
        for group in report["joint_result"]["joint"]["memory_cost"].get("observed_demand_evidence", []):
            for member in group.get("members") or [{}]:
                allocations.append({"owner": group.get("owner"), "status": group["status"], "reason": group.get("reason"),
                    "observed_total_bytes": group.get("observation", {}).get("bytes"), "source_total_bytes": group.get("source_total_bytes"),
                    "observation": group.get("observation"), "derivation": group.get("derivation"), "path_proof": group.get("path_proof"), **member})
        write_csv("memory_allocations.csv", ["owner", "status", "reason", "observed_total_bytes", "source_total_bytes", "phase_id", "access_ids", "path", "weight_bytes", "weight_fraction", "occurrences", "source_per_occurrence_bytes", "adopted_kernel_bytes", "adopted_per_occurrence_bytes", "observation", "derivation", "path_proof"], allocations)
    sections = []
    labels = {"diagnostic_hint": "有诊断线索", "observed_difference": "观测到差异或额外流量", "invalid_evidence": "计数证据不一致", "not_triggered": "已检查规则未触发", "insufficient_evidence": "证据不足", "not_compared": "尚未比较", "compared": "已展示数值差异"}
    for question in report["questions"]:
        details = escape(json.dumps({"scope": question["scope"], "rules": question["rules"], "missing_metric_keys": question["missing_metric_keys"]}, indent=2, ensure_ascii=False))
        sections.append(f"<section><h2>{escape(question['question'])}</h2><p>{escape(labels[question['status']])}</p><p>{escape(question['interpretation'])}</p><details><summary>数值、规则与阈值依据</summary><pre>{details}</pre></details></section>")
    details = {"target": observation.get("launch"), "capture": observation["request"]["capture"], "provenance": observation["provenance"],
               "cache_rates": report["cache_rates"], "comparison": report["comparison"], "source_index": report["source_index"], "diagnostic_configuration": report["diagnostic_configuration"]}
    if report["joint_result"]:
        details["selection"] = report["joint_result"]["selection"]
        details["memory_allocation"] = report["joint_result"]["joint"]["memory_cost"].get("observed_demand_evidence", [])
        details["execution"] = report["joint_result"]["joint"]["execution"]
    html = '<!doctype html><meta charset="utf-8"><title>TileSight runtime</title><style>body{font:16px system-ui;max-width:1100px;margin:36px auto;padding:0 24px;color:#18212f}section{border-top:1px solid #bbc;padding:12px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f8;padding:16px}summary{cursor:pointer}</style>'
    html += f"<h1>TileSight {escape(report['mode'])} report</h1><p>采集状态：{escape(report['status'])}。缺失不是零；筛查线索不是确定原因；汇总观测不是Phase实测时间。</p>" + "".join(sections)
    html += "<details><summary>来源、环境与采用证据</summary><pre>" + escape(json.dumps(details, indent=2, ensure_ascii=False)) + "</pre></details>"
    (directory / "report.html").write_text(html, encoding="utf-8")
    return directory / "report.html"

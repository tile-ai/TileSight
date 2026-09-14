"""One report model feeds JSON, CSV and HTML; no model import is needed."""

import csv
from html import escape
import json
from pathlib import Path

from .associate import metric
from .contracts import digest, validate_observation, write_json


def build_report(observation, joint=None):
    validate_observation(observation)
    if joint is not None and joint.get("observed_model_inputs", {}).get("observation_digest") != digest(observation):
        raise ValueError("joint result belongs to a different observation")
    available = lambda keys: [k for k in keys if metric(observation, k) is not None]
    def issue(key, title, keys, explanation, status="evidence_available"):
        evidence = available(keys)
        return {"id": key, "question": title, "status": status if evidence else "insufficient_evidence", "scope": "kernel_launch",
                "metric_keys": evidence, "missing_metric_keys": [k for k in keys if k not in evidence], "interpretation": explanation}
    issues = [
        issue("pipeline", "Tile pipeline 瓶颈", ["tensor_utilization_pct", "fma_utilization_pct", "sfu_utilization_pct", "dram_bandwidth_pct", "stall_barrier_pct", "stall_long_scoreboard_pct"],
              "资源利用和 stall 提供 kernel 级瓶颈线索；需源 pipeline 与模型关键路径结合，不能由汇总计数定位实测 Phase。"),
        issue("traffic", "跨层级搬运异常", ["dram_read_bytes", "dram_write_bytes", "l2_read_sectors", "l2_write_sectors", "global_read_requests", "global_write_requests", "local_read_sectors", "local_write_sectors"],
              "层级/方向总量仅计一次；32B sector 与 request/byte 分列。联合分配表是同一总量的估计归属，不能再加到 kernel 总量。spill/local 未纳入联合成本。"),
        issue("cache", "缓存利用异常", ["l1tex_read_hit_sectors", "global_read_sectors", "l2_read_hit_sectors", "l2_read_sectors", "l2_hit_pct", "l2_all_sectors"],
              "命中计数与对应分母同口径时才计算比率；普通 LSU L1/TEX、TMA 与官方 L1.5 不互相替代。缺少可比预测时不声称异常成立。"),
        issue("overlap", "计算与 IO 重叠不足", [], "单 kernel 汇总计数没有 Phase 起止时间，不能证明实际重叠、失败位置或精确比例。", "insufficient_evidence"),
        issue("imbalance", "负载不均", ["sm_active_cycles_min", "sm_active_cycles_max", "sm_active_cycles_avg", "achieved_occupancy_pct", "theoretical_occupancy_pct"],
              "SM 活跃周期离散可提示负载不均或 tail；平均 achieved occupancy 不是理论 CTA 容量，也不能定位具体 CTA。"),
        issue("model_bias", "模型预测偏差", ["duration_s"], "无同源模型时未比较；NCU replay/cache/clock 条件影响 duration，时间只作对照。", "not_compared"),
    ]
    rates = []
    for hit, total, layer in (("l1tex_read_hit_sectors", "global_read_sectors", "l1tex/lsu/read"), ("l1tex_write_hit_sectors", "global_write_sectors", "l1tex/lsu/write"),
                              ("l2_read_hit_sectors", "l2_read_sectors", "l2/all/read"), ("l2_write_hit_sectors", "l2_write_sectors", "l2/all/write")):
        numerator, denominator = metric(observation, hit), metric(observation, total)
        valid = numerator is not None and denominator is not None and denominator > 0 and numerator <= denominator
        rates.append({"scope": layer, "numerator_metric": hit, "denominator_metric": total, "numerator": numerator, "denominator": denominator,
                      "rate": numerator / denominator if valid else None, "status": "derived_from_counts" if valid else "not_compared"})
    comparison = None
    if joint is not None:
        baseline = joint["baseline"]["results"]["kernel_body_latency"]["seconds"]
        measured = metric(observation, "duration_s")
        predicted = joint["joint"]["kernel_body_latency_s"]
        eligibility = joint.get("comparison_eligibility", {"eligible": False, "reasons": ["comparison environment was not established"]})
        comparison = {"baseline_s": baseline, "joint_s": predicted, "ncu_duration_s": measured,
                      "scope": "same source kernel body; NCU acquisition context shown separately", "is_calibration": False,
                      "environment": eligibility,
                      "joint_relative_error": (predicted - measured) / measured if eligibility["eligible"] and predicted is not None and measured else None}
        issues[-1].update(status="compared" if comparison["joint_relative_error"] is not None else "not_compared",
                          interpretation="同源纯模型/联合模型/NCU duration 并列；NCU 时间未参与模型输入。采集环境未证实可比时不计算误差或作偏差结论。")
    return {"schema_version": "tilesight-runtime-report/v2", "mode": "joint" if joint else "runtime", "status": observation["status"],
            "observation": observation, "questions": issues, "cache_rates": rates, "comparison": comparison, "joint_result": joint,
            "source_index": observation["request"].get("source_manifest", {}).get("source_index"),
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
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["key", "name", "category", "status", "scope", "layer", "direction", "path", "unit", "value", "raw_unit", "raw_value", "denominator", "reason"])
        writer.writeheader()
        for item in observation["metrics"].values():
            writer.writerow({k: safe(item.get(k)) for k in writer.fieldnames})
    with (directory / "questions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "question", "status", "scope", "metric_keys", "missing_metric_keys", "interpretation"])
        writer.writeheader()
        for item in report["questions"]:
            writer.writerow({k: safe(v) for k, v in item.items()})
    if report["source_index"]:
        with (directory / "tile_operations.csv").open("w", newline="", encoding="utf-8") as stream:
            rows = report["source_index"]["operations"]
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["id"])
            writer.writeheader()
            writer.writerows({k: safe(v) for k, v in row.items()} for row in rows)
    if report["joint_result"]:
        with (directory / "memory_allocations.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["owner", "status", "reason", "observed_total_bytes", "phase_id", "access_ids", "path", "weight_bytes", "weight_fraction", "occurrences", "source_per_occurrence_bytes", "adopted_kernel_bytes", "adopted_per_occurrence_bytes"])
            writer.writeheader()
            for group in report["joint_result"]["joint"]["memory_cost"].get("observed_demand_evidence", []):
                for member in group.get("members") or [{}]:
                    row = {"owner": group.get("owner"), "status": group["status"], "reason": group.get("reason"), "observed_total_bytes": group.get("observation", {}).get("bytes"), **member}
                    writer.writerow({k: safe(v) for k, v in row.items()})
    sections = []
    for question in report["questions"]:
        rows = "".join(f"<tr><td>{escape(key)}</td><td>{escape(str(observation['metrics'][key]['value']))}</td><td>{escape(observation['metrics'][key]['unit'])}</td></tr>" for key in question["metric_keys"])
        sections.append(f"<section><h2>{escape(question['question'])}</h2><p>{escape(question['status'])} · {escape(question['scope'])}</p><p>{escape(question['interpretation'])}</p><table>{rows}</table></section>")
    details = {"target": observation.get("launch"), "capture": observation["request"]["capture"], "provenance": observation["provenance"],
               "cache_rates": report["cache_rates"], "comparison": report["comparison"], "source_index": report["source_index"]}
    if report["joint_result"]:
        details["selection"] = report["joint_result"]["selection"]
        details["memory_allocation"] = report["joint_result"]["joint"]["memory_cost"].get("observed_demand_evidence", [])
        details["execution"] = report["joint_result"]["joint"]["execution"]
    html = '<!doctype html><meta charset="utf-8"><title>TileSight runtime</title><style>body{font:16px system-ui;max-width:1100px;margin:36px auto;padding:0 24px;color:#18212f}section{border-top:1px solid #bbc;padding:12px 0}td{padding:4px 16px 4px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f8;padding:16px}</style>'
    html += f"<h1>TileSight {escape(report['mode'])} report</h1><p>状态：{escape(report['status'])}。缺失不是零；汇总观测不是 Phase 实测时间。</p>" + "".join(sections)
    html += "<h2>来源、环境与采用证据</h2><pre>" + escape(json.dumps(details, indent=2, ensure_ascii=False)) + "</pre>"
    (directory / "report.html").write_text(html, encoding="utf-8")
    return directory / "report.html"

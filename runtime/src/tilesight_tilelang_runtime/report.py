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
    not_eligible = joint is not None and joint.get("status") == "not_eligible"
    association_digest = (joint.get("observation_digest") if not_eligible else joint.get("observed_model_inputs", {}).get("observation_digest")) if joint is not None else None
    if joint is not None and association_digest != digest(observation):
        raise ValueError("joint result belongs to a different observation")
    comparison = numerical_comparison(observation, joint) if joint is not None and not not_eligible else None
    # An unverified/different source cannot be used for demand comparisons either.
    diagnosis_joint = joint if comparison and comparison["numerical_eligibility"]["same_source"] else None
    questions, rates, config = diagnose(observation, diagnosis_joint, thresholds)
    if comparison:
        compared = comparison["joint_relative_difference"] is not None or comparison["baseline_relative_difference"] is not None
        def percent(value):
            return "Not compared" if value is None else f"{value:+.2%}"
        questions[-1].update(status="compared" if compared else "not_compared", metric_keys=["duration_s"] if comparison["ncu_duration_s"] is not None else [],
            interpretation=(f"Model-only difference {percent(comparison['baseline_relative_difference'])}; joint-model difference {percent(comparison['joint_relative_difference'])}. " + comparison["interpretation"]) if compared else "Numerical comparison rejected: " + "; ".join(comparison["numerical_eligibility"]["reasons"]),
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
    # A data-only projection of existing diagnoses, not another policy engine.
    write_json(directory / "analysis.json", {"schema_version": "runtime-diagnosis-view/v1",
        "mode": report['mode'], "questions": report['questions'],
        "diagnostic_configuration": report['diagnostic_configuration'], "comparison": report['comparison']})
    from .report_perfetto import build_runtime_trace, attach_runtime_evidence
    write_json(directory / "runtime.trace.json", build_runtime_trace(report))
    trace_links = ['<a href="runtime.trace.json">NCU metrics and diagnoses (no measured phase timeline)</a>']
    if report['joint_result'] and report['joint_result'].get('status') != 'not_eligible':
        from tilesight_for_tilelang.report import render_report_bundle
        from tilesight_for_tilelang.report.joint import joint_source_payload
        # The bundle reads joint.periodic/native. It never borrows baseline starts.
        payload = joint_source_payload(report['joint_result'])
        payload['report_context']['comparison'] = report['comparison']
        bundle = render_report_bundle(payload, directory / 'joint-model')
        index = json.loads((bundle / 'index.json').read_text(encoding='utf-8'))
        for item in index['traces']:
            trace_path = bundle / item['file']
            trace = json.loads(trace_path.read_text(encoding='utf-8'))
            write_json(trace_path, attach_runtime_evidence(trace, report))
            trace_links.append(f'<a href="joint-model/{escape(item["file"])}">Joint predicted pipeline and diagnoses: {escape(item["coverage"])}</a>')
        trace_links.append('<a href="joint-model/report.html">Joint-model diagnostic overview</a>')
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
    if report["joint_result"] and report["joint_result"].get("status") != "not_eligible":
        allocations = []
        for group in report["joint_result"]["joint"]["memory_cost"].get("observed_demand_evidence", []):
            for member in group.get("members") or [{}]:
                allocations.append({"owner": group.get("owner"), "status": group["status"], "reason": group.get("reason"),
                    "observed_total_bytes": group.get("observation", {}).get("bytes"), "source_total_bytes": group.get("source_total_bytes"),
                    "observation": group.get("observation"), "derivation": group.get("derivation"), "path_proof": group.get("path_proof"), **member})
        write_csv("memory_allocations.csv", ["owner", "status", "reason", "observed_total_bytes", "source_total_bytes", "phase_id", "access_ids", "path", "weight_bytes", "weight_fraction", "occurrences", "source_per_occurrence_bytes", "adopted_kernel_bytes", "adopted_per_occurrence_bytes", "observation", "derivation", "path_proof"], allocations)
    from .report_html import render_runtime_overview
    html = render_runtime_overview(report, trace_links)
    (directory / "report.html").write_text(html, encoding="utf-8")
    return directory / "report.html"

"""Optional official-importer checks; perfetto is not a product dependency.

Install the perfetto Python SDK in a temporary environment and set
TILESIGHT_PERFETTO_EVIDENCE to the replay-r1 directory for real-artifact checks.
"""
import collections
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("perfetto.trace_processor")
from perfetto.trace_processor import TraceProcessor

from tilesight_for_tilelang.report import build_perfetto_trace, render_report_perfetto
from tests.test_report_perfetto import schedule


def check_import(data, output, scenario="best"):
    trace = build_perfetto_trace(data, scenario=scenario)
    render_report_perfetto(data, output, scenario=scenario)
    phase_events = [e for e in trace["traceEvents"] if e.get("cat") == "model.phase_completion"]
    resource_events = [e for e in trace["traceEvents"] if e.get("cat") == "model.resource_service"]
    with TraceProcessor(trace=str(output)) as processor:
        errors = list(processor.query("select name,value from stats where value != 0 and severity != 'info'"))
        assert not errors, errors
        rows = list(processor.query("""
            select category,ts,dur,extract_arg(arg_set_id,'args.phase_id') as phase,
              extract_arg(arg_set_id,'args.repetition') as repetition,
              extract_arg(arg_set_id,'args.resource') as resource
            from slice where category in ('model.phase_completion','model.resource_service')
        """))
        assert len(rows) == len(phase_events) + len(resource_events)
        imported = {(r.category, r.phase, r.repetition, r.resource): r for r in rows}
        for event in phase_events + resource_events:
            args = event["args"]
            row = imported[event["cat"], args["phase_id"], args["repetition"], args.get("resource")]
            # Importer nanosecond quantization cannot preserve picosecond model costs.
            assert abs(row.ts - event["ts"] * 1000) <= 1
            assert abs(row.dur - event["dur"] * 1000) <= 1
            if "display_start_ns" in args:
                assert row.ts == args["display_start_ns"]
                assert row.dur == args["display_end_ns"] - args["display_start_ns"]
                assert abs(row.ts - args["start_s"] * 1e9) <= 0.501
                assert abs(row.dur - args["duration_s"] * 1e9) <= 1
        rows = list(processor.query("""
            select extract_arg(a.arg_set_id,'args.phase_id') as source_phase,
              extract_arg(a.arg_set_id,'args.repetition') as source_repetition,
              extract_arg(b.arg_set_id,'args.phase_id') as target_phase,
              extract_arg(b.arg_set_id,'args.repetition') as target_repetition
            from flow join slice a on a.id=flow.slice_out join slice b on b.id=flow.slice_in
        """))
        actual = collections.Counter((r.source_phase, r.source_repetition, r.target_phase, r.target_repetition) for r in rows)
        expected = collections.Counter((e["args"].get("source_node_id", e["args"].get("source_phase_id")), e["args"]["source_repetition"],
                                        e["args"].get("target_node_id", e["args"].get("target_phase_id")), e["args"]["target_repetition"])
                                       for e in trace["traceEvents"] if e["ph"] == "f")
        assert actual == expected
        if expected and not trace["tilesight"].get("schedule_source"):
            assert list(processor.query("select count(*) as n from args where key like 'args.dependencies%iteration_distance'"))[0].n > 0
        if trace["tilesight"].get("schedule_source"):
            endpoints = list(processor.query("""
                select a.ts as source_ts,b.ts as target_ts,
                  extract_arg(a.arg_set_id,'args.phase_id') as source_node,
                  extract_arg(a.arg_set_id,'args.repetition') as source_r,
                  extract_arg(a.arg_set_id,'args.endpoint') as source_endpoint,
                  extract_arg(b.arg_set_id,'args.phase_id') as target_node,
                  extract_arg(b.arg_set_id,'args.repetition') as target_r,
                  extract_arg(b.arg_set_id,'args.endpoint') as target_endpoint
                from flow join slice a on a.id=flow.slice_out join slice b on b.id=flow.slice_in
            """))
            expected_endpoints = collections.Counter((e["args"]["source_node_id"], e["args"]["source_repetition"],
                e["args"]["source_endpoint"], e["args"]["target_node_id"], e["args"]["target_repetition"], "start")
                for e in trace["traceEvents"] if e["ph"] == "f")
            assert collections.Counter((r.source_node, r.source_r, r.source_endpoint,
                r.target_node, r.target_r, r.target_endpoint) for r in endpoints) == expected_endpoints
            nodes = {(e["args"]["phase_id"], e["args"]["repetition"]): e for e in phase_events}
            for row in endpoints:
                source = nodes[row.source_node, row.source_r]
                source_s = source["args"]["start_s"] + (source["args"]["duration_s"] if row.source_endpoint == "done" else 0)
                assert abs(row.source_ts - source_s * 1e9) <= 1
                assert abs(row.target_ts - nodes[row.target_node, row.target_r]["args"]["start_s"] * 1e9) <= 1


@pytest.mark.parametrize("scenario", ["best", "worst"])
def test_source_schedule_importer_endpoint_semantics(tmp_path, scenario):
    from tests.test_report_source_schedule import source_schedule
    check_import(source_schedule(), tmp_path / "source.json", scenario)


def test_source_importer_long_fraction_and_half_nanosecond_collision(tmp_path):
    from tests.test_report_source_schedule import source_schedule
    from tilesight_for_tilelang.contracts import content_digest
    data = source_schedule()
    pipeline = data["tilesight_periodic"]["source_pipeline"]
    record = pipeline["report_schedule"]
    # Real GQA regression: a 0.37948925274577185 ns duration previously
    # imported as 5 ns from its long fractional microsecond JSON spelling.
    latency = 0.00037948925274577185 / 1e6
    record["nodes"][0]["latency_s"] = latency
    record["nodes"][0]["resources"][0]["service_time_s"] = latency
    record["dependencies"][1]["min_delay_s"] = latency
    witness = pipeline["best_periodic_witness"]
    witness["phase_starts"].update(n0=0.5e-9, n1=2e-6 + 0.5001e-9, n2=0.5e-9 + latency)
    record["scenarios"]["best"]["witness_digest"] = content_digest(witness)
    trace = build_perfetto_trace(data)
    for e in trace["traceEvents"]:
        if e.get("cat") == "model.phase_completion" and e["args"]["node_id"] == "n0":
            assert e["args"]["duration_s"] == latency
            assert e["dur"] <= 0.001
    check_import(data, tmp_path / "long-fraction.json")


@pytest.mark.parametrize("scenario", ["best", "worst"])
def test_real_source_pipeline_artifact_import(tmp_path, scenario):
    evidence = os.environ.get("TILESIGHT_PERFETTO_SOURCE_PROFILE")
    if not evidence:
        pytest.skip("set TILESIGHT_PERFETTO_SOURCE_PROFILE for a real new source profile")
    data = json.loads(Path(evidence).read_text(encoding="utf-8"))
    check_import(data, tmp_path / f"source-{scenario}.json", scenario)


@pytest.mark.parametrize("scenario", ["best", "worst"])
def test_importer_binds_zero_duration_and_overlapping_phase_flows(tmp_path, scenario):
    check_import(schedule(), tmp_path / "trace.json", scenario)


def test_importer_binds_repetitions_that_collapse_to_same_nanosecond(tmp_path):
    data = schedule()
    loop = data["tilesight_periodic"]["loops"][0]
    loop.update(best_ii_s=1e-12, best_phase_starts_s=[["p", 0], ["q", 0]])
    loop["phases"][0].update(latency_s=0, resources=[])
    check_import(data, tmp_path / "tiny.json")


@pytest.mark.parametrize("name,scenario", [("gemm", "best"), ("gemm", "worst"), ("gqa", "best"), ("sum", "best"), ("gelu", "best")])
def test_real_source_artifact_import(tmp_path, name, scenario):
    evidence = os.environ.get("TILESIGHT_PERFETTO_EVIDENCE")
    if not evidence:
        pytest.skip("set TILESIGHT_PERFETTO_EVIDENCE for external source artifacts")
    data = json.loads((Path(evidence) / f"{name}.profile.json").read_text(encoding="utf-8"))
    check_import(data, tmp_path / f"{name}-{scenario}.json", scenario)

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
        rows = list(processor.query("""
            select extract_arg(a.arg_set_id,'args.phase_id') as source_phase,
              extract_arg(a.arg_set_id,'args.repetition') as source_repetition,
              extract_arg(b.arg_set_id,'args.phase_id') as target_phase,
              extract_arg(b.arg_set_id,'args.repetition') as target_repetition
            from flow join slice a on a.id=flow.slice_out join slice b on b.id=flow.slice_in
        """))
        actual = collections.Counter((r.source_phase, r.source_repetition, r.target_phase, r.target_repetition) for r in rows)
        expected = collections.Counter((e["args"]["source_phase_id"], e["args"]["source_repetition"],
                                        e["args"]["target_phase_id"], e["args"]["target_repetition"])
                                       for e in trace["traceEvents"] if e["ph"] == "f")
        assert actual == expected
        if expected:
            assert list(processor.query("select count(*) as n from args where key like 'args.dependencies%iteration_distance'"))[0].n > 0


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

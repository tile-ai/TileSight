"""Per-op totals (``program/op_report.py``) and their use in the swimlane page and the Perfetto trace."""

import collections
import json
import re

import pytest

from tilesight.arch.h200_sxm import H200_SXM
from tilesight.core.periodic_schedule import SHARED_RESOURCES
from tilesight import program as sight
from tilesight import examples as ex
from tilesight.program import swimlane

ARCH = H200_SXM().set_to_microbench()
OPTIONS = sight.Options(cache="fast", ii_mode="periodic_best")


@pytest.fixture(scope="module")
def fa3():
    program = ex.fa3_program(batch=1, heads=4, seq_len=1024, head_dim=128, causal=True)
    return program, sight.analyze(program, ARCH, options=OPTIONS)


def test_totals_follow_the_cost_groups(fa3):
    _program, result = fa3
    launch = result.launches["main"]
    op = result.ops["main/kv/load_K"]
    row = sight.op_metrics(result, "main/kv/load_K")
    assert row["ops"] == ["main/kv/load_K"] and row["count"] == op.count and row["launch"] == "main"
    assert row["slot_time_s"] == pytest.approx(launch.kernel_body_s * launch.slots)
    assert row["unit_time_s"] == pytest.approx(sum(group.count * group.per_unit_s for group in launch.groups))
    assert row["in_flight_s"] == pytest.approx(sum(g.count * g.completion_latency_s for g in op.cost_groups))
    assert row["in_flight_share"] == pytest.approx(row["in_flight_s"] / row["unit_time_s"])
    for resource, seconds in row["service_s"].items():
        assert seconds == pytest.approx(sum(g.count * dict(g.service_s).get(resource, 0.0) for g in op.cost_groups))
        assert row["utilization"][resource] == pytest.approx(seconds / row["slot_time_s"])
    assert {(item["level"], item["direction"]): (item["bytes"], item["share"]) for item in row["traffic"]} == {
        (level, direction): (amount, share) for level, direction, amount, share in op.breakdown("launch") if amount}
    assert json.loads(json.dumps(row)) == row


def test_ops_partition_every_resource(fa3):
    _program, result = fa3
    rows = sight.op_table(result)
    assert [row["ops"][0] for row in rows] == list(result.ops)
    resources = {name for row in rows for name in row["service_s"]}
    assert {"tensor", "l2", "ddr", "issue"} <= resources
    for resource in resources:
        mine = [row for row in rows if resource in row["service_s"]]
        assert sum(row["service_share"][resource] for row in mine) == pytest.approx(1.0)
        total = sum(row["utilization"][resource] for row in mine)
        assert 0.0 < total <= 1.0 + 1e-9                       # no resource is used beyond the launch's slot time
        assert all(row["launch_utilization"][resource] == pytest.approx(total) for row in mine)
    assert sum(row["flops_share"] for row in rows) == pytest.approx(1.0)
    assert "load_K" in sight.format_op_table(rows)


def test_selectors(fa3):
    _program, result = fa3
    assert sight.select_ops(result, "load_K") == ("main/kv/load_K",) == sight.select_ops(result, "main/kv/load_K")
    assert sight.select_ops(result, "load_*") == ("main/kv/load_Q", "main/kv/load_K", "main/kv/load_V")
    assert sight.select_ops(result, ["gemm_PV", "gemm_QK"]) == ("main/kv/gemm_QK", "main/kv/gemm_PV")   # program order
    both = sight.op_metrics(result, "gemm_*")
    parts = [sight.op_metrics(result, name) for name in ("gemm_QK", "gemm_PV")]
    assert both["count"] == sum(part["count"] for part in parts)
    assert both["utilization"]["tensor"] == pytest.approx(sum(part["utilization"]["tensor"] for part in parts))
    assert both["service_share"]["tensor"] == pytest.approx(1.0)
    with pytest.raises(KeyError, match="no op matches 'load_X'"):
        sight.select_ops(result, "load_X")
    ws = sight.analyze(ex.fa3_ws_program(batch=1, heads=2, seq_len=768, head_dim=64), ARCH, options=OPTIONS)
    family = sight.select_ops(ws, "gemm_QK")                      # a family: the op id without its warpgroup index
    assert len(family) > 1 and all(re.fullmatch(r"main/kv/gemm_QK\d", path) for path in family)
    split = sight.analyze(ex.gemm_splitk_program(m=512, n=512, k=2048, splits=4, dtype="bf16"), ARCH, options=OPTIONS)
    with pytest.raises(ValueError, match="spans the launches"):
        sight.op_metrics(split, "*")
    launch = next(iter(split.launches))
    assert sight.op_metrics(split, "*", launch=launch)["launch"] == launch


def test_swimlane_rows_and_highlight(fa3):
    program, result = fa3
    data = swimlane.swimlane_data(program, ARCH, options=OPTIONS, highlight=["load_K", "gemm_QK", "store_O"])
    schedule = data["schedules"][0]
    assert schedule["highlight"] == ["load_K", "gemm_QK", "store_O"]
    assert any("store_O" in note and "not in the steady state" in note for note in schedule["notes"])
    assert schedule["highlight_total"] == sight.op_metrics(result, ["load_K", "gemm_QK", "store_O"])
    rows = {row["name"]: row for row in schedule["op_metrics"]}
    assert list(rows) == [path.rsplit("/", 1)[-1] for path in result.ops]
    assert rows["store_O"]["per_iteration"] is None and rows["load_Q"]["per_iteration"] is None
    ii = schedule["ii_s"]
    for phase in schedule["phases"]:
        once = rows[phase["name"]]["per_iteration"]
        assert once["in_flight_s"] == phase["latency_s"] and once["in_flight_share"] == pytest.approx(phase["latency_s"] / ii)
        drawn = {use["resource"]: use["service_s"] for use in phase["uses"]}
        assert {name: value for name, value in once["service_s"].items() if name not in SHARED_RESOURCES} == \
            pytest.approx(drawn)                               # the table and the lanes show the same reservations
        assert rows[phase["name"]]["launch"] == sight.op_metrics(result, rows[phase["name"]]["path"])
    assert json.loads(json.dumps(schedule)) == schedule

    page = swimlane.render_html(data)
    section = re.search(r'<section class="case"[^>]*>', page).group(0)
    assert 'data-pins="load_K\x1fgemm_QK\x1fstore_O"' in section
    assert '<svg class="lanes focus"' in page and "Highlighted: <code>load_K</code>" in page
    lit = set(re.findall(r'<rect class="bar f\d(?: crit)? hl" data-ph="([^"]+)"', page))
    assert lit == {"load_K", "gemm_QK"}                         # store_O is not drawn in this loop
    assert set(re.findall(r'<tr data-ph="([^"]+)" class="pin">', page)) == {"load_K", "gemm_QK"}
    assert "Ops of launch <code>main</code>" in page and "outside the loop" in page

    plain = swimlane.render_html(swimlane.swimlane_data(program, ARCH, options=OPTIONS))
    assert '<svg class="lanes"' in plain and ' hl"' not in plain and 'class="focusbox"' not in plain
    assert 'data-pins=""' in plain and "Ops of launch" in plain
    with pytest.raises(KeyError, match="no op matches"):
        swimlane.swimlane_data(program, ARCH, options=OPTIONS, highlight="nope")


def _threads(trace):
    spans = collections.defaultdict(list)
    for event in trace["traceEvents"]:
        if event["ph"] == "X":
            spans[(event["pid"], event["tid"])].append((event["ts"], event["ts"] + event["dur"], event["cat"]))
    return spans


def test_perfetto_slices_carry_totals_and_never_overlap(fa3):
    _program, result = fa3
    trace = sight.perfetto_trace(result, highlight="load_K")
    events = trace["traceEvents"]
    for event in events:                                       # whole nanoseconds: what Perfetto stores
        for key in ("ts", "dur"):
            if key in event:
                assert abs(event[key] * 1000.0 - round(event[key] * 1000.0)) < 1e-6
    for (pid, _tid), spans in _threads(trace).items():
        spans.sort()
        if pid == 1:
            continue                                           # spatial process: checked with the unit segments
        for (_s0, end, _c0), (start, _e1, _c1) in zip(spans, spans[1:]):
            assert end <= start + 1e-9                          # one lane holds no overlapping slices
    names = collections.defaultdict(set)
    for event in events:
        if event["name"] == "thread_name":
            names[event["pid"]].add(event["args"]["name"])
    assert any("res:issue · lane 1" in labels for labels in names.values())   # the shared port has no reservation
    lanes = {label.split(" · lane ")[0] for labels in names.values() for label in labels if " · lane " in label}
    # never an exclusive resource: its reservations are disjoint, so they stay on one thread
    assert all(label.startswith(("actor:", "★")) or label[len("res:"):] in SHARED_RESOURCES for label in lanes)
    row = sight.op_metrics(result, "load_K")
    service = next(e for e in events if e.get("cat") == "service" and e["name"] == "load_K"
                   and names and e["args"].get("op_service_s") == row["service_s"]["l2"])
    assert service["args"]["op"] == "main/kv/load_K" and service["args"]["op_executions"] == row["count"]
    assert service["args"]["op_utilization"] == row["utilization"]["l2"]
    completion = next(e for e in events if e.get("cat") == "completion" and e["name"] == "load_K")
    assert completion["args"]["op_in_flight_share"] == row["in_flight_share"]
    focus = [e for e in events if e.get("cat") == "highlight"]
    assert focus and {e["name"] for e in focus} == {"load_K"} and focus[0]["args"]["op_utilization"] == row["utilization"]
    first = {(e["pid"], e["tid"]) for e in events if e["name"] == "thread_sort_index"}
    assert {(e["pid"], e["tid"]) for e in focus} == first
    assert all("★ load_K" in names[pid] for pid, _tid in first)
    summary = next(e for e in events if e["ph"] == "i" and e["name"] == "highlight load_K")
    assert summary["args"] == row
    assert not [e for e in sight.perfetto_trace(result)["traceEvents"] if e.get("cat") == "highlight"]


def test_perfetto_keeps_the_work_unit_processes_with_a_unit_pipeline(fa3):
    program, _result = fa3
    result = sight.analyze(program, ARCH, options=sight.Options(cache="fast", ii_mode="periodic_best",
                                                          unit_overlap="producer_prefetch"))
    trace = sight.perfetto_trace(result)
    events = trace["traceEvents"]
    processes = [e["args"]["name"] for e in events if e["name"] == "process_name"]
    assert processes[0] == "main spatial" and len(processes) == 1 + len(result.regions["main"].groups)
    assert {e["cat"] for e in events if e["ph"] == "X"} == {"spatial", "unit_segment", "service", "completion"}
    by_thread = collections.defaultdict(list)
    for event in events:
        if event["ph"] == "X" and event["pid"] == 1:
            by_thread[event["tid"]].append(event)
    for spans in by_thread.values():                           # every segment lies inside its unit, to the nanosecond
        units = [(e["ts"], e["ts"] + e["dur"]) for e in spans if e["cat"] == "spatial"]
        for segment in (e for e in spans if e["cat"] == "unit_segment"):
            begin, end = segment["ts"], segment["ts"] + segment["dur"]
            assert any(start - 1e-9 <= begin and end <= stop + 1e-9 for start, stop in units)
        units.sort()
        assert all(stop <= start + 1e-9 for (_a, stop), (start, _b) in zip(units, units[1:]))


def test_swimlane_cli_highlight_and_clean_errors(tmp_path, capsys):
    out = tmp_path / "fa3.html"
    common = ["--example", "fa3_program", "--arch", "h200", "--kw", "heads=2", "--kw", "seq_len=512", "-o", str(out)]
    assert swimlane.main(common + ["--highlight", "load_K", "--highlight", "gemm_QK"]) == 0
    printed = capsys.readouterr().out
    assert str(out) in printed and "load_K+gemm_QK" in printed            # the totals of the pinned ops and their sum
    assert 'data-pins="load_K\x1fgemm_QK"' in out.read_text(encoding="utf-8")
    for arguments, message in ((common + ["--highlight", "nope"], "no op matches 'nope'"),
                               (["--example", "elementwise_add_program", "-o", str(out)], "no constructive periodic witness")):
        with pytest.raises(SystemExit) as stop:                             # a usage error, not a traceback
            swimlane.main(arguments)
        assert stop.value.code == 2 and message in capsys.readouterr().err

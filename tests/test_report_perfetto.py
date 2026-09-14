"""Model evidence transformations, not scheduler or hardware tests."""
import copy
import json

import pytest

from tilesight_for_tilelang.report import (
    build_perfetto_trace, build_report_view_model, render_report_perfetto, ReportRenderError,
)
from tests.test_source_report_rendering import payload


def schedule():
    data = payload()
    loop = data["tilesight_periodic"]["loops"][0]
    loop.update(iterations=8, status="complete", search_complete=False,
                best_ii_s=2e-6, worst_ii_s=3e-6,
                best_phase_starts_s=[["p", 0], ["q", 3e-6]],
                worst_phase_starts_s=[["p", 1e-6], ["q", 4e-6]])
    loop["phases"] = [
        {"phase_id": "p", "latency_s": 3e-6, "completion_semantics": "test completion",
         "resources": [{"resource": "tensor", "service_time_s": 1e-6, "offset_s": 0.5e-6, "owner": "operation"}]},
        {"phase_id": "q", "latency_s": 0, "resources": []},
    ]
    loop["dependencies"] = [
        {"source_phase_id": "p", "target_phase_id": "q", "iteration_distance": 0,
         "evidence_ids": ["dep:0"], "kinds": ["read_after_write"]},
        {"source_phase_id": "q", "target_phase_id": "p", "iteration_distance": 2,
         "evidence_ids": ["carry:0"], "kinds": ["loop_carried"]},
    ]
    return data


def slices(trace, category="model.phase_completion"):
    return [e for e in trace["traceEvents"] if e.get("cat") == category and e["ph"] == "X"]


def test_exact_evidence_scenario_and_cross_iteration_flows():
    data = schedule()
    original = copy.deepcopy(data)
    for scenario, base, ii in (("best", 0, 2e-6), ("worst", 1e-6, 3e-6)):
        trace = build_perfetto_trace(data, scenario=scenario, iterations=4)
        p = [e for e in slices(trace) if e["args"]["phase_id"] == "p"]
        assert [e["ts"] for e in p] == [(base + k * ii) * 1e6 for k in range(4)]
        assert all(e["dur"] == 3 for e in p)
        resources = slices(trace, "model.resource_service")
        assert [e["ts"] for e in resources] == [(base + k * ii + 0.5e-6) * 1e6 for k in range(4)]
        assert all(e["dur"] == 1 for e in resources)
        flows = [e for e in trace["traceEvents"] if e["ph"] == "f"]
        assert len(flows) == 6
        assert {(e["args"]["source_repetition"], e["args"]["target_repetition"])
                for e in flows if e["args"]["iteration_distance"] == 2} == {(0, 2), (1, 3)}
        assert all(e["bp"] == "e" for e in flows)
        assert p[0]["args"]["dependencies"][0]["evidence_ids"] == ["dep:0"]
        assert trace["tilesight"]["omitted_boundary_flows"] == 2
        assert trace["tilesight"]["search_status"] == "search_incomplete"
    assert data == original


def test_overlapping_and_subnanosecond_repetitions_get_distinct_tracks():
    trace = build_perfetto_trace(schedule(), iterations=4)
    for tid in {e["tid"] for e in slices(trace)}:
        events = sorted([e for e in slices(trace) if e["tid"] == tid], key=lambda e: e["ts"])
        assert all(a["ts"] + a["dur"] <= b["ts"] for a, b in zip(events, events[1:]))
    data = schedule()
    loop = data["tilesight_periodic"]["loops"][0]
    loop.update(best_ii_s=1e-12, best_phase_starts_s=[["p", 0], ["q", 0]])
    loop["phases"][0]["latency_s"] = 0
    trace = build_perfetto_trace(data)
    assert len({e["tid"] for e in slices(trace)}) == 8
    assert all(e["dur"] == 0 for e in slices(trace))


def test_missing_scenario_and_finite_only_data_never_get_inferred_starts():
    data = schedule()
    loop = data["tilesight_periodic"]["loops"][0]
    del loop["worst_phase_starts_s"]
    trace = build_perfetto_trace(data, scenario="worst")
    assert not slices(trace)
    assert trace["tilesight"]["omitted_missing_phase_flows"] == 6
    loop["best_phase_starts_s"] = [["p", 0]]
    trace = build_perfetto_trace(data)
    assert len(slices(trace)) == 4
    assert trace["tilesight"]["omitted_phases"] == [{"phase_id": "q", "reason": "missing_scenario_start"}]
    data["tilesight_periodic"] = {}
    assert not slices(build_perfetto_trace(data))
    failed = {"schema_version": data["schema_version"], "status": "failed", "error": {"message": "no model"}}
    assert build_perfetto_trace(failed)["tilesight"]["error"] == failed["error"]


@pytest.mark.parametrize("value", [True, -1, float("nan"), float("inf"), 1e20])
def test_worst_start_values_are_validated(value):
    data = schedule()
    data["tilesight_periodic"]["loops"][0]["worst_phase_starts_s"][0][1] = value
    with pytest.raises(ValueError):
        build_perfetto_trace(data, scenario="worst")


def test_selection_structural_errors_and_window_bounds():
    data = schedule()
    for value in (0, 33, True, 1.5):
        with pytest.raises(ValueError):
            build_perfetto_trace(data, iterations=value)
    assert build_perfetto_trace(data, iterations=32)["tilesight"]["expanded_repetitions"] == 8
    other = copy.deepcopy(data["tilesight_periodic"]["loops"][0])
    other["annotation_id"] = "other"
    data["tilesight_periodic"]["loops"].append(other)
    with pytest.raises(ValueError):
        build_perfetto_trace(data)
    assert build_perfetto_trace(data, loop_id="other")["tilesight"]["loop_id"] == "other"
    other["dependencies"][0]["iteration_distance"] = -1
    with pytest.raises(ValueError):
        build_perfetto_trace(data, loop_id="other")
    other["dependencies"][0]["iteration_distance"] = 0
    other["best_phase_starts_s"].append(["p", 0])
    with pytest.raises(ValueError):
        build_perfetto_trace(data, loop_id="other")
    with pytest.raises(ValueError):
        build_perfetto_trace({"schema_version": "runtime/v1"})


def test_stable_publication_and_existing_target_protection(tmp_path):
    assert build_perfetto_trace(schedule())["tilesight"]["source_digest"] == build_report_view_model(schedule()).report_digest
    first = render_report_perfetto(schedule(), tmp_path / "first.json")
    second = render_report_perfetto(schedule(), tmp_path / "second.json")
    assert first.read_bytes() == second.read_bytes()
    assert json.loads(first.read_text(encoding="utf-8")) == build_perfetto_trace(schedule())
    with pytest.raises(ReportRenderError):
        render_report_perfetto(schedule(), first)
    render_report_perfetto(schedule(), first, overwrite=True)
    assert first.read_bytes() == second.read_bytes()

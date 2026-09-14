"""Identity, endpoint and missing-evidence contracts for source schedule reports."""
import copy
import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.report import build_perfetto_trace
from tests.test_report_perfetto import schedule, slices


@dataclass
class Resource:
    resource: str
    service_time: float
    offset: float = 0


@dataclass
class Phase:
    name: str
    latency: float
    resources: tuple = ()


@dataclass
class Template:
    phases: tuple
    dependencies: tuple


@dataclass
class Edge:
    source: str
    target: str
    iteration_distance: int
    min_delay: float | None


def source_schedule():
    from tilesight_for_tilelang.model.backends.tilesight.source_pipeline_costs import OfficialPipelineSchedule

    data = schedule()
    template = Template((Phase("n0", 1e-6, (Resource("tensor", 0.5e-6),)),
                         Phase("n1", 0), Phase("n2", 0)),
                        (Edge("n0", "n1", 0, 0), Edge("n0", "n2", 0, None),
                         Edge("n2", "n0", 1, 0), Edge("n0", "n1", -1, 0)))
    # n0/n1 share source identity; n1 is a zero-latency workload owner.
    nodes = tuple(SimpleNamespace(id=f"n{i}", source_phase_id="same" if i < 2 else "sync",
        representative_instance_id=f"instance{i}", actor_id="actor", kind="work" if i < 2 else "sync",
        position=i, workload_owner=i < 2) for i in range(3))
    edges = tuple(SimpleNamespace(source_id=e.source, target_id=e.target,
        iteration_distance=e.iteration_distance, source_endpoint="done" if e.min_delay is None else "start",
        reason="test", evidence_ids=(f"proof{i}",)) for i, e in enumerate(template.dependencies))
    best = {"ii": 2e-6, "phase_starts": {"n0": 0, "n1": 2e-6, "n2": 1e-6},
            "resource_orders": {"tensor": ["n0"]}}
    worst = {"ii": 3e-6, "phase_starts": {"n0": 0, "n1": 3e-6, "n2": 1e-6},
             "resource_orders": {"tensor": ["n0"]}}
    def witness(value):
        return SimpleNamespace(ii=value["ii"], to_dict=lambda: copy.deepcopy(value))
    costs = SimpleNamespace(data_proof=SimpleNamespace(projection_digest="projection"),
        periodic=SimpleNamespace(nodes=nodes, edges=edges, coordinates=(), verified_windows=(2, 3, 4, 5),
            logical_iterations_per_period=2, boundary_instance_ids=("boundary",)),
        _template_dag=template,
        operation_cost=SimpleNamespace(upstream_revision="revision", architecture="H200", digest=lambda: "op"),
        memory_cost=SimpleNamespace(digest=lambda: "mem"))
    producer = OfficialPipelineSchedule(costs, 2e-6, 3e-6, False, (), (), (), {},
        SimpleNamespace(best=witness(best), worst=witness(worst)))
    original = content_digest(template)
    record = producer.report_schedule_payload()
    assert content_digest(template) == original
    assert record["nodes"][2]["timing_source_path"] is None
    assert record["nodes"][2]["timing_source"] == "official_template_zero_work_endpoint"
    pipeline = {"report_schedule": record, "best_periodic_witness": best, "worst_periodic_witness": worst,
        "best_combined_ii_s": 2e-6, "worst_combined_ii_s": 3e-6, "logical_iterations_per_period": 2,
        "costs": {"periodic_projection": {"projection_digest": "projection", "verified_windows": [2, 3, 4, 5]}}}
    data["tilesight_periodic"] = {"upstream_revision": "revision", "architecture": "H200",
        "operation_cost_digest": "op", "memory_cost_digest": "mem", "loops": [], "source_pipeline": pipeline}
    for key in ("periodic_best_order", "periodic_worst_order"):
        data["tilesight_native_latency"][key] = {"ii_mode": "periodic_best"}
    data["results"]["kernel_body_latency"]["seconds"] = None
    return json.loads(json.dumps(data, allow_nan=False))


def test_source_nodes_combined_periods_ownership_and_endpoints():
    data = source_schedule()
    before = copy.deepcopy(data)
    trace = build_perfetto_trace(data)
    info = trace["tilesight"]
    assert info["phase_slices"] == 12
    assert info["workload_slices"] == 8  # Includes all four n1 zero-latency owners.
    assert info["zero_work_markers"] == 4
    assert info["resource_slices"] == 4
    assert info["flows"] == 14
    assert info["omitted_before_window_flows"] == info["omitted_after_window_flows"] == 1
    assert info["verified_window_ids"] == [2, 3, 4, 5]
    assert info["matches_selected_native_candidate"] is True
    assert build_perfetto_trace(data, scenario="worst")["tilesight"]["matches_selected_native_candidate"] is False
    assert [e["ts"] for e in slices(trace) if e["args"]["phase_id"] == "n0"] == [0, 2, 4, 6]
    flows = [e for e in trace["traceEvents"] if e["ph"] == "s"]
    assert [e["ts"] for e in flows if e["args"]["source_endpoint"] == "done"] == [1, 3, 5, 7]
    assert all(e["args"]["min_delay_s"] == 1e-6 for e in flows if e["args"]["source_endpoint"] == "done")
    assert data == before
    assert build_perfetto_trace(json.loads(json.dumps(data))) == trace


def test_source_selection_missing_starts_and_finite_coverage():
    data = source_schedule()
    pipeline = data["tilesight_periodic"]["source_pipeline"]
    data["tilesight_periodic"]["loops"] = schedule()["tilesight_periodic"]["loops"]
    with pytest.raises(ValueError, match="ambiguous"):
        build_perfetto_trace(data)
    schedule_id = pipeline["report_schedule"]["schedule_id"]
    assert build_perfetto_trace(data, schedule_id=schedule_id)["tilesight"]["phase_slices"] == 12
    loop_id = data["tilesight_periodic"]["loops"][0]["annotation_id"]
    assert build_perfetto_trace(data, loop_id=loop_id)["tilesight"]["phase_slices"] == 8
    with pytest.raises(ValueError):
        build_perfetto_trace(data, schedule_id=schedule_id, loop_id=loop_id)
    with pytest.raises(ValueError):
        build_perfetto_trace(data, schedule_id="missing")
    data["tilesight_periodic"]["loops"] = []
    del pipeline["best_periodic_witness"]["phase_starts"]["n1"]
    pipeline["report_schedule"]["scenarios"]["best"]["witness_digest"] = content_digest(pipeline["best_periodic_witness"])
    trace = build_perfetto_trace(data)
    assert trace["tilesight"]["coverage"] == "partial_periodic_window"
    assert trace["tilesight"]["phase_slices"] == 8
    assert trace["tilesight"]["omitted_missing_phase_flows"] == 7
    pipeline["report_schedule"] = {"schema_version": "source-pipeline-report-schedule/v1",
        "schedule_id": "finite", "kind": "finite_source_order_candidate", "status": "unavailable",
        "unavailable_reason": "official_finite_result_has_no_phase_starts"}
    info = build_perfetto_trace(data)["tilesight"]
    assert info["coverage"] == "metadata_only" and info["phase_slices"] == 0
    assert info["coverage_reason"] == "official_finite_result_has_no_phase_starts"
    del pipeline["report_schedule"]
    assert build_perfetto_trace(data)["tilesight"]["coverage_reason"] == "missing_structured_schedule_export"


@pytest.mark.parametrize("field,value", [("latency_s", -1), ("latency_s", True),
    ("latency_s", float("nan")), ("latency_s", float("inf")), ("latency_s", 1e20),
    ("workload_owner", 1), ("node_id", "n1")])
def test_invalid_source_node_facts(field, value):
    data = source_schedule()
    data["tilesight_periodic"]["source_pipeline"]["report_schedule"]["nodes"][0][field] = value
    with pytest.raises(ValueError):
        build_perfetto_trace(data)


@pytest.mark.parametrize("field,value", [("source_node_id", "unknown"), ("source_endpoint", "unknown"),
    ("iteration_distance", True), ("iteration_distance", 0.5), ("min_delay_s", 3e-6)])
def test_invalid_source_dependency_facts(field, value):
    data = source_schedule()
    data["tilesight_periodic"]["source_pipeline"]["report_schedule"]["dependencies"][0][field] = value
    with pytest.raises(ValueError):
        build_perfetto_trace(data)


def test_source_identity_and_native_candidate_swap():
    data = source_schedule()
    data["tilesight_native_latency"]["periodic_best_order"]["ii_mode"] = "periodic_worst"
    assert build_perfetto_trace(data)["tilesight"]["matches_selected_native_candidate"] is False
    assert build_perfetto_trace(data, scenario="worst")["tilesight"]["matches_selected_native_candidate"] is True
    pipeline = data["tilesight_periodic"]["source_pipeline"]
    data["tilesight_native_latency"]["source_pipeline"] = {"periodic_schedule_digest": content_digest(pipeline)}
    build_perfetto_trace(data)
    pipeline["best_periodic_witness"]["phase_starts"]["n0"] = 1e-6
    with pytest.raises(ValueError, match="digest"):
        build_perfetto_trace(data)


def test_source_window_gap_and_unknown_coverage():
    data = source_schedule()
    pipeline = data["tilesight_periodic"]["source_pipeline"]
    pipeline["costs"]["periodic_projection"]["verified_windows"] = [2, 3, 5, 6]
    pipeline["report_schedule"]["period"]["verified_window_ids"] = [2, 3, 5, 6]
    assert build_perfetto_trace(data)["tilesight"]["expanded_repetitions"] == 2
    pipeline["report_schedule"]["period"]["unit"] = "logical_iteration"
    with pytest.raises(ValueError, match="units"):
        build_perfetto_trace(data)


@pytest.mark.parametrize("value", [True, -1, float("inf"), 1e20])
def test_worst_source_witness_start_validation(value):
    data = source_schedule()
    pipeline = data["tilesight_periodic"]["source_pipeline"]
    pipeline["worst_periodic_witness"]["phase_starts"]["n0"] = value
    if value != float("inf"):
        pipeline["report_schedule"]["scenarios"]["worst"]["witness_digest"] = content_digest(pipeline["worst_periodic_witness"])
    with pytest.raises(ValueError):
        build_perfetto_trace(data, scenario="worst")


def test_source_schema_cost_mismatch_and_missing_latency():
    data = source_schedule()
    data["tilesight_native_latency"]["memory_cost_digest"] = "other-memory"
    with pytest.raises(ValueError, match="cost identity"):
        build_perfetto_trace(data)
    del data["tilesight_native_latency"]["memory_cost_digest"]
    record = data["tilesight_periodic"]["source_pipeline"]["report_schedule"]
    record["nodes"][0]["latency_s"] = None
    assert build_perfetto_trace(data)["tilesight"]["coverage"] == "partial_periodic_window"
    record["schema_version"] = "unknown/v1"
    with pytest.raises(ValueError, match="schema"):
        build_perfetto_trace(data)
    record["schema_version"] = "source-pipeline-report-schedule/v1"
    record["nodes"] = None
    with pytest.raises(ValueError, match="malformed"):
        build_perfetto_trace(data)


def test_source_report_runs_without_importing_model_or_gpu_packages(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    source = tmp_path / "source.json"
    source.write_text(json.dumps(source_schedule()), encoding="utf-8")
    code = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tilesight_for_tilelang.report import render_report_perfetto
render_report_perfetto(json.loads(Path(sys.argv[2]).read_text()), sys.argv[3])
assert not any(name == 'tilesight' or name.startswith(('tilesight.', 'tilelang', 'tvm', 'torch',
    'tilesight_for_tilelang.model.')) for name in sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-c", code, str(Path(__file__).resolve().parents[1] / "src"),
                    str(source), str(tmp_path / "trace.json")], check=True, capture_output=True, text=True)

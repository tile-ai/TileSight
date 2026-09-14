"""NCU unit/scope/accounting invariants and pure-model compatibility."""

import csv
from dataclasses import dataclass, replace
import io
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tilesight_tilelang_runtime.contracts import REQUEST_SCHEMA, digest
from tilesight_tilelang_runtime.importer import import_csv, normalize, parse_csv
from tilesight_tilelang_runtime.report import build_report, export_report
from tilesight_for_tilelang.contracts.model_observation import ObservedExecution, ObservedModelInputs, ObservedTraffic


def request():
    return {"schema_version": REQUEST_SCHEMA, "target": {"symbol": "main_kernel", "name_base": "function", "launch_skip": 0},
            "device": {"uuid": "GPU-test"}, "capture": {"cache_control": "none", "clock_control": "none", "replay_mode": "application", "warmup": 5, "profile_from_start": "off"}, "command": ["python", "case.py"]}


def raw_csv(rows):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["ID", "Process ID", "Kernel Name", "Context", "Stream", "Device", "Metric Name", "Metric Unit", "Metric Value"])
    for id_, name, unit, value in rows:
        writer.writerow([id_, "123", "main_kernel", "1", "7", "0", name, unit, value])
    return stream.getvalue()


@pytest.mark.parametrize("value,unit,expected,result", [("33.792", "Kbyte", "byte", 33792), ("37.728", "usecond", "second", 37.728e-6), ("1,000", "sector", "sector", 1000), ("0", "byte", "byte", 0), ("83648", "ns", "second", 83648e-9), ("1500000000", "hz", "hertz", 1500000000), ("262144", "", "request", 262144), ("0", "branches", "count", 0)])
def test_unit_normalization(value, unit, expected, result):
    actual, status, _ = normalize(value, unit, expected)
    assert status == "supported"
    assert actual == pytest.approx(result)


@pytest.mark.parametrize("value,unit,expected", [("N/A", "byte", "byte"), ("nan", "byte", "byte"), ("-1", "byte", "byte"), ("10", "sector", "byte")])
def test_missing_invalid_and_incompatible_units_never_become_zero(value, unit, expected):
    result, status, _ = normalize(value, unit, expected)
    assert result is None and status != "supported"


def test_multiple_launches_and_conflicting_values_rejected():
    with pytest.raises(ValueError, match="one kernel launch"):
        parse_csv(raw_csv([(0, "dram__bytes_read.sum", "byte", 1), (1, "dram__bytes_read.sum", "byte", 2)]))
    with pytest.raises(ValueError, match="conflicting"):
        parse_csv(raw_csv([(0, "dram__bytes_read.sum", "byte", 1), (0, "dram__bytes_read.sum", "byte", 2)]))


def test_report_keeps_missing_questions_and_shared_results(tmp_path):
    path = tmp_path / "ncu.csv"
    path.write_text(raw_csv([(0, "dram__bytes_read.sum", "byte", 64), (0, "gpu__time_duration.sum", "nsecond", 1000)]))
    observation = import_csv(path, request())
    assert observation["status"] == "partial"
    assert observation["metrics"]["dram_write_bytes"]["value"] is None
    report = build_report(observation)
    assert next(q for q in report["questions"] if q["id"] == "overlap")["status"] == "insufficient_evidence"
    assert next(q for q in report["questions"] if q["id"] == "model_bias")["status"] == "not_compared"
    html = export_report(report, tmp_path / "report")
    assert html.is_file()
    assert json.loads((html.parent / "report.json").read_text(encoding="utf8")) == report


def test_one_owner_for_direct_and_derived_same_resource():
    first = ObservedTraffic("direct", "ddr", "read", "all", 10, "dram", 10, "byte")
    second = replace(first, observation_id="derived")
    with pytest.raises(ValueError, match="one observation owner"):
        ObservedModelInputs("source", "context", "obs", traffic=(first, second))


def test_demand_conservation_across_unequal_occurrences(monkeypatch):
    from tilesight_for_tilelang.model.backends.tilesight import observed_inputs as module
    from tilesight_for_tilelang.model.graph import synchronization
    @dataclass(frozen=True)
    class Source:
        bundle: object
        observed_inputs: object
    inputs = ObservedModelInputs("source", "context", "obs", traffic=(ObservedTraffic("r", "ddr", "read", "all", 900, "dram", 900, "byte"),))
    semantic = NS(accesses=[NS(id="a", buffer_id="g", access_kind="read"), NS(id="b", buffer_id="g", access_kind="read")], buffers=[NS(id="g", scope="global")])
    source = Source(NS(semantic=semantic), inputs)
    monkeypatch.setattr(module, "validate_source", lambda s: s.observed_inputs)
    monkeypatch.setattr(synchronization, "periodic_source_context_digest", lambda *a: "context")
    records = [NS(semantic_access_ids=("a",), transport="tma", request_count=10, phase_id="p1", ddr_bytes_per_phase_occurrence=10),
               NS(semantic_access_ids=("b",), transport="lsu", request_count=20, phase_id="p2", ddr_bytes_per_phase_occurrence=10)]
    deltas, evidence = module.select_memory_demands(source, records, NS(multiplicity=NS(entries=[])), {}, {}, {})
    assert evidence[0]["allocated_total_bytes"] == 900
    assert [m["adopted_kernel_bytes"] for m in evidence[0]["members"]] == [300, 600]
    assert (10 + deltas[("p1", "ddr")]) * 10 + (10 + deltas[("p2", "ddr")]) * 20 == 900
    assert set(deltas) == {("p1", "ddr"), ("p2", "ddr")}
    for owner in ("finite_region", "persistent_assignment", "actor_instances"):
        deltas, evidence = module.select_memory_demands(source, records, NS(multiplicity=NS(entries=[NS(applied_multiplier_owner=owner)])), {}, {}, {})
        assert not deltas and evidence[0]["reason"] == "cache_request_count_excludes_external_occurrences"
    # A changed context must preserve the source estimate and record why.
    monkeypatch.setattr(synchronization, "periodic_source_context_digest", lambda *a: "other")
    deltas, evidence = module.select_memory_demands(source, records, NS(), {}, {}, {})
    assert not deltas and evidence[0]["reason"] == "heterogeneous_cost_context"


def test_report_rejects_a_joint_result_for_another_observation(tmp_path):
    path = tmp_path / "ncu.csv"
    path.write_text(raw_csv([(0, "gpu__time_duration.sum", "nsecond", 1000)]))
    observation = import_csv(path, request())
    with pytest.raises(ValueError, match="different observation"):
        build_report(observation, {"observed_model_inputs": {"observation_digest": "another-capture"}})


def test_observation_context_invalidates_cached_periodic_projection():
    from tests.test_source_synchronization import ready_fixture
    from tilesight_for_tilelang.model.graph.synchronization import periodic_source_context_digest
    source = ready_fixture().source_dag()
    baseline = periodic_source_context_digest(source)
    inputs = ObservedModelInputs("source", baseline, "obs")
    observed_source = NS(**vars(source), observed_inputs=inputs)
    assert periodic_source_context_digest(observed_source) != baseline
    assert periodic_source_context_digest(source) == baseline


def test_execution_context_mismatch_preserves_source_capacity(monkeypatch):
    from tests.test_workload_values import fixture
    from tilesight_for_tilelang.model.backends.tilesight import observed_inputs, source_pipeline_grid
    from tilesight_for_tilelang.model.graph import synchronization
    @dataclass(frozen=True)
    class Source:
        bundle: object
        observed_inputs: object
    semantic = fixture().semantic()
    execution = ObservedExecution((1, 1, 1), (128, 1, 1), (1, 1, 1), 132, (("registers", 2),))
    inputs = ObservedModelInputs("source", "expected", "obs", execution)
    source = Source(NS(semantic=semantic), inputs)
    monkeypatch.setattr(observed_inputs, "validate_source", lambda s: s.observed_inputs)
    monkeypatch.setattr(synchronization, "periodic_source_context_digest", lambda *args: "changed")
    result = source_pipeline_grid.source_launch_residency(source, NS(configurable_smem_capacity=233472, sm_count=132), {}, {}, {"input": (2,)})
    assert "observed_execution" not in result[3]
    assert result[3]["observed_execution_decision"]["reason"] == "execution_cost_context_mismatch"

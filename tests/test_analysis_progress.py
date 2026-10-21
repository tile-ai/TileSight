"""Retained checkpoints are diagnostics, not a second executable analysis."""
from dataclasses import dataclass
from types import SimpleNamespace
import json

import pytest

from conftest import needs_tilelang, needs_tilesight, example_request, example_profile
from tilesight_for_tilelang import api
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.progress import AnalysisProgress, fact
from tilesight_for_tilelang.semantics.collector import EventCollector
from tilesight_for_tilelang.semantics.contracts import SourceRef, StatementNode


def tree():
    known = StatementNode("evaluate", SourceRef(("body", "0")), None)
    unknown = StatementNode("evaluate", SourceRef(("body", "1")), None)
    later = StatementNode("evaluate", SourceRef(("body", "2")), None)
    return StatementNode("sequence", SourceRef(("body",)), None,
                         children=(("0", known), ("1", unknown), ("2", later)))


def partial():
    progress = AnalysisProgress()
    progress.enter("source_collection")
    progress.source_tree(tree())
    progress.visit(SourceRef(("body", "0")), "completed")
    progress.visit(SourceRef(("body", "1")), "interrupted")
    progress.interrupt({"code": "OPERATION_UNSUPPORTED", "message": "unknown <call>"},
                       SourceRef(("body", "1")))
    return api.Profile("partial", {"file": "sample.py", "function": "build", "target_arch": "sm_90a"},
                       refusal={"code": "OPERATION_UNSUPPORTED", "message": "unknown <call>"},
                       progress=progress)


def test_reservation_is_not_an_empty_finalized_event():
    collector = EventCollector()
    known = collector.reserve(SourceRef(("known",)), "evaluate", None, ())
    collector.finish(known, ())
    unknown = collector.reserve(SourceRef(("unknown",)), "evaluate", None, ())
    progress = AnalysisProgress()
    progress.collect(SimpleNamespace(event_collector=collector))
    events = progress.payload()["collected"]["events"]
    assert events[known]["finalized"] is True and events[known]["event"]["products"] == []
    assert events[unknown]["finalized"] is False and events[unknown]["event"]["products"] == []
    assert progress.visits["stmt:unknown"] == "event_reserved"


def test_source_checkpoint_keeps_occurrence_ranges_and_selector_without_context():
    from dataclasses import replace
    from tilesight_for_tilelang.semantics.contracts import (
        EffectiveDomain, ExecutionAxis, RecursiveNode, SelectorBinding)
    variable = object()
    source = SourceRef(('role',))
    axis = ExecutionAxis(source, variable, 0, 256, 'thread', 'threadIdx.x')
    first_context = SimpleNamespace(ranges={variable: SimpleNamespace(min=0, extent=128)})
    second_context = SimpleNamespace(ranges={variable: SimpleNamespace(min=128, extent=128)})
    selection = SelectorBinding(source, variable, 0, 3, 1)
    domain = EffectiveDomain(first_context, (axis,), selections=(selection,))
    first = RecursiveNode('evaluate', source, domain, interpretation_status='interpreted')
    second = replace(first, domain=replace(domain, expression_context=second_context,
                                          empty=True, gaps=('local_gap',)))
    root = RecursiveNode('sequence', source, domain, children=(('a', first), ('b', second)))
    progress = AnalysisProgress()
    progress.source_interpretation(root)
    first_context.ranges.clear()
    a, b = progress.interpretations['source']['nodes'][1:]
    assert a['source'] == b['source'] and a['occurrence'] != b['occurrence']
    assert a['effective_ranges'][0]['min'] == 0 and b['effective_ranges'][0]['min'] == 128
    assert a['effective_ranges'][0]['extent'] == 128
    assert b['domain']['empty'] and b['domain']['gaps'] == ['local_gap']
    assert a['domain']['selections'][0]['value'] == 1
    assert 'expression_context' not in a['domain']


def test_incremental_source_records_distinguish_same_source_occurrences():
    from dataclasses import replace
    from tilesight_for_tilelang.semantics.contracts import EffectiveDomain, RecursiveNode
    source = SourceRef(('same',))
    node = RecursiveNode('evaluate', source, EffectiveDomain(SimpleNamespace(ranges={})),
                         interpretation_status='interpreted')
    progress = AnalysisProgress()
    first, second = ((0, 'then'),), ((1, 'then'),)
    progress.source_occurrence(node, first, 'entered')
    progress.source_occurrence(node, first, 'completed')
    progress.source_occurrence(node, second, 'entered')
    progress.source_occurrence(replace(node, gaps=('local_gap',)), second, 'interrupted')
    rows = progress.payload()['interpretations']['source']['nodes']
    assert len(rows) == 2 and rows[0]['source'] == rows[1]['source']
    assert rows[0]['occurrence'] != rows[1]['occurrence']
    assert rows[0]['visit_state'] == 'completed' and not rows[0]['gaps']
    assert rows[1]['visit_state'] == 'interrupted' and rows[1]['gaps'] == ['local_gap']


def test_snapshots_do_not_alias_products_or_interpreter_contexts():
    @dataclass
    class Record:
        values: list
        expression_context: object
    original = Record([{"names": ["before"]}], object())
    snapshot = fact(original)
    original.values[0]["names"].append("after")
    assert snapshot["values"] == [{"names": ["before"]}]
    assert "expression_context" not in snapshot
    progress = AnalysisProgress()
    values = {"relations": ["before"]}
    progress.target_snapshot(attribution=values)
    values["relations"].append("after")
    returned = progress.payload()
    returned["target"]["attribution"]["relations"].append("caller")
    assert progress.payload()["target"]["attribution"] == {"relations": ["before"]}


def test_opaque_values_and_keys_never_invoke_printers():
    class Opaque:
        def __str__(self):
            raise AssertionError("opaque printer called")
        __repr__ = __str__
    first, second = Opaque(), Opaque()
    result = fact({first: first, second: second})
    assert len(result["mapping_entries"]) == 2
    assert all("opaque_type" in row["key"] for row in result["mapping_entries"])


def test_primitive_subclasses_are_detached_before_deepcopy():
    class NativeLikeString(str):
        def __deepcopy__(self, memo):
            raise AssertionError("native handle copied")
        def __str__(self):
            raise AssertionError("custom printer called")
    class NativeLikeInt(int):
        pass
    class NativeLikeFloat(float):
        pass
    progress = AnalysisProgress()
    progress.target_snapshot(values={NativeLikeString("key"): [
        NativeLikeString("value"), NativeLikeInt(2), NativeLikeFloat(3.5)]})
    result = progress.payload()["target"]["values"]
    assert type(next(iter(result))) is str
    assert [type(v) for v in result["key"]] == [str, int, float]


def test_known_expression_printer_result_is_also_detached():
    class NativeLikeString(str):
        def __deepcopy__(self, memo):
            raise AssertionError("native handle copied")
    class PrimExpr:
        __module__ = "tvm.test"
        dtype = NativeLikeString("int32")
        def __str__(self):
            return NativeLikeString("k + 1")
    progress = AnalysisProgress()
    progress.target_snapshot(expression=PrimExpr())
    result = progress.payload()["target"]["expression"]
    assert result == {"expression": "k + 1", "dtype": "int32"}
    assert all(type(v) is str for v in result.values())


def test_innermost_interruption_is_not_replaced_by_parent():
    profile = partial()
    profile.progress.interrupt({"code": "PARENT", "message": "parent"}, SourceRef(("body",)))
    payload = profile.payload()["analysis_progress"]
    assert payload["interruption"]["source"] == "stmt:body/1"
    states = {n["source"]: n["collection_state"] for n in payload["source_structure"]}
    assert states["stmt:body/0"] == "completed"
    assert states["stmt:body/1"] == "interrupted"
    assert states["stmt:body/2"] == "unvisited"


def test_incomplete_model_cannot_enter_builder_or_joint():
    from tilesight_for_tilelang.joint import joint
    profile = partial()
    # Detached diagnostics and an arbitrary object are not executable inputs.
    profile.emitted = object()
    with pytest.raises(ValueError, match="actual Program"):
        api.builder(profile)
    with pytest.raises(ValueError, match="requires"):
        joint(profile, {})


def test_cli_reports_partial_status_without_claiming_completion(monkeypatch, tmp_path, capsys):
    from tilesight_for_tilelang import cli
    monkeypatch.setattr(cli, "profile_source_file", lambda *a, **kw: partial())
    output = tmp_path / "report.json"
    assert cli.main(["sample.py:build", "--target", "sm_90a", "--output", str(output)]) == 3
    assert capsys.readouterr().err.startswith("partial: OPERATION_UNSUPPORTED:")
    assert json.loads(output.read_text())["status"] == "partial"


def test_catalog_cli_treats_partial_as_incomplete_not_crashed(monkeypatch, tmp_path):
    from tools.tileops_cases import run
    monkeypatch.setattr(run, "run_isolated", lambda *a: {"status": "partial"})
    assert run.main(["model", "--case", "example", "--output", str(tmp_path)]) == 3


def test_partial_reports_preserve_facts_without_schedule(tmp_path):
    from tilesight_for_tilelang.report import write_bundle
    paths = write_bundle(partial(), tmp_path)
    payload = json.loads(paths["json"].read_text())
    assert "estimate" not in payload and "ops" not in payload
    assert "Incomplete analysis" in paths["html"].read_text()
    assert "unknown &lt;call&gt;" in paths["html"].read_text()
    assert "unvisited" in paths["table:source_progress"].read_text()
    assert "source_collection" in paths["table:analysis_gaps"].read_text()
    trace = json.loads(paths["perfetto"].read_text())
    assert trace["diagnostic_only"] is True
    assert all(e["ph"] in ("M", "i") and "dur" not in e for e in trace["traceEvents"])
    assert trace["adapter_analysis_progress"] == payload["analysis_progress"]


@needs_tilesight
@pytest.mark.parametrize("name", ["gemm", "gqa", "gelu", "sum"])
def test_complete_example_reports_keep_execution_results(tmp_path, name):
    from tilesight_for_tilelang.report import write_bundle
    profile = example_profile(name)
    assert profile.status == "complete", profile.refusal
    paths = write_bundle(profile, tmp_path / name)
    payload = json.loads(paths["json"].read_text())
    assert payload["estimate"]["kernel_body_s"] == profile.estimate.kernel_body_s
    assert payload["analysis_progress"]["stage"] == "complete"
    assert payload["analysis_progress"]["interruption"] is None
    assert paths["html"].is_file() and paths["table:ops"].is_file()
    trace = json.loads(paths["perfetto"].read_text())
    assert trace.get("diagnostic_only") is not True


def test_reused_bundle_removes_only_owned_stale_outputs(tmp_path):
    from tilesight_for_tilelang.report import write_bundle
    # A previous bundle in the existing v1 format, with execution tables/trace.
    (tmp_path / "report.json").write_text(json.dumps({"schema": api.SCHEMA, "status": "complete"}))
    tables = tmp_path / "tables"
    tables.mkdir()
    for name in ("ops.csv", "loops.csv", "effects.csv"):
        (tables / name).write_text("previous execution")
    (tables / "user.csv").write_text("keep")
    (tmp_path / "trace.perfetto.json").write_text("previous schedule")
    write_bundle(partial(), tmp_path, perfetto=False)
    assert not (tmp_path / "trace.perfetto.json").exists()
    assert not (tables / "ops.csv").exists() and not (tables / "loops.csv").exists()
    assert not (tables / "effects.csv").exists()
    assert (tables / "user.csv").read_text() == "keep"
    assert (tables / "source_progress.csv").is_file()


@pytest.mark.parametrize("previous", [[], None, 42, "text"])
def test_non_object_previous_report_is_not_owned(tmp_path, previous):
    from tilesight_for_tilelang.report import write_bundle
    (tmp_path / "report.json").write_text(json.dumps(previous))
    tables = tmp_path / "tables"
    tables.mkdir()
    (tables / "ops.csv").write_text("not a recognized bundle")
    write_bundle(partial(), tmp_path, perfetto=False)
    assert (tables / "ops.csv").read_text() == "not a recognized bundle"


@needs_tilelang
def test_initialization_failure_retains_raw_structure():
    # GQA deliberately has unbound symbolic sequence dimensions.
    profile = api.profile_request(example_request("gqa", bindings={}))
    assert profile.status == "partial" and profile.refusal["code"] == "UNBOUND_SYMBOL"
    progress = profile.payload()["analysis_progress"]
    assert progress["interruption"]["stage"] == "source_initialization"
    assert progress["source_structure"] and not progress["collected"]
    assert all(n["collection_state"] == "unvisited" for n in progress["source_structure"])
    assert profile.estimate is None


@pytest.fixture
def sum_capture():
    from tilesight_for_tilelang.entry import resolve
    from tilesight_for_tilelang.capture import capture
    request = example_request("sum")
    resolved = resolve(request)
    return capture(resolved.prim_func, target_arch=request.target_arch, pass_configs=dict(resolved.pass_configs))


@needs_tilelang
def test_collection_failure_preserves_finished_and_unfinished_events(monkeypatch, sum_capture):
    from tilesight_for_tilelang.semantics.analyze import _Walker
    from tilesight_for_tilelang.translate import translate
    original = _Walker._evaluate
    count = 0
    def fail_second(self, *args):
        nonlocal count
        count += 1
        if count == 2:
            raise Refusal("TEST_UNKNOWN_EFFECT", "read/write effects unknown")
        return original(self, *args)
    monkeypatch.setattr(_Walker, "_evaluate", fail_second)
    progress = AnalysisProgress()
    with pytest.raises(Refusal, match="TEST_UNKNOWN_EFFECT"):
        translate(sum_capture, {}, progress=progress)
    events = progress.payload()["collected"]["events"]
    assert any(e["finalized"] for e in events)
    assert any(not e["finalized"] for e in events)
    assert progress.interruption["source"] is not None
    assert progress.interpretations['source']['nodes']


@needs_tilelang
def test_prepare_failure_retains_completed_interpretations(monkeypatch, sum_capture):
    import tilesight_for_tilelang.translate as module
    progress = AnalysisProgress()
    def fail(*args, **kwargs):
        assert 'cta_swizzle' in kwargs
        raise Refusal("TEST_PREPARE", "normalization unavailable")
    from tilesight_for_tilelang.semantics import program
    monkeypatch.setattr(program, "prepare_program", fail)
    with pytest.raises(Refusal, match="TEST_PREPARE"):
        module.translate(sum_capture, {}, progress=progress)
    assert progress.stage == "neutral_normalization"
    assert set(progress.interpretations) == {"source", "queues", "ordinary", "projection"}
    assert progress.interpretations["ordinary"]["cells"]


@needs_tilesight
def test_protocol_failure_never_publishes_executable_target(monkeypatch):
    from tilesight_for_tilelang.semantics import protocols
    def fail(neutral, emitted, sight):
        # Partial work inside supplement must not change the earlier snapshot.
        raise Refusal("TEST_SUPPLEMENT", "protocol incomplete")
    monkeypatch.setattr(protocols, "supplement", fail)
    profile = api.profile_request(example_request("sum"))
    assert profile.status == "partial" and profile.emitted is None and profile.estimate is None
    progress = profile.payload()["analysis_progress"]
    assert progress["interruption"]["stage"] == "protocol_supplementation"
    assert progress["target"]["sites"] and progress["target"]["attribution"]["sources"]
    assert progress["target"]["emission_finished"] is False
    # Re-entry tries real construction, not the historical interruption flag.
    with pytest.raises(Refusal, match="TEST_SUPPLEMENT"):
        api.builder(profile)


@needs_tilelang
@pytest.mark.parametrize("unexpected", [False, True])
def test_backend_failure_stage_and_unexpected_exception(monkeypatch, unexpected):
    class UnsupportedError(Exception):
        pass
    def fail(*args):
        raise (RuntimeError("implementation bug") if unexpected else UnsupportedError("backend unavailable"))
    monkeypatch.setattr(api.backend, "load", fail)
    if unexpected:
        with pytest.raises(RuntimeError, match="implementation bug"):
            api.profile_request(example_request("sum"))
    else:
        profile = api.profile_request(example_request("sum"))
        assert profile.status == "refused"
        assert profile.progress.interruption["stage"] == "backend_loading"
        assert profile.program is not None and profile.estimate is None

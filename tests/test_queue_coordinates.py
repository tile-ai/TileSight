"""Source/template coordinates: no blind 63-to-64 iteration extension."""
from dataclasses import replace

import pytest
pytest.importorskip("tilelang")
from tilelang import tvm
from conftest import example_request, needs_tilesight
from tilesight_for_tilelang import backend
from tilesight_for_tilelang.entry import resolve
from tilesight_for_tilelang.capture import capture
from tilesight_for_tilelang.translate import translate
from tilesight_for_tilelang.emit import emit_program
from tilesight_for_tilelang.semantics import protocols
from tilesight_for_tilelang.semantics.contracts import QueueOccurrenceMapping, SourceRef
from tilesight_for_tilelang.semantics.dependencies.queue_coordinates import (
    occurrence_mapping, mapped_distance, full_interval_covered, template_prefix_witness)
from tilesight_for_tilelang.semantics.dependencies.queue_projection import project_queue_epoch


def test_body_interval_needs_actual_missing_first_point():
    assert not full_interval_covered(64, 0, (1, 64))
    assert full_interval_covered(64, 0, (1, 64), ((0, 1),))
    assert not full_interval_covered(64, 0, (1, 64), ((63, 64),))


def test_distance_one_does_not_require_nonexistent_target_iteration():
    assert full_interval_covered(64, 1, (0, 63))
    assert not full_interval_covered(64, 1, (1, 63))
    assert full_interval_covered(64, 1, (1, 63), ((0, 1),))


def test_distance_uses_coordinates_without_adding_windows_again():
    from tilesight_for_tilelang.semantics.contracts import SourceLoop
    k = tvm.tirx.Var("k", "int32")
    axis = SourceLoop(SourceRef(("loop",)), k, 5, 63)
    source = QueueOccurrenceMapping((1, 0), (0, "body", 0), (0,), "retained_body",
        axis, (5, 68), k-5, -5, (0, 63))
    target = replace(source, key=(2, 0), target_path=(0, "body", 1),
                     iteration=k-4, offset=-4, target_interval=(1, 64))
    assert mapped_distance(source, target) == 1
    assert mapped_distance(target, source, next_iteration=True) == 0
    alien = replace(axis, variable=tvm.tirx.Var("k", "int32"))
    assert mapped_distance(source, replace(target, source_axis=alien)) is None


@pytest.fixture(scope="module")
def gqa():
    request = example_request("gqa")
    source = resolve(request)
    captured = capture(source.prim_func, target_arch=request.target_arch,
                       pass_configs=dict(source.pass_configs))
    return translate(captured, request.bindings), captured


def make_index(gqa):
    neutral, captured = gqa
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    index = protocols.ProtocolIndex(neutral, emitted, ts.sight)
    protocols.project_boundaries(index)
    index.coverage = {(c.event_id,c.effect_index): c for c in emitted.protocol.coverage
                      if c.rule != "recursive_queue_completion"}
    return index


@needs_tilesight
def test_real_gqa_body_and_fixed_points_map_to_actual_template(gqa):
    index = make_index(gqa)
    data = gqa[0].queue_interpretation
    keys = {owner:(e,p) for owner,e,p in data.bindings}
    mappings = []
    for r in data.requirements.requirements:
        e,p = keys[r.owner.owner_id]
        binding, = [b for b in index.by_event[e] if b.product_index == p]
        m = occurrence_mapping(index,binding)
        assert m is not None
        mappings.append(m)
        if m.kind == "fixed_boundary":
            assert m.target_interval in ((0,1),(63,64))
        else:
            assert m.source_interval == (1,64)
            assert m.target_interval in ((0,63),(1,64))
            assert m.offset in (-1,0)
    assert len(mappings) == 8
    assert sum(m.kind == "fixed_boundary" for m in mappings) == 4


@needs_tilesight
def test_fixed_only_relation_cannot_create_periodic_edge(gqa):
    index = make_index(gqa)
    consumer = next(e for e in index.events.values() if e.event_id in index.boundary_iterations
                    and index.boundary_iterations[e.event_id] == 0
                    and any(b.operation.kind=="gemm" for b in index.by_event[e.event_id]))
    events = protocols._stream(index,consumer)
    index.completion_covers = lambda *args: False
    before = list(index.relations),dict(index.coverage),list(index.queue_fixed_coverage)
    result = project_queue_epoch(index,events,lambda *args: True)
    assert result.status == "legacy_retained"
    assert result.reason == "recursive_queue_fixed_relation_not_represented"
    assert (index.relations,index.coverage,index.queue_fixed_coverage) == before


@needs_tilesight
def test_real_gqa_queue_reaches_program_analyze_without_old_counter(gqa,monkeypatch):
    neutral,captured = gqa
    ts = backend.load()
    def forbidden(*args,**kwargs):
        pytest.fail("migrated GQA epoch invoked legacy queue counting")
    old_counter = protocols.group_relations
    monkeypatch.setattr(protocols,"group_relations",forbidden)
    emitted = emit_program(neutral,ts.sight,residency=1,mechanisms=captured.device.mechanisms)
    assert emitted.protocol.queue_projections
    assert all(p.status=="recursive_consumed" for p in emitted.protocol.queue_projections)
    from tilesight.modeling.program.periodic_diagnostics import capture_periodic_dags
    with capture_periodic_dags() as dags:
        result = backend.analyze(ts,emitted.program,backend.arch(ts))
    assert result.launch("main").kernel_body_s > 0
    assert any("recursive_wgmma_wait_completion" in str(dag) for dag,_ in dags)
    assert any(p.fixed_coverage for p in emitted.protocol.queue_projections)
    extensions = [x for p in emitted.protocol.queue_projections for x in p.template_extensions]
    assert len(extensions) == 2
    assert all(x.kind=="template_prefix_approximation" and x.interval==(0,1)
               and x.frontier and x.waits for x in extensions)
    trace = ts.sight.perfetto.perfetto_trace(result)
    def service(name):
        return sorted((e["ts"],e["dur"]) for e in trace["traceEvents"]
                      if e.get("ph")=="X" and e.get("cat")=="service" and e.get("name")==name)
    pv, softmax = service("gemm_pcast_Vs_20"),service("reduce_max_sm_23")
    assert len(pv)>1 and len(softmax)>1
    assert max(pv[0][0],softmax[1][0]) < min(sum(pv[0]),sum(softmax[1]))
    monkeypatch.setattr(protocols,"group_relations",old_counter)
    reference = emit_program(replace(neutral,queue_interpretation=replace(
        neutral.queue_interpretation,bindings=())),ts.sight,residency=1,mechanisms=captured.device.mechanisms)
    old_result = backend.analyze(ts,reference.program,backend.arch(ts))
    def work(r):
        return {k:(v.count,v.useful_flops,v.executed_bytes,v.traffic_total) for k,v in r.ops.items()}
    assert work(result)==work(old_result)
    assert result.launch("main").traffic_total==old_result.launch("main").traffic_total


@needs_tilesight
@pytest.mark.parametrize("mutation",["none","missing_marker","different_window","before_source","unconsumed"])
def test_template_prefix_extension_is_narrow(gqa,mutation):
    index = make_index(gqa)
    source,target = index.bindings[(32,0)],index.bindings[(39,0)]
    fixed = protocols._stream(index,index.events[20])
    result = project_queue_epoch(index,fixed,lambda *args: True)
    assert result.status=="recursive_consumed"
    if mutation=="missing_marker":
        index.boundary_projections = tuple(replace(p,work_changes=tuple(
            c for c in p.work_changes if c[0]!="first_template_only")) for p in index.boundary_projections)
    elif mutation=="different_window":
        target = replace(target,operation=replace(target.operation,window=target.operation.window+1))
    elif mutation=="before_source":
        real = index.actor_issue_covers
        index.actor_issue_covers = lambda a,b,d: False if a is source and b is target else real(a,b,d)
    elif mutation=="unconsumed":
        index.queue_fixed_coverage = []
    witness = template_prefix_witness(index,source,target,0,(1,64))
    assert (witness is not None) == (mutation=="none")

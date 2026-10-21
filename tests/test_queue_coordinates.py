"""Source/template coordinates: no blind 63-to-64 iteration extension."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
pytest.importorskip("tilelang")
from tilelang import tvm
from conftest import example_request, needs_tilesight
from tilesight_for_tilelang import backend
from tilesight_for_tilelang.entry import resolve
from tilesight_for_tilelang.capture import capture
from tilesight_for_tilelang.translate import translate
from tilesight_for_tilelang.emit import emit_program
from protocol_observation import emit_diagnostic, supplementation_results, work_snapshot
from tilesight_for_tilelang.semantics import protocols
from tilesight_for_tilelang.semantics.contracts import QueueOccurrenceMapping, SourceRef
from tilesight_for_tilelang.semantics.dependencies.queue_coordinates import (
    occurrence_mapping, mapped_distance, full_interval_covered, template_prefix_witness)
from tilesight_for_tilelang.semantics.dependencies.queue_projection import project_queue_epoch


def uniform_role_index(start=0, shift=1, local_windows=(0, 0)):
    """Original role identities survive a common merged-window translation."""
    from tilesight_for_tilelang.semantics.collector import freeze
    from tilesight_for_tilelang.semantics.contracts import LoopN, Op, RerollCandidate, SourceLoop
    source = SourceRef(("source", "loop"))
    axis = SourceLoop(source, tvm.tirx.Var("k", "int32"), start, 64)
    original = LoopN("source_loop", 64, None, sources=(source,))
    original.body = [Op("load", "copy%d" % i, actor="producer", window=w)
                     for i, w in enumerate(local_windows)]
    candidate = RerollCandidate("producer", (freeze(original),), (freeze(original),),
        (((0,), (0,)),) + tuple(((0, "body", i), (0, "body", i)) for i in range(2)),
        (), source_products=tuple(((0, "body", i), i, 0) for i in range(2)))
    bindings = { (i, 0): protocols.OperationBinding(i, 0, (0, "body", i),
                    replace(op, window=op.window+shift), ())
                 for i, op in enumerate(original.body)}
    index = SimpleNamespace(
        neutral=SimpleNamespace(warp_specialized=True, reroll_candidates=(candidate,)),
        nodes={(0,): replace(original, body=[b.operation for b in bindings.values()])},
        events={i: SimpleNamespace(owning_loops=(axis,)) for i in range(2)},
        bindings=bindings, boundary_projections=())
    return index, bindings[(0, 0)], axis


@pytest.mark.parametrize("start", [0, 5])
@pytest.mark.parametrize("shift", [0, 1, 7])
def test_uniform_role_coordinates_ignore_global_window_translation(start, shift):
    index, binding, axis = uniform_role_index(start, shift)
    mapping = occurrence_mapping(index, binding)
    assert mapping is not None
    assert mapping.source_axis is axis and mapping.kind == "retained_body"
    assert mapping.source_interval == (start, start+64)
    assert mapping.target_interval == (0, 64) and mapping.offset == -start
    assert tvm.arith.Analyzer().can_prove(mapping.iteration == axis.variable-start)


@pytest.mark.parametrize("mutation", [
    "no_candidate", "duplicate_candidate", "removed", "other_actor",
    "other_source", "other_snapshot_source", "changed_trip_count",
    "multiple_local_windows", "nonzero_local_window", "different_translation", "other_scope",
])
def test_full_role_mapping_requires_retained_transform_identity(mutation):
    from tilesight_for_tilelang.semantics.collector import freeze
    index, binding, _ = uniform_role_index()
    candidate, = index.neutral.reroll_candidates
    if mutation == "no_candidate":
        index.neutral.reroll_candidates = ()
    elif mutation == "duplicate_candidate":
        index.neutral.reroll_candidates = (candidate, candidate)
    elif mutation == "removed":
        index.neutral.reroll_candidates = (replace(candidate, retained=tuple(
            pair for pair in candidate.retained if pair[0] != (0, "body", 0))),)
    elif mutation == "other_actor":
        binding = replace(binding, operation=replace(binding.operation, actor="other"))
    elif mutation == "other_source":
        index.nodes[(0,)] = replace(index.nodes[(0,)], sources=(SourceRef(("alien",)),))
    elif mutation in ("other_snapshot_source", "changed_trip_count"):
        original = index.nodes[(0,)]
        modified = replace(original, sources=(SourceRef(("alien",)),)) if mutation == (
            "other_snapshot_source") else replace(original, trips=63)
        index.neutral.reroll_candidates = (replace(candidate, before=(freeze(modified),)),)
    elif mutation == "multiple_local_windows":
        index, binding, _ = uniform_role_index(local_windows=(0, 1))
    elif mutation == "nonzero_local_window":
        index, binding, _ = uniform_role_index(local_windows=(1, 1))
    elif mutation == "different_translation":
        member = index.bindings[(1, 0)]
        index.bindings[(1, 0)] = replace(member, operation=replace(member.operation, window=2))
    elif mutation == "other_scope":
        index.bindings[(1, 0)] = replace(index.bindings[(1, 0)], canonical_path=(1, "body", 1))
    assert occurrence_mapping(index, binding) is None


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
def test_real_gqa_producer_full_loop_survives_role_window_shift(gqa):
    index = make_index(gqa)
    bindings = [b for b in index.bindings.values()
                if b.operation.kind == "load" and b.operation.actor == "producer"
                and b.canonical_path[1:-1] == ("body",)]
    assert len(bindings) == 2
    assert all(b.operation.window == 1 for b in bindings)
    for binding in bindings:
        mapping = occurrence_mapping(index, binding)
        assert mapping is not None and mapping.kind == "retained_body"
        assert mapping.source_interval == mapping.target_interval == (0, 64)
        assert mapping.offset == 0
        assert tvm.arith.Analyzer().can_prove(mapping.iteration == mapping.source_axis.variable)
    # The full-role coordinate remains intact after the memory consumer migration.
    assert index.emitted.protocol.barrier_projection.status == "recursive_consumed"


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
    monkeypatch.setattr(protocols,"group_relations",forbidden)
    with supplementation_results(monkeypatch) as complete_results:
        emitted = emit_program(neutral,ts.sight,residency=1,mechanisms=captured.device.mechanisms)
    complete, = complete_results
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
    changed = replace(neutral,queue_interpretation=replace(neutral.queue_interpretation,bindings=()))
    reference = emit_diagnostic((changed, captured), monkeypatch)
    assert reference.protocol.queue_projections
    assert all(p.status == 'unresolved' and p.reason for p in reference.protocol.queue_projections)
    assert any(c.rule == 'recursive_queue_unresolved' for c in reference.protocol.coverage)
    assert not any('recursive_wgmma' in r.rule for r in reference.relations)
    assert work_snapshot(complete, ts.sight) == work_snapshot(reference, ts.sight)


def prefix_endpoints(index):
    """Select the original QK/score-copy roles, independently of the witness."""
    owners = {(e, p) for _owner, e, p in index.neutral.queue_interpretation.bindings}
    fixed = []
    # Queue ownership also retains source operations absorbed by rerolling.
    # Select real emitted bindings, then join them to the ownership inventory.
    for key, binding in index.bindings.items():
        if key not in owners or binding.operation.kind != 'gemm' or protocols.domain(index.events[key[0]]) != (0, 128):
            continue
        mapping = occurrence_mapping(index, binding)
        if mapping.kind == 'fixed_boundary' and mapping.target_interval == (0, 1):
            fixed.append(binding)
    fixed, = fixed
    source, = [binding for key, binding in index.bindings.items()
               if key in owners and binding.operation.kind == 'gemm'
               and binding.canonical_path == fixed.canonical_path
               and occurrence_mapping(index, binding).kind == 'retained_body']
    mapping = occurrence_mapping(index, source)
    assert mapping.source_interval == mapping.target_interval == (1, 64)
    assert source.operation.window == 1
    candidates = set()
    for projection in index.boundary_projections:
        if projection.actor == source.operation.actor:
            candidates.update(tuple(key) for kind, key, before, after in projection.work_changes
                              if kind == 'first_template_only' and before is None)
    target, = [binding for key, binding in index.bindings.items() if key in candidates
               and binding.operation.kind == 'move' and binding.operation.src == source.operation.output]
    assert target.operation.actor == source.operation.actor
    assert target.operation.window == source.operation.window
    assert occurrence_mapping(index, target).target_interval == (1, 64)
    events = [index.events[b.event_id] for b in (fixed, source, target)]
    assert len({e.source for e in events}) == 3
    assert all(protocols.domain(e) == (0, 128) for e in events)
    assert [e.call.name for e in events] == ['tl.tileop.wgmma_gemm',
                                          'tl.tileop.wgmma_gemm', 'tl.tileop.copy']
    extensions = [x for p in index.emitted.protocol.queue_projections for x in p.template_extensions]
    assert len(extensions) == 2
    assert all(x.interval == (0, 1) and x.frontier and x.waits for x in extensions)
    assert len([x for x in extensions
                if x.source_key == (fixed.event_id, fixed.product_index)
                and x.target_key == (target.event_id, target.product_index)]) == 1
    return source, target, fixed


@needs_tilesight
@pytest.mark.parametrize("mutation",["none","missing_marker","different_window","before_source","unconsumed"])
def test_template_prefix_extension_is_narrow(gqa,mutation):
    index = make_index(gqa)
    source,target,fixed_binding = prefix_endpoints(index)
    fixed = protocols._stream(index,index.events[fixed_binding.event_id])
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

"""Production wiring, not report-only evidence or synthetic-op attribution."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from conftest import example_request, needs_tilesight
from tilesight_for_tilelang import backend
from tilesight_for_tilelang.entry import resolve
from tilesight_for_tilelang.capture import capture
from tilesight_for_tilelang.translate import translate
from tilesight_for_tilelang.emit import emit_program
from protocol_observation import emit_diagnostic, supplementation_results, work_snapshot
from tilesight_for_tilelang.semantics import protocols
from tilesight_for_tilelang.semantics.collector import EventCollector
from tilesight_for_tilelang.semantics.contracts import Op, Slice, SourceRef
from tilesight_for_tilelang.semantics.dependencies.queue_projection import (
    _plan, _same_occurrence, project_queue_epoch)

t = tvm.tirx


@pytest.fixture(scope='module')
def gemm():
    request = example_request('gemm')
    source = resolve(request)
    captured = capture(source.prim_func, target_arch=request.target_arch,
                       pass_configs=dict(source.pass_configs))
    return translate(captured, request.bindings), captured


def test_original_products_survive_normalization():
    collector = EventCollector()
    event = collector.reserve(SourceRef(('root',)), 'evaluate', None, ())
    product = Op('load', 'original', src=Slice('A', (('full',),)), dst='S')
    collector.finish(event, (product,))
    product.name = 'renamed'
    product.window = 3
    product.src.items = (('tile', 'k'),)
    saved, = collector.original_products[event]
    assert saved.name == 'original' and saved.window == 0
    assert saved.src.items == (('full',),)
    assert collector.bindings([product])[0].canonical_path == (0,)


def test_recursive_source_owners_are_real_vocabulary_products(gemm):
    neutral, _ = gemm
    data = neutral.queue_interpretation
    assert data is not None and not data.gaps
    requirement, = data.requirements.requirements
    assert isinstance(requirement.owner.product, Op)
    assert requirement.owner.product.kind == 'gemm'
    assert requirement.owner.product.accesses
    owner, event, ordinal = next(b for b in data.bindings if b[0] == requirement.owner.owner_id)
    assert neutral.source_events[event].source == requirement.owner.source
    assert any(b.event_id == event and b.product_index == ordinal for b in neutral.source_product_bindings)
    assert _same_occurrence(requirement, requirement.cells[0].observers[0])


@needs_tilesight
def test_actual_gemm_consumes_recursive_epoch_and_lowered_dag(gemm, monkeypatch):
    neutral, captured = gemm
    ts = backend.load()
    def forbidden(*args, **kwargs):
        pytest.fail('selected recursive epoch called the old group queue interpreter')
    monkeypatch.setattr(protocols, 'group_relations', forbidden)
    emitted = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    projections = emitted.protocol.queue_projections
    assert projections and all(p.status == 'recursive_consumed' for p in projections), projections
    explicit = [r for r in emitted.relations if r.rule == 'recursive_wgmma_loop_completion']
    assert explicit and all(r.distance == 1 for r in explicit)
    from tilesight.modeling.program.periodic_diagnostics import capture_periodic_dags
    with capture_periodic_dags() as dags:
        result = backend.analyze(ts, emitted.program, backend.arch(ts))
    assert result.launch('main').kernel_body_s > 0
    assert dags
    # Scheduler dependencies may become done/start event phases. The recurrent
    # relation must survive lowering; a public Program record alone is not enough.
    assert any(d.iteration_distance == 1 for dag, _ in dags for d in dag.dependencies)
    assert any('recursive_wgmma_loop_completion' in str(dag)
               for dag, _ in dags), 'lowered DAG lost the explicit adapter relation'
    assert sum(o.useful_flops for o in result.ops.values()) > 0


@needs_tilesight
def test_missing_queue_bindings_stays_local_not_partially_committed(gemm, monkeypatch):
    neutral, captured = gemm
    ts = backend.load()
    with supplementation_results(monkeypatch) as complete_results:
        emitted = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    complete, = complete_results
    data = neutral.queue_interpretation
    changed = replace(neutral, queue_interpretation=replace(data, bindings=()))
    def forbidden(*args, **kwargs):
        pytest.fail('selected unresolved queue silently used legacy group interpreter')
    monkeypatch.setattr(protocols, 'group_relations', forbidden)
    legacy = emit_diagnostic((changed, captured), monkeypatch)
    assert legacy.protocol.barrier_projection.status == 'unresolved'
    assert legacy.protocol.queue_projections
    assert all(p.status == 'unresolved' and p.reason for p in legacy.protocol.queue_projections)
    assert any(c.rule == 'recursive_queue_unresolved' for c in legacy.protocol.coverage)
    assert all('recursive_wgmma' not in r.rule for r in legacy.relations)
    assert work_snapshot(legacy, ts.sight) == work_snapshot(complete, ts.sight)
    # Only the complete emission is an executable analysis input.
    assert backend.analyze(ts, emitted.program, backend.arch(ts)).launch('main').kernel_body_s > 0


def epoch_index(gemm):
    neutral, captured = gemm
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    index = protocols.ProtocolIndex(neutral, emitted, ts.sight)
    index.coverage = {(c.event_id, c.effect_index): c for c in emitted.protocol.coverage
                      if c.rule != 'recursive_queue_completion'}
    sources = emitted.protocol.queue_projections[0].sources
    events = [e for e in neutral.source_events if e.source in sources]
    return index, events


@needs_tilesight
def test_work_snapshot_detects_launch_and_workgroup_changes(gemm):
    neutral, captured = gemm
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    launch, = emitted.program.launches
    original = work_snapshot(emitted, ts.sight)
    compute = next(site.op for site in emitted.program.op_sites() if isinstance(site.op, ts.sight.Compute))
    units = launch.effective_work_units()
    group_name, group = units.groups[0]
    changed_group = replace(group, effective_fractions=((compute.op_id, 0.5),))
    changed_units = replace(units, groups=((group_name, changed_group),) + units.groups[1:])
    variants = (
        replace(launch, grid=(launch.physical_grid[0] + 1,) + launch.physical_grid[1:]),
        replace(launch, threads=launch.threads + 32),
        replace(launch, work_axes=(replace(launch.work_axes[0], extent=launch.work_axes[0].extent + 1),)
                + launch.work_axes[1:], dispatch_order='linear_block_id', work_units=None),
        replace(launch, work_units=changed_units),
    )
    for changed in variants:
        snapshot = work_snapshot(replace(emitted, program=replace(emitted.program, launches=(changed,))), ts.sight)
        assert snapshot[:3] == original[:3]  # identical static ops, loops and actors
        assert snapshot != original


@needs_tilesight
def test_late_projection_failure_leaves_no_partial_commit(gemm):
    index, events = epoch_index(gemm)
    before_relations, before_coverage = list(index.relations), dict(index.coverage)
    called = []
    def unavailable_release(staged, *args):
        called.append(True)
        staged.relations.append('staged relation')
        staged.coverage[(-1, 0)] = 'staged coverage'
        return False
    result = project_queue_epoch(index, events, unavailable_release)
    assert called and result.status == 'legacy_retained'
    assert result.reason == 'recursive_queue_release_projection_pending'
    assert index.relations == before_relations and index.coverage == before_coverage


@needs_tilesight
def test_next_iteration_prefix_arrival_is_not_skipped(gemm):
    index, events = epoch_index(gemm)
    prefix = next(e for e in events if e.effects)
    effect = replace(prefix.effects[0], call='tirx.ptx_arrive_barrier')
    fake = replace(prefix, event_id=max(index.events)+1, source=SourceRef(('extra_prefix',)),
                   effects=(effect,), root_effect_indices=(0,), products=())
    before = (list(index.relations), dict(index.coverage))
    result = project_queue_epoch(index, [fake]+events, lambda *args: True)
    assert result.status == 'legacy_retained'
    assert result.reason == 'recursive_queue_iteration_prefix_projection_pending'
    assert (index.relations, index.coverage) == before


def test_same_printed_but_distinct_wait_axis_does_not_project(gemm):
    data = gemm[0].queue_interpretation
    requirement, = data.requirements.requirements
    observer = requirement.cells[0].observers[0]
    axis, value = observer.wait_coordinates[0]
    false_axis = replace(axis, variable=t.Var(str(axis.variable.name), axis.variable.dtype))
    changed = replace(observer, wait_coordinates=((false_axis, value),))
    assert not _same_occurrence(requirement, changed)


def test_matching_restricted_domains_do_not_become_full_pipeline_relation(gemm):
    from tilesight_for_tilelang.semantics.dependencies.domains import with_range
    requirement, = gemm[0].queue_interpretation.requirements.requirements
    observer = requirement.cells[0].observers[0]
    axis, _ = requirement.coordinates[0]
    source = with_range(requirement.owner.domain, axis.variable, axis.start+1, axis.extent-1)
    wait = with_range(observer.completion.domain, axis.variable, axis.start+1, axis.extent-1)
    changed = replace(requirement, owner=replace(requirement.owner, domain=source))
    observer = replace(observer, completion=replace(observer.completion, domain=wait))
    assert not _same_occurrence(changed, observer)


def test_anonymous_commit_prevents_epoch_takeover(gemm):
    data = gemm[0].queue_interpretation
    effects = data.requirements.completions.streams.inventory.effects
    original = next(e for e in effects if e.mechanism == 'wgmma' and e.kind == 'commit')
    fake = replace(original, owner_ids=(), origin='explicit')
    streams = data.requirements.completions.streams
    streams = replace(streams, inventory=replace(streams.inventory, effects=effects+(fake,)))
    data = replace(data, requirements=replace(data.requirements,
        completions=replace(data.requirements.completions, streams=streams)))
    index = SimpleNamespace(neutral=replace(gemm[0], queue_interpretation=data))
    selected, reason = _plan(index, [e for e in gemm[0].source_events if e.source == original.source])
    assert selected is None and reason == 'recursive_queue_unowned_commit_not_projected'

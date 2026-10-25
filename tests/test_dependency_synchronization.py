"""Ordinary CTA rendezvous: explicit effects, never WS protocol inference."""
from dataclasses import replace
import pytest
from conftest import needs_tilelang
from test_operation_work import native, region
from test_dependency_ordinary import run
from tilesight_for_tilelang.semantics.dependency_pass.ordinary import participation
from tilesight_for_tilelang.semantics.dependency_pass.synchronization import SynchronizationIndex
from tilesight_for_tilelang.semantics.dependency_pass.regional import AccessEvent, FrontierItem, Participants
from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box

pytestmark = needs_tilelang


def threaded(build):
    tvm, t = native()
    tx = t.Var('tx', 'int32')
    thread = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    sync = t.Evaluate(t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared'))
    a = t.decl_buffer((1,), 'float32', name='S', scope='shared')
    return run(t.AttrStmt(thread, 'thread_extent', 64, build(tvm, t, tx, sync, a)))


def test_disjoint_thread_groups_acquire_explicit_sync_order():
    def build(_, t, tx, sync, a):
        return t.SeqStmt([t.IfThenElse(tx < 32, t.BufferStore(a, t.FloatImm('float32', 1), [0]), None),
                          sync, t.IfThenElse(tx >= 32, t.Evaluate(a[0]), None)])
    _, result, report = threaded(build)
    records = report['ordinary']['explicit_synchronization']
    assert len(records) == 1 and records[0]['projection'] == 'interpreted'
    raw = [r for r in result.relations if r.kind == 'RAW' and r.provenance != 'expression_operand_value']
    assert raw and all(r.conditions[0]['synchronization_endpoint'] == records[0]['endpoint'] for r in raw)
    assert any(r.provenance == 'cta_sync_memory_release' for r in result.relations)
    assert any(r.provenance == 'cta_sync_release_order' for r in result.relations)
    assert not any(i.code == 'synchronization_projection_pending' for i in result.issues)


def test_reads_before_barrier_constrain_release_for_war():
    _, result, _ = threaded(lambda _, t, tx, sync, a: t.SeqStmt([
        t.IfThenElse(tx < 32, t.Evaluate(a[0]), None), sync,
        t.IfThenElse(tx >= 32, t.BufferStore(a, t.FloatImm('float32', 2), [0]), None)]))
    assert any(r.kind == 'WAR' and r.conditions[0]['synchronization_endpoint'] for r in result.relations)
    loads = {e.endpoint_id for e in result.endpoints if e.site.kind == 'load'}
    assert any(r.source in loads and r.provenance == 'cta_sync_memory_release' for r in result.relations)


@pytest.mark.parametrize('name', ['tl.tileop.async_copy', 'tl.tileop.tma_copy', 'tl.tileop.copy'])
def test_barrier_does_not_complete_async_or_unclassified_copy(name):
    def build(tvm, t, tx, sync, a):
        src = t.decl_buffer((1,), 'float32', name='A')
        copy = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get(name), region(src), region(a)))
        return t.SeqStmt([copy, sync, t.Evaluate(a[0])])
    _, result, report = threaded(build)
    copy = next(e.endpoint_id for e in result.endpoints if e.site.name == name)
    assert not any(r.source == copy and r.provenance == 'cta_sync_memory_release' for r in result.relations)
    assert any(r.source == copy and r.provenance == 'cta_sync_arrival_order' for r in result.relations)
    assert not any(c['ordering'] and c['ordering'].get('synchronization') for c in report['ordinary']['candidates']
                   if c['source'] == copy)


@pytest.mark.parametrize('kind', ['counted', 'wait', 'conditional'])
def test_uninterpreted_sync_is_local_not_aggregate_opacity(kind):
    def build(_, t, tx, sync, a):
        if kind == 'counted': sync = t.Evaluate(t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared', 3, 32))
        if kind == 'wait': sync = t.Evaluate(t.call_intrin('handle', 'tirx.ptx_wait_group', 0))
        if kind == 'conditional': sync = t.IfThenElse(tx < 32, sync, None)
        return t.SeqStmt([sync, t.BufferStore(a, t.FloatImm('float32', 1), [0]), t.Evaluate(a[0])])
    _, result, report = threaded(build)
    assert any(i.code == 'synchronization_projection_pending' for i in result.issues)
    assert not any(r.kind == 'synchronization' for r in result.relations)
    assert any(r.kind == 'RAW' and r.provenance != 'expression_operand_value' for r in result.relations)


def test_symbolic_same_iteration_and_loop_boundary_are_not_conflated():
    def build(_, t, tx, sync, a):
        k = t.Var('k', 'int32')
        body = t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), [0]), sync, t.Evaluate(a[0])])
        return t.SeqStmt([t.For(k, 0, 8, t.ForKind.SERIAL, body), t.Evaluate(a[0])])
    _, result, report = threaded(build)
    record = report['ordinary']['explicit_synchronization'][0]
    assert record['symbolic_frame'] and record['boundary_gaps']
    assert any(i.code == 'synchronization_scope_boundary_pending' for i in result.issues)
    assert all(r.iteration_scope == 'same_execution' for r in result.relations if r.kind == 'synchronization')
    outside = next(e.endpoint_id for e in result.endpoints if e.endpoint_id in record['boundary_gaps'])
    assert not any(r.target == outside and r.provenance == 'cta_sync_release_order' for r in result.relations)


def test_distinct_loops_cannot_share_static_barrier_instance():
    def build(_, t, tx, sync, a):
        i, j = t.Var('i', 'int32'), t.Var('j', 'int32')
        return t.SeqStmt([t.For(i, 0, 8, t.ForKind.SERIAL,
            t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), [0]), sync])),
            t.For(j, 0, 8, t.ForKind.SERIAL, t.Evaluate(a[0]))])
    _, result, report = threaded(build)
    assert not any(c['ordering'] and c['ordering'].get('synchronization') for c in report['ordinary']['candidates'])
    assert any(i.code == 'synchronization_scope_boundary_pending' for i in result.issues)


def test_unknown_participants_and_partial_frontiers_do_not_get_full_witness():
    structure, result, _ = threaded(lambda _, t, tx, sync, a: t.SeqStmt([
        t.BufferStore(a, t.FloatImm('float32', 1), [0]), sync, t.Evaluate(a[0])]))
    index = SynchronizationIndex(structure, result.endpoints, participation, {})
    write = next(e for e in result.endpoints if e.site.kind == 'store')
    read = next(e for e in result.endpoints if e.site.kind == 'load')
    domain = participation(write.node)
    def item(e, mode, participants):
        return FrontierItem.initial(AccessEvent(e.endpoint_id, '', 'S', 'S', mode, Box(((0, 1),)), participants))
    source, target = item(write, 'write', domain), item(read, 'read', domain)
    assert index.witness(source, target)
    assert index.witness(replace(source, participants=Participants(domain.frame, None)), target) is None
    assert index.witness(source, replace(target, participants=Participants(domain.frame, Box(((0, 128),))))) is None
    unknown = SynchronizationIndex(structure, result.endpoints, lambda node: Participants(domain.frame, None), {})
    assert all(s.status == 'pending' for s in unknown.facts.values())


def test_zero_trip_barrier_is_not_activated():
    def build(_, t, tx, sync, a):
        k = t.Var('k', 'int32')
        return t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), [0]),
            t.For(k, 0, 0, t.ForKind.SERIAL, sync), t.Evaluate(a[0])])
    _, result, _ = threaded(build)
    assert not any(r.kind == 'synchronization' for r in result.relations)


def test_post_barrier_writer_cannot_erase_version_for_concurrent_reader():
    def build(_, t, tx, sync, a):
        return t.SeqStmt([
            t.IfThenElse(tx == 0, t.BufferStore(a, t.FloatImm('float32', 1), [0]), None), sync,
            t.IfThenElse(tx == 1, t.BufferStore(a, t.FloatImm('float32', 2), [0]), None),
            t.IfThenElse(tx == 2, t.Evaluate(a[0]), None)])
    _, result, report = threaded(build)
    writes = [e.endpoint_id for e in result.endpoints if e.site.kind == 'store']
    read = next(e.endpoint_id for e in result.endpoints if e.site.kind == 'load')
    candidates = [c for c in report['ordinary']['candidates'] if c['kind'] == 'RAW' and c['target'] == read]
    assert {c['source'] for c in candidates} == set(writes)
    assert next(c for c in candidates if c['source'] == writes[0])['ordering']['synchronization']
    assert next(c for c in candidates if c['source'] == writes[1])['ordering'] is None

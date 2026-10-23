"""Native recursive ordinary-stage tests, independent of workload/old solver."""
from dataclasses import replace
import json
import pytest
from conftest import needs_tilelang
from test_operation_work import native
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
from tilesight_for_tilelang.semantics.dependency_pass import analyze_dependencies, dependency_report
from tilesight_for_tilelang.semantics.dependency_pass.ordinary import classify_ordinary_scope
from tilesight_for_tilelang.semantics.contracts import WSStructureGroup

pytestmark = needs_tilelang


def run(stmt):
    structure = analyze_structure(stmt)
    result = analyze_dependencies(structure)
    report = dependency_report(result)
    json.dumps(report)
    return structure, result, report


def test_partial_update_retains_region_candidates_and_issue_is_not_completion():
    _, t = native()
    a = t.decl_buffer((8,), 'float32', scope='local')
    stmt = t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), [0]), t.Evaluate(a[0]),
                      t.BufferStore(a, t.FloatImm('float32', 2), [0])])
    _, result, report = run(stmt)
    assert result.relation_status == 'completed'
    assert {c['kind'] for c in report['ordinary']['candidates']} == {'RAW', 'WAR', 'WAW'}
    assert all(r.source_point == r.target_point == 'issue' for r in result.relations if r.kind == 'issue_order')
    assert {r.kind for r in result.relations if r.source_point == 'completion'} == {'RAW', 'WAR', 'WAW'}
    assert result.coverage_status == 'complete'


def test_opaque_between_write_and_read_does_not_assert_unique_source():
    _, t = native()
    a = t.decl_buffer((1,), 'float32')
    stmt = t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), [0]),
        t.Evaluate(t.call_extern('int32', 'opaque_effect')), t.Evaluate(a[0])])
    _, result, report = run(stmt)
    assert any(i.code == 'operation_effect_unresolved' for i in result.issues)
    assert report['ordinary']['candidates']
    assert all(c['ordering'] is None for c in report['ordinary']['candidates'])
    assert not result.relations


def test_uniform_branch_arms_do_not_feed_each_other():
    _, t = native()
    p = t.Var('p', 'bool'); a = t.decl_buffer((1,), 'float32', scope='local')
    stmt = t.SeqStmt([t.IfThenElse(p, t.BufferStore(a, t.FloatImm('float32', 1), [0]),
                                  t.BufferStore(a, t.FloatImm('float32', 2), [0])), t.Evaluate(a[0])])
    _, _, report = run(stmt)
    raw = [c for c in report['ordinary']['candidates'] if c['kind'] == 'RAW']
    assert len(raw) == 2
    assert not any(c['kind'] == 'WAW' for c in report['ordinary']['candidates'])
    assert raw[0]['source_conditions'] != raw[1]['source_conditions']


@pytest.mark.parametrize('modulus,distance', [(None, 2), (3, 3)])
def test_native_loop_carries_and_symbolic_exit_are_separate(modulus, distance):
    _, t = native()
    k = t.Var('k', 'int32'); a = t.decl_buffer((64,), 'float32', scope='local')
    read, write = (k-2, k) if modulus is None else (k % modulus, k % modulus)
    loop = t.For(k, 5, 12, t.ForKind.SERIAL,
        t.SeqStmt([t.Evaluate(a[read]), t.BufferStore(a, t.FloatImm('float32', 1), [write])]))
    _, result, report = run(t.SeqStmt([loop, t.Evaluate(a[0])]))
    carries = [c for c in report['ordinary']['candidates'] if c['iteration_scope'] == 'relative' and c['kind'] == 'RAW']
    assert len(carries) == 1 and carries[0]['distances']['first'] == distance
    assert carries[0]['selection'] == 'nearest'
    outgoing = [c for c in report['ordinary']['candidates'] if c['iteration_scope'] == 'same_body' and
                c['scope'] == 'stmt:root']
    if modulus is None:
        assert not outgoing  # The full-loop affine range is disjoint from a[0].
        assert not any(i.code == 'loop_exit_footprint_retained' for i in result.issues)
    else:
        assert outgoing and all(c['geometry'] == 'possible' for c in outgoing)
        assert any(i.code == 'loop_exit_footprint_retained' for i in result.issues)


def test_expression_siblings_have_value_edges_but_no_inventory_issue_order():
    _, t = native()
    a = t.decl_buffer((2,), 'float32'); b = t.decl_buffer((1,), 'float32')
    _, result, _ = run(t.BufferStore(b, a[0] + a[1], [0]))
    loads = [e.endpoint_id for e in result.endpoints if e.site.kind == 'load']
    assert len(loads) == 2 and result.relations
    assert all(r.provenance == 'expression_operand_value' for r in result.relations)
    assert not any(r.source in loads and r.target in loads for r in result.relations)


def test_thread_partition_and_cta_sync_are_not_automatically_ws():
    tvm, t = native()
    tx = t.Var('tx', 'int32'); a = t.decl_buffer((8,), 'float32', scope='shared')
    thread = t.IterVar(tvm.ir.Range(0, 8), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    stmt = t.AttrStmt(thread, 'thread_extent', 8, t.SeqStmt([
        t.IfThenElse(tx < 4, t.BufferStore(a, t.FloatImm('float32', 1), [tx]), None),
        t.Evaluate(t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared')), t.Evaluate(a[tx])]))
    _, result, report = run(stmt)
    assert report['ordinary']['routing']['status'] == 'ordinary'
    assert report['ordinary']['explicit_synchronization']
    assert any(i.code == 'synchronization_projection_pending' for i in result.issues)
    assert not any(r.provenance != 'expression_operand_value' and r.source_point == 'completion' for r in result.relations)


def test_ws_routing_uses_marker_or_partition_handoff_not_protocol_solving():
    tvm, t = native()
    tx = t.Var('tx', 'int32'); a = t.decl_buffer((8,), 'float32')
    thread = t.IterVar(tvm.ir.Range(0, 8), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    structure, result, _ = run(t.AttrStmt(thread, 'thread_extent', 8,
        t.IfThenElse(tx < 4, t.Evaluate(a[tx]), None)))
    endpoints = tuple(replace(e, site=replace(e.site, name='tl.mbarrier_wait_parity')) for e in result.endpoints)
    assert classify_ordinary_scope(structure, endpoints)['status'] == 'skipped_ws'
    scalar_structure, scalar_result, _ = run(t.Evaluate(a[0]))
    endpoints = tuple(replace(e, site=replace(e.site, name='tl.mbarrier_wait_parity')) for e in scalar_result.endpoints)
    assert classify_ordinary_scope(scalar_structure, endpoints)['status'] == 'unclassified_ws'
    marked = replace(scalar_structure, ws_groups=(WSStructureGroup(scalar_structure.normalized_root.source, (), (), ()),))
    assert classify_ordinary_scope(marked, scalar_result.endpoints)['status'] == 'skipped_ws'


def test_optional_branch_retains_preceding_issue_frontier():
    _, t = native()
    p = t.Var('p', 'bool'); a = t.decl_buffer((3,), 'float32')
    _, result, _ = run(t.SeqStmt([t.Evaluate(a[0]), t.IfThenElse(p, t.Evaluate(a[1]), None), t.Evaluate(a[2])]))
    first, branch, last = (e.endpoint_id for e in result.endpoints)
    pairs = {(r.source, r.target) for r in result.relations if r.kind == 'issue_order'}
    assert pairs == {(first, branch), (branch, last), (first, last)}
    bypass = next(r for r in result.relations if r.source == first and r.target == last)
    assert bypass.conditions[0]['choices']['arms'][0][1] is False


def test_runtime_branch_writer_is_not_mandatory_loop_producer():
    _, t = native()
    k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32', scope='local'); flag = t.decl_buffer((1,), 'int32')
    stmt = t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
        t.Evaluate(a[0]), t.IfThenElse(flag[0] > 0, t.BufferStore(a, t.FloatImm('float32', 1), [0]), None)]))
    _, result, report = run(stmt)
    assert any(i.code == 'branch_relation_activation_unresolved' for i in result.issues)
    assert all(c['selection'] != 'nearest' for c in report['ordinary']['candidates'])


def test_participant_partition_keeps_unordered_shared_conflicts():
    tvm, t = native()
    tx = t.Var('tx', 'int32'); a = t.decl_buffer((1,), 'float32', scope='shared')
    thread = t.IterVar(tvm.ir.Range(0, 8), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    stmt = t.AttrStmt(thread, 'thread_extent', 8, t.IfThenElse(tx < 4,
        t.BufferStore(a, t.FloatImm('float32', 1), [0]), t.BufferStore(a, t.FloatImm('float32', 2), [0])))
    _, result, report = run(stmt)
    conflicts = [c for c in report['ordinary']['candidates'] if c['selection'] == 'unordered_concurrent']
    assert len(conflicts) == 1 and conflicts[0]['kind'] == 'WAW' and conflicts[0]['ordering'] is None
    assert not result.relations and result.coverage_status == 'limited'


def test_side_effect_expression_siblings_keep_both_outgoing_writers():
    tvm, t = native()
    a = t.decl_buffer((1,), 'float32')
    op = tvm.ir.Op.get('tl.atomic_add_ret_elem_op')
    left = t.call_intrin('float32', op, a[0], t.FloatImm('float32', 1))
    right = t.call_intrin('float32', op, a[0], t.FloatImm('float32', 2))
    _, result, report = run(t.SeqStmt([t.Evaluate(left + right), t.Evaluate(a[0])]))
    atomics = {e.endpoint_id for e in result.endpoints if e.site.name == 'tl.atomic_add_ret_elem_op'}
    final = result.endpoints[-1].endpoint_id
    readers = [c for c in report['ordinary']['candidates'] if c['kind'] == 'RAW' and c['target'] == final]
    assert {c['source'] for c in readers} == atomics and len(atomics) == 2
    siblings = [c for c in report['ordinary']['candidates'] if c['source'] in atomics and c['target'] in atomics]
    assert siblings and all(c['ordering'] is None for c in siblings)


def test_partial_thread_issue_frontier_keeps_unmodified_threads():
    tvm, t = native()
    tx = t.Var('tx', 'int32'); a = t.decl_buffer((3,), 'float32')
    thread = t.IterVar(tvm.ir.Range(0, 8), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    stmt = t.AttrStmt(thread, 'thread_extent', 8, t.SeqStmt([t.Evaluate(a[0]),
        t.IfThenElse(tx < 4, t.Evaluate(a[1]), None), t.Evaluate(a[2])]))
    _, result, _ = run(stmt)
    first, middle, last = (e.endpoint_id for e in result.endpoints)
    bypass = next(r for r in result.relations if r.source == first and r.target == last)
    via = next(r for r in result.relations if r.source == middle and r.target == last)
    assert bypass.conditions[0]['participants']['bounds'] == [[4, 8]]
    assert via.conditions[0]['participants']['bounds'] == [[0, 4]]


def test_symbolic_trip_loop_retains_zero_iteration_issue_path():
    _, t = native()
    k, n = t.Var('k', 'int32'), t.Var('n', 'int32'); a = t.decl_buffer((3,), 'float32')
    stmt = t.SeqStmt([t.Evaluate(a[0]), t.For(k, 0, n, t.ForKind.SERIAL, t.Evaluate(a[1])), t.Evaluate(a[2])])
    _, result, report = run(stmt)
    first, _, last = (e.endpoint_id for e in result.endpoints)
    bypass = next(r for r in result.relations if r.source == first and r.target == last)
    assert bypass.conditions[0]['choices']['arms'][0][1] is False
    assert report['ordinary']['loops'][0]['entry_condition']['meaning'].startswith('trip_count > 0')

import pytest
from conftest import needs_tilelang
from test_operation_work import native
from test_operation_work import region
from test_dependency_ordinary import run

pytestmark = needs_tilelang


def test_full_tile_write_contains_affine_element_reads():
    tvm, t = native()
    i, j = t.Var('i', 'int32'), t.Var('j', 'int32')
    a = t.decl_buffer((2048,), 'float32', scope='local.fragment')
    fill = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.fill'), region(a), t.FloatImm('float32', 1)))
    reads = t.For(i, 0, 128, t.ForKind.PARALLEL,
        t.For(j, 0, 16, t.ForKind.PARALLEL, t.Evaluate(a[16*i+j])))
    _, result, report = run(t.SeqStmt([fill, reads]))
    candidates = [c for c in report['ordinary']['candidates'] if c['kind'] == 'RAW']
    assert candidates and all(c['geometry'] == 'contained' for c in candidates)
    assert all(c['event_projection'] == 'emitted' for c in candidates)
    constraints = [r for r in result.relations if r.kind == 'RAW' and r.provenance != 'expression_operand_value']
    assert constraints and all(r.iteration_scope == 'scope_boundary' for r in constraints)
    assert [s['execution'] for s in constraints[0].boundaries] == ['parallel_element', 'parallel_element']


@pytest.mark.parametrize('loop_kind', ['SERIAL', 'PARALLEL'])
@pytest.mark.parametrize('name', ['tl.tileop.copy', 'tl.tileop.async_copy', 'tl.tileop.tma_copy'])
def test_copy_at_loop_boundary_has_data_completion_not_a_wait_witness(loop_kind, name):
    tvm, t = native()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((4,), 'float32'); s = t.decl_buffer((4,), 'float32', scope='shared')
    copy = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get(name), region(a), region(s)))
    _, result, report = run(t.SeqStmt([t.For(k, 0, 4, getattr(t.ForKind, loop_kind), copy), t.Evaluate(s[0])]))
    raw = [r for r in result.relations if r.kind == 'RAW' and r.iteration_scope == 'scope_boundary']
    assert raw and all((r.source_point, r.target_point) == ('completion', 'start') for r in raw)
    assert all(r.conditions[0]['source_event_basis'] == 'copy_transfer_complete' for r in raw)
    assert all(r.conditions[0]['synchronization_validation'] == 'not_assessed' for r in raw)
    assert all(r.conditions[0]['observed_compiler_sync'] is False for r in raw)
    assert not any(c.get('projection_reason') == 'scope_async_completion_unresolved' for c in report['ordinary']['candidates'])


@pytest.mark.parametrize('name', ['tl.tileop.copy', 'tl.tileop.async_copy', 'tl.tileop.tma_copy'])
@pytest.mark.parametrize('kind', ['RAW', 'WAR', 'WAW'])
def test_copy_target_at_loop_exit_needs_start_not_target_completion(name, kind):
    tvm, t = native()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((4,), 'float32', name='A', scope='local')
    b = t.decl_buffer((4,), 'float32', name='B', scope='local')
    use = t.Evaluate(a[k]) if kind == 'WAR' else t.BufferStore(a, t.FloatImm('float32', 1), [k])
    src, dst = (a, b) if kind == 'RAW' else (b, a)
    copy = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get(name), region(src), region(dst)))
    _, result, _ = run(t.SeqStmt([t.For(k, 0, 4, t.ForKind.SERIAL, use), copy]))
    relations = [r for r in result.relations if r.kind == kind and r.iteration_scope == 'scope_boundary']
    assert relations and all(r.target_point == 'start' for r in relations)
    assert all(r.conditions[0]['target_event_basis'] == 'copy_operation_start' for r in relations)
    assert all(r.source_point == 'completion' for r in relations)


@pytest.mark.parametrize('name', ['tl.tileop.copy', 'tl.tileop.async_copy', 'tl.tileop.tma_copy'])
def test_copy_read_is_complete_before_source_is_overwritten(name):
    tvm, t = native()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((4,), 'float32', name='A', scope='local')
    b = t.decl_buffer((4,), 'float32', name='B', scope='local')
    copy = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get(name), region(a), region(b)))
    writes = t.For(k, 0, 4, t.ForKind.SERIAL, t.BufferStore(a, t.FloatImm('float32', 1), [k]))
    _, result, _ = run(t.SeqStmt([copy, writes]))
    relations = [r for r in result.relations if r.kind == 'WAR' and r.iteration_scope == 'scope_boundary']
    assert relations and all(r.conditions[0]['source_completion_scope'] == 'whole_operation' for r in relations)


def test_disjoint_copy_and_loop_only_keep_issue_order():
    tvm, t = native()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((4,), 'float32', name='A', scope='local')
    b = t.decl_buffer((4,), 'float32', name='B', scope='local')
    c = t.decl_buffer((4,), 'float32', name='C', scope='local')
    copy = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.async_copy'), region(a), region(b)))
    _, result, _ = run(t.SeqStmt([copy, t.For(k, 0, 4, t.ForKind.SERIAL, t.Evaluate(c[k]))]))
    assert not any(r.kind in ('RAW', 'WAR', 'WAW') for r in result.relations)
    assert any(r.kind == 'issue_order' for r in result.relations)
    assert all(r.source_point == r.target_point == 'issue' for r in result.relations)


def test_copy_to_copy_uses_transfer_completion_and_target_start():
    tvm, t = native()
    k = t.Var('k', 'int32')
    a, b, c = [t.decl_buffer((4,), 'float32', name=n, scope='local') for n in ('A', 'B', 'C')]
    first = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.async_copy'), region(a), region(b)))
    second = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.copy'), region(b), region(c)))
    _, result, _ = run(t.SeqStmt([first, t.For(k, 0, 4, t.ForKind.SERIAL, second)]))
    raw = [r for r in result.relations if r.kind == 'RAW' and r.iteration_scope == 'scope_boundary']
    assert raw and all(r.conditions[0]['source_event_basis'] == 'copy_transfer_complete' and
                      r.conditions[0]['target_event_basis'] == 'copy_operation_start' for r in raw)


def test_pipeline_metadata_does_not_turn_copy_completion_into_submission():
    tvm, t = native()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((4,), 'float32', name='A')
    b = t.decl_buffer((4,), 'float32', name='B', scope='shared')
    copy = t.Evaluate(t.Call('handle', tvm.ir.Op.get('tl.tileop.copy'), [region(a), region(b)],
                            annotations={'coalesced_width': t.IntImm('int32', 4)}))
    loop = t.For(k, 0, 4, t.ForKind.SERIAL, copy,
                 annotations={'tl_pipelined_num_stages': t.IntImm('int32', 3)})
    _, result, _ = run(t.SeqStmt([loop, t.Evaluate(b[0])]))
    raw = [r for r in result.relations if r.kind == 'RAW' and r.iteration_scope == 'scope_boundary']
    assert raw and all(r.source_point == 'completion' for r in raw)
    assert all(r.conditions[0]['constraint_basis'] == 'required_data_order' for r in raw)


def test_copy_completion_is_not_promoted_by_explicit_cta_sync():
    tvm, t = native()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((4,), 'float32', name='A')
    b = t.decl_buffer((4,), 'float32', name='B', scope='shared')
    copy = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.async_copy'), region(a), region(b)))
    sync = t.Evaluate(t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared'))
    _, result, _ = run(t.SeqStmt([copy, sync, t.For(k, 0, 4, t.ForKind.SERIAL, t.Evaluate(b[k]))]))
    assert not any(i.code == 'synchronization_projection_pending' for i in result.issues)
    copy_id = next(e.endpoint_id for e in result.endpoints if e.site.name == 'tl.tileop.async_copy')
    assert not any(r.source == copy_id and r.provenance == 'cta_sync_memory_release' for r in result.relations)
    assert any(r.kind == 'synchronization' for r in result.relations)


def test_scalar_binding_def_use_without_workload_or_physical_memory():
    _, t = native()
    a = t.decl_buffer((1,), 'float32', scope='local')
    b = t.decl_buffer((1,), 'float32', scope='local')
    v = t.Var('v', 'float32')
    stmt = t.SeqStmt([t.Bind(v, a[0]), t.BufferStore(b, v * 2, [0])])
    structure, result, report = run(stmt)
    assert not any(s.kind.startswith('scalar_') for s in structure.operation_sites)
    accesses = report['scalar_accesses']
    assert {a['mode'] for a in accesses} == {'read', 'write'}
    assert len({a['instance'] for a in accesses}) == 1
    write = next(a['endpoint'] for a in accesses if a['mode'] == 'write')
    read = next(a['endpoint'] for a in accesses if a['mode'] == 'read')
    assert any(r.source == write and r.target == read and r.kind == 'RAW' for r in result.relations)
    assert not any(i.code == 'scalar_definition_flow_pending' for i in result.issues)


def test_loop_local_binding_has_no_storage_reuse_carries():
    _, t = native()
    k = t.Var('k', 'int32'); v = t.Var('v', 'float32')
    a = t.decl_buffer((8,), 'float32', scope='local')
    stmt = t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([t.Bind(v, a[k]), t.Evaluate(v * 2)]))
    _, result, report = run(stmt)
    logical = {a['endpoint'] for a in report['scalar_accesses']}
    assert any(r.kind == 'RAW' and r.source in logical and r.target in logical for r in result.relations)
    assert not any(c['iteration_scope'] == 'relative' and (c['source'] in logical or c['target'] in logical)
                   for c in report['ordinary']['candidates'])


def test_outer_scalar_binding_feeds_inner_loop_and_shadow_names_do_not_alias():
    _, t = native()
    k = t.Var('k', 'int32'); outer = t.Var('v', 'float32'); inner = t.Var('v', 'float32')
    a = t.decl_buffer((2,), 'float32', scope='local')
    stmt = t.SeqStmt([t.Bind(outer, a[0]),
        t.For(k, 0, 4, t.ForKind.SERIAL, t.SeqStmt([t.Bind(inner, outer * 2), t.Evaluate(inner + outer)])),
        t.Evaluate(outer)])
    _, result, report = run(stmt)
    assert len({a['instance'] for a in report['scalar_accesses']}) == 2
    assert any(r.iteration_scope == 'scope_boundary' and r.kind == 'RAW' for r in result.relations)


def test_whole_loop_keeps_intermediate_read_for_outside_war():
    _, t = native()
    k = t.Var('k', 'int32'); a = t.decl_buffer((8,), 'float32', scope='local')
    stmt = t.SeqStmt([t.For(k, 0, 4, t.ForKind.SERIAL, t.SeqStmt([
        t.Evaluate(a[k]), t.BufferStore(a, t.FloatImm('float32', 1), [k])])),
        t.BufferStore(a, t.FloatImm('float32', 2), [1])])
    _, result, report = run(stmt)
    assert any(r.kind == 'WAR' and r.iteration_scope == 'scope_boundary' for r in result.relations)
    assert report['ordinary']['loops'][0]['export'] == 'whole_loop_may_accesses_not_final_versions'


def test_cross_loop_shared_waw_is_reported_not_emitted():
    tvm, t = native()
    k, tx = t.Var('k', 'int32'), t.Var('tx', 'int32')
    a = t.decl_buffer((512,), 'float32', scope='shared')
    thread = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    stmt = t.AttrStmt(thread, 'thread_extent', 64, t.SeqStmt([
        t.For(k, 0, 4, t.ForKind.SERIAL, t.BufferStore(a, t.FloatImm('float32', 1), [k*64+tx])),
        t.BufferStore(a, t.FloatImm('float32', 2), [128 + (tx+1) % 64])]))
    _, result, report = run(stmt)
    assert any(i.code == 'cross_loop_shared_waw_deferred' for i in result.issues)
    assert not any(r.kind == 'WAW' and r.iteration_scope == 'scope_boundary' for r in result.relations)


def test_zero_trip_loop_produces_no_data_dependencies():
    _, t = native()
    k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32', scope='local')
    _, result, _ = run(t.SeqStmt([t.For(k, 0, 0, t.ForKind.SERIAL,
        t.BufferStore(a, t.FloatImm('float32', 1), [0])), t.Evaluate(a[0])]))
    assert not any(r.kind == 'RAW' and r.provenance != 'expression_operand_value' for r in result.relations)


def test_scalar_address_use_is_connected_and_control_use_is_diagnosed():
    _, t = native()
    v = t.Var('index', 'int32'); a = t.decl_buffer((1,), 'int32', scope='local')
    b = t.decl_buffer((8,), 'float32', scope='local')
    stmt = t.SeqStmt([t.Bind(v, a[0]), t.BufferStore(b, t.FloatImm('float32', 1), [v]),
        t.IfThenElse(v > 0, t.Evaluate(b[0]), None)])
    _, result, report = run(stmt)
    assert any(e.site.kind == 'scalar_use' and e.site.expression_path[0] == 'index:0' for e in result.endpoints)
    assert any(i.code == 'scalar_control_use_pending' for i in result.issues)
    assert any(r.kind == 'RAW' and r.provenance == 'ordinary_data_constraint' for r in result.relations)


def test_var_only_lazy_arm_is_not_an_unconditional_value_read():
    _, t = native()
    v, p = t.Var('v', 'float32'), t.Var('p', 'bool')
    a = t.decl_buffer((1,), 'float32', scope='local')
    expr = t.call_intrin('float32', 'tirx.if_then_else', p, v, t.FloatImm('float32', 0))
    _, result, report = run(t.SeqStmt([t.Bind(v, a[0]), t.Evaluate(expr)]))
    use = next(e for e in result.endpoints if e.site.kind == 'scalar_use')
    assert use.site.guards and use.site.guards[0].kind == 'lazy_branch'
    assert not any(r.kind == 'RAW' and r.target == use.endpoint_id and r.interpretation == 'precise'
                   for r in result.relations)
    assert any(r.kind == 'RAW' and r.target == use.endpoint_id and r.interpretation == 'conservative'
               for r in result.relations)
    assert not any(i.code == 'operation_guard_retained' for i in result.issues)
    assert report['ordinary']['expression_reads']['policy'] == 'pure_lazy_may_read_union'


def test_annotation_scalar_reference_is_not_an_executed_read():
    tvm, t = native()
    v = t.Var('v', 'int32')
    call = t.Call('float32', tvm.ir.Op.get('tirx.exp'), [t.FloatImm('float32', 1)], annotations={'metadata': v})
    _, result, report = run(t.SeqStmt([t.Bind(v, t.IntImm('int32', 7)), t.Evaluate(call)]))
    assert not any(a['mode'] == 'read' for a in report['scalar_accesses'])

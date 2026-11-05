"""Shared structure operands and independently bound logical workload."""
import json
import pytest
from conftest import needs_tilelang
from test_operation_work import native, region, run, amounts, assert_detached
from test_tile_operation_work import tile_call
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, structure_report
from tilesight_for_tilelang.semantics.workload import extract_operation_work, operation_work_report

pytestmark = needs_tilelang


def test_unit_axes_do_not_block_declared_copy_work():
    _, t = native()
    a = t.decl_buffer((128, 64), 'float16')
    b = t.decl_buffer((4, 128, 64), 'float16', scope='shared')
    s, r = run(tile_call('tl.tileop.copy', region(a), region(b, [1, 128, 64])))
    assert not r.operations[0].diagnostics
    assert [q.formula for q in r.operations[0].quantities] == [16384, 16384]
    assert len(s.operation_sites[0].accesses[1].extents) == 3
    report = structure_report(s)
    assert report['summary']['workload'] == 'not_analyzed'
    assert report['operation_sites'][0]['accesses'][1]['form'] == 'tile_region'
    assert_detached(report)
    json.dumps(report)


def test_shared_storage_distinct_views_and_same_named_storage():
    _, t = native()
    a = t.decl_buffer((8,), 'float32', name='same')
    view = t.decl_buffer((2, 4), 'float32', name='same', data=a.data, strides=[4, 1], elem_offset=2)
    other = t.decl_buffer((8,), 'float32', name='same')
    s = analyze_structure(t.SeqStmt([tile_call('tl.tileop.copy', region(a), region(view)),
                                    tile_call('tl.tileop.copy', region(a), region(other))]))
    left, right = s.operation_sites[0].accesses
    assert left.storage_ref == right.storage_ref and left.view_ref != right.view_ref
    assert right.layout == 'explicit_strides' and int(right.element_offset) == 2
    assert s.operation_sites[1].accesses[1].storage_ref != left.storage_ref


def test_loop_coordinates_preserved_and_work_queries_only_extents():
    tvm, t = native()
    k = t.Var('k', 'int32'); a = t.decl_buffer((128,), 'float32')
    flags = t.decl_buffer((1,), 'int32')
    raw = t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.region'), a[k * 8 + flags[0]], 1, 8)
    s, r = run(t.For(k, 0, 8, t.ForKind.SERIAL, tile_call('tl.tileop.copy', raw, raw)))
    assert 'k' in str(s.operation_sites[0].accesses[0].offsets[0])
    assert not r.operations[0].diagnostics
    assert all(q.request.child_path[-1] == 'arg:2' for q in r.queries.results)
    assert [q.formula for q in r.operations[0].quantities] == [32, 32]


@pytest.mark.parametrize('name,args,category', [
    ('tl.loop_break', (), 'control'),
    ('tl.ptx_cp_async_barrier_noinc', (0,), 'synchronization'),
    ('tl.create_tma_descriptor', (0, 1, 0, 8, 1, 8, 1, 0, 0, 0, 0), 'descriptor')])
def test_metadata_and_events_do_not_invent_arithmetic(name, args, category):
    _, r = run(tile_call(name, *args))
    assert len(r.operations) == 1 and r.operations[0].family == category
    assert not r.operations[0].quantities and not r.operations[0].diagnostics
    assert dict(r.operations[0].attributes)['execution_semantics'] == 'not_evaluated'


@pytest.mark.parametrize('return_prev', [False, True])
def test_scalar_atomic_rmw_does_not_read_pointer_or_double_count_return(return_prev):
    tvm, t = native()
    dst = t.decl_buffer((8,), 'float32'); out = t.decl_buffer((1,), 'float32')
    ptr = t.call_intrin('handle', tvm.ir.Op.get('tl.access_ptr'), dst[3], 8, 3)
    name = 'tl.atomic_add_ret_elem_op' if return_prev else 'tl.atomic_add_elem_op'
    call = t.call_intrin('float32' if return_prev else 'handle', tvm.ir.Op.get(name), ptr, t.FloatImm('float32', 2))
    stmt = t.BufferStore(out, call, [0]) if return_prev else t.Evaluate(call)
    s, r = run(stmt)
    atom = next(o for o in r.operations if o.family == 'atomic_scalar')
    assert [q.formula for q in atom.quantities] == [1, 4, 4]
    assert not atom.diagnostics and not amounts(r, 'read_bytes')
    assert s.operation_sites[0].accesses[0].form == 'linear_span'


def test_tile_atomic_source_and_destination_reads_are_distinct():
    _, t = native()
    a = t.decl_buffer((4, 8), 'float32', scope='shared')
    b = t.decl_buffer((1, 4, 1, 8), 'float32')
    _, r = run(tile_call('tl.tileop.atomicadd', region(a), region(b)))
    assert [q.formula for q in amounts(r, 'declared_read_bytes')] == [128, 128]
    assert amounts(r, 'declared_write_bytes')[0].formula == 128
    assert amounts(r, 'atomic_update_count')[0].formula == 32
    assert not r.operations[0].diagnostics


@pytest.mark.parametrize('length,combines', [(0, 0), (1, 0), (8, 14)])
def test_scan_logical_combinations(length, combines):
    _, t = native()
    a = t.decl_buffer((2, length), 'float32', scope='shared')
    _, r = run(tile_call('tl.tileop.cumsum', region(a), region(a), 1, False))
    assert amounts(r, 'combine_count')[0].formula == combines
    assert amounts(r, 'flops')[0].formula == combines
    from tilesight_for_tilelang.semantics.workload.scan_cost import segmented_scan_adds
    assert amounts(r, 'implementation_add_count')[0].formula == 2 * segmented_scan_adds(length)
    assert not r.operations[0].diagnostics


def test_rng_and_external_are_not_guessed_flops():
    tvm, t = native()
    _, r = run(t.SeqStmt([tile_call('tl.rng_init', 1, 0, 0, 'curandStatePhilox4_32_10_t'),
        t.Evaluate(t.call_intrin('float32', tvm.ir.Op.get('tl.rng_rand_float'), 'uniform')),
        t.Evaluate(t.call_extern('handle', 'fp8_unknown_helper'))]))
    assert amounts(r, 'random_sample_count')[0].formula == 1
    assert amounts(r, 'rng_initialization_count')[0].formula == 1
    assert not amounts(r, 'flops')
    assert r.operations[-1].diagnostics == ('external_implementation_unavailable',)
    assert_detached(operation_work_report(r))


def test_allreduce_missing_participant_scope_is_not_assumed_to_be_one_warp():
    tvm, t = native()
    a = t.decl_buffer((1,), 'float32'); b = t.decl_buffer((1,), 'float32')
    tx = t.Var('tx', 'int32')
    _, r = run(tile_call('tirx.tvm_thread_allreduce', 1, a[0], True, b[0], tx))
    op = next(o for o in r.operations if o.family == 'allreduce')
    assert 'allreduce_participants_unresolved' in op.diagnostics
    assert 'allreduce_reducer_unavailable' in op.diagnostics
    assert amounts(r, 'combine_count')[0].formula is None
    assert [q.formula for q in amounts(r, 'read_bytes')] == [4]


@pytest.mark.parametrize('literal', [True, False])
def test_allreduce_literal_schema_and_group_not_thread_basis(literal):
    tvm, t = native()
    a = t.decl_buffer((1,), 'float32'); b = t.decl_buffer((1,), 'float32')
    tx = t.Var('tx', 'int32'); size = t.Var('size', 'int32')
    lhs, rhs = t.Var('lhs', 'float32'), t.Var('rhs', 'float32')
    reducer = t.CommReducer([lhs], [rhs], [lhs + rhs], [t.const(0, 'float32')])
    axis = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    call = tile_call('tirx.tvm_thread_allreduce', 1 if literal else size, a[0], True, b[0], tx)
    s, r = run(t.AttrStmt(axis, 'thread_extent', 32,
        t.AttrStmt(reducer, 'reduce_scope', 0, t.SeqStmt([t.Bind(size, 1), call]))))
    op = next(o for o in r.operations if o.family == 'allreduce')
    if literal:
        assert not op.diagnostics
        q = amounts(r, 'combine_count')[0]
        assert q.formula == 31 and q.basis == 'collective_group'
        assert [q.formula for q in amounts(r, 'declared_write_bytes')] == [4]
    else:
        assert op.diagnostics == ('allreduce_schema_unavailable',)
        assert not op.quantities


@pytest.mark.parametrize('group_filter,expected', [(False, 4), (True, 2)])
def test_allreduce_counts_independent_groups_from_thread_axes(group_filter, expected):
    tvm, t = native()
    from tilesight_for_tilelang.semantics.workload.binding import bind_source_work
    from tilesight_for_tilelang.semantics.workload.projection import project_instance_work
    from tilesight_for_tilelang.semantics.scheduling_plan.instance_inputs import InstanceInput
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    a = t.decl_buffer((1,), 'float32', scope='local')
    b = t.decl_buffer((1,), 'float32', scope='local')
    tx, ty = t.Var('tx','int32'), t.Var('ty','int32')
    x = t.IterVar(tvm.ir.Range(0,32),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    y = t.IterVar(tvm.ir.Range(0,4),ty,t.IterVar.ThreadIndex,'threadIdx.y')
    lhs, rhs = t.Var('lhs','float32'), t.Var('rhs','float32')
    reducer = t.CommReducer([lhs],[rhs],[lhs+rhs],[t.const(0,'float32')])
    call = tile_call('tirx.tvm_thread_allreduce',1,a[0],True,b[0],tx)
    body = t.IfThenElse(ty < 2,call,None) if group_filter else call
    s,r = run(t.AttrStmt(y,'thread_extent',4,t.AttrStmt(x,'thread_extent',32,
        t.AttrStmt(reducer,'reduce_scope',0,body))))
    op = next(o for o in r.operations if o.family == 'allreduce')
    assert not op.diagnostics
    assert dict(op.attributes)['collective_group_count'] == expected
    bound = bind_source_work(s,r)
    work = next(o for o in bound.operations if o.fact.family == 'allreduce')
    nodes = {n.occurrence:n for n in walk_structure(s.normalized_root)}
    participant = nodes[op.occurrence].context.participants
    row, = project_instance_work(bound,(InstanceInput('i',work.source_id,(),(1,1),participant),))
    assert next(q.value for q in row.quantities if q.metric == 'combine_count') == expected*31


def test_allreduce_mixed_dtype_tuple_does_not_bind_one_dtype():
    tvm,t = native()
    tx = t.Var('tx','int32')
    x = t.IterVar(tvm.ir.Range(0,32),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    left = [t.Var('lf','float32'),t.Var('li','int32')]
    right = [t.Var('rf','float32'),t.Var('ri','int32')]
    reducer = t.CommReducer(left,right,[a+b for a,b in zip(left,right)],
                            [t.const(0,'float32'),t.const(0,'int32')])
    f,i = t.decl_buffer((1,),'float32',scope='local'),t.decl_buffer((1,),'int32',scope='local')
    call = tile_call('tirx.tvm_thread_allreduce',2,f[0],i[0],True,f[0],i[0],tx)
    _,r = run(t.AttrStmt(x,'thread_extent',32,t.AttrStmt(reducer,'reduce_scope',0,call)))
    op = next(o for o in r.operations if o.family == 'allreduce')
    assert 'allreduce_homogeneous_primitive_unavailable' in op.diagnostics
    assert dict(op.attributes)['reducer'] is None


def test_symbolic_extent_formula_survives_unverified_nonnegativity():
    _, t = native()
    n = t.Var('n', 'int32'); a = t.decl_buffer((64,), 'float32')
    _, r = run(tile_call('tl.tileop.copy', region(a, [n]), region(a, [8])))
    q = amounts(r, 'declared_read_bytes')[0]
    assert q.formula is not None and q.availability == 'unresolved'
    assert amounts(r, 'declared_write_bytes')[0].formula == 32


def test_store_predicate_is_retained_in_shared_access_report():
    _, t = native()
    a = t.decl_buffer((4,), 'float32'); p = t.Var('p', 'bool')
    s = analyze_structure(t.BufferStore(a, t.FloatImm('float32', 1), [0], predicate=p))
    site = s.operation_sites[-1]
    assert site.accesses[0].predicate.same_as(p)
    assert structure_report(s)['operation_sites'][-1]['accesses'][0]['predicate']['expression'] == 'p'


@pytest.mark.parametrize('target_kind', ['scalar', 'vector', 'unknown'])
def test_allreduce_subgroup_and_output_diagnostics(target_kind):
    tvm, t = native()
    a = t.decl_buffer((4,), 'float32'); tx = t.Var('tx', 'int32')
    axis = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    lhs, rhs = t.Var('lhs', 'float32'), t.Var('rhs', 'float32')
    reducer = t.CommReducer([lhs], [rhs], [lhs + rhs], [t.const(0, 'float32')])
    target = a[0] if target_kind == 'scalar' else t.BufferLoad(a, [t.Ramp(0, 1, 4)]) if target_kind == 'vector' else t.Var('ptr', 'handle')
    call = tile_call('tirx.tvm_thread_allreduce', 1, a[0], True, target, tx)
    _, r = run(t.AttrStmt(axis, 'thread_extent', 32,
        t.AttrStmt(reducer, 'reduce_scope', 0, t.IfThenElse(tx < 16, call, None))))
    op = next(o for o in r.operations if o.family == 'allreduce')
    assert 'allreduce_participants_unresolved' in op.diagnostics
    q = amounts(r, 'declared_write_bytes')[0]
    assert q.availability == ('exact_numeric' if target_kind == 'scalar' else 'unresolved')
    if target_kind != 'scalar': assert any(d.startswith('allreduce_output_') for d in op.diagnostics)


def test_access_pointer_intent_and_linear_span_are_not_tensor_reads():
    tvm, t = native()
    a = t.decl_buffer((64,), 'float32')
    s, r = run(tile_call('tl.access_ptr', a[3], 8, 3))
    access = s.operation_sites[0].accesses[0]
    assert access.form == 'linear_span' and int(access.extents[0]) == 8
    assert int(access.access_mask) == 3 and not r.operations[0].quantities

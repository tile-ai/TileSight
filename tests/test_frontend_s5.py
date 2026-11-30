"""S5 quantitative invariants, not merely report completion."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, stores
from test_frontend_s4 import run
from tilesight_for_tilelang.frontend.work import bind_work, integrate_profile
from tilesight_for_tilelang.frontend.work.integrate import Integrator, number
from tilesight_for_tilelang.frontend.pipeline import validate

pytestmark = needs_tilelang


def bind(body, buffers=(), **kwargs):
    source = run(body, buffers, **kwargs)
    module = bind_work(source)
    module.stages['S5'] = dict(status='completed')
    assert not validate(module)
    assert all(o.work == {'disposition': 'unvisited'} for o in source.operations.values())
    assert module.contexts is source.contexts and module.selections is source.selections
    return module


def profile(module, op=None, metric='write_bytes'):
    op = op or stores(module)[-1]
    return next(module.work_profiles[r] for r in op.work['profile_refs'] if module.work_profiles[r]['quantity']['metric'] == metric)


def test_unknown_data_does_not_block_memory_width_or_address_events():
    _, t = api()
    src, dst = t.decl_buffer((16,), 'float32', name='src'), t.decl_buffer((16,), 'float32', name='dst')
    i = t.Var('i', 'int32')
    m = bind(t.For(i, 0, 16, t.ForKind.SERIAL, t.BufferStore(dst, src[i], [i])), (src, dst))
    assert number(profile(m)['total'].value) == 64
    assert all(o.work['disposition'] == 'dependency_only' for o in m.operations.values() if o.semantics['kind'] == 'address')


def test_representative_first_branch_not_reclipped_by_source_guard():
    _, t = api()
    k = t.Var('k', 'int32')
    dst = t.decl_buffer((8,), 'int32', name='dst')
    m = bind(t.For(k, 0, 8, t.ForKind.SERIAL, t.IfThenElse(k < 2, t.BufferStore(dst, 1, [k]), None)), (dst,))
    p = profile(m)
    assert number(p['total'].value) == 32
    view = next(iter(p['axis_views'].values()))
    assert view['mean']['value'] == dict(numerator=4, denominator=1)
    assert p['source_guards_provenance_only'] and not p['effective_guard_refs']


def test_nested_counts_do_not_multiply_outer_only_work_by_inner_extent():
    _, t = api()
    k, j = t.Var('k', 'int32'), t.Var('j', 'int32')
    a, b = t.decl_buffer((8,), 'int32', name='a'), t.decl_buffer((64,), 'int32', name='b')
    body = t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([t.BufferStore(a, 1, [k]),
        t.For(j, 0, k + 1, t.ForKind.SERIAL, t.BufferStore(b, 2, [j]))]))
    m = bind(body, (a, b))
    assert number(profile(m, stores(m)[0])['total'].value) == 32
    assert number(profile(m, stores(m)[1])['total'].value) == 144


def test_unknown_outer_extent_keeps_inner_per_round_and_nonempty_mean_condition():
    _, t = api()
    n, k, j = t.Var('n', 'int32'), t.Var('k', 'int32'), t.Var('j', 'int32')
    out = t.decl_buffer((64,), 'int32', name='out')
    m = bind(t.For(k, 0, n, t.ForKind.SERIAL,
        t.For(j, 0, 64, t.ForKind.SERIAL, t.BufferStore(out, 1, [j]))), (out,))
    p = profile(m)
    view = p['axis_views'][p['temporal_axis_ids'][0]]
    assert number(view['per_round'].value) == 256
    assert view['mean']['state'] in ('conditional', 'unresolved')


def test_empty_domain_has_no_mean_division():
    _, t = api()
    k = t.Var('k', 'int32')
    out = t.decl_buffer((1,), 'int32', name='out')
    m = bind(t.For(k, 0, 0, t.ForKind.SERIAL, t.BufferStore(out, 1, [0])), (out,))
    assert not stores(m)
    assert all(o.work['disposition'] == 'inactive' for o in m.operations.values())
    from tilesight_for_tilelang.frontend.work.integrate import mean
    result = Integrator({'k': k}).run(t.const(4, 'int64'),
        [dict(axis_id='k', lower=t.const(0, 'int32'), extent=t.const(0, 'int32'))])
    assert number(result.value) == 0 and mean(result.value, 0)['state'] == 'empty'


def test_logical_tile_elements_not_multiplied_by_cta_threads():
    tvm, t = api()
    tx, i = t.Var('tx', 'int32'), t.Var('i', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    out = t.decl_buffer((128,), 'float32', name='out')
    m = bind(t.AttrStmt(iv, 'thread_extent', 32,
        t.For(i, 0, 128, t.ForKind.PARALLEL, t.BufferStore(out, t.const(1, 'float32'), [i]))), (out,))
    assert number(profile(m)['total'].value) == 512


def test_independent_vectorized_loop_is_per_thread_work():
    tvm, t = api()
    tx, i = t.Var('tx', 'int32'), t.Var('i', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    out = t.decl_buffer((128,), 'float32', name='out')
    m = bind(t.AttrStmt(iv, 'thread_extent', 32,
        t.For(i, 0, 4, t.ForKind.VECTORIZED, t.BufferStore(out, t.const(1, 'float32'), [tx * 4 + i]))), (out,))
    p = profile(m)
    assert number(p['total'].value) == 512 and not p['quantity']['covered_axis_ids']


def test_mixed_thread_logical_predicate_needs_mapping():
    tvm, t = api()
    tx, i = t.Var('tx', 'int32'), t.Var('i', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    out = t.decl_buffer((64,), 'int32', name='out')
    m = bind(t.AttrStmt(iv, 'thread_extent', 32, t.For(i, 0, 64, t.ForKind.PARALLEL,
        t.IfThenElse(tx < i, t.BufferStore(out, 1, [i]), None))), (out,))
    assert 'covered_thread_guard_needs_coordinate_mapping' in profile(m)['unresolved_fields']


def test_profile_slice_uses_original_nonuniform_integrand_without_query(monkeypatch):
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    out = t.decl_buffer((64,), 'uint8', name='out')
    m = bind(t.AttrStmt(iv, 'thread_extent', 64, t.BufferStore(out, t.const(1, 'uint8'), [tx])), (out,))
    p = profile(m)
    p['integrand'] = t.if_then_else(tx < 32, t.const(10, 'int64'), t.const(1, 'int64'))
    sid = p['domains'][0]['axis_id']
    from tilesight_for_tilelang.frontend.query import Query
    monkeypatch.setattr(Query, 'resolve', lambda *args, **kwargs: pytest.fail('integration reentered S3'))
    assert number(integrate_profile(m, p['profile_id'], {sid: (0, 32)}).value) == 320
    assert number(integrate_profile(m, p['profile_id'], {sid: (32, 64)}).value) == 32


def test_sparse_round_mean_uses_full_domain_and_bounded_integrator():
    _, t = api()
    k = t.Var('k', 'int64')
    domains = [dict(axis_id='k', lower=t.const(0, 'int64'), extent=t.const(8, 'int64'))]
    total = Integrator({'k': k}).run(t.if_then_else(k < 2, t.const(4, 'int64'), t.const(0, 'int64')), domains)
    from tilesight_for_tilelang.frontend.work.integrate import mean
    assert number(total.value) == 8 and mean(total.value, 8)['value'] == dict(numerator=1, denominator=1)
    huge = [dict(domains[0], extent=t.const(10**12, 'int64'))]
    result = Integrator({'k': k}, budget=16).run(t.const(4, 'int64'), huge)
    assert number(result.value) == 4 * 10**12 and result.stats['coordinate_visits'] == 0
    result = Integrator({'k': k}, budget=16).run(t.if_then_else(k % 3 == 0, t.const(4, 'int64'), t.const(0, 'int64')), huge)
    assert result.state == 'unresolved' and result.reason == 'integration_coordinate_budget'


@pytest.mark.parametrize('guard,expected', [('false', 0), ('half', 64)])
def test_store_effect_predicate_is_counted(guard, expected):
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    out = t.decl_buffer((32,), 'float32', name='out')
    pred = t.const(False, 'bool') if guard == 'false' else tx < 16
    m = bind(t.AttrStmt(iv, 'thread_extent', 32, t.BufferStore(out, t.const(1, 'float32'), [tx], predicate=pred)), (out,))
    assert number(profile(m)['total'].value) == expected


def test_vector_memory_uses_access_lanes():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    out = t.decl_buffer((128,), 'float32', name='out')
    m = bind(t.AttrStmt(iv, 'thread_extent', 32,
        t.BufferStore(out, t.Broadcast(t.const(1, 'float32'), 4), [t.Ramp(tx * 4, 1, 4)])), (out,))
    assert number(profile(m)['total'].value) == 512


def test_vector_effect_mask_is_local_gap_not_stage_failure():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    out = t.decl_buffer((128,), 'float32', name='out')
    index = t.Ramp(tx * 4, 1, 4)
    m = bind(t.AttrStmt(iv, 'thread_extent', 32,
        t.BufferStore(out, t.Broadcast(t.const(1, 'float32'), 4), [index], predicate=index < 2)), (out,))
    assert 'vector_effect_predicate_needs_lane_count' in profile(m)['unresolved_fields']


def test_logical_extent_depending_on_covered_thread_is_unresolved():
    tvm, t = api()
    tx, i = t.Var('tx', 'int32'), t.Var('i', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    out = t.decl_buffer((32,), 'int32', name='out')
    m = bind(t.AttrStmt(iv, 'thread_extent', 32,
        t.For(i, 0, tx + 1, t.ForKind.PARALLEL, t.BufferStore(out, 1, [i]))), (out,))
    assert 'covered_thread_coordinate_in_work_formula' in profile(m)['unresolved_fields']


def test_per_actor_temporal_domain_does_not_produce_inconsistent_mean():
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    out = t.decl_buffer((32,), 'int32', name='out')
    m = bind(t.AttrStmt(iv, 'thread_extent', 32,
        t.For(k, 0, tx + 1, t.ForKind.SERIAL, t.BufferStore(out, 1, [tx]))), (out,))
    p = profile(m)
    assert number(p['total'].value) == 2112
    assert next(iter(p['axis_views'].values()))['reason'] == 'round_domain_depends_on_integrated_spatial_axis'


def test_quadratic_sum_uses_wide_python_intermediate():
    _, t = api()
    k = t.Var('k', 'int64')
    n = 2_000_000
    result = Integrator({'k': k}).run(k * k,
        [dict(axis_id='k', lower=t.const(0, 'int64'), extent=t.const(n, 'int64'))])
    assert number(result.value) == (n - 1) * n * (2 * n - 1) // 6
    x = t.Var('x', 'int64')
    integrator = Integrator({'k': k, 'x': x})
    symbolic = integrator.run(x * k * k,
        [dict(axis_id='k', lower=t.const(0, 'int64'), extent=t.const(n, 'int64'))])
    assert number(integrator.substitute(symbolic.value, {'x': 1})) == (n - 1) * n * (2 * n - 1) // 6


@pytest.mark.parametrize('unknown_extent', [False, True])
def test_copy_ignores_unknown_offset_but_preserves_extent_precision(unknown_extent):
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    data = t.decl_buffer((128,), 'float32', name='data')
    out = t.decl_buffer((128,), 'float32', name='out', scope='shared')
    count = t.decl_buffer((1,), 'int32', name='count')
    extent = count[0] if unknown_extent else t.const(16, 'int32')
    offset = t.const(0, 'int32') if unknown_extent else count[0]
    src = t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.region'), data[offset], 1, extent)
    dst = t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.region'), out[0], 2, extent)
    m = bind(t.AttrStmt(iv, 'thread_extent', 32, t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.copy'), src, dst))), (data, count))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.tileop.copy')
    p = profile(m, op)
    if unknown_extent:
        assert p['total'].state == 'unresolved' and p['unresolved_fields']
    else:
        assert number(p['total'].value) == 64  # Whole tile, not 64 * 32 threads.


@pytest.mark.parametrize('name,expected', [('__vmaxu2', 64), ('__vcmpgtu2', 64), ('__umulhi', 32)])
def test_packed_integer_intrinsics_count_lanes(name, expected):
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = bind(t.AttrStmt(iv, 'thread_extent', 32, t.Evaluate(t.call_extern('uint32', name,
        t.const(0x10002, 'uint32'), t.const(0x30001, 'uint32')))))
    op = next(o for o in m.operations.values() if o.semantics.get('external_symbol') == name)
    p = profile(m, op, 'integer_ops')
    assert number(p['total'].value) == expected
    if name != '__umulhi':
        assert p['quantity']['resource_class_hint'] == 'packed_16x2'
    # Follow the real S5 quantity through the frozen event and S7 closure.
    from tilesight_for_tilelang.frontend.contracts import Fact
    from tilesight_for_tilelang.frontend.dependency.contracts import Event
    from tilesight_for_tilelang.frontend.assembly.operations import bind as assemble_work
    from test_frontend_s7_operation_mapping import sealed, close
    event = Event('packed-event', op.instance_id, op.source_id, op.execution_context_ref,
                  Fact.known({}), (), {}, tuple(op.work['profile_refs']))
    row, pending = assemble_work(sealed(m, event), event, ())
    assert not pending
    primitive = close(row).table.operations[0].primitive
    assert primitive.count == expected
    assert primitive.instruction_form == ('unsigned_max_16x2' if name == '__vmaxu2' else None)

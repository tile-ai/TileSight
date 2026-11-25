"""Timeout route's count, identity and serial-consumption contracts."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from tilesight_for_tilelang.frontend import analyze_s3
from tilesight_for_tilelang.frontend.coarse import build_model, enabled
from tilesight_for_tilelang.frontend.scenarios import select_scenarios
from tilesight_for_tilelang.frontend.work import bind_work
from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
from tilesight_for_tilelang.frontend.pipeline import validate

pytestmark = needs_tilelang


def source():
    tvm, t = api()
    tx, k, j = [t.Var(n, 'int32') for n in ('tx', 'k', 'j')]
    a = t.decl_buffer((32,), 'float32', name='A')
    # Literal false must still retain then; nested count is evaluated at k=3.
    body = t.For(k, 3, 4, t.ForKind.SERIAL, t.For(j, k+1, k+2, t.ForKind.SERIAL,
        t.IfThenElse(t.const(False), t.BufferStore(a, t.const(1., 'float32'), [tx]),
                     t.BufferStore(a, t.const(2., 'float32'), [tx]))))
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    return analyze_s3(t.PrimFunc([a.data], t.AttrStmt(iv, 'thread_extent', 32, body), buffer_map={a.data:a}))


def test_strict_then_nonzero_first_counts_and_common_serial_exit():
    original = source()
    m = build_model(original, timeout=.01, elapsed=.02)
    assert enabled(m) and original.model_revision == 0
    selected = [o for o in m.operations.values() if o.active and o.semantics['opcode'] == 'buffer_store']
    assert len(selected) == 1
    op = selected[0]
    assert int(op.participants.value['count'].value) == 32
    assert float(next(p.resolved_value.value for p in op.operands if p.operand_id.endswith('/value'))) == 1
    m.stages['S4'] = dict(status='coarse')
    m = bind_work(m)
    m.stages['S5'] = dict(status='completed')
    profile = m.work_profiles[m.operations[op.instance_id].work['profile_refs'][0]]
    assert int(profile['total'].value) == 4 * 5 * 32 * 4
    m = analyze_dependencies(m)
    assert all(r.execution_mode == 'sequence' for r in m.dependency_plan.regions.values())
    assert not validate(m)
    from tilesight_for_tilelang.frontend.assembly import assemble
    result = assemble(m)
    assert result.table is not None, result.requirements


def test_graph_transport_and_successful_worker_parity(tmp_path):
    from tilesight_for_tilelang.frontend.s4_deadline import dump, load
    from tilesight_for_tilelang.frontend.contracts import payload
    m = source()
    path = tmp_path / 'source.bin'
    dump(m, path)
    other = load(path)
    for e in other.expressions.values():
        if e.symbol_ref:
            assert e.raw.same_as(other.symbol_objects[e.symbol_ref])
    a = select_scenarios(m)
    b = select_scenarios(m, s4_timeout_seconds=60)
    # Timing is not part of the semantic contract.
    assert payload(a.operations) == payload(b.operations)
    assert payload(a.selections) == payload(b.selections)
    assert not validate(b)


def test_real_deadline_uses_original_model():
    m = select_scenarios(source(), s4_timeout_seconds=.000001)
    assert enabled(m)
    assert m.scenarios['scenario:0']['trigger'] == 'S4_timeout'


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf'), True])
def test_invalid_timeout(value):
    with pytest.raises(ValueError):
        select_scenarios(source(), s4_timeout_seconds=value)


def test_first_arm_geometry_not_old_merged_fact():
    tvm, t = api()
    n = t.Var('n', 'int32')
    a = t.decl_buffer((16,), 'float32', name='A')
    b = t.decl_buffer((16,), 'float32', name='B', scope='shared')
    region = lambda buf, mode: t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.region'), buf[0], mode, n)
    body = t.SeqStmt([t.IfThenElse(t.const(False), t.Bind(n, 4), t.Bind(n, 8)),
                     t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.copy'), region(a,1), region(b,2)))])
    m = analyze_s3(t.PrimFunc([a.data,b.data], body, buffer_map={a.data:a,b.data:b}))
    m = bind_work(build_model(m, timeout=1, elapsed=1))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.tileop.copy')
    assert [int(m.work_profiles[r]['total'].value) for r in op.work['profile_refs']] == [16,16]


def test_zero_loop_has_no_events_and_no_divisor():
    _, t = api()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((1,), 'float32', name='A')
    m = analyze_s3(t.PrimFunc([a.data], t.For(k,0,0,t.ForKind.SERIAL,t.BufferStore(a,1.,[0])), buffer_map={a.data:a}))
    m = analyze_dependencies(bind_work(build_model(m, timeout=1, elapsed=1)))
    assert not m.dependency_plan.regions
    m = analyze_s3(t.PrimFunc([a.data], t.While(t.const(False),t.BufferStore(a,1.,[0])), buffer_map={a.data:a}))
    m = analyze_dependencies(bind_work(build_model(m, timeout=1, elapsed=1)))
    assert not m.dependency_plan.regions


def test_physical_for_retains_thread_coordinate():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0,32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    a = t.decl_buffer((32,), 'int32', name='A')
    m = analyze_s3(t.PrimFunc([a.data], t.For(tx,0,32,t.ForKind.THREAD_BINDING,
        t.BufferStore(a,tx,[tx]), thread_binding=iv), buffer_map={a.data:a}))
    m = build_model(m, timeout=1, elapsed=1)
    op = next(o for o in m.operations.values() if o.active and o.semantics['opcode']=='buffer_store')
    assert int(op.participants.value['count'].value) == 32
    assert next(p.resolved_value.value for p in op.operands if p.operand_id.endswith('/value')).same_as(tx)
    assert m.contexts[op.execution_context_ref].axes[-1]['tag'] == 'threadIdx.x'


def test_timeout_entry_works_in_thread_and_worker_error_is_not_fallback():
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as pool:
        m = pool.submit(select_scenarios, source(), s4_timeout_seconds=.000001).result()
    assert enabled(m)
    broken = source()
    broken.nodes.clear()
    with pytest.raises(RuntimeError, match='S4 worker failed'):
        select_scenarios(broken, s4_timeout_seconds=30)


def test_coarse_gemm_keeps_tile_basis_and_while_reports_model():
    from test_frontend_gemm_work import gemm
    from test_frontend_collective_work import thread
    tvm, t = api()
    a = t.decl_buffer((64,128), 'float16', name='a', scope='shared')
    b = t.decl_buffer((32,128), 'float16', name='b', scope='shared')
    c = t.decl_buffer((64,32), 'float32', name='c', scope='local')
    tx, condition = t.Var('tx','int32'), t.Var('condition','bool')
    body = thread(tvm,t,tx,256,'threadIdx.x', t.While(condition,gemm(t,'tl.tileop.gemm',a,b,c)))
    source_model = analyze_s3(t.PrimFunc([condition],body))
    m = bind_work(build_model(source_model,timeout=1,elapsed=1))
    m.stages['S5'] = dict(status='completed')
    op = next(o for o in m.operations.values() if o.active and o.semantics['opcode']=='tl.tileop.gemm')
    values = [m.work_profiles[r] for r in op.work['profile_refs']]
    p = next(p for p in values if p['quantity']['metric']=='flops')
    assert int(p['total'].value) == 2 * (2*64*32*128)
    m = analyze_dependencies(m)
    assert list(m.dependency_plan.policy['loop_count_models'].values())[0]['count'] == 2
    assert not validate(m)


def test_coarse_never_enters_normal_queries_or_dependency_solver(monkeypatch):
    from tilesight_for_tilelang.frontend.query import Query
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    m = source()
    def forbidden(*a, **kw):
        raise AssertionError('ordinary inference must not run in the coarse route')
    monkeypatch.setattr(Query, 'resolve', forbidden)
    monkeypatch.setattr(Facts, '__init__', forbidden)
    result = analyze_dependencies(bind_work(build_model(m, timeout=1, elapsed=1)))
    assert result.dependency_plan.regions


def test_predicate_side_effect_keeps_its_argument_computation():
    tvm, t = api()
    from test_frontend_call_effects import ptr, intrin
    a = t.decl_buffer((1,), 'int32', name='A', scope='shared')
    x = t.Var('x', 'int32')
    call = intrin(t,'int32','tl.atomic_add_elem_op',ptr(t,a,3),x+2)
    m = analyze_s3(t.PrimFunc([x],t.IfThenElse(call>0,t.Evaluate(0),None)))
    m = build_model(m,timeout=1,elapsed=1)
    names = [o.semantics['opcode'] for o in m.operations.values() if o.active]
    assert 'tl.atomic_add_elem_op' in names and 'Add' in names
    assert 'GT' not in names

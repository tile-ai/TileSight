"""Hardware-reduction approximation: group counts, traffic and provenance."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind, profile
from test_frontend_call_effects import intrin
from tilesight_for_tilelang.frontend.work.integrate import number

pytestmark = needs_tilelang


def thread(tvm, t, var, extent, tag, body):
    iv = t.IterVar(tvm.ir.Range(0, extent), var, t.IterVar.ThreadIndex, tag)
    return t.AttrStmt(iv, 'thread_extent', extent, body)


@pytest.mark.parametrize('threads', [32, 128, 256])
@pytest.mark.parametrize('dtype', ['int32', 'float32'])
def test_warp_reduction_is_one_collective_per_warp_not_per_lane(threads, dtype):
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    src = t.decl_buffer((threads,), dtype, name='src')
    call = intrin(t, dtype, 'tl.warp_reduce_max', src[tx])
    m = bind(thread(tvm, t, tx, threads, 'threadIdx.x',
                    t.For(k, 0, 3, t.ForKind.SERIAL, t.Evaluate(call))), (src,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.warp_reduce_max')
    p = profile(m, op, 'warp_reduction_count')
    assert number(p['total'].value) == 3 * threads // 32
    assert len(op.work['profile_refs']) == 1
    assert p['quantity']['count_unit'] == 'warp_collectives'
    assert p['quantity']['basis'] == 'tile_invocation'
    assert p['assumptions'][0]['kind'] == 'hardware_reduction_assumed'
    reads = [p for p in m.work_profiles.values() if p['quantity']['metric'] == 'read_bytes']
    assert len(reads) == 1 and number(reads[0]['total'].value) == 3 * threads * 4
    assert not m.findings


@pytest.mark.parametrize('sparse', [False, True])
def test_warp_membership_checks_complete_warps_not_just_thread_count(sparse):
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    src = t.decl_buffer((64,), 'int32', name='src')
    call = intrin(t, 'int32', 'tl.warp_reduce_max', src[tx])
    guard = tx % 2 == 0 if sparse else tx >= 32
    m = bind(thread(tvm, t, tx, 64, 'threadIdx.x', t.IfThenElse(guard, t.Evaluate(call), None)), (src,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.warp_reduce_max')
    if sparse:
        assert op.work['unresolved_fields'] == ['collective_incomplete_warp']
    else:
        assert number(profile(m, op, 'warp_reduction_count')['total'].value) == 1
        assert not m.findings


def allreduce(size, groups=1, repeats=1, predicate=True, components=1, subset=False, complex_reducer=False):
    tvm, t = api()
    tx, ty, k = [t.Var(s, 'int32') for s in ('tx', 'ty', 'k')]
    src = [t.decl_buffer((size * groups,), 'float32', name='src' + str(i)) for i in range(components)]
    dst = [t.decl_buffer((1,), 'float32', name='dst' + str(i), scope='local') for i in range(components)]
    lhs = [t.Var('lhs' + str(i), 'float32') for i in range(components)]
    rhs = [t.Var('rhs' + str(i), 'float32') for i in range(components)]
    results = [a + b if i == 0 else t.max(a, b) for i, (a, b) in enumerate(zip(lhs, rhs))]
    if complex_reducer:
        results[0] = lhs[0] + rhs[0] * 2
    reducer = t.CommReducer(lhs, rhs, results, [t.const(0, 'float32')] * components)
    pred = src[0][tx + ty * size] > 0 if predicate == 'unknown' else t.const(predicate, 'bool')
    call = t.tvm_thread_allreduce(t.const(components, 'uint32'),
        *[s[tx + ty * size] for s in src], pred, *[d[0] for d in dst], tx)
    body = t.AttrStmt(reducer, 'reduce_scope', t.reinterpret('handle', t.const(0, 'uint64')), t.Evaluate(call))
    if subset:
        body = t.IfThenElse(tx < size // 2, body, None)
    body = t.For(k, 0, repeats, t.ForKind.SERIAL, body)
    m = bind(thread(tvm, t, tx, size, 'threadIdx.x', thread(tvm, t, ty, groups, 'threadIdx.y', body)), tuple(src))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tirx.tvm_thread_allreduce')
    return m, op


@pytest.mark.parametrize('size,groups,repeats,expected', [(1, 8, 1, 0), (16, 2, 1, 2), (32, 4, 3, 12), (128, 2, 3, 30)])
def test_allreduce_separates_warp_stages_and_result_traffic(size, groups, repeats, expected):
    m, op = allreduce(size, groups, repeats)
    assert number(profile(m, op, 'warp_reduction_count')['total'].value) == expected
    profiles = [m.work_profiles[r] for r in op.work['profile_refs']]
    result = next(p for p in profiles if p['quantity'].get('transfer_role') == 'logical_result')
    assert number(result['total'].value) == size * groups * repeats * 4
    internal = [p for p in profiles if p['quantity'].get('transfer_role') == 'internal_staging']
    if size > 32:
        totals = {p['quantity']['metric']: number(p['total'].value) for p in internal}
        assert totals == {'write_bytes': groups * repeats * (size // 32 + 1) * 4,
                          'read_bytes': groups * repeats * (size // 32 + size) * 4}
    else:
        assert not internal
    assert all(p['assumptions'] for p in profiles)
    assert not m.findings


@pytest.mark.parametrize('predicate', [False, 'unknown'])
def test_allreduce_input_predicate_does_not_suppress_collective(predicate):
    m, op = allreduce(128, predicate=predicate)
    assert number(profile(m, op, 'warp_reduction_count')['total'].value) == 5
    assert op.semantics['collective']['false_input_action'] == 'reducer_identity'
    assert not m.findings


def test_multi_result_reducer_counts_each_independent_component():
    m, op = allreduce(128, components=2)
    counts = [m.work_profiles[r] for r in op.work['profile_refs']
              if m.work_profiles[r]['quantity']['metric'] == 'warp_reduction_count']
    assert [number(p['total'].value) for p in counts] == [5, 5]
    assert [p['quantity']['reduction_operator'] for p in counts] == ['sum', 'max']
    assert not m.findings


@pytest.mark.parametrize('kwargs,reason', [({'subset': True}, 'collective_incomplete_reduction_group'),
                                          ({'complex_reducer': True}, 'collective_combiner_work_unresolved')])
def test_unmodeled_group_or_reducer_remains_specific_gap(kwargs, reason):
    _, op = allreduce(128, **kwargs)
    assert op.work['disposition'] == 'unresolved'
    assert op.work['unresolved_fields'] == [reason]
    assert not op.work['base_quantities']

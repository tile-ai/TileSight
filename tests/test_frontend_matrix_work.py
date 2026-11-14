"""Warp MMA work follows instruction shape/precision, not allocation size."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind, profile
from test_frontend_call_effects import intrin
from test_frontend_collective_work import thread
from tilesight_for_tilelang.frontend.work.integrate import number

pytestmark = needs_tilelang


def matrix(shape='m16n8k16', precisions=('fp16', 'fp16', 'fp32'), threads=32,
           repeats=1, allocation=64, guard=None, unknown=False, operator=None):
    tvm, t = api()
    # All fragments can be held in packed 32-bit registers. Their pointer
    # dtype and oversized allocation must not determine instruction volume.
    a = t.decl_buffer((allocation,), 'uint32', name='a', scope='local')
    b = t.decl_buffer((allocation,), 'uint32', name='b', scope='local')
    c = t.decl_buffer((allocation,), 'uint32', name='c', scope='local')
    idx = t.decl_buffer((1,), 'int32', name='idx')
    flag = t.decl_buffer((1,), 'bool', name='flag')
    offset = idx[0] if unknown else t.const(0, 'int32')
    saturation = flag[0] if unknown else t.const(False, 'bool')
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    args = [shape, 'row', 'col', *precisions, a.data, offset, b.data, offset,
            c.data, offset, saturation] + ([] if operator is None else [operator])
    call = intrin(t, 'handle', 'tirx.ptx_mma', *args)
    body = t.Evaluate(call)
    if guard:
        body = t.IfThenElse(tx >= 32 if guard == 'whole' else tx % 2 == 0, body, None)
    body = t.For(k, 0, repeats, t.ForKind.SERIAL, body)
    m = bind(thread(tvm, t, tx, threads, 'threadIdx.x', body), (a, b, c, idx, flag))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tirx.ptx_mma')
    return m, op


@pytest.mark.parametrize('threads,repeats,allocation', [(32, 1, 64), (256, 2, 64), (32, 1, 1024)])
def test_mma_counts_whole_warps_and_outer_iterations_once(threads, repeats, allocation):
    m, op = matrix(threads=threads, repeats=repeats, allocation=allocation)
    scale = threads // 32 * repeats
    p = profile(m, op, 'flops')
    assert number(p['total'].value) == 4096 * scale
    assert p['quantity']['dtype'] == 'float32'  # not the handle result or uint32 pointer
    assert p['quantity']['basis'] == 'tile_invocation'
    assert p['quantity']['resource_class_hint'] == 'tensor_core'
    assert p['quantity']['mma_precisions'] == ('fp16', 'fp16', 'fp32')
    profiles = [m.work_profiles[r] for r in op.work['profile_refs']]
    assert len(profiles) == 5
    traffic = {(p['quantity']['fragment'], p['quantity']['metric']): number(p['total'].value)
               for p in profiles if 'fragment' in p['quantity']}
    assert traffic == {('A', 'read_bytes'): 512 * scale, ('B', 'read_bytes'): 256 * scale,
                       ('C', 'read_bytes'): 512 * scale, ('C', 'write_bytes'): 512 * scale}
    assert all(p['quantity']['address_space'] == 'local' for p in profiles[1:])
    assert len([p for p in m.work_profiles.values() if p['quantity']['metric'].endswith('_bytes')]) == 4
    assert not m.findings


@pytest.mark.parametrize('shape,precisions,metric,work,byte_counts', [
    ('m16n8k8', ('tf32', 'tf32', 'fp32'), 'flops', 2048, (512, 256, 512)),
    ('m8n8k32', ('int4', 'int4', 'int32'), 'integer_ops', 4096, (128, 128, 256)),
    ('m16n8k16', ('bfloat16', 'bfloat16', 'float32'), 'flops', 4096, (512, 256, 512)),
    ('m8n8k4', ('fp64', 'fp64', 'fp64'), 'flops', 512, (256, 256, 512)),
])
def test_mma_precision_controls_arithmetic_and_fragment_bytes(shape, precisions, metric, work, byte_counts):
    m, op = matrix(shape, precisions)
    assert number(profile(m, op, metric)['total'].value) == work
    reads = [m.work_profiles[r] for r in op.work['profile_refs']
             if m.work_profiles[r]['quantity']['metric'] == 'read_bytes']
    assert [number(p['total'].value) for p in reads] == list(byte_counts)
    assert number(profile(m, op, 'write_bytes')['total'].value) == byte_counts[2]
    assert not m.findings


def test_unknown_fragment_indices_and_saturation_do_not_block_work():
    m, op = matrix(unknown=True)
    assert op.operands[7].resolved_value.state == 'unresolved'
    assert op.operands[12].resolved_value.state == 'unresolved'
    assert number(profile(m, op, 'flops')['total'].value) == 4096
    assert number(profile(m, op, 'write_bytes')['total'].value) == 512
    for ref in op.work['profile_refs']:
        q = m.work_profiles[ref]['quantity']
        assert q['saturate_operand_ref'] == op.instance_id + '/arg:12'
        if 'fragment' in q:
            assert q['fragment_index_operand_ref'].endswith('/arg:' + str({'A': 7, 'B': 9, 'C': 11}[q['fragment']]))


@pytest.mark.parametrize('guard', ['whole', 'sparse'])
def test_selected_threads_must_form_complete_mma_warps(guard):
    m, op = matrix(threads=64, guard=guard)
    if guard == 'whole':
        assert number(profile(m, op, 'flops')['total'].value) == 4096
        assert not m.findings
    else:
        assert op.work['unresolved_fields'] == ['matrix_incomplete_warp']
        assert not op.work['base_quantities']


@pytest.mark.parametrize('kwargs,reason', [
    ({'precisions': ('unknown', 'fp16', 'fp32')}, 'matrix_precision_work_unresolved'),
    ({'precisions': ('int1', 'int1', 'int32'), 'operator': 'xor'}, 'matrix_binary_work_unregistered'),
])
def test_unmodeled_mma_modes_are_not_counted_as_floating_point(kwargs, reason):
    _, op = matrix(**kwargs)
    assert op.work['disposition'] == 'unresolved'
    assert op.work['unresolved_fields'] == [reason]
    assert not op.work['profile_refs']

"""Tile GEMM owns a matrix invocation, independent of issuer-group size."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind, profile
from test_frontend_call_effects import intrin
from test_frontend_collective_work import thread
from tilesight_for_tilelang.frontend.work.integrate import number

pytestmark = needs_tilelang


def region(t, buf, row, rows, cols):
    return intrin(t, 'handle', 'tl.tileop.region', buf[row, 0], 3, rows, cols)


def gemm(t, opcode, a, b, c, row=0, rows=64):
    # A[rows,128] @ B[32,128].T -> C[rows,32].
    return t.Evaluate(intrin(t, 'handle', opcode,
        region(t, a, row, rows, 128), region(t, b, 0, 32, 128),
        region(t, c, row, rows, 32), False, True, rows, 32, 128,
        0, True, 128, 128, 0, 0, 1, 0, 0, 0, 0))


@pytest.mark.parametrize('opcode', ['tl.tileop.gemm', 'tl.tileop.wgmma_gemm'])
@pytest.mark.parametrize('threads', [128, 256])
def test_tile_gemm_does_not_scale_with_participating_threads(opcode, threads):
    tvm, t = api()
    a = t.decl_buffer((64, 128), 'float16', name='a', scope='shared')
    b = t.decl_buffer((32, 128), 'float16', name='b', scope='shared')
    c = t.decl_buffer((64, 32), 'float32', name='c', scope='local')
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    body = t.For(k, 0, 3, t.ForKind.SERIAL, gemm(t, opcode, a, b, c))
    m = bind(thread(tvm, t, tx, threads, 'threadIdx.x', body), (a, b, c))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == opcode)
    p = profile(m, op, 'flops')
    assert number(tvm.arith.Analyzer().simplify(p['quantity']['value_expr'])) == 2 * 64 * 32 * 128
    assert number(p['total'].value) == 3 * 2 * 64 * 32 * 128
    assert p['quantity']['basis'] == 'tile_invocation'
    assert not m.findings


def test_two_explicit_thread_group_calls_keep_their_own_sliced_mnk():
    tvm, t = api()
    a = t.decl_buffer((128, 128), 'float16', name='a', scope='shared')
    b = t.decl_buffer((32, 128), 'float16', name='b', scope='shared')
    c = t.decl_buffer((128, 32), 'float32', name='c', scope='local')
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    opcode = 'tl.tileop.wgmma_gemm'
    body = t.IfThenElse(tx < 128, gemm(t, opcode, a, b, c, 0),
                        gemm(t, opcode, a, b, c, 64))
    m = bind(thread(tvm, t, tx, 256, 'threadIdx.x',
                    t.For(k, 0, 3, t.ForKind.SERIAL, body)), (a, b, c))
    ops = [o for o in m.operations.values() if o.active and o.semantics['opcode'] == opcode]
    assert len(ops) == 2
    totals = [number(profile(m, op, 'flops')['total'].value) for op in ops]
    assert totals == [3 * 2 * 64 * 32 * 128] * 2
    assert sum(totals) == 3 * 2 * 128 * 32 * 128
    assert not m.findings

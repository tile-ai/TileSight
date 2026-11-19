"""A selected device launch must carry its own planned body and launch facts."""
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.capture import capture
from tilesight_for_tilelang.errors import Refusal

pytestmark = needs_tilelang


def multi_kernel():
    import tilelang.language as T

    @T.prim_func
    def main(A: T.Tensor((64,), 'float32'), B: T.Tensor((64,), 'float32'),
             C: T.Tensor((64,), 'float32')):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(64):
                B[i] = A[i] + 1
        with T.Kernel(1, threads=64):
            for i in T.Parallel(64):
                C[i] = B[i] * 2
    return main


def test_selects_body_launch_and_reports_omissions():
    from tilelang import tvm
    first = capture(multi_kernel(), target_arch='sm_90a', device_kernel='main_kernel')
    second = capture(multi_kernel(), target_arch='sm_90a', device_kernel='main_kernel_1')
    assert first.device.threads == (32, 1, 1)
    assert second.device.threads == (64, 1, 1)
    assert first.planned_sha256 != second.planned_sha256
    for cap, expected, omitted in ((first, 'B', 'main_kernel_1'), (second, 'C', 'main_kernel')):
        stores = []
        tvm.tirx.stmt_functor.post_order_visit(cap.planned.body, lambda n:
            stores.append(n.buffer.name) if isinstance(n, tvm.tirx.BufferStore) else None)
        assert stores == [expected]
        assert cap.selection['scope'] == 'selected_device_kernel'
        assert cap.selection['omitted_symbols'] == [omitted]
        assert len(cap.planned.params) == 3  # Keep original buffer/input identity.


def test_default_still_refuses_multiple_kernels_and_missing_selection():
    with pytest.raises(Refusal, match='exactly one device kernel'):
        capture(multi_kernel(), target_arch='sm_90a')
    with pytest.raises(Refusal, match='requested device kernel'):
        capture(multi_kernel(), target_arch='sm_90a', device_kernel='absent')


def test_mechanisms_do_not_leak_from_sibling():
    from tilesight_for_tilelang.capture_selection import device_source
    source = 'extern "C" __global__ void first(int x) { tma_load(); }\nextern "C" __global__ void second(int x) { if(x) { x++; } }'
    assert 'tma_load' not in device_source(source, 'second')
    assert 'tma_load' in device_source(source, 'first')


def test_selection_uses_host_order_not_device_map_order_and_checks_extents():
    from types import SimpleNamespace as NS
    from tilelang import tvm
    from tilesight_for_tilelang.capture_selection import select_planned_kernel
    t = tvm.tirx
    def launch(n):
        tx = t.IterVar(tvm.ir.Range(0, n), t.Var('tx', 'int32'), t.IterVar.ThreadIndex, 'threadIdx.x')
        return t.AttrStmt(tx, 'thread_extent', n, t.Evaluate(n))
    prim = t.PrimFunc([], t.SeqStmt([launch(32), launch(64)]))
    def device(name, n):
        return t.PrimFunc([], t.Evaluate(0)).with_attr('global_symbol', name).with_attr('thread_extent', {'threadIdx.x': n})
    first, second = tvm.ir.GlobalVar('first'), tvm.ir.GlobalVar('second')
    kernels = [(second, device('second', 64)), (first, device('first', 32))]
    host = t.PrimFunc([], t.SeqStmt([t.Evaluate(t.call_packed('first')), t.Evaluate(t.call_packed('second'))]))
    artifact = NS(host_mod=tvm.IRModule({'host': host}))
    _, receipt = select_planned_kernel(prim, artifact, 'second', kernels)
    assert receipt['planned_launch_index'] == 1
    assert receipt['launch_symbols'] == ['first', 'second']
    with pytest.raises(Refusal, match='extent differs'):
        select_planned_kernel(prim, artifact, 'second', [(second, device('second', 128)), kernels[1]])
    repeated = t.PrimFunc([], t.SeqStmt([t.Evaluate(t.call_packed('first'))] * 2))
    with pytest.raises(Refusal, match='one sequential host launch'):
        select_planned_kernel(prim, NS(host_mod=tvm.IRModule({'host': repeated})), 'first', kernels)

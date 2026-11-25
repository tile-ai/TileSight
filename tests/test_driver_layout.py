"""Runtime layout binding evaluates input expressions, never kernel state."""
from conftest import needs_tilelang
from tilesight_for_tilelang.driver import _bound_integer, _shape, contiguous_layout


@needs_tilelang
def test_gqa_contiguous_symbolic_strides_and_unknown_values():
    from tilelang import tvm
    t = tvm.tirx
    n = t.Var('seq_len_q', 'int32')
    buffer = t.decl_buffer((1, n, 16, 64), 'float16', strides=(1024*n, 1024, 64, 1))
    bindings = {'seq_len_q': 8192}
    shape = _shape(buffer, bindings)
    strides = [_bound_integer(s, bindings) for s in buffer.strides]
    offset = _bound_integer(buffer.elem_offset, bindings)
    assert shape == [1, 8192, 16, 64]
    assert contiguous_layout(shape, strides, offset)
    assert not contiguous_layout(shape, [strides[0]+1, *strides[1:]], offset)
    assert not contiguous_layout(shape, strides, 1)
    assert _bound_integer(1024*n, {}) is None
    assert _bound_integer(1024*n, {'seq_len_q': [8192]}) is None
    assert not contiguous_layout(shape, [None, *strides[1:]], offset)

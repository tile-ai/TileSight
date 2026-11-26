"""Runtime layout binding evaluates input expressions, never kernel state."""
from conftest import needs_tilelang
from tilesight_for_tilelang.driver import _bound_integer, _shape, contiguous_layout
from tilesight_for_tilelang.driver import scalar_argument
import pytest


def test_scalar_abi_preserves_float_and_integer_arguments():
    assert scalar_argument('alpha', 'float32', {'alpha': 0.1}) == 0.1
    assert scalar_argument('eps', 'float64', {'eps': 0.02}) == 0.02
    assert type(scalar_argument('alpha', 'float32', {'alpha': 1})) is float
    assert scalar_argument('repeat', 'int32', {'repeat': 20}) == 20


@pytest.mark.parametrize('dtype,value', [('float32', None), ('float32', float('nan')),
    ('float64', float('inf')), ('float32', 1e100), ('int32', 0.1), ('float32', True)])
def test_scalar_abi_rejects_missing_or_incompatible_values(dtype, value):
    with pytest.raises(ValueError):
        scalar_argument('x', dtype, {'x': value})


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

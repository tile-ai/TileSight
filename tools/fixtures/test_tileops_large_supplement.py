"""Large counterparts of fixed-size TileOps tests, not new kernel implementations.

Deploy as an untracked tests/test_tilesight_large_supplement.py in the pinned
TileOps checkout. Both existing bridge plugins consume these ordinary tests.
Original recipes: tests/ops/test_comparison.py, test_logical.py,
test_binary_arith.py and test_special_elementwise_conformance.py at 95ba6cae.
Every case has 2**26 input elements, seed 1235 and a Torch numerical reference.
"""
import pytest
import torch
from tileops.ops import elementwise as ops


_CASES = [
    ('eq', 'EqFwdOp', 'EqBoolStorageFwdKernel'),
    ('ne', 'NeFwdOp', 'NeBoolStorageFwdKernel'),
    ('gt', 'GtFwdOp', 'GtBoolStorageFwdKernel'),
    ('ge', 'GeFwdOp', 'GeBoolStorageFwdKernel'),
    ('lt', 'LtFwdOp', 'LtBoolStorageFwdKernel'),
    ('le', 'LeFwdOp', 'LeBoolStorageFwdKernel'),
    ('logical_and', 'LogicalAndFwdOp', 'LogicalAndBoolStorageFwdKernel'),
    ('logical_or', 'LogicalOrFwdOp', 'LogicalOrBoolStorageFwdKernel'),
    ('lerp', 'LerpTensorFwdOp', 'LerpTensorFwdKernel'),
    ('clamp', 'ClampFwdOp', 'ClampTensorFwdKernel'),
    ('masked_fill', 'MaskedFillFwdOp', 'MaskedFillTensorValueFwdKernel'),
    ('div_trunc', 'DivFwdOp', 'DivTruncFwdKernel'),
]


@pytest.mark.smoke
@pytest.mark.parametrize('kind,op_name,kernel_class,n_total', [
    pytest.param(kind, op, 'tileops.kernels.elementwise.' + kernel, 1 << 26, id=kind)
    for kind, op, kernel in _CASES
])
def test_large_fixed_elementwise(kind, op_name, kernel_class, n_total):
    torch.manual_seed(1235)
    shape = (n_total,)
    op_type = getattr(ops, op_name)
    if kind in {'eq', 'ne', 'gt', 'ge', 'lt', 'le', 'logical_and', 'logical_or'}:
        # Same Bernoulli(0.5) input construction as the official bool tests.
        a = torch.randint(0, 2, shape, device='cuda').bool()
        b = torch.randint(0, 2, shape, device='cuda').bool()
        expected = getattr(torch, kind)(a, b)
        result = op_type(a_shape=shape, b_shape=shape)(a, b)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
        return
    a = torch.randn(shape, device='cuda', dtype=torch.float16)
    if kind == 'lerp':
        b = torch.randn_like(a)
        weight = torch.rand_like(a)
        expected = torch.lerp(a, b, weight)
        result = op_type(input=shape, end=shape, weight=shape)(a, b, weight)
        torch.testing.assert_close(result, expected, atol=1e-2, rtol=1e-2)
    elif kind == 'clamp':
        lower, upper = torch.full_like(a, -.5), torch.full_like(a, .5)
        expected = torch.clamp(a, lower, upper)
        result = op_type(input=shape, min=shape, max=shape)(a, lower, upper)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
    elif kind == 'masked_fill':
        mask = torch.randint(0, 2, shape, device='cuda').bool()
        value = torch.tensor(1.5, device='cuda', dtype=a.dtype)
        expected = a.masked_fill(mask, 1.5)
        result = op_type(input=shape, mask=shape, value=())(a, mask, value)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
    else:
        b = torch.randn_like(a) * 2 + 1
        b = torch.where(b.abs() < .5, torch.ones_like(b), b)
        expected = torch.div(a.float(), b.float(), rounding_mode='trunc').to(a.dtype)
        result = op_type(a_shape=shape, b_shape=shape, rounding_mode='trunc')(a, b)
        # Official reduced-precision division test allows a one-unit rounding difference.
        torch.testing.assert_close(result, expected, atol=1, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize('kind,op_name,kernel_class,n_total', [
    ('max1d', 'MaxPool1dFwdOp', 'tileops.kernels.pool.max_pool1d.MaxPool1dKernel', 8388608),
    ('max1d_indices', 'MaxPool1dIndicesFwdOp', 'tileops.kernels.pool.max_pool1d.MaxPool1dWithIndicesKernel', 8388608),
    ('max2d', 'MaxPool2dFwdOp', 'tileops.kernels.pool.max_pool2d.MaxPool2dKernel', 8388608),
    ('max2d_indices', 'MaxPool2dIndicesFwdOp', 'tileops.kernels.pool.max_pool2d.MaxPool2dWithIndicesKernel', 8388608),
    ('adaptive_indices', 'AdaptiveMaxPool2dIndicesFwdOp', 'tileops.kernels.pool.adaptive_max_pool2d.AdaptiveMaxPool2dWithIndicesKernel', 8388608),
    ('batch_norm_infer', 'BatchNormFwdOp', 'tileops.kernels.norm.batch_norm.BatchNormFwdInferKernel', 8388608),
], ids=['max1d', 'max1d_indices', 'max2d', 'max2d_indices', 'adaptive_indices', 'batch_norm_infer'])
def test_large_pool_and_norm(kind, op_name, kernel_class, n_total):
    """Constructors follow tests/ops/test_pool.py and test_batch_norm.py."""
    from tileops import ops as all_ops
    import torch.nn.functional as functional
    torch.manual_seed(1235)
    shape = (8, 64, 16384) if kind.startswith('max1d') else (8, 64, 128, 128)
    x = torch.randn(shape, device='cuda', dtype=torch.float16)
    assert x.numel() == n_total
    op_type = getattr(all_ops, op_name)
    if kind == 'batch_norm_infer':
        weight = torch.randn(64, device='cuda', dtype=torch.float32)
        bias = torch.randn_like(weight)
        mean, variance = torch.zeros_like(weight), torch.ones_like(weight)
        expected = functional.batch_norm(x, mean, variance, weight, bias, training=False)
        result = op_type(training=False)(x, mean, variance, weight, bias)
        torch.testing.assert_close(result, expected, atol=1e-2, rtol=1e-2)
    elif kind == 'adaptive_indices':
        expected = functional.adaptive_max_pool2d(x, (16, 16), return_indices=True)
        result = op_type(output_size=(16, 16))(x)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
    else:
        reference = functional.max_pool1d if kind.startswith('max1d') else functional.max_pool2d
        expected = reference(x, kernel_size=3, stride=2, padding=1, return_indices=kind.endswith('_indices'))
        result = op_type(kernel_size=3, stride=2, padding=1)(x)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)

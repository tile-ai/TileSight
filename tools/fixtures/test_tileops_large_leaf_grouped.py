"""Reuse pinned TileOps kernel-test recipes with each expert's M/N/K >=8192.

These are measurement fixtures, not model routes. Kernel construction and calls
are unchanged; the existing bridge may report an unavailable builder or multiple
launches, which must remain visible rather than being bypassed.
"""
import pytest
import torch


def _plain_case(kernel_type, m, n, k):
    from tests.kernels.test_grouped_gemm_persistent_3wg import make_inputs, torch_grouped_gemm
    a, b, sizes, offsets, numel = make_inputs(m, 2, 1, n, k, torch.bfloat16,
                                            distribution='uniform', seed=42)
    expected = torch_grouped_gemm(a, b, sizes, offsets)
    kernel = kernel_type(numel, 2, n, k, dtype=torch.bfloat16, tune=False)
    actual = kernel(a, b, sizes, offsets)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


def _fused_case(kernel_type, m, n, k):
    from tests.kernels.test_moe_grouped_gemm_3wg_fused_act import make_inputs, _ref_fused_act
    a, b, sizes, offsets, numel = make_inputs(m, 2, 1, n, k, torch.bfloat16,
                                            distribution='uniform', seed=42)
    expected = _ref_fused_act(a, b, sizes, offsets, n, 'silu_and_mul')
    kernel = kernel_type(numel, 2, n, k, dtype=torch.bfloat16,
                         activation='silu_and_mul', tune=False)
    actual = kernel(a, b, sizes, offsets)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,m,n,k', [
    ('tileops.kernels.grouped_gemm.grouped_gemm_persistent_3wg.GroupedGemmPersistent3WGKernel', 16384, 8192, 8192),
])
def test_large_grouped_gemm_persistent_leaf(kernel_class, m, n, k):
    from tileops.kernels.grouped_gemm import GroupedGemmPersistent3WGKernel
    _plain_case(GroupedGemmPersistent3WGKernel, m, n, k)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,m,n,k', [
    ('tileops.kernels.moe.moe_grouped_gemm_nopad.MoeGroupedGemmNopadKernel', 16384, 8192, 8192),
])
def test_large_grouped_gemm_nopad_leaf(kernel_class, m, n, k):
    from tileops.kernels.moe.moe_grouped_gemm_nopad import MoeGroupedGemmNopadKernel
    _plain_case(MoeGroupedGemmNopadKernel, m, n, k)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,m,n,k', [
    ('tileops.kernels.moe.moe_grouped_gemm_persistent_3wg_fused_act.MoeGroupedGemmPersistent3WGFusedActKernel', 16384, 8192, 8192),
])
def test_large_grouped_gemm_fused_act_leaf(kernel_class, m, n, k):
    from tileops.kernels.moe import MoeGroupedGemmPersistent3WGFusedActKernel
    _fused_case(MoeGroupedGemmPersistent3WGFusedActKernel, m, n, k)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,m,n,k', [
    ('tileops.kernels.moe.moe_grouped_gemm_separate_act.MoeGroupedGemmSeparateActKernel', 16384, 8192, 8192),
])
def test_large_grouped_gemm_separate_act_leaf(kernel_class, m, n, k):
    from tileops.kernels.moe.moe_grouped_gemm_separate_act import MoeGroupedGemmSeparateActKernel
    _fused_case(MoeGroupedGemmSeparateActKernel, m, n, k)

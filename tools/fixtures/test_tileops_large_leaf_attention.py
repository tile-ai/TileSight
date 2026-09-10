"""Large individual attention kernels hidden behind preparation or Op dispatch.

Pinned source: TileOps 95ba6cae; gqa_bwd.py, gqa_sliding_window_fwd.py,
gqa_sliding_window_varlen_fwd.py and workloads/attention/gqa.py.
Preparation/reference uses Torch, never another TileOps Kernel. The normal
Kernel.__call__ bridge captures the target without changing its implementation.
"""
import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,seq_len', [
    ('tileops.kernels.attention.gqa_bwd.FlashAttnBwdPreprocessKernel', 8192),
])
def test_large_backward_preprocess(kernel_class, seq_len):
    from tileops.kernels.attention.gqa_bwd import FlashAttnBwdPreprocessKernel
    torch.manual_seed(1235)
    o = torch.randn(1, seq_len, 4, 64, dtype=torch.float16, device='cuda')
    do = torch.randn_like(o)
    expected = (o.float() * do.float()).sum(-1).transpose(1, 2).contiguous()
    kernel = FlashAttnBwdPreprocessKernel(1, 4, seq_len, 64, torch.float16, tune=False)
    actual = kernel(o, do)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,seq_len', [
    ('tileops.kernels.attention.gqa_bwd.GQABwdWgmmaPipelinedKernel', 8192),
])
def test_large_backward_body(kernel_class, seq_len):
    from tileops.kernels.attention.gqa_bwd import GQABwdWgmmaPipelinedKernel
    from workloads.attention.gqa import _compute_gqa_square_lse
    torch.manual_seed(1235)
    shape = (1, seq_len, 2, 64)
    q, k, v = [torch.randn(shape, dtype=torch.float16, device='cuda', requires_grad=True)
               for _ in range(3)]
    do = torch.randn_like(q)
    # Equivalent preparation to the official backward workload, without its
    # TileOps forward call stealing the scanner's first Kernel boundary.
    with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                          v.transpose(1, 2), is_causal=True)
    o_bshd = o.transpose(1, 2).contiguous()
    expected = torch.autograd.grad(o_bshd, (q, k, v), do)
    with torch.no_grad():
        lse = _compute_gqa_square_lse(q, k, heads=2, heads_kv=2, dim=64, is_causal=True)
        delta = (o_bshd.float() * do.float()).sum(-1).transpose(1, 2).contiguous()
    dq, dk, dv = [torch.zeros(shape, dtype=torch.float32, device='cuda') for _ in range(3)]
    kernel = GQABwdWgmmaPipelinedKernel(1, 2, 2, seq_len, 64, True, torch.float16, tune=False)
    kernel(q.detach(), k.detach(), v.detach(), do, lse, delta, dq, dk, dv)
    # Same dtype and tolerances as the official GQA backward Op test.
    for actual, reference in zip((dq, dk, dv), expected):
        torch.testing.assert_close(actual.half(), reference, atol=5e-3, rtol=1e-5)


def _sliding_inputs(seq_len):
    torch.manual_seed(1235)
    q = torch.randn(1, seq_len, 4, 64, dtype=torch.float16, device='cuda')
    k = torch.randn(1, seq_len, 2, 64, dtype=torch.float16, device='cuda')
    return q, k, torch.randn_like(k)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,seq_len', [
    ('tileops.kernels.attention.gqa_sliding_window_fwd.GQASlidingWindowFwdWgmmaPipelinedKernel', 8192),
])
def test_large_sliding_dense_leaf(kernel_class, seq_len):
    from tileops.kernels.attention.gqa_sliding_window_fwd import GQASlidingWindowFwdWgmmaPipelinedKernel
    from tests.ops.attention.test_gqa import _gqa_prefill_ref
    q, k, v = _sliding_inputs(seq_len)
    kernel = GQASlidingWindowFwdWgmmaPipelinedKernel(
        1, 4, 2, seq_len, seq_len, 64, True, torch.float16,
        window_size_left=255, window_size_right=0, tune=False)
    actual = kernel(q, k, v)
    expected = _gqa_prefill_ref(q, k, v, heads=4, heads_kv=2, is_causal=True,
                                    window_size_left=255, window_size_right=0)
    torch.testing.assert_close(actual, expected, atol=5e-3, rtol=5e-3)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,seq_len', [
    ('tileops.kernels.attention.gqa_sliding_window_varlen_fwd.GQASlidingWindowVarlenFwdWgmmaPipelinedKernel', 8192),
])
def test_large_sliding_packed_leaf(kernel_class, seq_len):
    from tileops.kernels.attention.gqa_sliding_window_varlen_fwd import GQASlidingWindowVarlenFwdWgmmaPipelinedKernel
    from tests.ops.attention.test_gqa import _gqa_prefill_ref
    q, k, v = _sliding_inputs(seq_len)
    offsets = torch.tensor([0, seq_len], dtype=torch.int32, device='cuda')
    kernel = GQASlidingWindowVarlenFwdWgmmaPipelinedKernel(
        1, 4, 2, seq_len, seq_len, 64, True, torch.float16,
        window_size_left=255, window_size_right=0, tune=False)
    actual = kernel(q[0], k[0], v[0], offsets, offsets)
    expected = _gqa_prefill_ref(q, k, v, heads=4, heads_kv=2, is_causal=True,
                                    window_size_left=255, window_size_right=0)
    torch.testing.assert_close(actual, expected[0], atol=5e-3, rtol=5e-3)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,seq_len_kv', [
    ('tileops.kernels.attention.mha_decode_paged.MHADecodePagedKernel', 8192),
])
def test_large_general_paged_mha(kernel_class, seq_len_kv):
    """Four query tokens select the general implementation on Hopper."""
    from tests.ops.attention.test_mha_decode_paged import MhaDecodePagedTest
    from tileops.ops import MultiHeadAttentionDecodePagedWithKVCacheFwdOp
    torch.manual_seed(1235)
    test = MhaDecodePagedTest(1, 8, 4, seq_len_kv, 64, 256, False, torch.float16)
    op = MultiHeadAttentionDecodePagedWithKVCacheFwdOp(
        batch=1, heads=8, seqlen_q=4, seqlen_kv=seq_len_kv, dim=64,
        page_size=256, is_causal=False, tune=False)
    test.check(op, *test.gen_inputs(), compare=test._maxdiff_cosine_compare)

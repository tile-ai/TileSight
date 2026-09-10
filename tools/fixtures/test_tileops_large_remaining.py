"""Source-backed large cases for the remaining five historical model entries.

All tests use ordinary TileOps calls and the shared scanning/CUPTI bridges.
No timing from a Torch reference is included in the target capture range.
"""
import pytest
import torch


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,seq_len_kv', [
    ('tileops.kernels.attention.gqa_decode_paged.GQADecodePagedKernel', 9216),
])
def test_large_generic_paged_decode(kernel_class, seq_len_kv):
    """Expand the official non-divisible-128-page test; preserve page_size=192."""
    from tests.ops.attention.test_gqa_decode_paged import (
        GroupedQueryAttentionDecodePagedTest,
        GroupedQueryAttentionDecodePagedWithKVCacheFwdOp,
    )
    torch.manual_seed(1235)
    test = GroupedQueryAttentionDecodePagedTest(1, 16, 4, seq_len_kv, 128, 192, torch.float16)
    q, k, v, lengths, blocks = test.gen_inputs()
    lengths.fill_(seq_len_kv)
    blocks.copy_(torch.arange(seq_len_kv // 192, device='cuda', dtype=torch.int32).flip(0).unsqueeze(0))
    op = GroupedQueryAttentionDecodePagedWithKVCacheFwdOp(1, 16, 4, seq_len_kv, 128, 192)
    test.check(op, q, k, v, lengths, blocks, compare=test._maxdiff_cosine_compare)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,num_chunks,n_total', [
    ('tileops.kernels.mamba.ssd_state_passing.SSDStatePassingFwdKernel', 8192, 1048576),
])
def test_large_state_passing(kernel_class, num_chunks, n_total):
    """Reuse the official workload, reference and tolerances, with 8192 chunks."""
    from tests.ops.test_mamba import SSDStatePassingFwdTest, SSDStatePassingFwdOp
    torch.manual_seed(1235)
    test = SSDStatePassingFwdTest(1, num_chunks, 4, 32, torch.float16)
    inputs = test.gen_inputs()
    assert inputs[0].numel() == n_total
    test.check(SSDStatePassingFwdOp(tune=False), *inputs, atol=1e-3, rtol=1e-3)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,num_tokens', [
    ('tileops.kernels.moe.permute_align.MoePermuteAlignKernel', 8192),
])
def test_large_moe_align(kernel_class, num_tokens):
    """Large alignment dispatches two kernels; record that fact, never aggregate it."""
    from tileops.ops.moe import MoePermuteAlignFwdOp
    torch.manual_seed(1235)
    ids = torch.randint(0, 8, (num_tokens, 2), device='cuda', dtype=torch.int32)
    counts = torch.bincount(ids.flatten().long(), minlength=8)
    padded = ((counts + 31) // 32 * 32).sum()
    _, _, actual_padded = MoePermuteAlignFwdOp(num_tokens, 2, 8, block_size=32)(ids)
    # Atomic slot allocation is intentionally unordered; validate the invariant count.
    assert actual_padded.item() == padded.item()


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,num_tokens', [
    ('tileops.kernels.moe.unpermute.MoeUnpermuteKernel', 8192),
])
def test_large_moe_unpermute(kernel_class, num_tokens):
    """Expand test_moe_compile.py's identity-map standalone unpermute fixture."""
    from tileops.ops.moe.routed_expert import MoeUnpermuteFwdOp
    torch.manual_seed(1235)
    values = torch.randn(num_tokens * 2, 64, device='cuda', dtype=torch.bfloat16)
    indices = torch.arange(num_tokens * 2, device='cuda', dtype=torch.int32)
    weights = torch.rand(num_tokens, 2, device='cuda', dtype=torch.float32)
    expected = (values.float().reshape(num_tokens, 2, 64) * weights.unsqueeze(-1)).sum(1).to(values.dtype)
    result = MoeUnpermuteFwdOp(num_tokens, 2, 64, padded_batch_sum=num_tokens * 2)(values, indices, weights)
    torch.testing.assert_close(result, expected, atol=1.6e-2, rtol=1.6e-2)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,num_tokens', [
    ('tileops.kernels.rope.RopeNeoxPositionIdsKernel', 8192),
])
def test_large_rope_position_ids(kernel_class, num_tokens):
    """Isolate the RoPE kernel otherwise first observed inside paged attention."""
    from tileops.ops.rope import RopeNeoxPositionIdsOp, _base_freqs
    torch.manual_seed(1235)
    x = torch.randn(num_tokens, 8, 64, device='cuda', dtype=torch.float16)
    positions = torch.arange(num_tokens, device='cuda', dtype=torch.int32).flip(0)
    cos, sin = _base_freqs(64, num_tokens, dtype=x.dtype, device=x.device)
    cos = cos[positions.long()].float().unsqueeze(1)
    sin = sin[positions.long()].float().unsqueeze(1)
    first, second = x.float().chunk(2, dim=-1)
    expected = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1).to(x.dtype)
    result = RopeNeoxPositionIdsOp(max_position=num_tokens)(x, positions)
    torch.testing.assert_close(result, expected, atol=1e-2, rtol=1e-2)

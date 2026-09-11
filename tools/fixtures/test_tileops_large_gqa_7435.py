"""Explicit large fixture for TileOps 7435 GQA; not a model routing rule.

The official test uses local lengths 160/270, not pytest parameters. This
fixture exercises the same Op entry at an explicit 8192/8192 input size.
"""

import pytest
import torch


@pytest.mark.parametrize('seq_len', [8192])
def test_gqa_dense_large(seq_len):
    from tileops.ops.attention import GroupedQueryAttentionDenseFwdOp

    torch.manual_seed(20260910)
    q = torch.randn(1, seq_len, 16, 128, device='cuda', dtype=torch.float16)
    k = torch.randn(1, seq_len, 4, 128, device='cuda', dtype=torch.float16)
    v = torch.randn_like(k)
    op = GroupedQueryAttentionDenseFwdOp(is_causal=False)
    actual = op(q, k, v)
    rows = [0, 63, seq_len // 2, seq_len - 1]
    qr = q[:, rows].permute(0, 2, 1, 3).float()
    kr = k.repeat_interleave(4, dim=2).permute(0, 2, 3, 1).float()
    vr = v.repeat_interleave(4, dim=2).permute(0, 2, 1, 3).float()
    reference = ((qr @ kr * (128 ** -0.5)).softmax(-1) @ vr).permute(0, 2, 1, 3)
    torch.testing.assert_close(actual[:, rows].float(), reference, atol=0.001, rtol=0.01)

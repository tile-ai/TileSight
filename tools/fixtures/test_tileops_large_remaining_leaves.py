"""Large source-backed cases for remaining concrete entries and scalar Lerp.

No model special cases: construct the original Kernel/Op and use the shared
first-call bridge. Multi-launch wrappers and unavailable builders stay rejected.
"""
import pytest
import torch
import torch.nn.functional as F


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,n_total,weight', [
    ('tileops.kernels.elementwise.LerpFwdKernel', 67108864, 0.3),
])
def test_large_lerp_nonzero(kernel_class, n_total, weight):
    from tests.ops.test_binary_arith import LerpTest
    from tileops.ops.elementwise.arithmetic import LerpFwdOp
    torch.manual_seed(1235)
    test = LerpTest(n_total, torch.float16, weight=weight)
    op = LerpFwdOp(a_shape=(n_total,), b_shape=(n_total,), weight=weight)
    test.check(op, *test.gen_inputs(), atol=5e-3, rtol=5e-3)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,batch,n_total', [
    ('tileops.kernels.deltanet_recurrence.DeltaNetDecodeRawCudaFlaStyleKernel', 8192, 134217728),
])
def test_large_deltanet_raw_named_tir(kernel_class, batch, n_total):
    from tileops.kernels.deltanet_recurrence import DeltaNetDecodeRawCudaFlaStyleKernel
    torch.manual_seed(1235)
    q, k, v = [torch.randn(batch, 1, 128, dtype=torch.bfloat16, device='cuda') * .02
               for _ in range(3)]
    beta = torch.rand(batch, 1, dtype=torch.bfloat16, device='cuda')
    state = torch.randn(batch, 1, 128, 128, dtype=torch.bfloat16, device='cuda') * .02
    assert state.numel() == n_total
    # Same recurrence as the TIR: compute output before rounding new state.
    old = torch.einsum('bhkv,bhk->bhv', state.float(), k.float())
    correction = beta.float().unsqueeze(-1) * (v.float() - old)
    state_ref = state.float() + k.float().unsqueeze(-1) * correction.unsqueeze(-2)
    out_ref = torch.einsum('bhkv,bhk->bhv', state_ref, q.float()).bfloat16()
    kernel = DeltaNetDecodeRawCudaFlaStyleKernel(batch, 1, 128, 128, dtype='bfloat16', tune=False)
    out, state_out = kernel(q, k, v, beta, state)
    torch.testing.assert_close(out, out_ref, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(state_out, state_ref.bfloat16(), atol=1e-3, rtol=1e-2)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,num_tokens', [
    ('tileops.kernels.moe.permute_nopad.MoePermuteNopadKernel', 8192),
])
def test_large_permute_nopad_leaf(kernel_class, num_tokens):
    from tileops.kernels.moe.permute_nopad import MoePermuteNopadKernel
    torch.manual_seed(1235)
    hidden = torch.randn(num_tokens, 64, dtype=torch.bfloat16, device='cuda')
    ids = torch.randint(0, 8, (num_tokens, 2), dtype=torch.int32, device='cuda')
    kernel = MoePermuteNopadKernel(num_tokens, 2, 8, 64, torch.bfloat16, tune=False)
    permuted, offsets, sizes, prefix, forward = kernel(hidden, ids)
    counts = torch.bincount(ids.flatten().long(), minlength=8)
    torch.testing.assert_close(sizes.long(), counts, atol=0, rtol=0)
    expected_prefix = F.pad(counts.cumsum(0), (1, 0))
    torch.testing.assert_close(prefix.long(), expected_prefix, atol=0, rtol=0)
    torch.testing.assert_close(offsets.long(), expected_prefix[:-1], atol=0, rtol=0)
    # Atomic slot order is unspecified; verify bijection and values, not one order.
    slots = forward.flatten().long()
    torch.testing.assert_close(slots.sort().values, torch.arange(num_tokens * 2, device='cuda'), atol=0, rtol=0)
    torch.testing.assert_close(permuted[slots], hidden.repeat_interleave(2, dim=0), atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,m,n,k', [
    ('tileops.kernels.moe.shared_expert_mlp.SharedExpertMLPKernel', 8192, 8192, 8192),
])
def test_large_shared_mlp_gemm_leaf(kernel_class, m, n, k):
    from tileops.kernels.moe.shared_expert_mlp import SharedExpertMLPKernel
    torch.manual_seed(1235)
    x = torch.randn(m, k, dtype=torch.bfloat16, device='cuda') * .02
    gate_up = torch.randn(2 * n, k, dtype=torch.bfloat16, device='cuda') * .02
    down = torch.randn(k, n, dtype=torch.bfloat16, device='cuda') * .02
    wide = (x.float() @ gate_up.float().T).bfloat16()
    activation = (F.silu(wide[:, :n].float()) * wide[:, n:].float()).bfloat16()
    expected = (activation.float() @ down.float().T).bfloat16()
    kernel = SharedExpertMLPKernel(m, k, n, torch.bfloat16, tune=False)
    actual = kernel(x, gate_up, down)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

"""Explicit >=8K paged-cache entries, using pinned upstream workload/reference.

Page capacity is expanded with sequence lengths. Torch-only RoPE preparation
avoids capturing an unrelated TileOps kernel before the target boundary.
"""
import pytest
import torch


def _inputs(seq_len):
    from workloads.attention.gqa import GQAPrefillPagedWithKVCacheFwdWorkload
    torch.manual_seed(1235)
    workload = GQAPrefillPagedWithKVCacheFwdWorkload(
        1, 4, 2, [seq_len], [seq_len], 128, 64, True, torch.float16)
    return workload, workload.gen_inputs()


def _ref(q, kn, vn, kp, vp, cu, seq_len):
    from tests.ops.attention.test_gqa_prefill_paged import _gqa_prefill_paged_ref
    return _gqa_prefill_paged_ref(q, kn, vn, [kp[:seq_len]], [vp[:seq_len]], cu,
                                 batch=1, heads=4, heads_kv=2, is_causal=True)


def _rotate(x, cos, sin, start):
    a, b = x.float().chunk(2, dim=-1)
    c = cos[start:start + x.shape[0]].float().unsqueeze(1)
    s = sin[start:start + x.shape[0]].float().unsqueeze(1)
    return torch.cat((a * c - b * s, b * c + a * s), dim=-1).to(x.dtype)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,seq_len', [
    ('tileops.kernels.attention.gqa_fwd.GQAPrefillPagedWithKVCacheFwdKernel', 8192),
])
def test_large_paged_plain_leaf(kernel_class, seq_len):
    from tileops.kernels.attention.gqa_fwd import GQAPrefillPagedWithKVCacheFwdKernel
    workload, inputs = _inputs(seq_len)
    q, kn, vn, kp, vp, cu, lengths, table, maximum = inputs
    expected = _ref(q, kn, vn, kp, vp, cu, seq_len)
    old_k, old_v = kp[:seq_len].clone(), vp[:seq_len].clone()
    kernel = GQAPrefillPagedWithKVCacheFwdKernel(
        1, 4, 2, workload.max_pages_per_req, 128, 64, True, torch.float16, tune=False)
    actual = kernel(q, kn, vn, kp, vp, None, None, cu, lengths, table, maximum)
    torch.testing.assert_close(actual, expected, atol=5e-3, rtol=1e-5)
    torch.testing.assert_close(kp[:seq_len], old_k, atol=0, rtol=0)
    torch.testing.assert_close(vp[:seq_len], old_v, atol=0, rtol=0)
    torch.testing.assert_close(kp[seq_len:], kn, atol=0, rtol=0)
    torch.testing.assert_close(vp[seq_len:], vn, atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,seq_len', [
    ('tileops.kernels.attention.gqa_fwd.GQAPrefillPagedWithFP8KVCacheFwdKernel', 8192),
])
def test_large_paged_fp8_leaf(kernel_class, seq_len):
    from tileops.kernels.attention.gqa_fwd import GQAPrefillPagedWithFP8KVCacheFwdKernel
    workload, inputs = _inputs(seq_len)
    q, kn, vn, kp, vp, cu, lengths, table, maximum = inputs
    scale = torch.tensor([.02], dtype=torch.float32, device='cuda')
    kp = (kp.float() / scale[0]).to(torch.float8_e4m3fn)
    vp = (vp.float() / scale[0]).to(torch.float8_e4m3fn)
    expected = _ref(q, kn, vn, (kp.float() * scale[0]).half(),
                    (vp.float() * scale[0]).half(), cu, seq_len)
    kernel = GQAPrefillPagedWithFP8KVCacheFwdKernel(
        1, 4, 2, workload.max_pages_per_req, 128, 64, True, torch.float16, tune=False)
    actual = kernel(q, kn, vn, kp, vp, scale, scale, cu, lengths, table, maximum)
    torch.testing.assert_close(actual, expected, atol=8e-2, rtol=2e-2)
    torch.testing.assert_close(kp[seq_len:].float(), (kn.float() / scale[0]).to(kp.dtype).float(), atol=0, rtol=0)
    torch.testing.assert_close(vp[seq_len:].float(), (vn.float() / scale[0]).to(vp.dtype).float(), atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,seq_len', [
    ('tileops.kernels.attention.gqa_fwd.GQAPrefillPagedWithKVCacheRopeAppendKernel', 8192),
])
def test_large_paged_rope_append_leaf(kernel_class, seq_len):
    from tileops.kernels.attention.gqa_fwd import GQAPrefillPagedWithKVCacheRopeAppendKernel
    from tileops.ops.rope import _base_freqs
    workload, inputs = _inputs(seq_len)
    _, kn, vn, kp, vp, cu, lengths, table, maximum = inputs
    cos, sin = _base_freqs(64, seq_len * 2 + 1, dtype=kn.dtype, device=kn.device)
    expected = _rotate(kn, cos, sin, seq_len)
    old_k, old_v = kp[:seq_len].clone(), vp[:seq_len].clone()
    kernel = GQAPrefillPagedWithKVCacheRopeAppendKernel(
        1, 2, workload.max_pages_per_req, 128, 64, seq_len * 2 + 1, 64, torch.float16, tune=False)
    kernel(kn, vn, kp, vp, cu, lengths, table, maximum, cos, sin)
    torch.testing.assert_close(kp[seq_len:], expected, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(vp[seq_len:], vn, atol=0, rtol=0)
    torch.testing.assert_close(kp[:seq_len], old_k, atol=0, rtol=0)
    torch.testing.assert_close(vp[:seq_len], old_v, atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize('kernel_class,seq_len', [
    ('tileops.kernels.attention.gqa_fwd.GQAPrefillPagedWithKVCacheRopeFwdKernel', 8192),
])
def test_large_paged_rope_forward_leaf(kernel_class, seq_len):
    from tileops.kernels.attention.gqa_fwd import GQAPrefillPagedWithKVCacheRopeFwdKernel
    from tileops.ops.rope import _base_freqs
    workload, inputs = _inputs(seq_len)
    q, kn, vn, kp, vp, cu, lengths, table, maximum = inputs
    cos, sin = _base_freqs(64, seq_len * 2 + 1, dtype=q.dtype, device=q.device)
    kp[:seq_len] = _rotate(kp[:seq_len], cos, sin, 0)
    expected_kn = _rotate(kn, cos, sin, seq_len)
    expected = _ref(_rotate(q, cos, sin, seq_len), expected_kn, vn, kp, vp, cu, seq_len)
    kernel = GQAPrefillPagedWithKVCacheRopeFwdKernel(
        1, 4, 2, workload.max_pages_per_req, 128, 64, True, torch.float16,
        max_position=seq_len * 2 + 1, rotary_dim=64, tune=False)
    actual = kernel(q, kn, vn, kp, vp, None, None, cu, lengths, table, maximum, cos, sin)
    torch.testing.assert_close(actual, expected, atol=5e-3, rtol=1e-5)
    torch.testing.assert_close(kp[seq_len:], expected_kn, atol=1e-2, rtol=1e-2)

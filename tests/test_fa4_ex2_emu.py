"""FA4's partial exp2 emulation (flash_attn/cute/softmax.py::apply_exp2_convert, eaf806d) in the fa4_wasp template."""

import pytest

from tilesight import examples as ex
from tilesight.examples.fa4_wasp import EX2_EMU_CUDA_OPS


@pytest.mark.parametrize("head_dim, causal, two_cta, expected", [
    (64, True, False, 0.125),     # no tuning entry: freq 16, start fragment 1
    (128, True, False, 0.125),    # (False, True, 128): freq 16
    (128, False, True, 0.1875),   # (True, False, 128): freq 10
    (192, False, False, 0.0),     # d192 emulates only with 2-CTA non-causal
    (192, False, True, 0.1875),   # (True, False, 192): freq 16 from fragment 0
    (256, False, True, 0.28125),  # (True, False, 256): freq 14, res 6 from fragment 0: 6 pairs x 3 fragments / 128
])
def test_emulated_fraction_follows_the_source_tuning(head_dim, causal, two_cta, expected):
    config = ex.fa4_ex2_emu_config(head_dim, causal, two_cta)
    assert ex.fa4_ex2_emu_fraction(128, *config) == pytest.approx(expected)


def _softmax_work(program):
    body = program.launches[0].loop("kv").body
    op = [o for o in body.ops if o.op_id.endswith("online_softmax_s0")][0]
    return {(w.op_class, w.engine.name): w.count for w in op.spec.operations}


def test_emulation_moves_exp2_from_sfu_to_cuda_and_defaults_off():
    shape = dict(q_stages=2, kv_stages=3, causal=True, seq_len=2048)
    plain = _softmax_work(ex.fa4_wasp_program(**shape))
    emulated = _softmax_work(ex.fa4_wasp_program(ex2_emu_fraction=0.125, **shape))
    assert ("exp2_emu", "cuda") not in plain
    elements = plain[("exp2", "sfu")]
    assert emulated[("exp2", "sfu")] == pytest.approx(0.875 * elements)
    assert emulated[("exp2_emu", "cuda")] == pytest.approx(0.125 * EX2_EMU_CUDA_OPS * elements)
    with pytest.raises(ValueError):
        ex.fa4_wasp_program(ex2_emu_fraction=1.5, **shape)

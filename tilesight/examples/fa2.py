"""Attention forward on GPUs with ``mma.sync`` tensor cores (A100, RTX PRO 6000, MI210).

    python -m tilesight.examples.fa2

Follows TileLang ``examples/flash_attention/example_mha_fwd_bshd.py::flashattn`` (64 x 64 tiles, 128 threads): there is
no asynchronous MMA, so one chain of threads runs load K, QK, softmax, rescale, load V, PV in program order, and the
next K block starts after it. ``stages=2`` lets the loads of the next block run under the compute of this one, as the
multistage kernels of FlashAttention-2 do.
"""

from __future__ import annotations

from typing import Optional

from ..program.builder import KernelBuilder, tiles
from ..program.contract import FromWorkGroup, Program
from ..program.latency_model import tensor_issue
from ._common import TILELANG_COMMIT, _attention_shapes, _attention_work_units, report


def fa2_program(
    batch: int = 1, heads: int = 32, kv_heads: Optional[int] = None, seq_len: int = 4096, head_dim: int = 128,
    block_m: int = 64, block_n: int = 64, stages: int = 1, causal: bool = False, threads: int = 128, dtype: str = "fp16",
) -> Program:
    """Tensors are ``(batch, seq, heads, dim)``; ``kv_heads < heads`` is GQA. ``seq_len`` is a multiple of the tiles."""

    kv_heads = kv_heads or heads
    if heads % kv_heads or seq_len % block_m or seq_len % block_n:
        raise ValueError("kv_heads must divide heads, and the tiles must divide seq_len")
    group = heads // kv_heads
    q_tiles, kv_tiles, kv_valid = _attention_shapes(seq_len, block_m, block_n)
    kb = KernelBuilder("main", grid={"q": q_tiles, "hg": group, "kv_head": kv_heads, "batch": batch}, threads=threads,
                       metadata={"kernel": "fa2_forward", "causal": causal, "tilelang_commit": TILELANG_COMMIT,
                                 "reference": "tilelang/examples/flash_attention/example_mha_fwd_bshd.py::flashattn"})
    q_shape, kv_shape = (batch, seq_len, heads, head_dim), (batch, seq_len, kv_heads, head_dim)
    Q, O = kb.tensor("Q", q_shape, dtype), kb.tensor("O", q_shape, dtype)
    K, V = kb.tensor("K", kv_shape, dtype), kb.tensor("V", kv_shape, dtype)
    Q_s = kb.shared("Q_s", (block_m, head_dim), dtype)
    K_s = kb.shared("K_s", (block_n, head_dim), dtype, stages=stages)
    V_s = kb.shared("V_s", (block_n, head_dim), dtype, stages=stages)
    O_s = kb.shared("O_s", (block_m, head_dim), dtype)
    S, P = kb.fragment("S", (block_m, block_n), "fp32"), kb.fragment("P", (block_m, block_n), dtype)
    O_acc = kb.fragment("O_acc", (block_m, head_dim), "fp32", carried=True)
    state = kb.fragment("softmax_state", (block_m, 2), "fp32", carried=True)          # running max, sum
    O_norm = kb.fragment("O_norm", (block_m, head_dim), "fp32")
    ahead = 1 if stages > 1 else 0
    head = ("kv_head", "hg")
    with kb.loop("kv", FromWorkGroup() if causal else kv_tiles, stages=stages) as loop:
        with loop.prologue():
            kb.copy(Q["batch", tiles("q"), head, :], Q_s, name="load_Q")
        kb.copy(K["batch", tiles("kv"), "kv_head", :], K_s, name="load_K", window_offset=ahead)
        kb.gemm(Q_s, K_s, S, transpose_b=True, name="gemm_QK", op_id="gemm.qk", issue=tensor_issue(0))
        kb.elementwise("online_softmax", [S, kb.row_state(state)], P,
                       (("max", 1.0, "cuda"), ("fma", 1.0, "cuda"), ("exp2", 1.0, "sfu"), ("add", 1.0, "cuda"),
                        ("convert", 1.0, "cuda")), updates=[state], actor="tensor")
        kb.mul(O_acc, kb.row_state(state), O_acc, name="rescale_O", actor="tensor")
        kb.copy(V["batch", tiles("kv"), "kv_head", :], V_s, name="load_V", window_offset=ahead)
        kb.gemm(P, V_s, O_acc, name="gemm_PV", op_id="gemm.pv", issue=tensor_issue(0))
        chain = ["gemm_QK", "online_softmax", "rescale_O", "gemm_PV"]
        for src, dst in zip(chain, chain[1:]):
            loop.schedule.after(src, dst)
        loop.schedule.after("gemm_PV", "gemm_QK", distance=1)
        with loop.epilogue():
            kb.div(O_acc, kb.row_state(state), O_norm, name="normalize_O", actor="tensor")
            kb.copy(O_norm, O_s, name="O_to_shared", actor="tensor")
            kb.copy(O_s, O["batch", tiles("q"), head, :], name="store_O", engine="ldst")
    units = _attention_work_units(q_tiles, group * kv_heads * batch, block_m, block_n, kv_tiles, causal, kv_valid,
                                  masked_ops=("gemm_QK", "gemm_PV", "online_softmax"), kv_payload_ops=("load_K", "load_V"))
    return kb.program(work_units=units, tails="declared", name="fa2_causal" if causal else "fa2")


def main() -> None:
    import tilesight as sight
    from tilesight.arch.a100 import A100

    program = fa2_program(seq_len=2048, stages=2, causal=True)
    result = sight.analyze(program, A100().set_to_microbench(), options=sight.Options(cache="fast", ii_mode="periodic_best"))
    report(result, op="main/kv/load_K")


if __name__ == "__main__":
    main()

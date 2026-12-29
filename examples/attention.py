"""FlashAttention on the H200: O = softmax(Q @ K^T) @ V.

usage: python examples/attention.py [SEQ_LEN HEADS HEAD_DIM]
"""
import sys

import tilesight as sight
from report import report
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.program.builder import tiles

BQ, BK, STAGES = 128, 128, 2            # rows of Q and of K, V in a tile, depth of the K and V pipeline


def attention(seq, heads, dim):
    kb = sight.KernelBuilder("main", grid={"q": seq // BQ, "head": heads}, threads=384)
    Q, K, V, O = (kb.tensor(x, (heads, seq, dim), "bf16") for x in "QKVO")
    q = kb.shared("q", (BQ, dim), "bf16")
    k, v = (kb.shared(x, (BK, dim), "bf16", stages=STAGES) for x in "kv")
    s, p = kb.fragment("s", (BQ, BK), "fp32"), kb.fragment("p", (BQ, BK), "bf16")
    o, state = kb.fragment("o", (BQ, dim), "fp32", carried=True), kb.fragment("state", (BQ, 2), "fp32", carried=True)
    out = kb.fragment("out", (BQ, dim), "bf16")
    with kb.loop("kv", seq // BK, stages=STAGES) as loop:
        with loop.prologue():
            kb.copy(Q["head", tiles("q"), :], q, name="load_Q")
        # window_offset=1: K, S, and P of the next iteration overlap with P @ V of this one
        kb.copy(K["head", tiles("kv"), :], k, name="load_K", window_offset=1)
        kb.gemm(q, k, s, transpose_b=True, name="QK", actor="tensor", window_offset=1)
        kb.elementwise("softmax", [s, kb.row_state(state)], p, updates=[state], actor="softmax", window_offset=1,
                       ops=(("max", 1.0, "cuda"), ("sub", 1.0, "cuda"), ("exp2", 1.0, "sfu"), ("add", 1.0, "cuda"), ("convert", 1.0, "cuda")))
        kb.mul(o, kb.row_state(state), o, name="rescale", actor="softmax", window_offset=1)
        kb.copy(V["head", tiles("kv"), :], v, name="load_V")
        kb.gemm(p, v, o, name="PV", actor="tensor")
        with loop.epilogue():
            kb.mul(o, kb.row_state(state), out, name="normalize", actor="softmax")
            kb.copy(out, O["head", tiles("q"), :], name="store_O", actor="softmax")
    return kb.program()


if __name__ == "__main__":
    seq, heads, dim = map(int, sys.argv[1:4]) if len(sys.argv) == 4 else (8192, 32, 128)
    report(attention(seq, heads, dim), H200_SXM, "attention")

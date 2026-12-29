"""Softmax over long rows, and LayerNorm.

    python -m tilesight.examples.normalization

* ``softmax_program``: the first loop keeps a running log-sum-exp per row (three passes over the tile: max, exp2,
  sum), the second loop reads the row again and writes ``exp2(x - lse)`` (TileLang
  ``examples/online_softmax/online_softmax.py``).
* ``layer_norm_program``: one row per CTA; sum and sum of squares, then scale, gamma and beta
  (TileLang ``examples/norm/layernorm.py::_layernorm_fwd``).

RMSNorm is in ``reductions``; the online softmax inside attention is in ``fa2`` / ``fa3`` / ``fa4_*``.
"""

from __future__ import annotations

from ..program.builder import KernelBuilder, tiles
from ..program.contract import Program
from ._common import TILELANG_COMMIT, _ceil, report


def softmax_program(rows: int = 8192, cols: int = 32768, block_n: int = 8192, dtype: str = "fp16") -> Program:
    kb = KernelBuilder("main", grid={"row": rows}, threads=128,
                       metadata={"kernel": "softmax", "tilelang_commit": TILELANG_COMMIT,
                                 "reference": "tilelang/examples/online_softmax/online_softmax.py"})
    X, Y = kb.tensor("X", (rows, cols), dtype), kb.tensor("Y", (rows, cols), dtype)
    x = kb.fragment("x", (1, block_n), dtype)
    exp_x = kb.fragment("exp_x", (1, block_n), "fp32")
    row_max, row_sum = kb.fragment("row_max", (1, 1), "fp32"), kb.fragment("row_sum", (1, 1), "fp32")
    lse = kb.fragment("lse", (1, 1), "fp32", carried=True)
    x2, y32 = kb.fragment("x2", (1, block_n), dtype), kb.fragment("y32", (1, block_n), "fp32")
    y = kb.fragment("y", (1, block_n), dtype)
    with kb.loop("n", _ceil(cols, block_n)):
        kb.copy(X[tiles("row"), tiles("n")], x, name="load_X_pass1", actor="threads")
        kb.reduce_max(x, row_max, axis=1, name="max", actor="threads")
        kb.elementwise("exp", [x, row_max], exp_x, (("convert", 1.0, "cuda"), ("fma", 1.0, "cuda"), ("exp2", 1.0, "sfu")),
                       actor="threads")
        kb.reduce_sum(exp_x, row_sum, axis=1, name="sum", actor="threads")
        kb.elementwise("update_lse", [row_max, row_sum, lse], lse,
                       (("sub", 1.0, "cuda"), ("exp2", 1.0, "sfu"), ("add", 1.0, "cuda"), ("log2", 1.0, "sfu"), ("fma", 1.0, "cuda")),
                       actor="threads")
    with kb.loop("n2", _ceil(cols, block_n)):
        kb.copy(X[tiles("row"), tiles("n2")], x2, name="load_X_pass2", actor="threads")
        kb.elementwise("normalize", [x2, lse], y32, (("convert", 1.0, "cuda"), ("fma", 1.0, "cuda"), ("exp2", 1.0, "sfu")),
                       actor="threads")
        kb.cast(y32, y, name="cast_Y", actor="threads")
        kb.copy(y, Y[tiles("row"), tiles("n2")], name="store_Y", actor="threads")
    return kb.program(name="softmax")


def layer_norm_program(rows: int = 16384, hidden: int = 4096, threads: int = 256, dtype: str = "bf16") -> Program:
    kb = KernelBuilder("main", grid={"row": rows}, threads=threads,
                       metadata={"kernel": "layer_norm", "tilelang_commit": TILELANG_COMMIT,
                                 "reference": "tilelang/examples/norm/layernorm.py::_layernorm_fwd"})
    X, Y = kb.tensor("X", (rows, hidden), dtype), kb.tensor("Y", (rows, hidden), dtype)
    gamma, beta = kb.tensor("gamma", (hidden,), dtype), kb.tensor("beta", (hidden,), dtype)
    Mean, Rstd = kb.tensor("mean", (rows, 1), "fp32"), kb.tensor("rstd", (rows, 1), "fp32")
    x_s, y_s = kb.shared("X_smem", (1, hidden), dtype), kb.shared("Y_smem", (1, hidden), dtype)
    g_s, b_s = kb.shared("G_smem", (hidden,), dtype), kb.shared("B_smem", (hidden,), dtype)
    x32, y32 = kb.fragment("X_local", (1, hidden), "fp32"), kb.fragment("Y_local", (1, hidden), "fp32")
    total, square = kb.fragment("sum_row", (1, 1), "fp32"), kb.fragment("sumsq_row", (1, 1), "fp32")
    mean, rstd = kb.fragment("mean_row", (1, 1), "fp32"), kb.fragment("rstd_row", (1, 1), "fp32")
    kb.copy(X[tiles("row"), :], x_s, name="load_X", actor="threads", engine="ldst")
    kb.copy(gamma[:], g_s, name="load_gamma", actor="threads", engine="ldst")
    kb.copy(beta[:], b_s, name="load_beta", actor="threads", engine="ldst")
    kb.copy(x_s, x32, name="read_X", actor="threads")
    kb.reduce_sum(x32, total, axis=1, name="sum", actor="threads")
    kb.reduce("sum_squares", x32, square, axis=1, ops=(("mul", 1.0, "cuda"), ("add", 1.0, "cuda")), actor="threads")
    kb.elementwise("mean", [total], mean, (("mul", 1.0, "cuda"),), actor="threads")
    kb.elementwise("rstd", [square, mean], rstd, (("fma", 2.0, "cuda"), ("add", 1.0, "cuda"), ("rsqrt", 1.0, "sfu")), actor="threads")
    kb.copy(mean, Mean[tiles("row"), :], name="store_mean", actor="threads")
    kb.copy(rstd, Rstd[tiles("row"), :], name="store_rstd", actor="threads")
    kb.elementwise("normalize", [x32, mean, rstd, g_s, b_s], y32,
                   (("sub", 1.0, "cuda"), ("mul", 1.0, "cuda"), ("convert", 2.0, "cuda"), ("fma", 1.0, "cuda")), actor="threads")
    kb.copy(y32, y_s, name="write_Y", actor="threads")
    kb.copy(y_s, Y[tiles("row"), :], name="store_Y", actor="threads", engine="ldst")
    return kb.program(name="layer_norm")


def main() -> None:
    import tilesight as sight
    from tilesight.arch.h200_sxm import H200_SXM

    arch = H200_SXM().set_to_microbench()
    for program in (softmax_program(), layer_norm_program()):
        print(program.name)
        report(sight.analyze(program, arch, options=sight.Options(cache="fast")))


if __name__ == "__main__":
    main()

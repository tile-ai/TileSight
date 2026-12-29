"""GEMV ``y = B x`` with a reduction across threads (TileLang ``examples/gemv/example_gemv.py::splitk_gemv``).

    python -m tilesight.examples.gemv

A CTA handles ``block_n`` rows with ``block_n x reduce_threads`` threads. Each thread adds up its own part of every
K block in registers; after the loop the ``reduce_threads`` partial sums of a row meet in SMEM (``T.atomic_add``).
"""

from __future__ import annotations

from ..program.builder import KernelBuilder, tiles
from ..program.contract import Program
from ._common import TILELANG_COMMIT, _ceil, report


def gemv_program(
    n: int = 16384, k: int = 16384, block_n: int = 16, block_k: int = 128, reduce_threads: int = 16, dtype: str = "fp16",
) -> Program:
    if block_k % reduce_threads:
        raise ValueError("block_k must be a multiple of reduce_threads")
    part = block_k // reduce_threads
    kb = KernelBuilder("main", grid={"n": _ceil(n, block_n)}, threads=block_n * reduce_threads,
                       metadata={"kernel": "gemv", "tilelang_commit": TILELANG_COMMIT,
                                 "reference": "tilelang/examples/gemv/example_gemv.py::splitk_gemv"})
    X, B, Y = kb.tensor("x", (k,), dtype), kb.tensor("B", (n, k), dtype), kb.tensor("y", (n, 1), dtype)
    x = kb.fragment("x_r", (block_k,), dtype)
    b = kb.fragment("B_r", (block_n, block_k), dtype)
    partial = kb.fragment("partial", (block_n, reduce_threads), "fp32", carried=True)
    partial_s = kb.shared("partial_shared", (block_n, reduce_threads), "fp32")
    total, y = kb.fragment("total", (block_n, 1), "fp32"), kb.fragment("y_r", (block_n, 1), dtype)
    with kb.loop("k", _ceil(k, block_k)) as loop:
        kb.copy(X[tiles("k")], x, name="load_x", actor="threads")
        kb.copy(B[tiles("n"), tiles("k")], b, name="load_B", actor="threads")
        # per output element: `part` products, each with two conversions to FP32
        kb.elementwise("accumulate", [kb.mapped(b, {"sum": part}), kb.mapped(x, {"sum": part}), partial], partial,
                       (("convert", 2.0 * part, "cuda"), ("fma", float(part), "cuda")), actor="threads")
        with loop.epilogue():
            kb.copy(partial, partial_s, name="share_partial", actor="threads")
            kb.reduce_sum(partial_s, total, axis=1, name="reduce_threads", actor="threads")
            kb.cast(total, y, name="cast_y", actor="threads")
            kb.copy(y, Y[tiles("n"), :], name="store_y", actor="threads")
    return kb.program(name="gemv")


def main() -> None:
    import tilesight as sight
    from tilesight.arch.h200_sxm import H200_SXM

    report(sight.analyze(gemv_program(), H200_SXM().set_to_microbench(), options=sight.Options(cache="fast")), op="main/k/load_B")


if __name__ == "__main__":
    main()

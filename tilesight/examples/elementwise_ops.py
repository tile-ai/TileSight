"""Elementwise kernels with one input, and with a broadcast second input.

    python -m tilesight.examples.elementwise_ops

The tile loop is that of TileLang ``examples/elementwise/example_elementwise_add.py``: global -> registers, compute
in FP32, registers -> global. Functions of one input: relu (one max) and gelu in the tanh form,
``0.5 x (1 + tanh(a (x + b x^3)))``, with the tanh written as an exponential and a reciprocal. ``add_bias_program`` adds one value per column.
"""

from __future__ import annotations

from ..program.builder import KernelBuilder, tiles
from ..program.contract import Program
from ._common import TILELANG_COMMIT, _ceil, report

_OPS = {
    "relu": (("max", 1.0, "cuda"),),
    # u = c x (1 + b x^2), h = exp2(u), y = x - x / (h + 1), with the constants merged into c
    "gelu": (("mul", 4.0, "cuda"), ("fma", 1.0, "cuda"), ("exp2", 1.0, "sfu"), ("add", 2.0, "cuda"), ("rcp", 1.0, "sfu")),
}
_REFERENCE = "tilelang/examples/elementwise/example_elementwise_add.py"


def elementwise_unary_program(
    m: int = 8192, n: int = 8192, function: str = "relu", block_m: int = 64, block_n: int = 256, dtype: str = "fp16",
) -> Program:
    """``Y = function(X)`` with ``function`` in ``relu``, ``gelu``."""

    if function not in _OPS:
        raise ValueError("function must be one of %s" % ", ".join(sorted(_OPS)))
    kb = KernelBuilder("main", grid={"n": _ceil(n, block_n), "m": _ceil(m, block_m)}, threads=256,
                       metadata={"kernel": function, "reference": _REFERENCE, "tilelang_commit": TILELANG_COMMIT})
    X, Y = kb.tensor("X", (m, n), dtype), kb.tensor("Y", (m, n), dtype)
    x, x32 = kb.fragment("x", (block_m, block_n), dtype), kb.fragment("x32", (block_m, block_n), "fp32")
    y32, y = kb.fragment("y32", (block_m, block_n), "fp32"), kb.fragment("y", (block_m, block_n), dtype)
    kb.copy(X["m", "n"], x, name="load_X", actor="threads")
    kb.cast(x, x32, name="cast_in", actor="threads")
    kb.elementwise(function, [x32], y32, _OPS[function], actor="threads")
    kb.cast(y32, y, name="cast_out", actor="threads")
    kb.copy(y, Y["m", "n"], name="store_Y", actor="threads")
    return kb.program(name=function)


def add_bias_program(m: int = 8192, n: int = 8192, block_m: int = 64, block_n: int = 256, dtype: str = "fp32") -> Program:
    """``Y[i, j] = X[i, j] + bias[j]``: every tile of a column loads the same piece of the bias."""

    kb = KernelBuilder("main", grid={"n": _ceil(n, block_n), "m": _ceil(m, block_m)}, threads=256,
                       metadata={"kernel": "add_bias", "reference": _REFERENCE, "tilelang_commit": TILELANG_COMMIT})
    X, Y, bias = kb.tensor("X", (m, n), dtype), kb.tensor("Y", (m, n), dtype), kb.tensor("bias", (n,), dtype)
    x, y = kb.fragment("x", (block_m, block_n), dtype), kb.fragment("y", (block_m, block_n), dtype)
    b = kb.fragment("b", (block_n,), dtype)
    kb.copy(X["m", "n"], x, name="load_X", actor="threads")
    kb.copy(bias[tiles("n")], b, name="load_bias", actor="threads")
    kb.add(x, b, y, name="add", actor="threads")
    kb.copy(y, Y["m", "n"], name="store_Y", actor="threads")
    return kb.program(name="add_bias")


def main() -> None:
    import tilesight as sight
    from tilesight.arch.h200_sxm import H200_SXM

    arch = H200_SXM().set_to_microbench()
    for program in (elementwise_unary_program(function="relu"), elementwise_unary_program(function="gelu"), add_bias_program()):
        print(program.name)
        report(sight.analyze(program, arch, options=sight.Options(cache="fast")), op="main/load_X")


if __name__ == "__main__":
    main()

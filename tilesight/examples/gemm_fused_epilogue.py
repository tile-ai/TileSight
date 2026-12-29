"""GEMM with a fused epilogue ``C = relu(alpha * A @ B + bias)`` (CUTLASS ``examples/12_gemm_bias_relu``).

    python -m tilesight.examples.gemm_fused_epilogue

The epilogue works on the FP32 accumulator in registers: scale, add one bias per column of C, clamp, convert, store.
``fused=False`` builds the same arithmetic as two launches, a GEMM and an elementwise kernel that reads the
intermediate matrix back; comparing both gives the gain of the fusion.
"""

from __future__ import annotations

from typing import Any

from ..program.builder import KernelBuilder, sequential_program, tiles
from ..program.contract import Program
from ..program.latency_model import tensor_issue
from ._common import _ceil, report
from .gemm import gemm_program

_REFERENCE = "cutlass/examples/12_gemm_bias_relu/gemm_bias_relu.cu"


def _bias_relu(kb: KernelBuilder, x: Any, bias: Any, out: Any, shape: Any, actor: str) -> None:
    """out = relu(x + bias[n]) in FP32, then converted"""

    y = kb.fragment("y", shape, "fp32")
    kb.add(x, bias, y, name="add_bias", actor=actor)
    kb.elementwise("relu", [y], y_pos := kb.fragment("y_pos", shape, "fp32"), (("max", 1.0, "cuda"),), actor=actor)
    kb.cast(y_pos, out, name="cast_C", actor=actor)


def gemm_bias_relu_program(
    m: int = 4096, n: int = 4096, k: int = 4096, block_m: int = 128, block_n: int = 128, block_k: int = 64,
    stages: int = 3, threads: int = 256, dtype: str = "fp16", fused: bool = True, mapper: Any = "linear_block_id",
) -> Program:
    tiles_m, tiles_n = _ceil(m, block_m), _ceil(n, block_n)
    grid, shape = {"n": tiles_n, "m": tiles_m}, (block_m, block_n)
    if not fused:
        gemm = gemm_program(m=m, n=n, k=k, block_m=block_m, block_n=block_n, block_k=block_k, stages=stages,
                            threads=threads, dtype=dtype, mapper=mapper).launches[0]
        eb = KernelBuilder("bias_relu", grid=grid, threads=threads, dispatch_order=mapper,
                           metadata={"kernel": "bias_relu", "reference": _REFERENCE})
        X, D = eb.tensor("C", (m, n), dtype), eb.tensor("D", (m, n), dtype)
        bias = eb.tensor("bias", (n,), "fp32")
        x, x32 = eb.fragment("x", shape, dtype), eb.fragment("x32", shape, "fp32")
        b, out = eb.fragment("bias_r", (block_n,), "fp32"), eb.fragment("out", shape, dtype)
        eb.copy(X["m", "n"], x, name="load_C", actor="threads")
        eb.copy(bias[tiles("n")], b, name="load_bias", actor="threads")
        eb.cast(x, x32, name="cast_X", actor="threads")
        _bias_relu(eb, x32, b, out, shape, "threads")
        eb.copy(out, D["m", "n"], name="store_D", actor="threads")
        return sequential_program((gemm, eb.launch()), name="gemm_then_bias_relu")
    kb = KernelBuilder("main", grid=grid, threads=threads, dispatch_order=mapper,
                       metadata={"kernel": "gemm_bias_relu", "reference": _REFERENCE})
    A, B, C = kb.tensor("A", (m, k), dtype), kb.tensor("B", (k, n), dtype), kb.tensor("C", (m, n), dtype)
    bias = kb.tensor("bias", (n,), "fp32")
    A_s = kb.shared("A_s", (block_m, block_k), dtype, stages=stages)
    B_s = kb.shared("B_s", (block_k, block_n), dtype, stages=stages)
    acc = kb.fragment("acc", shape, "fp32", carried=True)
    b, out = kb.fragment("bias_r", (block_n,), "fp32"), kb.fragment("C_r", shape, dtype)
    with kb.loop("k", _ceil(k, block_k), stages=stages) as loop:
        kb.copy(A["m", "k"], A_s, name="load_A")
        kb.copy(B["k", "n"], B_s, name="load_B")
        kb.gemm(A_s, B_s, acc, name="mma", issue=tensor_issue(0))
        with loop.epilogue():
            kb.copy(bias[tiles("n")], b, name="load_bias", actor="epilogue")
            _bias_relu(kb, acc, b, out, shape, "epilogue")
            kb.copy(out, C["m", "n"], name="store_C")
    return kb.program(name="gemm_bias_relu")


def main() -> None:
    import tilesight as sight
    from tilesight.arch.h200_sxm import H200_SXM

    arch = H200_SXM().set_to_microbench()
    for fused in (True, False):
        print("fused epilogue:" if fused else "two launches:")
        report(sight.analyze(gemm_bias_relu_program(fused=fused), arch, options=sight.Options(cache="fast")))


if __name__ == "__main__":
    main()

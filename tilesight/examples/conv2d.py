"""2-D convolution: as an implicit GEMM on tensor cores, and direct depthwise on CUDA cores.

    python -m tilesight.examples.conv2d

* ``conv2d_im2col_program``: NHWC, filters ``(kh, kw, c, f)``; one tile is ``block_m`` output pixels x ``block_n``
  filters, and the loop walks the filter positions and, inside, the input channels, so every step is a GEMM of an
  im2col tile (TileLang ``examples/convolution/example_convolution.py``).
* ``conv2d_depthwise_program``: one filter per channel; a tile loads its input window with the halo, and every output
  element does ``kh x kw`` FMAs (CUTLASS ``examples/46_depthwise_simt_conv2dfprop``).

Approximations, because a tile is identified by whole work-axis indices:

* im2col reads the same ``block_m`` pixels for every filter position. The requested bytes are exact; that the window
  of another position is shifted by up to ``kw - 1`` pixels and ``kh - 1`` rows is not seen by the cache model.
  For this reason only stride 1 is accepted (a larger stride reads different pixels at every position).
* depthwise gives each tile its own copy of the halo. The requested bytes are exact; reuse of the halo between
  neighbouring tiles is not credited, so L2 misses are an upper bound.
"""

from __future__ import annotations

from ..program.builder import KernelBuilder, tiles
from ..program.contract import Program
from ..program.latency_model import tensor_issue
from ._common import TILELANG_COMMIT, _ceil, report


def conv2d_im2col_program(
    batch: int = 128, height: int = 64, width: int = 64, channels: int = 128, filters: int = 128, kernel: int = 3,
    block_m: int = 64, block_n: int = 128, block_k: int = 32, stages: int = 3, threads: int = 256, dtype: str = "fp16",
) -> Program:
    """Stride 1, "same" padding: the output has ``height x width`` pixels."""

    if channels % block_k:
        raise ValueError("channels must be a multiple of block_k")
    pixels, positions = batch * height * width, kernel * kernel
    kb = KernelBuilder("main", grid={"f": _ceil(filters, block_n), "p": _ceil(pixels, block_m)}, threads=threads,
                       metadata={"kernel": "conv2d_im2col", "tilelang_commit": TILELANG_COMMIT,
                                 "reference": "tilelang/examples/convolution/example_convolution.py"})
    X = kb.tensor("data", (pixels, channels), dtype)
    W = kb.tensor("kernel", (positions, channels, filters), dtype)
    Y = kb.tensor("out", (pixels, filters), dtype)
    x = kb.shared("data_shared", (block_m, block_k), dtype, stages=stages)
    w = kb.shared("kernel_shared", (block_k, block_n), dtype, stages=stages)
    y = kb.shared("out_shared", (block_m, block_n), dtype)
    acc = kb.fragment("out_local", (block_m, block_n), "fp32", carried=True)
    with kb.loop("position", positions) as outer:
        with kb.loop("c", channels // block_k, stages=stages):
            kb.copy(X["p", "c"], x, name="im2col")
            kb.copy(W["position", tiles("c"), tiles("f")], w, name="load_kernel")
            kb.gemm(x, w, acc, name="mma", issue=tensor_issue(0))
        with outer.epilogue():
            kb.copy(acc, y, name="acc_to_shared", actor="epilogue")
            kb.copy(y, Y["p", "f"], name="store_out")
    return kb.program(name="conv2d_im2col")


def conv2d_depthwise_program(
    batch: int = 32, height: int = 64, width: int = 64, channels: int = 256, kernel: int = 3,
    block_h: int = 8, block_w: int = 8, block_c: int = 64, threads: int = 256, dtype: str = "fp16",
) -> Program:
    """Stride 1; a CTA computes ``block_h x block_w`` pixels of ``block_c`` channels."""

    tiles_h, tiles_w = _ceil(height, block_h), _ceil(width, block_w)
    halo_h, halo_w = block_h + kernel - 1, block_w + kernel - 1
    kb = KernelBuilder("main", grid={"c": _ceil(channels, block_c), "x": tiles_w, "y": tiles_h, "batch": batch}, threads=threads,
                       metadata={"kernel": "conv2d_depthwise",
                                 "reference": "cutlass/examples/46_depthwise_simt_conv2dfprop"})
    X = kb.tensor("data_with_halo", (batch, tiles_h * halo_h, tiles_w * halo_w, channels), dtype)
    W = kb.tensor("kernel", (kernel, kernel, channels), dtype)
    Y = kb.tensor("out", (batch, height, width, channels), dtype)
    x = kb.shared("data_shared", (halo_h, halo_w, block_c), dtype)
    w = kb.fragment("kernel_r", (kernel, kernel, block_c), dtype)
    acc = kb.fragment("acc", (block_h, block_w, block_c), "fp32")
    y = kb.fragment("out_r", (block_h, block_w, block_c), dtype)
    kb.copy(X["batch", tiles("y"), tiles("x"), tiles("c")], x, name="load_data", engine="ldst", actor="threads")
    kb.copy(W[:, :, tiles("c")], w, name="load_kernel", actor="threads")
    kb.elementwise("window", [kb.mapped(x, {"window": kernel}), kb.mapped(w, {"window": kernel})], acc,
                   (("fma", float(kernel * kernel), "cuda"),), actor="threads")
    kb.cast(acc, y, name="cast_out", actor="threads")
    kb.copy(y, Y["batch", tiles("y"), tiles("x"), tiles("c")], name="store_out", actor="threads")
    return kb.program(name="conv2d_depthwise")


def main() -> None:
    import tilesight as sight
    from tilesight.arch.h200_sxm import H200_SXM

    arch = H200_SXM().set_to_microbench()
    for program, op in ((conv2d_im2col_program(), "main/position/c/im2col"), (conv2d_depthwise_program(), "main/load_data")):
        print(program.name)
        report(sight.analyze(program, arch, options=sight.Options(cache="fast")), op=op)


if __name__ == "__main__":
    main()

"""GEMM with 8-bit operands, block scaling, and packed 2/4-bit weights.

    python -m tilesight.examples.gemm_quantized

* ``gemm_int8_program``: int8 operands, int32 accumulator and result (TileLang ``examples/gemm`` with ``dtype=int8``).
* ``gemm_fp8_blockscaled_program``: FP8 operands with one FP32 scale per row of A and 128 columns of K, and one per
  128 x 128 block of B; every K block is scaled and added to a second accumulator (TileLang
  ``examples/deepseek_deepgemm/example_deepgemm_fp8_2xAcc.py``, after DeepGEMM's 1x128 / 128x128 kernel).
* ``gemm_packed_weight_program``: int8 activations, 2- or 4-bit weights packed in bytes and unpacked to int8 on chip
  (TileLang ``examples/bitnet-1.58b/kernel_benchmark/tilelang_bitnet_158_int8xint2_prefill.py``).

A dtype has at least one byte here. Packed weights are therefore a tensor of bytes, and the unpacking is written
out as the source does it. Tensor cores that take 4-bit operands or tables directly are not expressible.
"""

from __future__ import annotations

from typing import Any

from ..program.builder import KernelBuilder, tiles
from ..program.contract import PanelSwizzle, Program
from ..program.latency_model import tensor_issue
from ._common import TILELANG_COMMIT, _ceil, report


def gemm_int8_program(
    m: int = 4096, n: int = 4096, k: int = 4096, block_m: int = 128, block_n: int = 128, block_k: int = 64,
    stages: int = 3, threads: int = 256, mapper: Any = "linear_block_id",
) -> Program:
    """int8 x int8 -> int32, stored as int32."""

    kb = KernelBuilder("main", grid={"n": _ceil(n, block_n), "m": _ceil(m, block_m)}, threads=threads, dispatch_order=mapper,
                       metadata={"kernel": "gemm_int8", "reference": "tilelang/examples/gemm/example_gemm.py",
                                 "tilelang_commit": TILELANG_COMMIT})
    A = kb.tensor("A", (m, k), "int8")
    B = kb.tensor("B", (k, n), "int8")
    C = kb.tensor("C", (m, n), "int32")
    A_s = kb.shared("A_s", (block_m, block_k), "int8", stages=stages)
    B_s = kb.shared("B_s", (block_k, block_n), "int8", stages=stages)
    acc = kb.fragment("acc", (block_m, block_n), "int32", carried=True)
    with kb.loop("k", _ceil(k, block_k), stages=stages) as loop:
        kb.copy(A["m", "k"], A_s, name="load_A")
        kb.copy(B["k", "n"], B_s, name="load_B")
        kb.gemm(A_s, B_s, acc, name="mma", accumulation_dtype="int32", issue=tensor_issue(0))
        with loop.epilogue():
            kb.copy(acc, C["m", "n"], name="store_C")
    return kb.program(name="gemm_int8")


def gemm_fp8_blockscaled_program(
    m: int = 4096, n: int = 4096, k: int = 4096, block_m: int = 64, block_n: int = 128, stages: int = 4,
    out_dtype: str = "bf16", threads: int = 128,
) -> Program:
    """``acc += mma(A, B) * (scale_a[row] * scale_b)`` for every 128 columns of K; the MMA result is not carried."""

    block_k = 128
    if block_n != 128:
        raise ValueError("a tile takes one scale of B: block_n must be 128")
    tiles_m, tiles_n, tiles_k = _ceil(m, block_m), _ceil(n, block_n), _ceil(k, block_k)
    kb = KernelBuilder("main", grid={"n": tiles_n, "m": tiles_m}, threads=threads, dispatch_order=PanelSwizzle(row_panel=10, column_panel=1),
                       metadata={"kernel": "gemm_fp8_blockscaled", "tilelang_commit": TILELANG_COMMIT,
                                 "reference": "tilelang/examples/deepseek_deepgemm/example_deepgemm_fp8_2xAcc.py"})
    A = kb.tensor("A", (m, k), "fp8_e4m3")
    B = kb.tensor("B", (n, k), "fp8_e4m3")
    scales_a = kb.tensor("scales_a", (m, tiles_k), "fp32")
    scales_b = kb.tensor("scales_b", (tiles_n, tiles_k), "fp32")
    C = kb.tensor("C", (m, n), out_dtype)
    A_s = kb.shared("A_s", (block_m, block_k), "fp8_e4m3", stages=stages)
    B_s = kb.shared("B_s", (block_n, block_k), "fp8_e4m3", stages=stages)
    C_s = kb.shared("C_s", (block_m, block_n), out_dtype)
    scale_a = kb.fragment("scale_a", (block_m, 1), "fp32")
    scale_b = kb.fragment("scale_b", (1, 1), "fp32")
    block = kb.fragment("block", (block_m, block_n), "fp32")
    acc = kb.fragment("acc", (block_m, block_n), "fp32", carried=True)
    with kb.loop("k", tiles_k, stages=stages) as loop:
        kb.copy(A["m", "k"], A_s, name="load_A")
        kb.copy(B["n", "k"], B_s, name="load_B")
        kb.gemm(A_s, B_s, block, transpose_b=True, name="mma", issue=tensor_issue(0))
        kb.copy(scales_a[tiles("m"), tiles("k")], scale_a, name="load_scale_a", actor="scale")
        kb.copy(scales_b[tiles("n"), tiles("k")], scale_b, name="load_scale_b", actor="scale")
        kb.mul(scale_a, scale_b, scale_a_b := kb.fragment("scale_ab", (block_m, 1), "fp32"), name="scale", actor="scale")
        kb.fma(block, scale_a_b, acc, acc, name="accumulate", actor="scale")
        with loop.epilogue():
            kb.copy(acc, C_s, name="acc_to_shared", actor="epilogue")
            kb.copy(C_s, C["m", "n"], name="store_C")
    return kb.program(name="gemm_fp8_blockscaled")


def gemm_packed_weight_program(
    m: int = 4096, n: int = 4096, k: int = 4096, bits: int = 2, block_m: int = 64, block_n: int = 64, block_k: int = 64,
    stages: int = 2, threads: int = 128,
) -> Program:
    """int8 x packed ``bits``-bit weights: load bytes to SMEM, unpack in registers, write int8 to SMEM, int8 MMA."""

    if bits not in (2, 4):
        raise ValueError("bits must be 2 or 4")
    per_byte = 8 // bits
    if k % per_byte or block_k % per_byte:
        raise ValueError("k and block_k must be multiples of %d" % per_byte)
    kb = KernelBuilder("main", grid={"n": _ceil(n, block_n), "m": _ceil(m, block_m)}, threads=threads,
                       dispatch_order=PanelSwizzle(row_panel=10, column_panel=1),
                       metadata={"kernel": "gemm_int8xint%d" % bits, "tilelang_commit": TILELANG_COMMIT,
                                 "reference": "tilelang/examples/bitnet-1.58b/kernel_benchmark/"
                                              "tilelang_bitnet_158_int8xint2_prefill.py"})
    A = kb.tensor("A", (m, k), "int8")
    B = kb.tensor("B_packed", (n, k // per_byte), "uint8")
    C = kb.tensor("C", (m, n), "int32")
    A_s = kb.shared("A_s", (block_m, block_k), "int8", stages=stages)
    packed_s = kb.shared("B_packed_s", (block_n, block_k // per_byte), "uint8", stages=stages)
    packed = kb.fragment("B_packed_r", (block_n, block_k // per_byte), "uint8")
    unpacked = kb.fragment("B_r", (block_n, block_k), "int8")
    B_s = kb.shared("B_s", (block_n, block_k), "int8", stages=stages)
    C_s = kb.shared("C_s", (block_m, block_n), "int32")
    acc = kb.fragment("acc", (block_m, block_n), "int32", carried=True)
    with kb.loop("k", _ceil(k, block_k), stages=stages) as loop:
        kb.copy(A["m", "k"], A_s, name="load_A", engine="cp_async")
        kb.copy(B["n", "k"], packed_s, name="load_B", engine="cp_async")
        kb.copy(packed_s, packed, name="read_packed", actor="unpack")
        # one LOP3 (shift and mask) and one VSUB4 for every four int8 values
        kb.elementwise("unpack", [kb.mapped(packed, {"packed_elements": per_byte})], unpacked,
                       (("logic", 0.25, "cuda"), ("sub", 0.25, "cuda")), compute_dtype="int32", actor="unpack")
        kb.copy(unpacked, B_s, name="write_B", actor="unpack")
        kb.gemm(A_s, B_s, acc, transpose_b=True, name="mma", accumulation_dtype="int32", issue=tensor_issue(0))
        with loop.epilogue():
            kb.copy(acc, C_s, name="acc_to_shared", actor="epilogue")
            kb.copy(C_s, C["m", "n"], name="store_C", engine="ldst")
    return kb.program(name="gemm_int8xint%d" % bits)


def main() -> None:
    import tilesight as sight
    from tilesight.arch.h200_sxm import H200_SXM

    arch = H200_SXM().set_to_microbench()
    for program in (gemm_int8_program(), gemm_fp8_blockscaled_program(), gemm_packed_weight_program(bits=2)):
        print(program.name)
        report(sight.analyze(program, arch, options=sight.Options(cache="fast")), op="main/k/load_B")


if __name__ == "__main__":
    main()

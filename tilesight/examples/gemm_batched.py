"""Batched GEMM ``C[b] = A[b] @ B[b]`` in one launch (TileLang ``examples/grouped_gemm/example_grouped_gemm_fwd.py``).

    python -m tilesight.examples.gemm_batched

The grouped kernel of TileLang walks the tiles of all groups in one grid. Here every group has the same M, so the
group is a work axis: ``A`` and ``C`` are the concatenated tensors seen as ``(batch, m, k)`` and ``(batch, m, n)``.
Set ``shared_b=True`` for one ``B`` used by all batches.

Not expressed: groups of different M (the tensor index of a work axis is a projection, it cannot follow a table of
offsets), and the prefix scan with which the kernel finds its group.
"""

from __future__ import annotations

from typing import Any

from ..program.builder import KernelBuilder, tiles
from ..program.contract import Program
from ..program.latency_model import tensor_issue
from ._common import TILELANG_COMMIT, _ceil, report


def gemm_batched_program(
    batch: int = 8, m: int = 1024, n: int = 1024, k: int = 1024,
    block_m: int = 128, block_n: int = 128, block_k: int = 64, stages: int = 2, threads: int = 128,
    dtype: str = "fp16", accumulation_dtype: str = "fp32", shared_b: bool = False, mapper: Any = "linear_block_id",
) -> Program:
    """The M tiles are the fastest grid axis, then the batch, then N (``T.Kernel(total_m_blocks, N / block_N)``)."""

    kb = KernelBuilder("main", grid={"m": _ceil(m, block_m), "batch": batch, "n": _ceil(n, block_n)}, threads=threads,
                       dispatch_order=mapper,
                       metadata={"kernel": "gemm_batched", "tilelang_commit": TILELANG_COMMIT,
                                 "reference": "tilelang/examples/grouped_gemm/example_grouped_gemm_fwd.py"})
    A = kb.tensor("A", (batch, m, k), dtype)
    B = kb.tensor("B", (k, n) if shared_b else (batch, k, n), dtype)
    C = kb.tensor("C", (batch, m, n), dtype)
    A_s = kb.shared("A_s", (block_m, block_k), dtype, stages=stages)
    B_s = kb.shared("B_s", (block_k, block_n), dtype, stages=stages)
    acc = kb.fragment("acc", (block_m, block_n), accumulation_dtype, carried=True)
    C_r = kb.fragment("C_r", (block_m, block_n), dtype)
    with kb.loop("k", _ceil(k, block_k), stages=stages) as loop:
        kb.copy(A["batch", tiles("m"), tiles("k")], A_s, name="load_A")
        kb.copy(B[tiles("k"), tiles("n")] if shared_b else B["batch", tiles("k"), tiles("n")], B_s, name="load_B")
        kb.gemm(A_s, B_s, acc, name="mma", accumulation_dtype=accumulation_dtype, issue=tensor_issue(0))
        with loop.epilogue():
            kb.cast(acc, C_r, name="cast_C", actor="epilogue")
            kb.copy(C_r, C["batch", tiles("m"), tiles("n")], name="store_C")
    return kb.program(name="gemm_batched")


def main() -> None:
    import tilesight as sight
    from tilesight.arch.h200_sxm import H200_SXM

    for shared in (False, True):
        program = gemm_batched_program(shared_b=shared)
        print("one B for all batches:" if shared else "one B per batch:")
        report(sight.analyze(program, H200_SXM().set_to_microbench(), options=sight.Options(cache="fast")), op="main/k/load_B")


if __name__ == "__main__":
    main()

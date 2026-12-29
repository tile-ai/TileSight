"""Persistent, warp-specialised GEMM: one CTA per SM walks many tiles.

    python -m tilesight.examples.gemm_persistent

Tiles and their assignment follow TileLang ``examples/gemm/example_gemm_persistent.py`` (CTA ``i`` takes the tiles
``i, i + sms, i + 2 sms, ...`` of a grid walked in groups of 8). The warp specialisation follows the CUTLASS SM90
cooperative kernel (``KernelTmaWarpSpecializedCooperative``): a producer that issues the TMA loads and runs ahead into
the next tile, and consumers that share one tile and meet at a barrier before the epilogue. The full and empty
barriers of the SMEM ring need no statement: they are the buffer dependencies of ``stages`` slots.

``persistent=False`` launches one CTA per tile instead.
"""

from __future__ import annotations

from ..program.builder import KernelBuilder
from ..program.contract import PanelSwizzle, Persistent, Program, UnitPipeline
from ..program.latency_model import tensor_issue
from ._common import TILELANG_COMMIT, _ceil, report


def gemm_persistent_program(
    m: int = 4096, n: int = 4096, k: int = 4096, sms: int = 132, persistent: bool = True,
    block_m: int = 128, block_n: int = 256, block_k: int = 64, stages: int = 3, threads: int = 384, dtype: str = "fp16",
) -> Program:
    """``sms`` is the number of SMs of the GPU, and of CTAs of the launch."""

    tiles_m, tiles_n = _ceil(m, block_m), _ceil(n, block_n)
    count = tiles_m * tiles_n
    partitions = tuple(tuple((i, i + 1) for i in range(cta, count, sms)) for cta in range(min(sms, count)))
    kb = KernelBuilder("main", grid={"n": tiles_n, "m": tiles_m}, threads=threads, dispatch_order=PanelSwizzle(row_panel=8, column_panel=1),
                       scheduler=Persistent(partitions) if persistent else "static_dispatch",
                       unit_pipeline=UnitPipeline(producer_prefetch=True, accumulators=1) if persistent else None,
                       metadata={"kernel": "gemm_persistent", "tilelang_commit": TILELANG_COMMIT,
                                 "reference": "tilelang/examples/gemm/example_gemm_persistent.py"})
    A, B, C = kb.tensor("A", (m, k), dtype), kb.tensor("B", (k, n), dtype), kb.tensor("C", (m, n), dtype)
    A_s = kb.shared("A_shared", (block_m, block_k), dtype, stages=stages)
    B_s = kb.shared("B_shared", (block_k, block_n), dtype, stages=stages)
    acc = kb.fragment("C_local", (block_m, block_n), "fp32", carried=True)
    C_r, C_s = kb.fragment("C_cast", (block_m, block_n), dtype), kb.shared("C_shared", (block_m, block_n), dtype)
    with kb.loop("k", _ceil(k, block_k), stages=stages) as loop:
        kb.copy(A["m", "k"], A_s, name="load_A", actor="producer")
        kb.copy(B["k", "n"], B_s, name="load_B", actor="producer")
        kb.gemm(A_s, B_s, acc, name="mma", actor="consumer", issue=tensor_issue(1))
        with loop.epilogue():
            kb.sync("consumers_done", "barrier", actor="consumer")
            kb.cast(acc, C_r, name="cast_C", actor="consumer")
            kb.copy(C_r, C_s, name="C_to_shared", actor="consumer")
            kb.copy(C_s, C["m", "n"], name="store_C", actor="consumer")
    return kb.program(name="gemm_persistent" if persistent else "gemm_one_cta_per_tile")


def main() -> None:
    import tilesight as sight
    from tilesight.arch.h200_sxm import H200_SXM

    arch = H200_SXM().set_to_microbench()
    for persistent in (True, False):
        program = gemm_persistent_program(sms=arch.sm_count, persistent=persistent)
        print(program.name)
        report(sight.analyze(program, arch, options=sight.Options(cache="fast"), context=sight.Context(latency_model="arch")))


if __name__ == "__main__":
    main()

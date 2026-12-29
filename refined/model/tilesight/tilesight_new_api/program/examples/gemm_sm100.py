"""GEMM on Blackwell SM100: TMA into an SMEM ring, ``tcgen05.mma`` into a TMEM accumulator, TMEM -> register epilogue.

Follows the CUTLASS SM100 warp-specialised mainloops (``KernelTmaWarpSpecialized1SmSm100`` /
``KernelTmaWarpSpecialized2SmSm100``): a producer warp issues the TMA loads of each K block into a ``stages``-deep
SMEM ring, one MMA warp issues ``tcgen05.mma`` asynchronously (``tensor_wait_depth=1``: the next K block is issued
before the previous one completes) and accumulates into Tensor Memory, and the epilogue warps drain the accumulator
with ``tcgen05.ld``, convert it and store C.

``mma_m x mma_n`` is the kernel-name MMA tile.  ``cta_group=2`` is the ``cta_group::2`` (``..._2sm``) kernel: the
MMA tile spans the two CTAs of a ``(2, 1, 1)`` cluster -- each CTA holds half of A's rows and half of B's columns in
its own SMEM and half of the accumulator in its own TMEM -- so one work unit is the cluster and occupies two SMs
(the analysis gives a cluster work unit its CTAs' per-SM compute, bandwidth and on-chip capacity).

The multi-buffered TMEM accumulator, which lets the epilogue of one tile run under the mainloop of the next, is a
launch declaration: ``unit_pipeline=UnitPipeline(True, sm100_accumulator_stages(mma_m, mma_n, cta_group))``.

Not expressed: TMA multicast inside larger clusters (L1.5 groups see the sharing through the launch order), the
CLC dynamic tile scheduler (``mapper`` gives a static order) and the SMEM staging of the TMA store (C is stored
from registers, as in ``gemm_program``).

    python -m tilesight.tilesight_new_api.program.examples.gemm_sm100
"""

from __future__ import annotations

from typing import Any, Optional

from ..builder import KernelBuilder
from ..contract import Program, UnitPipeline
from ..latency_model import LOAD_PROTOCOL, tensor_issue
from ._common import _ceil, report


def gemm_sm100_program(
    m: int = 8192, n: int = 8192, k: int = 8192,
    mma_m: int = 128, mma_n: int = 128, block_k: int = 64,
    stages: int = 4, cta_group: int = 1, dtype: str = "bf16", accumulation_dtype: str = "fp32",
    mapper: Any = "linear_block_id", threads: int = 192, tensor_wait_depth: int = 1,
    load_protocol: Optional[str] = None, unit_pipeline: Optional[UnitPipeline] = None,
) -> Program:
    """``C = A @ B`` with a TMEM accumulator; ``cta_group`` in {1, 2} (1-SM or 2-SM MMA)."""

    if cta_group not in (1, 2):
        raise ValueError("cta_group must be 1 or 2")
    tiles_m, tiles_n, tiles_k = _ceil(m, mma_m), _ceil(n, mma_n), _ceil(k, block_k)
    metadata = {"kernel": "gemm_sm100", "target": "B200 (SM100)", "cta_group": cta_group,
                "reference": "cutlass/include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp"}
    if load_protocol is not None:
        metadata[LOAD_PROTOCOL] = load_protocol
    kb = KernelBuilder("main", grid={"n": tiles_n, "m": tiles_m}, threads=threads, cluster=(cta_group, 1, 1),
                       requires_arch=("tmem", "tcgen05"), dispatch_order=mapper, metadata=metadata,
                       unit_pipeline=unit_pipeline)
    A = kb.tensor("A", (m, k), dtype)
    B = kb.tensor("B", (k, n), dtype)
    C = kb.tensor("C", (m, n), dtype)
    A_s = kb.shared("A_shared", (mma_m, block_k), dtype, stages=stages)     # split across the cluster's CTAs
    B_s = kb.shared("B_shared", (block_k, mma_n), dtype, stages=stages)
    acc = kb.tmem("acc_tmem", (mma_m, mma_n), accumulation_dtype, carried=True)
    acc_r = kb.fragment("acc_reg", (mma_m, mma_n), accumulation_dtype)
    C_r = kb.fragment("C_reg", (mma_m, mma_n), dtype)
    with kb.loop("k", tiles_k, stages=stages) as loop:
        kb.copy(A["m", "k"], A_s, name="load_A", actor="producer")
        kb.copy(B["k", "n"], B_s, name="load_B", actor="producer")
        kb.gemm(A_s, B_s, acc, name="mma", actor="mma", compute_dtype=dtype, accumulation_dtype=accumulation_dtype,
                issue=tensor_issue(tensor_wait_depth))
        with loop.epilogue():
            kb.copy(acc, acc_r, name="tmem_ld_acc", actor="epilogue")
            kb.cast(acc_r, C_r, name="cast_C", actor="epilogue")
            kb.copy(C_r, C["m", "n"], name="store_C", engine="ldst", actor="epilogue")
    return kb.program(name="gemm_sm100_%dsm" % cta_group)


def sm100_accumulator_stages(mma_m: int, mma_n: int, cta_group: int = 1) -> int:
    """CUTLASS SM100 ``AccumulatorPipelineStageCount``: TMEM accumulator buffers per CTA.

    ``sm100_umma_builder.inl`` (CUTLASS v4.8): with a 2-SM MMA or an MMA M above 64, the 128 x 512 TMEM columns
    divided by the CTA tile (``mma_m / cta_group`` x ``mma_n``); for a 1-SM MMA with M = 64,
    ``512 / mma_n x 2``; capped at 4.
    """

    if cta_group not in (1, 2):
        raise ValueError("cta_group must be 1 or 2")
    if cta_group == 2 or mma_m > 64:
        stages = 128 * 512 // ((mma_m // cta_group) * mma_n)
    else:
        stages = 512 // mma_n * 2
    if stages < 1:
        raise ValueError("a %dx%d accumulator does not fit in TMEM" % (mma_m, mma_n))
    return min(4, stages)


def main() -> None:
    import tilesight as sight
    from tilesight.arch.b200 import B200

    arch = B200().set_to_microbench()
    options = sight.Options(cache="fast", ii_mode="periodic_best")
    for cta_group, (mm, nn) in ((1, (128, 128)), (2, (256, 128))):
        program = gemm_sm100_program(m=8192, n=8192, k=8192, mma_m=mm, mma_n=nn, stages=4, cta_group=cta_group)
        result = sight.analyze(program, arch, options=options, context=sight.Context(latency_model="arch"))
        print("cta_group=%d %dx%d:" % (cta_group, mm, nn))
        report(result, loop="main/k", op="main/k/mma")


if __name__ == "__main__":
    main()

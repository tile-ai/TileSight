"""GEMM ``C = A @ B`` (TileLang ``examples/gemm/example_gemm.py``).

    python -m tilesight.tilesight_new_api.program.examples.gemm
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from ..builder import KernelBuilder
from ..contract import Program, UnitPipeline
from ..latency_model import LOAD_PROTOCOL, tensor_issue
from ._common import TILELANG_COMMIT, _ceil, report

# ---------------------------------------------------------------------------
# GEMM  (reference: tilelang/examples/gemm/example_gemm.py)
# ---------------------------------------------------------------------------


def gemm_program(
    m: int = 4096, n: int = 4096, k: int = 4096,
    block_m: int = 128, block_n: int = 128, block_k: int = 64,
    stages: int = 3, dtype: str = "fp16", accumulation_dtype: str = "fp32",
    mapper: Any = "linear_block_id", threads: int = 256, tensor_wait_depth: int = 0,
    cluster: Tuple[int, ...] = (1, 1, 1), load_protocol: Optional[str] = None,
    unit_pipeline: Optional[UnitPipeline] = None,
) -> Program:
    """``C = A @ B``: TMA loads into a ``stages``-deep SMEM ring, tensor-core MMA, register epilogue.

    ``mapper`` is the block mapper that decides the launch order of the (m, n)
    tiles (``linear_block_id`` by default; e.g. ``PanelSwizzle`` for a CUTLASS
    style swizzle).  It changes cache reuse, not the amount of work.

    Tail tiles along M/N become work groups and the K tail an averaged
    per-execution fraction; both are derived by the builder from the tensor
    and tile shapes.

    ``tensor_wait_depth`` is MMA issue metadata read only by ``Context.latency_model``:
    0 is TileLang's ``wait<0>`` after every ``T.gemm``; CUTLASS SM90 mainloops keep
    one batch in flight (``tensor_wait_depth=1``).

    ``load_protocol`` (launch metadata, read by ``Context(latency_model="arch")``) names the kernel's
    global->on-chip load protocol when it differs from the architecture's default: ``"tma_mbarrier"``,
    ``"cp_async_bar"`` (CUTLASS 2.x multistage) or ``"buffer_lds"`` (AMD CK); see
    ``tilesight/arch/measured_latency.py``.

    ``cluster`` is passed to the launch: a cluster of CTAs is analysed as one work
    unit of ``block_m x block_n`` on ``sm_count / cluster_size`` slots (e.g. a CUTLASS
    SM100 2-SM kernel, whose MMA tile spans both CTAs, uses ``cluster=(2, 1, 1)``).

    ``unit_pipeline`` is passed to the launch: how consecutive tiles on one SM overlap
    (``UnitPipeline``, docs/features.md), e.g. ``cutlass_sm90_unit_pipeline(kernel_name)``
    for a CUTLASS SM90 persistent kernel or ``UnitPipeline(True, sm100_accumulator_stages(...))`` for
    SM100.  ``None`` leaves it to ``Options.unit_overlap``.
    """

    tiles_m, tiles_n, tiles_k = _ceil(m, block_m), _ceil(n, block_n), _ceil(k, block_k)
    metadata = {"kernel": "gemm", "reference": "tilelang/examples/gemm/example_gemm.py",
                "tilelang_commit": TILELANG_COMMIT}
    if load_protocol is not None:
        metadata[LOAD_PROTOCOL] = load_protocol
    kb = KernelBuilder("main", grid={"n": tiles_n, "m": tiles_m}, threads=threads, dispatch_order=mapper, cluster=cluster,
                       metadata=metadata, unit_pipeline=unit_pipeline)
    A = kb.tensor("A", (m, k), dtype)
    B = kb.tensor("B", (k, n), dtype)
    C = kb.tensor("C", (m, n), dtype)
    A_s = kb.shared("A_s", (block_m, block_k), dtype, stages=stages)
    B_s = kb.shared("B_s", (block_k, block_n), dtype, stages=stages)
    acc = kb.fragment("acc", (block_m, block_n), accumulation_dtype, carried=True)
    C_r = kb.fragment("C_r", (block_m, block_n), dtype)
    with kb.loop("k", tiles_k, stages=stages) as loop:
        kb.copy(A["m", "k"], A_s, name="load_A")
        kb.copy(B["k", "n"], B_s, name="load_B")
        kb.gemm(A_s, B_s, acc, name="mma", compute_dtype=dtype, accumulation_dtype=accumulation_dtype,
                issue=tensor_issue(tensor_wait_depth))
        with loop.epilogue():
            kb.cast(acc, C_r, name="cast_C", actor="epilogue")
            kb.copy(C_r, C["m", "n"], name="store_C", engine="ldst")
    return kb.program(name="gemm")


def cutlass_sm90_unit_pipeline(kernel_name: str) -> Optional[UnitPipeline]:
    """The unit pipeline of a CUTLASS SM90 persistent GEMM from its kernel name.

    * ``..._warpspecialized_cooperative...``: both consumer warpgroups work on one tile and start the next
      after its epilogue; the producer loads ahead -> ``UnitPipeline(True, 1)``;
    * ``..._warpspecialized_pingpong...``: one tile per consumer warpgroup; ``math_wg_order_barrier`` makes
      their mainloops and their epilogues alternate, so one warpgroup's epilogue runs under the other's
      mainloop -> ``UnitPipeline(True, 2)``;
    * anything else (not a persistent warp-specialised kernel): ``None``.
    """

    name = kernel_name.lower()
    if "pingpong" in name:
        return UnitPipeline(producer_prefetch=True, accumulators=2)
    if "cooperative" in name:
        return UnitPipeline(producer_prefetch=True, accumulators=1)
    return None


def main() -> None:
    import tilesight as sight
    from tilesight.arch.h200_sxm import H200_SXM

    program = gemm_program(m=4096, n=4096, k=4096, block_m=128, block_n=128, block_k=64, stages=3, dtype="bf16")
    result = sight.analyze(program, H200_SXM().set_to_microbench(), options=sight.Options(cache="fast", ii_mode="periodic_best"))
    report(result, loop="main/k", op="main/k/load_B")


if __name__ == "__main__":
    main()

"""Parallel split-K GEMM: K is cut into ``splits`` slices, each CTA writes an fp32 partial tile, and a second
kernel sums the partials (CUTLASS ``GemmSplitKParallel`` / ``ReduceSplitK``).

    python -m tilesight.tilesight_new_api.program.examples.gemm_splitk

Only the parallel (workspace) variant is built here. The in-kernel variants (RED / TMA reduce-add into the output,
serial split-K with a semaphore, stream-K fix-up) are recorded in docs/features.md with the H200 numbers
of microbenchmark on h200
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from ..builder import KernelBuilder, sequential_program, tiles
from ..contract import Program
from ..latency_model import LOAD_PROTOCOL, tensor_issue
from ._common import TILELANG_COMMIT, _ceil, report
from .gemm import gemm_program


def gemm_splitk_program(
    m: int = 1024, n: int = 1024, k: int = 16384, splits: int = 4,
    block_m: int = 128, block_n: int = 128, block_k: int = 64,
    stages: int = 3, dtype: str = "fp16", accumulation_dtype: str = "fp32", out_dtype: Optional[str] = None,
    mapper: Any = "linear_block_id", threads: int = 256, tensor_wait_depth: int = 0,
    cluster: Tuple[int, ...] = (1, 1, 1), load_protocol: Optional[str] = None,
    reduce_block_m: int = 32, reduce_block_n: int = 256, reduce_threads: int = 256,
) -> Program:
    """``C = A @ B`` with parallel split-K: two launches, ``main`` (the GEMM on K / ``splits``) and ``reduce``.

    ``main`` has the grid of :func:`gemm_program` plus a ``split`` axis (slowest, as CUTLASS's ``blockIdx.z``).
    Split ``s`` runs the K tiles ``[s * kps, (s + 1) * kps)`` with ``kps = ceil(ceil(k / block_k) / splits)`` and
    stores its fp32 accumulator tile to the workspace ``C_partial[s]`` (``splits x m x n`` fp32). A and B are viewed
    with an explicit split dimension, padded to ``splits * kps`` K tiles, so when ``ceil(k / block_k)`` is not a
    multiple of ``splits`` the last slices carry ``splits * kps - ceil(k / block_k)`` (at most ``splits - 1``) empty K
    tiles, counted as work; a slice can be entirely empty (5 K tiles in 4 splits: kps 2, 3 empty tiles).

    ``reduce`` is a streaming kernel over ``reduce_block_m x reduce_block_n`` output tiles: it loads the ``splits``
    partial tiles, adds them in fp32 and writes ``C`` in ``out_dtype`` (default ``dtype``). It is memory bound; on
    H200 the measured kernel is about 4 us + bytes / 4.3 TB/s.

    The launches are priced in order with no overlap (no PDL), each with the arch's launch cost. ``splits == 1``
    returns :func:`gemm_program` unchanged.
    """

    if splits < 1:
        raise ValueError("splits must be >= 1")
    out_dtype = out_dtype or dtype
    if splits == 1:
        return gemm_program(m=m, n=n, k=k, block_m=block_m, block_n=block_n, block_k=block_k, stages=stages,
                            dtype=dtype, accumulation_dtype=accumulation_dtype, mapper=mapper, threads=threads,
                            tensor_wait_depth=tensor_wait_depth, cluster=cluster, load_protocol=load_protocol)
    tiles_m, tiles_n, tiles_k = _ceil(m, block_m), _ceil(n, block_n), _ceil(k, block_k)
    kps = _ceil(tiles_k, splits)                 # K tiles per split
    k_split = kps * block_k                      # K extent of one split (padded)
    metadata = {"kernel": "gemm_splitk_parallel", "splits": splits, "k_tiles_per_split": kps,
                "reference": "cutlass GemmSplitKParallel + ReduceSplitK", "tilelang_commit": TILELANG_COMMIT}
    if load_protocol is not None:
        metadata[LOAD_PROTOCOL] = load_protocol
    kb = KernelBuilder("main", grid={"n": tiles_n, "m": tiles_m, "split": splits}, threads=threads,
                       dispatch_order=mapper, cluster=cluster, metadata=metadata)
    A = kb.tensor("A", (m, splits, k_split), dtype)
    B = kb.tensor("B", (splits, k_split, n), dtype)
    P = kb.tensor("C_partial", (splits, m, n), "fp32")
    A_s = kb.shared("A_s", (block_m, block_k), dtype, stages=stages)
    B_s = kb.shared("B_s", (block_k, block_n), dtype, stages=stages)
    acc = kb.fragment("acc", (block_m, block_n), accumulation_dtype, carried=True)
    with kb.loop("k", kps, stages=stages) as loop:
        kb.copy(A[tiles("m"), "split", tiles("k")], A_s, name="load_A")
        kb.copy(B["split", tiles("k"), tiles("n")], B_s, name="load_B")
        kb.gemm(A_s, B_s, acc, name="mma", compute_dtype=dtype, accumulation_dtype=accumulation_dtype,
                issue=tensor_issue(tensor_wait_depth))
        with loop.epilogue():
            kb.copy(acc, P["split", tiles("m"), tiles("n")], name="store_partial", engine="ldst", actor="epilogue")
    main = kb.launch()

    rb = KernelBuilder("reduce", grid={"n": _ceil(n, reduce_block_n), "m": _ceil(m, reduce_block_m)},
                       threads=reduce_threads,
                       metadata={"kernel": "splitk_reduce", "splits": splits, "tilelang_commit": TILELANG_COMMIT,
                                 "reference": "cutlass ReduceSplitK"})
    Pr = rb.tensor("C_partial", (splits, m, n), "fp32")
    C = rb.tensor("C", (m, n), out_dtype)
    part = rb.fragment("partial_r", (reduce_block_m, reduce_block_n), "fp32")
    total = rb.fragment("sum", (reduce_block_m, reduce_block_n), "fp32", carried=True)
    C_r = rb.fragment("C_r", (reduce_block_m, reduce_block_n), out_dtype)
    with rb.loop("split", splits) as loop:
        rb.copy(Pr["split", tiles("m"), tiles("n")], part, name="load_partial", actor="threads")
        rb.elementwise("accumulate", [part, total], total, (("add", 1.0, "cuda"),), actor="threads")
        with loop.epilogue():
            rb.cast(total, C_r, name="cast_C", actor="threads")
            rb.copy(C_r, C["m", "n"], name="store_C", actor="threads")
    return sequential_program((main, rb.launch()), name="gemm_splitk_parallel")


def main() -> None:
    import tilesight as sight
    from tilesight.arch.h200_sxm import H200_SXM

    arch = H200_SXM().set_to_microbench()
    for splits in (1, 2, 4, 8):
        program = gemm_splitk_program(m=1024, n=1024, k=16384, splits=splits, dtype="bf16")
        result = sight.analyze(program, arch, options=sight.Options(cache="fast"))
        print("splits = %d: %.2f us" % (splits, result.program.total_s * 1e6),
              "  ".join("%s %.2f us" % (name, launch.total_s * 1e6) for name, launch in result.launches.items()))
    report(result, loop="main/k", op="main/k/load_B")


if __name__ == "__main__":
    main()

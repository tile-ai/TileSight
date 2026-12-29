"""Dense FlashMLA decode, one launch or main + combine (TileLang ``deepseek_mla/example_mla_decode.py``).

    python -m tilesight.examples.flashmla_decode
"""

from __future__ import annotations


from ..program.builder import KernelBuilder, sequential_program, tiles
from ..program.contract import Program
from ._common import TILELANG_COMMIT, _ceil, report

# ---------------------------------------------------------------------------
# FlashMLA dense decode
# (reference: tilelang/examples/deepseek_mla/example_mla_decode.py; split variant
#  prices main and combine launches separately)
# ---------------------------------------------------------------------------


def flashmla_decode_program(
    batch: int = 64, heads: int = 128, kv_len: int = 8192, head_group: int = 64,
    d_qk: int = 576, d_v: int = 512, block_n: int = 64, num_splits: int = 1, dtype: str = "bf16",
    combine_target: str = "sm_90a",
) -> Program:
    """FlashMLA dense decode: no-split (one launch) or main + combine (two launches).

    ``combine_target`` selects the compiled-code record of the combine launch (``COMBINE_COMPILED``)."""

    if num_splits < 1:
        raise ValueError("num_splits must be >= 1")
    head_groups = _ceil(heads, head_group)
    kv_tiles = _ceil(kv_len, block_n)
    kv_per_split = _ceil(kv_tiles, num_splits)
    d_rope = d_qk - d_v
    grid = {"hg": head_groups, "batch": batch}
    if num_splits > 1:
        grid = {"split": num_splits, "hg": head_groups, "batch": batch}
    kb = KernelBuilder("main", grid=grid, threads=256,
                       metadata={"kernel": "flashmla_dense_decode", "num_splits": num_splits,
                                 "reference": "tilelang/examples/deepseek_mla/example_mla_decode.py",
                                 "tilelang_commit": TILELANG_COMMIT})
    split = num_splits > 1
    padded_kv = kv_per_split * block_n  # KV cache viewed per split, padded to whole blocks
    padded_heads = head_groups * head_group
    Q = kb.tensor("Q", (batch, padded_heads, d_v), dtype)
    Qpe = kb.tensor("Q_pe", (batch, padded_heads, d_rope), dtype)
    KV = kb.tensor("KV", (batch, num_splits, padded_kv, d_v) if split else (batch, padded_kv, d_v), dtype)
    Kpe = kb.tensor("K_pe", (batch, num_splits, padded_kv, d_rope) if split else (batch, padded_kv, d_rope), dtype)
    out_dtype = "fp32" if split else dtype
    Out = kb.tensor("O_partial" if split else "O",
                    (batch, num_splits, padded_heads, d_v) if split else (batch, padded_heads, d_v), out_dtype)
    LSE = kb.tensor("LSE", (batch, num_splits, padded_heads, 1) if split else (batch, padded_heads, 1), "fp32")

    def kv_slice(tensor):
        return tensor["batch", "split", tiles("kv"), :] if split else tensor["batch", tiles("kv"), :]

    def out_slice(tensor):
        return tensor["batch", "split", tiles("hg"), :] if split else tensor["batch", tiles("hg"), :]

    Q_s = kb.shared("Q_s", (head_group, d_v), dtype)
    Qpe_s = kb.shared("Qpe_s", (head_group, d_rope), dtype)
    KV_s = kb.shared("KV_s", (block_n, d_v), dtype, stages=2)
    Kpe_s = kb.shared("Kpe_s", (block_n, d_rope), dtype, stages=2)
    S = kb.fragment("S", (head_group, block_n), "fp32")
    S_pe = kb.fragment("S_pe", (head_group, block_n), "fp32")
    P = kb.fragment("P", (head_group, block_n), dtype)
    O_acc = kb.fragment("O_acc", (head_group, d_v), "fp32", carried=True)
    stats = kb.fragment("softmax_state", (head_group, 2), "fp32", carried=True)
    O_out = kb.fragment("O_out", (head_group, d_v), out_dtype)
    lse_out = kb.fragment("lse_out", (head_group, 1), "fp32")
    with kb.loop("kv", kv_per_split, stages=2) as loop:
        with loop.prologue():
            kb.copy(Q["batch", tiles("hg"), :], Q_s, name="load_Q")
            kb.copy(Qpe["batch", tiles("hg"), :], Qpe_s, name="load_Q_pe")
        kb.copy(kv_slice(KV), KV_s, name="load_KV", window_offset=1)
        kb.copy(kv_slice(Kpe), Kpe_s, name="load_K_pe", window_offset=1)
        kb.gemm(Q_s, KV_s, S, transpose_b=True, name="gemm_QK", op_id="gemm.qk", window_offset=1)
        kb.gemm(Qpe_s, Kpe_s, S_pe, transpose_b=True, name="gemm_QK_pe", op_id="gemm.qk_pe", window_offset=1)
        kb.elementwise("online_softmax", [S, S_pe, kb.row_state(stats)], P,
                       (("add", 1.0, "cuda"), ("max", 1.0, "cuda"), ("exp2", 1.0, "sfu"), ("add", 1.0, "cuda")),
                       updates=[stats], actor="softmax", window_offset=1)
        kb.mul(O_acc, kb.row_state(stats), O_acc, name="rescale_O", actor="softmax", window_offset=1)
        kb.gemm(P, KV_s, O_acc, name="gemm_PV", op_id="gemm.pv")
        with loop.epilogue():
            kb.mul(O_acc, kb.row_state(stats), O_out, name="finalize", actor="softmax")
            kb.unary("log2", kb.row_state(stats), lse_out, name="finalize_lse", actor="softmax")
            kb.copy(O_out, out_slice(Out), name="store_O", actor="softmax")
            kb.copy(lse_out, out_slice(LSE), name="store_LSE", actor="softmax")
    main = kb.launch()
    if num_splits == 1:
        return Program((main,), name="flashmla_decode")
    combine = _combine_builder(batch, heads, num_splits, d_v, dtype, combine_target).launch()
    return sequential_program((main, combine), name="flashmla_decode_split")


# ---------------------------------------------------------------------------
# Combine launch, as TileLang 0.1.9 + nvcc compile it
# (reference: TileLang examples/deepseek_mla/example_mla_decode_paged.py)
#
#   with T.Kernel(h_q, batch, threads=128) as (by, bz):     # one (head, batch) row per CTA, 4 dv elements per thread
#       lse_max = max_k glse[bz, by, k]                     # T.serial(num_split)
#       lse_logsum = log2(sum_k exp2(glse[bz, by, k] - lse_max)) + lse_max     # T.Pipelined(num_split, num_stages=1)
#       for k in T.serial(num_split):                       # o += Output_partial[bz, by, k, :] * exp2(glse[k] - lse_logsum)
#       Output[bz, by, :] = o                               # fp16 in / out, fp32 accumulation
#
# What the compiler did (cuobjdump -sass of the cubin TileLang builds: nvcc -O3 -arch=sm_XXa, no fast math; evidence in
# r4_watch/combine_b6000/sass_summary*.json, sass/):
#   * the glse loads of the first two loops are fully unrolled and issued together at kernel start (s LDG.E.U16 per
#     thread); the logsum loop reuses those registers.
#   * the accumulate loop is fully unrolled for num_split <= 8 (sm_120a) / <= 16 (sm_90a); then *all* loads of the
#     kernel (s glse + s Output_partial LDG.E.64) are hoisted to the top: one memory round trip.  Above that the loop
#     is unrolled by 4 and left rolled: each iteration issues 4 Output_partial + 4 glse loads, waits for them, does 4
#     splits of FMA, and the next iteration's loads reuse the same registers (no prefetch).  The two targets differ
#     because TileLang emits tl::fma2 for sm_120 and mul + add for sm_90 (COMBINE_COMPILED).
#   * registers per thread (ptxas, b >= 2) give the CTA residency by the CUDA occupancy rules; no shared memory.
# ---------------------------------------------------------------------------

#: per compile target: (max threads / SM, max CTAs / SM, registers / SM) -- CUDA programming guide CC table and
#: cuda_occupancy.h (cudaOccMaxBlocksPerMultiprocessor: CC 9.x 32, CC 12.x 24)
COMBINE_SM_LIMITS = {"sm_90a": (2048, 32, 65536), "sm_120a": (1536, 24, 65536)}
#: num_split -> (splits per unrolled accumulate iteration, registers per thread), read from the compiled code
#: (TileLang 0.1.9, nvcc 13.3, b >= 2; b = 1 needs fewer registers but its 128 CTAs never fill a GPU)
COMBINE_COMPILED = {
    "sm_90a": {2: (2, 18), 4: (4, 26), 8: (8, 40), 16: (16, 63), 32: (4, 40)},
    "sm_120a": {2: (2, 18), 4: (4, 26), 8: (8, 39), 16: (4, 40), 32: (4, 44)},
}
COMBINE_THREADS = 128


def combine_residency(target: str, num_splits: int) -> int:
    """Resident combine CTAs per SM from threads and registers (CUDA occupancy rules; no SMEM)."""

    threads_sm, ctas_sm, regs_sm = COMBINE_SM_LIMITS[target]
    regs = COMBINE_COMPILED[target][num_splits][1]
    warps = COMBINE_THREADS // 32
    regs_per_warp = -(-regs * 32 // 256) * 256                # allocation granularity 256 registers per warp
    warps_by_regs = (regs_sm // 4 // regs_per_warp) * 4        # registers are allocated per sub-partition (4 / SM)
    return min(ctas_sm, threads_sm // COMBINE_THREADS, warps_by_regs // warps)


def _combine_builder(batch: int, heads: int, num_splits: int, d_v: int, dtype: str, target: str) -> KernelBuilder:
    if target not in COMBINE_COMPILED or num_splits not in COMBINE_COMPILED[target]:
        raise ValueError("combine: no compiled-code record for target=%r num_splits=%r (have %s)"
                         % (target, num_splits, {t: sorted(v) for t, v in COMBINE_COMPILED.items()}))
    unroll = COMBINE_COMPILED[target][num_splits][0]
    hoisted = unroll == num_splits          # fully unrolled: every load of the kernel is issued at the top
    trips = num_splits // unroll
    lanes = COMBINE_THREADS                 # the scalar lse math runs redundantly in every thread
    cb = KernelBuilder("combine", grid={"head": heads, "batch": batch}, threads=COMBINE_THREADS,
                       residency=combine_residency(target, num_splits),
                       metadata={"kernel": "flashmla_combine", "tilelang_commit": TILELANG_COMMIT,
                                 "reference": "tilelang/examples/deepseek_mla/example_mla_decode_paged.py",
                                 "compile_target": target, "accumulate_unroll": unroll})
    glse = cb.tensor("glse", (batch, heads, num_splits), dtype)
    partial = cb.tensor("Output_partial", (batch, heads, num_splits, d_v), dtype)
    final = cb.tensor("Output", (batch, heads, d_v), dtype)
    lse_all = cb.fragment("lse_all", (num_splits,), dtype)
    lse_logsum = cb.fragment("lse_logsum_local", (1,), "fp32")
    po_local = cb.fragment("po_local", (unroll, d_v), dtype)
    scale = cb.fragment("scale_local", (unroll,), "fp32")
    o_acc = cb.fragment("o_accum_local", (d_v,), "fp32", carried=True)
    o_out = cb.fragment("Output_local_cast", (d_v,), dtype)
    # max (s) + logsum: convert, max, sub, exp2, add per split; log2f (no fast math: CUDA-core polynomial) and add once
    lse_ops = (("convert", lanes * num_splits, "cuda"), ("max", lanes * num_splits, "cuda"),
               ("sub", lanes * num_splits, "cuda"), ("exp2", lanes * num_splits, "sfu"),
               ("add", lanes * num_splits, "cuda"), ("log2", lanes, "cuda"), ("add", lanes, "cuda"))
    scale_ops = (("convert", lanes, "cuda"), ("sub", lanes, "cuda"), ("exp2", lanes, "sfu"))

    def lse_stats() -> None:
        cb.elementwise("lse_logsum", [cb.mapped(lse_all, {"reduce": "split"})], lse_logsum, lse_ops, actor="combine")

    # Rolled loop: the 4 glse values an iteration re-reads are loaded together with its Output_partial rows (same
    # round trip, lines the prologue already fetched); they are described as reads of lse_all (one tile allocation
    # per tensor).
    with cb.loop("split", trips, stages=1) as loop:
        if not hoisted:
            with loop.prologue():
                cb.copy(glse["batch", "head", :], lse_all, name="load_lse_all", actor="combine", method="ldg")
                lse_stats()
        cb.copy(partial["batch", "head", tiles("split"), :], po_local, name="load_partial", actor="combine",
                method="ldg")
        if hoisted:
            cb.copy(glse["batch", "head", :], lse_all, name="load_lse_all", actor="combine", method="ldg")
            lse_stats()
        lse_r = lse_all if hoisted else cb.mapped(lse_all, {"split_tile": "split"})
        cb.elementwise("scale", [lse_r, lse_logsum], scale, scale_ops, actor="combine")
        cb.elementwise("accumulate", [cb.mapped(po_local, {"reduce": "split"}), cb.mapped(scale, {"per": "split"})],
                       o_acc, (("convert", unroll, "cuda"), ("fma", unroll, "cuda")), actor="combine")
        with loop.epilogue():
            cb.cast(o_acc, o_out, name="cast_O", actor="combine")
            cb.copy(o_out, final["batch", "head", :], name="store_O", actor="combine")
        if not hoisted:
            # in-order issue, no prefetch: the next iteration's loads overwrite the registers this iteration's FMAs
            # read, and are issued after them (SASS: the loop body is LDG x8, MUFU/FFMA, BRA)
            loop.schedule.after("accumulate", "load_partial", distance=1)
    return cb


def flashmla_combine_program(batch: int, heads: int = 128, num_splits: int = 2, d_v: int = 512, dtype: str = "fp16",
                             target: str = "sm_90a") -> Program:
    """The combine launch alone (standalone benchmark of the TileLang combine macro)."""

    return Program((_combine_builder(batch, heads, num_splits, d_v, dtype, target).launch(),),
                   name="flashmla_combine")


__all__ = [
    "TILELANG_COMMIT", "causal_kv_trips", "causal_valid_fraction", "elementwise_add_program", "fa3_program",
    "fa4_program", "flashmla_decode_program", "gemm_program", "reduce_sum_program", "rms_norm_program",
    "flashmla_combine_program", "combine_residency",
]


def main() -> None:
    import tilesight as sight
    from tilesight.arch.h200_sxm import H200_SXM

    arch = H200_SXM().set_to_microbench()
    for splits in (1, 4):
        print("num_splits =", splits)
        program = flashmla_decode_program(batch=4, heads=128, kv_len=1024, num_splits=splits)
        report(sight.analyze(program, arch, options=sight.Options(cache="fast", ii_mode="periodic_best")), op="main/kv/load_KV")


if __name__ == "__main__":
    main()

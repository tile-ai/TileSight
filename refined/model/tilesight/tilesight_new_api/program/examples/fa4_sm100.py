"""FA4 forward on Blackwell SM100 written from the flash-attention kernel itself (``flash_attn/cute/flash_fwd_sm100.py``
at ``eaf806d``), for the B200 GT configuration: bf16, causal, 128 x 128 blocks, q_stage 2, s_stage 2, kv_stage 10 (d64)
/ 3 (d128), cta_group 1, not persistent, SingleTileLPTScheduler, PackGQA for GQA.

    python -m tilesight.tilesight_new_api.program.examples.fa4_sm100
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..builder import KernelBuilder, tiles
from ..contract import FromWorkGroup, Program, WorkGroup, WorkRun, WorkUnits, dispatch_coordinates
from ._common import _ceil, report, sectioned_lpt_order
from .fa4_wasp import EX2_EMU_CUDA_OPS


def _packed_units(q_blocks: int, unit_rows: int, block_m: int, block_n: int, kv_tiles: int, qh: int,
                  masked_ops: Dict[str, int], q_order: List[int]) -> WorkUnits:
    """Causal work groups of (packed) q blocks: packed row r is position r // qh (qh = 1: one head per block).

    ``masked_ops`` maps an op to its Q stage; its mask fraction is that of the stage's own rows."""

    groups = {}  # type: Dict[Tuple[Any, ...], Tuple[str, WorkGroup]]
    by_q = []  # type: List[str]
    for index in range(q_blocks):
        last_position = ((index + 1) * unit_rows - 1) // qh
        trips = min(kv_tiles, _ceil(last_position + 1, block_n))
        kv_end = trips * block_n
        fractions = {}
        for op, stage in masked_ops.items():
            first = index * unit_rows + stage * block_m
            valid = sum(min(row // qh + 1, kv_end) for row in range(first, first + block_m))
            fractions[op] = valid / float(block_m * kv_end)
        key = (trips, tuple(round(fractions[op], 12) for op in sorted(masked_ops)))
        if key not in groups:
            groups[key] = ("q%d_kv%d" % (index, trips), WorkGroup(loop_trip_counts={"kv": trips},
                                                                   effective_fractions=fractions))
        by_q.append(groups[key][0])
    order = []  # type: List[WorkRun]
    for index in q_order:
        gid = by_q[index]
        if order and order[-1].group_id == gid:
            order[-1] = WorkRun(gid, order[-1].count + 1)
        else:
            order.append(WorkRun(gid, 1))
    used = {run.group_id for run in order}
    return WorkUnits(tuple(item for item in groups.values() if item[0] in used), tuple(order))


def fa4_sm100_program(
    batch: int = 1, heads: int = 32, kv_heads: Optional[int] = None, seq_len: int = 4096, head_dim: int = 128,
    kv_stages: int = 3, ex2_emu_fraction: float = 0.0, mapper: Any = None, dtype: str = "bf16",
    block_m: int = 128, block_n: int = 128, pack_gqa: bool = True, forced_rescale: bool = True,
) -> Program:
    """Causal FA4 forward of the eaf806d SM100 kernel: two Q stages per work unit, S/P aliased in TMEM, O in TMEM,
    one K/V ring of ``kv_stages`` single-tile slots, tensor issue order ``PV0[k], QK0[k+1], PV1[k], QK1[k+1]``.

    Differences from ``fa4_wasp_program(q_stages=2)``, each from the source:

    1. ``softmax_step`` (2282-2358) as its serial phases on the stage's softmax warp, in source order:
       ``tmem_ld_S`` -> ``row_max`` (FMNMX) -> ``exp2_P`` (FFMA sub, exp2 on MUFU or the FMA polynomial, F2FP) ->
       ``tmem_st_P`` (the P hand-off) -> ``row_sum`` (FADD, after the hand-off).  The operations per element are those
       of fa4_wasp's single ``online_softmax`` op (max, sub, exp2 | emu, convert, add); only the dependency
       structure changes.
    2. Correction (2463-2497): bf16 ``rescale_threshold`` 8.0, so the O round trip runs only when a row max rises by
       more than 8 (log2 units): never for torch.randn data, except the forced one of an unpacked tile -- stage 0's
       first (descending) kv block is fully masked, its row max -inf, and the next block's acc_scale =
       exp2(-inf) = 0 (``softmax.py`` ``update_row_max``).  ``forced_rescale``: that one stage-0 O round trip per
       tile, placed in the epilogue (count exact, placement approximate).  Packed tiles have no fully masked row.
    3. PackGQA (``pack_gqa.py``, ``block_info.py``) when ``pack_gqa`` and ``kv_heads < heads``: a 128-row stage tile
       holds ``128 / qh`` positions x ``qh`` heads of one K/V head (qh = heads / kv_heads); the work units of a
       (batch, K/V head) are its ``qh * seq_len / 256`` packed row blocks; causal trips and mask fractions use
       position = packed row // qh; the LPT sections (``mapper``) count K/V heads.  Q / O are the packed views of
       the same bytes.

    Not expressed: the 75/25 split-P barrier (the model waits for the whole P, pessimistic), the mask instructions of
    masked steps, the sm_stats cross-stage barrier, register budgets.  ``ex2_emu_fraction`` as fa4_wasp
    (``fa4_ex2_emu_fraction(block_n, *fa4_ex2_emu_config(head_dim, causal=True, pack_gqa=kv_heads < heads))``).
    ``mapper`` takes the extents ``(batch, kv_heads, groups, q_blocks)``, e.g.
    ``lambda e: sectioned_lpt_order(e, section)``.
    """

    kv_heads = heads if kv_heads is None else kv_heads
    if heads % kv_heads:
        raise ValueError("kv_heads must divide heads")
    if not 0.0 <= ex2_emu_fraction <= 1.0:
        raise ValueError("ex2_emu_fraction must be in [0, 1]")
    qh = heads // kv_heads if pack_gqa else 1
    group = heads // kv_heads // qh                 # q heads per K/V head that are separate work units
    q_stages = 2
    unit_rows = q_stages * block_m
    packed_rows = seq_len * qh
    if packed_rows % unit_rows or seq_len % block_n:
        raise ValueError("seq_len x qh must be a multiple of 2 x block_m and seq_len of block_n")
    q_blocks = packed_rows // unit_rows
    kv_tiles = seq_len // block_n
    extents = (batch, kv_heads, group, q_blocks)
    if callable(mapper):
        mapper = mapper(extents)
    mapper = mapper or "linear_block_id"
    kb = KernelBuilder("main", grid={"q": q_blocks, "hg": group, "kv_head": kv_heads, "batch": batch}, threads=512,
                       requires_arch=("tmem", "tcgen05"), dispatch_order=mapper,
                       metadata={"kernel": "fa4_forward_sm100", "causal": True, "kv_heads": kv_heads, "pack_gqa": qh > 1,
                                 "target": "B200 (SM100)", "q_stages": q_stages, "kv_stages": kv_stages,
                                 "reference": "flash-attention eaf806d flash_attn/cute/flash_fwd_sm100.py",
                                 **({"ex2_emu_fraction": ex2_emu_fraction} if ex2_emu_fraction else {})})
    K = kb.tensor("K", (batch, seq_len, kv_heads, head_dim), dtype)
    V = kb.tensor("V", (batch, seq_len, kv_heads, head_dim), dtype)
    K_s = kb.shared("K_shared", (block_n, head_dim), dtype)
    V_s = kb.shared("V_shared", (block_n, head_dim), dtype)
    kb.ring("KV_ring", [K_s, V_s], slots=kv_stages)
    suffixes = ["_s0", "_s1"]
    stage = {}
    for suffix in suffixes:
        view = "_stage" + suffix[2:]
        b = dict(
            # packed rows (position, head of the group) of one K/V head: the same bytes as (batch, seq, heads, d)
            Q=kb.tensor("Q" + view, (batch, packed_rows // q_stages, kv_heads * group, head_dim), dtype),
            O=kb.tensor("Output" + view, (batch, packed_rows // q_stages, kv_heads * group, head_dim), dtype),
            Q_s=kb.shared("Q_shared" + suffix, (block_m, head_dim), dtype),
            O_s=kb.shared("O_shared" + suffix, (block_m, head_dim), dtype),
            S_t=kb.tmem("S_tmem" + suffix, (block_m, block_n), "fp32"),
            P_t=kb.tmem("P_tmem" + suffix, (block_m, block_n), dtype),
            O_t=kb.tmem("O_tmem" + suffix, (block_m, head_dim), "fp32", carried=True),
            S_r=kb.fragment("S_reg" + suffix, (block_m, block_n), "fp32"),
            M_r=kb.fragment("row_max" + suffix, (block_m, 1), "fp32"),
            L_r=kb.fragment("row_sum" + suffix, (block_m, 1), "fp32"),
            P_c=kb.fragment("P_cast" + suffix, (block_m, block_n), dtype),
            stats=kb.fragment("softmax_state" + suffix, (block_m, 4), "fp32", carried=True),
            O_r=kb.fragment("O_reg" + suffix, (block_m, head_dim), "fp32"),
            O_c=kb.fragment("O_corrected" + suffix, (block_m, head_dim), "fp32"),
            O_f=kb.fragment("O_final" + suffix, (block_m, head_dim), "fp32"),
            O_out=kb.fragment("O_out" + suffix, (block_m, head_dim), dtype),
        )
        kb.alias("SP_tmem" + suffix, [b["S_t"], b["P_t"]])
        stage[suffix] = b
    exp2_ops = ((("exp2", 1.0, "sfu"),) if not ex2_emu_fraction else
                (("exp2", 1.0 - ex2_emu_fraction, "sfu"), ("exp2_emu", EX2_EMU_CUDA_OPS * ex2_emu_fraction, "cuda")))
    exp_phase_ops = (("sub", 1.0, "cuda"),) + exp2_ops + (("convert", 1.0, "cuda"),)
    with kb.loop("kv", FromWorkGroup(), stages=kv_stages) as loop:
        with loop.prologue():
            for suffix in suffixes:
                kb.copy(stage[suffix]["Q"]["batch", tiles("q"), ("kv_head", "hg"), :], stage[suffix]["Q_s"],
                        name="load_Q" + suffix)
        kb.copy(K["batch", tiles("kv"), "kv_head", :], K_s, name="load_K")
        kb.copy(V["batch", tiles("kv"), "kv_head", :], V_s, name="load_V")
        for suffix in suffixes:
            b = stage[suffix]
            actor = "softmax" + suffix
            kb.gemm(b["Q_s"], K_s, b["S_t"], transpose_b=True, name="gemm_QK" + suffix, op_id="gemm.qk", actor="bmm")
            kb.copy(b["S_t"], b["S_r"], name="tmem_ld_S" + suffix, actor=actor)
            kb.reduce("row_max" + suffix, b["S_r"], b["M_r"], axis=1, reducer="max", ops=(("max", 1.0, "cuda"),),
                      actor=actor)
            kb.elementwise("exp2_P" + suffix, [b["S_r"], kb.row_state(b["M_r"]), kb.row_state(b["stats"])], b["P_c"],
                           exp_phase_ops, updates=[b["stats"]], actor=actor)
            kb.copy(b["P_c"], b["P_t"], name="tmem_st_P" + suffix, actor=actor)
            kb.reduce("row_sum" + suffix, b["P_c"], b["L_r"], axis=1, reducer="sum", actor=actor)
        for suffix in suffixes:
            b = stage[suffix]
            kb.gemm(b["P_t"], V_s, b["O_t"], name="gemm_PV" + suffix, op_id="gemm.pv", actor="bmm")
        loop.schedule.actor_order("bmm", [("gemm_PV_s0", 0), ("gemm_QK_s0", 1), ("gemm_PV_s1", 0), ("gemm_QK_s1", 1)])
        with loop.epilogue():
            if forced_rescale and qh == 1:   # stage 0's fully masked first block: one forced O rescale per tile
                b = stage["_s0"]
                kb.copy(b["O_t"], b["O_r"], name="tmem_ld_O_forced_s0", actor="correction")
                kb.mul(b["O_r"], kb.row_state(b["stats"]), b["O_c"], name="rescale_O_forced_s0", actor="correction")
                kb.copy(b["O_c"], b["O_t"], name="tmem_st_O_forced_s0", actor="correction")
            for suffix in suffixes:
                b = stage[suffix]
                kb.copy(b["O_t"], b["O_f"], name="tmem_ld_O_final" + suffix, actor="correction")
                kb.mul(b["O_f"], kb.row_state(b["stats"]), b["O_out"], name="normalize_O" + suffix, actor="correction")
                kb.copy(b["O_out"], b["O_s"], name="stage_O" + suffix, actor="correction")
                kb.copy(b["O_s"], b["O"]["batch", tiles("q"), ("kv_head", "hg"), :], name="store_O" + suffix,
                        actor="correction")
    masked = {name + suffix: index for index, suffix in enumerate(suffixes)
              for name in ("gemm_QK", "gemm_PV", "row_max", "exp2_P", "row_sum")}
    q_order = [coordinate[-1] for coordinate in dispatch_coordinates(extents, mapper)]
    units = _packed_units(q_blocks, unit_rows, block_m, block_n, kv_tiles, qh, masked, q_order)
    return kb.program(work_units=units, tails="declared", name="fa4_sm100_causal")


def main() -> None:
    import tilesight as sight
    from tilesight.arch.b200 import B200
    from .fa4_wasp import fa4_ex2_emu_config, fa4_ex2_emu_fraction

    arch = B200().set_to_microbench()
    options = sight.Options(cache="fast", ii_mode="periodic_best")
    for heads, kv_heads in ((32, 32), (32, 8)):
        emu = fa4_ex2_emu_fraction(128, *fa4_ex2_emu_config(128, causal=True, pack_gqa=kv_heads < heads))
        program = fa4_sm100_program(heads=heads, kv_heads=kv_heads, seq_len=2048, head_dim=128, kv_stages=3,
                                    ex2_emu_fraction=emu, mapper=lambda extents: sectioned_lpt_order(extents, 32))
        print("h=%d kv=%d (pack_gqa %s)" % (heads, kv_heads, kv_heads < heads))
        report(sight.analyze(program, arch, options=options), loop="main/kv")


if __name__ == "__main__":
    main()

"""Production FA3 forward on Hopper with its MMA warpgroups (flash-attention ``hopper/``, commit 2e53092).

    python -m tilesight.tilesight_new_api.program.examples.fa3_ws

Pre-registered in docs/features.md.  Unlike :func:`fa3_program`, which merges the consumer
warpgroups into one consumer, each 64-row MMA warpgroup is its own softmax actor, and the warpgroups take turns on
the tensor core as the kernel's scheduler barrier makes them do.
"""

from __future__ import annotations

from typing import Optional

from ..builder import KernelBuilder, tiles
from ..contract import Program
from ..latency_model import tensor_issue
from ._common import _attention_shapes, _attention_work_units, report

FA3_COMMIT = "2e53092"
SOFTMAX_OPS = (("max", 1.0, "cuda"), ("sub", 1.0, "cuda"), ("exp2", 1.0, "sfu"), ("add", 1.0, "cuda"),
               ("convert", 1.0, "cuda"))


def fa3_tile(head_dim: int):
    """``(kBlockM, kBlockN, MmaPV_is_RS)`` of ``tile_size_fwd_sm90`` for bf16 / fp16, non-causal, not local."""

    if head_dim <= 64:
        return 192, 192, False
    if head_dim <= 96:
        return 192, 144, False
    if head_dim <= 128:
        return 128, 176, True
    raise ValueError("head_dim > 128 is not modelled (RescaleOBeforeGemm and other tiles)")


def fa3_ws_program(
    batch: int = 1, heads: int = 32, kv_heads: Optional[int] = None, seq_len: int = 4096, head_dim: int = 128,
    block_m: Optional[int] = None, block_n: Optional[int] = None, mma_pv_rs: Optional[bool] = None,
    stages: int = 2, dtype: str = "bf16", tensor_wait_depth: int = 1,
) -> Program:
    """Non-causal FA3 forward: ``block_m // 64`` MMA warpgroups, each a 64-row consumer of the shared K/V ring.

    Per pipelined KV window ``k`` (``mainloop_fwd_sm90_tma_gmma_ws.hpp``, IntraWGOverlap ``fwd_step``):

    * the producer loads K one window ahead and V in the window (as :func:`fa3_program`, ``overlap``);
    * warpgroup ``g`` issues ``gemm_QK{g}`` for block ``k+1`` and ``gemm_PV{g}`` for block ``k`` in its turn of
      the scheduler barrier, so the tensor issue stream is ``QK0, PV0, QK1, PV1, ...`` (``actor_order``);
    * its own actor ``wg{g}`` then runs ``online_softmax{g}``, writes P to SMEM when PV is SS (``store_P{g}``,
      head_dim <= 64) and rescales its O rows (``rescale_O{g}``), beside the other warpgroups' GEMMs.

    The tile and the PV operand source default to the kernel's ``tile_size_fwd_sm90`` choice (:func:`fa3_tile`).
    Each warpgroup's Q and O rows are a 64-row view of the q tile; a partial last q tile is computed in full, as the
    kernel's MMAs are.  Causal masking is not modelled here.
    """

    tile_m, tile_n, pv_rs = fa3_tile(head_dim)
    block_m = tile_m if block_m is None else block_m
    block_n = tile_n if block_n is None else block_n
    pv_rs = pv_rs if mma_pv_rs is None else mma_pv_rs
    if block_m % 64:
        raise ValueError("block_m must be a multiple of the 64-row MMA warpgroup")
    wgs = block_m // 64
    kv_heads = heads if kv_heads is None else kv_heads
    if heads % kv_heads:
        raise ValueError("kv_heads must divide heads")
    group = heads // kv_heads
    q_tiles, kv_tiles, kv_valid = _attention_shapes(seq_len, block_m, block_n, partial_q=True)
    kb = KernelBuilder("main", grid={"q": q_tiles, "hg": group, "kv_head": kv_heads, "batch": batch},
                       threads=128 * (wgs + 1),
                       metadata={"kernel": "fa3_forward_ws", "kv_heads": kv_heads, "mma_warpgroups": wgs,
                                 "mma_pv_rs": pv_rs, "reference": "flash-attention hopper/flash_fwd_kernel_sm90.h",
                                 "flash_attention_commit": FA3_COMMIT})
    rows = q_tiles * 64
    Q = [kb.tensor("Q%d" % g, (batch, heads, rows, head_dim), dtype) for g in range(wgs)]   # warpgroup g's q rows
    O = [kb.tensor("O%d" % g, (batch, heads, rows, head_dim), dtype) for g in range(wgs)]
    K = kb.tensor("K", (batch, kv_heads, seq_len, head_dim), dtype)
    V = kb.tensor("V", (batch, kv_heads, seq_len, head_dim), dtype)
    K_s = kb.shared("K_s", (block_n, head_dim), dtype, stages=stages)
    V_s = kb.shared("V_s", (block_n, head_dim), dtype, stages=stages)
    wg = []
    for g in range(wgs):
        wg.append(dict(
            Q_s=kb.shared("Q_s%d" % g, (64, head_dim), dtype),
            S=kb.fragment("S%d" % g, (64, block_n), "fp32"),
            P=kb.fragment("P%d" % g, (64, block_n), dtype),
            P_s=None if pv_rs else kb.shared("P_s%d" % g, (64, block_n), dtype, stages=1),
            O_acc=kb.fragment("O_acc%d" % g, (64, head_dim), "fp32", carried=True),
            state=kb.fragment("softmax_state%d" % g, (64, 2), "fp32", carried=True),
            O_out=kb.fragment("O_out%d" % g, (64, head_dim), dtype),
        ))
    head = ("kv_head", "hg")
    with kb.loop("kv", kv_tiles, stages=stages) as loop:
        with loop.prologue():
            for g in range(wgs):
                kb.copy(Q[g]["batch", head, tiles("q"), :], wg[g]["Q_s"], name="load_Q%d" % g)
        kb.copy(K["batch", "kv_head", tiles("kv"), :], K_s, name="load_K", window_offset=1)
        for g in range(wgs):
            w = wg[g]
            kb.gemm(w["Q_s"], K_s, w["S"], transpose_b=True, name="gemm_QK%d" % g, op_id="gemm.qk", window_offset=1,
                    actor="tensor", issue=tensor_issue(tensor_wait_depth))
            kb.elementwise("online_softmax%d" % g, [w["S"], kb.row_state(w["state"])], w["P"], SOFTMAX_OPS,
                           updates=[w["state"]], actor="wg%d" % g, window_offset=1)
            if not pv_rs:
                kb.copy(w["P"], w["P_s"], name="store_P%d" % g, actor="wg%d" % g, window_offset=1)
            kb.mul(w["O_acc"], kb.row_state(w["state"]), w["O_acc"], name="rescale_O%d" % g, actor="wg%d" % g,
                   window_offset=1)
        kb.copy(V["batch", "kv_head", tiles("kv"), :], V_s, name="load_V")
        for g in range(wgs):
            w = wg[g]
            kb.gemm(w["P"] if pv_rs else w["P_s"], V_s, w["O_acc"], name="gemm_PV%d" % g, op_id="gemm.pv",
                    actor="tensor", issue=tensor_issue(tensor_wait_depth))
        # scheduler barrier: warpgroup g issues QK[k+1] then PV[k], then hands the tensor core to g+1
        loop.schedule.actor_order("tensor", [item for g in range(wgs)
                                             for item in (("gemm_QK%d" % g, 1), ("gemm_PV%d" % g, 0))])
        with loop.epilogue():
            for g in range(wgs):
                w = wg[g]
                kb.mul(w["O_acc"], kb.row_state(w["state"]), w["O_out"], name="normalize_O%d" % g, actor="wg%d" % g)
                kb.copy(w["O_out"], O[g]["batch", head, tiles("q"), :], name="store_O%d" % g, actor="wg%d" % g)
    masked = tuple("%s%d" % (op, g) for g in range(wgs) for op in ("gemm_QK", "gemm_PV", "online_softmax"))
    units = _attention_work_units(q_tiles, group * kv_heads * batch, block_m, block_n, kv_tiles, False, kv_valid,
                                  masked_ops=masked, kv_payload_ops=("load_K", "load_V"))
    return kb.program(work_units=units, tails="declared", name="fa3_ws")


def main() -> None:
    import tilesight as sight
    from tilesight.arch.h200_sxm import H200_SXM

    arch = H200_SXM().set_to_microbench()
    for head_dim in (64, 128):
        program = fa3_ws_program(batch=1, heads=32, seq_len=4096, head_dim=head_dim)
        for mode in ("periodic_best", "periodic_worst"):
            result = sight.analyze(program, arch, options=sight.Options(cache="fast", ii_mode=mode),
                                context=sight.Context(latency_model=sight.H200_SXM_LATENCY))
            print("d%d %s: %.2f us" % (head_dim, mode, result.program.total_s * 1e6))
    report(result, loop="main/kv", op="main/kv/load_K")


if __name__ == "__main__":
    main()

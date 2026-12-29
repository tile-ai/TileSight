"""Mamba-2 chunk state and chunk scan (TileLang ``examples/linear_attention/example_mamba_chunk_{state,scan}.py``).

    python -m tilesight.examples.mamba2

* ``mamba2_chunk_state_program``: ``out = (x * scale)^T @ B`` over one chunk; the scale ``exp2(dA_last - dA) * dt`` is
  computed for every step of the chunk and applied in registers before the MMA.
* ``mamba2_chunk_scan_program``: a first GEMM with the state of the previous chunk outside the loop, then a causal
  GEMM over the chunk whose trip count grows with the row tile, then the residual ``x * D``.

Not expressed: the C, B and cb tensors have ``ngroups`` groups shared by ``nheads / ngroups`` heads; the examples use one
group, as Mamba-2 does.
"""

from __future__ import annotations

from ..program.builder import KernelBuilder, tiles
from ..program.contract import FromWorkGroup, Program, WorkGroup, WorkRun, WorkUnits
from ..program.latency_model import tensor_issue
from ._common import TILELANG_COMMIT, _ceil, causal_kv_trips, causal_valid_fraction, report

_REFERENCE = "tilelang/examples/linear_attention/example_mamba_chunk_%s.py"


def mamba2_chunk_state_program(
    batch: int = 8, chunks: int = 16, heads: int = 32, chunk_size: int = 256, head_dim: int = 64, d_state: int = 128,
    block: int = 64, stages: int = 2, threads: int = 128, dtype: str = "fp16",
) -> Program:
    """A CTA computes ``block x block`` of the ``head_dim x d_state`` state of one chunk and head."""

    kb = KernelBuilder("main", grid={"head": heads, "s": _ceil(d_state, block), "d": _ceil(head_dim, block), "batch": batch,
                                     "chunk": chunks}, threads=threads,
                       metadata={"kernel": "mamba2_chunk_state", "reference": _REFERENCE % "state",
                                 "tilelang_commit": TILELANG_COMMIT})
    x = kb.tensor("x", (batch, chunks, chunk_size, heads, head_dim), dtype)
    B = kb.tensor("B", (batch, chunks, chunk_size, d_state), dtype)
    dt, dA = (kb.tensor(name, (batch, heads, chunks, chunk_size), dtype) for name in ("dt", "dA_cumsum"))
    out = kb.tensor("out", (batch, chunks, heads, head_dim, d_state), dtype)
    x_s, B_s = (kb.shared(name, (block, block), dtype, stages=stages) for name in ("x_shared", "B_shared"))
    dt_s, dA_s = (kb.shared(name, (block,), dtype, stages=stages) for name in ("dt_shared", "dA_shared"))
    scale = kb.fragment("scale", (block,), "fp32")
    x_r, xt = kb.fragment("x_local", (block, block), dtype), kb.fragment("xt_local", (block, block), dtype)
    acc = kb.fragment("acc", (block, block), "fp32", carried=True)
    out_s = kb.shared("out_shared", (block, block), dtype)
    with kb.loop("k", _ceil(chunk_size, block), stages=stages) as loop:
        kb.copy(x["batch", "chunk", tiles("k"), "head", tiles("d")], x_s, name="load_x")
        kb.copy(B["batch", "chunk", tiles("k"), tiles("s")], B_s, name="load_B")
        kb.copy(dt["batch", "head", "chunk", tiles("k")], dt_s, name="load_dt", engine="ldst")
        kb.copy(dA["batch", "head", "chunk", tiles("k")], dA_s, name="load_dA", engine="ldst")
        kb.elementwise("decay", [dA_s, dt_s], scale, (("convert", 2.0, "cuda"), ("fma", 1.0, "cuda"), ("exp2", 1.0, "sfu"),
                                                      ("mul", 1.0, "cuda")), actor="scale")
        kb.copy(x_s, x_r, name="read_x", actor="scale")
        kb.elementwise("scale_x", [x_r, scale], xt, (("mul", 1.0, "cuda"), ("convert", 2.0, "cuda")), actor="scale")
        kb.gemm(xt, B_s, acc, name="mma", issue=tensor_issue(0))
        with loop.epilogue():
            kb.copy(acc, out_s, name="acc_to_shared", actor="epilogue")
            kb.copy(out_s, out["batch", "chunk", "head", tiles("d"), tiles("s")], name="store_out")
    return kb.program(name="mamba2_chunk_state")


def mamba2_chunk_scan_program(
    batch: int = 8, chunks: int = 16, heads: int = 32, chunk_size: int = 256, head_dim: int = 64, d_state: int = 128,
    block: int = 64, stages: int = 2, threads: int = 128, dtype: str = "fp16",
) -> Program:
    """A CTA computes ``block`` steps of ``block`` channels. Row tile ``r`` runs ``r + 1`` K tiles."""

    if chunk_size % block or head_dim % block:
        raise ValueError("block must divide chunk_size and head_dim")
    rows, cols = chunk_size // block, head_dim // block
    kb = KernelBuilder("main", grid={"head": heads, "d": cols, "r": rows, "batch": batch, "chunk": chunks}, threads=threads,
                       metadata={"kernel": "mamba2_chunk_scan", "reference": _REFERENCE % "scan",
                                 "tilelang_commit": TILELANG_COMMIT})
    cb = kb.tensor("cb", (batch, chunks, chunk_size, chunk_size), dtype)
    x = kb.tensor("x", (batch, chunks, chunk_size, heads, head_dim), dtype)
    C = kb.tensor("C", (batch, chunks, chunk_size, d_state), dtype)
    prev = kb.tensor("prev_states", (batch, chunks, heads, head_dim, d_state), dtype)
    dt, dA = (kb.tensor(name, (batch, heads, chunks, chunk_size), dtype) for name in ("dt", "dA_cumsum"))
    out = kb.tensor("out", (batch, chunks, chunk_size, heads, head_dim), dtype)
    C_s, prev_s = kb.shared("C_shared", (block, d_state), dtype), kb.shared("prev_shared", (block, d_state), dtype)
    dA_m = kb.fragment("dA_m", (block, 1), dtype)
    acc = kb.fragment("acc", (block, block), "fp32", carried=True)
    cb_s, x_s = (kb.shared(name, (block, block), dtype, stages=stages) for name in ("cb_shared", "x_shared"))
    dt_s, dA_s = (kb.shared(name, (block,), dtype, stages=stages) for name in ("dt_shared", "dA_shared"))
    cb_r, cb_scaled = kb.fragment("cb_local", (block, block), dtype), kb.fragment("cb_scaled", (block, block), dtype)
    res_s, res = kb.shared("residual_shared", (block, block), dtype), kb.fragment("residual", (block, block), dtype)
    out_s = kb.shared("out_shared", (block, block), dtype)
    with kb.loop("k", FromWorkGroup(), stages=stages) as loop:
        with loop.prologue():
            kb.copy(dA["batch", "head", "chunk", tiles("r")], dA_v := kb.fragment("dA_v", (block,), dtype), name="load_dA_m", actor="setup")
            kb.elementwise("reshape_dA", [kb.mapped(dA_v, {"row": 0})], dA_m, (("convert", 1.0, "cuda"),), actor="setup")
            kb.copy(C["batch", "chunk", tiles("r"), :], C_s, name="load_C", actor="setup")
            kb.copy(prev["batch", "chunk", "head", tiles("d"), :], prev_s, name="load_prev", actor="setup")
            kb.gemm(C_s, prev_s, acc, transpose_b=True, name="mma_prev", issue=tensor_issue(0))
            kb.elementwise("decay_prev", [acc, kb.row_state(dA_m)], acc, (("exp2", 1.0, "sfu"), ("mul", 1.0, "cuda")), actor="setup")
        kb.copy(cb["batch", "chunk", tiles("r"), tiles("k")], cb_s, name="load_cb")
        kb.copy(x["batch", "chunk", tiles("k"), "head", tiles("d")], x_s, name="load_x")
        kb.copy(dt["batch", "head", "chunk", tiles("k")], dt_s, name="load_dt", engine="ldst")
        kb.copy(dA["batch", "head", "chunk", tiles("k")], dA_s, name="load_dA", engine="ldst")
        kb.copy(cb_s, cb_r, name="read_cb", actor="scale")
        kb.elementwise("scale_cb", [cb_r, dA_m, dA_s, dt_s], cb_scaled,
                       (("convert", 2.0, "cuda"), ("fma", 1.0, "cuda"), ("exp2", 1.0, "sfu"), ("mul", 2.0, "cuda"), ("max", 1.0, "cuda")),
                       actor="scale")
        kb.gemm(cb_scaled, x_s, acc, name="mma", issue=tensor_issue(0))
        with loop.epilogue():
            kb.copy(x["batch", "chunk", tiles("r"), "head", tiles("d")], res_s, name="load_residual", actor="epilogue")
            kb.copy(res_s, res, name="read_residual", actor="epilogue")
            kb.elementwise("add_residual", [res, acc], acc, (("convert", 1.0, "cuda"), ("fma", 1.0, "cuda")), actor="epilogue")   # x * D[head]
            kb.copy(acc, out_s, name="acc_to_shared", actor="epilogue")
            kb.copy(out_s, out["batch", "chunk", tiles("r"), "head", tiles("d")], name="store_out")
    groups, by_row = [], []
    for r in range(rows):
        trips = causal_kv_trips(r, block, block, rows)
        fraction = causal_valid_fraction(r, block, block, trips)
        groups.append(("r%d" % r, WorkGroup(loop_trip_counts={"k": trips}, effective_fractions={"scale_cb": fraction, "mma": fraction})))
        by_row.append(WorkRun("r%d" % r, heads * cols))              # head and d are faster than the row tile
    units = WorkUnits(tuple(groups), tuple(by_row * (batch * chunks)))
    return kb.program(work_units=units, tails="declared", name="mamba2_chunk_scan")


def main() -> None:
    import tilesight as sight
    from tilesight.arch.h200_sxm import H200_SXM

    arch = H200_SXM().set_to_microbench()
    for program, op in ((mamba2_chunk_state_program(), "main/k/load_x"), (mamba2_chunk_scan_program(), "main/k/load_cb")):
        print(program.name)
        report(sight.analyze(program, arch, options=sight.Options(cache="fast")), op=op)


if __name__ == "__main__":
    main()

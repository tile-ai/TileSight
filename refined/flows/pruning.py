"""Schedule pruning on several GPUs: predict every measured configuration of an all-gather + GEMM kernel and keep the best few.

TK (ThunderKittens) multicasts the remote rows and waits for each of them. TD (Triton-distributed) pulls them with copy engines.
TileScale multicasts without a known order. NCCL runs an all-gather first and then the GEMM kernel of TD.
No measured time is an input.
"""
import math

from tilesight.distributed import AllGather, CopyEngine, Multicast, Node, local_first, panels, shortlist
from tilesight.tilesight_new_api.program import Options, examples
from tilesight.tilesight_new_api.program.contract import ExplicitOrder, UnitPipeline

OPTIONS = Options(cache="fast", ii_mode="resource_ii", cache_sample_budget=256, unit_overlap="producer_prefetch")


def predict(row):
    """total and compute time in ms; the second pair is for NCCL, which shares the GEMM kernel of TD"""
    m, k, n, bm, bn, bk, group, c, ranks = (int(row[x]) for x in ("M", "K", "N", "tile_m", "tile_n", "tile_k", "group_m", "comm_sms", "ranks"))
    node, tk, td = Node(row["gpu"].lower(), ranks), row["framework"] == "TK", row["framework"] == "TD"
    wide = tk and node.gpu == "b200"                               # two SMs share a tile
    rows, cols = -(-m // bm), -(-n // bn)
    order = ExplicitOrder(tuple(panels(rows, cols, group)), "panels") if td else local_first(rows, cols, ranks, group=group)
    program = examples.gemm_program(m=m, n=n, k=k, block_m=bm, block_n=bn, block_k=bk, stages=int(row["stages"]), dtype="bf16", mapper=order, tensor_wait_depth=1,
                                    threads=128 if bm == 64 else 256 if td or wide else 384, unit_pipeline=UnitPipeline(True, 2 if wide else 1))
    comm = (AllGather("A", engine=Multicast(c, (256, 128))) if tk else AllGather("A", engine=CopyEngine(), wait="stream") if td
            else AllGather("A", engine=Multicast(c, (bm, 64), calibration="two_gpu"), wait="stream"))
    sms = 2 if wide else 1
    gemm = node.compute(node.place(program, (comm,), sms_per_tile=sms), sms_per_tile=sms, options=OPTIONS, data="gaussian_bf16" if node.gpu == "b200" else "gaussian")
    p = node.predict(program, comm, sms_per_tile=sms, compute=gemm)
    [link] = p.transfers
    serial = gemm.kernel_body_s + link.link_s + link.hop_s + 2 * node.launch_s
    return dict(predicted_ms=1e3 * p.total_s, compute_ms=1e3 * p.compute_s), dict(predicted_ms=1e3 * serial, compute_ms=1e3 * gemm.kernel_body_s)


def keep(rows):
    """indices of the kept configurations of one space: 5%, at least two"""
    from tilesight.distributed import ScheduleCandidate
    budget = max(2, math.ceil(0.05 * len(rows)))
    if rows[0]["framework"] != "TK":
        return [r["index"] for r in sorted(rows, key=lambda r: (r["predicted_ms"], int(r["index"])))[:budget]]
    c = [ScheduleCandidate(int(r["index"]), tuple(int(r[x]) for x in ("tile_m", "tile_n", "tile_k")), int(r["stages"]), int(r["comm_sms"]),
                           r["predicted_ms"], r["compute_ms"]) for r in rows]
    return [str(i) for i in shortlist(c, budget)]


def random_choice(times, budget):
    """expected best of budget configurations drawn at random"""
    t = sorted(times)
    return sum(x * math.comb(len(t) - i - 1, budget - 1) for i, x in enumerate(t[:len(t) - budget + 1])) / math.comb(len(t), budget)

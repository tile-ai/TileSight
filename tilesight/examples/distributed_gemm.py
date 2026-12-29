"""ThunderKittens AG+GEMM and GEMM+RS on eight GPUs: a GEMM of one rank with communication attached to a tensor.

    python -m tilesight.examples.distributed_gemm

``tk_ag_gemm`` and ``tk_gemm_rs`` return the arguments of ``Node.predict`` as ``(program, comms, kwargs)``. Tile order,
CTA assignment and communication SMs follow ThunderKittens ``kernels/parallel/{ag_gemm,gemm_rs}``.
"""
from __future__ import annotations

from ..distributed.node import AllGather, Multicast, Node, ReduceScatter
from ..distributed.orders import local_first, rotated_panels
from ..program import Options
from ..program.contract import UnitPipeline
from .gemm import gemm_program

_OPTIONS = Options(cache="fast", ii_mode="resource_ii", cache_sample_budget=None, unit_overlap="producer_prefetch")


def tk_ag_gemm(node: Node, m: int, k: int, n: int, *, comm_sms: int, block_n: int = 256, stages: int = 0, group: int = 12, rank: int = 0):
    """ThunderKittens all-gather + GEMM: C = A B with A split along m over the ranks, n columns per rank.

    comm_sms SMs multicast A in 256 x 128 blocks. The other SMs start with the rank's own rows and wait for every
    remote row of blocks. On B200 a tile has 256 rows and runs on two SMs."""
    wide = node.gpu == "b200"
    row = 256 if wide else 128
    program = gemm_program(
        m=m, n=n, k=k, block_m=row, block_n=block_n, block_k=64, stages=stages or (5 if wide else 4), threads=256 if wide else 384, dtype="bf16",
        accumulation_dtype="fp32", tensor_wait_depth=1, mapper=local_first(m // row, n // block_n, node.ranks, group=group, rank=rank),
        unit_pipeline=UnitPipeline(True, 2 if wide else 1))
    return program, AllGather("A", dim=0, engine=Multicast(sms=comm_sms, tile=(256, 128), window=3)), dict(
        sms_per_tile=2 if wide else 1, rank=rank, options=_OPTIONS, data="gaussian_bf16" if wide else "gaussian")


def tk_gemm_rs(node: Node, m: int, k: int, n: int, *, group: int = 0, rank: int = 0):
    """ThunderKittens GEMM + reduce-scatter: every rank computes partial sums of C and adds each tile to the rank that owns its rows."""
    wide = node.gpu == "b200"
    row = 512 if wide else 128
    program = gemm_program(
        m=m, n=n, k=k, block_m=row, block_n=256, block_k=64, stages=4, threads=384, dtype="bf16", accumulation_dtype="fp32", tensor_wait_depth=1,
        mapper=rotated_panels(m // row, n // 256, node.ranks, group=group or (8 if wide else 12), rank=rank), unit_pipeline=UnitPipeline(True, 1))
    return program, ReduceScatter("C", dim=0), dict(sms_per_tile=2 if wide else 1, persistent=True, rank=rank, options=_OPTIONS,
                                                    data="gaussian_bf16" if wide else "gaussian")


def main() -> None:
    for gpu in ("h200", "b200"):
        node = Node(gpu, ranks=8)
        for name, (program, comm, kwargs) in (("AG+GEMM", tk_ag_gemm(node, 16384, 16384, 2048, comm_sms=8)),
                                              ("GEMM+RS", tk_gemm_rs(node, 16384, 2048, 16384))):
            p = node.predict(program, comm, **kwargs)
            print("%s %s: %.3f ms at %.0f MHz, compute alone %.3f ms, limited by %s"
                  % (gpu, name, 1e3 * p.total_s, p.clock_hz / 1e6, 1e3 * p.compute_s, p.bottleneck))


if __name__ == "__main__":
    main()

"""Distributed kernels written with Node. Each function returns the arguments of Node.predict as (program, comms, kwargs)."""
from __future__ import annotations

from tilesight.tilesight_new_api.program import Options, examples
from tilesight.tilesight_new_api.program.contract import UnitPipeline

from .node import AllGather, Multicast, Node, ReduceScatter
from .orders import local_first, rotated_panels

_OPTIONS = Options(cache="fast", ii_mode="resource_ii", cache_sample_budget=None, unit_overlap="producer_prefetch")


def tk_ag_gemm(node: Node, m: int, k: int, n: int, *, comm_sms: int, block_n: int = 256, stages: int = 0, group: int = 12, rank: int = 0):
    """ThunderKittens all-gather + GEMM: C = A B with A split along m over the ranks, n columns per rank.

    comm_sms SMs multicast A in 256 x 128 blocks. The other SMs start with the rank's own rows and wait for every
    remote row of blocks. On B200 a tile has 256 rows and runs on two SMs."""
    wide = node.gpu == "b200"
    row = 256 if wide else 128
    program = examples.gemm_program(
        m=m, n=n, k=k, block_m=row, block_n=block_n, block_k=64, stages=stages or (5 if wide else 4), threads=256 if wide else 384, dtype="bf16",
        accumulation_dtype="fp32", tensor_wait_depth=1, mapper=local_first(m // row, n // block_n, node.ranks, group=group, rank=rank),
        unit_pipeline=UnitPipeline(True, 2 if wide else 1))
    return program, AllGather("A", dim=0, engine=Multicast(sms=comm_sms, tile=(256, 128), window=3)), dict(
        sms_per_tile=2 if wide else 1, rank=rank, options=_OPTIONS, data="gaussian_bf16" if wide else "gaussian")


def tk_gemm_rs(node: Node, m: int, k: int, n: int, *, group: int = 0, rank: int = 0):
    """ThunderKittens GEMM + reduce-scatter: every rank computes partial sums of C and adds each tile to the rank that owns its rows."""
    wide = node.gpu == "b200"
    row = 512 if wide else 128
    program = examples.gemm_program(
        m=m, n=n, k=k, block_m=row, block_n=256, block_k=64, stages=4, threads=384, dtype="bf16", accumulation_dtype="fp32", tensor_wait_depth=1,
        mapper=rotated_panels(m // row, n // 256, node.ranks, group=group or (8 if wide else 12), rank=rank), unit_pipeline=UnitPipeline(True, 1))
    return program, ReduceScatter("C", dim=0), dict(sms_per_tile=2 if wide else 1, persistent=True, rank=rank, options=_OPTIONS,
                                                    data="gaussian_bf16" if wide else "gaussian")

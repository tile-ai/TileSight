"""The tile program, architecture and options of one measured GEMM (a row of data/single_launch/gemm.csv) for the refined model.

The program repeats the structure of the kernel that was measured: tile, stages, launch order, and whether the producer loads the
next tile while the consumer still computes.  Nothing here is fitted to the measured times.
"""
import copy
import re
from dataclasses import replace

from tilesight.arch.a100 import A100
from tilesight.arch.b200 import B200
from tilesight.arch.b6000 import B6000
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.arch.mi210 import MI210
from tilesight.tilesight_new_api.program import Context, CutlassSm90, Options, UnitPipeline, examples
from tilesight.tilesight_new_api.program.contract import ExplicitOrder
from tilesight.tilesight_new_api.program.latency_model import (A100_CPASYNC_LATENCY, B200_LATENCY, B6000_CPASYNC_LATENCY,
                                                                 H200_SXM_LATENCY, MI210_CK_LATENCY)

CK_GAP_S = 8.8e-6                   # measured idle time between two launches of ckProfiler
BASE = Options(cache="fast", ii_mode="resource_ii", cache_sample_budget=256)
PREFETCH, PLAIN = replace(BASE, unit_overlap="producer_prefetch"), replace(BASE, unit_overlap="none")


def ints(row, *names):
    return [int(row[n]) for n in names]


def h200(row):
    """CUTLASS SM90 persistent kernel (wgmma, TMA)"""
    if not row["raster_order"]:
        raise ValueError(row["note"])
    m, n, k, tm, tn, tk, stages = ints(row, "M", "N", "K", "tile_m", "tile_n", "tile_k", "stages")
    order = CutlassSm90(cluster_m=int(row["cluster_m"]), cluster_n=int(row["cluster_n"]), max_swizzle_size=int(row["swizzle_size"]), raster_order=row["raster_order"])
    prog = examples.gemm_program(m=m, n=n, k=k, block_m=tm, block_n=tn, block_k=tk, stages=stages, dtype="bf16", mapper=order, tensor_wait_depth=1,
                                 unit_pipeline=examples.cutlass_sm90_unit_pipeline(row["kernel"]))
    return prog, H200_SXM().set_to_microbench(), PREFETCH, Context(latency_model=H200_SXM_LATENCY), {}


def b200_pair():
    """Two SMs that share one tile (CUTLASS "2sm" kernels) as one logical SM: half the SMs, twice the per-SM capacities and ports."""
    a = copy.deepcopy(B200().set_to_microbench())
    a.sm_count //= 2
    a.l1_5_group_size //= 2
    for name in ("configurable_smem_capacity", "tmem_capacity_per_sm", "register_capacity_per_sm", "max_blocks_per_sm",
                 "lsu_bytes_per_cycle", "lsu_global_bytes_per_cycle", "issue_warp_instr_per_cycle", "tcgen05_max_m"):
        if getattr(a, name, None):
            setattr(a, name, getattr(a, name) * 2)
    return a, replace(B200_LATENCY, load_bytes_per_cycle=2 * B200_LATENCY.load_bytes_per_cycle, store_bytes_per_cycle=2 * B200_LATENCY.store_bytes_per_cycle)


def b200(row):
    """CUTLASS SM100 persistent kernel (tcgen05, TMA)"""
    m, n, k, tm, tn, tk, stages, cm, cn = ints(row, "M", "N", "K", "tile_m", "tile_n", "tile_k", "stages", "cluster_m", "cluster_n")
    pair = re.search(r"_(\d)sm", row["kernel"]).group(1) == "2"
    arch, latency = b200_pair() if pair else (B200().set_to_microbench(), B200_LATENCY)
    order = CutlassSm90(cluster_m=cm // 2 if pair else cm, cluster_n=cn, max_swizzle_size=int(row["swizzle_size"]), raster_order=row["raster_order"])
    prog = examples.gemm_program(m=m, n=n, k=k, block_m=tm, block_n=tn, block_k=tk, stages=stages, dtype="fp16", accumulation_dtype="fp16", mapper=order,
                                 tensor_wait_depth=1, unit_pipeline=UnitPipeline(producer_prefetch=True, accumulators=examples.sm100_accumulator_stages(tm, tn, 1 + pair)))
    return prog, arch, PREFETCH, Context(latency_model=latency), {"sm_per_slot": 2} if pair else {}


def cutlass2(row, arch, latency, dvfs):
    """CUTLASS 2.x multistage kernel (mma.sync, cp.async): computes the transposed product, tiles in identity-swizzle order"""
    n, m, k, tm, tn, tk, stages = ints(row, "M", "N", "K", "tile_m", "tile_n", "tile_k", "stages")
    rows, cols = -(-m // tm), -(-n // tn)
    log = 3 if cols >= 6 else 2 if cols >= 3 else 1 if cols >= 2 else 0
    order = [(x >> log, (y << log) + (x & ((1 << log) - 1))) for y in range(-(-cols // (1 << log))) for x in range(rows << log)]
    order = ExplicitOrder(tuple(t for t in order if t[1] < cols), label="cutlass2x_identity_swizzle8")
    prog = examples.gemm_program(m=m, n=n, k=k, block_m=tm, block_n=tn, block_k=tk, stages=stages, dtype="fp16", accumulation_dtype="fp16", threads=256,
                                 mapper=order, tensor_wait_depth=0)
    return prog, arch.set_to_microbench(), PLAIN, Context(latency_model=latency), dvfs


def mi210(row):
    """Composable Kernel XDL kernel; its tile order is approximated by groups of 8 tiles along M"""
    m, n, k, tm, tn, tk, stages = ints(row, "M", "N", "K", "tile_m", "tile_n", "tile_k", "stages")
    stages = max(1, min(stages, 64 * 1024 // ((tm * tk + tk * tn) * 2)))        # as many stages as fit in the 64 KiB LDS
    rows, cols, order = -(-m // tm), -(-n // tn), []
    for i in range(rows * cols):
        first = i // (8 * cols) * 8
        size = min(rows - first, 8)
        order.append((first + i % size, i % (8 * cols) // size))
    prog = examples.gemm_program(m=m, n=n, k=k, block_m=tm, block_n=tn, block_k=tk, stages=stages, dtype="fp16", accumulation_dtype="fp32",
                                 threads=int(row["threads"]), mapper=ExplicitOrder(tuple(order), "ck_grouped_m8"), tensor_wait_depth=0)
    return prog, MI210().set_to_microbench(), PLAIN, Context(latency_model=MI210_CK_LATENCY), {"mfma_shape": tuple(int(x) for x in row["mfma_shape"].split("x")), "gap_s": CK_GAP_S}


def build(row):
    """-> program, arch, options, context, arguments of the power model"""
    gpu = row["gpu"]
    if gpu == "B6000":
        return cutlass2(row, B6000(), B6000_CPASYNC_LATENCY, {"tensor_accum": "fp16"})
    if gpu == "A100":
        return cutlass2(row, A100(), A100_CPASYNC_LATENCY, {"tensor_accum": "fp16"})
    return {"H200": h200, "B200": b200, "MI210": mi210}[gpu](row)

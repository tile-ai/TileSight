"""One GEMM of data/single_launch/gemm.csv with the paper's model: the tile, stages and MMA type of the kernel that was measured."""
import types

from tilesight.arch.a100 import A100
from tilesight.arch.b200 import B200
from tilesight.arch.b6000 import B6000
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.arch.mi210 import MI210
from tilesight.fused_op_pipeline_wave.matmul_pipeline_wave import calculate_matmul_pipeline_wave

ARCH = {"A100": A100, "B200": B200, "B6000": B6000, "H200": H200_SXM, "MI210": MI210}
MIN_MMA_TILE = {2: (8, 8, 16), 4: (8, 8, 8), 1: (8, 8, 32), 0.5: (8, 8, 64)}      # by bytes per element


def make_arch(gpu):
    arch = ARCH[gpu]()
    arch = arch.set_to_microbench() or arch
    if not hasattr(arch, "get_tensor_core_minimum_ptx"):
        arch.get_tensor_core_minimum_ptx = types.MethodType(lambda self, bytes=2: MIN_MMA_TILE.get(bytes, (8, 8, 16)), arch)
    return arch


def mma_type(row):
    """instruction family from the profiler's kernel name; "wmma" is the model's generic tensor path (also AMD MFMA)"""
    if row["gpu"] == "MI210":
        return "wmma"
    if "_2sm" in row["kernel"]:
        return "utcmma_cta2"
    if "sm100" in row["kernel"]:
        return "utcmma_cta2" if int(row["cluster_m"]) == 2 else "utcmma_cta1"
    return "wgmma" if "wgmma" in row["math_path"] or "sm90" in row["kernel"] else "wmma"


def predict_us(row):
    tile = tuple(int(row["tile_" + d]) for d in "mnk")
    levels = {x: [1, 1, 1, 2] for x in ("in1", "in2", "out1")}      # every tensor in DRAM, FP16 or BF16
    r = calculate_matmul_pipeline_wave(op_shape=tuple(int(row[d]) for d in "MNK"), tb_shape=tile, wp_shape=(min(tile[0], 64), min(tile[1], 64), tile[2]),
                                       stage_num=int(row["stages"] or 3), arch=make_arch(row["gpu"]), mem_levels=levels, mma_type=mma_type(row))
    return r.total_latency * 1e6

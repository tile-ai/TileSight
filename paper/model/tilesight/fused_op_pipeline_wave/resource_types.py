from typing import Optional
from typing import Tuple
from dataclasses import dataclass


@dataclass
class PerIterationResources:
    ddr_io: float = 0.0
    l2_io: float = 0.0
    l1_5_io: float = 0.0
    smem_io: float = 0.0
    compute_flops: float = 0.0


@dataclass
class PrologueEpilogueResources:
    prologue_ddr_io: float = 0.0
    prologue_l2_io: float = 0.0
    prologue_l1_5_io: float = 0.0
    prologue_smem_io: float = 0.0

    epilogue_compute_flops: float = 0.0

    store_ddr_io: float = 0.0
    store_l2_io: float = 0.0
    store_l1_5_io: float = 0.0   # typically 0 (store bypasses L1.5)
    store_smem_io: float = 0.0


@dataclass
class TileResources:
    per_iter: PerIterationResources
    prologue_epilogue: PrologueEpilogueResources
    num_iterations: int
    stage_num: int
    smem_footprint: float
    reg_footprint: float
    warps_per_block: int
    grids: Tuple[int, ...]


@dataclass
class PipelineDetail:
    prologue_time: float = 0.0
    steady_time_per_iter: float = 0.0
    epilogue_time: float = 0.0
    mem_time_per_iter: float = 0.0
    compute_time_per_iter: float = 0.0


@dataclass
class PipelineResult:
    per_tile_latency: float
    total_latency: float

    ddr_util: float = 0.0
    l2_util: float = 0.0
    l2_hit_rate: float = 0.0
    smem_util: float = 0.0
    compute_util: float = 0.0

    # Footprint
    smem_footprint: float = 0.0
    reg_footprint: float = 0.0

    tiles_per_sm: int = 1
    waves: float = 1.0

    pipeline_detail: Optional[PipelineDetail] = None

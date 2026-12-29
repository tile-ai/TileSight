from tilesight.arch.arch_base import Arch
from tilesight.serving.noc.noc_topo import Hierarchy
from tilesight.serving.utils.granularity import Modeling_Granularity
from tilesight.serving.utils.op_bytes import OpBytes
from tilesight.serving.cost.op_perf_stats import OpPerfStats
from tilesight.serving.parallelism.parallel import ParallelScheme
from tilesight.serving.llm.add_residual.add_residual_coarse import add_residual_coarse


def add_residual_top(bs:int, seq:int, hidden:int, parallel:ParallelScheme, next_parallel:ParallelScheme, add_residual_bytes:OpBytes, granularity:Modeling_Granularity, single_chip:Arch, noc_hierarchy:Hierarchy) -> tuple[float, OpPerfStats]:
    # x from smem possibly, x_residual from ddr, y to smem possibly
    # but usually x needs collectives to reconstruct the tensor, so from ddr makes more sense

    if seq == 1:
        assert parallel.sp == 1

    
    if granularity.get_mode() == "coarse":
        return add_residual_coarse(bs, seq, hidden, parallel, next_parallel, add_residual_bytes, granularity, single_chip, noc_hierarchy)
    
    elif granularity.get_mode() == "fine":
        pass
    elif granularity.get_mode() == "roof":
        pass
    
    
    pass

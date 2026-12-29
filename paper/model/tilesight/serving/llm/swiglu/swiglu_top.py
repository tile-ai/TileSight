from tilesight.arch.arch_base import Arch
from tilesight.serving.noc.noc_topo import Hierarchy
from tilesight.serving.utils.granularity import Modeling_Granularity
from tilesight.serving.utils.op_bytes import OpBytes
from tilesight.serving.parallelism.parallel import ParallelScheme
from tilesight.serving.llm.swiglu.swiglu_coarse import swiglu_coarse


def swiglu_top(bs:int, seq:int, hidden:int, up_hidden:int, parallel:ParallelScheme, next_parallel:ParallelScheme, swiglu_bytes:OpBytes, granularity:Modeling_Granularity, single_chip:Arch, noc_hierarchy:Hierarchy):
    # ( (x @ W1) ⊗ silu(x @ W2) @ W3

    if seq == 1:
        assert parallel.sp == 1

    
    if granularity.get_mode() == "coarse":
        total_time, stats = swiglu_coarse(bs, seq, hidden, up_hidden, parallel, next_parallel, swiglu_bytes, granularity, single_chip, noc_hierarchy)
        return total_time, stats
    elif granularity.get_mode() == "fine":
        pass
    elif granularity.get_mode() == "roof":
        pass

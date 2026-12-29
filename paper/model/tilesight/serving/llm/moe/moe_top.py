"""
Parallel partition for MoE inference.
"""
import logging
import numpy as np
from tilesight.arch.arch_base import Arch
from tilesight.serving.noc.noc_topo import Hierarchy
from tilesight.serving.utils.granularity import Modeling_Granularity
from tilesight.serving.utils.op_bytes import OpBytes
from tilesight.serving.parallelism.parallel import ParallelScheme
from tilesight.serving.utils.allocate_ep import allocate_ep
from tilesight.serving.llm.moe.moe_coarse import moe_coarse

log = logging.getLogger(__name__) 


def moe_top(bs:int, seq:int, hidden:int, moe_down_hidden:int, parallel:ParallelScheme, next_parallel:ParallelScheme, expert_bytes:OpBytes, gate_bytes:OpBytes, num_shared_experts:int, num_routed_experts:int, num_activated_experts:int, routing_array:np.ndarray, granularity:Modeling_Granularity, single_chip:Arch, noc_hierarchy:Hierarchy):
    """
    MoE's EP means dp/sp in other modules without experts
    """

    # function-level call counter

    # ( (x @ W1) ⊗ silu(x @ W2) @ W3
    if parallel.ep != 1 and (parallel.ep1 is None or parallel.ep2 is None):
        log.warning("parallel.ep1 is None or parallel.ep2 is None, allocate ep")
        parallel = allocate_ep(parallel, bs, seq)

    if seq == 1:
        assert parallel.sp == 1
        assert parallel.ep2 == 1

    

    
    if granularity.get_mode() == "coarse":
        total_time, stats = moe_coarse(bs, seq, hidden, moe_down_hidden, parallel, next_parallel, expert_bytes, gate_bytes, num_shared_experts, num_routed_experts, num_activated_experts, routing_array, granularity, single_chip, noc_hierarchy)
        return total_time, stats
    elif granularity.get_mode() == "fine":
        pass
    elif granularity.get_mode() == "roof":
        pass

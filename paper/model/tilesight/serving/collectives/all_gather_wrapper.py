import logging
from tilesight.serving.noc.noc_topo import Hierarchy
from tilesight.serving.parallelism.parallel import ParallelScheme
from tilesight.serving.noc.traffic_matrix import TrafficMatrix
from tilesight.serving.noc.noc_topo import get_extend_max_routes_with_traffic

log = logging.getLogger(__name__)


def all_gather_sp_fission(parallel:ParallelScheme, noc_hierarchy:Hierarchy, bytes_needed_per_device:int, next_virtual_sp:int):

    all_gather_bytes = bytes_needed_per_device
    log.info("all_gather_bytes: %s", all_gather_bytes)
    if parallel.sp == 1:
        all_gather_hop_latency, all_gather_ext_max = 0, 0
        all_gather_traffic = None
        return all_gather_hop_latency, all_gather_ext_max, all_gather_traffic
    all_gather_bytes_per_pair = all_gather_bytes / (parallel.sp -1)
    log.info("all_gather_bytes_per_pair: %s", all_gather_bytes_per_pair)

    new_virtual_parallel = ParallelScheme(tp=parallel.tp, ep=parallel.ep, sp=int(parallel.sp/next_virtual_sp), cp=1, dp=1, pp=int(parallel.world_size()/parallel.tp/parallel.ep/(parallel.sp/next_virtual_sp)))
    
    new_virtual_all_gather_byte_per_pair=all_gather_bytes/new_virtual_parallel.sp
    log.info("new_virtual_all_gather_byte_per_pair: %s", new_virtual_all_gather_byte_per_pair)
    # reconstruct the weight matrix
    tm = TrafficMatrix(new_virtual_parallel.world_size())
    tm.add_intra_group_traffic("sp", new_virtual_all_gather_byte_per_pair, tp=new_virtual_parallel.tp, ep=new_virtual_parallel.ep, sp=new_virtual_parallel.sp, cp=new_virtual_parallel.cp, dp=new_virtual_parallel.dp, pp=new_virtual_parallel.pp)
    all_gather_hop_latency, all_gather_ext_max, all_gather_overall_time, all_gather_traffic= get_extend_max_routes_with_traffic(tm, noc_hierarchy)

    log.info("all_gather_sp_fission, noc_hop_time: %s, noc_ext_max: %s, noc_overall_time: %s", all_gather_hop_latency, all_gather_ext_max, all_gather_overall_time)

    return all_gather_hop_latency, all_gather_ext_max, all_gather_traffic

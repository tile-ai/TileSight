import logging
import math
from numpy import uint64
from tilesight.serving.noc.noc_topo import Hierarchy
from tilesight.serving.utils.granularity import Modeling_Granularity
from tilesight.serving.utils.op_bytes import OpBytes
from tilesight.serving.parallelism.parallel import ParallelScheme
from tilesight.serving.noc.traffic_matrix import TrafficMatrix
from tilesight.serving.noc.noc_topo import get_extend_max_routes_with_traffic

log = logging.getLogger(__name__)


def reduce_scatter_rabenseifner(all_reduce_op_bytes:OpBytes, parallel:ParallelScheme, noc_hierarchy:Hierarchy, granularity:Modeling_Granularity, dim_to_process:str, bytes:int):
    
    dim_to_process = dim_to_process.lower()
    if dim_to_process not in {"tp", "ep", "sp", "cp", "dp", "pp"}:
        raise ValueError("dim_to_process must be tp, ep, sp, cp, dp or pp")

    dim_size_map = {"tp": parallel.tp, "ep": parallel.ep, "sp": parallel.sp, "cp": parallel.cp, "dp": parallel.dp, "pp": parallel.pp}
    
    gsize = int(dim_size_map[dim_to_process])
    
    # assert gsize is power of 2
    assert gsize & (gsize - 1) == 0, log.error("gsize must be power of 2, gsize: %s", gsize)

    stages = int(math.log2(gsize))

    bytes_each_device = bytes 
    total_noc_hop_time = 0
    total_noc_ext_max = 0

    tm = TrafficMatrix(parallel.world_size())

    total_traffic = None
    for stage in range(stages):
        stride = 1 << stage
        # rabensiefer, many stages, less data
        bytes_each_iter = bytes_each_device / (1<<(stage+1))


        traffic_pairs = []
        for i in range(gsize):
            partner = i ^ stride
            traffic_pairs.append([bytes_each_iter, i, partner])

        tm.add_intra_group_traffic_pair_bulk(
            dim_to_process,
            traffic_pairs,
            tp=parallel.tp, ep=parallel.ep, sp=parallel.sp, cp=parallel.cp, dp=parallel.dp, pp=parallel.pp,
        )

        noc_hop_time_1, noc_ext_max_1, noc_overall_time_1, noc_traffic_1 = get_extend_max_routes_with_traffic(tm, noc_hierarchy)
        total_noc_hop_time += noc_hop_time_1
        total_noc_ext_max += noc_ext_max_1
        if total_traffic is None:
            total_traffic = noc_traffic_1.copy()
        else:
            total_traffic += noc_traffic_1


        tm.reset()

    # no broadcast process, so only half is enough
    log.info(
        "reduce_scatter_rabenseifner, stages: %s, total_noc_hop_time: %s, total_noc_ext_max: %s",
        stages,
        total_noc_hop_time,
        total_noc_ext_max,
    )

    return total_noc_hop_time, total_noc_ext_max, total_traffic


def reduce_scatter_wrapper(all_reduce_op_bytes:OpBytes, parallel:ParallelScheme, noc_hierarchy:Hierarchy, granularity:Modeling_Granularity, dim_to_process:str, bytes:int):
    bytes = uint64(bytes)


    latency_rab, link_rab, traffic_rab = reduce_scatter_rabenseifner(all_reduce_op_bytes, parallel, noc_hierarchy, granularity, dim_to_process, bytes)


    total_rab = latency_rab + link_rab


    best_algo = "rabenseifner"
    best_latency = latency_rab
    best_link = link_rab
    best_traffic = traffic_rab
    best_total = total_rab


    log.info(
        "all_reduce_select: algo=%s, latency=%s, link=%s, total=%s; candidates: rabenseifner(total=%s), ",
        best_algo,
        best_latency,
        best_link,
        best_total,
        total_rab,
    )

    return best_latency, best_link, best_traffic

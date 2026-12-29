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


def reduce_partial_brodcast_rabenseifner(all_reduce_op_bytes:OpBytes, parallel:ParallelScheme, noc_hierarchy:Hierarchy, granularity:Modeling_Granularity, dim_to_process:str, broadcast_degree:int, bytes:int):
    
    dim_to_process = dim_to_process.lower()
    if dim_to_process not in {"tp", "ep", "sp", "cp", "dp", "pp"}:
        raise ValueError("dim_to_process must be tp, ep, sp, cp, dp or pp")

    dim_size_map = {"tp": parallel.tp, "ep": parallel.ep, "sp": parallel.sp, "cp": parallel.cp, "dp": parallel.dp, "pp": parallel.pp}
    
    gsize = int(dim_size_map[dim_to_process])
    
    # assert gsize is power of 2
    assert gsize & (gsize - 1) == 0, log.error("gsize must be power of 2, gsize: %s", gsize)
    
    assert broadcast_degree & (broadcast_degree - 1) == 0 and broadcast_degree <= gsize, \
        log.error("broadcast_degree must be power of 2 and less or equal to gsize, broadcast_degree: %s, gsize: %s", broadcast_degree, gsize)

    stages = int(math.log2(gsize))

    bytes_each_device = bytes 
    total_noc_hop_time = 0
    total_noc_ext_max = 0

    tm = TrafficMatrix(parallel.world_size())

    # for stage in range(stages):
    #     # rabensiefer, many stages, less data
        

    #     for i in range(gsize):

    #     tm.add_intra_group_traffic_pair_bulk(
    #         dim_to_process,
    #         traffic_pairs,
    #     )


    # # no broadcast process, so only half is enough
    # log.info(
    #     "reduce_partial_brodcast_rabenseifner, stages: %s, total_noc_hop_time: %s, total_noc_ext_max: %s",
    #     stages,
    #     total_noc_hop_time,
    #     total_noc_ext_max,
    # )


    # Lists to store the communication cost of each stage
    stage_hop_times = []
    stage_ext_maxes = []
    stage_traffics = []
    total_traffic = None

    # --- Phase 1: Reduce-Scatter (Always performed) ---
    # This phase consists of `stages` steps. We calculate and store the cost of each step.
    for stage in range(stages):
        stride = 1 << stage
        # In Rabenseifner, the data exchanged at each stage gets progressively smaller.
        bytes_each_iter = bytes_each_device / (1 << (stage + 1))

        traffic_pairs = []
        for i in range(gsize):
            # Each device exchanges data with its partner at the current stride
            partner = i ^ stride
            traffic_pairs.append([bytes_each_iter, i, partner])

        tm.add_intra_group_traffic_pair_bulk(
            dim_to_process,
            traffic_pairs,
            tp=parallel.tp, ep=parallel.ep, sp=parallel.sp, cp=parallel.cp, dp=parallel.dp, pp=parallel.pp,
        )

        noc_hop_time_1, noc_ext_max_1, _, noc_traffic_1 = get_extend_max_routes_with_traffic(tm, noc_hierarchy)

        # Add to total cost and also store per-stage cost
        total_noc_hop_time += noc_hop_time_1
        total_noc_ext_max += noc_ext_max_1
        stage_hop_times.append(noc_hop_time_1)
        stage_ext_maxes.append(noc_ext_max_1)
        stage_traffics.append(noc_traffic_1.copy())
        if total_traffic is None:
            total_traffic = noc_traffic_1.copy()
        else:
            total_traffic += noc_traffic_1

        tm.reset()

    # --- Phase 2: Partial All-Gather (Broadcast) ---
    # This phase is the reverse of the reduce-scatter.
    # The number of steps is determined by broadcast_degree.
    # We reuse the costs calculated in Phase 1 to save computation time.
    broadcast_stages = int(math.log2(broadcast_degree))

    # The loop iterates backward through the stored times.
    # e.g., if stages=3 (indices 0,1,2) and broadcast_stages=2, it adds times from index 2, then index 1.
    for stage_idx in range(stages - 1, stages - 1 - broadcast_stages, -1):
        total_noc_hop_time += stage_hop_times[stage_idx]
        total_noc_ext_max += stage_ext_maxes[stage_idx]
        total_traffic += stage_traffics[stage_idx]

    total_communication_steps = stages + broadcast_stages
    log.info(
        "reduce_partial_brodcast_rabenseifner: gsize=%s, broadcast_degree=%s, total_steps=%s, total_noc_hop_time=%s, total_noc_ext_max=%s",
        gsize,
        broadcast_degree,
        total_communication_steps,
        total_noc_hop_time,
        total_noc_ext_max,
    )

    return total_noc_hop_time, total_noc_ext_max, total_traffic


def reduce_partial_brodcast_wrapper(all_reduce_op_bytes:OpBytes, parallel:ParallelScheme, noc_hierarchy:Hierarchy, granularity:Modeling_Granularity, dim_to_process:str, broadcast_degree:int, bytes:int):
    bytes = uint64(bytes)


    latency_rab, link_rab, traffic_rab = reduce_partial_brodcast_rabenseifner(all_reduce_op_bytes, parallel, noc_hierarchy, granularity, dim_to_process, broadcast_degree, bytes)


    total_rab = latency_rab + link_rab


    best_algo = "rabenseifner"
    best_latency = latency_rab
    best_link = link_rab
    best_traffic = traffic_rab
    best_total = total_rab


    log.info(
        "reduce_partial_brodcast_select: algo=%s, latency=%s, link=%s, total=%s; candidates: rabenseifner(total=%s), ",
        best_algo,
        best_latency,
        best_link,
        best_total,
        total_rab,
    )

    return best_latency, best_link, best_traffic

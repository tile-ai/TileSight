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


def all_reduce_recursive_doubling(all_reduce_op_bytes:OpBytes, parallel:ParallelScheme, noc_hierarchy:Hierarchy, granularity:Modeling_Granularity, dim_to_process:str, bytes:int):
    
    dim_to_process = dim_to_process.lower()
    if dim_to_process not in {"tp", "ep", "sp", "cp", "dp", "pp"}:
        raise ValueError("dim_to_process must be tp, ep, sp, cp, dp or pp")

    dim_size_map = {"tp": parallel.tp, "ep": parallel.ep, "sp": parallel.sp, "cp": parallel.cp, "dp": parallel.dp, "pp": parallel.pp}
    
    gsize = int(dim_size_map[dim_to_process])
    
    # assert gsize is power of 2
    assert gsize & (gsize - 1) == 0, log.error("gsize must be power of 2, gsize: %s", gsize)

    stages = int(math.log2(gsize))

    bytes_each_iter = bytes 
    total_noc_hop_time = 0
    total_noc_ext_max = 0

    tm = TrafficMatrix(parallel.world_size())

    total_traffic = None
    for stage in range(stages):
        stride = 1 << stage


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

    log.info(
        "all_reduce_recursive_doubling, stages: %s, total_noc_hop_time: %s, total_noc_ext_max: %s",
        stages,
        total_noc_hop_time,
        total_noc_ext_max,
    )

    return total_noc_hop_time, total_noc_ext_max, total_traffic


def all_reduce_ring(all_reduce_op_bytes:OpBytes, parallel:ParallelScheme, noc_hierarchy:Hierarchy, granularity:Modeling_Granularity, dim_to_process:str, bytes:int):
    dim_to_process = dim_to_process.lower()
    if dim_to_process not in {"tp", "ep", "sp", "cp", "dp", "pp"}:
        raise ValueError("dim_to_process must be tp, ep, sp, cp, dp or pp")

    dim_size_map = {"tp": parallel.tp, "ep": parallel.ep, "sp": parallel.sp, "cp": parallel.cp, "dp": parallel.dp, "pp": parallel.pp}
    
    gsize = int(dim_size_map[dim_to_process])

    stages = (gsize-1)*2
    # bytes means each device holding each tensor size
    
    bytes_each_iter = bytes / gsize

    tm = TrafficMatrix(parallel.world_size())

    # let's construct the ring pair along with the bytes_each_iter
    traffic_pairs = []
    for i in range(gsize):
        traffic_pairs.append([bytes_each_iter, i, (i+1)%gsize])

    tm.add_intra_group_traffic_pair_bulk(
        dim_to_process,
        traffic_pairs,
        tp=parallel.tp, ep=parallel.ep, sp=parallel.sp, cp=parallel.cp, dp=parallel.dp, pp=parallel.pp,
    )

    noc_hop_time_1, noc_ext_max_1, noc_overall_time_1, noc_traffic_1 = get_extend_max_routes_with_traffic(tm, noc_hierarchy)

    
    log.info("all_reduce_ring, noc_hop_time: %s, noc_ext_max: %s, noc_overall_time: %s", noc_hop_time_1*stages, noc_ext_max_1*stages, noc_overall_time_1*stages)

    return noc_hop_time_1*stages, noc_ext_max_1*stages, noc_traffic_1*stages


def all_reduce_rabenseifner(all_reduce_op_bytes:OpBytes, parallel:ParallelScheme, noc_hierarchy:Hierarchy, granularity:Modeling_Granularity, dim_to_process:str, bytes:int):
    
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

    total_noc_hop_time*=2
    total_noc_ext_max*=2
    total_traffic*=2
    stages_doubling=stages*2
    log.info(
        "all_reduce_rabenseifner, stages: %s, total_noc_hop_time: %s, total_noc_ext_max: %s",
        stages_doubling,
        total_noc_hop_time,
        total_noc_ext_max,
    )

    return total_noc_hop_time, total_noc_ext_max, total_traffic


def all_reduce_double_tree(all_reduce_op_bytes:OpBytes, parallel:ParallelScheme, noc_hierarchy:Hierarchy, granularity:Modeling_Granularity, dim_to_process:str, bytes:int):
    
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
    total_traffic = None

    tm = TrafficMatrix(parallel.world_size())

    bytes_each_iter = bytes_each_device / 2

    a_levels = []
    current_nodes = list(range(0, gsize, 2))
    while len(current_nodes) >= 2:
        next_nodes = []
        level_pairs = []
        for j in range(0, len(current_nodes), 2):
            left = current_nodes[j]
            right = current_nodes[j + 1]
            parent = (left + right) // 2
            level_pairs.append([left, parent])
            level_pairs.append([right, parent])
            next_nodes.append(parent)
        a_levels.append(level_pairs)
        current_nodes = next_nodes
    if len(current_nodes) == 1:
        a_levels.append([[current_nodes[0], gsize - 1]])

    b_levels = []
    current_nodes = list(range(1, gsize, 2))
    while len(current_nodes) >= 2:
        next_nodes = []
        level_pairs = []
        for j in range(0, len(current_nodes), 2):
            left = current_nodes[j]
            right = current_nodes[j + 1]
            parent = (left + right) // 2
            level_pairs.append([left, parent])
            level_pairs.append([right, parent])
            next_nodes.append(parent)
        b_levels.append(level_pairs)
        current_nodes = next_nodes
    if len(current_nodes) == 1:
        b_levels.append([[current_nodes[0], 0]])

    assert len(a_levels) == stages and len(b_levels) == stages, \
        f"double_tree levels mismatch, a: {len(a_levels)}, b: {len(b_levels)}, stages: {stages}"

    for lvl in range(stages):
        traffic_pairs = []
        for src, dst in a_levels[lvl]:
            traffic_pairs.append([bytes_each_iter, src, dst])
        for src, dst in b_levels[lvl]:
            traffic_pairs.append([bytes_each_iter, src, dst])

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

    for lvl in range(stages - 1, -1, -1):
        traffic_pairs = []
        for src, dst in a_levels[lvl]:
            traffic_pairs.append([bytes_each_iter, dst, src])
        for src, dst in b_levels[lvl]:
            traffic_pairs.append([bytes_each_iter, dst, src])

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

    log.info(
        "all_reduce_double_tree, stages_total: %s, total_noc_hop_time: %s, total_noc_ext_max: %s",
        stages * 2,
        total_noc_hop_time,
        total_noc_ext_max,
    )

    return total_noc_hop_time, total_noc_ext_max, total_traffic


def all_reduce_all_to_all(all_reduce_op_bytes:OpBytes, parallel:ParallelScheme, noc_hierarchy:Hierarchy, granularity:Modeling_Granularity, dim_to_process:str, bytes:int):
    dim_to_process = dim_to_process.lower()
    if dim_to_process not in {"tp", "ep", "sp", "cp", "dp", "pp"}:
        raise ValueError("dim_to_process must be tp, ep, sp, cp, dp or pp")

    dim_size_map = {"tp": parallel.tp, "ep": parallel.ep, "sp": parallel.sp, "cp": parallel.cp, "dp": parallel.dp, "pp": parallel.pp}
    
    gsize = int(dim_size_map[dim_to_process])

    stages = 1
    # bytes means each device holding each tensor size
    
    bytes_each_iter = bytes

    tm = TrafficMatrix(parallel.world_size())
    tm.add_intra_group_traffic(dim_to_process, bytes_each_iter, tp=parallel.tp, ep=parallel.ep, sp=parallel.sp, cp=parallel.cp, dp=parallel.dp, pp=parallel.pp)

    noc_hop_time_1, noc_ext_max_1, noc_overall_time_1, noc_traffic_1= get_extend_max_routes_with_traffic(tm, noc_hierarchy)

    
    log.info("all_reduce_all_to_all, noc_hop_time: %s, noc_ext_max: %s, noc_overall_time: %s", noc_hop_time_1*stages, noc_ext_max_1*stages, noc_overall_time_1*stages)

    return noc_hop_time_1, noc_ext_max_1, noc_traffic_1


def all_reduce_wrapper(all_reduce_op_bytes:OpBytes, parallel:ParallelScheme, noc_hierarchy:Hierarchy, granularity:Modeling_Granularity, dim_to_process:str, bytes:int):
    bytes = uint64(bytes)

    latency_rd, link_rd, traffic_rd = all_reduce_recursive_doubling(all_reduce_op_bytes, parallel, noc_hierarchy, granularity, dim_to_process, bytes)
    latency_ring, link_ring, traffic_ring = all_reduce_ring(all_reduce_op_bytes, parallel, noc_hierarchy, granularity, dim_to_process, bytes)
    latency_rab, link_rab, traffic_rab = all_reduce_rabenseifner(all_reduce_op_bytes, parallel, noc_hierarchy, granularity, dim_to_process, bytes)
    latency_tree, link_tree, traffic_tree = all_reduce_double_tree(all_reduce_op_bytes, parallel, noc_hierarchy, granularity, dim_to_process, bytes)
    latency_all2all, link_all2all, traffic_all2all = all_reduce_all_to_all(all_reduce_op_bytes, parallel, noc_hierarchy, granularity, dim_to_process, bytes)

    total_rd = latency_rd + link_rd
    total_ring = latency_ring + link_ring
    total_rab = latency_rab + link_rab
    total_tree = latency_tree + link_tree
    total_all2all = latency_all2all + link_all2all

    best_algo = "recursive_doubling"
    best_latency = latency_rd
    best_link = link_rd
    best_traffic = traffic_rd
    best_total = total_rd

    if total_ring < best_total:
        best_algo = "ring"
        best_latency = latency_ring
        best_link = link_ring
        best_traffic = traffic_ring
        best_total = total_ring

    if total_rab < best_total:
        best_algo = "rabenseifner"
        best_latency = latency_rab
        best_link = link_rab
        best_traffic = traffic_rab
        best_total = total_rab

    if total_tree < best_total:
        best_algo = "double_tree"
        best_latency = latency_tree
        best_link = link_tree
        best_traffic = traffic_tree
        best_total = total_tree

    if total_all2all < best_total:
        best_algo = "all_to_all"
        best_latency = latency_all2all
        best_link = link_all2all
        best_traffic = traffic_all2all
        best_total = total_all2all

    log.info(
        "all_reduce_select: algo=%s, latency=%s, link=%s, total=%s; candidates: recursive_doubling(total=%s), ring(total=%s), rabenseifner(total=%s), double_tree(total=%s), all_to_all(total=%s)",
        best_algo,
        best_latency,
        best_link,
        best_total,
        total_rd,
        total_ring,
        total_rab,
        total_tree,
        total_all2all,
    )

    return best_latency, best_link, best_traffic

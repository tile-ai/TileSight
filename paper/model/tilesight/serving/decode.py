import dataclasses
import logging
import math
import numpy as np
from tilesight.arch.arch_base import Arch
from tilesight.serving.noc.noc_topo import Hierarchy
from tilesight.serving.llm_arch.llm_base import LLM_Arch
from tilesight.serving.cost.model_perf_stats import ModelPerfStats
from tilesight.serving.utils.granularity import Modeling_Granularity
from tilesight.serving.cost.op_perf_stats import OpPerfStats
from tilesight.serving.parallelism.parallel import ParallelScheme
from tilesight.serving.noc.traffic_matrix import TrafficMatrix
from tilesight.serving.llm.add_residual.add_residual_top import add_residual_top
from tilesight.serving.noc.noc_topo import get_extend_max_routes_with_traffic
from tilesight.serving.llm.gqa.gqa_decode_top import gqa_decode_kv_list_top
from tilesight.serving.llm.mla.mla_decode_top import mla_decode_kv_list_top
from tilesight.serving.llm.moe.moe_top import moe_top
from tilesight.serving.llm.rms_norm.rms_norm_top import rms_norm_top
from tilesight.serving.llm.swiglu.swiglu_top import swiglu_top

log = logging.getLogger(__name__) 


def _get_effective_moe_parallel(moe_parallel: ParallelScheme, tp_transform_moe: str, num_routed_experts: int = 0) -> ParallelScheme:
    """Return the actual ParallelScheme used for MoE ops based on tp_transform_moe mode."""
    if tp_transform_moe == "replace_only":
        combined = moe_parallel.ep * moe_parallel.tp
        if num_routed_experts > 0 and combined > num_routed_experts:
            ep = num_routed_experts
            tp = combined // num_routed_experts
        else:
            ep = combined
            tp = 1
        return dataclasses.replace(
            moe_parallel, tp=tp,
            ep=ep,
            ep1=ep,
            ep2=1,
        )
    return moe_parallel  # "none" – keep as-is


def modeling_decode(model_arch:LLM_Arch, bs:int, seq:int, cached_kv_list:list[int], moe_parallel:ParallelScheme, non_moe_parallel:ParallelScheme, single_chip:Arch, noc_hierarchy:Hierarchy, granularity:Modeling_Granularity, routing_array: np.ndarray, tp_transform_moe:str="replace_only"):

    parallel = non_moe_parallel
    hidden = model_arch.hidden_size
    shard_layer = math.ceil(model_arch.num_layer/non_moe_parallel.pp)

    num_routed = model_arch.moe_arch.num_routed_experts if model_arch.moe_arch is not None else 0
    effective_moe_parallel = _get_effective_moe_parallel(moe_parallel, tp_transform_moe, num_routed_experts=num_routed)

    model_stats = ModelPerfStats(
        name=(
            f"model={model_arch.name}-decode-"
            f"bs{bs}-"
            f"seq{seq}-"
            f"tp{moe_parallel.tp}-"
            f"ep{moe_parallel.ep}-"
            f"sp{moe_parallel.sp}-"
            f"cp{moe_parallel.cp}-"
            f"dp{moe_parallel.dp}-"
            f"pp{moe_parallel.pp}-"
            f"fsdp{moe_parallel.fsdp}-"
        ),
        dump_perf_log=granularity.dump_perf_log,
    )

    

    # for energy calculation: 
    # we need a global record for all the tm_demo, reg_rw, smem_rw, l2_rw, dram_rw, sfu_ops, cuda_ops, tensor_ops

    

    def get_pipeline_time():

        pp_op_stats = OpPerfStats(op_name="pp_overhead", dump_perf_log=granularity.dump_perf_log)
        

        if parallel.pp == 1:
            return 0, None

        shard_bs = math.ceil(bs / non_moe_parallel.dp)
        shard_seq = math.ceil(seq / non_moe_parallel.sp)
        hidden = model_arch.hidden_size
        activation_bytes = model_arch.add_residual_bytes.input1.num_bytes

        pipeline_activation_bytes = shard_bs * shard_seq * hidden * activation_bytes

        pp_time_list = []
        
        for i in range(parallel.pp - 1):
            traffic_pair = [[pipeline_activation_bytes, i, (i+1)%parallel.pp]]
            tm = TrafficMatrix(parallel.world_size())
            tm.add_intra_group_traffic_pair_bulk("pp", traffic_pair, tp=parallel.tp, ep=parallel.ep, sp=parallel.sp, cp=parallel.cp, dp=parallel.dp, pp=parallel.pp)
            pp_hop_latency, pp_ext_max, pp_overall_time, traffic = get_extend_max_routes_with_traffic(tm, noc_hierarchy, True)
            pp_time_list.append(pp_overall_time)
            pp_op_stats.append_traffic(traffic, hop_time_s=pp_hop_latency, link_time_s=pp_ext_max, comm_time_s=pp_overall_time)

        return (max(pp_time_list), pp_op_stats) if pp_time_list else (0.0, None)

    pp_p2p_time, pp_op_stats = get_pipeline_time()
    

    if pp_op_stats is not None:
        pp_op_stats.finalize(total_time_s=pp_p2p_time, h=noc_hierarchy)
        model_stats.add(pp_op_stats, n=1)

    time_gqa_list = []
    time_mla_list = []
    mla_op_stats_list = []

    # for cached_kv in cached_kv_list:

    #     if model_arch.gqa_arch is not None:
    #     else:

    #     if model_arch.mla_arch is not None:
    #     else:

    middle_kv_idx = len(cached_kv_list) // 2

    if model_arch.gqa_arch is not None:
        time_gqa_list, gpq_op_stats_list = gqa_decode_kv_list_top(bs=bs, seq=seq, cached_kv_list=cached_kv_list, hidden=hidden, num_head=model_arch.gqa_arch.num_head, num_kv_head=model_arch.gqa_arch.num_kv_head, head_dim=model_arch.gqa_arch.head_dim, parallel=parallel, atten_parallel=parallel, next_parallel=parallel, atten_bytes=model_arch.gqa_arch.atten_bytes, granularity=granularity, single_chip=single_chip, noc_hierarchy=noc_hierarchy)
        time_gqa_list = [x * shard_layer for x in time_gqa_list]
        
        model_stats.add(gpq_op_stats_list[middle_kv_idx], n=shard_layer)
    else:
        time_gqa_list = [0] * len(cached_kv_list)

    if model_arch.mla_arch is not None:
        time_mla_list, mla_op_stats_list = mla_decode_kv_list_top(bs=bs, seq=seq, cached_kv_list=cached_kv_list, model_arch=model_arch, parallel=parallel, atten_parallel=parallel, next_parallel=parallel, granularity=granularity, single_chip=single_chip, noc_hierarchy=noc_hierarchy)
        time_mla_list = [x * shard_layer for x in time_mla_list]
        model_stats.add(mla_op_stats_list[middle_kv_idx], n=shard_layer)
    else:
        time_mla_list = [0] * len(cached_kv_list)

    if model_arch.dense_ffn_arch is not None:
        time_dense_ffn, dense_ffn_stats = swiglu_top(bs=bs, seq=seq, hidden=hidden, up_hidden=model_arch.dense_ffn_arch.up_hidden, parallel=parallel, next_parallel=parallel, swiglu_bytes=model_arch.dense_ffn_arch.swiglu_bytes, granularity=granularity, single_chip=single_chip, noc_hierarchy=noc_hierarchy)
        shard_dense_layer = math.ceil(model_arch.num_dense_layer/parallel.pp)
        time_dense_ffn = time_dense_ffn * shard_dense_layer
        model_stats.add(dense_ffn_stats, n=shard_dense_layer)
    else:
        time_dense_ffn = 0

    if model_arch.moe_arch is not None:
        time_moe, moe_stats = moe_top(bs=bs, seq=seq, hidden=hidden, moe_down_hidden=model_arch.moe_arch.moe_down_hidden, parallel=effective_moe_parallel, next_parallel=effective_moe_parallel, expert_bytes=model_arch.moe_arch.expert_bytes, gate_bytes=model_arch.moe_arch.gate_bytes, num_shared_experts=model_arch.moe_arch.num_shared_experts, num_routed_experts=model_arch.moe_arch.num_routed_experts, num_activated_experts=model_arch.moe_arch.num_activated_experts, routing_array=routing_array, granularity=granularity, single_chip=single_chip, noc_hierarchy=noc_hierarchy)
        shard_moe_layer = math.ceil(model_arch.num_moe_layer/parallel.pp)
        time_moe = time_moe * shard_moe_layer
        model_stats.add(moe_stats, n=shard_moe_layer)
    else:
        time_moe = 0   

    time_rms_norm, rms_norm_stats = rms_norm_top(bs=bs, seq=seq, hidden=hidden, parallel=parallel, next_parallel=parallel, rms_norm_bytes=model_arch.rms_norm_bytes,
        granularity=granularity, single_chip=single_chip, noc_hierarchy=noc_hierarchy)
    time_rms_norm = time_rms_norm * shard_layer * 2
    model_stats.add(rms_norm_stats, n=2*shard_layer)

    time_add_residual, op_stats=add_residual_top(bs=bs, seq=seq, hidden=hidden, parallel=parallel, next_parallel=parallel, add_residual_bytes=model_arch.add_residual_bytes, 
        granularity=granularity, single_chip=single_chip, noc_hierarchy=noc_hierarchy)
    time_add_residual = time_add_residual * shard_layer * 2
    model_stats.add(op_stats, n=2*shard_layer)


    # here we got tm_energy_record

    time_total_list = []
    for i in range(len(cached_kv_list)):
        time_total = pp_p2p_time + time_gqa_list[i] + time_mla_list[i] + time_dense_ffn + time_moe + time_rms_norm + time_add_residual
        time_total_list.append((pp_p2p_time, time_gqa_list[i], time_mla_list[i], time_dense_ffn, time_moe, time_rms_norm, time_add_residual, time_total))
        log.info("p2p time: %s s, gqa time: %s s, mla time: %s s, dense_ffn time: %s s, moe time: %s s, rms_norm time: %s s, add_residual time: %s s", pp_p2p_time, time_gqa_list[i], time_mla_list[i], time_dense_ffn, time_moe, time_rms_norm, time_add_residual)
        log.info("total time: %s s", time_total)

    model_stats.finalize(h=noc_hierarchy)

    representative_kv_len = cached_kv_list[middle_kv_idx]
    return time_total_list, model_stats, representative_kv_len

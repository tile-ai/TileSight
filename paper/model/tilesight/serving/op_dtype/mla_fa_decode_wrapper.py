import logging
from functools import lru_cache
import math
import numpy as np
from tilesight.arch.arch_base import Arch
from tilesight.serving.noc.noc_topo import Hierarchy
from tilesight.serving.utils.granularity import Modeling_Granularity
from tilesight.serving.utils.op_bytes import OpBytes
from tilesight.serving.cost.op_perf_stats import OpPerfStats
from tilesight.serving.parallelism.parallel import ParallelScheme
from tilesight.serving.utils.op_bytes import Tensor_Loc
from tilesight.serving.op_dtype.element_wrapper import element_wrapper
from tilesight.serving.utils.find_max_power_of_two import find_max_power_of_two
from tilesight.serving.op_dtype.fa_tiling import fit_default_fa_tiling
from tilesight.serving.op_dtype.fa_tiling import get_fa_smem_footprint_bytes
from tilesight.fusion_support.get_hete_metrics import get_hete_metrics
from tilesight.fusion_support.hete_post_process_single_op import hete_post_process_cuda_core_op
from tilesight.fusion_support.hete_post_process_single_op import hete_post_process_sfu_core_op
from tilesight.fusion_support.hete_post_process_single_op import hete_post_process_tensor_core_op
from tilesight.fusion_support.hete_reg_fusion import hete_reg_fusion
from tilesight.fusion_support.hete_smem_fusion import hete_smem_fusion
from tilesight.serving.op_dtype.fa_tiling import validate_fa_tiling

log = logging.getLogger(__name__) 


def get_default_fa_tiling(
    shard_bs, shard_num_kv_head, shard_grouped_seq_q, shard_cached_kv,
    head_dim, single_chip=None, input_bytes=None, qk_rope_head_dim=0,
):
    
    # # block_k = head_dim

    tb_m = find_max_power_of_two(max_const=128, N=shard_grouped_seq_q)
    tb_k = find_max_power_of_two(max_const=32, N=head_dim)
    tb_n = find_max_power_of_two(max_const=128, N=shard_cached_kv)

    if single_chip is not None and input_bytes is not None:
        return fit_default_fa_tiling(
            tb_m, tb_n, tb_k, head_dim=head_dim, input_bytes=input_bytes,
            single_chip=single_chip, qk_rope_head_dim=qk_rope_head_dim,
        )
    return tb_m, tb_n, tb_k, math.ceil(tb_m/2), math.ceil(tb_n/2), tb_k, 2


def get_autontune_fa_tiling(
    shard_bs, shard_num_kv_head, shard_grouped_seq_q, shard_cached_kv,
    head_dim, single_chip, input_bytes, qk_rope_head_dim=0,
):
    
    full_configs = get_tiling_configs_medium()


    max_block_m = find_max_power_of_two(max_const=128, N=shard_grouped_seq_q)
    max_block_k = find_max_power_of_two(max_const=32, N=head_dim)
    max_tb_n = find_max_power_of_two(max_const=128, N=shard_cached_kv)


    filtered_configs = []
    seen = set()

    for config in full_configs:
        tb_m, tb_n, _, wp_m, wp_n, _, stages = config
        candidate = (tb_m, tb_n, max_block_k, wp_m, wp_n, max_block_k, stages)
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            validate_fa_tiling(
                candidate, max_tb_m=max_block_m, max_tb_n=max_tb_n,
                max_tb_k=max_block_k, head_dim=head_dim,
                input_bytes=input_bytes, single_chip=single_chip,
                qk_rope_head_dim=qk_rope_head_dim,
            )
        except ValueError:
            continue
        filtered_configs.append(candidate)

    return filtered_configs


@lru_cache(maxsize=1)
def get_tiling_configs_medium():
    tb_m_values = [1, 16, 32, 64, 128]
    tb_n_values = [1, 16, 32, 64, 128]
    tb_k_values = [1, 32]
    stages_values = [1, 2, 3]

    configs = []
    for tb_m in tb_m_values:
        for tb_n in tb_n_values:
            for tb_k in tb_k_values:
                wp_m = tb_m // 2 if tb_m != 1 else 1
                wp_n = tb_n // 2 if tb_n != 1 else 1
                wp_k = tb_k
                for stages in stages_values:
                    configs.append((tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages))
    return configs


# def mla_fa_decode_wrapper(shard_bs, shard_num_head, shard_seq_q, shard_cached_kv, head_dim, atten_parallel:ParallelScheme, atten_bytes:OpBytes,granularity:Modeling_Granularity, single_chip:Arch):
def mla_fa_decode_wrapper(bs:int, seq:int, cached_kv:int, hidden:int, num_head:int, num_kv_head:int, head_dim:int, qk_rope_head_dim:int, parallel:ParallelScheme, atten_parallel:ParallelScheme, 
    atten_bytes:OpBytes, granularity:Modeling_Granularity, single_chip:Arch, noc_hierarchy:Hierarchy, stats: "OpPerfStats | None" = None):

    assert seq == 1, "seq must be 1 for fa decode, as now we don't support mtp for fa decode"

    if seq == 1:
        assert atten_parallel.sp == 1

    mode=granularity.get_mode()
    tune_flag=granularity.get_auto_tune()

    group_size = math.ceil (num_head/num_kv_head)
    wq_hidden = wq_hidden = num_head * head_dim

    in_bytes, weight_bytes, out_bytes = atten_bytes.get_dtype_bytes()

    shard_bs = math.ceil(bs / parallel.dp)
    shard_seq = math.ceil(seq / parallel.sp)
    shard_hidden=math.ceil(wq_hidden / parallel.tp)
    shard_kv_hidden = math.ceil(wq_hidden/ (parallel.tp) / group_size)
    shard_num_head = math.ceil(num_head / parallel.tp)
    shard_num_kv_head = math.ceil(num_kv_head / parallel.tp)

    shard_seq_q = math.ceil(seq / atten_parallel.sp)
    shard_cached_kv = math.ceil(cached_kv / atten_parallel.cp)

    shard_grouped_seq_q = shard_seq_q * math.ceil(shard_num_head / shard_num_kv_head)
    shard_group_size = math.ceil(shard_num_head / shard_num_kv_head)


    # for a single chip, it's computation is:

    # q [shard_bs, shard_num_head, shard_seq_q, head_dim]
    # k' [shard_bs, shard_num_head, head_dim, shard_cached_kv]
    # v [shard_bs, shard_num_head, shard_cached_kv, head_dim]
    # s = q @ k -> [shard_bs, shard_num_head, shard_seq_q, shard_cached_kv]
    # s = softmax(s), local softmax
    # s_max(s,last_dim) -> [shard_bs, shard_num_head, shard_seq_q, 1]
    # s_exp = exp(s - s_max) -> [shard_bs, shard_num_head, shard_seq_q, shard_cached_kv]
    # s_exp_sum(last_dim) -> [shard_bs, shard_num_head, shard_seq_q, 1]
    # scaled_s = s_exp / s_exp_sum -> [shard_bs, shard_num_head, shard_seq_q, shard_cached_kv]
    # s *= scaled_s -> [shard_bs, shard_num_head, shard_seq_q, shard_cached_kv]
    # p = s @ v -> [shard_bs, shard_num_head, shard_seq_q, shard_cached_kv] @ [shard_bs, shard_num_head, shard_cached_kv, head_dim] -> [shard_bs, shard_num_head, shard_seq_q, head_dim]

    # to summarize, the parameters are: 
    # shard_bs, shard_num_head, shard_seq_q, shard_cached_kv, head_dim 
    # atten_parallel.cp

    # then a cp-level reduce-scatter


    # get tiling
    

    # stage1: 
    # load the first q, k

    # 

    if mode == "coarse":
        if tune_flag==False:
            tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages = get_default_fa_tiling(
                shard_bs, shard_num_kv_head, shard_grouped_seq_q,
                shard_cached_kv, head_dim, single_chip, in_bytes,
                qk_rope_head_dim,
            )
            tiling_config =(tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages)
            grids, time = model_fa_decode_coarse_four_stage_pessimistic(bs, seq, cached_kv, hidden, num_head, num_kv_head, head_dim, qk_rope_head_dim, parallel, atten_parallel, atten_bytes, granularity, single_chip, noc_hierarchy, tiling_config, stats=stats)
            log.info("model_fa_decode_coarse_four_stage_pessimistic: tiling_config (tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages): %s, grids: %s, time: %s", tiling_config, grids, time)
            return grids, time

        else:
            filtered_configs = get_autontune_fa_tiling(
                shard_bs, shard_num_kv_head, shard_grouped_seq_q,
                shard_cached_kv, head_dim, single_chip, in_bytes,
                qk_rope_head_dim,
            )
            if not filtered_configs:
                raise ValueError(
                    "No legal MLA decode tile fits the shard and SMEM capacity"
                )
            min_time = float('inf')
            best_grids = None
            best_config = None
            for config in filtered_configs:
                tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages = config
                tiling_config =(tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages)
                try:
                    grids, time = model_fa_decode_coarse_four_stage_pessimistic(bs, seq, cached_kv, hidden, num_head, num_kv_head, head_dim, qk_rope_head_dim, parallel, atten_parallel, atten_bytes, granularity, single_chip, noc_hierarchy, tiling_config)
                except ValueError as exc:
                    log.debug("Reject MLA decode tile %s: %s", tiling_config, exc)
                    continue
                if time < min_time:
                    min_time = time
                    best_grids = grids
                    best_config = tiling_config
            if best_config is None:
                raise ValueError("All MLA decode tiles failed resource validation")
            if stats is not None:
                model_fa_decode_coarse_four_stage_pessimistic(bs, seq, cached_kv, hidden, num_head, num_kv_head, head_dim, qk_rope_head_dim, parallel, atten_parallel, atten_bytes, granularity, single_chip, noc_hierarchy, best_config, stats=stats)
            return best_grids, min_time


def model_fa_decode_coarse_four_stage_pessimistic(bs:int, seq:int, cached_kv:int, hidden:int, num_head:int, num_kv_head:int, head_dim:int, qk_rope_head_dim:int, parallel:ParallelScheme, atten_parallel:ParallelScheme,
    atten_bytes:OpBytes, granularity:Modeling_Granularity, single_chip:Arch, noc_hierarchy:Hierarchy, tiling_config:tuple, stats: "OpPerfStats | None" = None):
    tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages = tiling_config

    
    assert hasattr(single_chip, 'support_wgmma'), "single_chip.support_wgmma does not exist"
    assert hasattr(single_chip, 'support_utcmma'), "single_chip.support_utcmma does not exist"
    if single_chip.support_wgmma or single_chip.support_utcmma:
        wp_m=tb_m
        wp_n=tb_n
    else:
        pass
    accum_bytes=4

    # q [shard_bs, shard_num_head, shard_seq_q, head_dim]
    # k' [shard_bs, shard_num_head, head_dim, shard_cached_kv]
    # v [shard_bs, shard_num_head, shard_cached_kv, head_dim]
    # s = q @ k -> [shard_bs, shard_num_head, shard_seq_q, shard_cached_kv]
    # s = softmax(s), local softmax
    # s_max(s,last_dim) -> [shard_bs, shard_num_head, shard_seq_q, 1]
    # s_exp = exp(s - s_max) -> [shard_bs, shard_num_head, shard_seq_q, shard_cached_kv]
    # s_exp_sum(last_dim) -> [shard_bs, shard_num_head, shard_seq_q, 1]
    # scaled_s = s_exp / s_exp_sum -> [shard_bs, shard_num_head, shard_seq_q, shard_cached_kv]
    # s *= scaled_s -> [shard_bs, shard_num_head, shard_seq_q, shard_cached_kv]
    # p = s @ v -> [shard_bs, shard_num_head, shard_seq_q, shard_cached_kv] @ [shard_bs, shard_num_head, shard_cached_kv, head_dim] -> [shard_bs, shard_num_head, shard_seq_q, head_dim]

    # stage1
    # load the first q

    group_size = math.ceil (num_head/num_kv_head)
    wq_hidden = num_head * head_dim

    in_bytes, weight_bytes, out_bytes = atten_bytes.get_dtype_bytes()

    shard_bs = math.ceil(bs / parallel.dp)
    shard_seq = math.ceil(seq / parallel.sp)
    shard_hidden=math.ceil(wq_hidden / parallel.tp)
    shard_kv_hidden = math.ceil(wq_hidden/ (parallel.tp) / group_size)
    shard_num_head = math.ceil(num_head / parallel.tp)
    shard_num_kv_head = math.ceil(num_kv_head / parallel.tp)

    shard_seq_q = math.ceil(seq / atten_parallel.sp)
    shard_cached_kv = math.ceil(cached_kv / atten_parallel.cp)

    shard_grouped_seq_q = shard_seq_q * math.ceil(shard_num_head / shard_num_kv_head)
    shard_group_size = math.ceil(shard_num_head / shard_num_kv_head)

    grids=[shard_bs, shard_num_kv_head, math.ceil(shard_grouped_seq_q/tb_m)]
    waves=np.prod(grids)/single_chip.sm_count

    split_grids = None
    if waves / math.ceil(waves) < 0.85:
        # we follow what codes do, to do a split
        split_grids = grids + [4]

    KV_l2_hit_rate=1-(tb_m/shard_grouped_seq_q)

    log.info(
        "MLA FA tile peak SMEM footprint: %s B",
        get_fa_smem_footprint_bytes(
            tb_m, tb_n, stages, head_dim, in_bytes, qk_rope_head_dim
        ),
    )

    log.info("Flash Attention decode each device processing: shard_bs: %s, shard_num_kv_head: %s, shard_seq_q: %s, shard_grouped_seq_q: %s, shard_cached_kv: %s, head_dim: %s", shard_bs, shard_num_kv_head, shard_seq_q, shard_grouped_seq_q, shard_cached_kv, head_dim)

    def stage1():
        # load q

        load_q_bytes=OpBytes(
        input1=Tensor_Loc(atten_bytes.input1.dtype, 'ddr',[shard_bs, shard_num_kv_head, shard_grouped_seq_q, head_dim + qk_rope_head_dim]),
        input2=None,
        output=Tensor_Loc(atten_bytes.output.dtype, 'smem',[shard_bs, shard_num_kv_head, shard_grouped_seq_q, head_dim + qk_rope_head_dim]),
        )

        smem_fusion_list=[]

        stage1_tb_tile = (tb_m, head_dim + qk_rope_head_dim)
    
        hete_post_data_load_q, tb_load_q=element_wrapper(element_op_bytes=load_q_bytes, granularity=granularity, single_chip=single_chip, batch=1, type="cuda_core", tb_tiling_config=stage1_tb_tile)

        smem_fusion_list.append(hete_reg_fusion([hete_post_data_load_q], single_chip))
        

        smem_fusion_post_data=hete_smem_fusion(smem_fusion_list, grids, single_chip)
        log.info("grids: %s, waves: %s", grids, np.prod(grids)/single_chip.sm_count)
        log.info("hete modeling single chip metrics: %s", get_hete_metrics(smem_fusion_post_data))

        time_1 = smem_fusion_post_data[0]
        log.info("flash attention v3 coarse pessimistic stage1: %s", time_1)
        if stats is not None:
            stats.append_hete(smem_fusion_post_data)
        return time_1

    def stage2():

        # load k, gemm1

        smem_fusion_list=[]
        
        

        ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io = 0,0,0,0,0,0,0,0,0
            # load k and compute gemm_tile
        l2_read_io+=np.prod(grids)*(head_dim+qk_rope_head_dim)*shard_cached_kv*in_bytes
        log.info("l2_read_io in stage2 mla fa decode: %s, grids: %s, head_dim: %s ,qk_rope_head_dim: %s, shard_cached_kv: %s, in_bytes: %s", 
        l2_read_io, grids, head_dim, qk_rope_head_dim, shard_cached_kv, in_bytes)


        l2_store_io=0

        ddr_read_io+=l2_read_io*(1-KV_l2_hit_rate) 

        compute_flops+=np.prod(grids)*tb_m*(head_dim+qk_rope_head_dim)*shard_cached_kv*2

        reg_footprint+=tb_m*tb_n/128*accum_bytes/4

        if single_chip.support_wgmma:
            smem_l1_io+=np.prod(grids)*(tb_m*(head_dim+qk_rope_head_dim)*shard_cached_kv/tb_n + (head_dim+qk_rope_head_dim)*shard_cached_kv*(1+tb_m/wp_m))*in_bytes
        else:
            # q is in the shared memory, always
            # k is loaded continuouslys
            smem_l1_io+=np.prod(grids)*(tb_m*(head_dim+qk_rope_head_dim)*shard_cached_kv/tb_n + (head_dim+qk_rope_head_dim)*shard_cached_kv*(1+tb_m/wp_m))*in_bytes


        ddr_io=ddr_read_io
        l2_hit_rate=KV_l2_hit_rate
        l2_io=l2_read_io+l2_store_io

        smem_footprint += get_fa_smem_footprint_bytes(
            tb_m, tb_n, stages, head_dim, in_bytes, qk_rope_head_dim
        )

        ret = ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io
        # compute_flops*batch, ddr_read_io*batch, l2_read_io*batch

        hete_post_data=hete_post_process_tensor_core_op(ret, single_chip, in_bytes)
        smem_fusion_list.append(hete_reg_fusion([hete_post_data], single_chip))
        
        if split_grids is not None:
            smem_fusion_post_data=hete_smem_fusion(smem_fusion_list, split_grids, single_chip)
        else:
            smem_fusion_post_data=hete_smem_fusion(smem_fusion_list, grids, single_chip)

        log.info("grids: %s, waves: %s", grids, np.prod(grids)/single_chip.sm_count)
        log.info("hete modeling single chip metrics: %s", get_hete_metrics(smem_fusion_post_data))

        time_2 = smem_fusion_post_data[0]
        log.info("flash attention v3 coarse pessimistic stage2: %s", time_2)
        if stats is not None:
            stats.append_hete(smem_fusion_post_data)
        return time_2

    def stage3():
        # softmax, s@v=p, rescale ....
        smem_fusion_list=[]
        reg_array=[]

        # smem fused stage 1
        reg_array=[]
        # max m
        ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io = 0,0,0,0,0,0,0,0,0

        reg_footprint+=math.ceil(tb_m/128)
        compute_flops+=np.prod(grids)*tb_m*shard_cached_kv*math.ceil(128/tb_m)*2

        # fmnmx m+ following(m-mprev)
        reg_footprint+=math.ceil(tb_m/128)
        compute_flops+=np.prod(grids)*tb_m*(shard_cached_kv/tb_n)*math.ceil(128/tb_m)*2*2

        ret = ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io
        post_data=hete_post_process_cuda_core_op(ret, single_chip, accum_bytes)
        reg_array.append(post_data)   
    
        ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io = 0,0,0,0,0,0,0,0,0

        reg_footprint+=math.ceil(tb_m/128)
        compute_flops+=np.prod(grids)*tb_m*(shard_cached_kv/tb_n)*2

        ret=ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io
        post_data=hete_post_process_sfu_core_op(ret, single_chip)
        reg_array.append(post_data)

        # o *scale
        ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io=0,0,0,0,0,0,0,0,0
        compute_flops+=np.prod(grids)*tb_m*(shard_cached_kv/tb_n)*head_dim*2

        ret=ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io
        post_data=hete_post_process_cuda_core_op(ret, single_chip, accum_bytes)
        reg_array.append(post_data)        
        
        ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io=0,0,0,0,0,0,0,0,0
        compute_flops+=np.prod(grids)*tb_m*(shard_cached_kv)*2

        ret=ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io
        post_data=hete_post_process_cuda_core_op(ret, single_chip, accum_bytes)
        reg_array.append(post_data)

        ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io=0,0,0,0,0,0,0,0,0
        compute_flops+=np.prod(grids)*tb_m*(shard_cached_kv) * 2
    
        ret=ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io
        post_data=hete_post_process_sfu_core_op(ret, single_chip)
        reg_array.append(post_data)        

        # s->s_cast fp16
        ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io=0,0,0,0,0,0,0,0,0
        compute_flops+=np.prod(grids)*tb_m*(shard_cached_kv)*2

        ret=ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io
        post_data=hete_post_process_cuda_core_op(ret, single_chip, in_bytes)
        reg_array.append(post_data)

        post_data=hete_reg_fusion(reg_array, single_chip)
        smem_fusion_list.append(post_data)   

        # smem fused stage 2, gemm p=s@v
        reg_array=[]

        ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io=0,0,0,0,0,0,0,0,0
        # actually v cache is the same as k cache, so we can use the same l2_read_io


        l2_store_io=0

        ddr_read_io+=l2_read_io*(1-KV_l2_hit_rate)
        compute_flops+=np.prod(grids)*tb_m*head_dim*shard_cached_kv*2
        reg_footprint+=(tb_m*tb_n)*accum_bytes/4/128
        ddr_io=ddr_read_io
        l2_io=l2_read_io
        smem_l1_io+=np.prod(grids)*(shard_cached_kv*head_dim*(tb_m/wp_m+1))*in_bytes
        smem_footprint += get_fa_smem_footprint_bytes(
            tb_m, tb_n, stages, head_dim, in_bytes, qk_rope_head_dim
        )
        ret=ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io
        post_data=hete_post_process_tensor_core_op(ret, single_chip, in_bytes)
        reg_array.append(post_data)
        
        post_data=hete_reg_fusion(reg_array, single_chip)
        smem_fusion_list.append(post_data)

        # smem fused stage 3, rescale, reduce sum
        reg_array=[]

        ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io = 0,0,0,0,0,0,0,0,0
        reg_footprint+=math.ceil(tb_m/128)
        compute_flops+=np.prod(grids)*tb_m*shard_cached_kv*math.ceil(128/tb_m)*2
        ret=ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io
        post_data=hete_post_process_cuda_core_op(ret, single_chip, accum_bytes)
        reg_array.append(post_data)

        ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io=0,0,0,0,0,0,0,0,0
        reg_footprint+=math.ceil(tb_m/128)
        compute_flops+=np.prod(grids)*tb_m*(shard_cached_kv/tb_n)*math.ceil(128/tb_m)*2

        ret=ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io
        post_data=hete_post_process_cuda_core_op(ret, single_chip, accum_bytes)
        reg_array.append(post_data)

        # l_sum-> 1/l_sum
        ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io=0,0,0,0,0,0,0,0,0
        compute_flops+=np.prod(grids)*tb_m*(shard_cached_kv/tb_n)*math.ceil(128/tb_m)*2
        ret=ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io
        post_data=hete_post_process_sfu_core_op(ret, single_chip)
        reg_array.append(post_data)
        

        post_data=hete_reg_fusion(reg_array, single_chip)
        smem_fusion_list.append(post_data)

        


        # processiong smem fusion list
        if split_grids is not None:
            log.info("split grids: %s", split_grids)
            smem_fusion_post_data=hete_smem_fusion(smem_fusion_list, split_grids, single_chip)
        else:   
            smem_fusion_post_data=hete_smem_fusion(smem_fusion_list, grids, single_chip)
        log.info("grids: %s, waves: %s", grids, np.prod(grids)/single_chip.sm_count)
        log.info("hete modeling single chip metrics: %s", get_hete_metrics(smem_fusion_post_data))

        time_3 = smem_fusion_post_data[0]
        log.info("flash attention v3 coarse pessimistic stage3: %s", time_3)
        if stats is not None:
            stats.append_hete(smem_fusion_post_data)
        return time_3

    def stage4():
        # store p
        smem_fusion_list=[]

        # smem fused stage 4, rescale, store p
        # store o to global memory

        ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io=0,0,0,0,0,0,0,0,0
        compute_flops+=np.prod(grids)*tb_m*head_dim*2
        smem_l1_io+=np.prod(grids)*tb_m*head_dim*in_bytes*2
        l2_store_io=np.prod(grids)*tb_m*head_dim*in_bytes


        ddr_io+=l2_store_io


        ret=ddr_io, l2_hit_rate, l2_io, smem_footprint, smem_l1_io, reg_footprint, compute_flops, ddr_read_io, l2_read_io
        post_data=hete_post_process_cuda_core_op(ret, single_chip, in_bytes)

        smem_fusion_list.append(hete_reg_fusion([post_data], single_chip))

        if split_grids is not None:
            # each holding a split of the final p.
            # the shape is 
            smem_fusion_post_data=hete_smem_fusion(smem_fusion_list, split_grids, single_chip)
        else:
            smem_fusion_post_data=hete_smem_fusion(smem_fusion_list, grids, single_chip)

        log.info("grids: %s, waves: %s", grids, np.prod(grids)/single_chip.sm_count)
        log.info("hete modeling single chip metrics: %s", get_hete_metrics(smem_fusion_post_data))

        time_4 = smem_fusion_post_data[0]
        log.info("flash attention v3 coarse pessimistic stage4: %s", time_4)
        if stats is not None:
            stats.append_hete(smem_fusion_post_data)
        return time_4

    time_1 = stage1()
    time_2 = stage2()
    time_3 = stage3()
    time_4 = stage4()

    return grids, time_1 + time_2 + time_3 + time_4

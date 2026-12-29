import logging
from tilesight.fused_op_pipeline_wave.resource_types import PipelineDetail

log = logging.getLogger(__name__)


def resources_to_times(ddr_io, l2_io, smem_io, compute_flops, arch, data_bytes=2,
                       l1_5_io=0):
    ddr_time = ddr_io / arch.ddr_bandwidth if arch.ddr_bandwidth > 0 else 0.0
    l2_time = l2_io / arch.l2_bandwidth if arch.l2_bandwidth > 0 else 0.0
    smem_time = smem_io / arch.smem_bandwidth if arch.smem_bandwidth > 0 else 0.0

    l1_5_bw = getattr(arch, 'l1_5_bandwidth', 0)
    l1_5_time = l1_5_io / l1_5_bw if l1_5_bw > 0 else 0.0

    if data_bytes == 2:
        flops_capacity = arch.fp16_tensor_flops
    elif data_bytes == 1:
        if hasattr(arch, 'fp8_tensor_flops'):
            flops_capacity = arch.fp8_tensor_flops
        elif hasattr(arch, 'int8_tensor_flops'):
            flops_capacity = arch.int8_tensor_flops
        else:
            flops_capacity = arch.fp16_tensor_flops
    elif data_bytes == 4:
        flops_capacity = getattr(arch, 'fp32_tensor_flops', arch.fp32_cuda_core_flops)
    else:
        flops_capacity = arch.fp16_tensor_flops

    compute_time = compute_flops / flops_capacity if flops_capacity > 0 else 0.0

    return ddr_time, l2_time, l1_5_time, smem_time, compute_time


def _per_sm_iter_times(per_iter, arch, data_bytes, sm_count, active_sms=None):
    if active_sms is None:
        active_sms = sm_count

    ddr_t, l2_t, l1_5_t, smem_t, comp_t = resources_to_times(
        per_iter.ddr_io, per_iter.l2_io, per_iter.smem_io, per_iter.compute_flops,
        arch, data_bytes, l1_5_io=per_iter.l1_5_io
    )

    ddr_t *= active_sms
    l2_t *= active_sms

    l1_5_t *= sm_count

    smem_t *= sm_count
    comp_t *= sm_count

    l1_5_max_util = getattr(arch, 'l1_5_max_util', arch.l1_max_util)
    mem_time = max(ddr_t / arch.ddr_max_util,
                   l2_t / arch.l2_max_util,
                   l1_5_t / l1_5_max_util,
                   smem_t / arch.l1_max_util)
    comp_time = comp_t / arch.compute_max_util

    return mem_time, comp_time


def _per_sm_store_time(pe, arch, data_bytes, sm_count, active_sms=None):
    if active_sms is None:
        active_sms = sm_count

    store_ddr_t, store_l2_t, store_l1_5_t, store_smem_t, _ = resources_to_times(
        pe.store_ddr_io, pe.store_l2_io, pe.store_smem_io, 0,
        arch, data_bytes, l1_5_io=pe.store_l1_5_io
    )
    store_ddr_t *= active_sms
    store_l2_t *= active_sms
    store_l1_5_t *= sm_count
    store_smem_t *= sm_count

    l1_5_max_util = getattr(arch, 'l1_5_max_util', arch.l1_max_util)
    store_time = max(store_ddr_t / arch.ddr_max_util,
                     store_l2_t / arch.l2_max_util,
                     store_l1_5_t / l1_5_max_util,
                     store_smem_t / arch.l1_max_util)
    return store_time


def compute_pipeline_tile_latency(tile_res, arch, data_bytes=2,
                                  sm_count=None, active_sms=None):
    if sm_count is None:
        sm_count = arch.sm_count
    if active_sms is None:
        active_sms = sm_count

    per_iter = tile_res.per_iter
    pe = tile_res.prologue_epilogue
    stage_num = tile_res.stage_num
    num_iters = tile_res.num_iterations

    mem_time_per_iter, comp_time_per_iter = _per_sm_iter_times(
        per_iter, arch, data_bytes, sm_count, active_sms)
    store_time = _per_sm_store_time(pe, arch, data_bytes, sm_count, active_sms)

    if stage_num <= 1:
        per_iter_time = mem_time_per_iter + comp_time_per_iter
        per_tile_latency = num_iters * per_iter_time + store_time

        detail = PipelineDetail(
            prologue_time=0.0,
            steady_time_per_iter=per_iter_time,
            epilogue_time=store_time,
            mem_time_per_iter=mem_time_per_iter,
            compute_time_per_iter=comp_time_per_iter,
        )
    else:
        pipeline_depth = stage_num - 1

        prologue_time = pipeline_depth * mem_time_per_iter
        steady_iters = max(num_iters - pipeline_depth, 0)
        steady_time_per_iter = max(mem_time_per_iter, comp_time_per_iter)
        steady_time = steady_iters * steady_time_per_iter
        epilogue_time = pipeline_depth * comp_time_per_iter + store_time

        per_tile_latency = prologue_time + steady_time + epilogue_time

        detail = PipelineDetail(
            prologue_time=prologue_time,
            steady_time_per_iter=steady_time_per_iter,
            epilogue_time=epilogue_time,
            mem_time_per_iter=mem_time_per_iter,
            compute_time_per_iter=comp_time_per_iter,
        )

    log.info("tile latency: stage=%d, iters=%d, active_sms=%d, mem_t=%.3e, "
             "comp_t=%.3e, store_t=%.3e => tile_lat=%.3e",
             stage_num, num_iters, active_sms, mem_time_per_iter,
             comp_time_per_iter, store_time, per_tile_latency)

    return per_tile_latency, detail


def compute_pipeline_tile_latency_with_occupancy(tile_res, tiles_per_sm, arch,
                                                 data_bytes=2, sm_count=None,
                                                 active_sms=None):
    if sm_count is None:
        sm_count = arch.sm_count
    if active_sms is None:
        active_sms = sm_count

    if tiles_per_sm <= 1:
        per_tile_lat, detail = compute_pipeline_tile_latency(
            tile_res, arch, data_bytes, sm_count=sm_count, active_sms=active_sms)
        return per_tile_lat, detail

    per_iter = tile_res.per_iter
    pe = tile_res.prologue_epilogue
    stage_num = tile_res.stage_num
    num_iters = tile_res.num_iterations

    mem_time_per_iter, comp_time_per_iter = _per_sm_iter_times(
        per_iter, arch, data_bytes, sm_count, active_sms)
    store_time = _per_sm_store_time(pe, arch, data_bytes, sm_count, active_sms)

    effective_stage = stage_num * tiles_per_sm
    effective_pipeline_depth = effective_stage - 1
    total_iters = num_iters * tiles_per_sm

    prologue_time = min(effective_pipeline_depth, total_iters) * mem_time_per_iter
    steady_iters = max(total_iters - effective_pipeline_depth, 0)
    steady_time_per_iter = max(mem_time_per_iter, comp_time_per_iter)
    steady_time = steady_iters * steady_time_per_iter
    drain_iters = min(effective_pipeline_depth, total_iters)
    epilogue_time = drain_iters * comp_time_per_iter + tiles_per_sm * store_time

    sm_latency = prologue_time + steady_time + epilogue_time

    detail = PipelineDetail(
        prologue_time=prologue_time,
        steady_time_per_iter=steady_time_per_iter,
        epilogue_time=epilogue_time,
        mem_time_per_iter=mem_time_per_iter,
        compute_time_per_iter=comp_time_per_iter,
    )

    log.info("SM latency: tiles_per_sm=%d, active_sms=%d, eff_stage=%d, "
             "total_iters=%d => sm_lat=%.3e",
             tiles_per_sm, active_sms, effective_stage, total_iters, sm_latency)

    return sm_latency, detail

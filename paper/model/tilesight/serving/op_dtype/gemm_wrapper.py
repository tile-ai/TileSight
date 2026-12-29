import logging
from functools import lru_cache
import math
import numpy as np
from tilesight.arch.arch_base import Arch
from tilesight.serving.utils.granularity import Modeling_Granularity
from tilesight.serving.utils.op_bytes import OpBytes
from tilesight.fused_op_dtype_wave.matmul_fused_op_new_api_wave import calculate_matmul_resource_utilization_new
from tilesight.serving.utils.find_max_power_of_two import find_max_power_of_two
from tilesight.fusion_support.get_hete_metrics import get_hete_metrics
from tilesight.fusion_support.hete_post_process_single_op import hete_post_process_tensor_core_op
from tilesight.fusion_support.hete_reg_fusion import hete_reg_fusion
from tilesight.fusion_support.hete_smem_fusion import hete_smem_fusion
from tilesight.serving.utils.shrink_tiling_by_waves import shrink_tiling_by_waves

log = logging.getLogger(__name__) 


@lru_cache(maxsize=1)
def get_tiling_configs_medium():
    tb_m_values = [1, 16, 32, 64, 128, 256]
    tb_n_values = [1, 16, 32, 64, 128, 256]
    tb_k_values = [32]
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


def find_best_l2_swizzle_row_panel(M:int, N:int, tb_m:int, tb_n:int, gemm_bytes:OpBytes, single_chip:Arch):
    grid_m=math.ceil(M/tb_m)
    grid_n=math.ceil(N/tb_n)
    input_bytes, weight_bytes, output_bytes=gemm_bytes.get_dtype_bytes()

    input_tile_bytes=input_bytes*tb_m
    weight_tile_bytes=weight_bytes*tb_n
    # best swizzle pattern means making the whole wave's tile got more overlap, which means square-like pattern

    # m_wave * n_wave = sm_count
    # m_wave * input_tile_bytes ~= n_wave * weight_tile_bytes
    # to solve this, m_wave = sm_count/n_wave
    # -> sm_count/n_wave * input_tile_bytes ~= n_wave * weight_tile_bytes
    # -> n_wave ~= sqrt(sm_count * input_tile_bytes / weight_tile_bytes)

    # row_panel means n_wave
    best_row_panel=math.sqrt(single_chip.sm_count * input_tile_bytes / weight_tile_bytes)
    best_row_panel=max(1, int(round(best_row_panel)))

    row_panel = min(best_row_panel, grid_n)

    return row_panel


def get_gemm_smem_footprint_bytes(
    tiling_config: tuple,
    gemm_bytes: OpBytes,
    single_chip: Arch,
) -> float:
    """Return the per-thread-block SMEM footprint used by TileSight.

    Keep this formula in sync with
    ``tilesight.fused_op_dtype_wave.matmul_fused_op_new_api_wave``.  In
    particular, DDR inputs need ``stages`` pipeline buffers, an already-SMEM
    fused input remains live once, and an SMEM output is one resident boundary
    buffer (not one copy per K stage).  The old formulas either omitted these
    resident buffers or multiplied the output by ``stages``.
    """
    tb_m, tb_n, tb_k, _, _, _, stages, _ = tiling_config
    # TileSight's B200 CTA-pair path shares the B tile across two CTAs.
    in2_tb_n = tb_n / 2 if (
        single_chip.core == "B200"
        and getattr(single_chip, "support_utcmma", False)
    ) else tb_n

    def input_copies(tensor_loc) -> int:
        if tensor_loc.loc == "ddr":
            return stages
        if tensor_loc.loc == "smem":
            return 1
        return 0

    input1_bytes = (
        tb_m * tb_k * gemm_bytes.input1.num_bytes
        * input_copies(gemm_bytes.input1)
    )
    input2_bytes = (
        in2_tb_n * tb_k * gemm_bytes.input2.num_bytes
        * input_copies(gemm_bytes.input2)
    )
    output_bytes = (
        tb_m * tb_n * gemm_bytes.output.num_bytes
        if gemm_bytes.output.loc == "smem"
        else 0
    )
    return input1_bytes + input2_bytes + output_bytes


def _get_available_smem_capacity(single_chip: Arch) -> float:
    """Use the stricter per-SM/per-block limit when both are available."""
    return min(
        single_chip.configurable_smem_capacity,
        getattr(single_chip, "max_smem_per_block_bytes", float("inf")),
    )


def get_gemm_registers_per_thread(
    tiling_config: tuple,
    gemm_bytes: OpBytes,
    single_chip: Arch,
) -> float:
    """Mirror TileSight's GEMM register-footprint estimate.

    Despite older comments calling this a per-warp value, TileSight consumes it
    as 4-byte registers per thread in its occupancy calculation.
    """
    tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, _, _ = tiling_config
    if single_chip.core == "B200" and getattr(single_chip, "support_utcmma", False):
        return math.ceil(tb_m * tb_n * gemm_bytes.output.num_bytes / 4) / 256

    levels = gemm_bytes.to_mem_levels()
    in1_level = levels["in1"]
    in2_level = levels["in2"]
    out_level = levels["out1"]
    registers = (
        math.ceil(wp_m * wp_n / 32 / (4 / out_level[-1]))
        + math.ceil(wp_m * wp_k / 32 / (4 / in1_level[-1]))
        * in1_level[1]
        + math.ceil(wp_n * wp_k / 32 / (4 / in2_level[-1]))
        * in2_level[1]
    ) * in2_level[1]
    return math.ceil(registers * 1.1)


def validate_gemm_tiling(
    M: int,
    N: int,
    K: int,
    gemm_bytes: OpBytes,
    single_chip: Arch,
    tiling_config: tuple,
) -> None:
    """Reject malformed or physically impossible GEMM tile configurations."""
    if len(tiling_config) != 8:
        raise ValueError(
            "GEMM tiling_config must contain "
            "(tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages, row_panel)"
        )

    tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages, row_panel = tiling_config
    values = (tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages, row_panel)
    if any(value <= 0 for value in values):
        raise ValueError(f"GEMM tile values must be positive, got {tiling_config}")
    if any(int(value) != value for value in values):
        raise ValueError(f"GEMM tile values must be integers, got {tiling_config}")
    if tb_m > M or tb_n > N or tb_k > K:
        raise ValueError(
            f"GEMM TB tile {(tb_m, tb_n, tb_k)} exceeds op shape {(M, N, K)}"
        )
    if wp_m > tb_m or wp_n > tb_n or wp_k > tb_k:
        raise ValueError(
            f"GEMM warp tile {(wp_m, wp_n, wp_k)} exceeds "
            f"TB tile {(tb_m, tb_n, tb_k)}"
        )
    if tb_m % wp_m or tb_n % wp_n or tb_k % wp_k:
        raise ValueError(
            f"GEMM warp tile {(wp_m, wp_n, wp_k)} must divide "
            f"TB tile {(tb_m, tb_n, tb_k)} exactly"
        )
    active_warps = (tb_m / wp_m) * (tb_n / wp_n)
    required_warps = (
        8 if getattr(single_chip, "support_utcmma", False)
        else 4 if getattr(single_chip, "support_wgmma", False)
        else 1
    )
    if active_warps < required_warps or active_warps % required_warps != 0:
        raise ValueError(
            "tensor-core tile has an incomplete execution group: "
            f"tile={tiling_config}, active_warps={active_warps:g}, "
            f"required_multiple={required_warps}"
        )

    registers_per_thread = get_gemm_registers_per_thread(
        tiling_config, gemm_bytes, single_chip
    )
    register_limit = getattr(single_chip, "max_registers_per_thread", 255)
    if registers_per_thread > register_limit:
        log.debug(
            "GEMM tile exceeds the estimated per-thread register limit; "
            "keep it as an autotune candidate because this estimate is not a "
            "compiler allocation: tile=%s registers_per_thread=%g limit=%g",
            tiling_config, registers_per_thread, register_limit,
        )
    register_bytes_per_block = registers_per_thread * 4 * 32 * active_warps
    if register_bytes_per_block > single_chip.register_capacity_per_sm:
        log.debug(
            "GEMM tile exceeds the estimated per-SM register allocation; "
            "keep it as an autotune candidate: tile=%s block_register_bytes=%g "
            "capacity=%g",
            tiling_config, register_bytes_per_block,
            single_chip.register_capacity_per_sm,
        )
    if single_chip.core == "B200" and hasattr(single_chip, "tmem_capacity_per_sm"):
        # Keep this in sync with TileSight's tcgen05 accumulator allocation.
        tmem_footprint = math.ceil(tb_m * tb_n * gemm_bytes.output.num_bytes)
        if tmem_footprint > single_chip.tmem_capacity_per_sm:
            raise ValueError(
                "GEMM tile exceeds TMEM capacity: "
                f"tile={tiling_config}, footprint={tmem_footprint:g} B, "
                f"capacity={single_chip.tmem_capacity_per_sm:g} B"
            )

    smem_footprint = get_gemm_smem_footprint_bytes(
        tiling_config, gemm_bytes, single_chip
    )
    smem_capacity = _get_available_smem_capacity(single_chip)
    if smem_footprint > smem_capacity:
        raise ValueError(
            "GEMM tile exceeds available SMEM capacity: "
            f"tile={tiling_config}, footprint={smem_footprint:g} B, "
            f"capacity={smem_capacity:g} B"
        )


def get_gemm_grids(M: int, N: int, tiling_config: tuple, batch: int = 1) -> list:
    """Return integer grid extents, including edge/predicated thread blocks."""
    return [
        math.ceil(M / tiling_config[0]),
        math.ceil(N / tiling_config[1]),
        batch,
    ]


def _get_warp_tile(tb_m: int, tb_n: int, tb_k: int, single_chip: Arch) -> tuple:
    """Choose a legal warp/warpgroup subdivision for a TB tile."""
    required_warps = (
        8 if getattr(single_chip, "support_utcmma", False)
        else 4 if getattr(single_chip, "support_wgmma", False)
        else 1
    )
    if required_warps > 1:
        # TileSight's CTA2 model represents a 256-thread CTA pair (8 warps),
        # while WGMMA represents one 128-thread warpgroup (4 warps).  Choose an
        # exact spatial subdivision; a too-small tile is rejected by the
        # validator instead of pretending fewer execution lanes exist.
        factor_pairs = (
            ((2, 4), (4, 2), (1, 8), (8, 1))
            if required_warps == 8
            else ((2, 2), (1, 4), (4, 1))
        )
        for m_warps, n_warps in factor_pairs:
            if tb_m % m_warps == 0 and tb_n % n_warps == 0:
                return tb_m // m_warps, tb_n // n_warps, tb_k
        return tb_m, tb_n, tb_k
    return math.ceil(tb_m / 2), math.ceil(tb_n / 2), tb_k


def _largest_valid_stage_count(
    M: int,
    N: int,
    K: int,
    tb_m: int,
    tb_n: int,
    tb_k: int,
    wp_m: int,
    wp_n: int,
    wp_k: int,
    row_panel: int,
    gemm_bytes: OpBytes,
    single_chip: Arch,
    max_stages: int = 3,
) -> int:
    for stages in range(max_stages, 0, -1):
        config = (tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages, row_panel)
        try:
            validate_gemm_tiling(M, N, K, gemm_bytes, single_chip, config)
        except ValueError:
            continue
        return stages
    return 0


def get_default_tiling(M:int, N:int, K:int, gemm_bytes:OpBytes, single_chip:Arch):
    
    tb_m = find_max_power_of_two(256, M)
    tb_n = find_max_power_of_two(256, N)
    tb_k = find_max_power_of_two(32, K)

    # also need to make sure waves saturate the whole gpu
    grids = [math.ceil(M/tb_m), math.ceil(N/tb_n)]
    waves = np.prod(grids)/single_chip.sm_count
    
    
    tb_m, tb_n = shrink_tiling_by_waves(waves, [tb_m, tb_n])

    # Pick an integer pipeline depth using the exact footprint formula.  If a
    # one-stage tile still does not fit, shrink its largest spatial dimension
    # until it does instead of silently passing stage_num=0 to TileSight.
    while True:
        wp_m, wp_n, wp_k = _get_warp_tile(tb_m, tb_n, tb_k, single_chip)
        row_panel=find_best_l2_swizzle_row_panel(M, N, tb_m, tb_n, gemm_bytes, single_chip)
        stages = _largest_valid_stage_count(
            M, N, K,
            tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, row_panel,
            gemm_bytes, single_chip,
        )
        if stages:
            break
        if tb_m > 1 or tb_n > 1:
            if tb_m >= tb_n and tb_m > 1:
                tb_m //= 2
            elif tb_n > 1:
                tb_n //= 2
        elif tb_k > 1:
            tb_k //= 2
        else:
            raise ValueError(
                "No legal GEMM tile fits available SMEM capacity "
                f"{_get_available_smem_capacity(single_chip)} B"
            )

    return tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages, row_panel


def get_auto_tune_tiling(M:int, N:int, K:int, gemm_bytes:OpBytes, single_chip:Arch):


    max_tb_m, max_tb_n, max_tb_k, max_wp_m, max_wp_n, max_wp_k, max_stages, max_row_panel=get_default_tiling(M, N, K, gemm_bytes, single_chip)
    default_config = (
        max_tb_m, max_tb_n, max_tb_k,
        max_wp_m, max_wp_n, max_wp_k,
        max_stages, max_row_panel,
    )
    # extend?
    all_configs=get_tiling_configs_medium()
    # The baseline must be part of the search space.  Narrow MoE GEMMs often
    # use M=2/8, while the medium search template jumps from 1 to 16; without
    # the exact default tile, enabling auto-tuning could therefore be slower
    # than disabling it.  Keeping it first also makes ties retain the baseline.
    filtered_configs=[default_config]
    for config in all_configs:
        tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages=config
        # Medium search historically used K=32 only.  Preserve the search for
        # normal GEMMs while making K<32 shapes tunable as well.
        tb_k = min(tb_k, max_tb_k)
        wp_m, wp_n, wp_k = _get_warp_tile(tb_m, tb_n, tb_k, single_chip)

        if tb_m <= max_tb_m and tb_n <= max_tb_n and tb_k <= K:
            row_panel=find_best_l2_swizzle_row_panel(M, N, tb_m, tb_n, gemm_bytes, single_chip)
            candidate = (tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages, row_panel)
            try:
                validate_gemm_tiling(M, N, K, gemm_bytes, single_chip, candidate)
            except ValueError:
                continue
            if candidate not in filtered_configs:
                filtered_configs.append(candidate)
    
    return filtered_configs


def get_modeling_time(M:int,N:int,K:int,gemm_bytes:OpBytes,single_chip:Arch,tiling_config:tuple, batch=1):

    tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages, row_panel = tiling_config
    reg_array=[]
    smem_fusion_list=[]
    input_bytes, weight_bytes, output_bytes=gemm_bytes.get_dtype_bytes()
    matmul_levels=gemm_bytes.to_mem_levels()
    if single_chip.support_utcmma == True:
        mma_type="utcmma_cta2"
    elif single_chip.support_wgmma == True:
        mma_type="wgmma"
    else:
        mma_type="wmma"
    ret=calculate_matmul_resource_utilization_new([M,N,K],[tb_m,tb_n,tb_k],[wp_m,wp_n,wp_k],int(stages),single_chip,matmul_levels,row_panel=row_panel,batch=batch,mma_type=mma_type)


    # # posted=[bound_time, 0, ddr_util, l2_hit_rate, l2_util, smem_footprint, smem_l1_util, reg_footprint, compute_util]
    
            
    
    # # return smem_fusion_post_data,tiling_config
    hete_post_data=hete_post_process_tensor_core_op(ret, single_chip, weight_bytes)
    reg_array.append(hete_post_data)
    smem_fusion_list.append(hete_reg_fusion(reg_array, single_chip))
    grids=get_gemm_grids(M, N, tiling_config, batch)
    smem_fusion_post_data=hete_smem_fusion(smem_fusion_list, grids, single_chip)
    log.info("grids: %s, waves: %s", grids, np.prod(grids)/single_chip.sm_count)
    log.info("hete modeling metrics: %s, tiling_config: %s", get_hete_metrics(smem_fusion_post_data), tiling_config)

    return hete_post_data,smem_fusion_post_data,tiling_config


def gemm_wrapper(M:int, N:int, K:int, gemm_bytes:OpBytes, granularity:Modeling_Granularity, single_chip:Arch, batch=1, tiling_config=None):

    if M % 2 != 0:
        M = M + 1
    if N % 2 != 0:
        N = N + 1

    
    mode=granularity.get_mode()
    tune_flag=granularity.get_auto_tune()
    if mode == "coarse":

        if tiling_config is not None:
            tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages, row_panel = tiling_config
            hete_post_data,smem_fusion_post_data,tiling_config=get_modeling_time(M,N,K,gemm_bytes,single_chip,tiling_config,batch)
            return hete_post_data,smem_fusion_post_data,tiling_config

        elif tune_flag==False:
            tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages, row_panel = get_default_tiling(M, N, K, gemm_bytes, single_chip)
            
            tiling_config =(tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages, row_panel)

            hete_post_data,smem_fusion_post_data,tiling_config=get_modeling_time(M,N,K,gemm_bytes,single_chip,tiling_config,batch)
            
            # hete_post is not processed
            # smem_fusion_post is wave-processed
            # tiling config is for debugging
            return hete_post_data,smem_fusion_post_data,tiling_config
            

        else:
            filtered_configs = get_auto_tune_tiling(M, N, K, gemm_bytes, single_chip)
            min_time = float('inf')
            best_config = None
            best_hete_post_data = None
            best_smem_fusion_post_data = None
            for config in filtered_configs:
                try:
                    hete_post_data,smem_fusion_post_data,tiling_config=get_modeling_time(M,N,K,gemm_bytes,single_chip,config,batch)
                except ValueError as exc:
                    log.debug("Reject GEMM tile %s: %s", config, exc)
                    continue
                time=smem_fusion_post_data[0]
                if time < min_time:
                    min_time = time
                    best_config = config
                    best_hete_post_data = hete_post_data
                    best_smem_fusion_post_data = smem_fusion_post_data
            if best_config is None:
                raise ValueError("All GEMM tiles failed resource validation")
            
            return best_hete_post_data,best_smem_fusion_post_data,best_config

        
    elif mode == "fine":
        pass
    elif mode == "roof":
        pass

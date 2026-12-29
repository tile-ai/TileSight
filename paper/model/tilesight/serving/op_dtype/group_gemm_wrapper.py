import logging
import math
import numpy as np
from tilesight.arch.arch_base import Arch
from tilesight.serving.utils.granularity import Modeling_Granularity
from tilesight.serving.utils.op_bytes import OpBytes
from tilesight.serving.cost.op_perf_stats import OpPerfStats
from tilesight.serving.op_dtype.gemm_wrapper import gemm_wrapper
from tilesight.fusion_support.get_hete_metrics import get_hete_metrics
from tilesight.fusion_support.hete_reg_fusion import hete_reg_fusion
from tilesight.fusion_support.hete_smem_fusion import hete_smem_fusion

log = logging.getLogger(__name__) 


def group_gemm_wrapper(shape_list:list, gemm_bytes:OpBytes, granularity:Modeling_Granularity, single_chip:Arch, batch=1, stats:"OpPerfStats | None" = None):
    '''
    shape_list: list of tuples, each tuple includes: bs, M, N, K
    '''

    # each shape includes: bs, M, N, K
    
    mode=granularity.get_mode()
    tune_flag=granularity.get_auto_tune()
    if mode == "coarse":

        smem_fusion_list=[]
        
        grid=0

        for shape in shape_list:
            batch, M, N, K = shape
            log.info("M: %s, N: %s, K: %s, batch: %s", M, N, K, batch)
            reg_array=[]
            hete_post_data,smem_fusion_post_data, tiling_config = gemm_wrapper(M=M, N=N, K=K, gemm_bytes=gemm_bytes, granularity=granularity, single_chip=single_chip, batch=batch)

            reg_array.append(hete_post_data)
            smem_fusion_list.append(hete_reg_fusion(reg_array, single_chip))

            grid += (
                math.ceil(M / tiling_config[0])
                * math.ceil(N / tiling_config[1])
                * batch
            )
        
        # hack and consrtuct the number of threadblocks of the whole group gemm
        grids=[grid]
        smem_fusion_post_data=hete_smem_fusion(smem_fusion_list, grids, single_chip)
        log.info("grids: %s, waves: %s", grids, np.prod(grids)/single_chip.sm_count)
        log.info("hete modeling metrics: %s", get_hete_metrics(smem_fusion_post_data))

        if stats is not None:
            stats.append_hete(smem_fusion_post_data)
        return smem_fusion_list, smem_fusion_post_data, grids

            # each gemm_wrapper will return this:
            # hete_post_data,smem_fusion_post_data,best_config
        

        
    elif mode == "fine":
        pass
    elif mode == "roof":
        pass

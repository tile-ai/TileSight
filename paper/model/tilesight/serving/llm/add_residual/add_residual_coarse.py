import logging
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
from tilesight.fusion_support.hete_reg_fusion import hete_reg_fusion
from tilesight.fusion_support.hete_smem_fusion import hete_smem_fusion

log = logging.getLogger(__name__) 


def add_residual_coarse(bs:int, seq:int, hidden:int, parallel:ParallelScheme, next_parallel:ParallelScheme, add_residual_bytes:OpBytes, granularity:Modeling_Granularity, single_chip:Arch, noc_hierarchy:Hierarchy) -> tuple[float, OpPerfStats]:
    assert granularity.get_mode() == "coarse"


    in_bytes, weight_bytes, out_bytes = add_residual_bytes.get_dtype_bytes()
    shard_hidden = math.ceil(hidden / parallel.tp)
    shard_bs = math.ceil(bs / parallel.dp)
    shard_seq = math.ceil(seq / parallel.sp)

    # x: [bs/dp, seq/sp, hidden]
    # x_residual: [bs/dp, seq/sp, hidden]
    # y: [bs/dp, seq/sp, hidden]


    # ------------------------------------- stage 4 -------------------------------------
    # add residual

    smem_fusion_list=[]

    local_residual_bytes=OpBytes(
        input1=Tensor_Loc(add_residual_bytes.input1.dtype, add_residual_bytes.input1.loc,[shard_bs, shard_seq, shard_hidden]),
        input2=Tensor_Loc(add_residual_bytes.input2.dtype, add_residual_bytes.input2.loc,[shard_bs, shard_seq, shard_hidden]),
        output=Tensor_Loc(add_residual_bytes.output.dtype, add_residual_bytes.output.loc,[shard_bs, shard_seq, shard_hidden]),
    )

    hete_post_data_residual, tb_residual_config=element_wrapper(element_op_bytes=local_residual_bytes, granularity=granularity, single_chip=single_chip, batch=2, type="cuda_core", tb_tiling_config=None)
    smem_fusion_list.append(hete_reg_fusion([hete_post_data_residual], single_chip))

    grids = [
        math.ceil(shard_bs / tb_residual_config[0]),
        math.ceil(shard_seq / tb_residual_config[1]),
        math.ceil(shard_hidden / tb_residual_config[2]),
    ]

    smem_fusion_post_data=hete_smem_fusion(smem_fusion_list, grids, single_chip)
    log.info("grids: %s, waves: %s", grids, np.prod(grids)/single_chip.sm_count)

    single_chip_time=smem_fusion_post_data[0]

    log.info("add_residual stage 4 (Residual Add) single chip time: %s s", single_chip_time)

    stats = OpPerfStats(op_name="add_residual", dump_perf_log=granularity.dump_perf_log)
    stats.append_hete(smem_fusion_post_data)
    stats.finalize(total_time_s=single_chip_time, h=noc_hierarchy, arch=single_chip)

    return single_chip_time, stats

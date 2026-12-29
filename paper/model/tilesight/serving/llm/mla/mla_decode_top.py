from tilesight.arch.arch_base import Arch
from tilesight.serving.noc.noc_topo import Hierarchy
from tilesight.serving.llm_arch.llm_base import LLM_Arch
from tilesight.serving.utils.granularity import Modeling_Granularity
from tilesight.serving.parallelism.parallel import ParallelScheme
from tilesight.serving.llm.mla.mla_decode_coarse import mla_decode_kv_list_coarse


def mla_decode_kv_list_top(bs:int, seq:int, cached_kv_list:list[int], model_arch:LLM_Arch, parallel:ParallelScheme, atten_parallel:ParallelScheme,
     next_parallel:ParallelScheme, granularity:Modeling_Granularity, single_chip:Arch, noc_hierarchy:Hierarchy):

    assert parallel.ep==1

    if seq == 1:
        assert parallel.sp == 1

    assert model_arch.mla_arch is not None

    
    if granularity.get_mode() == "coarse":
        
        return mla_decode_kv_list_coarse(bs, seq, cached_kv_list, model_arch, parallel, atten_parallel, next_parallel, granularity, single_chip, noc_hierarchy)

    elif granularity.get_mode() == "fine":
        pass
    elif granularity.get_mode() == "roof":
        pass

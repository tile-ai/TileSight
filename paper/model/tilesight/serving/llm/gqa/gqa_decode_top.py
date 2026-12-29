from tilesight.arch.arch_base import Arch
from tilesight.serving.noc.noc_topo import Hierarchy
from tilesight.serving.utils.granularity import Modeling_Granularity
from tilesight.serving.utils.op_bytes import OpBytes
from tilesight.serving.parallelism.parallel import ParallelScheme
from tilesight.serving.llm.gqa.gqa_decode_coarse import gqa_decode_kv_list_coarse


def gqa_decode_kv_list_top(bs:int, seq:int, cached_kv_list:list[int], hidden:int, num_head:int, num_kv_head:int, head_dim:int, parallel:ParallelScheme, atten_parallel:ParallelScheme, next_parallel:ParallelScheme, atten_bytes:OpBytes, granularity:Modeling_Granularity, single_chip:Arch, noc_hierarchy:Hierarchy):


    # can i add some commets after assert
    assert parallel.ep==1
    if seq == 1:
        assert parallel.sp == 1


    
    if granularity.get_mode() == "coarse":
        
        return gqa_decode_kv_list_coarse(bs, seq, cached_kv_list, hidden, num_head, num_kv_head, head_dim, parallel, atten_parallel, next_parallel, atten_bytes, granularity, single_chip, noc_hierarchy)
        
        pass
    elif granularity.get_mode() == "fine":
        pass
    elif granularity.get_mode() == "roof":
        pass

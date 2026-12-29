"""FlashAttention-3 on H200 and FlashAttention-4 on B200 with the paper's models (model/flash_attention)."""
from tilesight.arch.b200 import B200
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.flash_attention.fa3_model import model_fa3_us
from tilesight.flash_attention.fa4_model import model_fa4_us

UTIL = 0.85         # utilization cap on every throughput, for both kernels


def predict_us(row, schedule):
    """row: a line of data/single_launch/flash_attention_paper.csv.  schedule: "periodic_best" (the paper) or "resource_ii" (resource bound only)."""
    dims = [int(row[k]) for k in ("batch", "heads", "seq_len", "head_dim")]
    kw = dict(kv_h=int(row["kv_heads"]), causal=row["causal"] == "1", max_util=UTIL, inner_schedule_model=schedule)
    if row.get("kernel", "FA3") == "FA3":
        return model_fa3_us(*dims, arch=H200_SXM().set_to_microbench(), host_dispatch_overhead_us=0.0, scheduler_model="source", **kw)[0]
    return model_fa4_us(*dims, arch=B200().set_to_microbench(), dispatch_overhead_us=0.0, scheduler_model="sectioned_lpt", **kw)[0]

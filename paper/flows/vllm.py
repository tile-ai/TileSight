"""vLLM decode throughput with the paper's model (Figs. 9 and 10): one configuration of data/sustained/vllm.csv -> tokens/s."""
import logging
from functools import lru_cache

import numpy as np
from tilesight.serving.arch.a100 import A100
from tilesight.serving.arch.b200 import B200
from tilesight.serving.arch.b6000 import B6000
from tilesight.serving.arch.h200 import H200
from tilesight.serving.arch.mi325x import MI325XSpec
from tilesight.serving.decode import modeling_decode
from tilesight.serving.llm_arch.deepseek_r1 import DeepSeekR1
from tilesight.serving.llm_arch.deepseek_v3 import DeepSeekV3
from tilesight.serving.llm_arch.llama3_405b import Llama3_405b
from tilesight.serving.llm_arch.llama3_70b import Llama3_70b
from tilesight.serving.llm_arch.qwen2_5_14b import Qwen2_5_14b
from tilesight.serving.llm_arch.qwen2_5_72b import Qwen2_5_72b
from tilesight.serving.llm_arch.qwen2_5_7b import Qwen2_5_7b
from tilesight.serving.llm_arch.qwen3_235b_a22b import Qwen3_235b_a22b
from tilesight.serving.llm_arch.qwen3_32b import Qwen3_32b
from tilesight.serving.llm_arch.qwen3_480b_a35b import Qwen3_480b_a35b
from tilesight.serving.noc.noc_config_set import (A100x1, B6000x2, b200_8x1_8, b200x16, h200x4_ic_no_nvswitch_machine,
                                                  h200x8_ic_no_nvswitch_machine, mi325x4_all2all, mi325x8_all2all)
from tilesight.serving.parallelism.parallel import ParallelScheme
from tilesight.serving.utils.granularity import Modeling_Granularity

logging.disable(logging.WARNING)
KV_LENGTHS = [1024, 1365, 1707, 2048]          # throughput is averaged over these context lengths (1024 tokens in, 1024 out)

MODELS = {"qwen2_5_7b": Qwen2_5_7b, "qwen2_5_14b": Qwen2_5_14b, "qwen3_32b": Qwen3_32b, "qwen25_72b": Qwen2_5_72b,
          "llama33_70b": Llama3_70b, "llama33_70b_gguf": Llama3_70b, "llama31_405b": Llama3_405b, "deepseek_v3": DeepSeekV3,
          "deepseek_r1_0528": DeepSeekR1, "qwen3_coder_480b": Qwen3_480b_a35b, "qwen3_235b_2507": Qwen3_235b_a22b}
MACHINES = {"a100x1": (A100, A100x1), "b6000x2": (B6000, B6000x2), "b200x8": (B200, b200_8x1_8),
            "b200x32": (B200, b200x16),    # two independent groups of 16 GPUs: half the batch each, twice the throughput
            "h200x4_nvl": (H200, h200x4_ic_no_nvswitch_machine), "h200x8_nvl": (H200, h200x8_ic_no_nvswitch_machine),
            "mi325x4": (MI325XSpec, mi325x4_all2all), "mi325x8": (MI325XSpec, mi325x8_all2all)}
TRACES = {"deepseek_v3": "deepseek_r1_aime", "deepseek_r1_0528": "deepseek_r1_aime", "qwen3_coder_480b": "qwen3_480b_proxy", "qwen3_235b_2507": "qwen3_235b_aime"}


@lru_cache(None)
def routing(path):
    """expert ids of recorded tokens: [output token, layer, sequence, expert]"""
    return np.load(path)["decode"].astype(np.int64)


def predict_tps(row, trace_dir):
    name = "qwen3_235b_mmlu" if row["cohort"] == "qwen235_b200_10" else TRACES.get(row["model"])
    trace = routing(trace_dir / (name + ".npz")) if name else np.zeros((1, 1, 1), dtype=np.float32)
    groups = 2 if row["machine"] == "b200x32" else 1
    batch = int(row["batch"]) // groups
    par = ParallelScheme(tp=int(row["tp"]), ep=1, sp=1, cp=1, dp=1, pp=int(row["pp"]))
    arch, net = MACHINES[row["machine"]]
    times, _, _ = modeling_decode(model_arch=MODELS[row["model"]](), bs=batch, seq=1, cached_kv_list=KV_LENGTHS, moe_parallel=par, non_moe_parallel=par,
                                  single_chip=arch(), noc_hierarchy=net(), granularity=Modeling_Granularity("coarse", True, False, True),
                                  routing_array=trace, tp_transform_moe="replace_only")
    return float(np.mean([batch / t[-1] for t in times])) * groups

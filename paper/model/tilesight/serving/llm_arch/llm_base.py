from typing import Optional
from dataclasses import dataclass
from dataclasses import field
import torch
from tilesight.serving.utils.op_bytes import OpBytes
from tilesight.serving.utils.op_bytes import Tensor_Loc


def default_op_bytes():
    return OpBytes(
        input1=Tensor_Loc(dtype=torch.float16, loc="ddr"),
        input2=Tensor_Loc(dtype=torch.float16, loc="ddr"),
        output=Tensor_Loc(dtype=torch.float16, loc="ddr"),
    )


@dataclass
class MoE_Arch:
    num_shared_experts: int
    num_routed_experts: int
    num_activated_experts: int
    moe_down_hidden: int
    expert_bytes: OpBytes = field(default_factory=default_op_bytes)
    gate_bytes: OpBytes = field(default_factory=default_op_bytes)
    scoring_func: Optional[str] = None
    topk_method: Optional[str] = None
    n_group: Optional[int] = None
    topk_group: Optional[int] = None
    norm_topk_prob: Optional[bool] = None
    routed_scaling_factor: Optional[float] = None
    router_aux_loss_coef: Optional[float] = None


@dataclass
class Dense_FFN_Arch:
    up_hidden: int
    swiglu_bytes: OpBytes = field(default_factory=default_op_bytes)


@dataclass
class GQA_Arch:
    num_head: int
    num_kv_head: int
    head_dim: int
    atten_bytes: OpBytes = field(default_factory=default_op_bytes)


@dataclass
class MLA_Arch:
    num_head: int
    num_kv_head: int
    head_dim: int
    q_down_hidden: int
    q_rope_head_dim: int
    q_nope_head_dim: int
    kv_rope_head_dim: int
    kv_nope_head_dim: int
    kv_nope_up_hidden: int
    atten_bytes: OpBytes = field(default_factory=default_op_bytes)


@dataclass
class DSA_Arch:
    num_head: int
    head_dim: int
    topk: int
    rope_interleave: Optional[bool] = None
    atten_bytes: OpBytes = field(default_factory=default_op_bytes)

    @property
    def index_n_heads(self) -> int:
        return self.num_head

    @property
    def index_head_dim(self) -> int:
        return self.head_dim

    @property
    def index_topk(self) -> int:
        return self.topk


@dataclass
class Attention_Pattern_Arch:
    layer_types: tuple[str, ...] = ()
    sliding_window: Optional[int] = None

    @property
    def num_sliding_layer(self) -> int:
        return self.layer_types.count("sliding_attention")

    @property
    def num_full_attention_layer(self) -> int:
        return self.layer_types.count("full_attention")


@dataclass
class LLM_Arch:
    hidden_size: int
    num_layer: int
    num_dense_layer: int
    num_moe_layer: int
    max_seq_len: int
    name: str = ""
    rms_norm_bytes: OpBytes  = field(default_factory=default_op_bytes)
    rope_bytes: OpBytes = field(default_factory=default_op_bytes)
    add_residual_bytes: OpBytes = field(default_factory=default_op_bytes)


    # attention_arch: Union[GQA_Arch, MLA_Arch]

    gqa_arch: Optional[GQA_Arch] = None
    mla_arch: Optional[MLA_Arch] = None
    dense_ffn_arch: Optional[Dense_FFN_Arch] = None
    moe_arch: Optional[MoE_Arch] = None
    dsa_arch: Optional[DSA_Arch] = None
    attention_pattern_arch: Optional[Attention_Pattern_Arch] = None

    def __post_init__(self):
        if self.num_layer != self.num_dense_layer + self.num_moe_layer:
            raise ValueError("the number of layers must be the sum of dense and MoE layers")

        if self.num_dense_layer > 0 and self.dense_ffn_arch is None:
            raise ValueError("the model has dense layers but no dense_ffn_arch")
        
        if self.num_moe_layer > 0 and self.moe_arch is None:
            raise ValueError("the model has MoE layers but no moe_arch")

        if (
            self.attention_pattern_arch is not None
            and self.attention_pattern_arch.layer_types
            and len(self.attention_pattern_arch.layer_types) != self.num_layer
        ):
            raise ValueError("attention layer_types must have num_layer entries")

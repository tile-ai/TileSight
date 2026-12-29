"""Collectives and fused compute-communication kernels on eight GPUs with the paper's model (Figs. 7 and 8).

Every estimate = network time (hop latency + busiest link) + local work + a fixed cost per kernel launch.  Times in seconds.
The kernels are the ThunderKittens parallel kernels; all tensors are BF16.
"""
import math

import torch
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.flash_attention.fa4_model import model_fa4_us
from tilesight.fused_op_pipeline_wave.matmul_pipeline_wave import calculate_matmul_pipeline_wave
from tilesight.fused_op_pipeline_wave.overlap_analysis import make_loop, make_op_group, overlap_analysis
from tilesight.serving.arch.b200 import B200
from tilesight.serving.noc.noc_config_set import b200_8x1_8, h200x8
from tilesight.serving.noc.noc_topo import get_extend_max_routes_with_traffic
from tilesight.serving.noc.traffic_matrix import TrafficMatrix
from tilesight.serving.utils.get_comp_comm_e2e_time import get_comp_comm_e2e_time
from tilesight.serving.utils.op_bytes import OpBytes, Tensor_Loc

RANKS, BYTES = 8, 2
LAUNCH_S = 10e-6            # fixed device-side cost of one kernel launch, median of an empty kernel on B200
COLLECTIVE_LAUNCHES = 3     # barrier, kernel, barrier
FUSED_LAUNCHES = 2          # main kernel, epilogue
NVLS_UTIL = 0.80            # all-reduce: utilization of the link bandwidth
TILE = (128, 256, 64)       # GEMM tile of one CTA; a B200 kernel pairs two CTAs


class Machine:
    def __init__(self, gpu, real_batch=False):
        self.gpu = gpu
        self.use_batch = gpu == "B200" or real_batch     # the H200 benchmark of the paper ran every case with B = 1
        self.arch = H200_SXM() if gpu == "H200" else B200()
        self.arch.set_to_microbench()
        self.net = h200x8() if gpu == "H200" else b200_8x1_8()


# ------------------------------------------------------------------ network
def _route(tm, net):
    hop, link, _, _ = get_extend_max_routes_with_traffic(tm, net)
    return hop, link


def all_to_all_net(net, chunk):
    """every rank sends chunk bytes to every other rank"""
    tm = TrafficMatrix(RANKS)
    tm.add_intra_group_traffic("tp", chunk, tp=RANKS, ep=1, sp=1, cp=1, dp=1, pp=1)
    return _route(tm, net)


def _stages(net, stages):
    hop = link = 0.0
    tm = TrafficMatrix(RANKS)
    for stride, size in stages:
        tm.add_intra_group_traffic_pair_bulk("tp", [[size, i, i ^ stride] for i in range(RANKS)], tp=RANKS, ep=1, sp=1, cp=1, dp=1, pp=1)
        h, x = _route(tm, net)
        hop, link = hop + h, link + x
        tm.reset()
    return hop, link


def all_gather_net(net, local):
    """recursive doubling; local = bytes each rank holds at the start"""
    n = int(math.log2(RANKS))
    return _stages(net, [((1 << (n - 1)) >> i, local * (1 << i)) for i in range(n)])


def reduce_scatter_net(net, total):
    """recursive halving; total = bytes each rank holds at the start"""
    return _stages(net, [(1 << i, total / (1 << (i + 1))) for i in range(int(math.log2(RANKS)))])


# ------------------------------------------------------------------ collectives
def all_reduce(m, N, **_):
    return N * N * BYTES / (m.net.layers[-1].link_bandwidth * NVLS_UTIL) + COLLECTIVE_LAUNCHES * LAUNCH_S


def all_gather(m, N, **_):
    hop, link = all_to_all_net(m.net, N * (N // RANKS) * BYTES)
    return hop + COLLECTIVE_LAUNCHES * LAUNCH_S + link


def reduce_scatter(m, N, **_):
    hop, link = reduce_scatter_net(m.net, N * N * BYTES)
    local = N * (N // RANKS) * BYTES * 2 / m.arch.ddr_bandwidth
    return hop + link + local + COLLECTIVE_LAUNCHES * LAUNCH_S


def all_to_all(m, B, seq_len, H, D, **_):
    batch = B if m.use_batch else 1
    hop, link = all_to_all_net(m.net, batch * (seq_len // RANKS) * (H // RANKS) * D * BYTES)
    return hop + link + COLLECTIVE_LAUNCHES * LAUNCH_S


# ------------------------------------------------------------------ GEMM fused with a collective
def _gemm(m, M, N, K):
    t = Tensor_Loc(dtype=torch.bfloat16, loc="ddr")
    levels = OpBytes(input1=t, input2=t, output=t).to_mem_levels()
    mma = "utcmma_cta2" if m.gpu == "B200" else "wgmma"
    return calculate_matmul_pipeline_wave((M, N, K), TILE, (64, 128, 64), 3, m.arch, levels, row_panel=12, batch=1, mma_type=mma).total_latency


def _overlap(m, M, N, compute, hop, link):
    waves = max(1, math.ceil(math.ceil(M / TILE[0]) * math.ceil(N / TILE[1]) / m.arch.sm_count))
    return get_comp_comm_e2e_time(compute_time=compute, network_hop_latency=hop, network_link_time=link, waves=waves, overlap=True)


def ag_gemm(m, M, K, N, comm_sms, **_):
    hop, link = all_gather_net(m.net, (M // RANKS) * K * BYTES)
    compute = _gemm(m, M, N, K) * (m.arch.sm_count / max(1, m.arch.sm_count - comm_sms))       # comm_sms SMs only communicate
    return _overlap(m, M, N, compute, hop, link) + FUSED_LAUNCHES * LAUNCH_S


def gemm_rs(m, M, K, N, **_):
    hop, link = reduce_scatter_net(m.net, M * N * BYTES)
    t = _overlap(m, M, N, _gemm(m, M, N, K), hop, link)
    t += (M // RANKS) * N * BYTES * 2 / m.arch.ddr_bandwidth
    return t + FUSED_LAUNCHES * LAUNCH_S


# ------------------------------------------------------------------ Ulysses attention
def _attention_h200(arch, seq, heads, D):
    """causal attention as one K-V loop: load K -> GEMM -> softmax -> GEMM, with load V before the second GEMM"""
    bh, bn, kv_hit = min(64, seq), min(64, seq), 0.75          # K and V are shared by the tiles of a head
    kv = dict(ddr_io=bn * D * BYTES * (1 - kv_hit), l2_io=bn * D * BYTES, smem_io=bn * D * BYTES * 2)
    k, v = make_op_group("load_K", arch, **kv), make_op_group("load_V", arch, **kv)
    g1 = make_op_group("gemm1", arch, tensor_flops=bh * bn * D * 2, smem_io=bh * D * BYTES + bn * D * BYTES, depends_on=[k])
    sm = make_op_group("softmax", arch, cuda_flops=bh * bn * 4, sfu_flops=bh * bn, depends_on=[g1])
    g2 = make_op_group("gemm2", arch, tensor_flops=bh * bn * D * 2, smem_io=bh * bn * BYTES + bn * D * BYTES, depends_on=[sm, v])
    loop = make_loop("KV_loop", [k, v, g1, sm, g2], max(1, math.ceil(seq / bn / 2)), sw_pipeline_stage=2, is_inner=True)
    tile_s, _ = overlap_analysis(loop, tiles_per_sm=1)
    return tile_s * math.ceil(max(1, math.ceil(seq / bh)) * heads / arch.sm_count)


def ulysses_attn(m, B, seq_len, H, D, **_):
    heads, batch = H // RANKS, B if m.use_batch else 1
    hop, link = all_to_all_net(m.net, batch * (seq_len // RANKS) * heads * D * BYTES)
    if m.gpu == "H200":
        attention = _attention_h200(m.arch, seq_len, batch * heads, D)
    else:
        attention = model_fa4_us(B, heads, seq_len, D, kv_h=heads, causal=True, arch=m.arch, dispatch_overhead_us=0.0, scheduler_model="sectioned_lpt")[1]["gpu_us"] * 1e-6
    return 4 * hop + 4 * link + attention + (4 * COLLECTIVE_LAUNCHES + 1) * LAUNCH_S


OPS = {f.__name__: f for f in (all_reduce, all_gather, reduce_scatter, all_to_all, ag_gemm, gemm_rs, ulysses_attn)}


def predict_s(machine, row):
    return OPS[row["op"]](machine, **{k: int(row[k]) for k in ("N", "M", "K", "comm_sms", "B", "seq_len", "H", "D") if row[k]})

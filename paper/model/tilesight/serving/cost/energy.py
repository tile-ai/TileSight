from __future__ import annotations

import numpy as np
from tilesight.arch.arch_base import Arch
from tilesight.serving.noc.noc_topo import Hierarchy
from tilesight.serving.noc.traffic_matrix import TrafficMatrix
from tilesight.serving.noc.noc_energy import build_extended_energy_matrix
from tilesight.serving.noc.noc_topo import build_extended_traffic_matrix

# Empty/predicated tensor lanes retain 80% of active-lane dynamic energy.  For
# useful extent m inside issued extent M, total tensor activity is
# 0.8 + 0.2*m/M.  Equivalently, useful_ops + 0.8*padding_ops.  The environment
# override controls the empty-lane term without putting this policy per arch.
# The 0.2 data-dependent share is a nominal one-operand heuristic motivated by
# input-dependent GPU-power studies (arXiv:2409.18324, arXiv:2212.08805) and
# NVIDIA's CUTLASS matrix-fill methodology; it is not a directly measured
# single-operand coefficient.
DEFAULT_TENSOR_PADDING_ENERGY_ACTIVITY = 0.8


def tensor_energy_equivalent_ops(
    useful_ops: float,
    padding_ops: float,
    empty_lane_activity: float = DEFAULT_TENSOR_PADDING_ENERGY_ACTIVITY,
) -> tuple[float, float]:
    if not 0.0 <= empty_lane_activity <= 1.0:
        raise ValueError("empty_lane_activity must be in [0, 1]")
    issued_ops = useful_ops + padding_ops
    if issued_ops <= 0.0:
        return 0.0, 1.0
    useful_fraction = useful_ops / issued_ops
    total_activity = empty_lane_activity + (1.0 - empty_lane_activity) * useful_fraction
    return issued_ops * total_activity, total_activity


class EnergyModel:
    def __init__(self, arch: Arch):
        self.arch = arch

    def get_noc_energy(self, tm: "TrafficMatrix", h: Hierarchy):
        energy_matrix = build_extended_energy_matrix(h)
        traffic,_ = build_extended_traffic_matrix(tm, h)
        with np.errstate(divide='ignore', invalid='ignore'):
            pj_mat = np.where(energy_matrix > 0.0, traffic * 8 * energy_matrix, 0)
        total_energy_pj = np.sum(pj_mat)
        return total_energy_pj  # in pJ
    
    def get_reg_energy(self, rw):
        READ_ENERGY_PER_BIT = 0.2
        WRITE_ENERGY_PER_BIT = 0.25
        r, w = rw
        return 8 * r * READ_ENERGY_PER_BIT + 8 * w * WRITE_ENERGY_PER_BIT
    def get_smem_energy(self, rw):
        READ_ENERGY_PER_BIT = 0.4
        WRITE_ENERGY_PER_BIT = 0.6
        r, w = rw
        return 8 * r * READ_ENERGY_PER_BIT + 8 * w * WRITE_ENERGY_PER_BIT
    def get_l2_energy(self, rw):
        READ_ENERGY_PER_BIT = 1.0
        WRITE_ENERGY_PER_BIT = 1.5
        r, w = rw
        return 8 * r * READ_ENERGY_PER_BIT + 8 * w * WRITE_ENERGY_PER_BIT
    def get_dram_energy(self, rw):
        # https://dl.acm.org/doi/10.1145/3123939.3124545
        READ_ENERGY_PER_BIT = 3.9
        WRITE_ENERGY_PER_BIT = 3.9
        r, w = rw
        return 8 * r * READ_ENERGY_PER_BIT + 8 * w * WRITE_ENERGY_PER_BIT
    def get_sfu_energy(self, ops):
        #https://jsm.ece.wisc.edu/docs/wu-islped2019.pdf
        AVG_OP_ENERGY = 10
        return ops * AVG_OP_ENERGY
    def get_cuda_core_energy(self, ops):
        #https://arxiv.org/pdf/2007.01530
        #https://ieeexplore.ieee.org/document/6757323
        p22_p7_scale = 0.361 # 0.192 / 0.361 / 0.567
        FP32_ADD_ENERGY = 1.0 * p22_p7_scale
        FP32_MUL_ENERGY = 3.5 * p22_p7_scale
        FP32_FMA_ENERGY = 4.0 * p22_p7_scale
        return ops * FP32_FMA_ENERGY * 1.1 / 2
    def get_tensor_core_energy(self, ops):
        p22_p7_scale = 0.361 # 0.192 / 0.361 / 0.567
        FP32_ADD_ENERGY = 1.0 * p22_p7_scale
        FP32_MUL_ENERGY = 3.5 * p22_p7_scale
        FP32_FMA_ENERGY = 4.0 * p22_p7_scale
        return ops * FP32_FMA_ENERGY / 2
    def get_memory_rw_energy(self, reg_rw, smem_rw, l2_rw, dram_rw):
        return self.get_reg_energy(reg_rw) + self.get_smem_energy(smem_rw) + self.get_l2_energy(l2_rw) + self.get_dram_energy(dram_rw)
    def get_compute_energy(self, sfu_ops, cuda_ops, tensor_ops):
        return self.get_sfu_energy(sfu_ops) + self.get_cuda_core_energy(cuda_ops) + self.get_tensor_core_energy(tensor_ops)
    def get_energy(self, tm: "TrafficMatrix", h: Hierarchy, reg_rw=(0,0), smem_rw=(0,0), l2_rw=(0,0), dram_rw=(0,0), sfu_ops=0, cuda_ops=0, tensor_ops=0):
        return self.get_noc_energy(tm, h) + self.get_memory_rw_energy(reg_rw, smem_rw, l2_rw, dram_rw) + self.get_compute_energy(sfu_ops, cuda_ops, tensor_ops)
    def get_static_power(self):
        # we asumme 10% of overall tdp, in this case, 100w * 0.1
        return 10

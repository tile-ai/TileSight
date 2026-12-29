import numpy as np
from numpy.random import permutation
from tilesight.util.extract_blocks import extract_blocks_triton_swizzle_column_major
from tilesight.util.sdcm import sdcm


def L2_hit_rate_flow_sim_reuse_distance_triton_swizzle(M, N, K, tb_m, tb_n, tb_k, L2_Cap, SM_Count, mem_levels, group_m):
    gridM = np.ceil(M / tb_m)
    gridN = np.ceil(N / tb_n)
    gridK = np.ceil(K / tb_k)

    in1_level = mem_levels['in1']
    in2_level = mem_levels['in2']
    out1_level = mem_levels['out1']


    Num_Associative = 8
    Bytes_per_cacheline = 128
    Num_Cachelines = L2_Cap / (Num_Associative * Bytes_per_cacheline)

    MN_Num_Cachelines = tb_m * tb_n * out1_level[-1] / Bytes_per_cacheline
    MK_Num_Cachelines = tb_m * tb_k * in1_level[-1] / Bytes_per_cacheline
    NK_Num_Cachelines = tb_n * tb_k * in2_level[-1] / Bytes_per_cacheline


    coords = extract_blocks_triton_swizzle_column_major(int(gridM), int(gridN), int(group_m))

    M_RD = np.ones(int(gridM)) * 1e9
    N_RD = np.ones(int(gridN)) * 1e9
    hit_prob_mk = 0
    hit_prob_nk = 0

    for count in range(0, int(gridM * gridN), SM_Count):
        length = min(SM_Count, int(gridM * gridN) - count)
        shuffled_seq = permutation(length)
        
        M_Unique_per_It = np.zeros(int(gridM))
        N_Unique_per_It = np.zeros(int(gridN))
        
        for i in range(length):
            current_idx = count + shuffled_seq[i]
            m = int(coords[current_idx, 0])
            n = int(coords[current_idx, 1])
            
            hit_prob_mk += sdcm(M_RD[m - 1], Num_Associative, Num_Cachelines * Num_Associative)
            hit_prob_nk += sdcm(N_RD[n - 1], Num_Associative, Num_Cachelines * Num_Associative)
            
            M_RD[m - 1] = -0.5 * MK_Num_Cachelines
            N_RD[n - 1] = -MK_Num_Cachelines - 0.5 * NK_Num_Cachelines
            
            M_RD += MK_Num_Cachelines + NK_Num_Cachelines
            N_RD += MK_Num_Cachelines + NK_Num_Cachelines
            
            M_Unique_per_It[m - 1] = 1
            N_Unique_per_It[n - 1] = 1
        
        M_RD += SM_Count * MN_Num_Cachelines + (gridK - 1) * (MK_Num_Cachelines * np.sum(M_Unique_per_It) + NK_Num_Cachelines * np.sum(N_Unique_per_It))
        N_RD += SM_Count * MN_Num_Cachelines + (gridK - 1) * (MK_Num_Cachelines * np.sum(M_Unique_per_It) + NK_Num_Cachelines * np.sum(N_Unique_per_It))

    L2_IO = gridM * gridN * (MK_Num_Cachelines + NK_Num_Cachelines)
    DDR_IO = (gridM * gridN - hit_prob_mk) * MK_Num_Cachelines + (gridM * gridN - hit_prob_nk) * NK_Num_Cachelines

    hit_rate = 1 - DDR_IO / L2_IO

    return hit_rate

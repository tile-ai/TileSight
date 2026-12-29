from tilesight.arch.arch_base import Arch


def hete_reg_fusion(reg_array,arch_spec:Arch):
    # (0.0002442525040764034, 0, 0.0, 0.0, 0.0, 512, 0.9, 44, 0.30000000000000004, 0, 0)
    # bound_time, ddr_util, l2_hit_rate, l2_util, smem_footprint, smem_l1_util, reg_footprint, ddr_read_io, l2_read_io, tensor_util, cuda_util, sfu_util


    time_added, ddr_util, l2_hit_rate, l2_util, smem_footprint, smem_l1_util, reg_footprint, ddr_read_io, l2_read_io, tensor_util, cuda_util, sfu_util, tensor_useful_ops, tensor_padding_ops=0,0,0,0,0,0,0,0,0,0,0,0,0,0
    for row in reg_array:
        time_added+=row[0]
        ddr_util+=row[0]*row[1]
        l2_util+=row[0]*row[3]
        smem_footprint+=row[4]
        smem_l1_util+=row[0]*row[5]
        reg_footprint=max(reg_footprint,row[6])
        ddr_read_io+=row[7]
        l2_read_io+=row[8]
        tensor_util+=row[0]*row[9]
        cuda_util+=row[0]*row[10]
        sfu_util+=row[0]*row[11]
        if len(row) >= 14:
            tensor_useful_ops += row[12]
            tensor_padding_ops += row[13]
        

    l2_hit_rate=(1-(max(ddr_read_io,1)/max(l2_read_io,1)))

    bound_time=max(ddr_util/arch_spec.ddr_max_util,l2_util/arch_spec.l2_max_util,smem_l1_util/arch_spec.l1_max_util,tensor_util/arch_spec.compute_max_util,cuda_util/arch_spec.compute_max_util,sfu_util/arch_spec.compute_max_util)
    
    
    if bound_time == 0:
        return [
            0.0,  # bound_time
            0.0,  # ddr_util
            0.0,  # l2_hit_rate
            0.0,  # l2_util
            0.0,  # smem_footprint
            0.0,  # smem_l1_util
            0.0,  # reg_footprint
            0.0,  # ddr_read_io
            0.0,  # l2_read_io
            0.0,  # tensor_util
            0.0,  # cuda_util
            0.0,  # sfu_util
            0.0,  # tensor_useful_ops
            0.0,  # tensor_padding_ops
        ]
    ddr_util=ddr_util/bound_time
    l2_util=l2_util/bound_time
    smem_l1_util=smem_l1_util/bound_time
    tensor_util=tensor_util/bound_time
    cuda_util=cuda_util/bound_time
    sfu_util=sfu_util/bound_time

    posted=[bound_time, ddr_util, l2_hit_rate, l2_util, smem_footprint, smem_l1_util, reg_footprint, ddr_read_io, l2_read_io, tensor_util, cuda_util, sfu_util, tensor_useful_ops, tensor_padding_ops]

    return posted

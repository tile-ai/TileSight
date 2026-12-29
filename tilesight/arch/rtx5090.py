
from .arch_base import Arch

class RTX5090(Arch):
    def __init__(self):
        super().__init__()  # Call the base class constructor without arguments
        
        # After calling the base class constructor, set the properties
        self.core = "RTX5090"
        self.sm_count = 170
        self.base_freq = 2.409 * 1e9
        self.max_freq = 2.409 * 1e9
        self.tensor_cores_per_sm = 4
        self.tensor_core_shape = (8, 4, 4)
        self.tensor_core_flops = 256
        self.fp32_cores_per_sm = 128
        self.ddr_bandwidth = 1790 * 1e9
        self.ddr_capacity = 32 * (1024**3)
        self.l2_bandwidth = 7336.34 * 1e9 *self.base_freq/2.409
        self.l2_capacity = 96 * (1024**2) # 
        self.sm_sub_partitions = 4
        self.l1_smem_throughput_per_cycle = 128
        self.configurable_smem_capacity = 100 * (1024**1) #128 in total
        self.register_capacity_per_sm = 256 * (1024**1)
        self.warp_schedulers_per_sm = 4
        self.sfu_cores_per_sm  = 16
        
        # Now calculate the derived properties
        self.fp16_tensor_flops = self.sm_count * self.max_freq * self.tensor_cores_per_sm * self.tensor_core_flops
        self.int8_tensor_flops = self.fp16_tensor_flops * 2 
        self.int4_tflops = self.fp16_tensor_flops * 4 
        self.fp32_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2
        self.fp16_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2 * 1
        self.fp64_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2 / 64
        self.sfu_flops = self.sm_count * self.max_freq * self.sfu_cores_per_sm * 2 
        self.smem_bandwidth = self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle
        self.register_bandwidth = self.sm_count * self.max_freq * self.sm_sub_partitions * 32 * 4

        

    def set_to_spec(self):
        self.base_freq = 3.09 * 1e9
        self.max_freq = 3.09 * 1e9

        self.ddr_bandwidth = 1790 * 1e9
        self.fp16_tensor_flops = self.sm_count * self.max_freq * self.tensor_cores_per_sm * self.tensor_core_flops
        self.l2_bandwidth=7336.34 * 1e9
        self.l2_capacity = 96 * (1024**2) # effective cap here; A100 with dup

        self.smem_bandwidth= self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle

        return self

    def set_to_microbench(self):
        self.base_freq = 2.53 * 1e9
        self.max_freq = 2.53 * 1e9

        self.ddr_bandwidth = 1595 * 1e9
        self.l2_bandwidth= 7336.34 *1e9
        self.smem_bandwidth = 52376 * 1e9

        self.fp32_cuda_core_flops = 101.05 * 1e12
        self.fp16_cuda_core_flops = 119.24 * 1e12
        self.fp64_cuda_core_flops = 1.668343 * 1e12
        self.fp16_tensor_flops = 499.393 * 1e12
        
        return self

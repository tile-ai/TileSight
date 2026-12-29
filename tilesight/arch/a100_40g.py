from .arch_base import Arch
from tilesight.arch import measured_latency
from tilesight.arch.pipe_spec import apply_pipe_spec

class A100_40G(Arch):
    def __init__(self):
        super().__init__()  # Call the base class constructor without arguments
        apply_pipe_spec(self, 'a100')   # pipes, issue slot, LSU port
        
        # After calling the base class constructor, set the properties
        self.core = "A100"
        self.sm_count = 108
        self.base_freq = 1.41 * 1e9
        self.max_freq = 1.41 * 1e9
        self.tensor_cores_per_sm = 4
        self.tensor_core_shape = (8, 4, 8)
        self.tensor_core_flops = 512
        self.fp32_cores_per_sm = 64
        self.ddr_bandwidth = 1555 * 1e9
        self.ddr_capacity = 80 * (1024**3)
        self.l2_bandwidth = 3233.601017 * 1e9
        self.l2_capacity = 30 * (1024**2) # effective cap here; A100 with dup
        self.sm_sub_partitions = 4
        self.l1_smem_throughput_per_cycle = 128 
        self.configurable_smem_capacity = 164 * (1024**1)
        self.register_capacity_per_sm = 256 * (1024**1)
        self.warp_schedulers_per_sm = 4
        self.sfu_cores_per_sm  = 16
        
        # Now calculate the derived properties
        self.fp16_tensor_flops = self.sm_count * self.max_freq * self.tensor_cores_per_sm * self.tensor_core_flops
        self.int8_tensor_flops = self.fp16_tensor_flops * 2 
        self.int8_int2_flops = self.fp16_tensor_flops * 4
        self.int8_int1_flops = self.fp16_tensor_flops * 2
        self.fp32_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2
        self.fp16_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2 * 4
        self.fp64_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2 * 0.5
        self.sfu_flops = self.sm_count * self.max_freq * self.sfu_cores_per_sm * 2 
        self.smem_bandwidth = self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle
        self.register_bandwidth = self.sm_count * self.max_freq * self.sm_sub_partitions * 32 * 4

        self.ddr_bandwidth = 1407.049266 * 1e9 
        self.fp16_tensor_flops = 298.951 * 1e12
        self.smem_bandwidth= 19491 * 1e9


    # def set_to_analytical_upper_bounds(self):


    def set_to_spec(self):
        self.base_freq = 1.41 * 1e9
        self.max_freq = 1.41 * 1e9

        self.ddr_bandwidth = 1555 * 1e9
        self.fp16_tensor_flops = self.sm_count * self.max_freq * self.tensor_cores_per_sm * self.tensor_core_flops
        self.l2_bandwidth=3600 * 1e9 * 1.0
        self.l2_capacity = 40 * (1024**2) # effective cap here; A100 with dup

        self.smem_bandwidth= self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle

        return self

    def set_to_microbench(self):
        self.base_freq = 1.37834 * 1e9
        self.max_freq = 1.37834 * 1e9
        self.ddr_bandwidth = 1407.0492 * 1e9
        self.l2_bandwidth= 3187.1125 * 1e9 * 1.0
        self.smem_bandwidth= 19491 * 1e9
        self.fp32_cuda_core_flops = 19.069816 * 1e12
        self.fp16_cuda_core_flops = 41.454754 * 1e12
        self.fp64_cuda_core_flops = 9.112809 * 1e12
        self.fp16_tensor_flops = 300.238 * 1e12
        self.sfu_flops = 2.406954

        # launch floor and completion-latency profiles from this GPU's microbenchmarks
        # (tilesight/arch/measured_latency.py); profiles are read by Context(latency_model="arch")
        self.latency_spec = measured_latency.spec('a100_40g')
        self.kernel_launch_s = self.latency_spec["kernel_launch_s"]
        self.sm_clock_tags_hz = dict(self.latency_spec.get("sm_clock_tags_hz") or {})
        return self

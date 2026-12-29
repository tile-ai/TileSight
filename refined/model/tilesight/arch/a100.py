from .arch_base import Arch
from tilesight.arch import measured_latency
from tilesight.arch.pipe_spec import apply_pipe_spec

class A100(Arch):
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
        self.ddr_bandwidth = 1935 * 1e9
        self.ddr_capacity = 80 * (1024**3)
        self.l2_bandwidth = 5288 * 1e9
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

        self.ddr_max_util=0.9
        self.l2_max_util=0.75
        self.l1_max_util=0.9
        self.compute_max_util=0.9


        self.ddr_max_util=0.9
        self.l2_max_util=0.9
        self.l1_max_util=0.9
        self.compute_max_util=0.9

    # def set_to_analytical_upper_bounds(self):

    def set_to_microbench(self):
        # Values from microbenchmark on a100
        # gpu_frequency_fmac: 1386.869376 MHz (realistic under compute load)
        self.base_freq = 1.386869 * 1e9
        self.max_freq = 1.386869 * 1e9

        self.ddr_max_util = 1.0
        self.l2_max_util = 1.0
        self.l1_max_util = 1.0
        self.compute_max_util = 1.0

        # dram_bandwidth.cu: read 1654.812 GB/s, write 1692.901 GB/s, copy 1472.928 GB/s
        self.ddr_bandwidth = 1654.812 * 1e9
        # cp.async L2 -> SMEM, 108 SMs, A100 80GB PCIe (power_ubench l2cp, 2026-12-29): 4.91 TB/s at 1402 MHz, and the same
        # 32.4 B/clk/SM at 1217 and 1239 MHz. l2cache_bandwidth.cu gives 3234.773 GB/s: it reads with ld.global, which stops at
        # the load pipe of the SM (20.6 B/clk/SM), not at the L2.
        self.l2_bandwidth = 4910 * 1e9
        self.l2_freq = 1.402e9
        self.l2_clock_domain = "sm"
        # smem_bandwidth.cu: whole chip 19491.839844 GB/s (theoretical from per-SM measurement)
        self.smem_bandwidth = 19491.839844 * 1e9

        # fp32_cuda_core_tflops.cu: 19.017181 TFLOPS
        self.fp32_cuda_core_flops = 19.017181 * 1e12
        self.fp16_cuda_core_flops = self.fp32_cuda_core_flops * 4
        self.fp64_cuda_core_flops = self.fp32_cuda_core_flops * 0.5
        # fp16_tensor_core_tflops.cu: 298.951 TFLOPS
        self.fp16_tensor_flops = 298.951 * 1e12
        self.int8_tensor_flops = self.fp16_tensor_flops * 2
        self.int8_int2_flops = self.fp16_tensor_flops * 4
        self.int8_int1_flops = self.fp16_tensor_flops * 2

        # launch floor and completion-latency profiles from this GPU's microbenchmarks
        # (tilesight/arch/measured_latency.py); profiles are read by Context(latency_model="arch")
        self.latency_spec = measured_latency.spec('a100')
        self.kernel_launch_s = self.latency_spec["kernel_launch_s"]
        self.sm_clock_tags_hz = dict(self.latency_spec.get("sm_clock_tags_hz") or {})
        return self

    def set_to_spec(self):
        self.base_freq = 1.41 * 1e9
        self.max_freq = 1.41 * 1e9
        self.ddr_max_util=1.0
        self.l2_max_util=1.0
        self.l1_max_util=1.0
        self.compute_max_util=1.0

        self.ddr_bandwidth = 1935 * 1e9
        self.fp16_tensor_flops = self.sm_count * self.max_freq * self.tensor_cores_per_sm * self.tensor_core_flops
        self.l2_bandwidth=5288 * 1e9 * 1.0
        self.l2_capacity = 40 * (1024**2) # effective cap here; A100 with dup

        self.smem_bandwidth= self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle

        return self

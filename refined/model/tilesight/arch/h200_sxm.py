from tilesight.arch.arch_base import Arch
from tilesight.arch import measured_latency
from tilesight.arch.pipe_spec import apply_pipe_spec

class H200_SXM(Arch):
    def __init__(self):
        super().__init__()  # Call the base class constructor without arguments
        apply_pipe_spec(self, 'h200')   # pipes, issue slot, LSU port
        
        # After calling the base class constructor, set the properties
        self.core = "H100"
        self.sm_count = 132
        self.base_freq = 1.83 * 1e9 # 1.83 * 1e9 #1.98 * 1e9
        self.max_freq = 1.83 * 1e9 # 1.83 * 1e9 #1.98 * 1e9
        self.tensor_cores_per_sm = 4
        self.tensor_core_shape = (8, 4, 16) # M,N.K
        self.tensor_core_flops = 1024
        self.fp32_cores_per_sm = 128
        self.int32_cores_per_sm = 64
        self.ddr_bandwidth = 4800 *1e9
        self.ddr_capacity = 141 * (1000**3)
        self.l2_bandwidth = 11164.159310e9 # 96* self.max_freq * 2 * 32 # no compression, 2 sectors/cycle?, 95???
        # effective L2 (50 MiB physical): the paper's cache modeling fits the H200 L2 hit-rate GT with 40 MB; data read
        # from both L2 partitions starts missing at ~30 MiB (microbenchmark on h200)
        self.l2_capacity = 40 * (1024**2)
        self.sm_sub_partitions = 4
        self.l1_smem_throughput_per_cycle = 128
        self.configurable_smem_capacity = 228 * (1024**1)
        self.register_capacity_per_sm = 256 * (1024**1)
        self.warp_schedulers_per_sm = 4
        self.sfu_cores_per_sm  = 16
        
        # Now calculate the derived properties
        self.fp16_tensor_flops = self.sm_count * self.max_freq * self.tensor_cores_per_sm * self.tensor_core_flops
        self.int8_tensor_flops = self.fp16_tensor_flops * 2 
        
        self.fp32_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2
        self.fp16_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2 * 1
        self.fp64_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2 * 0.5
        self.int32_cuda_core_flops = self.sm_count * self.max_freq * self.int32_cores_per_sm * 2
        self.sfu_flops = self.sm_count * self.max_freq * self.sfu_cores_per_sm
        self.smem_bandwidth = self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle
        self.register_bandwidth = self.sm_count * self.max_freq * self.sm_sub_partitions * 32 * 4

        # 111

        self.ddr_max_util=0.9
        self.l2_max_util=0.9
        self.l1_max_util=0.9
        self.compute_max_util=0.9

        # L1.5: passive per-group cache, ~8 SMs share one L1.5
        # From microbench CSV: peak BW 12,758 GB/s at 1MB, plateau ~9,200 GB/s at 3MB+
        self.l1_5_group_size = 8
        self.l1_5_capacity_per_group = 180 * 1024  # ~180KB per group
        self.l1_5_bandwidth = 12758e9              # 12,758 GB/s peak from CSV
        self.l1_5_associativity = 8
        self.l1_5_cacheline_bytes = 128
        self.l1_5_max_util = 0.9

        self.support_utcmma = False
        self.support_wgmma = True
        self.ddr_wave_bytes = 8196

    def set_to_spec(self):
        self

    def set_to_microbench(self):
        self.base_freq = 1.73 * 1e9
        self.max_freq = 1.73 * 1e9
        self.ddr_max_util=1.0
        self.l2_max_util=1.0
        self.l1_max_util=1.0
        self.compute_max_util=1.0

        self.ddr_bandwidth = 4200 * 1e9
        # L2 = the plateau of the L1-bypassing (ld.global.cg) sweep at 6-38 MiB working sets:
        # 9.14-9.26 TB/s (2026-09-26, median 9.19; older run 9.18), the same value as set_to_ncu
        # and the paper. The former 11164 GB/s is the 1.25-1.5 MiB transition point where LRC
        # coalescing still inflates delivered bandwidth -- neither L2 nor L1.5.
        # L1.5 (inherited l1_5_bandwidth = 12758 GB/s, 96.65 GB/s per SM) stays: TMA multicast
        # with distinct L2-resident data saturates at 12.7-15.9 TB/s for clusters 2-8 (per-SM
        # ingress cap); the 18-21 TB/s of 64-128 KiB sets is full-GPC broadcast, not GEMM-like.
        # microbenchmark on h200
        self.l2_bandwidth = 9164.159310 * 1e9
        self.smem_bandwidth = 27244.7 * 1e9


        self.fp32_cuda_core_flops = 49.47 * 1e12
        self.fp16_cuda_core_flops = 49.417237 * 1e12
        self.fp64_cuda_core_flops = 26.425009 * 1e12
        # wgmma peak 4096 FLOP/clk/SM at the 1.797 GHz clock tag (971.6 TF). Was 927.754 TF = 3912/clk, a microbenchmark
        # that waits on every 8th wgmma with 2 warpgroups and so carries its own bubbles, on top of the model's fill,
        # drain and epilogue (microbenchmark on h200 2026-10-06)
        self.fp16_tensor_flops = 4096 * self.sm_count * 1.797e9
        self.sfu_flops = 4.093340 * 1e12

        self.int8_tensor_flops = self.fp16_tensor_flops * 2
        self.fp8_tensor_flops = self.fp16_tensor_flops * 2

        # launch floor and completion-latency profiles from this GPU's microbenchmarks
        # (tilesight/arch/measured_latency.py); profiles are read by Context(latency_model="arch")
        self.latency_spec = measured_latency.spec('h200')
        self.kernel_launch_s = self.latency_spec["kernel_launch_s"]
        self.sm_clock_tags_hz = dict(self.latency_spec.get("sm_clock_tags_hz") or {})
        return self

    def set_to_ncu(self):
        self.sm_count = 132
        self.base_freq = 1.04 * 1e9 # 1.44 * 1e9 for tensorcore
        self.max_freq = 1.04 * 1e9 # 1.83 * 1e9 #1.98 * 1e9
        self.tensor_cores_per_sm = 4
        self.tensor_core_shape = (8, 4, 16) # M,N.K
        self.tensor_core_flops = 1024
        self.fp32_cores_per_sm = 128
        self.int32_cores_per_sm = 64
        self.ddr_bandwidth = 4800 *1e9
        self.ddr_capacity = 80 * (1024**3)
        self.l2_bandwidth = 9164.159310e9 # 96* self.max_freq * 2 * 32 # no compression, 2 sectors/cycle?, 95???
        # effective L2 (50 MiB physical): the paper's cache modeling fits the H200 L2 hit-rate GT with 40 MB; data read
        # from both L2 partitions starts missing at ~30 MiB (microbenchmark on h200)
        self.l2_capacity = 40 * (1024**2)
        self.sm_sub_partitions = 4
        self.l1_smem_throughput_per_cycle = 128
        self.configurable_smem_capacity = 228 * (1024**1)
        self.register_capacity_per_sm = 256 * (1024**1)
        self.warp_schedulers_per_sm = 4
        self.sfu_cores_per_sm  = 16
        
        # Now calculate the derived properties
        self.fp16_tensor_flops = self.sm_count * self.max_freq * self.tensor_cores_per_sm * self.tensor_core_flops
        self.int8_tensor_flops = self.fp16_tensor_flops * 2 
        
        self.fp32_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2
        self.fp16_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2 * 1
        self.fp64_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2 * 0.5
        self.int32_cuda_core_flops = self.sm_count * self.max_freq * self.int32_cores_per_sm * 2
        self.sfu_flops = self.sm_count * self.max_freq * self.sfu_cores_per_sm
        self.smem_bandwidth = self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle
        self.register_bandwidth = self.sm_count * self.max_freq * self.sm_sub_partitions * 32 * 4

        # 111

        self.ddr_max_util=0.85
        self.l2_max_util=0.9
        self.l1_max_util=0.9
        self.compute_max_util=0.9


        return self

    def get_tensor_core_minimum_ptx(self, bytes = 2):
        if bytes == 2:
            return (8, 8, 16)
        elif bytes == 4:
            return (8, 8, 8)
        elif bytes == 1:
            return (8, 8, 32)
        elif bytes == 0.5:
            return (8, 8, 64)
        else:
            raise ValueError("bytes must be 2, 4, 1, or 0.5")

if __name__ == "__main__":
    arch = H200_SXM()
    arch.set_to_microbench()
    print("fp16_tensor_flops: ", arch.fp16_tensor_flops)
    print("int8_tensor_flops: ", arch.int8_tensor_flops)
    print("fp32_cuda_core_flops: ", arch.fp32_cuda_core_flops)
    print("fp16_cuda_core_flops: ", arch.fp16_cuda_core_flops)
    print("int32_cuda_core_flops: ", arch.int32_cuda_core_flops)
    print("sfu_flops: ", arch.sfu_flops)
    print("smem_bandwidth: ", arch.smem_bandwidth)
    print("register_bandwidth: ", arch.register_bandwidth)

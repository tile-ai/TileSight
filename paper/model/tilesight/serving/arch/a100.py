from tilesight.arch.arch_base import Arch


class A100(Arch):
    def __init__(self):
        super().__init__()  # Call the base class constructor without arguments

        # After calling the base class constructor, set the properties
        self.core = "A100"
        self.sm_count = 108
        self.core_freq = 1.41 * 1e9
        self.base_freq = self.core_freq
        self.max_freq = self.core_freq
        self.tensor_cores_per_sm = 4
        self.tensor_core_shape = (8, 4, 8) # M,N,K
        self.fp32_cores_per_sm = 64
        self.int32_cores_per_sm = 64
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

        self.ddr_transaction_size = 128

        # Calculate the derived properties
        self.update_derived()

        self.ddr_max_util=0.9
        self.l2_max_util=0.9
        self.l1_max_util=0.9
        self.compute_max_util=0.9

        self.support_wgmma = False
        self.support_utcmma = False

    def update_derived(self):

        self.tensor_core_flops = self.tensor_core_shape[0] * self.tensor_core_shape[1] * self.tensor_core_shape[2] * 2
        self.fp16_tensor_flops = self.sm_count * self.max_freq * self.tensor_cores_per_sm * self.tensor_core_flops
        self.fp32_tensor_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2
        self.int8_tensor_flops = self.fp16_tensor_flops * 2
        self.int8_int2_flops = self.fp16_tensor_flops * 4
        self.fp32_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2
        self.fp16_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2 * 4
        self.fp64_cuda_core_flops = self.sm_count * self.max_freq * self.fp32_cores_per_sm * 2 * 0.5
        self.int32_cuda_core_flops = self.sm_count * self.max_freq * self.int32_cores_per_sm * 2
        self.sfu_flops = self.sm_count * self.max_freq * self.sfu_cores_per_sm
        self.smem_bandwidth = self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle * 1
        self.smem_l2_bandwidth = self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle * 1
        self.l2_to_smem_bandwidth = self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle * 0.5
        self.smem_to_l2_bandwidth = self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle * 0.5
        self.smem_register_bandwidth = self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle * 1
        self.register_bandwidth = self.sm_count * self.max_freq * self.sm_sub_partitions * 32 * 4

    def set_to_spec(self):
        self.base_freq = 1.41 * 1e9
        self.max_freq = 1.41 * 1e9
        self.ddr_max_util=1.0
        self.l2_max_util=1.0
        self.l1_max_util=1.0
        self.compute_max_util=1.0

        self.ddr_bandwidth = 1935 * 1e9
        self.fp16_tensor_flops = self.sm_count * self.max_freq * self.tensor_cores_per_sm * self.tensor_core_flops
        self.l2_bandwidth = 5288 * 1e9 * 1.0
        self.l2_capacity = 40 * (1024**2) # effective cap here; A100 with dup

        self.smem_bandwidth = self.sm_count * self.max_freq * self.l1_smem_throughput_per_cycle

        return self

    def set_to_microbench(self):
        # GPU frequency measured via nop: 1409.21 MHz, via fmac: 1386.87 MHz
        self.core_freq = 1.41 * 1e9
        self.base_freq = self.core_freq
        self.max_freq = self.core_freq

        # DRAM bandwidth: read 1654.81 GB/s, write 1692.90 GB/s, copy 1472.93 GB/s
        self.ddr_bandwidth = 1654.812012 * 1e9  # use read bandwidth

        # L2 cache bandwidth: 3234.77 GB/s
        self.l2_bandwidth = 3234.773083 * 1e9

        # Shared memory: measured 111.76 byte/cycle per SM, theoretical 128
        self.l1_smem_throughput_per_cycle = 111.758698
        self.smem_bandwidth = 19491.839844 * 1e9  # whole chip measured

        # FP16 tensor core: measured 298.951 TFLOPS (theoretical 311.87)
        self.fp16_tensor_flops = 298.951 * 1e12

        # FP32 CUDA core: measured 19.017 TFLOPS (theoretical 19.49)
        self.fp32_cuda_core_flops = 19.017181 * 1e12

        return self

    def set_to_ncu(self):

        return self

    def get_tensor_core_minimum_ptx(self, bytes = 2):
        if bytes == 2:
            return (8, 8, 4)
        elif bytes == 4:
            return (8, 8, 4)
        elif bytes == 1:
            return (8, 8, 16)
        elif bytes == 0.5:
            return (8, 8, 32)
        else:
            raise ValueError("bytes must be 2, 4, 1, or 0.5")

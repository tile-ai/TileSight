"""A GEMM on H200 variants with other SM counts, HBM bandwidths, L2 sizes, and power limits.

usage: python examples/custom_hardware.py [M N K]
"""
import sys

import tilesight as sight
from gemm import gemm
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.power import predict

# whole-GPU rates that belong to the SMs: they grow with the number of SMs
PER_SM = ("fp16_tensor_flops", "fp32_cuda_core_flops", "fp16_cuda_core_flops", "sfu_flops", "smem_bandwidth", "register_bandwidth", "l1_5_bandwidth")


def custom(sms=1.0, hbm=1.0, l2=1.0):
    """An H200 with scaled SM count, HBM bandwidth, and L2 capacity."""
    arch = H200_SXM().set_to_microbench()
    arch.sm_count = int(arch.sm_count * sms)
    for name in PER_SM:
        setattr(arch, name, getattr(arch, name) * sms)
    arch.ddr_bandwidth *= hbm
    arch.l2_capacity = int(arch.l2_capacity * l2)
    return arch


def main():
    m, n, k = map(int, sys.argv[1:4]) if len(sys.argv) == 4 else (8192, 8192, 8192)
    program = gemm(m, n, k)
    options, context = sight.Options(cache="fast", ii_mode="resource_ii"), sight.Context(latency_model="arch")
    print("GEMM %d x %d x %d, BF16, maximum clock" % (m, n, k))
    base = None
    for name, change in (("H200", {}), ("1.5x SMs", dict(sms=1.5)), ("0.5x HBM bandwidth", dict(hbm=0.5)), ("4x L2 capacity", dict(l2=4)),
                         ("0.25x HBM bandwidth", dict(hbm=0.25)), ("0.25x HBM, 4x L2", dict(hbm=0.25, l2=4))):
        t = sight.analyze(program, custom(**change), options=options, context=context).launches["main"].kernel_body_s
        base = base or t
        print("  %-22s %9.1f us   speedup %.2f" % (name, 1e6 * t, base / t))

    print("H200 under sustained load, with another power limit")
    for watts in (500, 600, 700, 800):
        p = predict(program, custom(), power_limit_w=watts, data="gaussian", options=options, context=context)
        print("  %4d W                 %9.1f us   SM clock %.0f MHz" % (watts, 1e6 * p.kernel_body_s, p.f_eff_hz / 1e6))


if __name__ == "__main__":
    main()

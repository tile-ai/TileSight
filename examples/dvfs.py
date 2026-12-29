"""Clock and power of a GEMM at the maximum clock, in a short run, and under sustained load.

usage: python examples/dvfs.py [M N K]
"""
import sys

import tilesight as sight
from tilesight import examples
from tilesight.arch.b200 import B200
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.power import predict, predict_run


def main():
    m, n, k = map(int, sys.argv[1:4]) if len(sys.argv) == 4 else (8192, 8192, 8192)
    kw = dict(options=sight.Options(cache="fast"), context=sight.Context(latency_model="arch"))
    print("GEMM %d x %d x %d, BF16, Gaussian data" % (m, n, k))
    for gpu, program in ((H200_SXM, examples.gemm_program(m=m, n=n, k=k, block_n=256, stages=4, dtype="bf16", threads=384)),
                         (B200, examples.gemm_sm100_program(m=m, n=n, k=k, mma_m=128, mma_n=256))):
        arch = gpu().set_to_microbench()
        fixed = sight.analyze(program, arch, **kw)
        run = predict_run(program, arch, launches=10, warmup=5, data="gaussian", **kw)      # starts from an idle GPU
        long = predict(program, arch, data="gaussian", **kw)                                # back to back, for seconds
        print("%s" % type(arch).__name__)
        print("  maximum clock    %7.1f us   %4.0f MHz" % (1e6 * next(iter(fixed.launches.values())).kernel_body_s, arch.max_freq / 1e6))
        print("  10 launches      %7.1f us" % (1e6 * run.mean_s))
        print("  sustained load   %7.1f us   %4.0f MHz   %4.0f W, limited by: %s" % (1e6 * long.kernel_body_s, long.f_eff_hz / 1e6, long.power_w, long.solution.limited_by))
        top = sorted(((w, t) for t, w in long.solution.power.terms().items() if t != "total"), reverse=True)[:4]
        print("  largest terms    " + ", ".join("%s %.0f W" % (t, w) for w, t in top))


if __name__ == "__main__":
    main()

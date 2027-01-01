"""Use your own microbenchmark results: put the measured rates into a GPU description, and predict a GEMM with it.

usage: python examples/calibrated_gpu.py H200|B200 [metrics.csv l2_sweep.csv]
metrics.csv comes from micro_benchmark/run_nvidia.py, l2_sweep.csv from micro_benchmark/l2/l2_capacity.py. Without them, the script reads our results.
"""
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "refined/model"), str(ROOT / "micro_benchmark/l2")]
import tilesight as sight  # noqa: E402
import b200_kernel  # noqa: E402
import gemm  # noqa: E402
from l2_capacity import read_sweep  # noqa: E402
from tilesight.arch.b200 import B200  # noqa: E402
from tilesight.arch.h200_sxm import H200_SXM  # noqa: E402

GPUS = {"H200": (H200_SXM, "wgmma_fp16", gemm.gemm), "B200": (B200, "tcgen05_fp16", lambda m, n, k: b200_kernel.gemm(m, n, k, fused=False))}


def calibrated(gpu, metrics, sweep):
    """The description of ``gpu`` with the measured rates in place of ours."""
    cls, tensor, _ = GPUS[gpu]
    arch, one, dram = cls().set_to_microbench(), {}, defaultdict(list)
    for r in csv.DictReader(open(metrics)):
        if r["benchmark"] == "dram":
            dram[r["name"], r["blocks"]].append(float(r["value"]))
        else:
            one[r["benchmark"] if r["benchmark"].startswith("tmem") else r["name"]] = float(r["value"])
    l2 = read_sweep(sweep)
    arch.ddr_bandwidth = max(st.median(v) for v in dram.values()) * 1e9
    arch.l2_bandwidth = l2["bandwidth_gbs"] * 1e9
    if getattr(arch, "l2_dies", 1) in (None, 1):              # the B200 description has the full L2 of two dies
        arch.l2_capacity = int(l2["capacity_mib"] * 2 ** 20)
    arch.fp16_tensor_flops = one[tensor] * 1e12
    arch.fp32_cuda_core_flops = one["fp32_cuda_tflops"] * 1e12
    arch.sfu_flops = one["sfu_exp2_tops"] * 1e12
    if "tmem_rw" in one:
        arch.tmem_throughput_per_cycle = one["tmem_rw"]
        arch.tmem_bandwidth = arch.sm_count * arch.max_freq * one["tmem_rw"]
    return arch


def main():
    if len(sys.argv) not in (1, 2, 4):
        sys.exit("give both metrics.csv and l2_sweep.csv, or neither\n" + __doc__)
    gpu = sys.argv[1].upper() if len(sys.argv) > 1 else "H200"
    ref = ROOT / "micro_benchmark/reference"
    files = sys.argv[2:4] if len(sys.argv) > 3 else [ref / ("metrics_%s.csv" % gpu.lower()), ROOT / "micro_benchmark/l2/data" / ("l2_bandwidth_%s.csv" % gpu.lower())]
    cls, _, program = GPUS[gpu]
    ours, yours = cls().set_to_microbench(), calibrated(gpu, *files)
    print("%-28s %12s %12s" % (gpu, "built in", "measured"))
    for name, field, unit in (("HBM bandwidth, TB/s", "ddr_bandwidth", 1e12), ("L2 bandwidth, TB/s", "l2_bandwidth", 1e12), ("L2 capacity, MiB", "l2_capacity", 2 ** 20),
                              ("FP16 tensor rate, TFLOP/s", "fp16_tensor_flops", 1e12), ("FP32 rate, TFLOP/s", "fp32_cuda_core_flops", 1e12), ("SFU rate, TOP/s", "sfu_flops", 1e12)):
        print("%-28s %12.1f %12.1f" % (name, getattr(ours, field) / unit, getattr(yours, field) / unit))
    for shape in ((2048, 2048, 2048), (8192, 8192, 8192)):
        kw = dict(options=sight.Options(cache="fast", ii_mode="resource_ii"), context=sight.Context(latency_model="arch"))
        t = [sight.analyze(program(*shape), a, **kw).launches["main"].kernel_body_s * 1e6 for a in (ours, yours)]
        print("%-28s %9.1f us %9.1f us" % ("GEMM %d x %d x %d" % shape, *t))


if __name__ == "__main__":
    main()

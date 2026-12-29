"""Full report of a kernel: time, clock, power, cache hit rates, the cost of each operation, and a timeline.

usage: python examples/report.py [fa3_h200 | fa4_b200 | gemm_h200 | gemm_b200]

Writes to results/report/: NAME.json (all numbers) and NAME.trace.json (timeline: open it in https://ui.perfetto.dev).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "refined/model"))
import tilesight as sight  # noqa: E402
from tilesight.arch.b200 import B200  # noqa: E402
from tilesight.arch.h200_sxm import H200_SXM  # noqa: E402
from tilesight.power import predict  # noqa: E402
from tilesight.tilesight_new_api.program import examples  # noqa: E402

KERNELS = {
    "gemm_h200": (H200_SXM, lambda: examples.gemm_program(m=8192, n=8192, k=4096, block_m=128, block_n=256, stages=4, dtype="bf16", threads=384)),
    "gemm_b200": (B200, lambda: examples.gemm_sm100_program(m=8192, n=8192, k=4096, mma_m=128, mma_n=256)),
    "fa3_h200": (H200_SXM, lambda: examples.fa3_ws_program(batch=1, heads=32, seq_len=8192, head_dim=128)),
    "fa4_b200": (B200, lambda: examples.fa4_sm100_program(
        batch=1, heads=32, seq_len=8192, head_dim=128, kv_stages=3, mapper=lambda extents: examples.sectioned_lpt_order(extents, 8),
        ex2_emu_fraction=examples.fa4_ex2_emu_fraction(128, *examples.fa4_ex2_emu_config(128, causal=True, pack_gqa=False)))),
}


def power_groups(solution):
    """The terms of the power model in five groups, in W."""
    out = dict.fromkeys(("static and leakage", "clock", "tensor cores", "other on-chip work", "HBM"), 0.0)
    for name, watts in solution.power.terms().items():
        if name != "total":
            out["static and leakage" if name in ("static", "leak") else "clock" if name == "clock" else
                "HBM" if name.startswith(("mem_", "hbm_")) else "tensor cores" if "tensor" in name else "other on-chip work"] += watts
    return out


def hit_rates(result):
    """tensor -> (L1.5 hit rate, L2 hit rate) of its loads, and the L2 hit rate of the kernel: 1 - HBM reads / L2 reads."""
    count = {}
    for report in result.cache:
        for a in report.per_access:
            if a.mode == "read" and a.l2_served_rate is not None:
                c = count.setdefault(a.tensor, [0.0, 0.0, 0.0, 0.0])
                for i, x in enumerate((1.0, a.l1_5_hit_rate or 0.0, a.l2_served_rate, a.ddr_miss_rate)):
                    c[i] += a.request_count * x
    rates = {t: (l15 / n, l2 / (l2 + miss) if l2 + miss else 1.0) for t, (n, l15, l2, miss) in count.items()}
    traffic = result.program.traffic_total
    return rates, 1 - traffic.ddr_read_bytes / traffic.l2_read_request_bytes


def report(program, gpu, name, data="gaussian"):
    arch = gpu().set_to_microbench()
    # periodic_best searches the order of the operations in a loop iteration, which the timeline needs
    p = predict(program, arch, data=data, options=sight.Options(cache="fast", ii_mode="periodic_best"), context=sight.Context(latency_model="arch"))
    launch, (rates, l2) = next(iter(p.result.launches.values())), hit_rates(p.result)
    print("%s, sustained load" % name)
    print("  time      %.1f us, %d tiles on %d SMs" % (1e6 * p.kernel_body_s, launch.work_units, launch.active_sms))
    print("  clock     %.0f MHz, limited by: %s" % (p.f_eff_hz / 1e6, p.solution.limited_by))
    print("  power     %.0f W = %s" % (p.power_w, " + ".join("%.0f %s" % (w, g) for g, w in power_groups(p.solution).items())))
    print("  hit rate  L2 %.1f%%  (%s)" % (100 * l2, "; ".join("%s: L1.5 %.0f%%, L2 %.0f%%" % (t, 100 * a, 100 * b) for t, (a, b) in rates.items())))
    print(sight.format_op_table(sight.op_table(p.result)))
    out = ROOT / "results/report"
    out.mkdir(parents=True, exist_ok=True)
    (out / (name + ".json")).write_text(json.dumps(dict(
        kernel=name, gpu=type(arch).__name__, time_us=1e6 * p.kernel_body_s, clock_mhz=p.f_eff_hz / 1e6, limited_by=p.solution.limited_by,
        power_w=p.power_w, power_breakdown_w=power_groups(p.solution), power_terms_w=p.solution.power.terms(),
        l2_hit_rate=l2, hit_rates={t: dict(l1_5=a, l2=b) for t, (a, b) in rates.items()}, operations=sight.op_table(p.result)), indent=1, default=str))
    sight.export_perfetto(p.result, str(out / (name + ".trace.json")))
    print("  written   results/report/%s.json, .trace.json" % name)
    return p


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "fa3_h200"
    if which not in KERNELS:
        sys.exit(__doc__)
    gpu, build = KERNELS[which]
    report(build(), gpu, which)

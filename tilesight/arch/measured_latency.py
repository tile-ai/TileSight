"""Measured latency spec of each GPU: GPU-side launch floor and completion-latency profiles per load protocol.

Every number here comes from microbenchmarks; none is fitted to the timing of an evaluated kernel.
``set_to_microbench()`` of each architecture writes its entry to ``arch.latency_spec`` (a copy) and its
``kernel_launch_s`` to ``arch.kernel_launch_s`` (the launch cost every analysis uses unless
``Options.kernel_launch_s`` is given; 2 us for an arch without a measurement).  The completion-latency profiles
are used when asked to (``Context(latency_model="arch")``); the resolved values enter the analysis digest.

Spec fields:
  kernel_launch_s     GPU-side duration of an empty kernel with one CTA per SM (ncu gpu__time_duration / rocprof
                      dispatch); it is flat from 1 CTA to ~8 x SM on H200, so one value per GPU. set_to_microbench()
                      copies it to arch.kernel_launch_s, which analyses use unless Options.kernel_launch_s is given
  launch_wave_s       record only: extra empty-kernel time per additional wave of one-CTA-per-SM launches
                      (Options.launch_wave_s applies it explicitly)
  cta_dispatch_s      record only: threads per CTA -> CTA dispatch interval, the slope of many-small-CTA empty kernels
                      (Options.cta_dispatch_s applies it explicitly as a lower bound on a body; None: not measured)
  launch_table        the measured empty-kernel points (threads, grid CTAs, microseconds)
  sm_clock_tags_hz    arch parameter -> SM (GPC) clock its throughput microbenchmark ran at (in-kernel clock from
                      nsys GPU metrics); set_to_microbench() copies it to arch.sm_clock_tags_hz, which scales that
                      parameter by f / tag under Context(clock_overrides=(("sm", f),)).  Only SM-clock parameters
                      (tensor, CUDA core, SFU, SMEM); L1.5 / L2 / DRAM do not follow the SM clock on H200
                      (microbenchmark on h200).  Missing: scale from arch.max_freq
  default_protocol    load protocol assumed when a program does not declare one
  protocols           load protocol -> AsyncLatencyModel fields (SM cycles):
                        tma_mbarrier   TMA global->SMEM + mbarrier (Hopper / Blackwell TMA kernels)
                        cp_async_bar   cp.async (LDGSTS) + wait_group + __syncthreads (Ampere-style multistage)
                        buffer_lds     buffer_load -> VGPR -> ds_write -> s_waitcnt + s_barrier (AMD CK)
  measured_on         device the numbers were measured on (differs from the arch for reference-only entries)
"""

import copy

LOAD_PROTOCOLS = ("tma_mbarrier", "cp_async_bar", "buffer_lds")

_H200_TMA = dict(
    arch="h200", load_hit_cycles=418.0, load_miss_cycles=1004.0, load_bytes_per_cycle=112.0, handoff_cycles=53.0,
    handoffs_per_load=2, store_cycles=118.0, store_bytes_per_cycle=32.0, tensor_wait0_overhead=0.10,
    cuda_dep_cycles=4.5, sfu_dep_cycles=18.9,
    source="microbenchmark on h200 (2026-09-26, H200 SXM, CUDA 13.2)")

_B200_TMA = dict(
    arch="b200", load_hit_cycles=410.83, load_miss_cycles=1218.30, load_bytes_per_cycle=127.28, handoff_cycles=53.0,
    handoffs_per_load=2, store_cycles=143.09, store_bytes_per_cycle=31.55, tensor_wait0_overhead=0.5956,
    cuda_dep_cycles=4.49, sfu_dep_cycles=18.88,
    source="microbenchmark on b200 (2026-09-26, B200, CUDA 13.1); tensor scalar is a lossy fit")

# microbenchmark on b6000 section 3.1 / 3.2 (verbatim)
_B6000_TMA = dict(
    arch="b6000", load_hit_cycles=575.0, load_miss_cycles=1195.0, load_bytes_per_cycle=32.0, handoff_cycles=113.5,
    handoffs_per_load=2, store_cycles=127.0, store_bytes_per_cycle=32.0, tensor_wait0_overhead=0.0,
    cuda_dep_cycles=4.5, sfu_dep_cycles=19.9,
    source="microbenchmark on b6000 (2026-09-25, RTX PRO 6000 Blackwell Server, CUDA 13.2, TMA/mbarrier)")
_B6000_CPASYNC = dict(
    arch="b6000", load_hit_cycles=437.4, load_miss_cycles=972.4, load_bytes_per_cycle=31.7, handoff_cycles=28.6,
    handoffs_per_load=1, store_cycles=725.0, store_bytes_per_cycle=28.2, tensor_wait0_overhead=0.0,
    cuda_dep_cycles=4.5, sfu_dep_cycles=19.9,
    source="microbenchmark on b6000 (2026-09-25, RTX PRO 6000 Blackwell Server, CUDA 13.2, cp.async/__syncthreads)")

# microbenchmark on a100_40g "Candidate profile" (verbatim)
_A100_40G_CPASYNC = dict(
    arch="a100_40g", load_hit_cycles=297.93, load_miss_cycles=764.20, load_bytes_per_cycle=60.13, handoff_cycles=121.94,
    handoffs_per_load=0, store_cycles=529.20, store_bytes_per_cycle=29.39, tensor_wait0_overhead=0.00574,
    cuda_dep_cycles=4.63, sfu_dep_cycles=18.74,
    source="microbenchmark on a100_40g; A100-SXM4-40GB")

# microbenchmark on mi210 "Candidate profile and limits" (verbatim)
_MI210_BUFFER_LDS = dict(
    arch="mi210", load_hit_cycles=347.60, load_miss_cycles=1055.35, load_bytes_per_cycle=40.98, handoff_cycles=192.12,
    handoffs_per_load=0, store_cycles=367.50, store_bytes_per_cycle=32.00, tensor_wait0_overhead=0.07826,
    cuda_dep_cycles=5.14, sfu_dep_cycles=16.32,
    source="microbenchmark on mi210")

# microbenchmark on h200 (ncu median of 3 launches, idle GPU)
_H200_LAUNCH = [(128, 1, 1.952), (128, 2, 2.176), (128, 4, 2.176), (128, 8, 1.888), (128, 16, 2.144), (128, 32, 1.952), (128, 66, 2.176), (128, 132, 1.920), (128, 264, 2.144), (128, 528, 1.952), (128, 1056, 2.144), (128, 2112, 2.752), (128, 4224, 3.904), (384, 1, 2.112), (384, 2, 2.080), (384, 4, 1.920), (384, 8, 2.112), (384, 16, 2.080), (384, 32, 2.144), (384, 66, 2.080), (384, 132, 1.920), (384, 264, 2.112), (384, 528, 2.208), (384, 1056, 2.016), (384, 2112, 2.624), (384, 4224, 3.872), (1024, 1, 1.920), (1024, 2, 1.952), (1024, 4, 2.112), (1024, 8, 2.112), (1024, 16, 2.176), (1024, 32, 2.048), (1024, 66, 2.112), (1024, 132, 2.176), (1024, 264, 2.112), (1024, 528, 2.112), (1024, 1056, 2.272), (1024, 2112, 3.232), (1024, 4224, 5.088)]

# microbenchmark on a100_40g (ncu median of 3 launches, idle GPU)
_A100_40G_LAUNCH = [(128, 1, 2.080), (128, 2, 2.432), (128, 4, 2.080), (128, 8, 2.016), (128, 16, 2.080), (128, 32, 2.048), (128, 54, 2.400), (128, 108, 2.048), (128, 216, 2.464), (128, 432, 2.272), (128, 864, 2.816), (128, 1728, 3.616), (128, 3456, 5.472), (384, 1, 2.624), (384, 2, 2.656), (384, 4, 2.272), (384, 8, 1.952), (384, 16, 2.080), (384, 32, 2.368), (384, 54, 2.464), (384, 108, 2.048), (384, 216, 2.080), (384, 432, 2.720), (384, 864, 2.592), (384, 1728, 3.232), (384, 3456, 5.472), (1024, 1, 2.656), (1024, 2, 2.496), (1024, 4, 1.984), (1024, 8, 2.080), (1024, 16, 2.528), (1024, 32, 2.496), (1024, 54, 2.336), (1024, 108, 2.080), (1024, 216, 2.304), (1024, 432, 3.072), (1024, 864, 3.872), (1024, 1728, 5.120), (1024, 3456, 6.336)]

# microbenchmark on b200 (ncu median of 3 launches, idle GPU)
_B200_LAUNCH = [(128, 1, 3.328), (128, 2, 3.168), (128, 4, 3.136), (128, 8, 3.168), (128, 16, 3.424), (128, 32, 3.520), (128, 74, 3.456), (128, 148, 3.424), (128, 296, 3.520), (128, 592, 3.584), (128, 1184, 3.776), (128, 2368, 4.352), (128, 4736, 5.568), (384, 1, 3.136), (384, 2, 3.168), (384, 4, 3.200), (384, 8, 3.136), (384, 16, 3.424), (384, 32, 3.424), (384, 74, 3.488), (384, 148, 3.360), (384, 296, 3.520), (384, 592, 3.584), (384, 1184, 3.744), (384, 2368, 4.384), (384, 4736, 5.632), (1024, 1, 3.200), (1024, 2, 3.232), (1024, 4, 3.232), (1024, 8, 3.168), (1024, 16, 3.488), (1024, 32, 3.488), (1024, 74, 3.520), (1024, 148, 3.552), (1024, 296, 3.584), (1024, 592, 3.872), (1024, 1184, 4.384), (1024, 2368, 5.440), (1024, 4736, 7.552)]

SPECS = {
    # launch: grid = 132 (one CTA per SM), median over T = 128/384/1024 (1.920/1.920/2.176 us); the flat region
    # 1 .. 8 x 132 CTAs spans 1.89-2.27 us. per wave: 132 -> 512 CTAs with 160 KiB smem 2.240 -> 2.304 us over
    # 2.88 waves; dispatch: slope between 2112 and 4224 CTAs
    "h200": {"kernel_launch_s": 1.920e-6, "launch_wave_s": 0.022e-6,
             "cta_dispatch_s": {128: 0.545e-9, 384: 0.591e-9, 1024: 0.879e-9}, "launch_table": _H200_LAUNCH,
             "default_protocol": "tma_mbarrier", "protocols": {"tma_mbarrier": _H200_TMA}, "measured_on": "H200 SXM",
             # tensor: 4096 FLOP/clk/SM at 1.797 GHz = 971.6 TF (until 2026-10-08 927.754 TF = 3912/clk, dvfs/README.md;
             # the tag is the in-kernel clock of that arch run); CUDA core / SFU re-measured within
             # 1% of the arch values at the 1.98 GHz boost clock ; smem assumed
             # fp8 / int8 tensor are 2 x fp16_tensor_flops in set_to_microbench(), so they carry its tag
             "sm_clock_tags_hz": {"fp16_tensor_flops": 1.797e9, "fp8_tensor_flops": 1.797e9,
                                  "int8_tensor_flops": 1.797e9, "fp32_cuda_core_flops": 1.98e9, "sfu_flops": 1.98e9,
                                  "smem_bandwidth": 1.98e9}},
    # microbenchmark on b200 (2026-09-28, ncu --clock-control none, idle GPU; replaces the four
    # points of b200/latency/README.md, 3.552 / 0.260 us): launch: grid = 148, median over T = 128/384/1024
    # (3.424/3.360/3.552 us); 1 .. 4 x 148 CTAs spans 3.14-3.87 us. per wave: least-squares slope over 148 x {1, 2, 4, 8,
    # 16} CTAs with 160 KiB dynamic smem (one CTA per SM), median over T (0.202/0.216/0.267 us); dispatch: slope
    # between 2368 and 4736 CTAs (rules: launch/analyze_launch.py, committed before the sweep)
    "b200": {"kernel_launch_s": 3.424e-6, "launch_wave_s": 0.216e-6,
             "cta_dispatch_s": {128: 0.514e-9, 384: 0.527e-9, 1024: 0.892e-9}, "launch_table": _B200_LAUNCH,
             "default_protocol": "tma_mbarrier", "protocols": {"tma_mbarrier": _B200_TMA}, "measured_on": "B200",
             # microbenchmark on b200 (in-kernel nsys GPC clock):
             # tensor: 2184.91 TF = 8139 FLOP/clk/SM (inline tcgen05, 2 CTA/SM) at 1.814 GHz (it ran at 1.849 GHz,
             # 2221 TF); fp32 CUDA core re-measured 1.1% below the arch value at 1.963 GHz; SFU (16/clk x 1.8 GHz) and
             # SMEM (128 B/clk x 1.965 GHz) are arch formulas whose per-cycle rate was not reproduced (14.9 /clk,
             # 111.9 B/clk; dvfs/README.md): tagged at the clock of the formula, not re-verified.  A bare
             # ex2.approx.ftz.f32 stream does reach 16.0 /clk/SM at 1.965 GHz (b200/detailed/ex2_emu/README.md,
             # 2026-09-28).  fp8 tensor is 2 x fp16_tensor_flops in set_to_microbench(), so it carries its tag
             "sm_clock_tags_hz": {"fp16_tensor_flops": 1.814e9, "fp8_tensor_flops": 1.814e9,
                                  "fp32_cuda_core_flops": 1.963e9, "sfu_flops": 1.8e9, "smem_bandwidth": 1.965e9}},
    # microbenchmark on b6000: 1 CTA 1.47; 188 x 384 1.57; 752 x 96 KiB (4 waves) 2.27 us
    "b6000": {"kernel_launch_s": 1.57e-6, "launch_wave_s": 0.233e-6, "cta_dispatch_s": None,
              "launch_table": [(384, 1, 1.47), (384, 188, 1.57), (384, 752, 2.27)],
              "default_protocol": "cp_async_bar",
              "protocols": {"tma_mbarrier": _B6000_TMA, "cp_async_bar": _B6000_CPASYNC},
              "measured_on": "RTX PRO 6000 Blackwell Server Edition"},
    # microbenchmark on a100_40g (2026-09-28, ncu --clock-control none, idle GPU; replaces the
    # four points of a100_40g/latency/README.md): launch: grid = 108, median over T = 128/384/1024 (2.048/2.048/2.080
    # us); 1 .. 2 x 108 CTAs spans 1.95-2.66 us, about 2.8 k SM cycles at the 1.06-1.40 GHz of the card after idle
    # (post hoc). per wave: least-squares slope over 108 x {1, 2, 4, 8, 16} CTAs with 160 KiB dynamic smem (one CTA
    # per SM), median over T (0.178/0.288/0.231 us); dispatch: slope between 1728 and 3456 CTAs. another GPU: replication
    # : 2.592 us, 0.235 us per wave, dispatch 0.444/0.370/1.222 ns
    "a100_40g": {"kernel_launch_s": 2.048e-6, "launch_wave_s": 0.231e-6,
                 "cta_dispatch_s": {128: 1.074e-9, 384: 1.296e-9, 1024: 0.704e-9}, "launch_table": _A100_40G_LAUNCH,
                 "default_protocol": "cp_async_bar", "protocols": {"cp_async_bar": _A100_40G_CPASYNC},
                 "measured_on": "A100-SXM4-40GB",
                 # microbenchmark on a100_40g 
                 # nsys ga100 in-kernel GPC clock): the per-cycle values measured today reproduce the arch tensor
                 # (300.238 TF = 1972 FLOP/clk/SM, WMMA source benchmark), fp32 CUDA core and SFU numbers at
                 # 1.412-1.419 GHz, i.e. at the 1410 MHz maximum clock; smem (19491 GB/s) is 128 B/clk x 108 x 1.41 GHz
                 # by construction and not re-verified (the source benchmark measures 112.2 B/clk/SM)
                 "sm_clock_tags_hz": {"fp16_tensor_flops": 1.41e9, "fp32_cuda_core_flops": 1.41e9, "sfu_flops": 1.41e9,
                                      "smem_bandwidth": 1.41e9}},
    # the paper's A100 is the 80GB card; the SM (GA100) is the same, so its cycles are used as a labelled reference
    "a100": {"kernel_launch_s": 2.304e-6, "launch_wave_s": 0.163e-6, "cta_dispatch_s": None,
             "launch_table": [(128, 1, 2.336), (256, 108, 2.304), (256, 108, 2.176), (256, 512, 2.784)],
             "default_protocol": "cp_async_bar", "protocols": {"cp_async_bar": _A100_40G_CPASYNC},
             "measured_on": "A100-SXM4-40GB (reference for the 80GB card: DRAM latency and DVFS not measured)"},
    # microbenchmark on mi210 (2026-09-28, rocprofv3 --kernel-trace dispatch End - Start, 160 ns
    # timestamp grain, median of 3 launches per fresh process on idle GPU; replaces the 3 points of
    # mi210/latency/README.md, 0.800 us measured right after an L2-flush kernel; post hoc the gap is the kernarg read:
    # that kernel never reads its arguments, an empty kernel that does costs +1.4 us with the default host-memory
    # kernarg segment (0.96 us with HIP_FORCE_DEV_KERNARG=1), +0.8 us more after >= 50 ms idle; value unchanged):
    # launch: grid = 104, median over T = 256/1024 (2.240/2.400 us); 1 .. 2 x 104 workgroups spans 2.08-2.72 us.
    # per wave: least-squares slope over 104 x {1, 2, 4, 8, 16} workgroups with 64 KiB dynamic LDS (one per CU),
    # median over T (0.217/0.540 us); dispatch: slope between 1664 and 3328 workgroups (grows with waves per
    # workgroup: ~0.29-0.36 ns per wave). launch_table
    "mi210": {"kernel_launch_s": 2.320e-6, "launch_wave_s": 0.378e-6,
              "cta_dispatch_s": {256: 1.442e-9, 1024: 4.712e-9},
              "launch_table": [(256, 1, 2.080), (256, 2, 2.240), (256, 4, 2.240), (256, 8, 2.240), (256, 16, 2.560),
                               (256, 32, 2.240), (256, 52, 2.080), (256, 104, 2.240), (256, 208, 2.240),
                               (256, 416, 2.400), (256, 832, 2.720), (256, 1664, 3.520), (256, 3328, 5.920),
                               (1024, 1, 2.240), (1024, 2, 2.240), (1024, 4, 2.080), (1024, 8, 2.080), (1024, 16, 2.400),
                               (1024, 32, 2.400), (1024, 52, 2.240), (1024, 104, 2.400), (1024, 208, 2.720),
                               (1024, 416, 4.480), (1024, 832, 6.080), (1024, 1664, 10.080), (1024, 3328, 17.920)],
              "default_protocol": "buffer_lds", "protocols": {"buffer_lds": _MI210_BUFFER_LDS}, "measured_on": "MI210",
              # in-kernel SCLK (s_memtime / s_memrealtime at 25 MHz) of each arch microbenchmark, re-run 2026-09-28 on
              # (microbenchmark on mi210); tag
              # = arch value / (in-kernel per-cycle rate x 104 CU).  tensor: the arch run's own s_memtime cycles / event
              # time (1618.8 MHz; today 1617.9); fp32 / fp16 CUDA core reproduced within 1%; smem: the arch value is
              # 78.57 B/clk x 104 x 1.7 GHz by construction.  sfu (arch 5% below today's program, cold-launch timing)
              # and l2 (source of 4796.85 GB/s not found) are not re-verified.  L2 follows SCLK on MI210
              # (dvfs/domain_probe: 31.8 vs 31.7 B/clk/CU at 1519 vs 1301 MHz), unlike H200.
              # 2026-10-12: normalize DVFS to the measured 32.837 B/clk/CU; retain the historical bandwidth
              # only for no-override runs. Its equivalent reference clock below replaces the old 1.595 GHz
              # placeholder (the provenance of the historical 4796.85 GB/s remains unresolved).
              # ArchView uses mi210.l2_freq and l2_clock_domain="sm"; HBM stays independent.
              # int8 tensor = fp16_tensor_flops in set_to_microbench(), so it carries its tag
              "sm_clock_tags_hz": {"fp16_tensor_flops": 1.619e9, "int8_tensor_flops": 1.619e9,
                                   "fp32_cuda_core_flops": 1.481e9,
                                   "fp16_cuda_core_flops": 1.589e9, "sfu_flops": 1.477e9, "smem_bandwidth": 1.700e9,
                                   "l2_bandwidth": 4796.85e9 / (32.837 * 104)}},
}


def cta_dispatch_interval(spec_entry, threads):
    """Seconds per CTA for ``threads``-thread CTAs: linear in threads between measured points, clamped at the ends."""

    table = spec_entry.get("cta_dispatch_s")
    if not table:
        return 0.0
    points = sorted(table.items())
    if threads <= points[0][0]:
        return points[0][1]
    for (t0, s0), (t1, s1) in zip(points, points[1:]):
        if threads <= t1:
            return s0 + (s1 - s0) * (threads - t0) / (t1 - t0)
    return points[-1][1]


def launch_cost_s(arch, explicit=None):
    """The fixed launch cost every entry point applies: ``explicit`` when given, else ``arch.kernel_launch_s``
    (the measured empty-kernel value after ``set_to_microbench()`` of a measured GPU; 2 us otherwise)."""

    if explicit is not None:
        return float(explicit)
    return float(getattr(arch, "kernel_launch_s", 2.0e-6))


def spec(key):
    """A copy of one GPU's measured latency spec (``set_to_microbench()`` stores it as ``arch.latency_spec``)."""

    return copy.deepcopy(SPECS[key])


__all__ = ["LOAD_PROTOCOLS", "SPECS", "cta_dispatch_interval", "launch_cost_s", "spec"]

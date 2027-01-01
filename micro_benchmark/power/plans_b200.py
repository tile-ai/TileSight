"""What is special on the B200: the tensor kernels (tcgen05) of power_bench_b200.cu, their event counts, and the plans. Used by run_powerbench.py."""
GIB, MIB = 1 << 30, 1 << 20
NSM = 148
TC_SMEM = 192 * 1024 + 1024                      # operand sets + 1 KiB alignment slack
TC_SMEM_LOADER = 96 * 1024 + 128 * 1024 + 1024   # operand sets + TMA ring + slack
KIND = dict(tc_f16=20, tc_bf16=21, tc_f16h=22, tc_fp8=23, tc_f16h_n128=24, tc_f16h_m64=25,
            tc2_f16h=26, tc2_f16h_m128=27, tc2_f16h_n128=28, tc2_f16h_sq128=29, tc2_bf16=30, tc2_fp8=31)
# tcgen05 kinds: (operand dtype, fp16 accumulator, M, N, cta_group); M = rows of the whole pair when cta_group = 2
TC = dict(tc_f16=("fp16", 0, 128, 256, 1), tc_bf16=("bf16", 0, 128, 256, 1), tc_f16h=("fp16", 1, 128, 256, 1),
          tc_fp8=("e4m3", 0, 128, 256, 1), tc_f16h_n128=("fp16", 1, 128, 128, 1), tc_f16h_m64=("fp16", 1, 64, 128, 1),
          tc2_f16h=("fp16", 1, 256, 256, 2), tc2_f16h_m128=("fp16", 1, 128, 256, 2),
          tc2_f16h_n128=("fp16", 1, 256, 128, 2), tc2_f16h_sq128=("fp16", 1, 128, 128, 2),
          tc2_bf16=("bf16", 0, 256, 256, 2), tc2_fp8=("e4m3", 0, 256, 256, 2))
POOL_DTYPE = {k: v[0] for k, v in TC.items()}
KIND_DEFAULTS = {k: (64, TC_SMEM, 500) for k in TC}             # threads, shared memory, iterations to start from
TC_MAIN = "tc2_f16h"                                            # the instruction of the measured GEMMs: 2 SMs, fp16 operands, fp16 accumulator
MAIN, PROBE_SMS = TC_MAIN, 74                                   # the kernel that heats the chip, and the SMs of the thermal probe
PAIRS = tuple(k for k, v in TC.items() if v[4] == 2)            # kernels that use two SMs together


def tensor_events(kind, iters, n_sm):
    dt, acc16, m, n, cg = TC[kind]
    k, width = (32, 1) if dt == "e4m3" else (16, 2)
    n_mma = 4.0 * iters * (n_sm // cg)                          # one issuing CTA per pair, 4 MMAs per iteration
    key = {"fp16": "fp16_tensor_flops", "bf16": "bf16_tensor_flops", "e4m3": "fp8_tensor_flops"}[dt]
    return {key: n_mma * 2.0 * m * n * k, "smem_read_bytes": n_mma * (m + n) * k * width}      # operand reads (both CTAs of a pair)


def loader(path, smem):
    """a warp streams the working set with bulk copies -> threads, shared memory, TMA or not"""
    if path != "tma":
        raise ValueError("the tcgen05 kernels have the TMA loader only")
    return 64, TC_SMEM_LOADER, 1


# ------------------------------------------------------------------ plans
def plan_smoke():
    return [dict(kind=k, pattern=p, n_sm=NSM, ws_bytes=ws, seconds=2.0)
            for k, p, ws in [("sleep", "zero", 0), ("ffma", "gaussian", 0), ("sfu", "gaussian", 0),
                             ("lds", "randbits", 0), ("gld", "randbits", 16 * MIB), ("gld", "randbits", 4 * GIB),
                             ("gst", "randbits", 4 * GIB), (TC_MAIN, "gaussian", 0), (TC_MAIN, "zero", 0)]]


def plan_calib():
    """B200 calibration: the H200 calib plan with tcgen05 in place of
    wgmma. tcgen05 gap = ~ns of nanosleep after every 4-MMA block (drained); other kinds: spin cycles after `chunk`
    iterations. SM counts are even (2-SM kinds)."""
    P = []
    for p in ("zero", "gaussian", "smallint4"):
        for n in (8, 18, 38, 56, 74, 92, 110, 130, 148):
            P.append(dict(kind=TC_MAIN, pattern=p, n_sm=n))
    for p in ("const", "smallint2", "uniform", "sparse50", "sparse90"):
        for n in (74, 148):
            P.append(dict(kind=TC_MAIN, pattern=p, n_sm=n))
    for p in ("zero", "gaussian"):
        for gap in (200, 500, 1000, 2000):                         # duty-cycle sweep at all SMs
            P.append(dict(kind=TC_MAIN, pattern=p, n_sm=NSM, gap=gap))
        for kind in ("tc_f16", "tc_bf16", "tc_f16h", "tc_fp8", "tc_f16h_n128", "tc_f16h_m64", "tc2_f16h_m128",
                     "tc2_f16h_n128", "tc2_f16h_sq128", "tc2_bf16", "tc2_fp8"):
            for n in (74, 148):
                P.append(dict(kind=kind, pattern=p, n_sm=n))
    for kind in ("tc_f16h", "tc2_bf16"):
        P.append(dict(kind=kind, pattern="smallint4", n_sm=NSM))
    # tensor + TMA producer (a GEMM's two streams): deep power-capped states for the low end of the V-f curve
    for p in ("gaussian", "smallint4", "zero"):
        for ws in (1 * MIB, 16 * MIB, 4 * GIB):
            for g2 in ((0, 400) if p == "gaussian" else (0,)):
                P.append(dict(kind=TC_MAIN, pattern=p, n_sm=NSM, ws_bytes=ws, gap2=g2, loader="tma"))
    for ws in (16 * MIB, 4 * GIB):
        for n in (74, 110):
            P.append(dict(kind=TC_MAIN, pattern="gaussian", n_sm=n, ws_bytes=ws, loader="tma"))
    P.append(dict(kind="tc_f16h", pattern="gaussian", n_sm=NSM, ws_bytes=16 * MIB, loader="tma"))
    for p in ("zero", "gaussian"):
        for n in (18, 38, 74, 110, 148):
            P.append(dict(kind="ffma", pattern=p, n_sm=n))
    for p in ("zero", "randbits"):
        for n in (38, 74, 148):
            P.append(dict(kind="lds", pattern=p, n_sm=n))
        for ws in (1 * MIB, 4 * MIB, 16 * MIB):
            for n in (38, 148):
                P.append(dict(kind="gld", pattern=p, n_sm=n, ws_bytes=ws))
        for n in (8, 18, 38, 74, 148):
            P.append(dict(kind="gld", pattern=p, n_sm=n, ws_bytes=4 * GIB))
        for n in (18, 74, 148):
            P.append(dict(kind="gst", pattern=p, n_sm=n, ws_bytes=4 * GIB))
        P.append(dict(kind="gcopy", pattern=p, n_sm=NSM, ws_bytes=4 * GIB))
    for p in ("randbits", "zero"):                                # TMA bulk loads (the GEMM producer path)
        for ws in (1 * MIB, 4 * MIB, 16 * MIB):
            for n in (38, 148):
                P.append(dict(kind="tma", pattern=p, n_sm=n, ws_bytes=ws))
        for n in (18, 38, 74, 148):
            P.append(dict(kind="tma", pattern=p, n_sm=n, ws_bytes=4 * GIB))
    for p, ws in (("gaussian", 4 * GIB), ("gaussian", 16 * MIB), ("smallint4", 4 * GIB), ("smallint4", 16 * MIB),
                  ("gaussian_fp16", 4 * GIB), ("gaussian_fp16", 16 * MIB)):
        P.append(dict(kind="tma", pattern=p, n_sm=NSM, ws_bytes=ws))
    for n in (38, 148):
        P.append(dict(kind="sleep", pattern="zero", n_sm=n))
        P.append(dict(kind="spin", pattern="zero", n_sm=n))
    return P


def plan_cuda():
    """CUDA-core op classes: FADD, FMNMX, F2FP (ALU), SFU, shared-memory stores, at two SM counts."""
    P = []
    for kind in ("fadd", "fmnmx", "f2fp", "sfu", "ffma"):
        for n in (74, 148):
            P.append(dict(kind=kind, pattern="gaussian", n_sm=n))
    for kind in ("fmnmx", "f2fp", "fadd"):
        P.append(dict(kind=kind, pattern="zero", n_sm=NSM))
    for p in ("randbits", "zero"):
        for n in (74, 148):
            P.append(dict(kind="sts", pattern=p, n_sm=n))
    for gap in (64, 256, 1024):
        P.append(dict(kind="ffma", pattern="gaussian", n_sm=NSM, gap=gap, chunk=1))
    return P


def plan_repeat():
    """Repeats of key rows (run-to-run and drift), after the calib plan."""
    P = []
    for _ in range(2):
        P.append(dict(kind=TC_MAIN, pattern="gaussian", n_sm=NSM))
        P.append(dict(kind=TC_MAIN, pattern="zero", n_sm=NSM))
        P.append(dict(kind=TC_MAIN, pattern="smallint4", n_sm=NSM))
        P.append(dict(kind="gld", pattern="randbits", n_sm=NSM, ws_bytes=4 * GIB))
        P.append(dict(kind="tma", pattern="randbits", n_sm=NSM, ws_bytes=4 * GIB))
        P.append(dict(kind=TC_MAIN, pattern="gaussian", n_sm=NSM, ws_bytes=4 * GIB, loader="tma"))
    return P


def plan_supp():
    """The default fill of the CUTLASS 4.8 profiler for f16 (uniform integers in [-3, 3], device_context.cu): the data
    class of the default fill of the CUTLASS profiler."""
    P = []
    for n in (38, 74, 110, 148):
        P.append(dict(kind=TC_MAIN, pattern="smallint3", n_sm=n))
    for kind in ("tc2_f16h_m128", "tc_f16h"):
        P.append(dict(kind=kind, pattern="smallint3", n_sm=NSM))
    for ws in (1 * MIB, 16 * MIB, 4 * GIB):
        P.append(dict(kind=TC_MAIN, pattern="smallint3", n_sm=NSM, ws_bytes=ws, loader="tma"))
    for ws in (16 * MIB, 4 * GIB):
        P.append(dict(kind="tma", pattern="smallint3_fp16", n_sm=NSM, ws_bytes=ws))
        P.append(dict(kind="tma", pattern="gaussian_fp16", n_sm=74, ws_bytes=ws))
    return P


def plan_l15():
    """TMA loads served by the L1.5: the "broadcast" pattern (gap2 = 1:
    every CTA reads the same chunk sequence), working sets 1 / 4 / 16 MiB, three SM counts, two data classes."""
    P = []
    for p in ("randbits", "zero"):
        for ws in (1 * MIB, 4 * MIB, 16 * MIB):
            for n in (38, 74, 148):
                P.append(dict(kind="tma", pattern=p, n_sm=n, ws_bytes=ws, gap2=1))
    return P


def plan_vf():
    """Low end of the V-f curve and per-card anchors: the calib plan had 7 capped
    points below NVML 1.4 GHz, where the large GEMMs run (1.05-1.35 GHz). tcgen05 (gaussian / smallint3) plus the TMA
    producer streaming DRAM (4 GiB) or L2 (64 MiB), throttled by gap2 (spin cycles per copy) and by the SM count, so
    the cap lands at clocks from ~0.9 to ~1.5 GHz; plus the anchors a per-card fit needs (tensor alone, zero data,
    DRAM stream alone)."""
    P = []
    for g2 in (0, 50, 100, 150, 200, 300, 400, 600, 1000, 2000):
        P.append(dict(kind=TC_MAIN, pattern="gaussian", n_sm=NSM, ws_bytes=4 * GIB, gap2=g2, loader="tma"))
    for g2 in (0, 200, 400, 1000):
        P.append(dict(kind=TC_MAIN, pattern="smallint3", n_sm=NSM, ws_bytes=4 * GIB, gap2=g2, loader="tma"))
    for n in (128, 110, 92):
        P.append(dict(kind=TC_MAIN, pattern="gaussian", n_sm=n, ws_bytes=4 * GIB, loader="tma"))
    for g2 in (0, 200):
        P.append(dict(kind=TC_MAIN, pattern="gaussian", n_sm=NSM, ws_bytes=64 * MIB, gap2=g2, loader="tma"))
    for p in ("gaussian", "zero", "smallint3"):
        P.append(dict(kind=TC_MAIN, pattern=p, n_sm=NSM))
    for n in (74, 148):
        P.append(dict(kind="tma", pattern="randbits", n_sm=n, ws_bytes=4 * GIB))
    P.append(dict(kind="ffma", pattern="gaussian", n_sm=NSM))
    return P


PLANS = dict(smoke=plan_smoke, calib=plan_calib, cuda=plan_cuda, repeat=plan_repeat, supp=plan_supp, l15=plan_l15, vf=plan_vf)

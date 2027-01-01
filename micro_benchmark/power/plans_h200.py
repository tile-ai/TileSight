"""What is special on the H200: the tensor kernels (wgmma) of power_bench_h200.cu, their event counts, and the plans. Used by run_powerbench.py."""
GIB, MIB = 1 << 30, 1 << 20
WG_SMEM = 192 * 1024
KIND = dict(wgmma256=8, wgmma128=9, wgmma_fp8=10, wgmma_f16=12)
POOL_DTYPE = dict(wgmma256="bf16", wgmma128="bf16", wgmma_fp8="e4m3", wgmma_f16="fp16")
KIND_DEFAULTS = {k: (256, WG_SMEM, 500) for k in KIND}         # threads, shared memory, iterations to start from
MAIN, PROBE_SMS = "wgmma256", 66                                # the kernel that heats the chip, and the SMs of the thermal probe
PAIRS = ()                                                      # kernels that use two SMs together


def tensor_events(kind, iters, n_sm):
    n_wgmma = 2.0 * 4 * iters * n_sm                            # two warpgroups x 4 wgmmas per iteration
    flop = {"wgmma256": 2 * 64 * 256 * 16, "wgmma128": 2 * 64 * 128 * 16, "wgmma_fp8": 2 * 64 * 256 * 32, "wgmma_f16": 2 * 64 * 256 * 16}[kind]
    smem = {"wgmma256": 2048 + 8192, "wgmma128": 2048 + 4096, "wgmma_fp8": 2048 + 8192, "wgmma_f16": 2048 + 8192}[kind]
    return {"fp8_tensor_flops" if kind == "wgmma_fp8" else "bf16_tensor_flops": n_wgmma * flop, "smem_read_bytes": n_wgmma * smem}


def loader(path, smem):
    """a third warpgroup streams the working set, with ld.global (lsu) or bulk copies (tma) -> threads, shared memory, TMA or not"""
    return 384, 8 * 12288 + 8 * 16384 if path == "tma" else smem, int(path == "tma")


# ------------------------------------------------------------------ plans
def plan_smoke():
    return [dict(kind=k, pattern=p, n_sm=132, ws_bytes=ws, seconds=2.0)
            for k, p, ws in [("sleep", "zero", 0), ("ffma", "gaussian", 0), ("sfu", "gaussian", 0),
                             ("lds", "randbits", 0), ("gld", "randbits", 16 * MIB), ("gld", "randbits", 4 * GIB),
                             ("gst", "randbits", 4 * GIB), ("wgmma256", "gaussian", 0), ("wgmma256", "zero", 0)]]


def plan_calib():
    """Single-class sweeps from below the power cap to above it, plus wgmma + loader mixes.
    wgmma gap = ~ns of nanosleep after every 4-wgmma block; other kinds: spin cycles after `chunk` iterations."""
    P = []
    for p in ("zero", "gaussian"):
        for n in (8, 16, 33, 49, 66, 82, 99, 115, 132):
            P.append(dict(kind="wgmma256", pattern=p, n_sm=n))
    for p in ("const", "smallint2", "smallint4", "uniform", "sparse50", "sparse90"):
        for n in (66, 132):
            P.append(dict(kind="wgmma256", pattern=p, n_sm=n))
    for p in ("zero", "gaussian"):
        for gap in (200, 500, 1000, 2000):                         # duty-cycle sweep at all SMs
            P.append(dict(kind="wgmma256", pattern=p, n_sm=132, gap=gap))
        for n in (66, 132):
            P.append(dict(kind="wgmma128", pattern=p, n_sm=n))
            P.append(dict(kind="wgmma_fp8", pattern=p, n_sm=n))
    for p, ws in (("gaussian", 16 * MIB), ("gaussian", 4 * GIB), ("zero", 16 * MIB), ("zero", 4 * GIB)):
        for g2 in ((0, 300, 1500) if p == "gaussian" else (0,)):
            P.append(dict(kind="wgmma256", pattern=p, n_sm=132, ws_bytes=ws, gap2=g2))
        P.append(dict(kind="wgmma256", pattern=p, n_sm=66, ws_bytes=ws))
    for p in ("zero", "gaussian"):
        for n in (16, 33, 66, 99, 132):
            P.append(dict(kind="ffma", pattern=p, n_sm=n))
    for n in (66, 132):
        P.append(dict(kind="sfu", pattern="gaussian", n_sm=n))
    for p in ("zero", "randbits"):
        for n in (33, 66, 132):
            P.append(dict(kind="lds", pattern=p, n_sm=n))
        for ws in (1 * MIB, 4 * MIB, 16 * MIB):
            for n in (33, 132):
                P.append(dict(kind="gld", pattern=p, n_sm=n, ws_bytes=ws))
        for n in (8, 16, 33, 66, 132):
            P.append(dict(kind="gld", pattern=p, n_sm=n, ws_bytes=4 * GIB))
        for n in (16, 66, 132):
            P.append(dict(kind="gst", pattern=p, n_sm=n, ws_bytes=4 * GIB))
        P.append(dict(kind="gcopy", pattern=p, n_sm=132, ws_bytes=4 * GIB))
    for p in ("randbits", "zero"):                                # TMA bulk loads (the GEMM producer path)
        for ws in (1 * MIB, 4 * MIB, 16 * MIB):
            for n in (33, 132):
                P.append(dict(kind="tma", pattern=p, n_sm=n, ws_bytes=ws))
        for n in (16, 33, 66, 132):
            P.append(dict(kind="tma", pattern=p, n_sm=n, ws_bytes=4 * GIB))
    P.append(dict(kind="gld", pattern="gaussian", n_sm=132, ws_bytes=4 * GIB))   # bf16 gaussian data in DRAM
    P.append(dict(kind="gld", pattern="gaussian", n_sm=132, ws_bytes=16 * MIB))
    for n in (33, 132):
        P.append(dict(kind="sleep", pattern="zero", n_sm=n))
        P.append(dict(kind="spin", pattern="zero", n_sm=n))
    return P


def plan_supp():
    """Second sweep: fp16 operands, the CUTLASS default fill (integers in [-4, 4]) over SM counts, repeats of
    key rows, and a finer tensor duty-cycle scan."""
    P = []
    for p in ("gaussian", "zero", "smallint4"):
        for n in (66, 132):
            P.append(dict(kind="wgmma_f16", pattern=p, n_sm=n))
    for p in ("smallint4", "smallint2", "uniform", "const"):
        for n in (33, 99, 115):
            P.append(dict(kind="wgmma256", pattern=p, n_sm=n))
    for _ in range(2):
        P.append(dict(kind="wgmma256", pattern="gaussian", n_sm=132))
        P.append(dict(kind="wgmma256", pattern="zero", n_sm=132))
        P.append(dict(kind="gld", pattern="randbits", n_sm=132, ws_bytes=4 * GIB))
        P.append(dict(kind="tma", pattern="randbits", n_sm=132, ws_bytes=4 * GIB))
    for gap in (50, 100, 300, 700, 1500, 3000, 5000):
        P.append(dict(kind="wgmma256", pattern="zero", n_sm=132, gap=gap))
    for gap in (64, 256, 1024):
        P.append(dict(kind="ffma", pattern="gaussian", n_sm=132, gap=gap, chunk=1))
    for p, ws in (("gaussian", 16 * MIB), ("gaussian", 4 * GIB)):
        for n in (99, 115):
            P.append(dict(kind="wgmma256", pattern=p, n_sm=n, ws_bytes=ws))
    for ws in (16 * MIB, 4 * GIB):
        P.append(dict(kind="tma", pattern="gaussian", n_sm=132, ws_bytes=ws))
    return P


def plan_supp2():
    """Deep power-capped states (wgmma + TMA loader, as a GEMM producer) for the low end of the V-f curve, and the
    memory-side data factors of the GT data classes (CUTLASS default fill, fp16 gaussian)."""
    P = []
    for kind, p in (("wgmma256", "gaussian"), ("wgmma_f16", "gaussian"), ("wgmma256", "smallint4"), ("wgmma256", "uniform")):
        for ws in (1 * MIB, 16 * MIB, 4 * GIB):
            for g2 in (0, 400):
                if p in ("smallint4", "uniform") and g2:
                    continue
                P.append(dict(kind=kind, pattern=p, n_sm=132, ws_bytes=ws, gap2=g2, loader="tma"))
    for ws in (16 * MIB,):
        for n in (66, 99):
            P.append(dict(kind="wgmma256", pattern="gaussian", n_sm=n, ws_bytes=ws, loader="tma"))
    for p in ("smallint4", "gaussian_fp16"):
        for kind, ws in (("gld", 16 * MIB), ("gld", 4 * GIB), ("tma", 16 * MIB), ("tma", 4 * GIB)):
            P.append(dict(kind=kind, pattern=p, n_sm=132, ws_bytes=ws))
    return P


def plan_cuda():
    """CUDA-core op classes the first sweeps left unidentified: FADD (control of the ex2 kernel), FMNMX and F2FP
    (ALU pipe), shared-memory stores, at two SM counts, gaussian (and zero) data."""
    P = []
    for kind in ("fadd", "fmnmx", "f2fp", "sfu", "ffma"):
        for n in (66, 132):
            P.append(dict(kind=kind, pattern="gaussian", n_sm=n))
    for kind in ("fmnmx", "f2fp", "fadd"):
        P.append(dict(kind=kind, pattern="zero", n_sm=132))
    for p in ("randbits", "zero"):
        for n in (66, 132):
            P.append(dict(kind="sts", pattern=p, n_sm=n))
    return P


PLANS = dict(smoke=plan_smoke, calib=plan_calib, supp=plan_supp, supp2=plan_supp2, cuda=plan_cuda)

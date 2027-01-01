"""Run the power microbenchmarks of the H200 or the B200 (libpowerbench_<gpu>.so) while sampling NVML, one JSON line per run.

Per run:
  - the operand pool is filled with one data distribution (torch on the CPU, so 'gaussian' is torch.randn);
  - `iters` is chosen so one launch lasts ~launch_ms; launches go back to back for warmup_s + seconds;
  - steady-state window = [start + warmup_s + settle_s, end];
  - board power = energy-counter difference over the window (NVML updates power and energy every 100 ms;
    the window ends are placed at counter change points); memory power = the 1 s average field (scope 2)
    sampled 1 s after the window opens;
  - in-kernel SM clock = sum(dclock64) / sum(dglobaltimer) over every CTA of every launch in the window;
  - event rates = events per launch (from the kernel parameters) / launch duration.

usage: python run_powerbench.py {h200|b200} --gpu 0 --plan <name> --out <file>.jsonl        (CUDA_VISIBLE_DEVICES must match --gpu)
       python run_powerbench.py {h200|b200} --gpu 0 --plan thermal --out <file>.jsonl
The kernels and plans of each GPU are in plans_h200.py and plans_b200.py.
"""
import argparse, ctypes, importlib, json, os, random, sys, time
import numpy as np

from nvml_power import NVML, Sampler

HERE = os.path.dirname(os.path.abspath(__file__))
KIND = dict(sleep=0, spin=1, ffma=2, sfu=3, lds=4, gld=5, gst=6, gcopy=7, tma=11, fadd=13, fmnmx=14, f2fp=15, sts=16)
REC = np.dtype([("clk0", "<u8"), ("clk1", "<u8"), ("gt0", "<u8"), ("gt1", "<u8"), ("smid", "<u4"), ("pad", "<u4")])
POOL_BYTES = 16 << 20
BIG_SMEM = 120 * 1024     # > half of the 228 KiB per SM: one CTA per SM
GPU = LIB = None          # plans_h200 or plans_b200 and its library, set by use()


# ------------------------------------------------------------------ operand pools
def make_pool(pattern, dtype, seed=1234):
    import torch
    if pattern.endswith("_fp16"):           # memory kernels with fp16 data (torch.randn(..., dtype=float16))
        pattern, dtype = pattern[:-5], "fp16"
    g = torch.Generator().manual_seed(seed)
    if pattern == "randbits":
        return torch.randint(0, 2 ** 16, (POOL_BYTES // 2,), generator=g, dtype=torch.int32).to(torch.int16) \
            .numpy().view(np.uint8).copy()
    width = {"fp32": 4, "bf16": 2, "fp16": 2, "e4m3": 1}[dtype]
    n = POOL_BYTES // width
    if pattern == "zero":
        x = torch.zeros(n)
    elif pattern == "const":
        x = torch.ones(n)
    elif pattern.startswith("smallint"):         # smallintN: integers in [-N, N]
        k = int(pattern[8:])
        x = torch.randint(-k, k + 1, (n,), generator=g).float()
    elif pattern == "gaussian":
        x = torch.randn(n, generator=g)
    elif pattern == "uniform":
        x = torch.rand(n, generator=g) * 2 - 1
    elif pattern.startswith("sparse"):          # sparseNN: NN% zeros, the rest gaussian
        frac = int(pattern[6:]) / 100.0
        x = torch.randn(n, generator=g) * (torch.rand(n, generator=g) >= frac).float()
    else:
        raise ValueError(pattern)
    t = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16, "e4m3": torch.float8_e4m3fn}[dtype]
    return x.to(t).view(torch.uint8).numpy().copy()


# ------------------------------------------------------------------ events per launch
def events_per_launch(kind, n_sm, block, iters, ws_bytes):
    """Event counts of one launch, in TileSight's units (flops, bytes per memory level)."""
    thr = n_sm * block
    e = {}
    if kind == "ffma":
        e["fp32_flops"] = 2.0 * 128 * iters * thr
    elif kind == "sfu":
        e["sfu_ops"] = 128.0 * iters * thr
        e["fp32_flops"] = 128.0 * iters * thr          # the FADD after each ex2
    elif kind == "lds":
        e["smem_read_bytes"] = 16.0 * 16 * iters * thr
    elif kind == "sts":
        e["smem_write_bytes"] = 16.0 * 16 * iters * thr
    elif kind == "fadd":
        e["fadd_lanes"] = 128.0 * iters * thr
        e["fmul_lanes"] = 8.0 * iters * thr
    elif kind == "fmnmx":
        e["alu_lanes"] = 128.0 * iters * thr
    elif kind == "f2fp":
        e["alu_lanes"] = 64.0 * iters * thr        # F2FP (pack 2 elements)
        e["unpack_lanes"] = 128.0 * iters * thr    # HADD2.F32 unpack (2 per pack, SASS)
        e["fadd_lanes"] = 64.0 * iters * thr
    elif kind in ("gld", "gst", "gcopy"):
        nbytes = 4.0 * 16 * iters * thr
        if kind == "gld":
            e["gld_bytes@%d" % ws_bytes] = nbytes          # level assigned at fit time from the working set
        elif kind == "gst":
            e["dram_write_bytes"] = nbytes
        else:
            e["dram_read_bytes"] = nbytes
            e["dram_write_bytes"] = nbytes
    elif kind == "tma":
        nbytes = 16384.0 * iters * n_sm
        e["tma_bytes@%d" % ws_bytes] = nbytes              # global read path; level assigned at fit time
        e["smem_write_bytes"] = nbytes
    elif kind in GPU.KIND:
        e = GPU.tensor_events(kind, iters, n_sm)
    return e


KIND_DEFAULTS = {   # block, smem, starting iters for duration calibration
    "sleep": (1024, BIG_SMEM, 2_000_000), "spin": (1024, BIG_SMEM, 2_000_000),
    "ffma": (1024, BIG_SMEM, 200), "sfu": (1024, BIG_SMEM, 50), "lds": (1024, BIG_SMEM, 200),
    "gld": (1024, BIG_SMEM, 200), "fadd": (1024, BIG_SMEM, 200), "fmnmx": (1024, BIG_SMEM, 200),
    "f2fp": (1024, BIG_SMEM, 200), "sts": (1024, BIG_SMEM, 200), "gst": (1024, BIG_SMEM, 200), "gcopy": (1024, BIG_SMEM, 100),
    "tma": (128, 128 * 1024, 200),
}
POOL_DTYPE = {"ffma": "fp32", "sfu": "fp32", "fadd": "fp32", "fmnmx": "fp32", "f2fp": "fp32"}


def use(gpu):
    """add the tensor kernels of this GPU"""
    global GPU, LIB
    GPU = importlib.import_module("plans_" + gpu)
    LIB = os.environ.get("POWERBENCH_LIB", os.path.join(HERE, "libpowerbench_%s.so" % gpu))
    KIND.update(GPU.KIND); KIND_DEFAULTS.update(GPU.KIND_DEFAULTS); POOL_DTYPE.update(GPU.POOL_DTYPE)


class Bench:
    def __init__(self, gpu_index):
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        self.lib = ctypes.CDLL(LIB)
        self.lib.pb_error.restype = ctypes.c_char_p
        self.lib.pb_run.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_int, ctypes.c_void_p,
                                    ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int]
        self.lib.pb_set_pool.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
        self.lib.pb_alloc_buf.argtypes = [ctypes.c_longlong]
        self.sms = self._ck(self.lib.pb_init(0))          # CUDA_VISIBLE_DEVICES selects the GPU
        self.nvml = NVML()
        self.h = self.nvml.handle_by_index(gpu_index)
        self.uuid = self.nvml.uuid(self.h)
        self.pool_key = None
        self.buf_key = None

    def _ck(self, ret):
        if ret < 0:
            raise RuntimeError(self.lib.pb_error().decode())
        return ret

    def set_pool(self, pattern, dtype):
        if self.pool_key != (pattern, dtype):
            pool = make_pool(pattern, dtype)
            self._ck(self.lib.pb_set_pool(pool.ctypes.data, pool.nbytes))
            self.pool_key = (pattern, dtype)
            self.buf_key = None

    def set_buf(self, nbytes):
        if self.buf_key != (self.pool_key, nbytes):
            self._ck(self.lib.pb_alloc_buf(nbytes))
            self.buf_key = (self.pool_key, nbytes)

    def launch(self, kind, n_sm, block, smem, iters, gap, chunk, ws_bytes, n_launch, gap2=0, loader_tma=0):
        recs = np.zeros(n_launch * n_sm, dtype=REC)
        times = (ctypes.c_double * 2)()
        self._ck(self.lib.pb_run(KIND[kind], n_sm, block, smem, int(iters), int(gap), int(chunk), int(ws_bytes),
                                 int(n_launch), recs.ctypes.data, times, int(gap2), int(loader_tma)))
        return recs.reshape(n_launch, n_sm), (times[0], times[1])


def launch_stats(recs):
    """Per launch: start/end globaltimer (ns), duration (s), in-kernel clock (Hz)."""
    gt0 = recs["gt0"].min(axis=1).astype(np.float64)
    gt1 = recs["gt1"].max(axis=1).astype(np.float64)
    dclk = (recs["clk1"].astype(np.float64) - recs["clk0"].astype(np.float64)).sum(axis=1)
    dgt = (recs["gt1"].astype(np.float64) - recs["gt0"].astype(np.float64)).sum(axis=1)
    return gt0, gt1, (gt1 - gt0) * 1e-9, dclk / dgt * 1e9, dclk, dgt


def energy_power(rows, t_a, t_b):
    """Average board power over [t_a, t_b] from the energy counter, with the window snapped to counter
    change points (first sample showing a new value)."""
    ch = [(rows[i]["t"], rows[i]["energy_mj"]) for i in range(1, len(rows))
          if rows[i]["energy_mj"] is not None and rows[i]["energy_mj"] != rows[i - 1]["energy_mj"]]
    ch = [c for c in ch if t_a <= c[0] <= t_b]
    if len(ch) < 3:
        return None, 0.0
    (ta, ea), (tb, eb) = ch[0], ch[-1]
    return (eb - ea) * 1e-3 / (tb - ta), tb - ta


def measure(bench, kind, pattern, n_sm, gap=0, chunk=1, ws_bytes=0, seconds=4.0, warmup_s=1.0, settle_s=0.5,
            launch_ms=4.0, period=0.02, iters=None, tag=None, gap2=0, loader="lsu"):
    """gap: spin cycles (CUDA-core / memory kernels) or ~ns of nanosleep (tensor kernels) after each chunk; for tensor
    kernels ws_bytes > 0 adds the loader that streams the working set (gap2 spin cycles per step)."""
    block, smem, it0 = KIND_DEFAULTS[kind]
    loader_on, loader_tma = kind in GPU.KIND and ws_bytes > 0, 0
    if loader_on:
        block, smem, loader_tma = GPU.loader(loader, smem)
    if kind in GPU.PAIRS and n_sm % 2:
        raise ValueError("2-SM kernels need an even SM count")
    bench.set_pool(pattern, POOL_DTYPE.get(kind, "bf16"))
    if kind in ("gld", "gst", "gcopy", "tma") or loader_on:
        bench.set_buf(max(ws_bytes, 1 << 20))
    if iters is None:   # duration calibration: two short launches, then scale
        it = it0
        for _ in range(3):
            recs, _t = bench.launch(kind, n_sm, block, smem, it, gap, chunk, ws_bytes, 2, gap2, loader_tma)
            dur = launch_stats(recs)[2][-1]
            if dur > 0.5e-3:
                break
            it *= 8
        iters = max(1, int(it * launch_ms * 1e-3 / dur))
        if kind in ("sleep", "spin"):
            iters = int(1.9e9 * launch_ms * 1e-3)     # cycles; the kernel lasts `iters` SM cycles
    n_warm = max(1, int(warmup_s / (launch_ms * 1e-3)))
    n_meas = max(3, int(seconds / (launch_ms * 1e-3)))
    sampler = Sampler(bench.nvml, bench.h, period)
    sampler.start()
    time.sleep(3 * period)
    recs, (h0, h1) = bench.launch(kind, n_sm, block, smem, iters, gap, chunk, ws_bytes, n_warm + n_meas, gap2,
                                  loader_tma)
    time.sleep(2 * period)
    rows = sampler.stop()
    gt0, gt1, dur, f, dclk, dgt = launch_stats(recs)
    # host time of each launch: globaltimer is CLOCK_REALTIME-based on this driver; keep the measured offset
    off = gt0[0] * 1e-9 - h0
    t_start = gt0 * 1e-9 - off
    t_end = gt1 * 1e-9 - off
    t_a = t_start[n_warm] + settle_s
    t_b = t_end[-1]
    sel = (t_start >= t_a) & (t_end <= t_b)
    p_board, span = energy_power(rows, t_a, t_b)
    win = [r for r in rows if t_a <= r["t"] <= t_b]
    win_mem = [r for r in rows if t_a + 1.0 <= r["t"] <= t_b]
    p_inst = np.array([r["p_inst_mw"] for r in win if r["p_inst_mw"] is not None], dtype=float) * 1e-3
    cap = [r["cap_ns"] for r in win if r["cap_ns"] is not None]
    cap_frac = (cap[-1] - cap[0]) * 1e-9 / (win[-1]["t"] - win[0]["t"]) if len(cap) > 1 else None
    reasons = {}
    for r in win:
        reasons[str(r["reasons"])] = reasons.get(str(r["reasons"]), 0) + 1
    ev = events_per_launch(kind, n_sm, block, iters, ws_bytes)
    d_sel = dur[sel]
    rates = {k: v / float(np.median(d_sel)) for k, v in ev.items()}
    if loader_on:   # loader bytes = steps (Rec.pad of each CTA) x (128 threads x 4 x 16 B, or one 16 KiB copy)
        key = ("tma_bytes@%d" if loader_tma else "gld_bytes@%d") % ws_bytes
        ld_bytes = recs["pad"][sel].astype(np.float64).sum() * (16384 if loader_tma else 128 * 64)
        rates[key] = ld_bytes / d_sel.sum()
        ev = dict(ev, **{key: ld_bytes / max(1, sel.sum())})
        if loader_tma:
            rates["smem_write_bytes"] = rates[key]
    busy = d_sel.sum() / (t_end[sel][-1] - t_start[sel][0]) if sel.sum() > 1 else None
    f_sel = dclk[sel].sum() / dgt[sel].sum() * 1e9 if sel.any() else None
    out = dict(
        tag=tag, kind=kind, pattern=pattern, n_sm=n_sm, block=block, gap=gap, gap2=gap2, chunk=chunk, ws_bytes=ws_bytes,
        loader=(("tma" if loader_tma else "lsu") if loader_on else None),
        iters=int(iters), n_launch=int(sel.sum()), launch_us_median=float(np.median(d_sel) * 1e6),
        busy_frac=busy, f_mhz=f_sel / 1e6 if f_sel else None,
        f_mhz_p10=float(np.percentile(f[sel], 10) / 1e6), f_mhz_p90=float(np.percentile(f[sel], 90) / 1e6),
        smid_unique=int(len(np.unique(recs["smid"][-1]))),
        p_board_w=p_board, p_board_span_s=span,
        p_inst_mean_w=float(p_inst.mean()) if p_inst.size else None,
        p_inst_p10_w=float(np.percentile(p_inst, 10)) if p_inst.size else None,
        p_inst_p90_w=float(np.percentile(p_inst, 90)) if p_inst.size else None,
        p_mem_w=mean_of(win_mem, "pmem_avg_mw", 1e-3),
        t_gpu_c=mean_of(win, "t_gpu_c"), t_mem_c=mean_of(win, "t_mem_c"),
        sm_mhz_nvml=mean_of(win, "sm_mhz", stat=np.median),
        sm_mhz_nvml_mean=mean_of(win, "sm_mhz"),
        sm_mhz_nvml_p10=mean_of(win, "sm_mhz", stat=lambda v: np.percentile(v, 10)),
        sm_mhz_nvml_p90=mean_of(win, "sm_mhz", stat=lambda v: np.percentile(v, 90)),
        cap_frac=cap_frac, reasons=reasons,
        events_per_launch=ev,
        rates=rates,
        gt_host_offset_s=off, window_s=float(t_b - t_a), uuid=bench.uuid, time=time.time(),
    )
    return out


def mean_of(rows, field, scale=1.0, stat=np.mean):
    """mean (or another statistic) of an NVML field, None if there is no reading"""
    v = [r[field] for r in rows if r[field] is not None]
    return float(stat(v)) * scale if v else None


def check_nvml(bench):
    """stop before a long sweep if a reading that the fit needs is missing"""
    row = Sampler(bench.nvml, bench.h).sample()
    missing = [name for field, name in (("energy_mj", "board energy"), ("pmem_avg_mw", "memory power"), ("t_gpu_c", "GPU temperature"), ("sm_mhz", "SM clock"),
                                        ("cap_ns", "time at the power limit")) if row[field] is None]
    if missing:
        sys.exit("This GPU or driver does not report: %s. The power model cannot be fitted without it." % ", ".join(missing))


def measure_checked(bench, *args, **cfg):
    """measure up to three times, until the energy counter and the power readings agree: the counter sometimes stops for a moment.
    If they never agree, the board power of the row stays empty, and fit_powerbench.py skips the row."""
    for _ in range(3):
        row = measure(bench, *args, **cfg)
        p, inst = row["p_board_w"], row["p_inst_mean_w"]
        if p and (not inst or abs(p / inst - 1) < 0.08):
            return row
        print("%s: energy counter %s W, power readings %s W, measured again" % (row["tag"], *("%.0f" % x if x else "-" for x in (p, inst))), file=sys.stderr, flush=True)
    return dict(row, p_board_w=None)


def finish(bad, n):
    if bad:
        sys.exit("%d of %d runs have no valid board power. fit_powerbench.py skips them, measure them again." % (bad, n))


def measure_idle(bench, seconds=4.0, period=0.02, tag="idle"):
    sampler = Sampler(bench.nvml, bench.h, period)
    sampler.start()
    time.sleep(seconds)
    rows = sampler.stop()
    t_a, t_b = rows[0]["t"] + 1.0, rows[-1]["t"]
    p, span = energy_power(rows, t_a, t_b)
    win = [r for r in rows if t_a <= r["t"] <= t_b]
    return dict(tag=tag, kind="idle", pattern=None, n_sm=0, p_board_w=p, p_board_span_s=span,
                p_mem_w=mean_of(win, "pmem_avg_mw", 1e-3),
                t_gpu_c=mean_of(win, "t_gpu_c"), t_mem_c=mean_of(win, "t_mem_c"),
                sm_mhz_nvml=mean_of(win, "sm_mhz", stat=np.median), uuid=bench.uuid, time=time.time())



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=("h200", "b200"), help="selects plans_<model>.py")
    ap.add_argument("--gpu", type=int, required=True, help="nvidia-smi / NVML index (CUDA_VISIBLE_DEVICES must match)")
    ap.add_argument("--plan", default="smoke")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--shuffle", type=int, default=1)
    ap.add_argument("--preheat_s", type=float, default=20.0)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--only", default=None, help="comma list of kinds to keep")
    args = ap.parse_args()
    use(args.model)
    bench = Bench(args.gpu)
    check_nvml(bench)
    if args.plan == "thermal":
        return thermal(bench, args.out)
    plan = GPU.PLANS[args.plan]() * args.repeat
    if args.only:
        keep = set(args.only.split(","))
        plan = [c for c in plan if c["kind"] in keep]
    if args.shuffle:
        random.Random(20261011).shuffle(plan)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "a") as fo:
        fo.write(json.dumps(measure_idle(bench, tag="idle_before")) + "\n")
        if args.preheat_s > 0:   # reach a warm steady temperature before the sweep
            measure(bench, GPU.MAIN, "gaussian", bench.sms, seconds=args.preheat_s, tag="preheat")
        bad = 0
        for i, cfg in enumerate(plan):
            cfg = dict(cfg)
            if args.seconds:
                cfg["seconds"] = args.seconds
            t0 = time.time()
            row = measure_checked(bench, tag="%s#%d" % (args.plan, i), **cfg)
            bad += row["p_board_w"] is None
            fo.write(json.dumps(row) + "\n")
            fo.flush()
            print("[%3d/%d] %-9s %-9s sm=%3d gap=%-3d ws=%-11d f=%6.0f MHz  P=%6.1f W  Pmem=%5.1f W  "
                  "T=%4.1f C cap=%.2f  launch=%.0f us  (%.1fs)"
                  % (i + 1, len(plan), row["kind"], row["pattern"], row["n_sm"], row["gap"], row["ws_bytes"],
                     row["f_mhz"] or 0, row["p_board_w"] or 0, row["p_mem_w"] or 0, row["t_gpu_c"] or 0,
                     row["cap_frac"] or 0, row["launch_us_median"], time.time() - t0), flush=True)
        fo.write(json.dumps(measure_idle(bench, tag="idle_after")) + "\n")
    finish(bad, len(plan))


def thermal(bench, out, n_windows=24):
    """Leakage vs temperature at fixed activity and clock: heat the chip with capped tensor work, then repeat a short
    uncapped probe (fixed f = f_max, fixed events) while it cools; then idle to cool and repeat while it warms."""
    bad = 0
    with open(out, "a") as fo:
        for phase, pre in (("hot", "heat"), ("cold", "idle")):
            if pre == "heat":
                measure(bench, GPU.MAIN, "gaussian", bench.sms, seconds=40.0, tag="thermal_preheat")
            else:
                time.sleep(90.0)
            for i in range(n_windows):
                row = measure_checked(bench, "ffma", "gaussian", GPU.PROBE_SMS, seconds=1.5, warmup_s=0.2, settle_s=0.2,
                              tag="thermal_%s_%d" % (phase, i))
                bad += row["p_board_w"] is None
                fo.write(json.dumps(row) + "\n")
                fo.flush()
                print("%s %2d  f=%.0f  P=%.1f  Pmem=%s  T=%s  Tmem=%s" % (phase, i, row["f_mhz"], row["p_board_w"] or 0,
                      row["p_mem_w"], row["t_gpu_c"], row["t_mem_c"]), flush=True)
            idle = measure_idle(bench, seconds=3.0, tag="thermal_idle_after_%s" % phase)
            fo.write(json.dumps(idle) + "\n")
    finish(bad, 2 * n_windows)


if __name__ == "__main__":
    main()

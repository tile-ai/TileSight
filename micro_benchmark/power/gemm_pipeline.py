"""GEMM-pipeline microbenchmarks: the
GEMM-like tcgen05 kernels of power_bench_b200.cu (k_gemm: TMA producer warp feeding the MMA operands through a stage ring
with full / empty mbarriers, MMA warp, optional epilogue warps reading TMEM) next to the calibration's tcgen05 + TMA
producer kind (operands resident, separate TMA ring), measured with run_powerbench.measure and compared with the base
model at each row's own clock.

Kinds (power_bench_b200.cu):  gemm2 (2-SM 256 x 256), gemm2_m128 (2-SM 128 x 256), gemm1 (1-SM 128 x 256); parameters:
  chunk  K blocks of 64 per tile (K = 64 chunk); ws_bytes  A + B bytes (A, B = [R x K] fp16, R = ws / (4 K))
  gap2   bit 0: epilogue warps on; bit 1: 1-D bulk copies instead of tensor-map (2-D, SWIZZLE_128B) loads;
         bit 2: the MMA reads stage 0 only; bit 3: no loads (pipeline control only, operands resident)
Events booked per launch: tensor FLOPs (tiles x K blocks x 4 MMAs), TMA bytes (K blocks loaded x stage bytes, the level
split from ncu: --split), C stores (epilogue on: tiles x M x N x 2 B).

Steps, after the first calibration of the B200 (my_b200.json), with METRICS as in README.md:
  python gemm_pipeline.py run --gpu 0 --plan share --repeat 2 --out gemm_runs.jsonl
  ncu --csv --metrics $METRICS --target-processes all python gemm_pipeline.py split > gemm_split.csv
  python gemm_pipeline.py split --parse gemm_split.csv --out gemm_split.json
  BASE_MODEL=my_b200.json python gemm_pipeline.py analyse gemm_runs.jsonl --split gemm_split.json --json data/my_b200/gemm_pipeline.jsonl
  python calibrate.py b200 --data data/my_b200 --out my_b200.json          (fits again, now with the pipeline energy)
"""
import argparse, json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_powerbench as S  # noqa: E402
from fit_powerbench import row_events  # noqa: E402
from level_split import read_ncu  # noqa: E402
from plans_b200 import TC, TC_MAIN, TC_SMEM_LOADER  # noqa: E402

CALIB = os.environ.get("BASE_MODEL", os.path.join(HERE, "power_model.json"))   # the base model
GEMM = {"gemm2": (40, 256, 256, 2), "gemm2_m128": (41, 128, 256, 2), "gemm1": (42, 128, 256, 1)}
GEMM_SMEM = 192 * 1024 + 1024
S.use("b200")
MIB = 1 << 20
for _k, (_id, _m, _n, _cg) in GEMM.items():
    S.KIND[_k] = _id
    S.KIND_DEFAULTS[_k] = (192, GEMM_SMEM, 4)
    S.POOL_DTYPE[_k] = "fp16"


def gemm_events(kind, n_sm, iters, chunk, gap2):
    _id, m, n, cg = GEMM[kind]
    pairs = n_sm // cg
    tiles = iters * pairs
    e = {"fp16_tensor_flops": tiles * chunk * 4 * 2.0 * m * n * 16,
         "smem_read_bytes": tiles * chunk * 4 * (m + n) * 16 * 2.0,
         "tma_bytes": 0.0 if gap2 & 8 else tiles * chunk * (m + n) * 128.0}
    if gap2 & 1:
        e["store_bytes"] = tiles * m * n * 2.0
    return e


def measure(bench, kind, pattern, n_sm, chunk, ws_bytes, gap2=0, seconds=4.0, tag=None, iters=None):
    bench.set_pool(pattern, "fp16")
    bench.set_buf(ws_bytes)
    row = S.measure_checked(bench, kind, pattern, n_sm, gap=0, chunk=chunk, ws_bytes=ws_bytes, seconds=seconds, gap2=gap2,
                    tag=tag, iters=iters)
    ev = gemm_events(kind, n_sm, row["iters"], chunk, gap2)
    d = row["launch_us_median"] * 1e-6
    row["events_per_launch"] = ev
    row["rates"] = {k: v / d for k, v in ev.items()}
    return row


def plan_smoke():
    return [dict(kind=k, pattern="gaussian", n_sm=n, chunk=32, ws_bytes=16 * MIB, gap2=g, seconds=2.0)
            for k, n in (("gemm1", 8), ("gemm2", 8)) for g in (0, 1, 2)]


def plan_main():
    """The calibration's tcgen05 + TMA producer kinds and the GEMM-like kernels at the same SM counts, L2-resident
    operands (16 MiB), gaussian and zero data.  gemm1 carries the 1-D vs tensor-map comparison (both run at the
    same rate there; the 2-SM 1-D variant needs a forwarded arrival and runs slower)."""
    P = []
    for n_sm in (74, 148):
        for p in ("gaussian", "zero"):
            P.append(dict(kind="tc2_f16h", pattern=p, n_sm=n_sm, ws_bytes=16 * MIB, tma=True))
            P.append(dict(kind="tc_f16h", pattern=p, n_sm=n_sm, ws_bytes=16 * MIB, tma=True))
            for g in (0, 1, 2, 3):
                P.append(dict(kind="gemm1", pattern=p, n_sm=n_sm, chunk=32, ws_bytes=16 * MIB, gap2=g))
            for g in (0, 1):
                P.append(dict(kind="gemm2", pattern=p, n_sm=n_sm, chunk=32, ws_bytes=16 * MIB, gap2=g))
            P.append(dict(kind="gemm2_m128", pattern=p, n_sm=n_sm, chunk=32, ws_bytes=16 * MIB, gap2=1))
    return P


def plan_ctrl():
    """Decomposition of the GEMM-like mainloop's excess: the full mainloop (gap2 0), the MMA reading stage 0 only
    while the loads go on (4), the pipeline control without loads (8, operands resident), 1-D loads (2, gemm1); next to
    the calibration's kinds (resident operands with and without the separate TMA ring)."""
    P = []
    for n_sm in (74, 148):
        for p in ("gaussian", "zero"):
            P.append(dict(kind="tc2_f16h", pattern=p, n_sm=n_sm, ws_bytes=16 * MIB, tma=True))
            P.append(dict(kind="tc2_f16h", pattern=p, n_sm=n_sm, ws_bytes=0, tma=True))
            for g in (0, 4, 8):
                P.append(dict(kind="gemm2", pattern=p, n_sm=n_sm, chunk=32, ws_bytes=16 * MIB, gap2=g))
            for g in (0, 2, 4, 8):
                P.append(dict(kind="gemm1", pattern=p, n_sm=n_sm, chunk=32, ws_bytes=16 * MIB, gap2=g))
    return P


def plan_share():
    """Is the mainloop's extra power a cost of its shared operand stream (L1.5 hits, lines read by many SMs)?  The
    GEMM-like kernels with K = 512 (chunk 8) on a 40 MiB working set, operands shared between pairs as in a GEMM
    (gap2 0) or private to each pair (16: no line read by two pairs), the control alone (8), next to the calibration's
    kinds; repeated twice (the run-to-run spread of one row is about 20 W)."""
    P = []
    for n_sm in (74, 148):
        for p in ("gaussian", "zero"):
            P.append(dict(kind="tc2_f16h", pattern=p, n_sm=n_sm, ws_bytes=16 * MIB, tma=True))
            P.append(dict(kind="tc2_f16h", pattern=p, n_sm=n_sm, ws_bytes=0, tma=True))
            for kind in ("gemm2", "gemm1"):
                for g in (0, 16, 8):
                    P.append(dict(kind=kind, pattern=p, n_sm=n_sm, chunk=8, ws_bytes=40 * MIB, gap2=g))
    return P


def plan_dram():
    """Does the operand-stream premium also apply to DRAM-served bytes?  The GEMM-like kernels on a 2 GiB working set
    (DRAM-served loads), next to the calibration's tcgen05 + TMA ring on 4 GiB (its DRAM rows)."""
    P = []
    for n_sm in (74, 148):
        for p in ("gaussian", "zero"):
            P.append(dict(kind="tc2_f16h", pattern=p, n_sm=n_sm, ws_bytes=4096 * MIB, tma=True))
            P.append(dict(kind="tc2_f16h", pattern=p, n_sm=n_sm, ws_bytes=0, tma=True))
            P.append(dict(kind="gemm2", pattern=p, n_sm=n_sm, chunk=32, ws_bytes=2048 * MIB, gap2=0))
            P.append(dict(kind="gemm1", pattern=p, n_sm=n_sm, chunk=32, ws_bytes=2048 * MIB, gap2=0))
            P.append(dict(kind="gemm2", pattern=p, n_sm=n_sm, chunk=32, ws_bytes=2048 * MIB, gap2=8))
    return P


PLANS = {"smoke": plan_smoke, "main": plan_main, "ctrl": plan_ctrl, "share": plan_share, "dram": plan_dram}


def run(a):
    b = S.Bench(a.gpu)
    S.check_nvml(b)
    P = PLANS[a.plan]() * a.repeat
    if a.plan != "smoke":
        random.Random(11).shuffle(P)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.preheat > 0:
        S.measure(b, TC_MAIN, "gaussian", b.sms, seconds=a.preheat, tag="preheat")
    bad = 0
    with open(a.out, "a") as fo:
        for i, c in enumerate(P):
            c = dict(c)
            t0 = time.time()
            if c.pop("tma", False):
                b.set_pool(c["pattern"], "fp16")
                row = S.measure_checked(b, tag="kap#%d" % i, loader="tma", **c)
            else:
                row = measure(b, tag="kap#%d" % i, **c)
            bad += row["p_board_w"] is None
            fo.write(json.dumps(row) + "\n")
            fo.flush()
            print("%-10s %-8s sm=%3d chunk=%-3d ws=%-9d gap2=%d f=%5.0f nvml=%5.0f P=%6.1f T=%.1f cap=%.2f launch=%.0fus "
                  "TFLOP/s=%.0f (%.1fs)" % (row["kind"], row["pattern"], row["n_sm"], row["chunk"], row["ws_bytes"],
                                           row["gap2"], row["f_mhz"], row["sm_mhz_nvml_mean"], row["p_board_w"] or 0,
                                           row["t_gpu_c"], row["cap_frac"] or 0, row["launch_us_median"],
                                           sum(v for k, v in row["rates"].items() if "tensor" in k) / 1e12,
                                           time.time() - t0), flush=True)
    S.finish(bad, len(P))


# ------------------------------------------------------------------ level split (ncu)
SPLIT_CONFIGS = [("gemm2", 0, 32, 16), ("gemm2", 1, 32, 16), ("gemm2_m128", 1, 32, 16), ("gemm1", 0, 32, 16),
                 ("gemm1", 2, 32, 16), ("tc2_f16h", -1, 1, 16), ("tc_f16h", -1, 1, 16),
                 ("gemm2", 0, 8, 40), ("gemm2", 16, 8, 40), ("gemm1", 0, 8, 40), ("gemm1", 16, 8, 40),
                 ("gemm2", 0, 32, 2048), ("gemm1", 0, 32, 2048), ("tc2_f16h", -1, 1, 4096)]
SPLIT_SET = os.environ.get("SPLIT_SET", "")   # "", or "c8": only the chunk-8 / 40 MiB configs


def split_run(a):
    """Under ncu (level_split.METRICS): one warm-up and one profiled launch per config at 148 SMs."""
    b = S.Bench(int(os.environ.get("NVML_GPU", "0")))
    for kind, g, chunk, ws_mib in SPLIT_CONFIGS:
        if SPLIT_SET == "c8" and chunk != 8 or SPLIT_SET == "dram" and ws_mib < 2048 or SPLIT_SET == "" and ws_mib >= 2048:
            continue
        b.set_pool("gaussian", "fp16")
        b.set_buf(ws_mib * MIB)
        if kind in TC:
            for _ in range(2):
                b.launch(kind, 148, 64, TC_SMEM_LOADER, 200, 0, 1, ws_mib * MIB, 1, 0, 1)
        else:
            for _ in range(2):
                b.launch(kind, 148, 192, GEMM_SMEM, 8, 0, chunk, ws_mib * MIB, 1, g, 0)
        tag = g if chunk == 32 else "%d/c%d" % (g, chunk)
        print("CONFIG", kind, tag if ws_mib < 2048 else "%s/ws%d" % (tag, ws_mib), flush=True)


def split_parse(path, out):
    res = {}
    for (kind, g), m in zip(*read_ncu(path)):
        req = m["lrc__xbar2gpc_sectors_op_read.sum"]
        l2 = m["lrc__lts2lrc_sectors_op_read.sum"]
        dram = m["dram__bytes_read.sum"] / 32.0
        res["%s/%s" % (kind, g)] = {"l15": max(0.0, 1 - l2 / req), "dram": min(1.0, dram / req),
                                    "l2": max(0.0, l2 / req - min(1.0, dram / req)), "read_sectors": req}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ analysis
def row_activity(r, split):
    """The row's events in the b200 classes (rates per second)."""
    from tilesight.power.activity import Activity
    if r["kind"] in TC:
        lv = (split.get("%s/-1/ws%d" % (r["kind"], r["ws_bytes"] // MIB)) or split.get("%s/-1" % r["kind"])) if split else None
        ev = row_events("b200", r, json.load(open(os.path.join(HERE, "data/b200/level_split.json"))))
        if lv and r.get("ws_bytes"):   # replace the calibration's loader split by this run's ncu split
            ev = {k: v for k, v in ev.items() if not k.startswith("tma_") and k != "mem_read_byte"}
            tb = [v for k, v in r["rates"].items() if k.startswith("tma_bytes")][0]
            for lvl in ("l15", "l2", "dram"):
                ev["tma_%s_byte" % lvl] = tb * lv[lvl]
            ev["mem_read_byte"] = tb * lv["dram"]
    else:
        rt = r["rates"]
        ev = {"tensor_f16h_flop": rt["fp16_tensor_flops"], "mma_operand_byte": rt["smem_read_bytes"]}
        sp = split or {}
        if r["ws_bytes"] >= 2048 * MIB:
            sp = dict(sp, **{"%s/%d" % (r["kind"], r["gap2"]): sp.get("%s/0/ws%d" % (r["kind"], r["ws_bytes"] // MIB), {})})
        elif r["chunk"] != 32:
            c = "%s/%d/c%d" % (r["kind"], r["gap2"], r["chunk"])
            sp = dict(sp, **{"%s/%d" % (r["kind"], r["gap2"]): sp[c]}) if c in sp else \
                dict(sp, **{"%s/%d" % (r["kind"], r["gap2"]): sp.get("%s/0/c%d" % (r["kind"], r["chunk"]), {})})
        lv = sp.get("%s/%d" % (r["kind"], r["gap2"])) or sp.get("%s/%d" % (r["kind"], r["gap2"] & 2)) \
            or sp.get("%s/%d" % (r["kind"], r["gap2"] & 1)) or sp.get("%s/0" % r["kind"]) \
            or next((v for k, v in sp.items() if k.startswith(r["kind"] + "/")), None) or {"l15": 0.0, "l2": 1.0, "dram": 0.0}
        for lvl in ("l15", "l2", "dram"):
            ev["tma_%s_byte" % lvl] = rt["tma_bytes"] * lv[lvl]
        ev["mem_read_byte"] = rt["tma_bytes"] * lv["dram"]
        if "store_bytes" in rt:
            ev["store_byte"] = rt["store_bytes"]
    return Activity(duration_s=1.0, sm_clock_hz=r["f_mhz"] * 1e6, active_sms=r["n_sm"],
                    events=tuple(sorted((k, v) for k, v in ev.items() if v)), data=r["pattern"])


def dram_from_mem_rail(pm, act, r, f_t, f_eff):
    """The DRAM-served share of the TMA bytes that makes the model's memory rail equal the measured one (NVML scope 2):
    a single ncu launch does not give the steady DRAM share of the DRAM-bound GEMM-like rows (their modelled DRAM rate
    exceeded the HBM bandwidth).  Bisection on the DRAM bytes, moved between tma_l2_byte and tma_dram_byte."""
    import dataclasses
    ev = act.counts
    total = ev.get("tma_l2_byte", 0.0) + ev.get("tma_dram_byte", 0.0)
    lo, hi = 0.0, total
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        e2 = dict(ev, tma_l2_byte=total - mid, tma_dram_byte=mid, mem_read_byte=mid)
        a2 = dataclasses.replace(act, events=tuple(sorted((k, v) for k, v in e2.items() if v)))
        if pm.power(a2, f_t, f_eff, r["t_gpu_c"]).mem_total_w > r["p_mem_w"]:
            hi = mid
        else:
            lo = mid
    e2 = dict(ev, tma_l2_byte=total - lo, tma_dram_byte=lo, mem_read_byte=lo)
    return dataclasses.replace(act, events=tuple(sorted((k, v) for k, v in e2.items() if v)))


def analyse(a):
    from tilesight.power import PowerModel
    pm = PowerModel.load(CALIB)
    split = json.load(open(a.split)) if a.split else None
    rows = [r for r in map(json.loads, open(a.results)) if (r.get("tag") or "").startswith("kap#") and r["p_board_w"]]
    print("| kind | data | SMs | gap2 (epi, 1-D) | f in-kernel | f NVML | T | TFLOP/s | TMA TB/s | P meas | P model | "
          "kappa_row | dyn W |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    out = []
    for r in sorted(rows, key=lambda r: (r["n_sm"], r["pattern"], r["kind"], r["gap2"])):
        act = row_activity(r, split)
        f_eff = r["f_mhz"] * 1e6
        f_t = min(pm.f_max_hz, max(f_eff, r["sm_mhz_nvml_mean"] * 1e6))
        if a.dram_from_mem and r.get("p_mem_w") and act.count("tma_dram_byte") > 0:
            act = dram_from_mem_rail(pm, act, r, f_t, f_eff)
        p = pm.power(act, f_t, f_eff, r["t_gpu_c"])
        dyn = sum(w for _c, w in p.die_w) + p.sm_cycle_w
        kap = (r["p_board_w"] - (p.total_w - dyn)) / dyn
        tb = sum(v for k, v in act.events if k.startswith("tma_"))
        x = dict(kind=r["kind"], pattern=r["pattern"], n_sm=r["n_sm"], gap2=r["gap2"], f_mhz=r["f_mhz"],
                 f_nvml=r["sm_mhz_nvml_mean"], t=r["t_gpu_c"], tflops=act.count("tensor_f16h_flop") / 1e12,
                 tma_tbs=tb / 1e12, p_meas=r["p_board_w"], p_model=p.total_w, kappa=kap, dyn_w=dyn,
                 terms=dict(p.die_w, sm_cycle=p.sm_cycle_w), cap=r.get("cap_frac") or 0)
        out.append(x)
        print("| %s | %s | %d | %d | %.0f | %.0f | %.1f | %.0f | %.2f | %.1f | %.1f | %.3f | %.0f |" % (
            x["kind"], x["pattern"], x["n_sm"], x["gap2"], x["f_mhz"], x["f_nvml"], x["t"], x["tflops"], x["tma_tbs"],
            x["p_meas"], x["p_model"], kap, dyn))
    if a.json:
        with open(a.json, "w") as fh:
            for x in out:
                fh.write(json.dumps(x) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--gpu", type=int, required=True)
    r.add_argument("--plan", default="smoke")
    r.add_argument("--out", required=True)
    r.add_argument("--repeat", type=int, default=1)
    r.add_argument("--preheat", type=float, default=0.0)
    sp = sub.add_parser("split")
    sp.add_argument("--parse", default=None)
    sp.add_argument("--out", default=None)
    s = sub.add_parser("analyse")
    s.add_argument("results")
    s.add_argument("--split", default=None)
    s.add_argument("--json", default=None)
    s.add_argument("--dram_from_mem", type=int, default=0, help="DRAM bytes from the measured memory rail")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "split":
        split_parse(a.parse, a.out) if a.parse else split_run(a)
    else:
        analyse(a)


if __name__ == "__main__":
    main()

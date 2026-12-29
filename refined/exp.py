"""Evaluate the refined model in model/ on single launches and on sustained runs (CPU only).

usage: python exp.py {gemm_h200,gemm_b200,gemm_b6000,gemm_a100,gemm_mi210,fa3,fa4,collectives,fused,ulysses,combine,combine_gemm,pruning} OUT_DIR [JOBS]
       (normally started by ../run.py, which first runs the paper's model: its predictions are read from ../results/paper)

Three models are compared on the same measurements:
  paper                the model of the paper
  refined, no DVFS     the refined model at a fixed clock: on one GPU the clock its throughputs were calibrated at, on eight GPUs the
                       highest clock of the power model
  refined, DVFS        the refined model at the clock its power model predicts
Every model is scored on short and on sustained runs (see ../docs/data.md). For a short run, the refined model gets the number of
launches and starts from an idle GPU: predict_run and Node.predict_run. For a sustained run it predicts the clock of an endless run.
"""
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "model"), str(HERE), str(HERE.parent)]
import common as C  # noqa: E402

PAPER = C.RESULTS / "paper"
RANKS, LAUNCH_S = 8, 10e-6
WARMUP, TIMED = 5, 10               # launches of a single-launch GEMM measurement
FILL = {"H200": "smallint4", "B200": "smallint3", "B6000": "smallint3", "A100": "smallint3"}      # its operands: small integers, which draw less power than Gaussian data
PAPER_LAUNCH_US = 2.0           # contained in every prediction of the paper's attention models


def body_us(result):
    return 1e6 * sum(x.kernel_body_s for x in result.launches.values())


def predict(prog, arch, options, context, power_args, fill=None, data="gaussian"):
    """kernel body in us at the calibration clock, and at the predicted clock: of a sustained run with ``data`` operands, and of a short
    run with ``fill`` operands (None: the MI210, which holds its rated power after a few ms, runs at the sustained clock)"""
    import tilesight as sight
    from tilesight.power import predict as with_power, predict_run
    p = with_power(prog, arch, options=options, context=context, data=data, **power_args)
    out = dict(no_dvfs_us=body_us(sight.analyze(prog, arch, options=options, context=context)), dvfs_us=1e6 * p.kernel_body_s, dvfs_clock_mhz=p.f_eff_hz / 1e6,
               dvfs_board_w=p.power_w, limited_by=p.solution.limited_by, short_us=1e6 * p.kernel_body_s)
    if fill:
        out["short_us"] = 1e6 * predict_run(prog, arch, TIMED, WARMUP, options=options, context=context, data=fill, **power_args).mean_s
    return out


def launch_us(gpu):
    from tilesight.arch.measured_latency import SPECS
    return 1e6 * SPECS[gpu.lower()]["kernel_launch_s"]


# ------------------------------------------------------------------ GEMM
def _gemm(row):
    from flows.gemm import build
    try:
        args = build(row)
    except ValueError as e:
        return {"unsupported": str(e)}
    return predict(*args, fill=FILL.get(row["gpu"]), data="uniform" if row["gpu"] == "MI210" else "gaussian")


TOOLS = [("PipeWeave (stored)", "pipeweave_us"), ("NeuSight (stored)", "neusight_us"), ("Roofline (stored)", "roofline_us"), ("GenZ (stored)", "genz_us")]


def gemm_errors(gpu, rows):
    ok = [r for r in rows if r.get("no_dvfs_us", "") != ""]
    m = []
    # single-launch times contain the launch; sustained times are kernel bodies
    for name, rs, gt, launch in (("GEMM, single launch", ok, "single_launch_us", 1), ("GEMM, sustained", [r for r in ok if r["sustained_us"] != ""], "sustained_us", 0)):
        for label, col, add in [("paper", "paper_model_us", 0), ("refined, no DVFS", "no_dvfs_us", launch), ("refined, DVFS", "short_us" if launch else "dvfs_us", launch)] + [(n, c, 0) for n, c in TOOLS]:
            if rs and all(r.get(col, "") != "" for r in rs):
                m.append(C.score(gpu, name, label, [(float(r[col]) + add * float(r["launch_us"]), float(r[gt])) for r in rs]))
    return m


def gemm(gpu, out, nproc):
    data = [r for r in C.read_csv(C.SINGLE / ("gemm_a100.csv" if gpu == "A100" else "gemm.csv")) if r["gpu"] == gpu]
    paper_model, sustained, base = ({r["shape_id"]: r for r in C.read_csv(p) if r["gpu"] == gpu} for p in (PAPER / "gemm.csv", C.SUSTAINED / "gemm.csv", C.BASELINES / "gemm.csv"))
    data.sort(key=lambda r: -float(r["measured_us"]))                   # longest first
    rows = []
    for r, p in zip(data, C.pool_map(_gemm, data, nproc)):
        s = r["shape_id"]
        x = sustained.get(s, {})
        rows.append(dict(gpu=gpu, shape_id=s, single_launch_us=float(r["measured_us"]), sustained_us=x.get("measured_us", ""), sustained_clock_mhz=x.get("sm_clock_mhz", ""),
                         launch_us=launch_us(gpu), paper_model_us=float(paper_model[s]["tilesight_us"]), **p, **{c: base[s][c] for _, c in TOOLS}))
    C.write_csv(out / ("gemm_%s.csv" % gpu.lower()), rows)
    return gemm_errors(gpu, rows)


def combine_gemm(out, nproc):
    """the NVIDIA GPUs together"""
    rows = [r for g in ("h200", "b200", "b6000", "a100") for r in C.read_csv(out / ("gemm_%s.csv" % g))]
    return gemm_errors("H200+B200+B6000+A100", rows)


# ------------------------------------------------------------------ FlashAttention
def _fa3(r):
    """One actor per MMA warpgroup, with the tile the kernel's source chooses"""
    from tilesight.arch.h200_sxm import H200_SXM
    from tilesight.tilesight_new_api.program import Context, Options, examples
    from tilesight.tilesight_new_api.program.latency_model import H200_SXM_LATENCY
    prog = examples.fa3_ws_program(batch=int(r["batch"]), heads=int(r["heads"]), kv_heads=int(r["kv_heads"]), seq_len=int(r["seq_len"]), head_dim=int(r["head_dim"]))
    return predict(prog, H200_SXM().set_to_microbench(), Options(cache="fast", ii_mode="periodic_best"), Context(latency_model=H200_SXM_LATENCY), {}, fill="gaussian")


def _fa4(r):
    """The configuration of the kernel as its source chooses it: K-V stages from the 224 KiB of SMEM, sectioned LPT order, exp2 emulation"""
    from tilesight.arch.b200 import B200
    from tilesight.tilesight_new_api.program import Context, Options, examples
    from tilesight.tilesight_new_api.program.latency_model import B200_LATENCY
    heads, kv, d, section = (int(r[k]) for k in ("heads", "kv_heads", "head_dim", "l2_section"))
    tile_bytes = 128 * d * 2
    prog = examples.fa4_sm100_program(batch=int(r["batch"]), heads=heads, kv_heads=kv, seq_len=int(r["seq_len"]), head_dim=d,
                                      kv_stages=(224 * 1024 - 2 * (2 * tile_bytes)) // tile_bytes, mapper=lambda e: examples.sectioned_lpt_order(e, section),
                                      ex2_emu_fraction=examples.fa4_ex2_emu_fraction(128, *examples.fa4_ex2_emu_config(d, causal=True, pack_gqa=kv < heads)))
    return predict(prog, B200().set_to_microbench(), Options(cache="fast", ii_mode="periodic_best"), Context(latency_model=B200_LATENCY), {}, fill="gaussian")


def attention(kernel, gpu, fn, out, nproc):
    name = "%s_%s.csv" % (kernel.lower(), gpu.lower())
    data = sorted(C.read_csv(C.SUSTAINED / name), key=lambda r: -int(r["batch"]) * int(r["heads"]) * int(r["seq_len"]) ** 2)      # longest first
    flushed, short = ({r["shape_id"]: float(r["measured_us"]) for r in C.read_csv(C.SINGLE / f)} for f in (name, name.replace(".csv", "_short.csv")))
    paper_model = {r["shape_id"]: float(r["tilesight_us"]) for r in C.read_csv(PAPER / "fa_new.csv") if r["kernel"] == kernel}
    paper = {r["shape_id"]: float(r["measured_us"]) for r in C.read_csv(C.SINGLE / "flash_attention_paper.csv") if r["kernel"] == kernel == "FA4"}        # FA3: wall-clock, not a kernel time
    base = {r["shape_id"]: r for r in C.read_csv(C.BASELINES / name)} if kernel == "FA3" else {}
    rows = []
    for r, p in zip(data, C.pool_map(fn, data, nproc)):
        s = r["shape_id"]
        rows.append(dict(shape_id=s, head_dim=r["head_dim"], **(dict(in_paper=int(s in paper), paper_measured_us=paper.get(s, "")) if paper else {}), short_run_us=short[s], flushed_us=flushed[s], sustained_us=float(r["measured_us"]),
                         sustained_clock_mhz=r.get("sm_clock_mhz", ""), launch_us=launch_us(gpu), paper_model_us=paper_model[s], **p, **{k: float(v) for k, v in base.get(s, {}).items() if k != "shape_id"}))
    C.write_csv(out / (kernel.lower() + ".csv"), rows)
    return rows


def attention_errors(gpu, dataset, rows, gt, launch, paper_launch, dvfs="dvfs_us"):
    """launch, paper_launch: does the measured time contain a launch; the paper's model always includes one"""
    models = [("paper", "paper_model_us", (paper_launch - 1) * PAPER_LAUNCH_US), ("refined, no DVFS", "no_dvfs_us", launch * launch_us(gpu)), ("refined, DVFS", dvfs, launch * launch_us(gpu))]
    models += [(n, c, 0) for n, c in TOOLS if c in rows[0]]
    return [C.score(gpu, dataset, label, [(r[col] + add, r[gt]) for r in rows]) for label, col, add in models]


def fa3(out, nproc):
    rows = attention("FA3", "H200", _fa3, out, nproc)
    return [x for n, gt, dvfs in (("FA3, sustained", "sustained_us", "dvfs_us"), ("FA3, single launch", "short_run_us", "short_us"), ("FA3, L2 flushed before every launch", "flushed_us", "dvfs_us"))
            for x in attention_errors("H200", n, rows, gt, 1, 1, dvfs)]


def fa4(out, nproc):
    rows = attention("FA4", "B200", _fa4, out, nproc)
    new, old = ([r for r in rows if r["in_paper"] == x] for x in (0, 1))
    dim = {d: [r for r in rows if r["head_dim"] == d] for d in ("64", "128")}
    m = []
    for n, rs, gt, launch in (("FA4, sustained", rows, "sustained_us", 0), ("FA4, sustained, 108 new shapes", new, "sustained_us", 0), ("FA4, sustained, 24 shapes of the paper", old, "sustained_us", 0),
                              ("FA4, sustained, head dim 128", dim["128"], "sustained_us", 0), ("FA4, sustained, head dim 64", dim["64"], "sustained_us", 0),
                              ("FA4, single launch", rows, "short_run_us", 1), ("FA4, L2 flushed before every launch", rows, "flushed_us", 1),
                              ("FA4, L2 flushed before every launch, paper's measurement", old, "paper_measured_us", 1)):
        m += attention_errors("B200", n, rs, gt, launch, launch, "short_us" if gt == "short_run_us" else "dvfs_us")
    return m


# ------------------------------------------------------------------ distributed kernels, measured again in December 2026
FUSED, COLL = ("ag_gemm", "gemm_rs", "ulysses_attn"), ("all_reduce", "all_gather", "reduce_scatter", "all_to_all")
NAME = {"ag_gemm": "AG+GEMM", "gemm_rs": "GEMM+RS", "ulysses_attn": "Ulysses"}


def cases(*ops):
    base = {(r["gpu"], r["case_id"]): r for r in C.read_csv(C.BASELINES / "distributed.csv")}
    pred = {(r["setting"], r["gpu"], r["case_id"]): r["tilesight_ms"] for r in C.read_csv(PAPER / "dist.csv")}
    paper_model = {k[1:]: pred.get(("real_batch", *k[1:]), v) for k, v in pred.items() if k[0] == "paper"}      # same workload as the new runs
    rows = [r for r in C.read_csv(C.SUSTAINED / "distributed.csv") if r["op"] in ops]
    return [dict(r, paper_model_ms=paper_model[r["gpu"], r["case_id"]], **{b: base.get((r["gpu"], r["case_id"]), {}).get(b, "") for b in ("genz_ms", "pipeweave_ms")}) for r in rows]


def errors(rows, label, gpu, ops, variant="default", extra=()):
    """25 iterations (measured_ms, "short run") and about 4 s of iterations (sustained_ms), for the paper's model and the refined one"""
    rs = [r for r in rows if gpu in (r["gpu"], "H200+B200") and r["op"] in ops and r["variant"] == variant]
    m = []
    for run, gt, dvfs in (("short run", "measured_ms", "short_ms"), ("4 s run", "sustained_ms", "dvfs_ms")):
        for model, col in [("paper", "paper_model_ms"), ("refined, no DVFS", "no_dvfs_ms"), ("refined, DVFS", dvfs), ("refined", "refined_ms"), *extra]:
            p = [(float(r[col]), float(r[gt])) for r in rs if r.get(col, "") != ""]
            if p and (len(p) == len(rs) or model.endswith("(stored)")):
                m.append(C.score(gpu, "%s, %s" % (label, run), model, p))
    return m


def check_calibration():
    """the constants built into the model equal the microbenchmark results in data/model_inputs/calibration"""
    from tilesight.distributed import B200_NVLINK, H200_NVLINK, NVLSService, all_reduce_nvls

    def table(name, gpu):
        return [{k: float(v) for k, v in r.items() if k != "gpu"} for r in C.read_csv(C.INPUTS / "calibration" / (name + ".csv")) if r["gpu"] == gpu]
    for gpu, p in (("H200", H200_NVLINK), ("B200", B200_NVLINK)):
        t, size = {(r["reduce_gib"], r["multicast_gib"]): r["time_us"] * 1e-6 for r in table("nvls_four_points", gpu)}, 8 << 30
        nvls = NVLSService.from_timings(p.gpu, RANKS, size, reduce_s=t[8, 0], broadcast_s=t[0, 8], r3_w1_s=t[6, 2], r1_w3_s=t[2, 6], overhead_s=3 * LAUNCH_S)
        assert math.isclose(all_reduce_nvls(p, size, RANKS), all_reduce_nvls(p, size, RANKS, service=nvls), rel_tol=1e-12), gpu
        assert [(r["comm_sms"], r["receive_gbs"]) for r in table("multicast_sm_curve", gpu)] == [tuple(x) for x in p.multicast_curve], gpu
        [e] = table("link_endpoint", gpu)
        assert all(math.isclose(e[k], getattr(p, k), rel_tol=1e-12) for k in ("add_gbs", "store_pj", "add_pj", "multicast_pj")), gpu


def collectives(out, nproc):
    """bytes the kernels really move, the actual batch size, and the NVLS model for all-reduce; no DVFS (no tensor work)"""
    from tilesight.distributed import B200_NVLINK, H200_NVLINK, switch_collective
    check_calibration()
    rows = cases(*COLL)
    for r in rows:
        size = int(r["B"]) * int(r["seq_len"]) * int(r["H"]) // RANKS * int(r["D"]) * 2 if r["op"] == "all_to_all" else 2 * int(r["N"]) ** 2
        r["refined_ms"] = 1e3 * switch_collective(H200_NVLINK if r["gpu"] == "H200" else B200_NVLINK, r["op"], size, RANKS)
    C.write_csv(out / "collectives.csv", rows)
    m = []
    for op in COLL:
        for g in ("H200", "B200"):
            m += errors(rows, op.replace("_", "-"), g, (op,), extra=[("GenZ (stored)", "genz_ms")])
    m += errors(rows, "all collectives", "H200+B200", COLL, extra=[("GenZ (stored)", "genz_ms")])
    return m + errors([r for r in rows if r["pipeweave_ms"] != ""], "collectives PipeWeave supports", "H200+B200", COLL, extra=[("PipeWeave (stored)", "pipeweave_ms")])


def _fused(r):
    from flows.fused import predict_ms
    return predict_ms(r["gpu"], r["op"], *(int(r[k] or 0) for k in ("M", "K", "N", "comm_sms")))


def fused(out, nproc):
    rows = sorted(cases("ag_gemm", "gemm_rs"), key=lambda r: -int(r["M"]) * int(r["N"]))        # longest first
    rows = [dict(r, **p) for r, p in zip(rows, C.pool_map(_fused, rows, nproc))]
    C.write_csv(out / "fused.csv", rows)
    return [x for op in ("ag_gemm", "gemm_rs") for g in ("H200", "B200") for x in errors(rows, NAME[op], g, (op,))]


def _ulysses(key):
    from tilesight.distributed import B200_NVLINK, H200_NVLINK, Ulysses
    gpu, seq, heads = key
    link, case = H200_NVLINK if gpu == "H200" else B200_NVLINK, Ulysses(1, seq, heads)
    p = case.predict(link)
    s, rest = p.attention.solution, p.total_s - p.attention.kernel_body_s         # only the attention kernel depends on the clock
    return dict(no_dvfs_ms=1e3 * (p.attention.f_max_duration_s + rest), dvfs_ms=1e3 * p.total_s, short_ms=1e3 * case.predict_run(link, 20, 5), target_mhz=s.f_target_hz / 1e6, board_w=s.power.total_w, limited_by=s.limited_by)


def ulysses(out, nproc):
    rows = cases("ulysses_attn")

    def key(r):                                       # causal attention without shared KV heads: batch and heads are interchangeable
        return r["gpu"], int(r["seq_len"]), int(r["B"]) * int(r["H"])
    keys = sorted({key(r) for r in rows}, key=lambda k: -k[1] ** 2 * k[2])
    pred = dict(zip(keys, C.pool_map(_ulysses, keys, nproc)))
    rows = [dict(r, **pred[key(r)]) for r in rows]
    C.write_csv(out / "ulysses.csv", rows)
    return [x for v, n in (("offset", "Ulysses"), ("default", "Ulysses, original output order")) for g in ("H200", "B200") for x in errors(rows, n, g, ("ulysses_attn",), v)]


def combine(out, nproc):
    """all fused kernels and all 304 cases, with the rank-offset Ulysses kernel; run after the three experiments above"""
    rows = [r for n in ("collectives", "fused", "ulysses") for r in C.read_csv(out / (n + ".csv"))]
    rows = [dict(r, variant="default") for r in rows if r["op"] != "ulysses_attn" or r["variant"] == "offset"]
    for r in rows:
        if r["op"] in COLL:                           # the clock does not enter the collectives
            r["no_dvfs_ms"] = r["dvfs_ms"] = r["short_ms"] = r["refined_ms"]
        r["refined_ms"] = ""
    return [x for g in ("H200", "B200", "H200+B200") for x in errors(rows, "all fused kernels", g, FUSED)] + errors(rows, "all distributed cases", "H200+B200", FUSED + COLL)


def _prune(r):
    from flows.pruning import predict
    return predict(r)


def pruning(out, nproc):
    """slowdown of the best kept configuration against the best measured one, averaged over the search spaces"""
    from flows.pruning import keep, random_choice
    rows = C.read_csv(C.SUSTAINED / "pruning.csv")

    def config(r, framework):
        return (framework,) + tuple(r[k] for k in ("gpu", "ranks", "M", "K", "N", "tile_m", "tile_n", "tile_k", "stages", "group_m", "comm_sms"))
    jobs = {config(r, "TD" if r["framework"] == "NCCL" else r["framework"]): dict(r, framework="TD" if r["framework"] == "NCCL" else r["framework"]) for r in rows}
    order = sorted(jobs)
    random.Random(0).shuffle(order)                   # large kernels need up to 2 GB each: do not run them all at once
    pred = dict(zip(order, C.pool_map(_prune, [jobs[k] for k in order], nproc, fresh=True)))
    spaces = {}
    for r in rows:
        r.update(pred[config(r, "TD")][1] if r["framework"] == "NCCL" else pred[config(r, r["framework"])][0])
        spaces.setdefault(tuple(r[k] for k in ("set", "gpu", "framework", "ranks", "shape")), []).append(r)
    result = []
    for (part, gpu, fw, ranks, shape), s in spaces.items():
        kept, t = set(keep(s)), [float(r["measured_ms"]) for r in s]
        for r in s:
            r["kept"] = int(r["index"] in kept)
        best = min(t)
        result.append(dict(set=part, gpu=gpu, framework=fw, ranks=ranks, shape=shape, configs=len(s), kept=len(kept),
                           loss=100 * (min(x for x, r in zip(t, s) if r["kept"]) / best - 1), random_loss=100 * (random_choice(t, len(kept)) / best - 1)))
    C.write_csv(out / "pruning.csv", rows)
    C.write_csv(out / "pruning_spaces.csv", result)

    def group(name, sel):
        g = [x for x in result if sel(x)]
        return dict(space=name, n=len(g), configs=sum(x["configs"] for x in g), kept=sum(x["kept"] for x in g), loss=sum(x["loss"] for x in g) / len(g),
                    worst=max(x["loss"] for x in g), random_loss=sum(x["random_loss"] for x in g) / len(g))
    m = [group("%s, %s, %s GPUs" % (g, fw, n), lambda x: (x["set"], x["gpu"], x["framework"], x["ranks"]) == ("test", g, fw, n))
         for g in ("H200", "B200") for fw, n in (("TK", "8"), ("TK", "4"), ("TD", "8"), ("NCCL", "8"))]
    return m + [group("all test spaces", lambda x: x["set"] == "test"), group("development spaces", lambda x: x["set"] != "test")]


if __name__ == "__main__":
    name, out = sys.argv[1], Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    fn = dict(fa3=fa3, fa4=fa4, collectives=collectives, fused=fused, ulysses=ulysses, combine=combine, combine_gemm=combine_gemm, pruning=pruning)
    C.finish(out, name, gemm(name[5:].upper(), out, nproc) if name.startswith("gemm_") else fn[name](out, nproc))

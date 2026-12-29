"""Recompute one experiment of the paper on a CPU from the model in model/ and the measurements in data/.

usage: python exp.py {gemm,fa,cache,dist,vllm,fa_new} OUT_DIR [JOBS]        (normally started by ../run.py)

model/paper_calibration/ has the calibrations used for the results of the paper. "dist" also reports the errors with one H200 calibration and
batch-aware all-to-all.
"""
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["TILESIGHT_TENSOR_PADDING_SCOPE"] = "collective"
sys.path[:0] = [str(HERE / "model"), str(HERE), str(HERE.parent)]
import common as C  # noqa: E402

GPUS = ("A100", "B200", "B6000", "H200", "MI210")


def load_file(name):
    spec = importlib.util.spec_from_file_location(name, HERE / "model/paper_calibration" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def seed():
    import random
    import numpy as np
    random.seed(0)
    np.random.seed(0)          # the cache model samples tiles; one seed per job keeps results independent of JOBS


def use_paper_cdf():
    import tilesight.util.sdcm as sdcm
    sdcm.norm_cdf_approx_3 = load_file("sdcm_paper").norm_cdf_approx_3


# ------------------------------------------------------------------ GEMM (Figure 4)
def _gemm(row):
    from flows.gemm import predict_us
    seed()
    return predict_us(row)


def gemm(out, nproc):
    use_paper_cdf()
    base = {(r["gpu"], r["shape_id"]): r for r in C.read_csv(C.BASELINES / "gemm.csv")}
    data = C.read_csv(C.SINGLE / "gemm.csv")
    rows = [dict(gpu=r["gpu"], shape_id=r["shape_id"], measured_us=float(r["measured_us"]), tilesight_us=p,
                 **{b + "_us": base[r["gpu"], r["shape_id"]][b + "_us"] for b in ("pipeweave", "neusight", "roofline", "genz")})
            for r, p in zip(data, C.pool_map(_gemm, data, nproc))]
    C.write_csv(out / "gemm.csv", rows)
    nv = [r for r in rows if r["gpu"] != "MI210"]

    def err(rs, col):
        return C.mape([(float(r[col]), r["measured_us"]) for r in rs])
    m = [C.metric("Fig. 4: GEMM, 4 NVIDIA GPUs, MAPE", err(nv, "tilesight_us"), len(nv), 12.35)]
    for g, paper in (("A100", 18.72), ("B200", 14.94), ("B6000", 5.18), ("H200", 10.42), ("MI210", 23.4)):
        rs = [r for r in rows if r["gpu"] == g]
        m.append(C.metric("Fig. 4: GEMM, %s, MAPE" % g, err(rs, "tilesight_us"), len(rs), paper))
    for b, name, paper in (("pipeweave", "PipeWeave", 21.97), ("neusight", "NeuSight", 32.95), ("roofline", "Roofline", 33.85), ("genz", "GenZ", 34.89)):
        m.append(C.metric("Fig. 4: GEMM, baseline %s, MAPE" % name, err(nv, b + "_us"), len(nv), paper, note="stored baseline predictions"))
    return m


# ------------------------------------------------------------------ FA3 / FA4 (Figure 5)
def _fa(job):
    from flows.attention import predict_us
    row, schedule = job
    return predict_us(row, schedule)


def fa(out, nproc):
    jobs = [(r, s) for r in C.read_csv(C.SINGLE / "flash_attention_paper.csv") for s in ("periodic_best", "resource_ii")]
    rows = [dict(kernel=r["kernel"], gpu=r["gpu"], schedule=s, shape_id=r["shape_id"], measured_us=float(r["measured_us"]), tilesight_us=p)
            for (r, s), p in zip(jobs, C.pool_map(_fa, jobs, nproc))]
    C.write_csv(out / "fa.csv", rows)
    m = []
    for kernel, label, s, paper in (("FA3", "FA3 on H200", "periodic_best", 15.89), ("FA4", "FA4 on B200", "periodic_best", 9.01),
                                    ("FA3", "FA3 on H200, resource bound only", "resource_ii", 17.91), ("FA4", "FA4 on B200, resource bound only", "resource_ii", 18.40)):
        rs = [r for r in rows if (r["kernel"], r["schedule"]) == (kernel, s)]
        m.append(C.metric("Fig. 5: %s, wMAPE" % label, C.wmape([(r["tilesight_us"], r["measured_us"]) for r in rs]), len(rs), paper))
    return m


def fa_new(out, nproc):
    """the paper's models on the newer shapes, 132 for FA3 and 132 for FA4; ../refined compares against them"""
    data = [dict(r, kernel=k) for k, f in (("FA3", "fa3_h200.csv"), ("FA4", "fa4_b200.csv")) for r in C.read_csv(C.SUSTAINED / f)]
    data.sort(key=lambda r: -int(r["batch"]) * int(r["heads"]) * int(r["seq_len"]) ** 2)
    C.write_csv(out / "fa_new.csv", [dict(kernel=r["kernel"], shape_id=r["shape_id"], tilesight_us=p) for r, p in zip(data, C.pool_map(_fa, [(r, "periodic_best") for r in data], nproc))])
    return []


# ------------------------------------------------------------------ L2 hit rate (Figure 6)
CACHE = {"A100": ("a100_40g", "A100_40G", 30, 1.46), "H200": ("h200_sxm", "H200_SXM", 40, 0.86), "B200": ("b200", "B200", 83, 1.04), "B6000": ("b6000", "B6000", None, 0.78)}


def _cache(rows):
    import contextlib
    import io
    from tilesight.fused_op_dtype.matmul_fused_op_triton_swizzle import calculate_matmul_triton_swizzle_resource_utilization as model
    gpu = rows[0]["gpu"]
    mod, cls, l2_mb, _ = CACHE[gpu]
    chip = getattr(importlib.import_module("tilesight.arch." + mod), cls)().set_to_microbench()
    if l2_mb:
        chip.l2_capacity = l2_mb * 1024 * 1024          # effective capacity
    levels = {x: [1, 1, 1, 2] for x in ("in1", "in2", "out1")}
    res = []
    for r in rows:
        tile = [int(r["tile_" + d]) for d in "mnk"]
        seed()
        with contextlib.redirect_stdout(io.StringIO()):
            ret = model([int(r[d]) for d in "MNK"], tile, [tile[0] // 2, tile[1] // 2, tile[2]], 2, chip, levels, group_m=int(r["group_m"]))
        l2, dram = float(ret[-1]), float(ret[-2])
        res.append(dict(r, tilesight_hit_rate=(l2 - dram) / l2 if l2 > 0 else 0.0))
    return res


def cache(out, nproc):
    use_paper_cdf()
    data = C.read_csv(C.DATA / "hardware_counters/l2_hit_rate.csv")
    jobs = [rs[i:i + 30] for g in CACHE for rs in [[r for r in data if r["gpu"] == g]] for i in range(0, len(rs), 30)]
    rows = [r for part in C.pool_map(_cache, jobs, nproc) for r in part]
    C.write_csv(out / "cache.csv", rows)
    m = []
    for g, v in CACHE.items():
        d = [abs(r["tilesight_hit_rate"] - float(r["measured_hit_rate"])) for r in rows if r["gpu"] == g]
        m.append(C.metric("Fig. 6: L2 hit rate, %s, mean absolute error" % g, 100 * sum(d) / len(d), len(d), v[3], "pp"))
    return m


# ------------------------------------------------------------------ collectives and fused kernels (Figures 7, 8)
COLL, FUSED = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all"), ("ag_gemm", "gemm_rs", "ulysses_attn")


def _dist(job):
    setting, rows = job
    gpu, op = rows[0]["gpu"], rows[0]["op"]
    from flows import distributed as F
    if setting != "consistent" and gpu == "H200":
        F.H200_SXM = load_file("h200_sxm_20260510").H200_SXM
    seed()
    m = F.Machine(gpu, real_batch=setting == "real_batch")
    if setting == "paper" and (gpu, op) == ("B200", "all_to_all"):
        rows = [dict(r, B="1") for r in rows]
    return [F.predict_s(m, r) * 1000 for r in rows]


def dist(out, nproc):
    data, base = C.read_csv(C.SUSTAINED / "distributed_paper.csv"), {(r["gpu"], r["case_id"]): r for r in C.read_csv(C.BASELINES / "distributed_paper.csv")}
    groups = [sorted((r for r in data if (r["gpu"], r["op"]) == (g, op)), key=lambda r: r["case_id"]) for op in COLL + FUSED for g in ("H200", "B200")]
    jobs = [(s, rs) for s in ("paper", "consistent") for rs in groups]
    # ../refined compares with newer H200 runs of these two kernels, which use the batch size; the paper ran them with B = 1
    jobs += [("real_batch", rs) for rs in groups if rs[0]["gpu"] == "H200" and rs[0]["op"] in ("all_to_all", "ulysses_attn")]
    pred = C.pool_map(_dist, jobs, nproc, "spawn")       # a fresh process per job: the settings replace module globals
    rows = [dict(setting=s, gpu=r["gpu"], op=r["op"], case_id=r["case_id"], measured_ms=float(r["measured_ms"]), tilesight_ms=p,
                 genz_ms=base[r["gpu"], r["case_id"]]["genz_ms"], pipeweave_ms=base[r["gpu"], r["case_id"]]["pipeweave_ms"])
            for (s, rs), ps in zip(jobs, pred) for r, p in zip(rs, ps)]
    C.write_csv(out / "dist.csv", rows)

    def err(s, ops):
        p = [(r["tilesight_ms"], r["measured_ms"]) for r in rows if r["setting"] == s and r["op"] in ops]
        return C.wmape(p), len(p)
    m = []
    for label, ops, paper in (("Fig. 7: collectives", COLL, 12.22), ("Fig. 8: fused kernels", FUSED, 14.83)):
        m.append(C.metric(label + ", wMAPE", *err("paper", ops), paper))
        m.append(C.metric(label + ", wMAPE, one H200 calibration and batch-aware all-to-all", *err("consistent", ops), note="not in the paper"))
    return m


# ------------------------------------------------------------------ vLLM decode throughput (Figures 9, 10)
def _vllm(row):
    import contextlib
    import io
    seed()
    with contextlib.redirect_stdout(io.StringIO()):
        from flows.vllm import predict_tps
        return predict_tps(row, C.INPUTS / "routing_traces")


def vllm(out, nproc):
    data = C.read_csv(C.SUSTAINED / "vllm.csv")
    base = {(r["machine"], r["model"], r["batch"]): r["pipeweave_tps"] for r in C.read_csv(C.BASELINES / "vllm.csv")}
    rows = [dict(r, measured_tps=float(r["measured_tps"]), tilesight_tps=p, pipeweave_tps=base.get((r["machine"], r["model"], r["batch"]), "") if r["cohort"] == "nvidia_157" else "")
            for r, p in zip(data, C.pool_map(_vllm, data, nproc))]
    C.write_csv(out / "vllm.csv", rows)

    def err(rs, col="tilesight_tps"):
        return C.time_weighted_mape([(float(r[col]), r["measured_tps"], int(r["batch"])) for r in rs]), len(rs)
    nv = [r for r in rows if r["cohort"] == "nvidia_157"]
    both = [r for r in nv if r["pipeweave_tps"]]
    return [C.metric("Figs. 9, 10: vLLM throughput, all, wMAPE", *err(rows), 12.94),
            C.metric("Figs. 9, 10: vLLM, NVIDIA configurations", *err(nv), 12.98),
            C.metric("Figs. 9, 10: vLLM, NVIDIA MoE configurations", *err([r for r in nv if r["moe"] == "1"]), 9.54),
            C.metric("Figs. 9, 10: vLLM, configurations PipeWeave supports: TileSight", *err(both), 14.12),
            C.metric("Figs. 9, 10: vLLM, configurations PipeWeave supports: PipeWeave", *err(both, "pipeweave_tps"), 30.68, note="stored baseline predictions")]


if __name__ == "__main__":
    name, out = sys.argv[1], Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    C.finish(out, name, {"gemm": gemm, "fa": fa, "fa_new": fa_new, "cache": cache, "dist": dist, "vllm": vllm}[name](out, int(sys.argv[3]) if len(sys.argv) > 3 else 8))

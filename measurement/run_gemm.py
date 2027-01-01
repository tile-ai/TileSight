"""GEMM times with the CUTLASS profiler (NVIDIA) or ckProfiler (MI210).

    python run_gemm.py H200 --profiler path/to/cutlass_profiler --run short     --out gemm_h200.csv
    python run_gemm.py H200 --profiler path/to/cutlass_profiler --run sustained --out gemm_h200_sustained.csv
    python run_gemm.py H200 --profiler path/to/cutlass_profiler --run short --search --shapes my_shapes.csv --out best.csv
    python run_gemm.py MI210 --profiler path/to/ckProfiler --run short --out gemm_mi210.csv

By default the script measures the shapes and kernels of ../data/single_launch/gemm.csv (gemm_a100.csv for the A100).
--shapes takes a CSV with columns M, N, K, together with --search. --search runs every matching kernel of the profiler build with both raster orders
and the swizzle sizes 1, 2, 4, 8, and keeps the fastest run. The kernels of Fig. 4 were chosen in this way.
As in the paper, a setting where a stream-K kernel is the fastest is left out. --stream-k measures only the stream-K kernels, for examples/stream_k.py.
The output has all columns that the model reads, see predict.py and make_tables.py.
short: 5 warm-up and 10 timed launches. sustained: 1 s of back-to-back launches with Gaussian data.
Not covered: sustained runs on the MI210 (see ../docs/data.md), stream-K on the B6000 (needs a CUTLASS built for stream-K), and two H200 shapes without a
recorded tile order, which the default mode skips.
Add --dry-run to print the commands.
"""
import argparse, csv, re, subprocess, sys, tempfile
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data/single_launch"
# data types of A, B, C, D; L2 size given to the profiler (KiB), which rotates over buffers of more than 3x this size; kernels tried by --search
GPUS = {"A100": ("f16 f16 f16 f16", 40960, "cutlass_tensorop*h16816gemm*align8"),
        "B6000": ("f16 f16 f16 f16", 131072, "cutlass_tensorop*h16816gemm*align8"),
        "H200": ("bf16 bf16 void bf16", 51200, "cutlass3x_sm90_tensorop_gemm_bf16_bf16*ntn_align8*"),
        "B200": ("f16 f16 f16 f16", 129024, "cutlass3x_sm100_tensorop_gemm_f16_f16_f16_f16_f16*ntn*")}
RUN = {"short": ["--warmup-iterations=5", "--profiling-iterations=10"],
       "sustained": ["--warmup-iterations=50", "--profiling-iterations=0", "--profiling-duration=1000", "--dist=gaussian,mean:0,stddev:1,scale:-1"]}


ORDERS = [(o, str(w)) for o in ("along_m", "along_n") for w in (1, 2, 4, 8)]


def cutlass(a, r, tmp):
    if not a.search and not r["raster_order"]:
        print("M%s_N%s_K%s skipped, its tile order is not in the table. Measure it with --search --shapes" % (r["M"], r["N"], r["K"]), file=sys.stderr)
        return None
    types, llc, kernels = GPUS[a.gpu]
    out, best = Path(tmp) / "out", None
    for order, swizzle in ORDERS if a.search else [(r["raster_order"], r["swizzle_size"])]:
        cmd = [a.profiler, "--operation=gemm", "--providers=cutlass", "--verification-enabled=false", "--m=" + r["M"], "--n=" + r["N"], "--k=" + r["K"],
               *("--%s=%s:%s" % (x, t, "row" if x == "B" else "column") for x, t in zip("ABCD", types.split())),
               "--llc-capacity=%d" % llc, *RUN[a.run], "--output=%s" % out, "--raster_order=" + order, "--swizzle_size=" + swizzle]
        cmd += ["--kernels=" + (a.kernels or kernels)] if a.search else ["--kernels=" + r["kernel"], "--cluster_m=" + r["cluster_m"], "--cluster_n=" + r["cluster_n"]]
        print(" ".join(cmd), flush=True)
        if a.dry_run:
            continue
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        runs = [x for x in csv.DictReader(open(str(out) + ".gemm.csv")) if x["Status"].lower() in ("success", "passed", "") and float(x["Runtime"] or 0) > 0]
        if a.stream_k:
            runs = [x for x in runs if "stream_k" in x["Operation"]]
        fastest = min(runs, key=lambda x: float(x["Runtime"]), default=None)
        if fastest is None or (a.search and not a.stream_k and "stream_k" in fastest["Operation"]):
            continue
        if best is None or float(fastest["Runtime"]) < float(best["Runtime"]):
            best = fastest
    if best is None:
        return None
    got = lambda *names: next((best[n] for n in names if best.get(n)), "")
    name = best["Operation"]
    return dict(dtype=types.split()[0].replace("f16", "fp16").replace("bfp16", "bf16"), tile_m=got("cta_m"), tile_n=got("cta_n"), tile_k=got("cta_k"), stages=got("stages") or r.get("stages", ""),
                math_path=r.get("math_path") or ("wgmma" if "sm90" in name else "h16816" if "h16816" in name else "tensorop"), cluster_m=got("cluster_m"), cluster_n=got("cluster_n"),
                raster_order=got("raster_order", "RasterOrder"), swizzle_size=got("swizzle_size", "SwizzleSize"), kernel=name, measured_us=float(best["Runtime"]) * 1e3)


def ck(a, r, tmp):
    if a.run != "short":
        sys.exit("ckProfiler has no timed-duration mode: use rocprofv3 --kernel-trace around ckProfiler with many iterations")
    m, n, k = r["M"], r["N"], r["K"]
    # fp16, A[m,k] B[k,n], no verification, uniform data, one process; strides; no split-K; 5 warm-up and 10 timed launches over 4 GB of buffers
    cmd = [a.profiler, "gemm_universal", "1", "0", "0", "2", "0", "1", m, n, k, k, n, n, "1", "5", "10", "4096"]
    print(" ".join(cmd), flush=True)
    return None if a.dry_run else ck_best(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)


def ck_best(text):
    """the fastest instance of a ckProfiler output"""
    best = None
    for line in text.splitlines():
        ms, field = re.search(r"([\d.]+) ms\b", line), lambda k: (re.search(k + r": *([\w]+)", line) or ["", ""])[1]
        if line.startswith("Perf") and ms and (best is None or float(ms[1]) * 1e3 < best["measured_us"]):
            tile, name = field("BlkTile").split("x"), re.search(r"(DeviceGemm\S+<[^>]+>)", line)
            best = dict(dtype="fp16", tile_m=tile[0], tile_n=tile[1], tile_k=tile[2], stages=field("BlkGemmPipelinePrefetchStages"), math_path="xdl", cluster_m="1", cluster_n="1",
                        swizzle_size="1", threads=field("BlkSize"), mfma_shape=field("WaveTile"), kernel=name[1] if name else "", measured_us=float(ms[1]) * 1e3)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gpu", choices=[*GPUS, "MI210"]); ap.add_argument("--profiler", required=True); ap.add_argument("--run", choices=list(RUN), required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--shapes"); ap.add_argument("--search", action="store_true"); ap.add_argument("--stream-k", action="store_true"); ap.add_argument("--kernels"); ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.shapes and not (a.search or a.gpu == "MI210"):
        ap.error("--shapes needs --search")
    if a.stream_k and not (a.search and a.gpu in ("H200", "B200")):
        ap.error("--stream-k needs --search, on the H200 or the B200")
    rows = [r for r in csv.DictReader(open(a.shapes or DATA / ("gemm_a100.csv" if a.gpu == "A100" else "gemm.csv"))) if a.shapes or r["gpu"] == a.gpu][:a.limit]
    cols = ["gpu", "shape_id", "M", "N", "K", "dtype", "tile_m", "tile_n", "tile_k", "stages", "math_path", "cluster_m", "cluster_n", "raster_order", "swizzle_size", "threads", "kernel", "measured_us", "note", "mfma_shape", "run"]
    with tempfile.TemporaryDirectory() as tmp:
        f = None if a.dry_run else open(a.out, "w", newline="")
        w = f and csv.DictWriter(f, cols, lineterminator="\n")
        if w:
            w.writeheader()
        for r in rows:
            m = (ck if a.gpu == "MI210" else cutlass)(a, r, tmp)
            if w and m:
                w.writerow(dict(gpu=a.gpu, shape_id="M%s_N%s_K%s" % (r["M"], r["N"], r["K"]), M=r["M"], N=r["N"], K=r["K"], run=a.run, **m)); f.flush()


if __name__ == "__main__":
    main()

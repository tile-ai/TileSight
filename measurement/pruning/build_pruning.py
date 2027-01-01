"""Build the ThunderKittens AG+GEMM kernel once for each tile and pipeline configuration of the pruning experiment.

    TK_ROOT=path/to/ThunderKittens python build_pruning.py H200|B200 [--jobs 4]        (commit 4b0aa30d, needs nvcc and PyTorch)

One build per row grouping (1, 4, 12), number of stages (2 to 5), and tile width (128, 256) that appears in ../../data/sustained/pruning.csv.
The number of communication SMs is a launch argument.
"""
import argparse, csv, os, re, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("gpu", choices=["H200", "B200"]); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--ranks", type=int, default=8); ap.add_argument("--limit", type=int)
a = ap.parse_args()
HERE, TK = Path(__file__).resolve().parent, Path(os.environ["TK_ROOT"]).resolve()
target = {"H200": "H100", "B200": "B200"}[a.gpu]
src = (TK / "kernels/parallel/ag_gemm" / ("ag_gemm_%s.cu" % target.lower())).read_text()
rows = [r for r in csv.DictReader(open(HERE.parents[1] / "data/sustained/pruning.csv")) if (r["gpu"], r["framework"], r["ranks"]) == (a.gpu, "TK", str(a.ranks))]
configs = sorted({(int(r["group_m"]), int(r["stages"]), int(r["tile_n"])) for r in rows})[:a.limit]


def build(c):
    group, stages, tile_n = c
    s = src
    for name, value in (("NUM_DEVICES", a.ranks), ("SUPER_M", group), ("PIPELINE_STAGES", stages), ("COL_BLOCK", tile_n)):
        s, n = re.subn(r"(static constexpr int %s = )\d+;" % name, r"\g<1>%d;" % value, s)
        assert n == 1, "unexpected ThunderKittens source: " + name
    if a.gpu == "H200" and stages == 3:
        # the output buffer takes the place of the last stage: with 3 stages its first reuse is not at k = stages - 1
        old = re.search(r"if \(red_idx == globals::PIPELINE_STAGES - 1\) \{[^\n]*", s)
        assert old, "unexpected ThunderKittens source: output reuse"
        s = s.replace(old[0], "if (red_idx < globals::PIPELINE_STAGES && stage == globals::PIPELINE_STAGES - 1) {")
    d = HERE / "build" / ("%s_p%d_g%d_s%d_n%d" % (a.gpu, a.ranks, *c)); d.mkdir(parents=True, exist_ok=True)
    if c != configs[0]:
        s = s.replace("    BIND_TK_PARALLEL_TENSOR(m);", "")             # pybind11 registers the tensor type once per process
    (d / "k.cu").write_text(s)
    (d / "Makefile").write_text("SRC := k.cu\nOUT := _C.so\nCMD := true\nCONFIG := pytorch\nNVCCFLAGS := -DNDEV=%d\ninclude %s/kernels/common.mk\n" % (a.ranks, TK))
    with open(d / "build.log", "w") as log:
        ok = subprocess.run(["make", "-B", "-C", str(d), "GPU=" + target], stdout=log, stderr=subprocess.STDOUT).returncode == 0
    print(d.name, "ok" if ok else "failed, see build.log", flush=True)
    return ok


with ThreadPoolExecutor(a.jobs) as pool:
    raise SystemExit(0 if all(list(pool.map(build, configs))) else 1)

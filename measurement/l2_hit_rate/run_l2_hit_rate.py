"""L2 hit rates of a persistent GEMM from the hardware counters (Fig. 6): one ncu run per case.

    python run_l2_hit_rate.py H200 --out l2_hit_rate_h200.csv

Cases: 30 shapes x 39 tilings, read from ../../data/hardware_counters/l2_hit_rate.csv. Needs ncu with access to the counters, PyTorch, and Triton.
hit rate = 1 - bytes read from DRAM / bytes read from the L2. A rerun skips the cases that are already in the output.
"""
import argparse, csv, io, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# counters of the bytes that the SMs read from the L2, and the unit in bytes; counter of the bytes read from DRAM
COUNTERS = {"A100": (["l1tex__m_xbar2l1tex_read_bytes.sum"], 1, "dram__bytes_read.sum"),
            "H200": (["lrc__xbar2gpc_sectors_op_read.sum"], 32, "dram__bytes_read.sum"),
            "B200": (["lrc__xbar2gpc_sectors_op_read.sum"], 32, "dram__bytes_read.sum"),
            "B6000": (["lts__t_sectors_srcunit_tex_op_read.sum", "lts__t_sectors_srcunit_tex_op_atom.sum"], 32, "dram__bytes_op_read.sum")}
CASE = ["M", "N", "K", "tile_m", "tile_n", "tile_k", "group_m"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("gpu", choices=sorted(COUNTERS)); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int); ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
l2, unit, dram = COUNTERS[a.gpu]
cases = [[r[c] for c in CASE] for r in csv.DictReader(open(HERE.parents[1] / "data/hardware_counters/l2_hit_rate.csv")) if r["gpu"] == a.gpu][:a.limit]
done = {tuple(r[c] for c in CASE) for r in csv.DictReader(open(a.out))} if os.path.exists(a.out) else set()
if not done and not a.dry_run:
    open(a.out, "w").write(",".join(["gpu", *CASE, "l2_read_bytes", "dram_read_bytes", "measured_hit_rate"]) + "\n")
for i, c in enumerate(cases):
    if tuple(c) in done:
        continue
    cmd = ["ncu", "--csv", "--page", "raw", "--print-units", "base", "--metrics", ",".join([*l2, dram]), "--target-processes", "all",
           "--kernel-name", "matmul_kernel", "--launch-count", "1", sys.executable, str(HERE / "persistent_gemm.py"), *c]
    if a.dry_run:
        print(" ".join(cmd)); continue
    p = subprocess.run(cmd, capture_output=True, text=True)
    table = list(csv.DictReader(io.StringIO("\n".join(x for x in p.stdout.splitlines() if x.startswith('"')))))
    row = next((r for r in table if r.get("ID", "").isdigit()), None)
    if row is None:
        sys.exit("no counters for %s\n%s%s" % (c, p.stdout[-2000:], p.stderr[-2000:]))
    value = lambda name: float(row[name].replace(",", ""))
    read, miss = unit * sum(map(value, l2)), value(dram)
    hit = max(0.0, min(1.0, 1 - miss / read)) if read else 0.0
    with open(a.out, "a") as f:
        f.write(",".join([a.gpu, *c, str(read), str(miss), "%.4f" % hit]) + "\n")
    print("%d/%d %s hit rate %.4f" % (i + 1, len(cases), " ".join(c), hit), flush=True)

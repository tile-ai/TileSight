"""Effective L2 capacity: sweep the size of a working set, and find where the read bandwidth starts to fall.

    python l2_capacity.py --arch sm_90 --max-mb 100 --out my_gpu.csv      measure (needs nvcc and an idle GPU)
    python l2_capacity.py data/*.csv                                      read stored sweeps (CPU only)

The sweep has steps of 128 KiB by default (--step 1). A coarser step is faster.
"""
import argparse, csv, statistics as st, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sweep(a):
    with tempfile.TemporaryDirectory() as tmp, open(a.out, "w") as f:
        exe = Path(tmp) / "l2_capacity"
        subprocess.run([a.nvcc, "-O3", "-std=c++17", "-arch=" + a.arch, str(HERE / "l2_capacity.cu"), "-o", str(exe)], check=True)
        f.write("Data_Size_MB,Bandwidth_GBs\n")
        sizes = list(range(int(a.min_mb * 8), int(a.max_mb * 8) + 1, a.step))
        for i in range(0, len(sizes), 32):
            out = subprocess.run([str(exe), *map(str, sizes[i:i + 32])], check=True, capture_output=True, text=True).stdout
            f.write(out); f.flush()
            print(out.splitlines()[-1], flush=True)


def read_sweep(path):
    """bandwidth inside and beyond the L2 (GB/s), and the size where it starts to fall (MiB).
    The fall starts when the misses need more than the HBM bandwidth, so this size is an upper bound of the capacity. The bandwidth
    keeps falling beyond the physical size, because some lines still hit."""
    p = [(float(r["Data_Size_MB"]), float(r["Bandwidth_GBs"])) for r in csv.DictReader(open(path))]
    size, bw = [x[0] for x in p], [st.median(x[1] for x in p[max(0, i - 1):i + 2]) for i in range(len(p))]        # median of 3
    start = next(i for i, s in enumerate(size) if s >= min(16, size[-1] / 4))              # skips the smaller L1.5 cache
    top, low = st.median(bw[start:start + max(3, len(bw) // 20)]), st.median(bw[-max(3, len(bw) // 10):])
    fall = next(i for i in range(start, len(bw)) if bw[i] < low + 0.95 * (top - low))
    return dict(bandwidth_gbs=top, beyond_gbs=low, capacity_mib=size[fall])


def analyze(path):
    r = read_sweep(path)
    print("%-28s L2 %6.0f GB/s   beyond the L2 %5.0f GB/s   falls from %6.1f MiB" % (Path(path).name, r["bandwidth_gbs"], r["beyond_gbs"], r["capacity_mib"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="*"); ap.add_argument("--out"); ap.add_argument("--arch", help="sm_80, sm_90, sm_100, sm_120"); ap.add_argument("--nvcc", default="nvcc")
    ap.add_argument("--min-mb", type=float, default=1); ap.add_argument("--max-mb", type=float, default=100, help="about twice the L2"); ap.add_argument("--step", type=int, default=1, help="in 128 KiB")
    a = ap.parse_args()
    if a.out:
        if not a.arch:
            ap.error("--arch is required to measure")
        sweep(a); a.csv.append(a.out)
    for f in a.csv:
        analyze(f)


if __name__ == "__main__":
    main()

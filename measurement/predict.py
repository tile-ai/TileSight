"""Predict the cases of your own CSV with the refined model, and compare with the measured times. CPU only.

    python predict.py gemm gemm_short.csv --run short             output of run_gemm.py
    python predict.py fa3 fa3_sustained.csv --run sustained        output of run_flash_attention.py, or fa4

The columns are those of ../data/single_launch. measured_us may be empty: then the script only predicts.
"""
import argparse, csv, sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "refined"))
import exp  # noqa: E402

MODEL = {"gemm": exp._gemm, "fa3": exp._fa3, "fa4": exp._fa4}


def predict(job):
    kernel, row = job
    if "stream_k" in row.get("kernel", ""):
        return {"unsupported": "stream-K kernel, see examples/stream_k.py"}
    return MODEL[kernel](row)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kernel", choices=MODEL); ap.add_argument("csv"); ap.add_argument("--run", choices=["short", "flushed", "sustained"], required=True)
    ap.add_argument("--out"); ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    with Pool(a.jobs) as pool:
        pred = pool.map(predict, [(a.kernel, r) for r in rows], chunksize=1)
    pairs = []
    for r, p in zip(rows, pred):
        if "unsupported" in p:
            r["predicted_us"] = ""
            print("%-28s not supported: %s" % (r["shape_id"], p["unsupported"]))
            continue
        gpu = r.get("gpu") or {"fa3": "H200", "fa4": "B200"}[a.kernel]
        # the sustained times of GEMM and FA4 do not contain the launch of the kernel, all others do
        launch = 0 if a.run == "sustained" and a.kernel != "fa3" else exp.launch_us(gpu)
        r["predicted_us"] = p["short_us" if a.run == "short" else "dvfs_us"] + launch
        if r.get("measured_us"):
            pairs.append((r["predicted_us"], float(r["measured_us"])))
        print("%-28s predicted %9.1f us   measured %9s" % (r["shape_id"], r["predicted_us"], "%.1f us" % float(r["measured_us"]) if r.get("measured_us") else "-"))
    if pairs:
        print("MAPE %.1f%%, wMAPE %.1f%%, %d cases" % (100 * sum(abs(p / m - 1) for p, m in pairs) / len(pairs), 100 * sum(abs(p - m) for p, m in pairs) / sum(m for _, m in pairs), len(pairs)))
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()

"""Fit the power model of one GPU to the microbenchmark runs in data/<gpu>/ or in your own folder, and compare with the calibration the model uses.

usage: python calibrate.py {a100,h200,b200,b6000} [--data my_runs/] [--out model.json]        (CPU only, 5 to 60 s)
"""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "refined/model"
SHIPPED = {"a100": "a100_pcie", "h200": "h200_sxm", "b200": "b200_feed", "b6000": "b6000"}
# set from other measurements, see README.md
CUBLAS = "set from the power of cuBLAS GEMMs"                     # H200: memory rail and die limit differ between streaming loads and GEMMs
SEPARATE = {"p_fast_w": "short_runs.sh", "window_s": "short_runs.sh", "p_idle_w": "idle board power"}


def run(*cmd, **env):
    subprocess.run([sys.executable, *map(str, cmd)], check=True, stdout=subprocess.DEVNULL, cwd=HERE,
                   env=dict(os.environ, PYTHONPATH=str(MODEL), **env))


def fit(gpu, d, tmp):
    out = Path(tmp) / "model.json"
    files = lambda *n: [d / (x + ".jsonl") for x in n]
    if gpu == "a100":
        run("fit_a100.py", *files("calib", "supp_cp", "feed", "warps", "vf"), "--out", out)
    elif gpu == "b6000":
        run("fit_ubench.py", *files("calib", "supp_cp"), "--name", "b6000", "--out", tmp, "--l2-core", "--no-logo")
        out = Path(tmp) / "power_model_b6000.json"
    elif gpu == "h200":
        run("fit_powerbench.py", "h200", *files("calib", "supp", "supp2", "thermal", "cuda"), "--split", d / "level_split.json", "--out", out)
    else:
        run("fit_powerbench.py", "b200", *files("calib", "cuda", "repeat", "supp", "l15", "thermal"), "--split", d / "level_split.json", "--out", out)
        if not (d / "gemm_pipeline.jsonl").exists():
            print("no gemm_pipeline.jsonl: the energy of moving tiles through a pipelined loop is not fitted")
            return json.loads(out.read_text())
        feed = Path(tmp) / "feed.json"
        run("fit_pipeline.py", *files("gemm_pipeline"), "--l15", "l2", "--out", feed, BASE_MODEL=str(out))
        m, f = json.loads(out.read_text()), json.loads(feed.read_text())
        e = m["e_die_j"]
        e.update(tma_feed_byte=f["e_feed_pj_per_byte"] * 1e-12, mma_kblock=f["e_kblock_nj"] * 1e-9, tma_feed_l15_byte=e["tma_l2_byte"] - e["tma_l15_byte"])
        out.write_text(json.dumps(m))
    return json.loads(out.read_text())


def flat(d, path=""):
    if isinstance(d, (dict, list)):
        return {k: v for a, b in (d.items() if isinstance(d, dict) else enumerate(d)) for k, v in flat(b, "%s/%s" % (path, a) if path else str(a)).items()}
    return {path: d}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gpu", choices=sorted(SHIPPED)); ap.add_argument("--data", help="folder with the same file names as data/<gpu>/"); ap.add_argument("--out")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        new = fit(a.gpu, Path(a.data).resolve() if a.data else HERE / "data" / a.gpu, tmp)
    if a.out:
        Path(a.out).write_text(json.dumps(new, indent=1, sort_keys=True) + "\n")
    old = flat({k: v for k, v in json.loads((MODEL / "tilesight/power/calib" / (SHIPPED[a.gpu] + ".json")).read_text()).items() if k not in ("provenance", "name")})
    new = flat(new)
    number = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    both = [k for k in old if number(old[k]) and number(new.get(k))]
    far = [k for k in both if abs(new[k] - old[k]) > 1e-3 * max(abs(old[k]), abs(new[k]))]
    print("%s: %d of %d fitted values agree with the calibration in use within 0.1%%" % (a.gpu, len(both) - len(far), len(both)))
    for k in far:
        print("  %-30s refit %-12.5g in use %-12.5g %s" % (k, new[k], old[k], CUBLAS if a.gpu == "h200" else "set to the highest clock / power seen in the runs"))
    rest = sorted({k if k in SEPARATE else k.split("/")[0] if not k.startswith("data_factors") else "/".join(k.split("/")[:2]) for k in old if k not in new and old[k] is not None})
    print("  not fitted here:", ", ".join("%s (%s)" % (k, SEPARATE[k]) if k in SEPARATE else k for k in rest) or "none")


if __name__ == "__main__":
    main()

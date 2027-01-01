"""Fit the energy of the GEMM pipeline from gemm_pipeline.py: non-negative least squares of the excess power
(measured - base model, at each run's own clock) on
  tma_feed_byte   TMA bytes of loads whose stage buffer feeds tensor ops, x v^2 x the mem_path data factor   (pJ/B at v = 1)
  mma_kblock      K-block handshakes per CTA (full / empty mbarriers, commit), x v^2                         (nJ)
With --l15 l2, the L1.5-hit bytes of fed loads are charged at the L2-hit energy. Runs without a pipeline enter with zero
features: their excess is the error of the base model. No kernel of the evaluation is used.

usage: python fit_pipeline.py <analysis>.jsonl ... [--l15 l2|keep] [--out feed.json]        (BASE_MODEL = the base model)"""
import argparse, json, os, statistics, sys

import numpy as np
from scipy.optimize import nnls

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "refined", "model")]
GEMM = {"gemm2": (256, 256, 2), "gemm2_m128": (128, 256, 2), "gemm1": (128, 256, 1)}


def features(x, pm, l15_mode):
    v = pm.vf(min(pm.f_max_hz, x["f_nvml"] * 1e6))
    d_mem = pm.data_factor(x["pattern"], "tma_l2_byte")
    if x["kind"] in GEMM:
        m, n, cg = GEMM[x["kind"]]
        r_feed = x["tma_tbs"] * 1e12
        r_kb = x["tflops"] * 1e12 / (2.0 * m * n * 64 / cg)          # K blocks per second, summed over CTAs
    else:
        r_feed = r_kb = 0.0
    fixed = 0.0
    if l15_mode == "l2" and r_feed > 0:
        e = dict(pm.e_die_j)
        l15_w = x["terms"].get("tma_l15_byte", 0.0)                   # model W of the L1.5-hit bytes
        fixed = l15_w * (e["tma_l2_byte"] / e["tma_l15_byte"] - 1.0)
    return v * v * d_mem * r_feed * 1e-12, v * v * r_kb * 1e-9, fixed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis", nargs="+")
    ap.add_argument("--l15", default="keep", choices=("keep", "l2"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--exclude_epilogue", type=int, default=1)
    ap.add_argument("--coef", default=None, help="a --out json: evaluate its coefficients instead of fitting")
    a = ap.parse_args()
    from tilesight.power import PowerModel
    pm = PowerModel.load(os.environ.get("BASE_MODEL", os.path.join(HERE, "power_model.json")))
    rows = [json.loads(l) for p in a.analysis for l in open(p)]
    rows = [x for x in rows if not (a.exclude_epilogue and x["kind"] in GEMM and x["gap2"] & 1)]
    X, y = [], []
    for x in rows:
        f1, f2, fixed = features(x, pm, a.l15)
        X.append([f1, f2])
        y.append(x["p_meas"] - x["p_model"] - fixed)
    X, y = np.array(X), np.array(y)
    if a.coef:   # evaluate a fit on other rows (out of sample: another board, another plan)
        c = json.load(open(a.coef))
        coef = np.array([c["e_feed_pj_per_byte"], c["e_kblock_nj"]])
    else:
        coef, _ = nnls(X, y)
    res = y - X @ coef
    print("e_feed = %.2f pJ/B (v = 1, x mem_path data factor), e_kblock = %.1f nJ per K block per CTA; l15 %s; %d rows"
          % (coef[0], coef[1], a.l15, len(rows)))
    print("residual W: rms %.1f, mean %+.1f" % (float(np.sqrt(np.mean(res ** 2))), float(np.mean(res))))
    groups = {}
    for x, r, yy in zip(rows, res, y):
        key = (x["kind"], x["gap2"] if x["kind"] in GEMM else ("loader" if x["tma_tbs"] > 0 else "resident"))
        groups.setdefault(key, []).append((yy, r, x["dyn_w"]))
    print("| kind | config | n | excess W (mean) | residual W after the terms | as kappa after |")
    print("|---|---|---:|---:|---:|---:|")
    for key in sorted(groups, key=str):
        g = groups[key]
        print("| %s | %s | %d | %+.1f | %+.1f | %.3f |" % (key[0], key[1], len(g), statistics.mean(t[0] for t in g),
                                                       statistics.mean(t[1] for t in g),
                                                       1 + statistics.mean(t[1] / t[2] for t in g)))
    if a.out:
        json.dump({"e_feed_pj_per_byte": coef[0], "e_kblock_nj": coef[1], "l15": a.l15, "n_rows": len(rows),
                   "residual_rms_w": float(np.sqrt(np.mean(res ** 2))), "sources": a.analysis}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

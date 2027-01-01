"""Fit the A100 power model: the V-F curve is free at 8 clocks, the energies come from non-negative least squares.
Runs with two units at once (tag E_mix) are held out.

usage: python fit_a100.py calib.jsonl supp_cp.jsonl feed.jsonl warps.jsonl vf.jsonl --out model.json"""
import argparse, json, os, sys
import numpy as np
from scipy.optimize import minimize, nnls

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "refined", "model")]
import ubench_lib as F  # noqa: E402

F.MODE_EVENTS.update(mma_f16h_k=("tensor_flop_f16acc",))
MEM = ("dram_rd_byte", "dram_wr_byte")
T_REF, K_TEMP = 64.0, 1.60              # C, W/C: one load below the power limit, measured cold and hot
KNOTS = np.array([730, 850, 950, 1050, 1150, 1250, 1330, 1410.0]) * 1e6


def matrices(runs, v_knots, cols):
    f, n = np.array([r.f_hz for r in runs]), np.array([r.sms for r in runs])
    v = np.interp(f, KNOTS, v_knots)
    e = np.array([[r.rates.get(ev, 0.0) if p in ("*", r.pattern) else 0.0 for ev, p in cols] for r in runs])
    mem = np.array([[1.0 if ev in MEM else 0.0 for ev, _ in cols]])
    x = np.c_[np.ones(len(runs)), v, v * v * f, v * v * f * n, e * (mem + (1 - mem) * (v * v)[:, None])]
    return x, np.array([r.p_w for r in runs]) - K_TEMP * (np.array([r.t_c for r in runs]) - T_REF) * v


def solve(runs, v_knots, cols):
    x, y = matrices(runs, v_knots, cols)
    scale = np.maximum(abs(x).max(0), 1e-30)
    c, _ = nnls(x / scale, y)
    return c / scale, float(np.sqrt(np.mean((y - x @ (c / scale)) ** 2)))


def curve(d):
    return 1 - np.r_[np.cumsum(np.abs(d)[::-1])[::-1], 0]       # rises to 1 at 1410 MHz


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = [r for r in F.load_runs(a.runs, p_field="p_energy_w") if r.p_w >= 100
            and not (r.mode in ("spin", "sleep") and r.raw.get("warps", 0) > 4) and not (r.mode == "l2cp" and r.mode2 == "none")]
    train = [r for r in runs if not r.tag.startswith("E_mix")]
    held = [r for r in runs if r.tag.startswith("E_mix")]
    cols = F._event_columns(runs, F.PER_PATTERN)
    fits = [minimize(lambda d: solve(train, curve(d), cols)[1], np.full(7, d0), method="Powell", options=dict(maxfev=2500, xtol=1e-3, ftol=1e-4)) for d0 in (.03, .06)]
    vk = curve(min(fits, key=lambda o: o.fun).x)
    c, rmse = solve(train, vk, cols)
    x, y = matrices(held, vk, cols)
    p = np.array([r.p_w for r in held])
    print("rmse %.1f W, held-out mixes %.1f%% MAPE" % (rmse, 100 * np.mean(abs((x @ c - y) / p))))
    coef = dict(zip(["p_const", "p_leak", "c_chip", "c_sm"] + ["e:%s:%s" % k for k in cols], map(float, c)), k_temp=K_TEMP)
    m = F.to_power_model("a100_pcie", 1.0, coef, 1.41e9, 1.41e9, 300.0, 1.0, T_REF, mem=MEM).to_dict()
    m["vf_knots"] = [[0.0, float(vk[0])]] + [[float(k), float(v)] for k, v in zip(KNOTS, vk)]
    json.dump(m, open(a.out, "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()

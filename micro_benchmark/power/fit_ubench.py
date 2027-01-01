#!/usr/bin/env python3
"""Fit the power model to power_ubench calibration runs and write
    <out>/power_model_<name>.json   (tilesight.power.PowerModel, with the clock tags below)
    <out>/clock_tags_<name>.json    (sm_clock_tags_hz for the arch, from the measured per-clock throughputs)
    <out>/fit_report_<name>.md      (coefficients with units, residuals per group, additivity, V-F checks)

    python fit_ubench.py data/b6000/calib.jsonl [more.jsonl] --name b6000 --out my_fit \
        --p-cap 600 --f-ref 2430e6 --arch-tensor-flops 432.86e12 --sm-count 188 [--test other_gpu.jsonl]

Checks in the report (all on calibration data):
  - held-out groups (--holdout-tags, default E_mix: two units at once = additivity);
  - leave-one-group-out: refit without a group and predict it. N_base (SM clock locked at base by ncu) predicted
    from runs at boost / at the cap and G_cap (at the 600 W cap) predicted from the rest test the single V-F curve;
  - --test: the same fitted parameters on another GPU's runs (chip-to-chip transfer).
"""
import argparse
import json
import math
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.abspath(os.path.join(HERE, "..", "..", "refined", "model"))]

from ubench_lib import MEM, PER_PATTERN, design, fit, load_runs, to_power_model, _event_columns  # noqa: E402

UNITS = {"tensor_flop": "pJ/FLOP", "tensor_flop_f16acc": "pJ/FLOP", "tensor_flop_fp8": "pJ/FLOP",
         "ffma_flop": "pJ/FLOP", "sfu_op": "pJ/op", "smem_byte": "pJ/B", "l2_byte": "pJ/B", "l2cp_byte": "pJ/B",
         "dram_rd_byte": "pJ/B",
         "dram_wr_byte": "pJ/B"}
GROUPS = ("A_base", "B_sms", "C_pattern", "D_toggle", "E_mix", "F_throttle", "G_cap", "N_base", "R_ref")


def group_of(r):
    return next((g for g in GROUPS if r.tag.startswith(g)), r.tag or "?")


def predict(rs, s, coef, f_ref, t_ref, use_temp, mem, dc=0.0):
    """Predicted power of runs ``rs``; columns the fit never saw (an event/pattern not in its runs) count 0 and
    are reported as missing."""
    cols = _event_columns(rs, PER_PATTERN)
    X, _, names = design(rs, s, f_ref, t_ref, cols, use_temp, mem, dc)
    missing = [n for n in names if n.startswith("e:") and n not in coef]
    c = np.array([coef.get(n, 0.0) for n in names])
    return X @ c, missing


def k_temp_from_repeats(runs):
    """dP/dT at v = 1 from repeats of one config at the load ceiling (R_ref: mma_f16, 188 SMs) at different chip
    temperatures: least-squares slope of P against T."""
    ref = [r for r in runs if r.tag.startswith("R_ref") and not r.limiter and r.rel < 0.1 and math.isfinite(r.t_c)]
    if len(ref) < 4:
        return None, len(ref)
    t = np.array([r.t_c for r in ref])
    p = np.array([r.p_w for r in ref])
    return float(np.polyfit(t, p, 1)[0]), len(ref)


def errs_of(rs, pred):
    return [100.0 * (p / r.p_w - 1.0) for r, p in zip(rs, pred)]


def summary_line(e):
    if not e:
        return "n = 0"
    return "MAPE %.2f%%, mean %+.2f%%, max |err| %.1f%% (n = %d)" % (
        statistics.fmean(abs(x) for x in e), statistics.fmean(e), max(abs(x) for x in e), len(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--name", default="b6000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--p-cap", type=float, default=600.0)
    ap.add_argument("--f-ref", type=float, default=2430e6)
    ap.add_argument("--t-ref", type=float, default=None)
    ap.add_argument("--sm-count", type=int, default=188)
    ap.add_argument("--arch-tensor-flops", type=float, default=432.86e12)
    ap.add_argument("--fp32-flop-per-clk-sm", type=float, default=256.0,
                    help="peak FFMA FLOP / clock / SM for the fp32 clock tag (the ffma role reaches ~65%% of it)")
    ap.add_argument("--arch-fp32-flops", type=float, default=88.58e12)
    ap.add_argument("--holdout-tags", default="E_mix", help="tag prefixes kept out of the fit (additivity check)")
    ap.add_argument("--p-field", default="p_energy_w")
    ap.add_argument("--no-temp", action="store_true")
    ap.add_argument("--l2-core", action="store_true", help="L2 energy on the core voltage (v^2) instead of fixed")
    ap.add_argument("--test", nargs="*", default=[], help="runs of another GPU: predicted with these parameters")
    ap.add_argument("--no-logo", action="store_true", help="skip the leave-one-group-out refits")
    ap.add_argument("--k-temp", type=float, default=None,
                    help="fixed dP/dT at v = 1 (W/C); default: slope over the R_ref repeats; <0: fitted")
    ap.add_argument("--p-min", type=float, default=200.0, help="fit runs with P >= this (heavy-load regime)")
    ap.add_argument("--rel-offsets", default="0:0.2:0.01", help="grid of the reliability-state voltage offset")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mem = ("dram_rd_byte", "dram_wr_byte") if a.l2_core else MEM
    use_temp = not a.no_temp
    runs_all = load_runs(a.paths, p_field=a.p_field)
    # runs whose work has no calibrated event: spin with more than 4 warps (globaltimer polling at full issue rate)
    runs = [r for r in runs_all if not (r.mode in ("spin", "sleep") and r.raw.get("warps", 0) > 4)]
    hold = tuple(x for x in a.holdout_tags.split(",") if x)
    in_regime = [r for r in runs if r.p_w >= a.p_min]
    train = [r for r in in_regime if not (hold and r.tag.startswith(hold))]
    test = [r for r in in_regime if hold and r.tag.startswith(hold)]
    t_ref = a.t_ref if a.t_ref is not None else statistics.median(r.t_c for r in train if math.isfinite(r.t_c))
    kt_est, n_kt = k_temp_from_repeats(runs)
    k_fixed = None if (a.k_temp is not None and a.k_temp < 0) else (a.k_temp if a.k_temp is not None else kt_est)
    lo, hi, st = (float(x) for x in a.rel_offsets.split(":"))
    dcs = np.round(np.arange(lo, hi + st / 2, st), 4)
    FIT = dict(use_temp=use_temp, mem=mem, rel_offsets=dcs, k_temp_fixed=k_fixed)
    s, coef, res, rmse, dc = fit(train, a.f_ref, t_ref, **FIT)

    # power-cap level and load ceiling
    capped = [r for r in runs if r.limiter == "board"]
    eta = statistics.median(r.p_w / a.p_cap for r in capped) if capped else 0.99
    # load ceiling: clock of heavy (P > P_cap / 2) all-SM runs that no limiter held back. Light loads sit lower
    # (2.32-2.35 GHz on B6000, reliability policy) but they never reach the cap, so the ceiling of interest is this one.
    free = [r for r in runs if not r.limiter and not r.lock and r.raw["summary"].get("frac_pol_power_ns", 0) < 0.2]
    unc = [r for r in free if r.rel < 0.1 and r.p_w > a.p_cap / 2]
    f_ceil = statistics.median(r.f_hz for r in unc) if unc else a.f_ref
    unc_rel = [r for r in free if r.rel > 0.9]
    f_ceil_rel = statistics.median(r.f_hz for r in unc_rel) if unc_rel else None
    # temperature that separates the two states best, and the protocol's T = t0 + r P
    lab = [(r.t_c, r.rel > 0.5) for r in free if math.isfinite(r.t_c)]
    t_rel = min((sum(1 for t, c in lab if (t < x) != c), x) for x in np.arange(30.0, 60.0, 0.5))[1] if lab else None
    th = np.polyfit([r.p_w for r in free if math.isfinite(r.t_c)], [r.t_c for r in free if math.isfinite(r.t_c)], 1)

    # clock tags: arch value / (sm_count * per-clock-per-SM throughput)
    def per_clk(mode, pattern="gauss"):
        v = [r.raw["summary"]["rate0_per_clk_sm"] for r in runs if r.mode == mode and r.pattern == pattern and
             r.sms == a.sm_count and r.mode2 == "none" and r.raw.get("throttle_ns", 0) == 0 and
             r.raw["summary"].get("rate0_per_clk_sm")]
        return statistics.median(v) if v else None

    tags = {}
    t = per_clk("mma_f16")
    if t:
        tags["fp16_tensor_flops"] = a.arch_tensor_flops / (a.sm_count * t)
    tags["fp32_cuda_core_flops"] = a.arch_fp32_flops / (a.sm_count * a.fp32_flop_per_clk_sm)
    tags["smem_bandwidth"] = 2.43e9  # arch value is the formula 188 x 128 B/clk x 2.43 GHz
    with open(os.path.join(a.out, "clock_tags_%s.json" % a.name), "w") as fh:
        json.dump(tags, fh, indent=1)

    # the model carries the clock tags (tilesight.power.predict applies them to the arch) and the clocks predict
    # analyses, spread over this GPU's operating range
    grid = tuple(round(f_ceil / 1e9 * x, 2) for x in (0.5, 0.65, 0.78, 0.86, 0.92, 0.97))
    pm = to_power_model(a.name, s, coef, a.f_ref, f_ceil, a.p_cap, eta, t_ref, mem=mem, rel_offset=dc,
                        f_ceiling_rel_hz=f_ceil_rel, t_rel_c=float(t_rel) if t_rel is not None else None,
                        thermal_t0_c=float(th[1]), thermal_r_c_per_w=float(th[0]), arch_clock_tags_hz=tags,
                        predict_grid_ghz=grid,
                        provenance={"calibration": ",".join(os.path.basename(p) for p in a.paths),
                                    "n_runs_fit": str(len(train)), "rmse_w": "%.2f" % rmse,
                                    "holdout": a.holdout_tags, "l2_domain": "core" if a.l2_core else "fixed",
                                    "p_min_w": str(a.p_min), "k_temp": "fixed %.3f (R_ref slope, n=%d)" % (
                                        k_fixed, n_kt) if k_fixed is not None else "fitted"})
    pm.save(os.path.join(a.out, "power_model_%s.json" % a.name))

    # ------------------------------------------------------------------ report
    L = ["# Power-model fit: %s" % a.name, "",
         "runs: %d fitted, %d held out (%s); P field %s; T_ref %.1f C; L2 energy %s" % (
             len(train), len(test), a.holdout_tags, a.p_field, t_ref,
             "on the core voltage (v^2)" if a.l2_core else "not voltage-scaled"), "",
         "| parameter | value | unit |", "|---|---:|---|"]
    L.append("| V-F slope s | %.3f | v = 1 - s (f_ref - f) / f_ref + dv_rel * rel, f_ref %.0f MHz; v(1850 MHz) = %.3f |"
             % (s, a.f_ref / 1e6, 1 - s * (a.f_ref - 1850e6) / a.f_ref))
    L.append("| dv_rel | %.3f | voltage offset in the reliability state (NVML perf policy RELIABILITY active) |" % dc)
    L.append("| P_const | %.1f | W |" % coef["p_const"])
    L.append("| P_leak (v = 1, T_ref) | %.1f | W |" % coef["p_leak"])
    if "k_temp" in coef:
        L.append("| k_T | %.3f | W / C (at v = 1)%s |" % (coef["k_temp"], "; fixed: R_ref slope over %d repeats" % n_kt
                                                         if k_fixed is not None else ""))
    L.append("| c_chip x f_ref | %.1f | W |" % (coef["c_chip"] * a.f_ref))
    L.append("| c_sm x f_ref | %.3f | W per SM |" % (coef["c_sm"] * a.f_ref))
    for k, v in sorted(coef.items()):
        if k.startswith("e:"):
            _, ev, pat = k.split(":", 2)
            L.append("| e[%s, %s] | %.3f | %s%s |" % (ev, pat, v * 1e12, UNITS.get(ev, "pJ"),
                                                    "" if ev in mem else " at v = 1"))
    L += ["", "eta (board-capped runs P / P_cap, median of %d) = %.4f; f_ceil (heavy, not limited, normal state, median "
          "of %d) = %.0f MHz; f_ceil in the reliability state (median of %d) = %s MHz; state threshold T_rel = %s C; "
          "protocol temperature T = %.1f + %.4f P" % (len(capped), eta, len(unc), f_ceil / 1e6, len(unc_rel),
                                                     "%.0f" % (f_ceil_rel / 1e6) if f_ceil_rel else "-", t_rel, th[1],
                                                     th[0]),
          "fit regime: P >= %.0f W (%d of %d runs; %d excluded as unmodeled: spin/sleep with > 4 warps)" % (
              a.p_min, len(in_regime), len(runs), len(runs_all) - len(runs)),
          "other limiter (power policy below the board cap): %s" % (
              ", ".join("%s %.0f MHz %.0f W" % (r.key, r.f_hz / 1e6, r.p_w) for r in runs if r.limiter == "other")
              or "none"),
          "", "clock tags: %s" % json.dumps({k: "%.4g" % v for k, v in tags.items()}), "",
          "rmse (fit) %.2f W" % rmse, ""]

    def table(rs, pred, title):
        out = ["## %s" % title, "", "| run | f MHz | T C | P meas W | P pred W | err % | limiter / lock |",
               "|---|---:|---:|---:|---:|---:|---|"]
        e = errs_of(rs, pred)
        for r, p, x in sorted(zip(rs, pred, e), key=lambda z: z[0].key):
            out.append("| %s | %.0f | %.1f | %.1f | %.1f | %+.1f | %s |" % (r.key, r.f_hz / 1e6, r.t_c, r.p_w, p, x,
                                                                          r.limiter or r.lock))
        out += ["", summary_line(e), ""]
        return out

    def by_group(rs, pred, title):
        out = ["## %s: error by group" % title, "", "| group | n | MAPE % | mean % | max abs % |", "|---|---:|---:|---:|---:|"]
        e = errs_of(rs, pred)
        for g in GROUPS:
            eg = [x for r, x in zip(rs, e) if group_of(r) == g]
            if eg:
                out.append("| %s | %d | %.2f | %+.2f | %.1f |" % (g, len(eg), statistics.fmean(abs(x) for x in eg),
                                                                   statistics.fmean(eg), max(abs(x) for x in eg)))
        out += ["", "all: " + summary_line(e), ""]
        return out

    pred_train, _ = predict(train, s, coef, a.f_ref, t_ref, use_temp, mem, dc)
    L += by_group(train, pred_train, "Fitted runs")
    if test:
        pred_test, miss = predict(test, s, coef, a.f_ref, t_ref, use_temp, mem, dc)
        L += by_group(test, pred_test, "Held-out runs (%s)" % a.holdout_tags)
        if miss:
            L += ["missing columns (energy taken as 0): %s" % ", ".join(miss), ""]

    # leave one group out: refit without it, predict it
    if not a.no_logo:
        L += ["## Leave one group out (refit without the group, predict it)", "",
              "| group left out | n | s refit | MAPE % | mean % | max abs % | missing columns |",
              "|---|---:|---:|---:|---:|---:|---|"]
        for g in ("N_base", "G_cap", "B_sms", "C_pattern", "D_toggle", "F_throttle"):
            out_g = [r for r in train if group_of(r) == g]
            rest = [r for r in train if group_of(r) != g]
            if not out_g or not rest:
                continue
            s_g, coef_g, _, _, dc_g = fit(rest, a.f_ref, t_ref, **FIT)
            pg, miss = predict(out_g, s_g, coef_g, a.f_ref, t_ref, use_temp, mem, dc_g)
            e = errs_of(out_g, pg)
            L.append("| %s | %d | %.3f | %.2f | %+.2f | %.1f | %s |" % (
                g, len(e), s_g, statistics.fmean(abs(x) for x in e), statistics.fmean(e), max(abs(x) for x in e),
                ", ".join(m[2:] for m in miss) or "-"))
        L.append("")

    if a.test:
        other = [r for r in load_runs(a.test, p_field=a.p_field) if r.p_w >= a.p_min and
                 not (r.mode in ("spin", "sleep") and r.raw.get("warps", 0) > 4)]
        po, miss = predict(other, s, coef, a.f_ref, t_ref, use_temp, mem, dc)
        L += by_group(other, po, "Other GPU (%s), parameters of this fit" % ",".join(os.path.basename(p)
                                                                                 for p in a.test))
        if miss:
            L += ["missing columns (energy taken as 0): %s" % ", ".join(sorted(set(miss))), ""]

    L += table(train, pred_train, "Fitted runs")
    if test:
        L += table(test, pred_test, "Held-out runs")
    with open(os.path.join(a.out, "fit_report_%s.md" % a.name), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L[:L.index("## Fitted runs")] if "## Fitted runs" in L else L))


if __name__ == "__main__":
    main()

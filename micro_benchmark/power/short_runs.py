"""short_runs.py out_<gpu>: tables from the raw JSON lines (numpy only)"""
import json, os, sys
import numpy as np
O = sys.argv[1]


def load(name):
    p = os.path.join(O, name + ".jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def clock(d):
    """ms since the kernel start, SM clock in MHz (clock64 / globaltimer, 1 ms samples)"""
    s = d["kernel_series"]
    t, c = np.array([x[0] - s[0][0] for x in s]) / 1e6, np.array([x[1] - s[0][1] for x in s], float)
    return t[1:], np.diff(c) / np.diff(t) / 1e3


def nvml(d):
    f = d["nvml_fields"]
    g = lambda k: np.array([np.nan if x[f.index(k)] is None else x[f.index(k)] for x in d["nvml_series"]], float)
    return g("t_ms") - d["summary"]["t_launch_ms"], g("p_inst_mw") / 1e3, g("energy_mj") / 1e3, g("edpp_pct")


def at(t, c, a, b):
    k = (t >= a) & (t < b)
    return "%5.0f" % np.median(c[k]) if k.any() else "     "


E = [0, 2, 5, 10, 20, 30, 40, 50, 60, 80, 100, 120, 150, 200, 300, 500, 1000]
for d in load("smoke"):
    s = d["summary"]
    print("smoke %-7s limit %.0f W  steady: %.0f MHz %.0f W  first 20 ms: %s MHz  EDPp field: %s" % (d["tag"], d["power_limit_mw"] / 1e3, s["clk_steady_mhz"] or -1, s["p_energy_w"] or -1, at(*clock(d), 2, 20), s["edpp_pct"]))
if load("step"):
    print("\nstep: SM clock (MHz) in each interval, ms after the start\n" + " " * 10, " ".join("%5d" % e for e in E[:-1]))
    for d in load("step"):
        t, c = clock(d)
        print("%-10s" % d["tag"], " ".join(at(t, c, a, b) for a, b in zip(E, E[1:])))
if load("burst"):
    print("\nburst: clock in the last burst, start / middle / end")
    for d in load("burst")[1:]:
        on, off = (float(x) for x in d["tag"][2:].split("_off"))
        t, c = clock(d)
        print("on %3.0f off %3.0f ms  duty %.2f  %s %s %s" % (on, off, on / (on + off), *(at(t, c, a * on, b * on) for a, b in ((.03, .2), (.45, .6), (.85, 1.01)))))
if load("strobe"):
    B = [0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 300, 400]
    print("\nstrobe: median NVML instantaneous power (W) by the time of the reading after the burst start (bursts of 250 ms).\nA reading averages the preceding ~25 ms or more and can be published late.\n" + " " * 8, " ".join("%9s" % ("%d-%d" % x) for x in zip(B, B[1:])))
    for d in load("strobe")[1:]:
        t, p, e, _ = nvml(d)
        t0 = np.array(d["burst_t_ms"]) - d["summary"]["t_launch_ms"]
        k = np.r_[False, np.diff(p) != 0] & (t > 0)
        ph = np.array([x - t0[t0 <= x].max() for x in t[k]])
        q = p[k]
        print("%-8s" % d["tag"], " ".join("%9s" % ("%.0f (%d)" % (np.median(q[(ph >= a) & (ph < b)]), ((ph >= a) & (ph < b)).sum()) if ((ph >= a) & (ph < b)).any() else "") for a, b in zip(B, B[1:])), " max %.0f = %.2f x limit" % (np.nanmax(q), np.nanmax(q) * 1e3 / d["power_limit_mw"]))
        de = np.diff(e[np.isfinite(e)])
        print("         energy counter step %s J" % ("%.3g" % de[de > 0].min() if (de > 0).any() else "?"))

"""How much data fits in the L2, and whether the L2 has two sides that keep their own copies. Latencies only, no hardware counters.

    python l2_split.py my_gpu.jsonl --arch sm_80        measure and report (about 1 min)
    python l2_split.py my_gpu.jsonl                     report a stored run

1. Sides: an SM that reads the same lines fast as SM A is on the side of SM A.
2. Copies: after an L2 flush, one SM reads some lines and another SM times them. Is there a copy on its side?
3. Capacity: the SMs of one side or of both sides read a set three times. What share of it still hits?

The far hit and the DRAM read of the own side can have similar latencies, so every line is judged only against the levels that are possible for its side."""
import argparse, json, statistics as st, subprocess, tempfile
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("run"); ap.add_argument("--arch", help="measure first: sm_80, sm_90a, ..."); ap.add_argument("--nvcc", default="nvcc"); ap.add_argument("--rep", default="3"); ap.add_argument("--quick", action="store_true")
a_ = ap.parse_args()
if a_.arch:
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([a_.nvcc, "-O3", "-std=c++17", "-arch=" + a_.arch, str(Path(__file__).resolve().parent / "l2_split.cu"), "-o", tmp + "/l2_split"], check=True)
        subprocess.run([tmp + "/l2_split", a_.run, "--force", "--rep", a_.rep, *(["--quick"] if a_.quick else [])], check=True)

LOAD = ["ld", "ld.cg", "cp.async.cg"]
R = [json.loads(l) for l in open(a_.run)]
by = defaultdict(list)
for r in R:
    by[r["kind"]].append(r)
dev, sides = by["device"][0], by["sides"][0]
split = sides["split"]
print("%s, %d SMs, L2 %.1f MiB" % (dev["name"], dev["sm_count"], dev["l2_bytes"] / 2 ** 20), "" if "done" in by else "INCOMPLETE RUN")
if split:
    print("side A: %d SMs %s\nside B: %d SMs %s" % (len(sides["A"]), sides["A"], len(sides["B"]), sides["B"]))
else:
    print("no two sides: one L2")
med = st.median


def homes(ca, cb):
    """side of every line: the one that reads it faster from DRAM; None if unclear"""
    if not split:
        return ["A"] * len(ca)
    d = [b - a for a, b in zip(ca, cb)]
    g = med(abs(x) for x in d)
    return ["A" if x > g / 2 else "B" if x < -g / 2 else None for x in d]


cold = {(r["rep"], r["side"]): r["cycles"] for r in by["copy_cold"]}
home = {k: homes(cold[k, "A"], cold[k, "B"]) for k in {k for k, _ in cold}}
pool = defaultdict(list)
for (rep, s), v in cold.items():
    for h, x in zip(home[rep], v):
        if h:
            pool["dram", s, h == s].append(x)
for r in by["copy"]:
    if r["fill"] == 1 and r["timed_with"] == 0 and r["times"] == 1:
        for h, x in zip(home[r["rep"]], r["cycles"]):
            if h == r["side"] and r["fill_side"] == r["side"]:
                pool["near", r["side"]].append(x)                         # own side, filled by the own side
            if h and h != r["side"] and r["fill_side"] == h:
                pool["far", r["side"]].append(x)                          # other side, filled by the other side: no copy here
LV = {k: med(v) for k, v in pool.items()}
print("\ncycles (median)          side A   side B")
for name, k in (("near hit", ("near",)), ("far hit", ("far",)), ("DRAM, own side", ("dram", True)), ("DRAM, other side", ("dram", False))):
    row = [LV.get((k[0], s) + k[1:]) for s in "AB"]
    if any(row):
        print("%-22s" % name, *("%8s" % ("-" if x is None else "%.0f" % x) for x in row))


def shares(h, v, s):
    """near, far, DRAM shares of the lines of the own and of the other side"""
    res = {}
    for own in (True, False):
        lv = {"near": LV.get(("near", s)), "far": None if own else LV.get(("far", s)), "dram": LV.get(("dram", s, own))}
        lv = {k: x for k, x in lv.items() if x}
        c = [min(lv, key=lambda k: abs(x - lv[k])) for a, x in zip(h, v) if a and (a == s) == own]
        if c:
            res[own] = {k: c.count(k) / len(c) for k in ("near", "far", "dram")}
    return res


if split:
    print("\ncopies: lines of the other side that are a near hit on this side, after one SM read them")
    T = defaultdict(list)
    for r in by["copy"]:
        x = shares(home[r["rep"]], r["cycles"], r["side"]).get(False)
        if x:
            T[r["fill"], r["times"], "this side" if r["fill_side"] == r["side"] else "other side", r["timed_with"]].append(x)
    print("%-12s %-6s %-11s %-10s %6s %6s %6s" % ("read with", "times", "read by", "timed with", "near", "far", "DRAM"))
    for (f, t, w, tw), v in sorted(T.items()):
        print("%-12s %-6d %-11s %-10s" % (LOAD[f], t, w, LOAD[tw]), *("%5.0f%%" % (100 * med(x[k] for x in v)) for k in ("near", "far", "dram")))
print("\ncapacity: share of the set that still hits (near or far), timed from side A, after three passes")
cc = {(r["rep"], r["bytes"], r["side"]): r["cycles"] for r in by["cap_cold"]}
C = defaultdict(list)
for r in by["cap"]:
    h = homes(cc[r["rep"], r["bytes"], "A"], cc[r["rep"], r["bytes"], "B"])
    x = shares(h, r["cycles"], "A")
    n = {o: sum(1 for a in h if a and (a == "A") == o) for o in (True, False)}
    C[r["bytes"], r["fill"], r["active"]].append(sum((1 - x[o]["dram"]) * n[o] for o in x) / sum(n[o] for o in x))
cols = [(f, a) for f in range(3) for a in (("A", "B", "AB") if split else ("AB",))]
print("%8s " % "MiB", *("%15s" % (LOAD[f] + " by " + a) for f, a in cols))
for b in sorted({k[0] for k in C}):
    print("%8.1f " % (b / 2 ** 20), *("%14.0f%%" % (100 * med(C[b, f, a])) for f, a in cols))
for f, a in cols:
    b = [b for b in sorted({k[0] for k in C}) if med(C[b, f, a]) >= 0.95]
    print("%-15s holds 95%% of the set up to %.1f MiB" % (LOAD[f] + " by " + a, (b[-1] if b else 0) / 2 ** 20))

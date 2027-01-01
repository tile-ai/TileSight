"""The interconnect constants of the model from the microbenchmarks.

    python fit_interconnect.py                                                     from the stored runs (data/link_pairs.csv), compared with the constants in use
    python fit_interconnect.py --gpu H200 link.jsonl multicast.jsonl nvls.jsonl    from new runs of run_interconnect.py

Energy per byte: board power with remote traffic minus board power with local traffic, regressed on the rate through the origin.
Stores and adds have a measured local run at the same rate. Multicast has none, so its local power comes from the power model: the same reads and
writes without the link, at the measured clock and temperature. This works on the H200 and the B200, which have a power calibration.
Multicast bandwidth: median over ranks and sizes, for each number of sending SMs.
NVLS: reducing R bytes and multicasting W bytes takes max(a R + c W, d R + b W). The pure loads give a and b, the two mixes give c and d.
"""
import argparse, csv, json, statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
USED = HERE.parents[1] / "data/model_inputs/calibration"
LAUNCH_US = 30.0                # three kernel launches


def energy_pj(pairs):
    return 1e3 * sum(g * (r - l) for g, l, r in pairs) / sum(g * g for g, _, _ in pairs)


def multicast_energy(rows, gpu):
    """Two ranks only. GPU-board residual pJ per full received byte, excluding switch power."""
    import sys
    sys.path.insert(0, str(HERE.parents[1] / "refined/model"))
    from tilesight.power import PowerModel, Activity

    devices = {g for r in rows for g in ("H200", "B200") if g in r["gpu"].upper()}
    if len(devices) != 1 or (gpu and next(iter(devices)) not in gpu.upper()):
        raise ValueError("multicast energy requires a matching H200 or B200 calibration")
    name, = devices
    profile, data = ("h200_sxm", "gaussian") if name == "H200" else ("b200_feed", "gaussian_bf16")
    model = PowerModel.load(profile)
    pairs = []
    for r in rows:
        if r.get("world") != 2 or r.get("samples", 0) < 12:
            continue
        if any(r.get(k) is None for k in ("tx", "rx", "cap", "host_diff", "mhz", "temp", "watts")):
            continue
        if not (r["cap"] < .01 and abs(r["host_diff"]) < .05 and
                .98 <= r["rx"] <= 1.02 and .98 <= r["tx"]*2 <= 1.02):
            continue
        size, hz = r["bytes"], r["mhz"] * 1e6
        counts = dict(tma_dram_byte=size/2, mem_read_byte=size/2, store_byte=size/2, mem_write_byte=size)
        a = Activity(r["seconds"]/r["iters"], hz, r["sms"], tuple(counts.items()), data=data)
        local = model.power(a, hz, hz, r["temp"]).total_w
        pairs.append((r["gbps"], local, r["watts"]))
    print("multicast energy: %d/%d valid ranks/windows" % (len(pairs), len(rows)))
    if len(pairs) < 8:
        print("multicast energy unavailable: check clock, temperature, power and NVLink counters")
        return None
    return max(0., energy_pj(pairs))


def nvls(t):
    a, b, t31, t13 = ((t[k] - LAUNCH_US) / 8 * 1e-3 for k in ((8, 0), (0, 8), (6, 2), (2, 6)))
    return dict(a=a, b=b, c=4 * t31 - 3 * a, d=4 * t13 - 3 * b)


def report(name, new, used=None):
    print("  %-26s %-10.5g" % (name, new) + ("" if used is None else " in use %-10.5g %s" % (used, "same" if abs(new / used - 1) < 1e-6 else "%+.2f%%" % (100 * (new / used - 1)))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*"); ap.add_argument("--gpu")
    a = ap.parse_args()
    read = lambda f: list(csv.DictReader(open(USED / f)))
    if not a.runs:
        rows = list(csv.DictReader(open(HERE / "data/link_pairs.csv")))
        for gpu in ("H200", "B200"):
            print(gpu)
            [used] = [r for r in read("link_endpoint.csv") if r["gpu"] == gpu]
            for kind in ("store", "add", "multicast"):
                report(kind + " energy, pJ/B", energy_pj([tuple(float(r[k]) for k in ("gbps", "local_w", "remote_w")) for r in rows if (r["gpu"], r["kind"]) == (gpu, kind)]), float(used[kind + "_pj"]))
            for r in read("multicast_sm_curve.csv"):
                if r["gpu"] == gpu:
                    report("multicast, %s SMs, GB/s" % r["comm_sms"], st.median(float(x["gbps"]) for x in rows if (x["gpu"], x["kind"], x["sms"]) == (gpu, "multicast", r["comm_sms"])), float(r["receive_gbs"]))
            for k, v in nvls({(int(r["reduce_gib"]), int(r["multicast_gib"])): float(r["time_us"]) for r in read("nvls_four_points.csv") if r["gpu"] == gpu}).items():
                report("NVLS %s, ms/GiB" % k, v)
        return
    rows = [json.loads(l) for f in a.runs for l in open(f)]
    print(a.gpu or rows[0]["gpu"])
    for kind in ("store", "add"):
        q = [r for r in rows if r["kind"] == kind]
        local = {(r["rank"], r["sms"], r["rate"], r["rep"]): r["watts"] for r in q if r["local"]}
        pairs = [(r["gbps"], local[r["rank"], r["sms"], r["rate"], r["rep"]], r["watts"]) for r in q if not r["local"] and r["rate"]]
        if pairs:
            report(kind + " energy, pJ/B", energy_pj(pairs))
            report(kind + " bandwidth, GB/s", st.median(r["gbps"] for r in q if not r["rate"]))
    curve = defaultdict(list)
    for r in rows:
        if r["kind"] == "multicast":
            curve[r["sms"]].append(r["gbps"])
    for sms, v in sorted(curve.items()):
        report("multicast, %d SMs, GB/s" % sms, st.median(v))
    mc = [r for r in rows if r["kind"] == "multicast"]
    if mc:
        pj = multicast_energy(mc, a.gpu)
        if pj is not None:
            report("multicast energy, pJ/B", pj)
    t = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["kind"] == "nvls":
            t[r["reduce_gib"], r["multicast_gib"]][r["rep"]].append(r["time_us"])
    if t:
        for k, v in nvls({k: st.median(st.mean(x) for x in v.values()) for k, v in t.items()}).items():
            report("NVLS %s, ms/GiB" % k, v)


if __name__ == "__main__":
    main()

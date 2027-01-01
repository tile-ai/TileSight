"""Which level serves the bytes of each global-read microbenchmark (ncu counters only; ncu is not a timing source).

For gld (LSU path) and tma (bulk copy) at every working set and SM count of the calibration plan, one short
launch is profiled with
  lrc__xbar2gpc_sectors_op_read   sectors the LRC (L1.5) delivers to the GPCs  = all requested sectors
  lrc__lts2lrc_sectors_op_read    sectors L2 returns to the LRC                 = L1.5 misses served by L2/DRAM
  dram__bytes_read                bytes read from DRAM
fractions: l15 = 1 - lts2lrc/xbar2gpc, dram = dram_bytes / (32 xbar2gpc), l2 = 1 - l15 - dram.

usage (driver, under ncu):
  ncu --csv --metrics <m> --target-processes all python level_split.py {h200|b200} run > level_split_raw.csv
  python level_split.py {h200|b200} parse level_split_raw.csv > level_split.json
The json keeps one entry per (path, working set, SM count); lookup() takes the closest measured SM count.
"""
import csv, io, json, math, os, sys
from collections import defaultdict

MIB, GIB = 1 << 20, 1 << 30
# (kernel, working set, SMs): the SM counts of the calibration plan, and the tensor kernels with their loader
FEW, ALL = dict(h200=33, b200=38), dict(h200=132, b200=148)


def configs_of(gpu):
    c = [(k, ws, n) for k in ("gld", "tma") for ws in (1 * MIB, 4 * MIB, 16 * MIB, 4 * GIB) for n in (FEW[gpu], ALL[gpu])]
    if gpu == "h200":
        return c + [("wgmma256", ws, 132) for ws in (1 * MIB, 16 * MIB, 4 * GIB)]
    c += [(k, 4 * GIB, n) for k in ("gld", "tma") for n in (8, 18, 74)]
    c += [("tc2_f16h", ws, n) for ws in (1 * MIB, 16 * MIB, 4 * GIB) for n in (74, 110, 148)]
    return c + [("tma_bcast", ws, n) for ws in (1 * MIB, 4 * MIB, 16 * MIB) for n in (38, 74, 148)]       # plan l15: every SM reads the same data


METRICS = ["lrc__xbar2gpc_sectors_op_read.sum", "lrc__lts2lrc_sectors_op_read.sum", "dram__bytes_read.sum",
           "lts__t_sectors_op_read.sum", "gpu__time_duration.sum"]


def run(gpu):
    import run_powerbench as S
    S.use(gpu)
    b = S.Bench(int(os.environ.get("NVML_GPU", "0")))
    for name, ws, n in configs_of(gpu):
        bcast, kind = name == "tma_bcast", "tma" if name == "tma_bcast" else name
        block, smem, _ = S.KIND_DEFAULTS[kind]
        tensor, tma = kind in S.GPU.KIND, 0
        b.set_pool("gaussian" if tensor else "randbits", S.POOL_DTYPE[kind] if tensor else "bf16")
        b.set_buf(ws)
        if tensor:
            block, smem, tma = S.GPU.loader("lsu" if gpu == "h200" else "tma", smem)
        for _ in range(2 if gpu == "b200" else 1):       # B200: a warm-up launch first (a single launch counts the cold misses of L2-sized sets)
            b.launch(kind, n, block, smem, 200 if tensor else 400, 0, 1, ws, 1, int(bcast), tma)
        print("CONFIG", name, ws, n, flush=True)


def read_ncu(path):
    """-> the CONFIG lines, and the metrics of every launch in order"""
    text = open(path).read()
    configs = [tuple(l.split()[1:]) for l in text.splitlines() if l.startswith("CONFIG")]
    body = "\n".join(l for l in text.splitlines() if l.startswith('"'))
    vals = defaultdict(dict)
    order = []
    for row in csv.DictReader(io.StringIO(body)):
        kid = row["ID"]
        if kid not in vals:
            order.append(kid)
        v = row["Metric Value"].replace(",", "")
        unit = row.get("Metric Unit", "")
        x = float(v)
        if unit in ("Kbyte", "KB"):
            x *= 1e3
        elif unit in ("Mbyte", "MB"):
            x *= 1e6
        elif unit in ("Gbyte", "GB"):
            x *= 1e9
        elif unit == "usecond":
            x *= 1e-6
        elif unit == "msecond":
            x *= 1e-3
        elif unit == "nsecond":
            x *= 1e-9
        vals[kid][row["Metric Name"]] = x
    if "ERR_NVGPUCTRPERM" in text:
        sys.exit("ncu has no permission to read the hardware counters, see https://developer.nvidia.com/ERR_NVGPUCTRPERM. "
                 "For the power model, data/<gpu>/level_split.json of this repository can be used instead.")
    if len(order) == 2 * len(configs):   # warm-up launch + measured launch per config: keep the measured one
        order = order[1::2]
    if not configs or len(order) != len(configs):
        sys.exit("%s is incomplete: %d launches announced, counters for %d" % (path, len(configs), len(order)))
    missing = sorted({m for k in order for m in METRICS if not math.isfinite(vals[k].get(m, math.nan))})
    if missing:
        sys.exit("%s has no values for %s" % (path, ", ".join(missing)))
    return configs, [vals[k] for k in order]


def parse(gpu, path):
    tensor = {"h200": "wgmma_loader", "b200": "tc_loader"}[gpu]
    out = {"lsu": {}, "tma": {}, tensor: {}, "per_run": [], **({"tma_bcast": {}} if gpu == "b200" else {})}
    for (kind, ws, n), m in zip(*read_ncu(path)):
        req = m["lrc__xbar2gpc_sectors_op_read.sum"]
        l2 = m["lrc__lts2lrc_sectors_op_read.sum"]
        dram = m["dram__bytes_read.sum"] / 32.0
        fr = {"l15": max(0.0, 1.0 - l2 / req), "dram": min(1.0, dram / req)}
        fr["l2"] = max(0.0, 1.0 - fr["l15"] - fr["dram"])
        out["per_run"].append(dict(kind=kind, ws=int(ws), n_sm=int(n), requested_sectors=req, lts2lrc_sectors=l2,
                                   dram_bytes=m["dram__bytes_read.sum"], lts_read_sectors=m["lts__t_sectors_op_read.sum"],
                                   duration_s=m["gpu__time_duration.sum"], **fr))
        path = {"gld": "lsu", "tma": "tma", "tma_bcast": "tma_bcast"}.get(kind, tensor)
        out[path]["%s/%s" % (ws, n)] = fr        # keyed by working set and SM count: L1.5 coalescing needs many SMs
    return out


def lookup(split, path, ws, n_sm):
    """Fractions for (path, working set, SM count): the measured SM count closest to n_sm at that working set."""
    table = split[path]
    cands = [(abs(int(k.split("/")[1]) - n_sm), k) for k in table if int(k.split("/")[0]) == int(ws)]
    if not cands:
        raise KeyError("no level split for %s ws=%s" % (path, ws))
    return table[min(cands)[1]]


if __name__ == "__main__":
    if sys.argv[2] == "run":
        run(sys.argv[1])
    else:
        print(json.dumps(parse(sys.argv[1], sys.argv[3]), indent=1))

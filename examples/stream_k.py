"""Predict GEMM kernels with stream-K scheduling (CPU only).

    python examples/stream_k.py                     our measurements, data/single_launch/gemm_stream_k.csv
    python examples/stream_k.py my_stream_k.csv     output of measurement/run_gemm.py --search --stream-k

A normal kernel computes whole output tiles. If the last wave of tiles is small, most SMs are idle in it. Stream-K cuts the K loops of the last
tiles into equal parts, one for each SM. A tile can then be split between SMs. Each SM adds its partial sum to the sum of the SM before it.

The model has two steps. split_3x and split_2x repeat the rules of CUTLASS 3.x and 2.x that cut the tiles. simulate then runs every part
with the costs of the paper's tile model: loads and MMAs of its iterations, reads and writes of partial sums in the L2, and waiting for
the SM before it. No value is fitted to the measured times. The evaluation in the paper leaves these kernels out.
"""
import argparse, csv, heapq, logging, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "paper/model"), str(ROOT / "paper")]
logging.disable(logging.CRITICAL)
from flows.gemm import make_arch  # noqa: E402
from tilesight.fused_op_pipeline_wave import matmul_pipeline_wave as wave, pipeline_overlap as overlap  # noqa: E402

ceil = lambda a, b: -(-a // b)


# ------------------------------------------------------------------ how CUTLASS cuts the tiles
def parts_of(start, n, iters, group=None):
    """K iterations [start, start + n) of a line of tiles -> [(tile, first iteration, count)], the last tile first, as the kernel runs them"""
    out = []
    while n > 0:
        tile = (start + n - 1) // iters
        first = max(start, tile * iters)
        out.append((tile if group is None else (group, tile), first - tile * iters, start + n - first))
        n = first - start
    return out


def split_3x(tiles_m, tiles_n, iters, cluster_m, cluster_n, sms, swizzle, along_m, min_iters=8, max_groups=8):
    """CUTLASS 3.x, PersistentTileSchedulerSm90StreamK, which the B200 kernels also use -> parts of every cluster, number of whole tiles"""
    size = cluster_m * cluster_n
    m, n = ceil(tiles_m, cluster_m) * cluster_m, ceil(tiles_n, cluster_n) * cluster_n
    log = next((g for s, least, g in ((8, 6, 3), (4, 3, 2), (2, 2, 1)) if swizzle >= s and min(m, n) >= least), 0)
    m, n = (ceil(x, c << log) * (c << log) for x, c in ((m, cluster_m), (n, cluster_n)))
    tiles, per_wave = m * n, sms // size * size
    waves, tail = divmod(tiles, per_wave)
    if tail == 0 or iters <= min_iters or 2 * tail >= per_wave:
        return [], tiles                                                # no split: full waves, a short K loop, or a large last wave
    sk_tiles = (tiles - max(waves - 1, 0) * per_wave) // size * size
    units = min(per_wave, iters * sk_tiles // min_iters // size * size)
    if units == 0:
        return [], tiles
    clusters, cluster_tiles = units // size, sk_tiles // size
    if sk_tiles < units and units % sk_tiles == 0:
        raise ValueError("split-K schedule")
    # interleaved groups, so that the SMs of one wave read the same part of K
    valid = [g for g in range(1, min(m // cluster_m if along_m else n // cluster_n, max_groups) + 1)
             if clusters % g == 0 and cluster_tiles // g * size * iters // (units // g) >= min_iters]
    groups = max([g for g in valid if g > 1 and cluster_tiles % g == 0] or valid or [1])
    out = []
    for c in range(clusters):
        g, u = c % groups, c // groups
        total = (cluster_tiles // groups + (g < cluster_tiles % groups)) * size * iters
        each = total // (units // groups)
        extra = (total - each * (units // groups)) // size
        start, count = each * u + min(u, extra), each + (u < extra)
        # a boundary close to the edge of a tile moves to this edge
        r = start % iters
        if r < min_iters:
            start, count = start - r, count + r
        elif r > iters - min_iters:
            start, count = start + iters - r, count - (iters - r)
        r = (start + count) % iters
        count += -r if r < min_iters else iters - r if r > iters - min_iters else 0
        out.append(parts_of(start, count, iters, g))
    return out, tiles - sk_tiles


def split_2x(tiles_m, tiles_n, iters, sms):
    """CUTLASS 2.x, ThreadblockSwizzleStreamK with one block per SM -> parts of every block, number of whole tiles"""
    tiles = tiles_m * tiles_n
    waves, tail = divmod(tiles, sms)
    if tail == 0:
        return [], tiles
    sk_tiles = tail + (sms if waves else 0)
    best = (0, 0)
    for blocks in range(sms if waves else min(sms, sk_tiles + 1), min(sms, sk_tiles * iters // 2) + 1):
        longest = ceil(sk_tiles * iters, blocks)
        if blocks % sk_tiles == 0:
            fixup = int(2 + 2 * (blocks // sk_tiles))
        else:
            peers = ceil(blocks, sk_tiles) + 1
            fixup = int(2 + .02 * peers * longest + 2 * peers)
        best = max(best, (iters * ceil(sk_tiles, sms) - longest - fixup, blocks))
    blocks = best[1]
    if blocks == 0:
        return [], tiles
    regions = sk_tiles if blocks > sk_tiles and blocks % sk_tiles == 0 else 1
    per_region, region_iters = blocks // regions, sk_tiles * iters // regions
    each = sk_tiles * iters // blocks
    extra = (sk_tiles * iters - each * blocks) // regions
    return [parts_of(b // per_region * region_iters + b % per_region * each + min(b % per_region, extra), each + (b % per_region < extra), iters)
            for b in range(blocks)], tiles - sk_tiles


# ------------------------------------------------------------------ time
def tile_model(arch, shape, tile, stages, mma):
    """the paper's model of the normal kernel -> time, costs of one tile, SMs"""
    seen, inner = {}, wave.compute_wave_adjusted_latency

    def record(latency, per_sm, tiles, arch_, **kw):
        seen.update(cost=kw["tile_res"], sms=kw.get("sm_count_override") or arch_.sm_count)
        return inner(latency, per_sm, tiles, arch_, **kw)
    wave.compute_wave_adjusted_latency = record
    try:
        r = wave.calculate_matmul_pipeline_wave(op_shape=shape, tb_shape=tile, wp_shape=(min(tile[0], 64), min(tile[1], 64), tile[2]), stage_num=stages, arch=arch,
                                                mem_levels={x: [1, 1, 1, 2] for x in ("in1", "in2", "out1")}, mma_type=mma)
    finally:
        wave.compute_wave_adjusted_latency = inner
    return r.total_latency, seen["cost"], seen["sms"]


def simulate(arch, cost, sms, split, whole, iters, slots, per_slot, partial_bytes, dynamic):
    """finish time of the last SM. split: parts of every SM or cluster, whole: number of whole tiles after them, slots: SMs or clusters that run at the same time"""
    active = min(len(split) + whole, slots) * per_slot                  # they share the bandwidths
    load, compute = overlap._per_sm_iter_times(cost.per_iter, arch, 2, sms, active)
    store = overlap._per_sm_store_time(cost.prologue_epilogue, arch, 2, sms, active)
    read = partial_bytes / arch.l2_bandwidth * active                   # a partial sum in the L2
    write = read * (2 if arch.core in ("A100", "H100", "B200") else 1)  # two L2 halves, as in the paper's model

    def loop(n, first):
        """n iterations of the pipelined loop; the first loop of an SM starts with cold caches, as in the paper's model"""
        if cost.stage_num <= 1:
            t, fill = n * (load + compute), 0
        else:
            fill = max(min(cost.stage_num, n) - 1, 0)
            t = fill * load + (n - fill) * max(load, compute) + fill * compute
        return t * (1 + .1 * fill * load / t) if first else t

    free, done = [0.0] * slots, {}
    for s, parts in enumerate(split):
        t = 0.0
        for tile, first, n in parts:
            t += loop(n, t == 0.0)
            if first == 0 and n == iters:                               # the whole tile
                t += store
                continue
            if first > 0:                                               # wait for the partial sum of the iterations before, and add it
                t = max(t, done[tile, first]) + read
            t += store if first + n == iters else write
            done[tile, first + n] = t
        free[s] = t
    if dynamic:                                                         # the next free SM takes the next tile
        heapq.heapify(free)
    for i in range(whole):
        s = 0 if dynamic else (len(split) + i) % slots
        t = free[s] + loop(iters, free[s] == 0.0) + store
        if dynamic:
            heapq.heapreplace(free, t)
        else:
            free[s] = t
    return max(free)


def predict(row):
    """-> time with the stream-K schedule, time of the same kernel with whole tiles only (us), and if CUTLASS splits this case"""
    gpu, arch = row["gpu"], make_arch(row["gpu"])
    M, N, K, tm, tn, tk = (int(row[c]) for c in ("M", "N", "K", "tile_m", "tile_n", "tile_k"))
    iters, stages = ceil(K, tk), int(row["stages"] or 3)
    if gpu == "B6000":
        split, whole = split_2x(ceil(M, tm), ceil(N, tn), iters, arch.sm_count)
        normal, cost, sms = tile_model(arch, (M, N, K), (tm, tn, tk), stages, "wmma")
        slots, per_slot, partial, dynamic = arch.sm_count, 1, tm * tn * 2, True
    elif gpu in ("H200", "B200"):
        pair = "_2sm" in row["kernel"]                                  # B200: two SMs share the tile in the kernel's name, each has half of M
        cm, cn = (2, 1) if pair else (int(row["cluster_m"] or 1), int(row["cluster_n"] or 1)) if gpu == "H200" else (1, 1)
        M, tm = (ceil(M, tm) * tm, tm // 2) if pair else (M, tm)
        split, whole = split_3x(ceil(M, tm), ceil(N, tn), iters, cm, cn, arch.sm_count, int(row["swizzle_size"] or 1), row["raster_order"] == "along_m")
        normal, cost, sms = tile_model(arch, (M, N, K), (tm, tn, tk), stages, "wgmma" if gpu == "H200" else "utcmma_cta2" if pair else "utcmma_cta1")
        # H200: every SM of a cluster has its own tile and FP32 sums. B200: a pair of SMs counts as one, FP16 sums
        slots, whole, dynamic = arch.sm_count // (cm * cn), whole // (cm * cn), gpu == "B200"
        per_slot, partial = (cm * cn, tm * tn * 4) if gpu == "H200" else (1, tm * tn * 2 * (2 if pair else 1))
    else:
        raise ValueError("no stream-K model for " + gpu)
    t = simulate(arch, cost, sms, split, whole, iters, slots, per_slot, partial, dynamic) if split else normal
    return 1e6 * t, 1e6 * normal, bool(split)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", default=ROOT / "data/single_launch/gemm_stream_k.csv"); ap.add_argument("--out", help="write all rows with the predictions")
    a = ap.parse_args()
    rows, groups = list(csv.DictReader(open(a.csv))), defaultdict(list)
    for r in rows:
        try:
            r["stream_k_us"], r["whole_tiles_us"], r["split"] = predict(r)
        except ValueError as e:
            r.update(stream_k_us="", whole_tiles_us="", split="")
            print("%s %s not supported: %s" % (r["gpu"], r["shape_id"], e))
            continue
        if r.get("measured_us"):
            groups[r["gpu"], r["split"]].append((float(r["measured_us"]), r["stream_k_us"], r["whole_tiles_us"]))
    print("%-7s%-12s%6s   %-26s%s" % ("GPU", "schedule", "cases", "stream-K: MAPE / wMAPE", "whole tiles: MAPE / wMAPE"))
    for (gpu, split), v in sorted(groups.items(), key=lambda x: (x[0][0], not x[0][1])):
        err = ["%.1f%% / %.1f%%" % (100 * sum(abs(x[i] / x[0] - 1) for x in v) / len(v), 100 * sum(abs(x[i] - x[0]) for x in v) / sum(x[0] for x in v)) for i in (1, 2)]
        print("%-7s%-12s%6d   %-26s%s" % (gpu, "split" if split else "not split", len(v), *err))
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()

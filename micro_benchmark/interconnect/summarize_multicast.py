"""Reduce the native eight-point CSV to arguments for MulticastService.from_timings."""
import argparse
import csv
import json
import math
import statistics as stats
from collections import defaultdict


def reduce(rows):
    windows = defaultdict(dict)
    cards = {}
    layouts = set()
    for r in rows:
        m, k, c, p, i, rank = (int(r[x]) for x in ('M','K','c','P','rep','rank'))
        if (r['ordering'] != 'release' or r['timing'] != 'CUDA_event' or
                r['dtype'] != 'BF16' or r['l2_state'] != 'reuse' or
                int(r['warmup']) != 5 or int(r['iters']) != 20 or
                int(r['gate_count']) != 25*p or
                any(int(r[f]) != 0 for f in ('timeout','bad_words','bad_rows'))):
            raise ValueError('invalid or diagnostic row')
        cluster = int(r.get('cluster', 1))
        grid = int(r.get('grid_ctas', c))
        if cluster not in (1,2) or grid < c or grid % cluster:
            raise ValueError('invalid grid or cluster')
        layouts.add((cluster, grid, c))
        key = (m,k,c,i)
        if rank in windows[key] or cards.setdefault(rank, (r['uuid'],r['gpu'],p)) != (r['uuid'],r['gpu'],p):
            raise ValueError('duplicate rank or inconsistent device')
        us = float(r['us'])
        if not math.isfinite(us) or us <= 0:
            raise ValueError('invalid CUDA event duration')
        windows[key][rank] = us
    if (len({s for s, _, _ in layouts}) != 1 or
            (len({g for _, g, _ in layouts}) > 1 and any(g != c for _, g, c in layouts))):
        raise ValueError('missing or mixed launch layouts')
    if not cards or len({v[1:] for v in cards.values()}) != 1:
        raise ValueError('missing or heterogeneous GPU group')
    _, gpu, p = cards[0]
    if p not in (2,4,8) or len({v[0] for v in cards.values()}) != p:
        raise ValueError('invalid rank count or duplicate UUID')
    anchors = [(8192,4096,64),(16384,4096,64)]
    counts = [2,4,6,8,16,64]
    points = anchors + [(32768,2048,c) for c in counts]
    if set(windows) != {(*k,i) for k in points for i in range(1,6)}:
        raise ValueError('incomplete or unexpected sweep')
    med = {}
    for k in points:
        v = [windows[(*k,i)] for i in range(1,6)]
        if any(set(r) != set(range(p)) for r in v):
            raise ValueError('missing rank')
        med[k] = stats.median(stats.mean(r.values()) for r in v) * 1e-6
    if med[anchors[1]] <= med[anchors[0]]:
        raise ValueError('invalid streaming slope')
    return dict(gpu=gpu.removeprefix('NVIDIA ').split()[0].lower(), ranks=p,
                block_bytes=65536, chunks=3, rows_per_rank=128//p, blocks_per_row=16,
                stream_samples=[(2*m*k,med[m,k,c]) for m,k,c in anchors],
                signal_samples={c:med[32768,2048,c] for c in counts})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    args = parser.parse_args()
    with open(args.csv, newline='') as f:
        print(json.dumps(reduce(csv.DictReader(f)),indent=2))

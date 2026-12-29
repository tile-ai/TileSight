"""Search the schedule of a GEMM: tile shape, buffered stages, and tile launch order.

usage: python examples/schedule_search.py [M N K]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refined/model"))
import itertools  # noqa: E402
import time  # noqa: E402

import tilesight as sight  # noqa: E402
from tilesight.arch.h200_sxm import H200_SXM  # noqa: E402
from tilesight.tilesight_new_api.program import examples  # noqa: E402
from tilesight.tilesight_new_api.program.contract import CutlassSm90  # noqa: E402

SMEM = 227 * 1024                       # shared memory for the buffers of A and B, bytes per SM
ACCUMULATOR = 128 * 1024                # registers for the FP32 accumulator: half of the register file


def main():
    m, n, k = map(int, sys.argv[1:4]) if len(sys.argv) == 4 else (4096, 14336, 4096)
    arch = H200_SXM().set_to_microbench()
    kw = dict(options=sight.Options(cache="fast", ii_mode="resource_ii"), context=sight.Context(latency_model=sight.H200_SXM_LATENCY))
    rows, start = [], time.time()
    for bm, bn, stages, swizzle in itertools.product((64, 128, 256), (64, 128, 256), (2, 4), (1, 4, 8, 16)):
        if stages * 2 * 64 * (bm + bn) > SMEM or 4 * bm * bn > ACCUMULATOR:
            continue
        program = examples.gemm_program(m=m, n=n, k=k, block_m=bm, block_n=bn, block_k=64, stages=stages, threads=384, dtype="bf16",
                                        mapper=CutlassSm90(max_swizzle_size=swizzle))
        rows.append((sight.analyze(program, arch, **kw).launches["main"].kernel_body_s, bm, bn, stages, swizzle))
    rows.sort(key=lambda r: r[0])
    print("GEMM %d x %d x %d, H200: %d schedules in %.0f s" % (m, n, k, len(rows), time.time() - start))
    print("  %10s  %-9s %-6s %s" % ("time", "tile", "stages", "swizzle"))
    for t, bm, bn, stages, swizzle in rows[:5] + rows[-1:]:
        print("  %8.1f us  %-9s %-6d %d" % (1e6 * t, "%dx%d" % (bm, bn), stages, swizzle))
    print("  (last row: the slowest)")


if __name__ == "__main__":
    main()
